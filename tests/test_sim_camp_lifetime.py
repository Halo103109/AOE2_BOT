"""Offline unit and integration tests for tools/sim_camp_lifetime.py."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Grid, Order, Rules, Slot, World
from sim.accounting import summarize as accounting_summarize
from sim.economy import audit
from sim.match import Match, play
from tools.sim_camp_lifetime import (
    BATCH_SCHEMA,
    SCHEMA,
    CampLifetimeTracker,
    compare_mirror_diagnostics,
    main as cli_main,
    river_landscape_book,
    run_match_diagnostic,
)

STD = Rules.load()


def _issue_ok(tc: unittest.TestCase, w: World, intents: dict[int, list[Order]]) -> None:
    replies = w.issue(intents)
    bad = [r for r in replies if r[2]]
    tc.assertEqual(bad, [], f"unexpected rejected orders: {bad}")


def _step_tracked(w: World, tracker: CampLifetimeTracker, ticks: int, *, sample_ticks: int = 1) -> None:
    for _ in range(ticks):
        if w.outcome is not None:
            break
        w.step()
        if sample_ticks == 1 or w.tick % sample_ticks == 0 or w.outcome is not None:
            tracker.observe(w)


def _step_until_tracked(
    tc: unittest.TestCase,
    w: World,
    tracker: CampLifetimeTracker,
    predicate,
    limit: int = 320,
    *,
    sample_ticks: int = 1,
) -> None:
    for _ in range(limit):
        if predicate():
            return
        if w.outcome is not None:
            break
        w.step()
        if sample_ticks == 1 or w.tick % sample_ticks == 0 or w.outcome is not None:
            tracker.observe(w)
    tc.fail(f"condition not reached within {limit} ticks (tick={w.tick})")


def _camp_by_id(report: dict, camp_id: int) -> dict:
    for row in report["camps"]:
        if row["camp_id"] == camp_id:
            return row
    raise KeyError(f"camp {camp_id} not found in report")


class CampLifetimeClassificationTests(unittest.TestCase):
    def test_expansion_relocation_rebuild_and_claim_isolation(self):
        # 1) Expansion: 1st and 2nd lumber camps work concurrently (both deliver after 2nd completes).
        w_exp = World(Grid.plain(24, 14), [Slot(1, age=3, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=240, trace=True)
        tr_exp = CampLifetimeTracker(w_exp, min_post_window_s=10.0)
        c1 = w_exp.spawn(1, "lumber_camp", (5, 7))
        v1 = w_exp.spawn(1, "villager", (6.5, 7.0))
        b2 = w_exp.spawn(1, "villager", (17.5, 7.0))
        v2 = w_exp.spawn(1, "villager", (18.5, 7.0))
        t1 = w_exp.resource("wood", (7.5, 7.0), 60)
        t2 = w_exp.resource("wood", (19.5, 7.0), 60)
        tr_exp.observe(w_exp)

        _issue_ok(self, w_exp, {1: [
            Order(v1, "gather", w_exp.resource_handle(1, t1)),
            Order(b2, "build", point=(16, 7), item="lumber_camp"),
        ]})
        c2 = max(w_exp.units)
        _step_until_tracked(self, w_exp, tr_exp, lambda: w_exp.units[c2].builders_needed == 0)
        _issue_ok(self, w_exp, {1: [Order(v2, "gather", w_exp.resource_handle(1, t2))]})
        _step_tracked(w_exp, tr_exp, 200)
        rep_exp = tr_exp.summarize(w_exp)
        self.assertTrue(rep_exp["reconciliation"]["ok"], rep_exp["reconciliation"]["errors"])
        row_c2 = _camp_by_id(rep_exp, c2)
        self.assertEqual(row_c2["ordinal"], 2)
        self.assertTrue(row_c2["is_subsequent"])
        self.assertTrue(row_c2["has_delivery"])
        self.assertGreater(row_c2["deliverer_count"], 0)
        self.assertTrue(row_c2["prior_still_working"])
        self.assertGreater(row_c2["prior_deliveries_concurrent"], 0)
        self.assertEqual(row_c2["classification"], "expansion")
        self.assertEqual(row_c2["classification_reason"], "prior_and_new_both_active")

        # 2) Relocation: 1st camp works until patch depletes, 2nd camp built at new patch,
        # 1st camp stays alive >= min_post_window_s with zero concurrent deliveries.
        w_rel = World(Grid.plain(24, 14), [Slot(1, age=3, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=240, trace=True)
        tr_rel = CampLifetimeTracker(w_rel, min_post_window_s=10.0)
        rc1 = w_rel.spawn(1, "lumber_camp", (5, 7))
        rv = w_rel.spawn(1, "villager", (6.5, 7.0))
        rb = w_rel.spawn(1, "villager", (17.5, 7.0))
        rt1 = w_rel.resource("wood", (7.5, 7.0), 10)
        rt2 = w_rel.resource("wood", (19.5, 7.0), 80)
        tr_rel.observe(w_rel)

        _issue_ok(self, w_rel, {1: [Order(rv, "gather", w_rel.resource_handle(1, rt1))]})
        _step_until_tracked(self, w_rel, tr_rel, lambda: w_rel.players[1].totals.get("delivered", [0] * 4)[1] >= 10)
        _issue_ok(self, w_rel, {1: [Order(rb, "build", point=(16, 7), item="lumber_camp")]})
        rc2 = max(w_rel.units)
        _step_until_tracked(self, w_rel, tr_rel, lambda: w_rel.units[rc2].builders_needed == 0)
        _issue_ok(self, w_rel, {1: [
            Order(rv, "gather", w_rel.resource_handle(1, rt2)),
            Order(rb, "gather", w_rel.resource_handle(1, rt2)),
        ]})
        _step_tracked(w_rel, tr_rel, 280)
        rep_rel = tr_rel.summarize(w_rel)
        self.assertTrue(rep_rel["reconciliation"]["ok"], rep_rel["reconciliation"]["errors"])
        row_rc2 = _camp_by_id(rep_rel, rc2)
        self.assertTrue(row_rc2["has_delivery"])
        self.assertEqual(row_rc2["deliverer_count"], 2)
        self.assertFalse(row_rc2["prior_still_working"])
        self.assertEqual(row_rc2["classification"], "relocation")
        self.assertEqual(row_rc2["classification_reason"], "prior_stopped_after_new")
        self.assertEqual(_camp_by_id(rep_rel, rc1)["classification"], "initial_camp")

        # 3) Rebuild + single-claim guard: 1st mining camp destroyed -> 2nd rebuilds it;
        # later 3rd camp nearby while 2nd is alive and active must NOT re-claim 1st as rebuild.
        w_reb = World(Grid.plain(24, 14), [Slot(1, age=3, stock=(0, 400, 0, 0))], rules=STD, hz=4, limit_s=240, trace=True)
        tr_reb = CampLifetimeTracker(w_reb, rebuild_radius=8.0, min_post_window_s=10.0)
        m1 = w_reb.spawn(1, "mining_camp", (8, 7))
        mv1 = w_reb.spawn(1, "villager", (6.5, 7.0))
        mv2 = w_reb.spawn(1, "villager", (13.5, 7.0))
        g1 = w_reb.resource("gold", (5.5, 7.0), 180)
        g2 = w_reb.resource("gold", (14.5, 7.0), 180)
        tr_reb.observe(w_reb)

        w_reb.kill(w_reb.units[m1], 0, "combat")
        tr_reb.observe(w_reb)
        _issue_ok(self, w_reb, {1: [Order(mv1, "build", point=(8, 7), item="mining_camp")]})
        m2 = max(w_reb.units)
        _step_until_tracked(self, w_reb, tr_reb, lambda: w_reb.units[m2].builders_needed == 0)
        _issue_ok(self, w_reb, {1: [
            Order(mv1, "gather", w_reb.resource_handle(1, g1)),
            Order(mv2, "build", point=(12, 7), item="mining_camp"),
        ]})
        m3 = max(w_reb.units)
        _step_until_tracked(self, w_reb, tr_reb, lambda: w_reb.units[m3].builders_needed == 0)
        _issue_ok(self, w_reb, {1: [Order(mv2, "gather", w_reb.resource_handle(1, g2))]})
        _step_tracked(w_reb, tr_reb, 240)
        rep_reb = tr_reb.summarize(w_reb)
        self.assertTrue(rep_reb["reconciliation"]["ok"], rep_reb["reconciliation"]["errors"])
        row_m2 = _camp_by_id(rep_reb, m2)
        row_m3 = _camp_by_id(rep_reb, m3)
        self.assertEqual(row_m2["classification"], "rebuild")
        self.assertEqual(row_m2["replaced_prior_ids"], [m1])
        # m3 is within 8 tiles of destroyed m1, but m1 was already claimed by m2, and both m2 & m3 work.
        self.assertEqual(row_m3["classification"], "expansion")
        self.assertEqual(row_m3["replaced_prior_ids"], [])

    def test_indeterminate_idle_short_window_prior_never_worked_and_prior_lost_after_ready(self):
        # A) Idle after completion: one idle until end of match, one destroyed while idle.
        w_idle = World(Grid.plain(24, 14), [Slot(1, age=3, stock=(0, 400, 0, 0))], rules=STD, hz=4, limit_s=120, trace=True)
        tr_idle = CampLifetimeTracker(w_idle, min_post_window_s=10.0)
        w_idle.spawn(1, "lumber_camp", (5, 7))
        b = w_idle.spawn(1, "villager", (13.5, 7.0))
        tr_idle.observe(w_idle)

        _issue_ok(self, w_idle, {1: [Order(b, "build", point=(12, 7), item="lumber_camp")]})
        c2 = max(w_idle.units)
        _step_until_tracked(self, w_idle, tr_idle, lambda: w_idle.units[c2].builders_needed == 0)
        _issue_ok(self, w_idle, {1: [Order(b, "build", point=(16, 7), item="lumber_camp")]})
        c3 = max(w_idle.units)
        _step_until_tracked(self, w_idle, tr_idle, lambda: w_idle.units[c3].builders_needed == 0)
        w_idle.kill(w_idle.units[c2], 0, "combat")
        _step_tracked(w_idle, tr_idle, 20)
        rep_idle = tr_idle.summarize(w_idle)
        self.assertEqual(_camp_by_id(rep_idle, c2)["idle_status"], "idle_destroyed")
        self.assertEqual(_camp_by_id(rep_idle, c2)["classification"], "indeterminate")
        self.assertEqual(_camp_by_id(rep_idle, c2)["classification_reason"], "no_new_camp_delivery")
        self.assertEqual(_camp_by_id(rep_idle, c3)["idle_status"], "idle_end_of_match")
        self.assertEqual(_camp_by_id(rep_idle, c3)["classification"], "indeterminate")
        self.assertEqual(rep_idle["summary"]["subsequent_camps"]["without_delivery"], 2)

        # B) Prior camp destroyed shortly after 2nd camp completes -> must NOT classify as relocation!
        w_lost = World(Grid.plain(24, 14), [Slot(1, age=3, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=240, trace=True)
        tr_lost = CampLifetimeTracker(w_lost, min_post_window_s=30.0)
        lc1 = w_lost.spawn(1, "lumber_camp", (5, 7))
        lv = w_lost.spawn(1, "villager", (6.5, 7.0))
        lb = w_lost.spawn(1, "villager", (17.5, 7.0))
        lt1 = w_lost.resource("wood", (7.5, 7.0), 10)
        lt2 = w_lost.resource("wood", (18.5, 7.0), 40)
        tr_lost.observe(w_lost)
        _issue_ok(self, w_lost, {1: [Order(lv, "gather", w_lost.resource_handle(1, lt1))]})
        _step_until_tracked(self, w_lost, tr_lost, lambda: w_lost.players[1].totals.get("delivered", [0] * 4)[1] >= 10)
        _issue_ok(self, w_lost, {1: [Order(lb, "build", point=(16, 7), item="lumber_camp")]})
        lc2 = max(w_lost.units)
        _step_until_tracked(self, w_lost, tr_lost, lambda: w_lost.units[lc2].builders_needed == 0)
        # Kill prior camp 2 seconds after lc2 finishes (well below min_post_window_s=30.0).
        _step_tracked(w_lost, tr_lost, 8)
        w_lost.kill(w_lost.units[lc1], 0, "combat")
        _issue_ok(self, w_lost, {1: [Order(lb, "gather", w_lost.resource_handle(1, lt2))]})
        _step_tracked(w_lost, tr_lost, 160)
        rep_lost = tr_lost.summarize(w_lost)
        self.assertEqual(_camp_by_id(rep_lost, lc2)["classification"], "indeterminate")
        self.assertEqual(_camp_by_id(rep_lost, lc2)["classification_reason"], "prior_lost_shortly_after_ready")

        # C) Prior never worked before -> indeterminate (prior_never_worked).
        w_pnw = World(Grid.plain(24, 14), [Slot(1, age=3, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=240, trace=True)
        tr_pnw = CampLifetimeTracker(w_pnw, min_post_window_s=5.0)
        w_pnw.spawn(1, "lumber_camp", (5, 7))
        vb = w_pnw.spawn(1, "villager", (17.5, 7.0))
        nt = w_pnw.resource("wood", (18.5, 7.0), 20)
        tr_pnw.observe(w_pnw)
        _issue_ok(self, w_pnw, {1: [Order(vb, "build", point=(16, 7), item="lumber_camp")]})
        pc2 = max(w_pnw.units)
        _step_until_tracked(self, w_pnw, tr_pnw, lambda: w_pnw.units[pc2].builders_needed == 0)
        _issue_ok(self, w_pnw, {1: [Order(vb, "gather", w_pnw.resource_handle(1, nt))]})
        _step_tracked(w_pnw, tr_pnw, 120)
        rep_pnw = tr_pnw.summarize(w_pnw)
        self.assertEqual(_camp_by_id(rep_pnw, pc2)["classification"], "indeterminate")
        self.assertEqual(_camp_by_id(rep_pnw, pc2)["classification_reason"], "prior_never_worked")

        # D) Short post-window (< min_post_window_s) -> indeterminate (short_post_window).
        w_short = World(Grid.plain(24, 14), [Slot(1, age=3, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=240, trace=True)
        tr_short = CampLifetimeTracker(w_short, min_post_window_s=60.0)
        w_short.spawn(1, "lumber_camp", (5, 7))
        sv1 = w_short.spawn(1, "villager", (6.5, 7.0))
        sv2 = w_short.spawn(1, "villager", (17.5, 7.0))
        st1 = w_short.resource("wood", (7.5, 7.0), 10)
        st2 = w_short.resource("wood", (19.5, 7.0), 10)
        tr_short.observe(w_short)
        _issue_ok(self, w_short, {1: [Order(sv1, "gather", w_short.resource_handle(1, st1))]})
        _step_until_tracked(self, w_short, tr_short, lambda: w_short.players[1].totals.get("delivered", [0] * 4)[1] >= 10)
        _issue_ok(self, w_short, {1: [Order(sv2, "build", point=(16, 7), item="lumber_camp")]})
        sc2 = max(w_short.units)
        _step_until_tracked(self, w_short, tr_short, lambda: w_short.units[sc2].builders_needed == 0)
        _issue_ok(self, w_short, {1: [Order(sv2, "gather", w_short.resource_handle(1, st2))]})
        _step_until_tracked(self, w_short, tr_short, lambda: w_short.players[1].totals.get("delivered", [0] * 4)[1] >= 20)
        rep_short = tr_short.summarize(w_short)
        self.assertEqual(_camp_by_id(rep_short, sc2)["classification"], "indeterminate")
        self.assertEqual(_camp_by_id(rep_short, sc2)["classification_reason"], "short_post_window")

        # E) Prior camp destroyed AFTER 2nd camp foundation started, BEFORE completion -> prior_lost_during_construction.
        w_mid = World(Grid.plain(24, 14), [Slot(1, age=3, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=240, trace=True)
        tr_mid = CampLifetimeTracker(w_mid, min_post_window_s=10.0)
        mc1 = w_mid.spawn(1, "lumber_camp", (5, 7))
        mb = w_mid.spawn(1, "villager", (17.5, 7.0))
        mt = w_mid.resource("wood", (19.5, 7.0), 10)
        tr_mid.observe(w_mid)
        _issue_ok(self, w_mid, {1: [Order(mb, "build", point=(16, 7), item="lumber_camp")]})
        mc2 = max(w_mid.units)
        _step_tracked(w_mid, tr_mid, 4)
        w_mid.kill(w_mid.units[mc1], 0, "combat")
        _step_until_tracked(self, w_mid, tr_mid, lambda: w_mid.units[mc2].builders_needed == 0)
        _issue_ok(self, w_mid, {1: [Order(mb, "gather", w_mid.resource_handle(1, mt))]})
        _step_until_tracked(self, w_mid, tr_mid, lambda: w_mid.players[1].totals.get("delivered", [0] * 4)[1] >= 10)
        rep_mid = tr_mid.summarize(w_mid)
        self.assertEqual(_camp_by_id(rep_mid, mc2)["classification"], "indeterminate")
        self.assertEqual(_camp_by_id(rep_mid, mc2)["classification_reason"], "prior_lost_during_construction")


class CrossShoreAndRouteChangeTests(unittest.TestCase):
    def test_cross_shore_bypass_and_unblock_by_second_camp(self):
        # Part A: Closer unreachable camp across 1-tile canal is bypassed for farther same-bank 2nd camp.
        rows = ["." * 9 + "~" + "." * 10] * 10
        w = World(Grid(rows), [Slot(1, age=3, stock=(0, 200, 0, 0))], rules=STD, hz=4, limit_s=200, trace=True)
        tr = CampLifetimeTracker(w)
        w.spawn(1, "lumber_camp", (11, 5))   # 1st camp, closer across x=9 canal, unreachable
        c2 = w.spawn(1, "lumber_camp", (3, 5))  # 2nd camp, farther on west bank, reachable
        v = w.spawn(1, "villager", (8.5, 5.0))
        tree = w.resource("wood", (8.5, 4.5), 10)
        tr.observe(w)
        _issue_ok(self, w, {1: [Order(v, "gather", w.resource_handle(1, tree))]})
        _step_until_tracked(self, w, tr, lambda: w.players[1].totals.get("delivered", [0] * 4)[1] >= 10)
        rep = tr.summarize(w)
        self.assertTrue(rep["reconciliation"]["ok"], rep["reconciliation"]["errors"])
        self.assertEqual(rep["summary"]["return_trips"]["route_integrity"]["illegal_cross_barrier_deliveries"], 0)
        self.assertEqual(rep["summary"]["return_trips"]["route_integrity"]["bypassed_closer_unreachable_trips"], 1)
        self.assertEqual(_camp_by_id(rep, c2)["return_stranding"]["bypassed_closer_unreachable_trips"], 1)

        # Part B: Only camp is across canal -> stranded -> building local 2nd camp unblocks waiting worker.
        w2 = World(Grid(["." * 6 + "~" + "." * 8] * 8), [Slot(1, age=3, stock=(0, 150, 0, 0))], rules=STD, hz=4, limit_s=300, trace=True)
        tr2 = CampLifetimeTracker(w2)
        w2.spawn(1, "lumber_camp", (8, 4))
        v2 = w2.spawn(1, "villager", (5.5, 4.0))
        builder = w2.spawn(1, "villager", (2.5, 2.5))
        t2 = w2.resource("wood", (4.5, 4.0), 10)
        tr2.observe(w2)
        _issue_ok(self, w2, {1: [Order(v2, "gather", w2.resource_handle(1, t2))]})
        _step_tracked(w2, tr2, 130)

        mid = tr2.summarize(w2)
        self.assertTrue(mid["reconciliation"]["ok"], mid["reconciliation"]["errors"])
        self.assertEqual(mid["summary"]["return_trips"]["en_route_stranding"]["end_stranded_gatherers"], 1)
        self.assertEqual(mid["summary"]["return_trips"]["en_route_stranding"]["blocked_return_events"], 1)
        self.assertGreater(mid["summary"]["return_trips"]["en_route_stranding"]["terrain_stranded_ticks"], 0)

        _issue_ok(self, w2, {1: [Order(builder, "build", point=(2, 5), item="lumber_camp")]})
        new_camp = max(w2.units)
        _step_until_tracked(self, w2, tr2, lambda: w2.units[v2].order.verb == "idle", limit=320)
        end = tr2.summarize(w2)
        self.assertTrue(end["reconciliation"]["ok"], end["reconciliation"]["errors"])
        self.assertEqual(end["summary"]["return_trips"]["en_route_stranding"]["end_stranded_gatherers"], 0)
        self.assertEqual(end["summary"]["return_trips"]["route_integrity"]["unblocked_by_new_camp_trips"], 1)
        self.assertEqual(_camp_by_id(end, new_camp)["unblocked_stranded_workers"], 1)
        self.assertGreater(_camp_by_id(end, new_camp)["return_distance"]["mean"], 1.0)

    def test_route_changes_mid_return_depot_loss_tree_clear_and_gate_permissions(self):
        # 1) Mid-return depot loss redirects to farther surviving camp (skipping closer cross-water camp).
        rows = ["." * 10 + "~" * 4 + "." * 14] * 10 + ["~" * 28] * 4
        w = World(Grid(rows), [Slot(1, age=3)], rules=STD, hz=4, limit_s=200, trace=True)
        tr = CampLifetimeTracker(w)
        w.spawn(1, "lumber_camp", (9, 5))          # unreachable across strait
        near_camp = w.spawn(1, "lumber_camp", (18, 8))
        far_tc = w.spawn(1, "town_center", (25, 5))
        v = w.spawn(1, "villager", (15.5, 5.0))
        tree = w.resource("wood", (14.5, 5.0), 10)
        tr.observe(w)
        _issue_ok(self, w, {1: [Order(v, "gather", w.resource_handle(1, tree))]})
        _step_until_tracked(self, w, tr, lambda: w.units[v].returning)
        w.kill(w.units[near_camp], 0, "combat")
        _step_until_tracked(self, w, tr, lambda: w.players[1].totals.get("delivered", [0] * 4)[1] >= 10)
        rep = tr.summarize(w)
        self.assertTrue(rep["reconciliation"]["ok"], rep["reconciliation"]["errors"])
        ri = rep["summary"]["return_trips"]["route_integrity"]
        self.assertEqual(ri["depot_redirected_trips"], 1)
        self.assertEqual(ri["redirect_reasons"].get("initial_depot_removed"), 1)
        self.assertEqual(ri["illegal_cross_barrier_deliveries"], 0)
        self.assertEqual(rep["summary"]["return_trips"]["to_other_depots"], 1)
        self.assertIn(far_tc, tr._depots)

        # 2) Blocking tree seals cliff doorway -> cleared -> route revision changes and worker delivers.
        door_rows = ["." * 8 + "#" + "." * 8] * 4 + ["." * 17] + ["." * 8 + "#" + "." * 8] * 4
        w_tree = World(Grid(door_rows), [Slot(1, age=2), Slot(2, age=2)], rules=STD, hz=4, limit_s=200, trace=True)
        tr_tree = CampLifetimeTracker(w_tree)
        w_tree.spawn(1, "lumber_camp", (14, 4))
        v1 = w_tree.spawn(1, "villager", (3.5, 4.5))
        cutter = w_tree.spawn(2, "villager", (7.5, 4.5))
        src = w_tree.resource("wood", (3.5, 3.5), 10)
        door = w_tree.resource("wood", (8.5, 4.5), 1, blocks=True)
        tr_tree.observe(w_tree)
        _issue_ok(self, w_tree, {1: [Order(v1, "gather", w_tree.resource_handle(1, src))]})
        _step_until_tracked(self, w_tree, tr_tree, lambda: w_tree.counts["blocked"] >= 1)
        _issue_ok(self, w_tree, {2: [Order(cutter, "gather", w_tree.resource_handle(2, door))]})
        _step_until_tracked(self, w_tree, tr_tree, lambda: w_tree.players[1].totals.get("delivered", [0] * 4)[1] >= 10)
        rep_tree = tr_tree.summarize(w_tree)
        self.assertTrue(rep_tree["reconciliation"]["ok"], rep_tree["reconciliation"]["errors"])
        self.assertGreater(rep_tree["summary"]["return_trips"]["en_route_stranding"]["terrain_stranded_ticks"], 0)
        self.assertEqual(rep_tree["summary"]["return_trips"]["route_integrity"]["route_revision_changed_trips"], 1)

        # 3) River bridge gate lock/unlock & ally permission reconciles with sim.accounting per seat.
        g_rows = ["......." + "~~" + "......."] * 3 + ["......." + "==" + "......."] + ["......." + "~~" + "......."] * 3
        w_gate = World(
            Grid(g_rows),
            [Slot(3, team=1, age=2), Slot(9, team=1, age=2)],
            rules=STD,
            seed=13,
            hz=4,
            limit_s=180,
            trace=True,
            systems={"relations": {"gates": ["wall"]}},
        )
        tr_gate = CampLifetimeTracker(w_gate)
        for wy in (0, 1, 2, 4, 5, 6):
            w_gate.spawn(3, "wall", (6.5, wy + 0.5))
        gate = w_gate.spawn(3, "wall", (6.5, 3.5))
        w_gate.spawn(3, "lumber_camp", (13, 2))
        w_gate.spawn(9, "lumber_camp", (13, 5))
        v3 = w_gate.spawn(3, "villager", (1.5, 1.5))
        v9 = w_gate.spawn(9, "villager", (1.5, 5.5))
        t3 = w_gate.resource("wood", (1.5, 2.5), 10)
        t9 = w_gate.resource("wood", (1.5, 4.5), 10)
        tr_gate.observe(w_gate)
        _issue_ok(self, w_gate, {
            3: [Order(gate, "gate_lock"), Order(v3, "gather", w_gate.resource_handle(3, t3))],
            9: [Order(v9, "gather", w_gate.resource_handle(9, t9))],
        })
        _step_until_tracked(self, w_gate, tr_gate, lambda: w_gate.units[v3].returning and w_gate.units[v9].returning)
        locked_rep = tr_gate.summarize(w_gate)
        self.assertTrue(locked_rep["reconciliation"]["ok"], locked_rep["reconciliation"]["errors"])
        self.assertEqual(locked_rep["seats"]["3"]["end_stranded_gatherers"], 1)
        self.assertEqual(locked_rep["seats"]["9"]["end_stranded_gatherers"], 1)

        _issue_ok(self, w_gate, {3: [Order(gate, "gate_unlock")]})
        _step_tracked(w_gate, tr_gate, 1)
        unlocked_rep = tr_gate.summarize(w_gate)
        self.assertTrue(unlocked_rep["reconciliation"]["ok"], unlocked_rep["reconciliation"]["errors"])
        self.assertEqual(unlocked_rep["seats"]["3"]["end_stranded_gatherers"], 0)
        self.assertEqual(unlocked_rep["seats"]["9"]["end_stranded_gatherers"], 1)


class NegativeControlDistanceAndMirrorTests(unittest.TestCase):
    def test_negative_controls_diagonal_pinch_teammate_depot_and_unfinished_foundation(self):
        # 1) Diagonal pinch: zero deliveries, stranded=1, illegal_cross_barrier=0.
        pinch = [
            "..........",
            "..........",
            "..........",
            "......~~..",
            ".....~..~.",
            ".....~..~.",
            "......~~..",
            "..........",
        ]
        w_p = World(Grid(pinch), [Slot(1, age=3)], rules=STD, hz=4, trace=True)
        tr_p = CampLifetimeTracker(w_p)
        w_p.spawn(1, "lumber_camp", (7, 5))
        vp = w_p.spawn(1, "villager", (5.5, 6.5))
        tp = w_p.resource("wood", (5.2, 6.5), 10)
        tr_p.observe(w_p)
        _issue_ok(self, w_p, {1: [Order(vp, "gather", w_p.resource_handle(1, tp))]})
        _step_tracked(w_p, tr_p, 130)
        rep_p = tr_p.summarize(w_p)
        self.assertTrue(rep_p["reconciliation"]["ok"], rep_p["reconciliation"]["errors"])
        self.assertEqual(rep_p["summary"]["return_trips"]["completed_trips"], 0)
        self.assertEqual(rep_p["summary"]["return_trips"]["en_route_stranding"]["end_stranded_gatherers"], 1)
        self.assertEqual(rep_p["summary"]["return_trips"]["route_integrity"]["illegal_cross_barrier_deliveries"], 0)

        # 2) Teammate's local camp + own unfinished lumber_camp foundation + own mining_camp cannot unblock wood gatherer.
        rows = ["." * 8 + "~" * 2 + "." * 12] * 10
        w_t = World(Grid(rows), [Slot(3, team=1, age=3), Slot(9, team=1, age=3)], rules=STD, hz=4, trace=True)
        tr_t = CampLifetimeTracker(w_t)
        w_t.spawn(3, "lumber_camp", (4, 5))                      # unreachable across strait
        w_t.spawn(3, "mining_camp", (16, 3))                     # wrong resource kind
        w_t.spawn(3, "lumber_camp", (16, 7), hp=1, foundation=True)  # unfinished foundation
        w_t.spawn(9, "lumber_camp", (19, 5))                     # teammate's camp
        v3 = w_t.spawn(3, "villager", (13.5, 5.0))
        tree = w_t.resource("wood", (13.5, 4.5), 10)
        tr_t.observe(w_t)
        _issue_ok(self, w_t, {3: [Order(v3, "gather", w_t.resource_handle(3, tree))]})
        _step_tracked(w_t, tr_t, 130)
        rep_t = tr_t.summarize(w_t)
        self.assertTrue(rep_t["reconciliation"]["ok"], rep_t["reconciliation"]["errors"])
        self.assertEqual(rep_t["seats"]["3"]["end_stranded_gatherers"], 1)
        self.assertEqual(rep_t["summary"]["unfinished_camp_foundations"], 1)
        self.assertEqual(rep_t["summary"]["return_trips"]["completed_trips"], 0)

    def test_sampled_lower_bound_provably_le_exact_distance(self):
        # Detour around a 1-tile canal peninsula with multiple trips; compare sample_ticks=1 vs 4 vs 10.
        pen_rows = ["......~........"] * 6 + ["..............."] * 2

        def run_detour(sample_ticks: int):
            w = World(Grid(pen_rows), [Slot(1, age=3)], rules=STD, hz=4, limit_s=240, trace=True)
            tr = CampLifetimeTracker(w, sample_ticks=sample_ticks)
            w.spawn(1, "lumber_camp", (8, 4))
            v = w.spawn(1, "villager", (5.5, 4.0))
            t = w.resource("wood", (4.5, 4.0), 30)
            tr.observe(w)
            _issue_ok(self, w, {1: [Order(v, "gather", w.resource_handle(1, t))]})
            _step_until_tracked(
                self, w, tr, lambda: w.players[1].totals.get("delivered", [0] * 4)[1] >= 30,
                limit=500, sample_ticks=sample_ticks,
            )
            return tr, tr.summarize(w)

        tr_exact, rep_exact = run_detour(1)
        self.assertEqual(rep_exact["distance_mode"], "exact")
        self.assertTrue(rep_exact["reconciliation"]["ok"], rep_exact["reconciliation"]["errors"])
        exact_trips = [t for t in tr_exact._completed_trips if t.outcome == "delivered"]
        self.assertEqual(len(exact_trips), 3)
        for t in exact_trips:
            self.assertIsNotNone(t.distance_exact)
            self.assertGreater(t.distance_exact, 4.0)
            self.assertGreater(t.distance_exact - t.straight_line_lb, 2.0)

        for st in (4, 10):
            with self.subTest(sample_ticks=st):
                tr_s, rep_s = run_detour(st)
                self.assertEqual(rep_s["distance_mode"], "sampled_lower_bound")
                self.assertTrue(rep_s["reconciliation"]["ok"], rep_s["reconciliation"]["errors"])
                s_trips = [t for t in tr_s._completed_trips if t.outcome == "delivered"]
                self.assertEqual(len(s_trips), len(exact_trips))
                for ex, sm in zip(exact_trips, s_trips):
                    self.assertIsNone(sm.distance_exact)
                    self.assertGreaterEqual(sm.distance_lower_bound, 0.0)
                    self.assertLessEqual(sm.distance_lower_bound, ex.distance_exact + 1e-6)

    def test_readonly_invariant_and_match_non_interference(self):
        # 1) summarize() must never mutate a dirty World.
        w = World(Grid(["." * 6 + "~" + "." * 8] * 8), [Slot(1, age=3)], rules=STD, hz=4, trace=True)
        tr = CampLifetimeTracker(w)
        w.spawn(1, "lumber_camp", (8, 4))
        v = w.spawn(1, "villager", (5.5, 4.0))
        t = w.resource("wood", (4.5, 4.0), 10)
        tr.observe(w)
        _issue_ok(self, w, {1: [Order(v, "gather", w.resource_handle(1, t))]})
        _step_tracked(w, tr, 90)
        self.assertTrue(w._dirty)

        dirty_before = w._dirty
        events_before = len(w.events)
        phys_before = {k: id(val) for k, val in w.passage.physical.items()}
        routes_before = {
            pid: (g.revision, dict(g.solid), set(g.forest), set(g.walkable))
            for pid, g in w.routes.items()
        }
        snap_cs = w.snapshot().checksum()

        rep = tr.summarize(w)
        self.assertEqual(w._dirty, dirty_before)
        self.assertEqual(len(w.events), events_before)
        self.assertEqual({k: id(val) for k, val in w.passage.physical.items()}, phys_before)
        for pid, before in routes_before.items():
            g = w.routes[pid]
            self.assertEqual((g.revision, dict(g.solid), set(g.forest), set(g.walkable)), before)
        self.assertEqual(w.snapshot().checksum(), snap_cs)
        self.assertEqual(rep["schema"], SCHEMA)
        self.assertTrue(rep["reconciliation"]["ok"], rep["reconciliation"]["errors"])
        # Re-check accounting agreement directly.
        acct = accounting_summarize(w)
        self.assertTrue(acct["reconciliation"]["ok"])

        # 2) Normal Match run through run_match_diagnostic must match sim.match.play trace identically.
        cfg = Match(strategies=("boom", "balanced"), limit_s=300)
        diag, mrep, _ = run_match_diagnostic(cfg, seed=9, rules=STD, sample_ticks=1)
        ref = play(cfg, seed=9, rules=STD, trace=True)
        self.assertEqual(mrep["trace"], ref["trace"])
        self.assertEqual(mrep["players"], ref["players"])
        self.assertTrue(diag["reconciliation"]["ok"], diag["reconciliation"]["errors"])

    def test_mirror_equivalence_custom_and_multi_terrain_matches(self):
        # 1) Custom cross-bank detour + 2nd camp horizontal mirror equivalence.
        base_rows = ["......~........"] * 6 + ["..............."] * 2
        width = len(base_rows[0])
        reps = []
        for reverse in (False, True):
            rows = [r[::-1] for r in base_rows] if reverse else list(base_rows)
            mx = (lambda x: width - x) if reverse else (lambda x: x)
            facing = -1 if reverse else 1
            w = World(Grid(rows), [Slot(1, age=3, stock=(0, 200, 0, 0), facing=facing)], rules=STD, hz=4, limit_s=200, trace=True)
            tr = CampLifetimeTracker(w)
            w.spawn(1, "lumber_camp", (mx(8), 4))
            v = w.spawn(1, "villager", (mx(5.5), 4.0))
            b = w.spawn(1, "villager", (mx(2.5), 2.5))
            t = w.resource("wood", (mx(4.5), 4.0), 20)
            tr.observe(w)
            _issue_ok(self, w, {1: [
                Order(v, "gather", w.resource_handle(1, t)),
                Order(b, "build", point=(mx(2), 5), item="lumber_camp"),
            ]})
            _step_tracked(w, tr, 200)
            audit(w)
            reps.append(tr.summarize(w))
        cmp_custom = compare_mirror_diagnostics(reps[0], reps[1], width)
        self.assertTrue(cmp_custom["exact_match"], cmp_custom["first_diffs"])

        # 2) Multi-terrain normal Match mirror checks (open, coast, islands, river landscape).
        cases = (
            ("open", Match(strategies=("boom", "balanced"), limit_s=450), 9, None),
            ("coast", Match(terrain="coast", strategies=("rush", "balanced"), limit_s=450), 9, None),
            ("islands", Match(terrain="islands", strategies=("boom", "balanced"), limit_s=500), 9, None),
            ("river", Match(strategies=("boom", "balanced"), limit_s=450), 11, river_landscape_book()),
        )
        for label, cfg, seed, book in cases:
            with self.subTest(terrain=label):
                fwd, _, w_width = run_match_diagnostic(cfg, seed=seed, rules=STD, book=book, reverse=False, sample_ticks=4)
                rev, _, _ = run_match_diagnostic(cfg, seed=seed, rules=STD, book=book, reverse=True, sample_ticks=4)
                self.assertTrue(fwd["reconciliation"]["ok"], fwd["reconciliation"]["errors"])
                self.assertTrue(rev["reconciliation"]["ok"], rev["reconciliation"]["errors"])
                cmp = compare_mirror_diagnostics(fwd, rev, w_width)
                self.assertTrue(cmp["exact_match"], f"{label}: {cmp['first_diffs']}")

    def test_multi_seat_matches_and_cli_json_output(self):
        # Asymmetric 2v1 and 3-seat FFA normal matches.
        for label, cfg, seed in (
            ("2v1", Match(teams=(7, 7, 3), strategies=("rush", "boom", "balanced"), limit_s=600), 21),
            ("ffa3", Match(teams=(None, None, None), strategies=("balanced", "rush", "boom"), limit_s=600), 22),
        ):
            with self.subTest(mode=label):
                diag, _, _ = run_match_diagnostic(cfg, seed=seed, rules=STD, sample_ticks=4)
                self.assertTrue(diag["reconciliation"]["ok"], diag["reconciliation"]["errors"])
                self.assertEqual(sorted(diag["seats"]), ["1", "2", "3"])
                self.assertEqual(diag["summary"]["return_trips"]["route_integrity"]["illegal_cross_barrier_deliveries"], 0)
                self.assertGreater(diag["summary"]["all_completed_camps"], 0)

        # CLI compact JSON + --output verification.
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "camp_report.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(["--cases", "open_1v1", "--limit-s", "300", "--sample-ticks", "4", "--mirror", "--output", str(out_path)])
            printed = json.loads(buf.getvalue())
            saved = json.loads(out_path.read_text(encoding="utf8"))
            self.assertEqual(printed["schema"], BATCH_SCHEMA)
            self.assertEqual(saved["schema"], BATCH_SCHEMA)
            self.assertTrue(saved["all_reconciled"])
            self.assertTrue(saved["all_mirrors_match"])
            self.assertEqual(saved["run_count"], 1)


if __name__ == "__main__":
    unittest.main()
