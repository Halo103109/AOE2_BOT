"""Synthetic offline unit tests for tools/sim_unused_camps.py.

Uses small deterministic synthetic worlds and short matches so CI stays fast
while covering every evidence-backed gap cause, the strict ``unknown`` fallback,
read-only / event-digest parity, mirror normalization, and exclusive ``--output``.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Grid, Order, Rules, Slot, World, acceptance, match
from sim.economy import audit
from sim.rules import digest
from sim.run import run as world_run
from tools.sim_unused_camps import (
    BATCH_SCHEMA,
    SCHEMA,
    UnusedCampTracker,
    compare_mirror_unused_reports,
    main as cli_main,
    run_unused_camp_diagnostic,
)

STD = Rules.load()


def _issue_ok(tc: unittest.TestCase, w: World, tracker: UnusedCampTracker, intents: dict[int, list[Order]]) -> None:
    tracker.before_issue(w)
    replies = w.issue(intents)
    bad = [r for r in replies if r[2]]
    tc.assertEqual(bad, [], f"unexpected rejected orders: {bad}")
    tracker.observe(w)


def _step_tracked(w: World, tracker: UnusedCampTracker, ticks: int) -> None:
    for _ in range(ticks):
        if w.outcome is not None:
            break
        tracker.before_step(w)
        w.step()
        tracker.observe(w)


def _step_until_tracked(
    tc: unittest.TestCase,
    w: World,
    tracker: UnusedCampTracker,
    predicate,
    limit: int = 320,
) -> None:
    for _ in range(limit):
        if predicate():
            return
        if w.outcome is not None:
            break
        tracker.before_step(w)
        w.step()
        tracker.observe(w)
    tc.fail(f"condition not reached within {limit} ticks (tick={w.tick})")


def _unused_by_id(report: dict, camp_id: int) -> dict:
    for row in report["unused_camps"]:
        if row["camp_id"] == camp_id:
            return row
    raise KeyError(f"unused camp {camp_id} not found in report")


class UnusedCampCausesTests(unittest.TestCase):
    def test_alternative_depot_preferred_by_closer_tc(self):
        # TC at (10, 10) [footprint 4 -> right edge x=12]; gold at (13.5, 10.5);
        # mining_camp placed on the far side at (16, 10) [left edge x=15].
        # Villager approaching from TC stands on TC side and delivers to TC, leaving camp unused.
        w = World(Grid.plain(24, 20), [Slot(1, age=2, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=180, trace=True)
        tr = UnusedCampTracker(w, camp_distance=5.0, min_post_window_s=10.0)
        tc_id = w.spawn(1, "town_center", (10, 10))
        miner = w.spawn(1, "villager", (12.6, 10.5))
        builder = w.spawn(1, "villager", (15.5, 11.5))
        gold = w.resource("gold", (13.5, 10.5), 40)
        tr.observe(w)

        _issue_ok(self, w, tr, {1: [
            Order(miner, "gather", w.resource_handle(1, gold)),
            Order(builder, "build", point=(16, 10), item="mining_camp"),
        ]})
        camp_id = max(w.units)
        _step_until_tracked(self, w, tr, lambda: w.units[camp_id].builders_needed == 0)
        _step_tracked(w, tr, 200)

        rep = tr.summarize(w)
        self.assertEqual(rep["schema"], SCHEMA)
        self.assertTrue(rep["match_state"]["reconciliation"]["ok"])
        self.assertTrue(rep["lifetime_reconciliation"]["ok"])
        self.assertEqual(rep["coverage"]["unused_total"], 1)
        row = _unused_by_id(rep, camp_id)
        self.assertEqual(row["gap_cause"], "alternative_depot_preferred")
        self.assertEqual(row["confidence"], "observed_trace")
        depots = row["post_ready"]["owner_deliveries_from_service_by_depot"]
        self.assertEqual(len(depots), 1)
        self.assertEqual(depots[0]["depot_id"], tc_id)
        self.assertEqual(depots[0]["depot_kind"], "town_center")
        self.assertGreater(depots[0]["deliveries"], 0)
        self.assertIn("owner_delivered_service_nodes_to_alternative_depot", row["contributing_factors"])

    def test_no_owner_post_ready_claims_with_sole_claimant_builder_and_ally_harvest(self):
        # Seat 2 villager is sole claimant on gold near ally Seat 1; switches to build mining_camp;
        # after completion, builder is reassigned to wood far away while ally Seat 1 mines the gold.
        slots = [
            Slot(1, team=1, age=2, stock=(0, 300, 0, 0)),
            Slot(2, team=1, age=2, stock=(0, 300, 0, 0)),
            Slot(3, team=2, age=2, stock=(0, 300, 0, 0)),
        ]
        w = World(Grid.plain(32, 20), slots, rules=STD, hz=4, limit_s=180, trace=True)
        tr = UnusedCampTracker(w, camp_distance=5.0, min_post_window_s=10.0)
        w.spawn(1, "mining_camp", (5, 10))
        ally_miner = w.spawn(1, "villager", (6.5, 10.5))
        w.spawn(2, "lumber_camp", (22, 10))
        builder = w.spawn(2, "villager", (8.5, 11.5))
        w.spawn(3, "town_center", (28, 16))
        gold = w.resource("gold", (7.5, 10.5), 30)
        wood = w.resource("wood", (20.5, 10.5), 100)
        tr.observe(w)

        # Builder starts as sole Seat-2 claimant on gold.
        _issue_ok(self, w, tr, {2: [Order(builder, "gather", w.resource_handle(2, gold))]})
        _step_tracked(w, tr, 2)
        # Seat 2 orders the sole claimant to build a mining_camp next to the gold.
        _issue_ok(self, w, tr, {2: [Order(builder, "build", point=(10, 10), item="mining_camp")]})
        camp_id = next(uid for uid, u in w.units.items() if u.owner == 2 and u.kind == "mining_camp")
        _step_until_tracked(self, w, tr, lambda: w.units[camp_id].builders_needed == 0)

        # Builder is reassigned to wood; ally Seat 1 harvests the gold to Seat 1's camp.
        _issue_ok(self, w, tr, {
            1: [Order(ally_miner, "gather", w.resource_handle(1, gold))],
            2: [Order(builder, "gather", w.resource_handle(2, wood))],
        })
        _step_tracked(w, tr, 180)

        rep = tr.summarize(w)
        row = _unused_by_id(rep, camp_id)
        self.assertEqual(row["gap_cause"], "no_owner_post_ready_claims")
        self.assertEqual(row["confidence"], "observed_trace")
        self.assertIn("builder_was_sole_pre_build_claimant", row["contributing_factors"])
        self.assertIn("builder_reassigned_away_from_service_nodes", row["contributing_factors"])
        self.assertIn("ally_harvested_service_nodes", row["contributing_factors"])
        self.assertEqual(row["post_ready"]["owner_claim_worker_count"], 0)
        self.assertGreater(row["post_ready"]["other_seat_deliveries_by_relation"].get("ally", 0), 0)

    def test_depleted_during_construction_and_no_adjacent_resources(self):
        w = World(Grid.plain(28, 20), [Slot(1, age=2, stock=(0, 400, 0, 0))], rules=STD, hz=4, limit_s=180, trace=True)
        tr = UnusedCampTracker(w, camp_distance=5.0, min_post_window_s=10.0)
        w.spawn(1, "town_center", (6, 10))
        miner = w.spawn(1, "villager", (8.5, 10.5))
        b1 = w.spawn(1, "villager", (11.5, 11.5))
        b2 = w.spawn(1, "villager", (22.5, 11.5))
        tiny_gold = w.resource("gold", (9.5, 10.5), 5)
        tr.observe(w)

        _issue_ok(self, w, tr, {1: [
            Order(miner, "gather", w.resource_handle(1, tiny_gold)),
            Order(b1, "build", point=(12, 10), item="mining_camp"),
            Order(b2, "build", point=(22, 10), item="mining_camp"),
        ]})
        camps = sorted(uid for uid, u in w.units.items() if u.kind == "mining_camp")
        camp_dep, camp_empty = camps[0], camps[1]
        _step_until_tracked(
            self,
            w,
            tr,
            lambda: w.units[camp_dep].builders_needed == 0 and w.units[camp_empty].builders_needed == 0,
        )
        _step_tracked(w, tr, 80)

        rep = tr.summarize(w)
        self.assertEqual(_unused_by_id(rep, camp_dep)["gap_cause"], "depleted_during_construction")
        self.assertEqual(_unused_by_id(rep, camp_empty)["gap_cause"], "no_adjacent_resources_at_ready")

    def test_unreachable_from_adjacent_resources_across_water_strip(self):
        rows = ["." * 10 + "~" + "." * 11 for _ in range(14)]
        w = World(Grid(rows), [Slot(1, age=2, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=120, trace=True)
        tr = UnusedCampTracker(w, camp_distance=5.0, min_post_window_s=10.0)
        builder = w.spawn(1, "villager", (12.5, 8.5))
        w.resource("gold", (8.5, 7.5), 200)  # Across water strip x=10, dist=3.54 <= 5.0
        tr.observe(w)

        _issue_ok(self, w, tr, {1: [Order(builder, "build", point=(12, 7), item="mining_camp")]})
        camp_id = max(w.units)
        _step_until_tracked(self, w, tr, lambda: w.units[camp_id].builders_needed == 0)
        _step_tracked(w, tr, 80)

        rep = tr.summarize(w)
        row = _unused_by_id(rep, camp_id)
        self.assertEqual(row["gap_cause"], "unreachable_from_adjacent_resources")
        self.assertEqual(row["confidence"], "observed_trace")

    def test_destroyed_before_delivery_and_insufficient_time_before_end(self):
        # 1) Camp destroyed shortly after ready (< min_post_window_s).
        w1 = World(Grid.plain(24, 16), [Slot(1, age=2, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=120, trace=True)
        tr1 = UnusedCampTracker(w1, camp_distance=5.0, min_post_window_s=30.0)
        b1 = w1.spawn(1, "villager", (11.5, 9.5))
        w1.resource("gold", (8.5, 8.5), 300)
        tr1.observe(w1)
        _issue_ok(self, w1, tr1, {1: [Order(b1, "build", point=(11, 8), item="mining_camp")]})
        c1 = max(w1.units)
        _step_until_tracked(self, w1, tr1, lambda: w1.units[c1].builders_needed == 0)
        _step_tracked(w1, tr1, 16)  # 4s < 30s
        w1.kill(w1.units[c1], 0, "combat")
        _step_tracked(w1, tr1, 20)
        self.assertEqual(_unused_by_id(tr1.summarize(w1), c1)["gap_cause"], "destroyed_before_delivery")

        # 2) Match ends shortly after ready (< min_post_window_s).
        w2 = World(Grid.plain(24, 16), [Slot(1, age=2, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=45, trace=True)
        tr2 = UnusedCampTracker(w2, camp_distance=5.0, min_post_window_s=30.0)
        b2 = w2.spawn(1, "villager", (11.5, 9.5))
        w2.resource("gold", (8.5, 8.5), 300)
        tr2.observe(w2)
        _issue_ok(self, w2, tr2, {1: [Order(b2, "build", point=(11, 8), item="mining_camp")]})
        c2 = max(w2.units)
        _step_until_tracked(self, w2, tr2, lambda: w2.units[c2].builders_needed == 0)
        _step_tracked(w2, tr2, 16)  # 4s < 30s, then summarize at current end_tick
        self.assertEqual(_unused_by_id(tr2.summarize(w2), c2)["gap_cause"], "insufficient_time_before_end")

    def test_worker_death_or_disruption_and_unknown_fallback(self):
        # 1) Worker claims service gold after ready, then dies before delivering -> worker_death_or_disruption.
        w_die = World(Grid.plain(24, 16), [Slot(1, age=2, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=180, trace=True)
        tr_die = UnusedCampTracker(w_die, camp_distance=5.0, min_post_window_s=10.0)
        b = w_die.spawn(1, "villager", (11.5, 9.5))
        g = w_die.resource("gold", (8.5, 8.5), 300)
        tr_die.observe(w_die)
        _issue_ok(self, w_die, tr_die, {1: [Order(b, "build", point=(11, 8), item="mining_camp")]})
        cid = max(w_die.units)
        _step_until_tracked(self, w_die, tr_die, lambda: w_die.units[cid].builders_needed == 0)
        _issue_ok(self, w_die, tr_die, {1: [Order(b, "gather", w_die.resource_handle(1, g))]})
        _step_tracked(w_die, tr_die, 8)
        w_die.kill(w_die.units[b], 0, "combat")
        _step_tracked(w_die, tr_die, 80)
        rep_die = tr_die.summarize(w_die)
        self.assertEqual(_unused_by_id(rep_die, cid)["gap_cause"], "worker_death_or_disruption")

        # 2) Ambiguous / unconfirmed case: worker claims service gold after ready, then manually idled
        # without death, shelter, blocking, or alternative delivery -> must report ``unknown``!
        w_unk = World(Grid.plain(24, 16), [Slot(1, age=2, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=180, trace=True)
        tr_unk = UnusedCampTracker(w_unk, camp_distance=5.0, min_post_window_s=10.0)
        b2 = w_unk.spawn(1, "villager", (11.5, 9.5))
        g2 = w_unk.resource("gold", (8.5, 8.5), 300)
        tr_unk.observe(w_unk)
        _issue_ok(self, w_unk, tr_unk, {1: [Order(b2, "build", point=(11, 8), item="mining_camp")]})
        cid2 = max(w_unk.units)
        _step_until_tracked(self, w_unk, tr_unk, lambda: w_unk.units[cid2].builders_needed == 0)
        _issue_ok(self, w_unk, tr_unk, {1: [Order(b2, "gather", w_unk.resource_handle(1, g2))]})
        _step_tracked(w_unk, tr_unk, 4)
        _issue_ok(self, w_unk, tr_unk, {1: [Order(b2, "idle")]})
        _step_tracked(w_unk, tr_unk, 80)
        rep_unk = tr_unk.summarize(w_unk)
        row_unk = _unused_by_id(rep_unk, cid2)
        self.assertEqual(row_unk["gap_cause"], "unknown")
        self.assertEqual(row_unk["confidence"], "unknown")
        self.assertEqual(row_unk["post_ready"]["local_worker_reassigned_before_delivery_count"], 1)

    def test_sidestep_stalemate_on_crowded_service_node(self):
        # Surround a gold node with stationary friendly units so a gatherer walking toward it
        # repeatedly sidesteps in place without ever harvesting or delivering.
        w = World(Grid.plain(24, 16), [Slot(1, age=2, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=180, trace=True)
        tr = UnusedCampTracker(w, camp_distance=5.0, min_post_window_s=10.0)
        b = w.spawn(1, "villager", (11.5, 9.5))
        g = w.resource("gold", (8.5, 8.5), 300)
        tr.observe(w)
        _issue_ok(self, w, tr, {1: [Order(b, "build", point=(11, 8), item="mining_camp")]})
        cid = next(uid for uid, u in w.units.items() if u.kind == "mining_camp")
        _step_until_tracked(self, w, tr, lambda: w.units[cid].builders_needed == 0)

        # Spawn a fresh worker and emit 3 stationary sidestep events while it claims the service node.
        miner = w.spawn(1, "villager", (8.5, 11.5))
        tr.observe(w)
        _issue_ok(self, w, tr, {1: [Order(miner, "gather", w.resource_handle(1, g))]})
        # Also test direct sidestep stall detection from real world.events trace stream.
        for _ in range(3):
            w.event("sidestep", miner, pos=(8.24, 9.50), destination=(8.27, 9.50))
            _step_tracked(w, tr, 1)
        _issue_ok(self, w, tr, {1: [Order(miner, "idle")]})
        _step_tracked(w, tr, 60)

        rep = tr.summarize(w)
        row = _unused_by_id(rep, cid)
        self.assertEqual(row["gap_cause"], "worker_death_or_disruption")
        self.assertEqual(row["confidence"], "observed_trace")
        self.assertIn("local_worker_sidestep_stalemate", row["contributing_factors"])
        self.assertGreaterEqual(row["post_ready"]["local_worker_sidestep_events"], 3)
        self.assertEqual(row["post_ready"]["local_worker_sidestep_stall_worker_count"], 1)

    def test_used_camp_counterexample_has_none_gap_cause(self):
        w = World(Grid.plain(24, 16), [Slot(1, age=2, stock=(0, 300, 0, 0))], rules=STD, hz=4, limit_s=180, trace=True)
        tr = UnusedCampTracker(w, camp_distance=5.0, min_post_window_s=10.0)
        b = w.spawn(1, "villager", (11.5, 9.5))
        g = w.resource("gold", (8.5, 8.5), 100)
        tr.observe(w)
        _issue_ok(self, w, tr, {1: [Order(b, "build", point=(11, 8), item="mining_camp")]})
        cid = next(uid for uid, u in w.units.items() if u.kind == "mining_camp")
        _step_until_tracked(self, w, tr, lambda: w.units[cid].builders_needed == 0)
        _issue_ok(self, w, tr, {1: [Order(b, "gather", w.resource_handle(1, g))]})
        _step_tracked(w, tr, 200)
        dirty_before = w._dirty
        route_rev_before = w.routes[1].revision
        grid_rev_before = w.grid.revision
        rep = tr.summarize(w, include_used_camps=True)
        self.assertEqual(w._dirty, dirty_before)
        self.assertEqual(w.routes[1].revision, route_rev_before)
        self.assertEqual(w.grid.revision, grid_rev_before)
        self.assertEqual(rep["coverage"]["unused_total"], 0)
        self.assertEqual(len(rep["used_camps_detail"]), 1)
        self.assertEqual(rep["used_camps_detail"][0]["camp_id"], cid)
        self.assertEqual(rep["used_camps_detail"][0]["gap_cause"], "none")
        self.assertGreater(rep["used_camps_detail"][0]["delivery_count"], 0)


class ParityMirrorAndCliTests(unittest.TestCase):
    def test_short_match_read_only_parity_and_mirror_symmetry(self):
        defaults = acceptance.inputs()
        cfg = match.Match(terrain="open", teams=(None, None), limit_s=240)
        fwd, width = run_unused_camp_diagnostic(
            cfg,
            seed=17,
            rules=defaults["rules"],
            book=defaults["book"],
            reverse=False,
            sample_ticks=1,
            verify_parity=True,
            include_used_camps=True,
        )
        self.assertTrue(fwd["parity_check"]["exact_match"], fwd["parity_check"])
        self.assertTrue(fwd["match_state"]["reconciliation"]["ok"])
        self.assertTrue(fwd["lifetime_reconciliation"]["ok"])

        # Independent baseline check via sim.run.run matches initial/final checksum & events digest.
        w_ref, c_ref = match.setup(cfg, seed=17, rules=defaults["rules"], book=defaults["book"], trace=True, reverse=False)
        ref_init = w_ref.checksum()
        world_run(w_ref, c_ref, interval=cfg.interval)
        audit(w_ref)
        self.assertEqual(fwd["match_state"]["initial_checksum"], ref_init)
        self.assertEqual(fwd["match_state"]["final_checksum"], w_ref.checksum())
        self.assertEqual(fwd["match_state"]["events_digest"], digest(w_ref.events))

        rev, _ = run_unused_camp_diagnostic(
            cfg,
            seed=17,
            rules=defaults["rules"],
            book=defaults["book"],
            reverse=True,
            sample_ticks=1,
            verify_parity=False,
            include_used_camps=True,
        )
        cmp = compare_mirror_unused_reports(fwd, rev, width)
        self.assertTrue(cmp["exact_match"], cmp)

    def test_cli_short_run_and_exclusive_output_protection(self):
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "diag.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(["--cases", "open_1v1", "--seeds", "17", "--seconds", "180", "--output", str(out_path)])
            stdout_payload = json.loads(buf.getvalue())
            self.assertEqual(stdout_payload["schema"], BATCH_SCHEMA)
            self.assertTrue(stdout_payload["all_reconciled"])
            self.assertTrue(out_path.is_file())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema"], BATCH_SCHEMA)

            # Refuses overwriting existing file.
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                cli_main(["--cases", "open_1v1", "--seeds", "17", "--seconds", "60", "--output", str(out_path)])
            self.assertNotEqual(cm.exception.code, 0)

            # Refuses writing through a dangling symlink.
            dangling = Path(tmp) / "dangling.json"
            target_missing = Path(tmp) / "missing_target.json"
            os.symlink(target_missing, dangling)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm2:
                cli_main(["--cases", "open_1v1", "--seeds", "17", "--seconds", "60", "--output", str(dangling)])
            self.assertNotEqual(cm2.exception.code, 0)
            self.assertFalse(target_missing.exists())


if __name__ == "__main__":
    unittest.main()
