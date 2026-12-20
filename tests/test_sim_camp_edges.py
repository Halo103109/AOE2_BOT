"""Edge-case regression tests and independent event-reducer cross-checks for tools/sim_camp_lifetime.py."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Grid, Order, Rules, Slot, World
from sim.match import Match
from tools.sim_camp_lifetime import (
    BATCH_SCHEMA, CAMP_KINDS, CampLifetimeTracker,
    main as cli_main, river_landscape_book, run_match_diagnostic,
)

STD = Rules.load()


def _world(grid: Grid, slots=None, *, limit_s: int = 240, **tracker_kw) -> tuple[World, CampLifetimeTracker]:
    w = World(grid, slots or [Slot(1, age=3, stock=(0, 500, 0, 0))], rules=STD, hz=4, limit_s=limit_s, trace=True)
    return w, CampLifetimeTracker(w, **tracker_kw)


def _issue_ok(tc: unittest.TestCase, w: World, intents: dict[int, list[Order]]) -> None:
    tc.assertEqual([r for r in w.issue(intents) if r[2]], [])


def _step(w: World, tr: CampLifetimeTracker, ticks: int) -> None:
    for _ in range(ticks):
        if w.outcome is not None:
            break
        w.step()
        tr.observe(w)


def _camp(rep: dict, cid: int) -> dict:
    return next(r for r in rep["camps"] if r["camp_id"] == cid)


def _reduce_events(events: list[dict], hz: int) -> tuple[dict[int, dict], int, int]:
    """Pure event-stream reducer independent of CampLifetimeTracker."""
    camp_set = set(CAMP_KINDS)
    camp_res = {r for k in CAMP_KINDS for r in STD.types[k].accepts}
    camps, unfinished, unit_info, ordinals = {}, {}, {}, Counter()
    dels: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    land_trips = 0
    for idx, ev in enumerate(events):
        et, tick, actor = ev.get("event"), ev.get("tick", 0), ev.get("actor", 0)
        if et == "spawn":
            owner, kind = ev["owner"], ev["kind_name"]
            unit_info[actor] = kind
            if kind in camp_set:
                if ev.get("foundation"):
                    unfinished[actor] = "unfinished"
                else:
                    ordinals[(owner, kind)] += 1
                    camps[actor] = (owner, kind, ordinals[(owner, kind)], tick, idx, None)
        elif et == "constructed":
            owner, kind = ev["owner"], ev["kind_name"]
            unfinished.pop(actor, None)
            if kind in camp_set:
                ordinals[(owner, kind)] += 1
                camps[actor] = (owner, kind, ordinals[(owner, kind)], tick, idx, None)
        elif et == "build_cancelled" and actor in unfinished and not ev.get("renewing"):
            unfinished[actor] = "cancelled"
        elif et in ("death", "removed"):
            if actor in camps and camps[actor][5] is None:
                camps[actor] = (*camps[actor][:5], tick)
            if unfinished.get(actor) == "unfinished":
                unfinished[actor] = et
        elif et == "delivery":
            if ev["resource"] in camp_res and STD.types[unit_info.get(actor, "villager")].medium == "land":
                land_trips += 1
            if ev["target"] in camps:
                dels[ev["target"]].append((idx, tick, actor, ev["amount"]))
    out = {}
    for cid, (owner, kind, ordinal, rtick, ridx, rem) in camps.items():
        post = [d for d in dels[cid] if d[0] > ridx]
        out[cid] = {
            "owner": owner, "kind": kind, "ordinal": ordinal, "ready_tick": rtick, "removed_tick": rem,
            "has_delivery": bool(post), "delivery_count": len(post), "delivered_total": sum(d[3] for d in post),
            "deliverer_count": len({d[2] for d in post}), "first_delivery_tick": post[0][1] if post else None,
            "first_delivery_delay_s": round((post[0][1] - rtick) / hz, 6) if post else None,
            "idle_status": "active" if post else ("idle_destroyed" if rem is not None else "idle_end_of_match"),
        }
    return out, len(unfinished), land_trips


class SimCampEdgeTests(unittest.TestCase):
    def test_cli_output_exclusive_and_symlink_guards(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing, target = root / "existing.json", root / "target.json"
            existing.write_text('{"keep":"existing"}\n', encoding="utf8")
            target.write_text('{"keep":"target"}\n', encoding="utf8")
            link, dangling, missing = root / "link.json", root / "dangling.json", root / "never.json"
            link.symlink_to(target)
            dangling.symlink_to(missing)
            for bad_path in (existing, link, dangling):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                    cli_main(["--cases", "open_1v1", "--limit-s", "40", "--output", str(bad_path)])
                self.assertNotEqual(ctx.exception.code, 0)
            self.assertEqual(existing.read_text(encoding="utf8"), '{"keep":"existing"}\n')
            self.assertEqual(target.read_text(encoding="utf8"), '{"keep":"target"}\n')
            self.assertFalse(missing.exists())

            fresh, out = root / "nested" / "fresh.json", io.StringIO()
            with redirect_stdout(out):
                cli_main(["--cases", "open_1v1", "--limit-s", "40", "--sample-ticks", "4", "--output", str(fresh)])
            self.assertEqual(json.loads(fresh.read_text(encoding="utf8"))["schema"], BATCH_SCHEMA)
            self.assertEqual(json.loads(out.getvalue())["schema"], BATCH_SCHEMA)

    def test_simultaneous_completion_first_delivery_and_same_tick_death(self):
        for both_deliver in (True, False):
            w, tr = _world(Grid.plain(24, 14), min_post_window_s=10.0)
            b1, b2 = w.spawn(1, "villager", (3.5, 7.0)), w.spawn(1, "villager", (15.5, 7.0))
            v1, v2 = w.spawn(1, "villager", (6.5, 7.0)), w.spawn(1, "villager", (18.5, 7.0))
            t1, t2 = w.resource("wood", (7.2, 7.0), 10), w.resource("wood", (19.2, 7.0), 10)
            tr.observe(w)
            orders = [Order(v2, "gather", w.resource_handle(1, t2))]
            if both_deliver:
                orders.insert(0, Order(v1, "gather", w.resource_handle(1, t1)))
            _issue_ok(self, w, {1: orders})
            _step(w, tr, 130)
            _issue_ok(self, w, {1: [Order(b1, "build", point=(5, 7), item="lumber_camp"), Order(b2, "build", point=(17, 7), item="lumber_camp")]})
            c1, c2 = sorted(uid for uid, u in w.units.items() if u.kind == "lumber_camp")
            _step(w, tr, 200)
            rep = tr.summarize(w)
            r1, r2 = _camp(rep, c1), _camp(rep, c2)
            self.assertTrue(rep["reconciliation"]["ok"], rep["reconciliation"]["errors"])
            self.assertEqual((r1["ready_tick"], r2["first_delivery_tick"]), (r2["ready_tick"], r2["ready_tick"]))
            if both_deliver:
                self.assertEqual((r1["first_delivery_tick"], r1["delivered_total"], r2["delivered_total"]), (r1["ready_tick"], 10, 10))
                self.assertEqual((r2["prior_worked_before"], r2["prior_deliveries_concurrent"], r2["classification"]), (False, 1, "expansion"))
            else:
                self.assertEqual((r1["first_delivery_tick"], r1["idle_status"], r2["classification_reason"]), (None, "idle_end_of_match", "prior_never_worked"))

        w2, tr2 = _world(Grid.plain(24, 14), min_post_window_s=10.0)
        p1, b, t = w2.spawn(1, "lumber_camp", (5, 7)), w2.spawn(1, "villager", (15.5, 7.0)), w2.resource("wood", (18.5, 7.0), 10)
        tr2.observe(w2)
        _step(w2, tr2, 4)
        _issue_ok(self, w2, {1: [Order(b, "build", point=(17, 7), item="lumber_camp")]})
        p2 = max(w2.units)
        w2.kill(w2.units[p1], 0, "combat")
        tr2.observe(w2)
        _step(w2, tr2, 150)
        _issue_ok(self, w2, {1: [Order(b, "gather", w2.resource_handle(1, t))]})
        _step(w2, tr2, 140)
        self.assertEqual(_camp(tr2.summarize(w2), p2)["classification_reason"], "prior_lost_during_construction")

    def test_unblock_single_trip_transport_transfer_and_cross_river_rebuild(self):
        w, tr = _world(Grid(["." * 8 + "~" + "." * 8] * 8), limit_s=400)
        w.spawn(1, "lumber_camp", (10, 4))
        v, b, t = w.spawn(1, "villager", (6.5, 4.0)), w.spawn(1, "villager", (2.5, 2.5)), w.resource("wood", (6.5, 4.0), 40)
        tr.observe(w)
        _issue_ok(self, w, {1: [Order(v, "gather", w.resource_handle(1, t))]})
        _step(w, tr, 130)
        _issue_ok(self, w, {1: [Order(b, "build", point=(2, 5), item="lumber_camp")]})
        _step(w, tr, 600)
        rep = tr.summarize(w)
        self.assertTrue(rep["reconciliation"]["ok"], rep["reconciliation"]["errors"])
        self.assertEqual((rep["summary"]["return_trips"]["completed_trips"], rep["summary"]["return_trips"]["route_integrity"]["unblocked_by_new_camp_trips"]), (4, 1))

        w_tr, tr_tr = _world(Grid(["." * 7 + "~" * 4 + "." * 9] * 10), limit_s=300)
        old, ship = w_tr.spawn(1, "lumber_camp", (3, 5)), w_tr.spawn(1, "transport", (7.5, 5.0))
        vw, be = w_tr.spawn(1, "villager", (5.5, 5.0)), w_tr.spawn(1, "villager", (13.5, 5.0))
        tw, te = w_tr.resource("wood", (5.5, 4.2), 10), w_tr.resource("wood", (16.5, 5.0), 10)
        tr_tr.observe(w_tr)
        w_tr.kill(w_tr.units[old], 0, "combat")
        tr_tr.observe(w_tr)
        _issue_ok(self, w_tr, {1: [Order(vw, "gather", w_tr.resource_handle(1, tw)), Order(be, "build", point=(15, 5), item="lumber_camp")]})
        east = max(w_tr.units)
        _step(w_tr, tr_tr, 150)
        for order, ticks in ((Order(vw, "board", ship), 40), (Order(ship, "move", point=(10.5, 5.0)), 30), (Order(ship, "unload", point=(11.5, 5.0)), 4)):
            _issue_ok(self, w_tr, {1: [order]})
            _step(w_tr, tr_tr, ticks)
        _issue_ok(self, w_tr, {1: [Order(vw, "gather", w_tr.resource_handle(1, te))]})
        _step(w_tr, tr_tr, 60)
        rep_tr = tr_tr.summarize(w_tr)
        self.assertTrue(rep_tr["reconciliation"]["ok"], rep_tr["reconciliation"]["errors"])
        self.assertEqual((_camp(rep_tr, east)["unblocked_stranded_workers"], rep_tr["summary"]["return_trips"]["route_integrity"]["illegal_cross_barrier_deliveries"]), (0, 0))

        w_rv, tr_rv = _world(Grid(["." * 7 + "~" * 2 + "." * 11] * 10), rebuild_radius=8.0, min_post_window_s=10.0)
        rc1, rc2 = w_rv.spawn(1, "lumber_camp", (5, 5)), w_rv.spawn(1, "lumber_camp", (2, 2))
        v_w, v_e = w_rv.spawn(1, "villager", (3.5, 2.0)), w_rv.spawn(1, "villager", (12.5, 5.0))
        t_w, t_e = w_rv.resource("wood", (4.0, 2.0), 80), w_rv.resource("wood", (13.5, 5.0), 80)
        tr_rv.observe(w_rv)
        _step(w_rv, tr_rv, 1)
        w_rv.kill(w_rv.units[rc1], 0, "combat")
        tr_rv.observe(w_rv)
        _step(w_rv, tr_rv, 1)
        _issue_ok(self, w_rv, {1: [Order(v_w, "gather", w_rv.resource_handle(1, t_w)), Order(v_e, "build", point=(11, 5), item="lumber_camp")]})
        rc3 = max(w_rv.units)
        _step(w_rv, tr_rv, 145)
        _issue_ok(self, w_rv, {1: [Order(v_e, "gather", w_rv.resource_handle(1, t_e))]})
        _step(w_rv, tr_rv, 220)
        r3 = _camp(tr_rv.summarize(w_rv), rc3)
        self.assertEqual((r3["classification"], r3["replaced_prior_ids"]), ("expansion", []))

    def test_multiseat_melee_and_source_switch_after_destruction(self):
        slots = [Slot(1, team=1, age=3, stock=(500, 600, 0, 0)), Slot(2, team=2, age=3, stock=(500, 600, 0, 0)), Slot(3, team=1, age=3, stock=(0, 300, 0, 0))]
        w, tr = _world(Grid.plain(28, 16), slots, limit_s=300, min_post_window_s=10.0)
        tc1, tc2 = w.spawn(1, "town_center", (4, 4)), w.spawn(1, "town_center", (4, 12))
        lc1, mc1 = w.spawn(1, "lumber_camp", (10, 4)), w.spawn(1, "mining_camp", (10, 12))
        v1, b1 = w.spawn(1, "villager", (11.5, 4.0)), w.spawn(1, "villager", (16.5, 12.0))
        s2_b, raider = w.spawn(2, "villager", (8.5, 12.0)), w.spawn(2, "knight", (20.5, 4.0))
        s3_mc, s3_v = w.spawn(3, "mining_camp", (24, 12)), w.spawn(3, "villager", (22.5, 12.0))
        t1, g1 = w.resource("wood", (12.2, 4.0), 30), w.resource("gold", (11.5, 11.0), 30)
        st1, g3 = w.resource("stone", (19.2, 12.0), 30), w.resource("gold", (22.0, 12.0), 20)
        tr.observe(w)
        _issue_ok(self, w, {1: [Order(v1, "gather", w.resource_handle(1, t1)), Order(tc2, "train", item="villager")], 3: [Order(s3_v, "gather", w.resource_handle(3, g3))]})
        _step(w, tr, 90)
        for victim in (tc1, lc1, mc1):
            w.kill(w.units[victim], raider, "combat")
        tr.observe(w)
        _issue_ok(self, w, {1: [Order(v1, "gather", w.resource_handle(1, g1)), Order(b1, "build", point=(18, 12), item="mining_camp")], 2: [Order(s2_b, "build", point=(10, 12), item="mining_camp")]})
        s1_mc2 = max(uid for uid, u in w.units.items() if u.owner == 1 and u.kind == "mining_camp")
        s2_mc1 = max(uid for uid, u in w.units.items() if u.owner == 2 and u.kind == "mining_camp")
        _step(w, tr, 150)
        _issue_ok(self, w, {1: [Order(b1, "gather", w.resource_handle(1, st1))]})
        _step(w, tr, 200)
        rep = tr.summarize(w)
        self.assertTrue(rep["reconciliation"]["ok"], rep["reconciliation"]["errors"])
        self.assertEqual((_camp(rep, s1_mc2)["classification"], _camp(rep, s1_mc2)["replaced_prior_ids"], _camp(rep, s1_mc2)["delivered_by_resource"].get("stone", 0)), ("rebuild", [mc1], 10))
        self.assertEqual((_camp(rep, s2_mc1)["classification"], _camp(rep, s3_mc)["delivered_by_resource"].get("gold", 0)), ("initial_camp", 20))
        self.assertTrue(w.players[1].totals["delivered"][1] > 0 and w.players[1].totals["delivered"][2] > 0)

    def test_short_match_independent_event_reducer_crosscheck(self):
        cases = (
            ("open_1v1", Match(strategies=("boom", "balanced"), limit_s=450), 9, None),
            ("river_1v1", Match(strategies=("boom", "balanced"), limit_s=450), 11, river_landscape_book()),
            ("two_vs_one", Match(teams=(7, 7, 3), strategies=("rush", "boom", "balanced"), limit_s=450), 21, None),
            ("ffa3", Match(teams=(None, None, None), strategies=("balanced", "rush", "boom"), limit_s=450), 22, None),
        )
        for label, cfg, seed, book in cases:
            with self.subTest(case=label):
                diag, mrep, _ = run_match_diagnostic(cfg, seed=seed, rules=STD, book=book, sample_ticks=1)
                self.assertTrue(diag["reconciliation"]["ok"], diag["reconciliation"]["errors"])
                self.assertEqual(diag["summary"]["return_trips"]["route_integrity"]["illegal_cross_barrier_deliveries"], 0)
                red_camps, red_unfin, red_trips = _reduce_events(mrep["trace"], cfg.hz)
                got_camps = {c["camp_id"]: c for c in diag["camps"]}
                self.assertEqual((set(got_camps), diag["summary"]["unfinished_camp_foundations"], diag["summary"]["return_trips"]["completed_trips"]), (set(red_camps), red_unfin, red_trips))
                for cid, expected in red_camps.items():
                    for key, val in expected.items():
                        self.assertEqual(got_camps[cid][key], val, f"{label} camp {cid}.{key}")


if __name__ == "__main__":
    unittest.main()
