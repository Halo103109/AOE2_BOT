"""Offline tests for tools.sim_town_guard (View-only pluggable town-fire guard)."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Order, Rules, View
from sim.model import Contact, Own
from sim.run import run
from tools.sim_town_guard import (
    ARMS,
    SCENARIOS,
    Raider,
    TownGuard,
    build_scene,
    evaluate,
    main,
    tactics_plug,
)


class TownGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def test_melee_guard_does_not_chase_boats_instead_of_safe_workers(self):
        unit = Own(7, "knight", (10., 10.), 100., Order(7, "idle"), 0, 0, 0, True, (), 0, "")
        boat = Contact(8, 2, "fishing_ship", (11., 10.), 60., 0, True)
        worker = Contact(9, 2, "villager", (12., 10.), 40., 0, True)
        bait = Contact(10, 2, "villager", (25., 10.), 40., 0, True)
        fort = Contact(11, 2, "town_center", (26., 10.), 2400., 0, True)
        for target, contacts, expected in (
            (boat, (boat,), Order(7, "guard")),
            (boat, (boat, worker), Order(7, "attack", 9)),
            (bait, (boat, bait, fort), Order(7, "guard")),
            (bait, (boat, bait, fort, worker), Order(7, "attack", 9)),
        ):
            with self.subTest(target=target.id, visible=len(contacts)):
                view = View(0, 4, 1, (1,), (0, 0, 0, 0), 3, 1, 20, (), (unit,), contacts, (), ())
                guard = TownGuard(lambda v: (Order(7, "attack", target.id),), self.rules)
                self.assertEqual(guard(view), (expected,))

    def test_single_controller_across_all_conflicting_conditions(self):
        """One unmodified TownGuard configuration handles all six opposing conditions."""
        results = {sc: evaluate(sc, seed=0, reverse=False, rules=self.rules) for sc in SCENARIOS}
        for sc, row in results.items():
            for arm in ARMS:
                self.assertEqual(row["arms"][arm]["rejected"], 0, (sc, arm))

        # 1. outer_safe: kill safe outer villager, avoid visible TC, unlike raw and passive retreat
        r = results["outer_safe"]
        self.assertIsNone(r["guard_failure"])
        self.assertEqual(r["arms"]["guard"]["worker_kills"], 1)
        self.assertEqual(r["arms"]["guard"]["knight_deaths"], 0)
        self.assertEqual(r["arms"]["guard"]["tc_damage"], 0)
        self.assertGreater(r["arms"]["raw"]["tc_damage"], 0)
        self.assertEqual(r["arms"]["retreat"]["worker_kills"], 0)
        self.assertEqual(r["arms"]["retreat"]["never_engaged"], 1)
        self.assertEqual(r["arms"]["retreat"]["missed_kills"], 1)

        # 2. near_bait: early retreat & regroup with 0 TC damage vs raw wipe
        r = results["near_bait"]
        self.assertIsNone(r["guard_failure"])
        self.assertEqual(r["arms"]["raw"]["knight_deaths"], 2)
        self.assertEqual(r["arms"]["guard"]["knight_deaths"], 0)
        self.assertEqual(r["arms"]["guard"]["tc_damage"], 0)
        self.assertTrue(r["arms"]["guard"]["regrouped"])

        # 3. hidden_fire: first unseen hit triggers retreat & regroup; 0 deaths vs raw wipe
        r = results["hidden_fire"]
        self.assertIsNone(r["guard_failure"])
        self.assertEqual(r["arms"]["raw"]["knight_deaths"], 2)
        self.assertEqual(r["arms"]["guard"]["knight_deaths"], 0)
        self.assertLess(r["arms"]["guard"]["tc_damage"], r["arms"]["raw"]["tc_damage"])
        self.assertGreater(r["arms"]["guard"]["tc_damage"], 0)
        self.assertIn("unseen_fire", r["arms"]["guard"]["triggers"])
        self.assertTrue(r["arms"]["guard"]["regrouped"])

        # 4. no_defense: no false retreat, kills both workers cleanly; retreat pays full cost
        r = results["no_defense"]
        self.assertIsNone(r["guard_failure"])
        self.assertEqual(r["arms"]["guard"]["worker_kills"], 2)
        self.assertEqual(r["arms"]["guard"]["knight_deaths"], 0)
        self.assertEqual(r["arms"]["guard"]["triggers"], [])
        self.assertEqual(r["arms"]["retreat"]["missed_kills"], 2)
        self.assertEqual(r["arms"]["retreat"]["missed_damage"], 50)

        # 5. empty_tc: preserved false-caution failure due to unobservable enemy garrison
        r = results["empty_tc"]
        self.assertEqual(r["guard_failure"], "false_caution_unobservable_empty_tc")
        self.assertEqual(r["arms"]["raw"]["worker_kills"], 1)
        self.assertEqual(r["arms"]["raw"]["tc_damage"], 0)
        self.assertEqual(r["arms"]["guard"]["worker_kills"], 0)
        self.assertEqual(r["arms"]["guard"]["never_engaged"], 1)
        self.assertEqual(r["arms"]["guard"]["missed_kills"], 1)

        # 6. re_harass: retreat -> regroup -> re-engage outer worker with 0 TC damage
        r = results["re_harass"]
        self.assertIsNone(r["guard_failure"])
        self.assertGreater(r["arms"]["raw"]["tc_damage"], 0)
        self.assertEqual(r["arms"]["guard"]["worker_kills"], 1)
        self.assertEqual(r["arms"]["guard"]["knight_deaths"], 0)
        self.assertEqual(r["arms"]["guard"]["tc_damage"], 0)
        self.assertTrue(r["arms"]["guard"]["regrouped"])
        self.assertTrue(r["arms"]["guard"]["re_engaged"])
        self.assertEqual(r["arms"]["retreat"]["worker_kills"], 0)

    def test_view_isolation_no_hidden_peek_and_bounded_memory(self):
        """Identical Views produce identical orders; unseen-fire trigger sees no TC."""
        # A. hidden_fire vs no_defense share identical Views until first hidden hit
        wh, rally_h, patrol_h, def_h = build_scene("hidden_fire", seed=1, rules=self.rules)
        wn, rally_n, patrol_n, def_n = build_scene("no_defense", seed=1, rules=self.rules)
        self.assertEqual(wh.observe(1), wn.observe(1))
        gh = TownGuard(Raider(patrol_h), self.rules, rally=rally_h, max_hazards=4)
        gn = TownGuard(Raider(patrol_n), self.rules, rally=rally_n, max_hazards=4)
        hist_h, hist_n = [], []
        first_unseen_view = None

        def wrap(ctrl, log, capture_unseen=False):
            def fn(view):
                nonlocal first_unseen_view
                self.assertIsInstance(view, View)
                before = len(ctrl.triggers)
                orders = ctrl(view)
                log.append((view.tick, orders))
                if capture_unseen and len(ctrl.triggers) > before and first_unseen_view is None:
                    first_unseen_view = view
                self.assertLessEqual(len(ctrl.hazards), ctrl.max_hazards)
                self.assertLessEqual(len(ctrl.triggers), ctrl.max_hazards)
                self.assertLessEqual(len(ctrl.prev_hp), 2)
                return orders
            return fn

        run(wh, {1: wrap(gh, hist_h, True), 2: def_h}, interval=0.5)
        run(wn, {1: wrap(gn, hist_n), 2: def_n}, interval=0.5)
        self.assertIsNotNone(first_unseen_view)
        # At the exact trigger tick, enemy TC is neither visible nor in memory
        seen_tcs = [c for c in (*first_unseen_view.visible, *first_unseen_view.memory) if c.kind == "town_center"]
        self.assertEqual(seen_tcs, [])
        trigger_tick = first_unseen_view.tick
        self.assertGreater(trigger_tick, 0)
        # Strictly identical orders on every step before the first unseen hit
        pre_h = [(t, o) for t, o in hist_h if t < trigger_tick]
        pre_n = [(t, o) for t, o in hist_n if t < trigger_tick]
        self.assertEqual(pre_h, pre_n)

        # B. near_bait vs empty_tc share identical Views -> TownGuard never peeks at garrison
        wb, rally_b, patrol_b, def_b = build_scene("near_bait", seed=2, rules=self.rules)
        we, rally_e, patrol_e, def_e = build_scene("empty_tc", seed=2, rules=self.rules)
        self.assertEqual(wb.observe(1), we.observe(1))
        gb = TownGuard(Raider(patrol_b), self.rules, rally=rally_b)
        ge = TownGuard(Raider(patrol_e), self.rules, rally=rally_e)
        log_b, log_e = [], []
        run(wb, {1: wrap(gb, log_b), 2: def_b}, interval=0.5)
        run(we, {1: wrap(ge, log_e), 2: def_e}, interval=0.5)
        self.assertEqual(log_b, log_e)

    def test_mirror_invariance_and_multiseed_stability(self):
        """Side-swap (reverse=False/True) produces identical outcomes across seeds."""
        for sc in SCENARIOS:
            for seed in (0, 1, 2, 3):
                with self.subTest(scenario=sc, seed=seed):
                    left = evaluate(sc, seed=seed, reverse=False, rules=self.rules)
                    right = evaluate(sc, seed=seed, reverse=True, rules=self.rules)
                    self.assertEqual(left["guard_failure"], right["guard_failure"])
                    if sc == "empty_tc":
                        self.assertEqual(left["guard_failure"], "false_caution_unobservable_empty_tc")
                    else:
                        self.assertIsNone(left["guard_failure"])
                    for arm in ARMS:
                        a = {k: v for k, v in left["arms"][arm].items() if k != "final"}
                        b = {k: v for k, v in right["arms"][arm].items() if k != "final"}
                        self.assertEqual(a, b)

    def test_tools_sim_tactics_forward_tc_plugin_and_auto_rally(self):
        """Same TownGuard plugs directly onto tools.sim_tactics forward_tc (both sides)."""
        for active in (True, False):
            left = tactics_plug(active=active, seed=0, reverse=False, rules=self.rules)
            right = tactics_plug(active=active, seed=0, reverse=True, rules=self.rules)
            for arm in ("raw", "guard"):
                a = {k: v for k, v in left["arms"][arm].items() if k != "final"}
                b = {k: v for k, v in right["arms"][arm].items() if k != "final"}
                self.assertEqual(a, b, (active, arm))
                self.assertEqual(a["rejected"], 0)
            self.assertEqual(left["arms"]["guard"]["knight_deaths"], 0)
            self.assertEqual(left["arms"]["guard"]["tc_damage"], 0)
            self.assertGreater(left["arms"]["raw"]["tc_damage"], 0)
            if active:
                # Guard flanks the live-built forward TC to kill both safe home workers
                self.assertEqual(left["arms"]["guard"]["worker_kills"], 2)
            else:
                self.assertEqual(left["arms"]["raw"]["knight_deaths"], 1)

        # Auto-rally (rally=None) anchors safely from initial own positions
        w, _, patrol, defender = build_scene("near_bait", seed=0, rules=self.rules)
        ctrl = TownGuard(Raider(patrol), self.rules)
        run(w, {1: ctrl, 2: defender}, interval=0.5)
        self.assertIsNotNone(ctrl.rally)
        self.assertEqual(w.losses[1, "knight"], 0)
        self.assertEqual(sum(e["event"] == "rejected" for e in w.events), 0)

        # General armed-fort protection (tower with reach=8, not hardcoded to town_center)
        from sim import Grid, Slot, World
        tw = World(Grid.plain(48, 32), [Slot(1, 1, age=3, facing=1), Slot(2, 2, age=3, facing=-1)],
                   seed=0, rules=self.rules, hz=4, limit_s=25)
        kid = tw.spawn(1, "knight", (16.0, 16.0))
        tw.spawn(1, "scout", (20.5, 16.0))
        tw.spawn(2, "tower", (29.0, 16.0), garrison=4)
        tw.spawn(2, "villager", (24.0, 16.0))
        raw_w, guard_w = tw.fork(), tw.fork()
        run(raw_w, {1: Raider((22.0, 16.0))}, interval=0.5)
        run(guard_w, {1: TownGuard(Raider((22.0, 16.0)), self.rules, rally=(12.0, 16.0))}, interval=0.5)
        raw_kd = sum(e["damage"] for e in raw_w.events if e["event"] == "damage" and e["target"] == kid and e["weapon"] == "tower")
        guard_kd = sum(e["damage"] for e in guard_w.events if e["event"] == "damage" and e["target"] == kid and e["weapon"] == "tower")
        self.assertGreater(raw_kd, 0)
        self.assertEqual(guard_kd, 0)
        self.assertEqual(guard_w.losses[1, "knight"], 0)

    def test_cli_output_exclusive_and_input_validation(self):
        self.assertRaises(ValueError, build_scene, "unknown")
        self.assertRaises(ValueError, build_scene, "outer_safe", reverse="yes")
        self.assertRaises(ValueError, build_scene, "outer_safe", seed=-1)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            buf = StringIO()
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                main(["--scenario", "outer_safe", "empty_tc", "--seed", "0", "--mirror", "--output", str(out)])
            data = json.loads(out.read_text(encoding="utf8"))
            self.assertEqual(data["schema"], "sim.town_guard.v1")
            self.assertEqual(data["runs"], 4)
            self.assertEqual(len(data["failures"]), 2)
            self.assertTrue(all(f[0] == "empty_tc" for f in data["failures"]))
            # Refuses to overwrite existing file
            with redirect_stdout(StringIO()), redirect_stderr(buf):
                self.assertRaises(SystemExit, main, ["--scenario", "outer_safe", "--output", str(out)])
            self.assertEqual(json.loads(out.read_text(encoding="utf8"))["digest"], data["digest"])


if __name__ == "__main__":
    unittest.main()
