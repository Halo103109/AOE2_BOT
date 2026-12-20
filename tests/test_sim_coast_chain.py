from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from sim import Rules
from sim.dropoff import adjacent_berths
from tools.sim_coast_chain import (
    SCHEMA,
    SHARED_SNAPSHOT_VARIANTS,
    STAGE_NAMES,
    ChainConfig,
    build_policies,
    main,
    run_chain,
    run_suite,
    setup_world,
)


class CoastChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.baseline_41 = run_chain(ChainConfig("baseline", seed=41, reverse=False), rules=cls.rules)

    def test_baseline_triggers_all_five_stages_continuously(self):
        r = self.baseline_41
        self.assertEqual(r["schema"], SCHEMA)
        self.assertTrue(r["economy"]["accounting_ok"])
        self.assertEqual(r["economy"]["accounting_errors"], 0)
        self.assertEqual(r["economy"]["rejected_orders"], 0)
        self.assertGreater(r["commands"]["issued_total"], 0)
        self.assertGreaterEqual(r["commands"]["train_orders"], 3)
        self.assertEqual(r["commands"]["rejected"], 0)
        self.assertEqual(r["outcome"]["winners"], [])
        self.assertTrue(r["outcome"]["unfinished"])

        # All five stages triggered in chronological order on one continuous World.
        for stage in STAGE_NAMES:
            self.assertTrue(r["stages"][stage]["triggered"], f"expected {stage} triggered")
            self.assertIsNotNone(r["stages"][stage]["start_s"])
        starts = [r["stages"][name]["start_s"] for name in STAGE_NAMES]
        self.assertEqual(starts, sorted(starts))
        self.assertLess(starts[0], starts[1])
        self.assertLess(starts[1], starts[2])
        self.assertLess(starts[2], starts[3])
        self.assertLess(starts[3], starts[4])

        # Stage 1: shore fort fire & losses in fort range.
        self.assertTrue(r["lure"]["fort_present"])
        self.assertGreater(r["lure"]["fort_shots"], 0)
        self.assertGreater(r["lure"]["fort_damage"], 0.0)
        self.assertGreaterEqual(r["lure"]["losses_in_fort_range"], 1)

        # Stage 2: defender built real fleet & held channel.
        self.assertGreaterEqual(r["channel"]["defender_galleys_trained"], 2)
        self.assertGreater(r["channel"]["channel_defender_held_s"], 0.0)

        # Stage 3: physical 2-berth seal stalled completed shipbuilding in dock queue.
        self.assertEqual(r["blockade"]["berth_count"], 2)
        self.assertGreater(r["blockade"]["blockade_sealed_s"], 0.0)
        self.assertGreaterEqual(r["blockade"]["completed_unlaunched_ships"], 1)
        self.assertGreater(r["blockade"]["stalled_completed_s"], 0.0)
        self.assertGreaterEqual(r["blockade"]["peak_stalled_queue_depth"], 2)

        # Stage 4: unblock released stalled ship(s) to exit and survive.
        self.assertEqual(r["release"]["mode"], "unblock")
        self.assertTrue(r["release"]["unblock_triggered"])
        self.assertGreaterEqual(r["release"]["stalled_ships_released"], 1)
        self.assertGreaterEqual(r["release"]["post_release_exited"], 1)
        self.assertGreaterEqual(r["release"]["post_release_survived"], 1)

        # Stage 5: cannon galleon trained with paid resources & damaged shore structures.
        self.assertGreaterEqual(r["bombard"]["cannon_galleons_trained"], 1)
        self.assertGreater(r["bombard"]["damage_structures"], 0.0)
        self.assertGreaterEqual(r["bombard"]["structures_destroyed"], 1)

        # Real economy continuity: defender gathered real wood/gold and paid full ship costs.
        def_econ = r["economy"]["defender"]
        self.assertGreater(def_econ["delivered"][1], 0)
        self.assertGreater(def_econ["delivered"][2], 0)
        self.assertGreaterEqual(def_econ["spent"][1], 2 * 90 + 200)
        self.assertGreaterEqual(def_econ["spent"][2], 2 * 30 + 150)

    def test_shared_snapshot_counterfactuals_preserve_prefix_and_isolate_effects(self):
        suite = run_suite(
            variants=SHARED_SNAPSHOT_VARIANTS,
            seeds=(41,),
            mirrors=(False,),
            rules=self.rules,
        )
        self.assertTrue(suite["all_accounting_ok"])
        self.assertEqual(suite["rejected_orders_total"], 0)
        by_var = {row["config"]["variant"]: row for row in suite["runs"]}

        # All four shared-snapshot counterfactuals start from the exact same initial checksum.
        self.assertEqual(len({row["initial_checksum"] for row in suite["runs"]}), 1)
        self.assertEqual(len({row["trace_sha256"] for row in suite["runs"]}), len(SHARED_SNAPSHOT_VARIANTS))

        # no_blockade: Stage 3 & Stage 4 never trigger; zero completed-ship stall.
        nb = by_var["no_blockade"]
        self.assertTrue(nb["stages"]["shore_lure"]["triggered"])
        self.assertTrue(nb["stages"]["channel_contest"]["triggered"])
        self.assertFalse(nb["stages"]["port_blockade"]["triggered"])
        self.assertFalse(nb["stages"]["release_or_switch"]["triggered"])
        self.assertTrue(nb["stages"]["shore_bombard"]["triggered"])
        self.assertEqual(nb["blockade"]["blockade_sealed_s"], 0.0)
        self.assertEqual(nb["blockade"]["completed_unlaunched_ships"], 0)
        self.assertEqual(nb["blockade"]["stalled_completed_s"], 0.0)
        self.assertEqual(nb["release"]["mode"], "none")
        self.assertEqual(nb["release"]["post_release_launched"], 0)

        # no_bombard: Stage 5 never triggers; zero cannon galleon damage.
        nbm = by_var["no_bombard"]
        self.assertTrue(nbm["stages"]["port_blockade"]["triggered"])
        self.assertTrue(nbm["stages"]["release_or_switch"]["triggered"])
        self.assertFalse(nbm["stages"]["shore_bombard"]["triggered"])
        self.assertEqual(nbm["bombard"]["cannon_galleons_trained"], 0)
        self.assertEqual(nbm["bombard"]["damage_total"], 0.0)
        self.assertIsNone(nbm["bombard"]["first_hit_s"])

        # port_switch: constructs alternate dock with paid wood and launches from alternate cove.
        ps = by_var["port_switch"]
        self.assertTrue(ps["stages"]["port_blockade"]["triggered"])
        self.assertTrue(ps["stages"]["release_or_switch"]["triggered"])
        self.assertTrue(ps["release"]["port_switch_triggered"])
        self.assertGreaterEqual(ps["commands"]["build_orders"], 1)
        self.assertIsNotNone(ps["release"]["alt_dock_built_s"])
        self.assertGreaterEqual(ps["release"]["launched_alt_ships"], 1)
        self.assertGreaterEqual(ps["release"]["post_release_exited"], 1)
        self.assertGreaterEqual(ps["release"]["post_release_survived"], 1)

    def test_no_fort_counterfactual_removes_lure_fire_and_delays_downstream_chain(self):
        nf = run_chain(ChainConfig("no_fort", seed=41, reverse=False), rules=self.rules)
        self.assertTrue(nf["economy"]["accounting_ok"])
        self.assertEqual(nf["economy"]["rejected_orders"], 0)
        self.assertFalse(nf["lure"]["fort_present"])
        self.assertFalse(nf["stages"]["shore_lure"]["triggered"])
        self.assertIsNone(nf["stages"]["shore_lure"]["start_s"])
        self.assertEqual(nf["lure"]["fort_shots"], 0)
        self.assertEqual(nf["lure"]["fort_damage"], 0.0)
        self.assertEqual(nf["lure"]["losses_in_fort_range"], 0)
        # Removing the shore fort measurably delays defender's channel seizure and harbor seal.
        self.assertGreater(
            nf["stages"]["channel_contest"]["start_s"],
            self.baseline_41["stages"]["channel_contest"]["start_s"],
        )
        self.assertLess(
            nf["channel"]["channel_defender_held_s"],
            self.baseline_41["channel"]["channel_defender_held_s"],
        )

    def test_negative_short_horizons_mark_untriggered_stages_without_forced_wins(self):
        # 30s horizon: only Stage 1 lure occurs; Stages 2-5 remain explicitly untriggered.
        short = run_chain(ChainConfig("baseline", seed=41, limit_s=30.0), rules=self.rules)
        self.assertTrue(short["economy"]["accounting_ok"])
        self.assertEqual(short["economy"]["rejected_orders"], 0)
        self.assertEqual(short["outcome"]["winners"], [])
        self.assertTrue(short["outcome"]["unfinished"])
        self.assertTrue(short["stages"]["shore_lure"]["triggered"])
        for stage in ("channel_contest", "port_blockade", "release_or_switch", "shore_bombard"):
            self.assertFalse(short["stages"][stage]["triggered"])
            self.assertIsNone(short["stages"][stage]["start_s"])
        self.assertEqual(short["release"]["mode"], "none")
        self.assertEqual(short["release"]["post_release_launched"], 0)

        # 75s horizon: harbor seal begins before any ship finishes training -> stall not yet triggered.
        mid = run_chain(ChainConfig("baseline", seed=41, limit_s=75.0), rules=self.rules)
        self.assertTrue(mid["economy"]["accounting_ok"])
        self.assertTrue(mid["stages"]["shore_lure"]["triggered"])
        self.assertTrue(mid["stages"]["channel_contest"]["triggered"])
        self.assertGreater(mid["blockade"]["blockade_sealed_s"], 0.0)
        self.assertEqual(mid["blockade"]["completed_unlaunched_ships"], 0)
        self.assertFalse(mid["stages"]["port_blockade"]["triggered"])
        self.assertFalse(mid["stages"]["release_or_switch"]["triggered"])
        self.assertFalse(mid["stages"]["shore_bombard"]["triggered"])
        self.assertEqual(mid["release"]["post_release_launched"], 0)

    def test_negative_no_alt_cove_degrades_cleanly_without_rejected_orders(self):
        na = run_chain(ChainConfig("no_alt_cove", seed=41, reverse=False), rules=self.rules)
        self.assertTrue(na["economy"]["accounting_ok"])
        self.assertEqual(na["economy"]["rejected_orders"], 0)
        self.assertEqual(na["commands"]["build_orders"], 0)
        self.assertFalse(na["release"]["alt_cove_available"])
        self.assertFalse(na["release"]["port_switch_triggered"])
        self.assertIsNone(na["release"]["alt_dock_built_s"])
        self.assertEqual(na["release"]["launched_alt_ships"], 0)
        self.assertTrue(na["stages"]["port_blockade"]["triggered"])
        self.assertFalse(na["stages"]["release_or_switch"]["triggered"])
        self.assertEqual(na["release"]["mode"], "none")

    def test_mirror_berths_and_paired_execution(self):
        w_l, c_l = setup_world(ChainConfig("baseline", seed=41, reverse=False), rules=self.rules)
        w_r, c_r = setup_world(ChainConfig("baseline", seed=41, reverse=True), rules=self.rules)
        dock_l = next(u for u in w_l.units.values() if u.owner == 2 and u.kind == "dock")
        dock_r = next(u for u in w_r.units.values() if u.owner == 2 and u.kind == "dock")
        berths_l = adjacent_berths(w_l.grid, dock_l, w_l.spec(dock_l), "water")
        berths_r = adjacent_berths(w_r.grid, dock_r, w_r.spec(dock_r), "water")
        self.assertEqual(len(berths_l), 2)
        self.assertEqual(len(berths_r), 2)
        self.assertEqual({(c_l.width - 1 - x, y) for x, y in berths_l}, berths_r)
        self.assertIsNotNone(c_l.alt_dock_site())
        self.assertIsNotNone(c_r.alt_dock_site())

        # Mirrored full baseline run matches all 5 stages and keeps accounting clean.
        mirrored = run_chain(ChainConfig("baseline", seed=41, reverse=True), rules=self.rules)
        self.assertTrue(mirrored["economy"]["accounting_ok"])
        self.assertEqual(mirrored["economy"]["rejected_orders"], 0)
        for stage in STAGE_NAMES:
            self.assertEqual(
                mirrored["stages"][stage]["triggered"],
                self.baseline_41["stages"][stage]["triggered"],
            )

    def test_view_isolation_and_custom_seat_ids(self):
        cfg = ChainConfig("baseline", seed=41, limit_s=35.0, defender=19, attacker=5)
        w, coast = setup_world(cfg, rules=self.rules)
        before = w.checksum()
        pols = build_policies(cfg, coast, self.rules)
        for seat, policy in pols.items():
            orders = policy(w.observe(seat))
            self.assertIsInstance(orders, tuple)
            self.assertFalse(hasattr(policy, "world"))
        self.assertEqual(w.checksum(), before)

        short = run_chain(cfg, rules=self.rules)
        self.assertTrue(short["economy"]["accounting_ok"])
        self.assertEqual(short["economy"]["rejected_orders"], 0)
        self.assertTrue(short["stages"]["shore_lure"]["triggered"])

    def test_config_validation_and_cli_json_output(self):
        with self.assertRaises(ValueError):
            ChainConfig(variant="unknown")
        with self.assertRaises(ValueError):
            ChainConfig(defender=7, attacker=7)
        with self.assertRaises(ValueError):
            ChainConfig(reverse=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ChainConfig(hz=2, interval_s=0.25)

        buf = io.StringIO()
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "short.json"
            with redirect_stdout(buf):
                rc = main([
                    "--variants", "baseline,no_blockade",
                    "--seeds", "41",
                    "--no-mirror",
                    "--limit-s", "30",
                    "--compact",
                    "--output", str(out_path),
                ])
            self.assertEqual(rc, 0)
            stdout_doc = json.loads(buf.getvalue())
            file_doc = json.loads(out_path.read_text(encoding="utf8"))
            self.assertEqual(stdout_doc["schema"], SCHEMA)
            self.assertNotIn("runs", stdout_doc)
            self.assertIn("runs", file_doc)
            self.assertEqual(file_doc["total_runs"], 2)
            self.assertTrue(file_doc["all_accounting_ok"])
            self.assertEqual(file_doc["rejected_orders_total"], 0)


if __name__ == "__main__":
    unittest.main()
