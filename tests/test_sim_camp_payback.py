"""Offline unit and integration tests for second-camp payback and diversion."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim import Rules
from sim.rules import RESOURCES
from tools.sim_camp_payback import (
    ARMS,
    PAYBACK_STATUSES,
    SCENARIOS,
    DepotSpec,
    NodeSpec,
    ScenarioSpec,
    build_initial_world,
    compare_mirror_runs,
    main,
    run_arm,
    run_scenario,
    run_suite,
)


class CampPaybackAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def test_shared_opening_immutable_and_deterministic_replay(self):
        spec = SCENARIOS["far_wood"]
        first = run_scenario(spec, rules=self.rules, mirror=False, include_series=True)
        second = run_scenario(spec, rules=self.rules, mirror=False, include_series=True)

        self.assertEqual(first["source_checksum"], second["source_checksum"])
        for arm in ARMS:
            self.assertEqual(first["arms"][arm]["final_checksum"], second["arms"][arm]["final_checksum"])
            self.assertEqual(first["arms"][arm]["trace_sha256"], second["arms"][arm]["trace_sha256"])
            self.assertTrue(first["arms"][arm]["lifetime"]["reconciliation_ok"])
            self.assertEqual(first["arms"][arm]["lifetime"]["illegal_cross_barrier_deliveries"], 0)
            self.assertEqual(first["arms"][arm]["lifetime"]["end_stranded_gatherers"], 0)

        # Verify per-tick double-entry and depot-partition invariants across the entire horizon.
        for arm in ARMS:
            data = first["arms"][arm]
            self.assertEqual(sum(data["labor_s"].values()), spec.horizon_s * len(spec.crew_roles))
            for pt in data["series"]:
                self.assertEqual(
                    [d - s + r for d, s, r in zip(pt["delivered"], pt["spent"], pt["refund"])],
                    pt["cash"],
                )
                self.assertEqual(
                    [a + b + c for a, b, c in zip(
                        pt["new_camp_delivered"],
                        pt["existing_depot_delivered"],
                        pt["other_depot_delivered"],
                    )],
                    pt["delivered"],
                )
                self.assertEqual(
                    [d + t + lo for d, t, lo in zip(pt["delivered"], pt["in_transit"], pt["lost"])],
                    pt["collected"],
                )
                for r_i in range(len(RESOURCES)):
                    self.assertLessEqual(pt["returning_cargo"][r_i], pt["in_transit"][r_i])
                    self.assertLessEqual(pt["idle_cargo"][r_i], pt["in_transit"][r_i])

        imm = first["comparisons"]["immediate_vs_none"]
        self.assertEqual(imm["payback_status"], "paid_back_sustained")
        self.assertEqual(imm["dominance"], "better")
        self.assertEqual(imm["cost_delta"], [0, 100, 0, 0])
        self.assertGreater(imm["net_stock_delta"][1], 0)
        self.assertGreater(imm["payback_timing"]["first_payback_s"], imm["payback_timing"]["camp_ready_s"])
        self.assertGreaterEqual(
            first["arms"]["immediate"]["labor_s"]["building"],
            self.rules.types["lumber_camp"].seconds,
        )
        self.assertEqual(first["comparisons"]["immediate_vs_delayed"]["dominance"], "better")

    def test_custom_rule_cost_is_really_paid_and_shifts_payback(self):
        base_res = run_scenario(SCENARIOS["far_wood"], rules=self.rules)
        data = self.rules.export()
        data["types"]["lumber_camp"]["cost"] = [0, 150, 0, 0]
        data["types"]["mining_camp"]["cost"] = [0, 125, 0, 0]
        custom = Rules.from_dict(data)

        wood_res = run_scenario(SCENARIOS["far_wood"], rules=custom)
        imm_base = base_res["comparisons"]["immediate_vs_none"]
        imm_custom = wood_res["comparisons"]["immediate_vs_none"]
        self.assertEqual(imm_custom["cost_delta"], [0, 150, 0, 0])
        self.assertEqual(imm_custom["net_stock_delta"][1], imm_base["net_stock_delta"][1] - 50)
        self.assertGreater(
            imm_custom["payback_timing"]["first_payback_s"],
            imm_base["payback_timing"]["first_payback_s"],
        )

        gold_res = run_scenario(SCENARIOS["far_gold"], rules=custom)
        imm_gold = gold_res["comparisons"]["immediate_vs_none"]
        self.assertEqual(imm_gold["cost_delta"], [0, 125, 0, 0])
        self.assertEqual(imm_gold["net_stock_delta"][1], -125)
        self.assertAlmostEqual(
            imm_gold["breakeven_wood_per_unit"]["gold"],
            125 / imm_gold["net_stock_delta"][2],
            places=5,
        )

    def test_insufficient_wood_records_not_built_without_faking_cost(self):
        poor = ScenarioSpec(
            id="poor_wood",
            title="insufficient wood",
            category="budget_negative",
            camp_kind="lumber_camp",
            target_resources=("wood",),
            existing_depots=(DepotSpec("lumber_camp", (10, 14)),),
            nodes=(NodeSpec("wood", (27.5, 14.5), 400),),
            crew_roles=("wood",) * 4,
            crew_center=(12.5, 14.5),
            scout_pos=(27.5, 18.5),
            stock=(0, 60, 0, 0),
            horizon_s=120,
            delay_s=30,
        )
        res = run_scenario(poor, rules=self.rules)
        imm = res["comparisons"]["immediate_vs_none"]
        self.assertEqual(imm["payback_status"], "not_built")
        self.assertEqual(res["arms"]["immediate"]["build_skipped_reason"], "insufficient_resources")
        self.assertEqual(imm["cost_delta"], [0, 0, 0, 0])
        self.assertEqual(imm["net_stock_delta"], [0, 0, 0, 0])

    def test_in_transit_cargo_is_never_counted_as_banked_payback(self):
        # Stop right before the first banked payback tick on far_wood so carried cargo
        # exists in workers' hands while banked net wood is still negative.
        full = run_scenario(SCENARIOS["far_wood"], rules=self.rules, include_series=True)
        first_pb = full["comparisons"]["immediate_vs_none"]["payback_timing"]["first_payback_s"]
        short_horizon = int(first_pb) - 2
        spec = ScenarioSpec(
            **{
                **SCENARIOS["far_wood"].__dict__,
                "id": "far_wood_before_payback",
                "horizon_s": short_horizon,
                "delay_s": 30,
            }
        )
        res = run_scenario(spec, rules=self.rules)
        imm = res["comparisons"]["immediate_vs_none"]
        self.assertEqual(imm["payback_status"], "not_paid_back")
        self.assertLess(imm["net_stock_delta"][1], 0)
        self.assertGreater(sum(res["arms"]["immediate"]["in_transit"]), 0)

    def test_near_and_contested_divert_deliveries_without_payback(self):
        for sid in ("near_wood", "contested_dropoff"):
            with self.subTest(scenario=sid):
                res = run_scenario(SCENARIOS[sid], rules=self.rules)
                imm = res["comparisons"]["immediate_vs_none"]
                arm_imm = res["arms"]["immediate"]
                self.assertTrue(arm_imm["lifetime"]["new_camp"]["has_delivery"])
                self.assertGreater(imm["diversion"]["gross_to_new_camp"][1], 100)
                self.assertGreaterEqual(imm["diversion"]["diverted_ratio_by_resource"]["wood"], 0.90)
                self.assertEqual(imm["payback_status"], "not_paid_back")
                self.assertLess(imm["net_stock_delta"][1], 0)
                # Inclusion-exclusion prevents double-counting workers who used both depots.
                roster = arm_imm["worker_roster"]
                self.assertEqual(
                    roster["unique_deliverers"],
                    roster["deliverers_to_new_camp"]
                    + roster["deliverers_to_existing_depots"]
                    - roster["overlap_deliverers_new_and_existing"],
                )
                self.assertGreater(roster["overlap_deliverers_new_and_existing"], 0)

    def test_forest_retreat_delayed_beats_immediate_after_trees_clear(self):
        res = run_scenario(SCENARIOS["forest_retreat"], rules=self.rules)
        imm = res["comparisons"]["immediate_vs_none"]
        dly = res["comparisons"]["delayed_vs_none"]
        ivd = res["comparisons"]["immediate_vs_delayed"]

        self.assertGreater(res["arms"]["none"]["environment"]["trees_cleared"], 0)
        self.assertGreater(res["arms"]["delayed"]["environment"]["trees_cleared"], 0)
        # Immediate builds early at the near belt, only transiently touches break-even, and ends negative.
        self.assertIn(imm["payback_status"], ("paid_back_transient", "not_paid_back"))
        self.assertLess(imm["net_stock_delta"][1], 0)
        # Delayed waits until retreat, places camp 2 deeper, achieves sustained payback, and beats immediate.
        self.assertEqual(dly["payback_status"], "paid_back_sustained")
        self.assertGreater(dly["net_stock_delta"][1], 0)
        self.assertGreater(
            res["arms"]["delayed"]["planned_site"][0],
            res["arms"]["immediate"]["planned_site"][0],
        )
        self.assertEqual(ivd["dominance"], "worse")
        self.assertLess(ivd["net_stock_delta"][1], 0)

    def test_shared_gold_stone_preserves_per_resource_accounting_and_tracks_switch(self):
        res = run_scenario(SCENARIOS["shared_gold_stone"], rules=self.rules)
        imm = res["comparisons"]["immediate_vs_none"]
        self.assertEqual(imm["payback_status"], "cross_resource_trade")
        self.assertEqual(imm["dominance"], "trade")
        self.assertFalse(imm["same_resource_camp"])
        self.assertEqual(imm["net_stock_delta"][1], -100)
        self.assertGreater(imm["net_stock_delta"][2], 0)
        self.assertGreater(imm["net_stock_delta"][3], 0)
        # Multi-resource camp must never assume a gold:stone or wood exchange rate.
        self.assertIsNone(imm["breakeven_wood_per_unit"])
        self.assertIsNone(imm["payback_timing"]["first_payback_s"])
        self.assertIsNotNone(imm["payback_timing"]["first_target_labor_recovery_s"])
        # Gold depletes mid-run so miners genuinely switch to stone.
        self.assertEqual(res["arms"]["immediate"]["environment"]["remaining_target_stock"]["gold"], 0)
        self.assertGreater(res["arms"]["immediate"]["worker_roster"]["workers_switched_resource"], 0)

    def test_cross_resource_worse_negative_case(self):
        # Near thin gold vein: pays 100 wood and gains <= 0 extra gold -> strictly dominated.
        bad_gold = ScenarioSpec(
            id="near_thin_gold",
            title="near thin gold",
            category="cross_resource_negative",
            camp_kind="mining_camp",
            target_resources=("gold",),
            existing_depots=(DepotSpec("mining_camp", (10, 14)),),
            nodes=(NodeSpec("gold", (13.5, 14.5), 80),),
            crew_roles=("gold",) * 4,
            crew_center=(12.5, 14.5),
            scout_pos=(15.5, 18.5),
            horizon_s=180,
            delay_s=90,
        )
        res = run_scenario(bad_gold, rules=self.rules)
        imm = res["comparisons"]["immediate_vs_none"]
        self.assertEqual(imm["payback_status"], "cross_resource_worse")
        self.assertEqual(imm["dominance"], "worse")
        self.assertEqual(imm["net_stock_delta"][1], -100)
        self.assertLessEqual(imm["net_stock_delta"][2], 0)
        self.assertIsNone(imm["breakeven_wood_per_unit"])

    def test_thin_depletion_immediate_wastes_wood_and_delayed_skips(self):
        res = run_scenario(SCENARIOS["thin_depletion"], rules=self.rules)
        imm = res["comparisons"]["immediate_vs_none"]
        dly = res["comparisons"]["delayed_vs_none"]
        ivd = res["comparisons"]["immediate_vs_delayed"]

        for arm in ARMS:
            extracted = sum(res["arms"][arm]["collected"])
            self.assertLessEqual(extracted, 100)
        self.assertEqual(imm["diversion"]["gross_to_new_camp"][1], 100)
        self.assertEqual(imm["diversion"]["diverted_from_existing"][1], 100)
        self.assertEqual(imm["payback_status"], "not_paid_back")
        self.assertEqual(imm["net_stock_delta"], [0, -100, 0, 0])

        self.assertEqual(dly["payback_status"], "not_built")
        self.assertEqual(res["arms"]["delayed"]["build_skipped_reason"], "depleted_before_order")
        self.assertEqual(dly["net_stock_delta"], [0, 0, 0, 0])
        self.assertEqual(ivd["dominance"], "worse")
        self.assertEqual(ivd["net_stock_delta"], [0, -100, 0, 0])

    def test_worker_churn_separates_cross_resource_deliveries_and_roster_overlap(self):
        res = run_scenario(SCENARIOS["worker_churn_wood"], rules=self.rules)
        imm = res["comparisons"]["immediate_vs_none"]
        roster = res["arms"]["immediate"]["worker_roster"]
        self.assertEqual(roster["workers_switched_resource"], 2)
        self.assertEqual(roster["workers_switched_depot"], 2)
        self.assertEqual(roster["overlap_deliverers_new_and_existing"], 2)
        self.assertEqual(roster["unique_deliverers"], 6)
        # Food deliveries went exclusively to pre-existing TC, never to the 2nd lumber camp.
        self.assertGreater(res["arms"]["immediate"]["existing_depot_delivered"][0], 0)
        self.assertEqual(res["arms"]["immediate"]["new_camp_delivered"][0], 0)
        self.assertEqual(imm["payback_status"], "paid_back_sustained")
        self.assertIsNotNone(imm["payback_timing"]["cost_resource_sustained_payback_s"])
        self.assertGreater(imm["net_stock_delta"][1], 0)

    def test_full_suite_directional_mirror_equivalence_and_tamper_detection(self):
        suite = run_suite(rules=self.rules, mirror=True)
        self.assertEqual(suite["scenario_count"], len(SCENARIOS))
        self.assertTrue(suite["all_reconciled"])
        self.assertTrue(suite["all_mirrors_match"])
        for sid, cmp in suite["mirror_checks"].items():
            with self.subTest(scenario=sid):
                self.assertTrue(cmp["exact_match"], cmp["first_diffs"])
                self.assertEqual(cmp["diff_count"], 0)
        for s in suite["scenarios"]:
            for key in ("immediate_vs_none", "delayed_vs_none"):
                self.assertIn(s["comparisons"][key]["payback_status"], PAYBACK_STATUSES)

        # Negative test: compare_mirror_runs detects any economic or unit tamper.
        fwd = run_scenario(SCENARIOS["far_wood"], rules=self.rules, mirror=False)
        rev = run_scenario(SCENARIOS["far_wood"], rules=self.rules, mirror=True)
        tampered = deepcopy(rev)
        tampered["arms"]["immediate"]["delivered"][1] += 10
        bad = compare_mirror_runs(fwd, tampered)
        self.assertFalse(bad["exact_match"])
        self.assertGreaterEqual(bad["diff_count"], 1)

    def test_horizontal_offset_perturbations_preserve_mirror_equivalence(self):
        for sid, expected_status in (
            ("far_wood", "paid_back_sustained"),
            ("thin_depletion", "not_paid_back"),
        ):
            base = SCENARIOS[sid]
            for dx in (-1, 1):
                shifted = replace(
                    base,
                    id=f"{sid}_dx{dx:+d}",
                    nodes=tuple(replace(n, pos=(n.pos[0] + dx, n.pos[1])) for n in base.nodes),
                    scout_pos=(base.scout_pos[0] + dx, base.scout_pos[1]),
                )
                with self.subTest(scenario=shifted.id):
                    fwd = run_scenario(shifted, rules=self.rules, mirror=False)
                    rev = run_scenario(shifted, rules=self.rules, mirror=True)
                    cmp = compare_mirror_runs(fwd, rev)
                    self.assertTrue(cmp["exact_match"], cmp["first_diffs"])
                    self.assertEqual(
                        fwd["comparisons"]["immediate_vs_none"]["payback_status"],
                        expected_status,
                    )

    def test_cli_exclusive_output_and_validation(self):
        with self.assertRaises(ValueError):
            ScenarioSpec(
                id="bad_width",
                title="bad",
                category="bad",
                camp_kind="lumber_camp",
                target_resources=("wood",),
                existing_depots=(DepotSpec("lumber_camp", (10, 14)),),
                nodes=(NodeSpec("wood", (20.5, 14.5), 100),),
                crew_roles=("wood",),
                crew_center=(12.5, 14.5),
                scout_pos=(20.5, 18.5),
                width=47,
            )
        source, meta = build_initial_world(SCENARIOS["thin_depletion"], rules=self.rules)
        with self.assertRaises(ValueError):
            run_arm(source, meta, SCENARIOS["thin_depletion"], "unknown_arm")

        with TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "payback.json"
            buf = StringIO()
            with patch("sys.stdout", buf):
                main(["--scenarios", "thin_depletion", "--output", str(out_path)])
            printed = json.loads(buf.getvalue())
            saved = json.loads(out_path.read_text(encoding="utf8"))
            self.assertEqual(printed["scenario_count"], 1)
            self.assertTrue(printed["all_mirrors_match"])
            self.assertEqual(saved["scenarios"][0]["scenario_id"], "thin_depletion")

            # Refuses overwriting an existing file.
            with self.assertRaises(SystemExit) as ctx:
                with patch("sys.stderr", StringIO()):
                    main(["--scenarios", "thin_depletion", "--output", str(out_path)])
            self.assertEqual(ctx.exception.code, 2)

            # Refuses writing through a dangling symlink.
            dangling = Path(tmpdir) / "dangling.json"
            os.symlink(Path(tmpdir) / "nonexistent.json", dangling)
            with self.assertRaises(SystemExit) as ctx:
                with patch("sys.stderr", StringIO()):
                    main(["--scenarios", "thin_depletion", "--output", str(dangling)])
            self.assertEqual(ctx.exception.code, 2)
            self.assertFalse((Path(tmpdir) / "nonexistent.json").exists())


if __name__ == "__main__":
    unittest.main()
