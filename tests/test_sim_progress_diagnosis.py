"""Offline unit and integration tests for tools/sim_progress_diagnosis.py."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest

from tools import sim_progress_diagnosis as diag

REPO_SIM_DIR = (Path(__file__).resolve().parents[1] / "sim").resolve()


class ProgressDiagnosisTests(unittest.TestCase):
    def test_short_combo_and_standard_schema_and_immutability(self):
        for case in ("combo", "standard"):
            cfg, rules, book = diag.build_scenario(case)
            snap = deepcopy(book)
            report = diag.diagnose_match(
                cfg,
                seed=19,
                rules=rules,
                book=book,
                seat=2,
                seconds=90,
                case_name=case,
            )
            self.assertEqual(book, snap)
            self.assertEqual(report["schema"], "sim.progress_diagnosis.v1")
            self.assertEqual(report["case"], case)
            self.assertEqual(report["ticks_run"], 90)
            self.assertEqual(report["seat_summary"]["total_rejected_orders"], 0)
            self.assertTrue(report["stages"])
            self.assertTrue(report["attribution"]["confirmed"])
            self.assertTrue(report["attribution"]["hypotheses"])
            st0 = report["stages"][0]
            for key in (
                "stage",
                "producers",
                "units",
                "prereq_techs",
                "orders",
                "threats",
                "stalls",
                "deliveries",
                "deaths",
                "alive_at_end",
            ):
                self.assertIn(key, st0)

    def test_negative_validation_errors(self):
        with self.assertRaises(ValueError):
            diag.build_scenario("unknown_case")
        cfg, rules, book = diag.build_scenario("combo")
        with self.assertRaises(ValueError):
            diag.diagnose_match(cfg, rules=rules, book=book, seconds=0)
        with self.assertRaises(ValueError):
            diag.diagnose_match(cfg, rules=rules, book=book, seat=99, seconds=30)
        with self.assertRaises(ValueError):
            diag.diagnose_match(cfg, rules=rules, book=book, seconds=30, checkpoint_step=0)
        with self.assertRaises(ValueError):
            diag.compare_revisions(())

    def test_combo_seed19_zero_production_and_mirror_parity(self):
        cfg, rules, book = diag.build_scenario("combo")
        fwd = diag.diagnose_match(
            cfg, seed=19, rules=rules, book=book, seat=2, reverse=False, case_name="combo"
        )
        rev = diag.diagnose_match(
            cfg, seed=19, rules=rules, book=book, seat=2, reverse=True, case_name="combo"
        )

        ss = fwd["seat_summary"]
        self.assertEqual(ss["final_age"], 3)
        self.assertEqual(ss["target_produced_total"], 0)
        self.assertEqual(ss["produced"], {"ram": 4, "villager": 25})
        self.assertEqual(ss["total_rejected_orders"], 0)
        self.assertEqual(ss["total_blocked_events"], 0)

        # Mirror orientation reproduces the exact same seat 2 progression & production counts.
        rss = rev["seat_summary"]
        self.assertEqual(rss["target_produced_total"], 0)
        self.assertEqual(rss["produced"], ss["produced"])
        self.assertEqual(rss["constructed"], ss["constructed"])
        self.assertEqual(rss["age_reached_ticks"], ss["age_reached_ticks"])
        self.assertEqual(rss["final_techs"], ss["final_techs"])

        # Verify all three lockout stages on seed 19.
        age3_tick = ss["age_reached_ticks"]["3"]
        barracks = fwd["lifecycle"]["buildings"]["barracks"]
        self.assertEqual(barracks["first_order_tick"], 1545)
        self.assertEqual(barracks["first_complete_tick"], 1598)
        self.assertGreater(barracks["first_complete_tick"], age3_tick)

        by_stage = {st["stage"]: st for st in fwd["stages"]}
        self.assertEqual(by_stage["age_2"]["producers"]["barracks"]["finished_ticks"], 0)
        self.assertEqual(by_stage["age_2"]["units"]["spearman"]["trainable_now_ticks"], 0)

        pre = by_stage["age_3_pre_workers"]
        self.assertGreater(pre["producers"]["barracks"]["idle_ticks"], 0)
        self.assertGreater(pre["prereq_techs"]["pikes"]["emitted_in_progression_ticks"], 0)
        self.assertEqual(pre["prereq_techs"]["pikes"]["raw_affordable_ticks"], 0)
        self.assertLess(pre["peak_food"], 160)

        post = by_stage["age_3_post_workers"]
        self.assertEqual(post["promo_reserve_ticks"], post["decision_ticks"])
        self.assertEqual(post["prereq_techs"]["pikes"]["emitted_in_progression_ticks"], 0)
        self.assertGreater(post["prereq_techs"]["pikes"]["suppressed_by_promo_reserve_ticks"], 0)
        self.assertGreater(post["prereq_techs"]["pikes"]["raw_affordable_ticks"], 0)
        self.assertEqual(post["prereq_techs"]["pikes"]["post_reserve_affordable_ticks"], 0)
        self.assertEqual(post["threats"]["ticks_with_visible_enemies"], 0)

    def test_combo_positive_seed17_records_orders_and_completions(self):
        cfg, rules, book = diag.build_scenario("combo")
        rep = diag.diagnose_match(cfg, seed=17, rules=rules, book=book, seat=2, case_name="combo")
        ss = rep["seat_summary"]
        self.assertGreater(ss["target_produced_total"], 0)
        self.assertEqual(ss["total_rejected_orders"], 0)
        self.assertTrue(rep["lifecycle"]["techs"]["pikes"]["completed"])
        self.assertIsNotNone(rep["lifecycle"]["techs"]["pikes"]["first_order_tick"])
        self.assertIsNotNone(rep["lifecycle"]["techs"]["pikes"]["first_complete_tick"])
        spear = rep["lifecycle"]["units"]["spearman"]
        pike = rep["lifecycle"]["units"]["pikeman"]
        self.assertIsNotNone(spear["first_order_tick"])
        self.assertIsNotNone(spear["first_complete_tick"])
        self.assertIsNotNone(pike["first_order_tick"])
        self.assertIsNotNone(pike["first_complete_tick"])

    def test_isolated_git_archive_transition_and_first_divergence(self):
        summary = diag.compare_revisions(
            (diag.LAST_PASS_REV, diag.FIRST_FAIL_REV),
            case="combo",
            seed=19,
            seat=2,
            locate_divergence=True,
        )
        self.assertEqual(summary["schema"], "sim.progress_diagnosis.compare.v1")
        before, after = summary["runs"]
        for run in (before, after):
            sim_path = Path(run["sim_file"]).resolve()
            self.assertFalse(sim_path.is_relative_to(REPO_SIM_DIR))

        self.assertEqual(before["seat_summary"]["target_produced_total"], 15)
        self.assertEqual(before["seat_summary"]["produced"]["spearman"], 2)
        self.assertEqual(before["seat_summary"]["produced"]["pikeman"], 13)
        self.assertTrue(before["lifecycle"]["techs"]["pikes"]["completed"])
        self.assertEqual(before["lifecycle"]["techs"]["pikes"]["first_order_tick"], 1812)

        self.assertEqual(after["seat_summary"]["target_produced_total"], 0)
        self.assertFalse(after["lifecycle"]["techs"]["pikes"]["completed"])
        self.assertIsNone(after["lifecycle"]["techs"]["pikes"]["first_order_tick"])

        tr = summary["transitions"][0]
        self.assertTrue(tr["production_changed"])
        self.assertFalse(tr["checksum_identical"])
        div = tr["first_divergence"]
        self.assertIsNotNone(div)
        self.assertEqual(div["tick"], 579)
        self.assertTrue(div["unit_diffs"])
        self.assertEqual(div["unit_diffs"][0]["owner"], 2)
        self.assertEqual(div["unit_diffs"][0]["kind"], "villager")
        self.assertEqual(div["unit_diffs"][0]["changed_fields"], ["path_goal"])

    def test_cli_json_and_text_output(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = diag.main(["--case", "combo", "--seconds", "30", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["schema"], "sim.progress_diagnosis.v1")
        self.assertEqual(payload["ticks_run"], 30)

        txt = io.StringIO()
        with redirect_stdout(txt):
            rc2 = diag.main(["--case", "standard", "--seconds", "30"])
        self.assertEqual(rc2, 0)
        out = txt.getvalue()
        self.assertIn("confirmed:", out)
        self.assertIn("hypotheses / scope:", out)


if __name__ == "__main__":
    unittest.main()
