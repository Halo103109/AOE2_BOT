"""Public offline short shadow-bypass surrogate tests over sim.World and tools.command_control.

Skipped cleanly when the standalone ``sim`` package is not initialized on ``sys.path``,
matching the convention in ``tests/test_task_surrogate.py``.
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import unittest


def _simulator_available() -> bool:
    return find_spec("sim") is not None and all(
        find_spec(name) is not None for name in ("sim.rules", "sim.world", "sim.economy")
    )


SIM = unittest.skipUnless(_simulator_available(), "initialize AOE2_sim (sim.rules and sim.world)")


@SIM
class TaskShadowSurrogateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sim import Rules
        from tools import task_shadow_surrogate as sur

        cls.rules = Rules.load()
        cls.sur = sur

    def test_all_nine_shadow_scenarios_pass_and_preserve_exact_parity_multi_seed(self):
        for seed in (1, 11, 42):
            with self.subTest(seed=seed):
                reports = self.sur.run_all_shadow_surrogate_scenarios(self.rules, seed=seed)
                self.assertEqual(len(reports), 9)
                for rep in reports:
                    self.assertTrue(
                        rep.parity["all_identical"],
                        msg=f"{rep.scenario} parity diverged on seed={seed}: {rep.parity}",
                    )
                    self.assertTrue(
                        rep.passed,
                        msg=f"{rep.scenario} failed on seed={seed}: {rep.summary}",
                    )

    def test_visible_threat_and_no_hardcoded_retreat_details(self):
        rep = self.sur.run_visible_threat_and_no_hardcoded_retreat(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertGreaterEqual(rep.summary["duel_under_attack_continues"], 1)
        self.assertTrue(rep.summary["duel_villager_killed"])
        self.assertTrue(rep.summary["duel_knight_survived"])
        self.assertEqual(rep.summary["raid_task_state"], "paused")
        self.assertTrue(rep.summary["all_shadow_unexecuted"])

    def test_task_blocked_and_progress_stalled_details(self):
        rep = self.sur.run_task_blocked_and_progress_stalled(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["route_blocked_seen"])
        self.assertTrue(rep.summary["stalled_seen"])
        self.assertTrue(rep.summary["resume_blocked_seen"])
        self.assertEqual(rep.summary["t1_final_state"], "abandoned")
        self.assertEqual(rep.summary["t2_final_state"], "out_of_control")
        self.assertGreaterEqual(rep.summary["unexecuted_shadow_correlations"], 1)

    def test_target_not_visible_details(self):
        rep = self.sur.run_target_not_visible(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["not_vis_event_seen"])
        self.assertTrue(rep.summary["unknown_target_fields_marked"])
        self.assertEqual(rep.summary["task_state"], "abandoned")

    def test_unit_death_and_group_slot_reuse_details(self):
        rep = self.sur.run_unit_death_and_group_slot_reuse(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertFalse(rep.summary["unit_a_alive_in_tracker"])
        self.assertEqual(rep.summary["task_a_state"], "invalidated")
        self.assertEqual(rep.summary["group_slot_6_final_gen"], 2)
        self.assertEqual(rep.summary["task_b_state"], "executing")
        self.assertTrue(rep.summary["stale_readback_rejected"])
        self.assertEqual(rep.summary["slot6_gen1_base_orders"], 1)
        self.assertEqual(rep.summary["slot6_gen2_base_orders"], 1)

    def test_contention_and_non_preemption_details(self):
        rep = self.sur.run_contention_and_non_preemption(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertEqual(rep.summary["sq_loser_reason"], "lease_denied:unit_already_owned")
        self.assertEqual(rep.summary["q_unknown_loser_reason"], "lease_denied:unknown_hold")
        self.assertTrue(rep.summary["q_after_release_accepted"])
        self.assertTrue(rep.summary["base_owner_unchanged"])

    def test_readback_anomalies_details(self):
        rep = self.sur.run_readback_anomalies_delayed_missing_duplicate_unproven(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertEqual(rep.summary["delayed_status"], "proven_effective")
        self.assertEqual(rep.summary["delayed_proven_tick"], 2)
        self.assertEqual(rep.summary["missing_status"], "unknown")
        self.assertEqual(rep.summary["missing_lease_state"], "unknown_hold")
        self.assertEqual(rep.summary["dup_status"], "unknown")
        self.assertEqual(rep.summary["dup_lease_state"], "unknown_hold")
        self.assertEqual(rep.summary["unproven_status"], "unknown")
        self.assertEqual(
            rep.summary["unproven_sources_rejected"],
            [
                "unproven_source:command_issued_only",
                "unproven_source:rule_fired_only",
                "unproven_source:sync_surrogate_reply",
                "unproven_source:xs_ack_only",
            ],
        )

    def test_clock_rollback_and_cross_match_reset_details(self):
        rep = self.sur.run_clock_rollback_and_cross_match_reset(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["rollback_detected"])
        self.assertTrue(rep.summary["proposal_denied_on_fault"])
        self.assertTrue(rep.summary["stale_match_readback_rejected"])
        self.assertEqual(rep.summary["final_match_generation"], 2)
        self.assertEqual(rep.summary["match_b_task_state"], "executing")

    def test_save_and_restore_equivalence_details(self):
        rep = self.sur.run_save_and_restore_equivalence(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["state_digest_equal"])
        self.assertTrue(rep.summary["journal_digest_equal"])
        self.assertTrue(rep.summary["tamper_rejected"])

    def test_hidden_enemy_invariance_details(self):
        rep = self.sur.run_hidden_enemy_invariance(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["invariance_ok"])
        self.assertEqual(rep.summary["state_digest_light"], rep.summary["state_digest_heavy"])
        self.assertGreater(rep.summary["ally_visible_heavy"], rep.summary["ally_visible_light"])

    def test_optional_per_host_shadow_check_contract(self):
        res = self.sur.run_optional_per_host_shadow_check()
        self.assertEqual(res["schema"], "aoe2.task_host_shadow.v1")
        if res["available"]:
            self.assertFalse(res["live_verified"])
            self.assertTrue(res["report_identical"])
            self.assertTrue(res["session_digest_identical"])
        else:
            self.assertEqual(res["capability_report"]["host_profile"], "sim_per_legacy_subset")
            self.assertFalse(res["capability_report"]["live_verified"])

    def test_no_private_attribute_bypass_in_shadow_surrogate(self):
        src = Path(self.sur.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        bad = [
            (node.lineno, node.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and not (isinstance(node.value, ast.Name) and node.value.id == "self")
        ]
        self.assertEqual(bad, [], f"unexpected private attribute access: {bad}")

    def test_cli_json_and_capabilities_smoke(self):
        buf = StringIO()
        with redirect_stdout(buf):
            rc = self.sur.main(["--json"])
        self.assertEqual(rc, 0)
        rows = json.loads(buf.getvalue())
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(r["passed"] and r["parity"]["all_identical"] for r in rows))

        buf_cap = StringIO()
        with redirect_stdout(buf_cap):
            rc_cap = self.sur.main(["--capabilities"])
        self.assertEqual(rc_cap, 0)
        cap = json.loads(buf_cap.getvalue())
        self.assertEqual(cap["schema"], "aoe2.task_host_shadow.v1")
        self.assertTrue(cap["readonly_fragment_self_check"]["passes_readonly_contract"])
        self.assertFalse(cap["readonly_fragment_self_check"]["live_verified"])


if __name__ == "__main__":
    unittest.main()
