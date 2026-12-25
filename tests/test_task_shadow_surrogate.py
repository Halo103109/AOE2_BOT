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
        self.assertGreaterEqual(rep.summary["duel_under_attack_events"], 1)
        self.assertEqual(rep.summary["duel_hazard_events"], 0)
        self.assertGreaterEqual(rep.summary["raid_hazard_events"], 1)
        self.assertTrue(rep.summary["duel_villager_killed"])
        self.assertTrue(rep.summary["duel_knight_survived"])
        self.assertEqual(rep.summary["duel_task_state"], "out_of_control")
        self.assertEqual(rep.summary["raid_task_state"], "out_of_control")
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)
        self.assertEqual(rep.summary["real_host_readback_records"], 0)
        self.assertTrue(rep.summary["all_shadow_unexecuted"])

    def test_task_blocked_and_progress_stalled_details(self):
        rep = self.sur.run_task_blocked_and_progress_stalled(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["route_blocked_seen"])
        self.assertTrue(rep.summary["stalled_seen"])
        self.assertEqual(rep.summary["t1_final_state"], "out_of_control")
        self.assertEqual(rep.summary["t2_final_state"], "out_of_control")
        self.assertGreaterEqual(rep.summary["unexecuted_shadow_correlations"], 1)
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_target_not_visible_details(self):
        rep = self.sur.run_target_not_visible(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["not_vis_event_seen"])
        self.assertTrue(rep.summary["unknown_target_fields_marked"])
        self.assertEqual(rep.summary["task_state"], "out_of_control")
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_unit_death_and_group_slot_reuse_details(self):
        rep = self.sur.run_unit_death_and_group_slot_reuse(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertFalse(rep.summary["unit_a_alive_in_tracker"])
        self.assertEqual(rep.summary["task_a_state"], "invalidated")
        self.assertEqual(rep.summary["group_slot_6_final_gen"], 2)
        self.assertNotEqual(rep.summary["task_b_state"], "executing")
        self.assertTrue(rep.summary["stale_readback_rejected"])
        self.assertEqual(rep.summary["slot6_gen1_base_orders"], 1)
        self.assertEqual(rep.summary["slot6_gen2_base_orders"], 1)
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_contention_and_non_preemption_details(self):
        rep = self.sur.run_contention_and_non_preemption(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertEqual(rep.summary["sq_loser_reason"], "lease_denied:unit_already_owned")
        self.assertEqual(rep.summary["q_unknown_loser_reason"], "lease_denied:unknown_hold")
        self.assertTrue(rep.summary["offline_release_rejected"])
        self.assertEqual(rep.summary["q_after_offline_release_reason"], "lease_denied:unknown_hold")
        self.assertTrue(rep.summary["base_owner_unchanged"])
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_readback_anomalies_details(self):
        rep = self.sur.run_readback_anomalies_delayed_missing_duplicate_unproven(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertEqual(rep.summary["delayed_status"], "unknown")
        self.assertIsNone(rep.summary["delayed_proven_tick"])
        self.assertEqual(rep.summary["delayed_task_state"], "out_of_control")
        self.assertEqual(rep.summary["missing_status"], "unknown")
        self.assertEqual(rep.summary["missing_lease_state"], "unknown_hold")
        self.assertEqual(rep.summary["dup_status"], "unknown")
        self.assertEqual(rep.summary["dup_lease_state"], "unknown_hold")
        self.assertEqual(rep.summary["unproven_status"], "unknown")
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)
        self.assertEqual(
            rep.summary["unproven_sources_rejected"],
            [
                "unproven_source:command_issued_only",
                "unproven_source:offline_simulator_observation",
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
        self.assertEqual(rep.summary["match_b_task_state"], "out_of_control")
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_save_and_restore_equivalence_details(self):
        rep = self.sur.run_save_and_restore_equivalence(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["state_digest_equal"])
        self.assertTrue(rep.summary["journal_digest_equal"])
        self.assertTrue(rep.summary["last_frame_restored_at_save"])
        self.assertTrue(rep.summary["last_frame_final_equal"])
        self.assertTrue(rep.summary["tamper_rejected"])
        self.assertTrue(rep.summary["reseal_forgery_rejected"])
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_hidden_enemy_invariance_details(self):
        rep = self.sur.run_hidden_enemy_invariance(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["invariance_ok"])
        self.assertEqual(rep.summary["state_digest_light"], rep.summary["state_digest_heavy"])
        self.assertGreater(rep.summary["ally_visible_heavy"], rep.summary["ally_visible_light"])
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_minimal_sim_world_offline_readback_cannot_prove_or_execute(self):
        from sim import Order, Slot, World
        from sim.map import Grid
        from tools import task_host_adapter as ha
        from tools.task_model import Goal, LeaseKind, PlanCandidate, TaskProposalRequest, TaskState, UnitOrderSpec

        world = World(
            Grid.plain(32, 20),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
        )
        knight = world.spawn(2, "knight", (10.0, 10.0))
        world.spawn(7, "villager", (20.0, 10.0))
        v0 = world.observe(2)
        ord_sim = Order(knight, "move", point=(16.0, 10.0))
        world.issue({2: [ord_sim]})

        snap0 = self.sur.snapshot_from_view("min-offline", v0, self.rules)
        self.assertIn("real_per_xs_execution_receipt", snap0.unknown_fields)
        self.assertEqual(snap0.source, ha.ObservationSource.OFFLINE_SIMULATOR_SURROGATE)

        session = ha.ShadowBypassSession("min-offline", 2)
        self.assertFalse(session.capability_report.live_verified)
        self.assertFalse(session.capability_report.can_prove_real_execution)
        rep0 = session.observe_step(snap0, auto_correlate_frame=False)
        session.register_goal(Goal("g-min", "min-offline", 2, "move", preferred_units=(knight,)))
        spec = UnitOrderSpec(knight, "move", point=(16.0, 10.0))
        out = session.propose_observed_base_task(
            TaskProposalRequest("g-min", "s-min", (knight,), LeaseKind.SQUAD, PlanCandidate("p-min", (spec,))),
            rep0.frame,
            base_orders=(spec,),
        )
        self.assertTrue(out.accepted and out.task is not None)

        world.step()
        snap1 = self.sur.snapshot_from_view("min-offline", world.observe(2), self.rules)
        rep1 = session.observe_step(snap1)
        self.assertTrue(rep1.readback_correlations)
        for corr in rep1.readback_correlations:
            self.assertNotEqual(corr.source_kind, ha.ReadbackSourceKind.REAL_HOST_READBACK)
            self.assertEqual(corr.status, ha.CorrelationStatus.UNKNOWN)
            self.assertFalse(corr.emitted_host_receipt)
            self.assertNotEqual(corr.host_receipt_status, "accepted")
        self.assertNotEqual(session.machine.get_task(out.task.task_id).state, TaskState.EXECUTING)

        # Direct correlate_from_frame on a standalone ReadbackCorrelator also refuses offline elevation
        standalone = ha.ReadbackCorrelator("min-offline", 2)
        standalone.register_command(ha.TrackedCommand(
            "b-standalone", "base_controller", True, "min-offline", 1, 2, 0, 10, knight, 1,
            LeaseKind.SQUAD, spec, lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-1",
        ))
        d_recs, d_rcpts = standalone.correlate_from_frame(rep1.frame)
        self.assertEqual(len(d_recs), 1)
        self.assertNotEqual(d_recs[0].source_kind, ha.ReadbackSourceKind.REAL_HOST_READBACK)
        self.assertEqual(d_recs[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(d_rcpts, ())
        self.assertNotEqual(standalone.get_command("b-standalone").status, ha.CorrelationStatus.PROVEN_EFFECTIVE)

    def test_optional_per_host_shadow_check_contract(self):
        res = self.sur.run_optional_per_host_shadow_check()
        self.assertEqual(res["schema"], "aoe2.task_host_shadow.v1")
        if res["available"]:
            self.assertFalse(res["live_verified"])
            self.assertTrue(res["report_identical"])
            self.assertTrue(res["session_digest_identical"])
            self.assertEqual(res["proven_base_readbacks"], 0)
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
