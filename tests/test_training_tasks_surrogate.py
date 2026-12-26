"""Public offline short surrogate scenario tests for training.tasks.surrogate.

Cleanly skipped when the standalone pinned ``sim`` package is not on ``sys.path``,
following the exact convention of ``tests/test_task_surrogate.py`` and
``tests/test_task_shadow_surrogate.py``.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
import unittest


def _simulator_available() -> bool:
    return find_spec("sim") is not None and all(
        find_spec(name) is not None for name in ("sim.rules", "sim.world", "sim.economy")
    )


SIM = unittest.skipUnless(_simulator_available(), "initialize AOE2_sim (sim.rules and sim.world)")


@SIM
class TrainingTasksSurrogateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sim import Rules
        from training.tasks import surrogate as sur

        cls.rules = Rules.load()
        cls.sur = sur

    def _assert_all_scenarios_pass(self, seed):
        reports = self.sur.run_all_task_decision_scenarios(self.rules, seed=seed)
        self.assertEqual(len(reports), 8)
        for rep in reports:
            with self.subTest(seed=seed, scenario=rep.scenario):
                self.assertTrue(rep.passed, msg=str(rep.summary))

    # One method per seed so the slow part can be split across processes
    def test_all_scenarios_pass_seed_1(self):
        self._assert_all_scenarios_pass(1)

    def test_all_scenarios_pass_seed_11(self):
        self._assert_all_scenarios_pass(11)

    def test_all_scenarios_pass_seed_42(self):
        self._assert_all_scenarios_pass(42)

    def test_blocked_vs_real_progress_details(self):
        rep = self.sur.run_blocked_vs_real_progress(self.rules, seed=11)
        walled, open_ground = rep.summary["walled"], rep.summary["open_ground"]
        self.assertEqual((walled["moved"], walled["progress_metric"], walled["last_progress_tick"]), (0.0, 0.0, 0))
        self.assertEqual(walled["first_stalled_tick"], 12)
        self.assertGreater(open_ground["progress_metric"], 1.0)
        self.assertIsNone(open_ground["first_stalled_tick"])
        for run in (walled, open_ground):
            self.assertEqual(run["order_proposals"], 1)
            self.assertGreaterEqual(run["continue_noops"], 3)

    def test_receipt_authority_details(self):
        rep = self.sur.run_receipt_authority_audit(self.rules, seed=11)
        verdicts = dict(rep.summary["verdicts"])
        self.assertEqual(verdicts.pop("genuine"), "proven")
        self.assertTrue(rep.summary["genuine_effect_observed"])
        self.assertEqual(len(verdicts), 8)
        self.assertNotIn("proven", verdicts.values())
        self.assertEqual(rep.summary["second_command_genuine"], "proven")
        self.assertNotEqual(rep.summary["second_command_late_first_receipt"], "proven")
        self.assertTrue(rep.summary["late_receipt_unbound"])

    def test_independent_squads_same_goal_type_details(self):
        rep = self.sur.run_independent_squads_same_goal_type(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertNotEqual(rep.summary["alpha_initial_candidate"], rep.summary["beta_initial_candidate"])
        self.assertEqual(rep.summary["beta_order_proposals"], 1)
        self.assertGreaterEqual(rep.summary["beta_continue_noops"], 1)
        self.assertTrue(rep.summary["beta_target_killed"])
        self.assertEqual(rep.summary["alpha_hp"], 100.0)

    def test_continue_no_reissue_and_event_resilience_details(self):
        rep = self.sur.run_continue_no_reissue_and_event_resilience(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.summary["order_proposals"], 1)
        self.assertGreaterEqual(rep.summary["continue_noops"], 1)
        self.assertGreaterEqual(rep.summary["dup_ignored"], 2)
        self.assertTrue(rep.summary["order_invariance_exact"])

    def test_observation_change_and_safe_resume_details(self):
        rep = self.sur.run_observation_change_and_safe_resume(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertFalse(rep.summary["tower_visible_at_t0"])
        self.assertTrue(rep.summary["masked_old_resume_seen"])
        self.assertTrue(rep.summary["forced_illegal_caught"])
        self.assertGreater(rep.summary["resumed_lease_id"], rep.summary["first_lease_id"])
        self.assertGreater(rep.summary["resumed_grant_seq"], rep.summary["first_revoke_seq"])
        self.assertGreater(rep.summary["first_revoke_seq"], rep.summary["first_grant_seq"])
        self.assertEqual(rep.summary["final_state"], "completed")
        self.assertTrue(rep.summary["bait_killed"])

    def test_same_parent_counterfactual_audit_details(self):
        rep = self.sur.run_same_parent_counterfactual_audit(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.summary["parent_unchanged"])
        arms = rep.summary["arm_summaries"]
        self.assertEqual(arms["continue_into_fire"]["attribution"], "continue_no_new_order_observed")
        self.assertLess(arms["continue_into_fire"]["hp_delta"], 0.0)
        self.assertEqual(arms["pause_executed"]["attribution"], "executed_and_observed")
        self.assertEqual(arms["pause_executed"]["hp_delta"], 0.0)
        self.assertEqual(arms["disengage_executed"]["attribution"], "executed_and_observed")
        self.assertEqual(arms["disengage_executed"]["hp_delta"], 0.0)
        self.assertGreater(arms["disengage_executed"]["mean_displacement"], 1.0)
        self.assertEqual(arms["disengage_unexecuted_counterexample"]["attribution"], "not_executed_on_host")
        self.assertLess(arms["disengage_unexecuted_counterexample"]["hp_delta"], 0.0)
        for arm in arms.values():
            self.assertFalse(arm["payment_occurred"])

    def test_counterexamples_audit_details(self):
        rep = self.sur.run_counterexamples_audit(self.rules, seed=11)
        self.assertTrue(rep.passed)
        for k, v in rep.summary.items():
            self.assertTrue(v, msg=f"counterexample check failed: {k}")

    def test_hidden_opponent_invariance_details(self):
        rep = self.sur.run_hidden_opponent_invariance(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.summary["obs_identical"])
        self.assertTrue(rep.summary["events_identical"])
        self.assertTrue(rep.summary["moments_identical"])
        self.assertTrue(rep.summary["suggestions_identical"])
        self.assertTrue(rep.summary["state_digest_identical"])
        self.assertGreater(rep.summary["ally_max_visible_heavy"], rep.summary["ally_max_visible_light"])

    def test_same_parent_external_override_counterexample_arm(self):
        from sim import Order, Slot, World
        from sim.map import Grid
        from tools.task_model import Goal, TaskConfig
        from training.tasks import (
            CausalAttributionStatus,
            ContinueHoldBaselineScorer,
            DeterministicFeatureScorer,
            SeatTaskDecisionController,
            TaskMenuConfig,
        )

        match_id = "t5-override-arm"
        world = World(
            Grid.plain(48, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
            limit_s=20.0,
        )
        knight = world.spawn(2, "knight", (11.0, 12.0))
        scout = world.spawn(2, "scout", (17.5, 20.6))
        world.issue({2: [Order(scout, "move", point=(23.0, 20.6))]})
        bait = world.spawn(7, "villager", (17.5, 12.0))
        world.spawn(7, "town_center", (24.0, 12.0), garrison=8)
        world.issue({7: [Order(bait, "idle")]})

        ctrl = SeatTaskDecisionController(
            match_id, 2,
            task_config=TaskConfig(event_debounce_ticks=1),
            menu_config=TaskMenuConfig(defense_danger_radius=9.5),
            scorer=DeterministicFeatureScorer("balanced"),
            evidence_source="offline_public_sim_surrogate",
            hazard_margin=3.0,
        )
        env = self.sur.TaskSurrogateEnv(match_id, world, self.rules, {2: ctrl}, unit_group_maps={2: {knight: 4}})
        c_bait = self.sur._find_visible_contact_near(world.observe(2), kind="villager", near=(17.5, 12.0))
        ctrl.register_goal(Goal("g-ov", match_id, 2, "raid", target_contact_id=c_bait, preferred_units=(knight,)))
        p = env.propose_squad_task(2, goal_id="g-ov", squad_id="ov_sq", unit_ids=(knight,), commitment_ticks=25)
        tid = p.proposal_outcome.task.task_id
        for _ in range(25):
            if any(m.intent.task_id == tid for m in env.fork().step_all()[2].moments):
                break
            env.step_all()
        comp = self.sur.compare_same_parent_candidates(
            env,
            seat=2,
            task_id=tid,
            horizon_ticks=8,
            arms=(
                self.sur.BranchArmSpec("clean_disengage", "adjust_disengage_safe", execute_on_host=True,
                                       continuation_scorer=ContinueHoldBaselineScorer()),
                self.sur.BranchArmSpec("contended_override", "continue_current", execute_on_host=True,
                                       inject_external_override=True,
                                       continuation_scorer=ContinueHoldBaselineScorer()),
            ),
        )
        self.assertTrue(comp.parent_unchanged)
        by_name = {a.arm_name: a for a in comp.arms}
        cb_ov = by_name["contended_override"].observed_effect.causal_boundary
        self.assertTrue(cb_ov.control_lost)
        self.assertEqual(cb_ov.attribution_status, CausalAttributionStatus.CONTROL_LOST_OR_INVALIDATED)

    def test_surrogate_cli_json_output(self):
        buf = StringIO()
        with redirect_stdout(buf):
            rc = self.sur.main(["--seed", "11", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"])
        self.assertFalse(payload["uses_trained_weights"])
        self.assertFalse(payload["live_verified"])
        self.assertFalse(payload["formal_tactical_q_labels"])
        self.assertEqual(len(payload["scenarios"]), 8)


if __name__ == "__main__":
    unittest.main()
