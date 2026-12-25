"""Public offline short surrogate scenario tests over sim.World and tools.command_control.

Skipped cleanly when the standalone ``sim`` package is not initialized on
``sys.path``, following the same convention as ``tests/loop_cases.py``.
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
class TaskSurrogateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sim import Rules
        from tools import task_surrogate as sur

        cls.rules = Rules.load()
        cls.sur = sur

    def test_all_five_acceptance_scenarios_pass_multi_seed(self):
        for seed in (1, 11, 42):
            with self.subTest(seed=seed):
                reports = self.sur.run_all_surrogate_scenarios(self.rules, seed=seed)
                self.assertEqual(len(reports), 5)
                for rep in reports:
                    self.assertTrue(rep.passed, msg=f"{rep.scenario} failed on seed={seed}: {rep.summary}")

    def test_continue_without_reissue_details(self):
        rep = self.sur.run_continue_without_reissue(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertGreaterEqual(rep.summary["under_attack_events"], 1)
        self.assertEqual(rep.summary["total_proposals"], 1)
        self.assertEqual(rep.summary["host_sent_proposals"], 1)
        self.assertTrue(rep.summary["bait_killed"])

    def test_pause_and_resume_after_change_details(self):
        rep = self.sur.run_pause_and_resume_after_change(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.summary["blocked_resume_seen"])
        self.assertGreater(rep.summary["resumed_lease_id"], rep.summary["first_lease_id"])
        self.assertGreater(rep.summary["resumed_grant_seq"], rep.summary["first_revoke_seq"])
        self.assertGreater(rep.summary["first_revoke_seq"], rep.summary["first_grant_seq"])
        self.assertEqual(rep.summary["resume_count"], 1)
        self.assertEqual(rep.summary["task_state"], "completed")

    def test_abandon_when_blocked_details(self):
        rep = self.sur.run_abandon_when_blocked(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.summary["blocked_resume_seen"])
        self.assertEqual(rep.summary["task_state"], "abandoned")
        self.assertEqual(rep.summary["host_sent_proposals"], 1)
        self.assertEqual(rep.summary["knight_hp_lost"], 0.0)
        self.assertIsNone(rep.summary["owner_after_abandon"])

    def test_no_preemption_contention_and_unknown_details(self):
        rep = self.sur.run_no_preemption_contention_and_unknown(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.summary["squad_contention_reason"], "lease_denied:unit_already_owned")
        self.assertEqual(rep.summary["unknown_hold_denial_reason"], "lease_denied:unknown_hold")
        self.assertEqual(rep.summary["queued_count"], 2)
        self.assertEqual(rep.summary["spent_food"], 100)

    def test_hidden_opponent_invariance_details(self):
        rep = self.sur.run_hidden_opponent_invariance(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.summary["obs_identical"])
        self.assertEqual(rep.summary["state_digest_light"], rep.summary["state_digest_heavy"])
        self.assertGreater(rep.summary["ally_visible_heavy"], rep.summary["ally_visible_light"])

    def test_serialization_recovery_mid_surrogate_run(self):
        from sim import Order, Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            EventKind,
            Goal,
            LeaseKind,
            PlanCandidate,
            TaskConfig,
            TaskEvent,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            UnitOrderSpec,
        )

        match_id = "surrogate-ser-recover"
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
            limit_s=20.0,
        )
        knight = world.spawn(2, "knight", (12.0, 12.0))
        scout = world.spawn(2, "scout", (19.0, 16.0))
        world.issue({2: [Order(scout, "guard")]})
        bait = world.spawn(7, "villager", (19.0, 12.0))
        tower = world.spawn(7, "tower", (24.0, 12.0))
        world.issue({7: [Order(bait, "idle")]})

        bus = CommandControl(world)
        bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
        ev = self.sur.SurrogateRaidEvaluator(self.rules)
        machine = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=1), evaluator=ev)

        obs0 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        bait_c = next(c.contact_id for c in obs0.visible_contacts if c.kind == "villager")
        machine.register_goal(Goal("g1", match_id, 2, "raid", target_contact_id=bait_c, preferred_units=(knight,)))
        out = machine.propose_task(
            TaskProposalRequest(
                "g1", "surrogate_raid", (knight,), LeaseKind.SQUAD,
                PlanCandidate("raid_direct", (UnitOrderSpec(knight, "attack", target_id=bait_c),), route_tag="direct"),
                lease_ttl_ticks=60,
            ),
            obs0,
        )
        bridge.apply_directives((out.lease_directive,))
        bridge.submit_proposals((out.order_proposal,))

        # Run until PAUSED, then serialize & restore into a fresh TaskStateMachine!
        restored = None
        cleared = False
        for step_idx in range(45):
            rc = bridge.translate_receipts(bus.step())
            view = world.observe(2)
            base_obs = self.sur.observe_seat(match_id, view, self.rules)
            haz = self.sur.detect_visible_defense_hazard(base_obs, self.rules, knight)
            obs = self.sur.observe_seat(
                match_id, view, self.rules,
                active_hazards=("route_hazard:defense",) if haz else (),
                cleared_causes=("route_hazard:defense",) if (cleared and not haz) else (),
            )
            active_m = restored if restored is not None else machine
            t = active_m.get_task(out.task.task_id)
            events = []
            if t.state == TaskState.EXECUTING and haz:
                events.append(TaskEvent(f"eh-{step_idx}", match_id, 2, obs.tick,
                                        EventKind.HAZARD_DETECTED, "route_hazard:defense", (knight,)))
            elif t.state == TaskState.PAUSED and restored is None:
                # Checkpoint & restore mid-pause!
                snap = machine.to_json()
                restored = TaskStateMachine.from_json(snap, evaluator=self.sur.SurrogateRaidEvaluator(self.rules))
                self.assertEqual(restored.state_digest(), machine.state_digest())
                active_m = restored
                if tower in world.units:
                    world.kill(world.units[tower], 0)
                cleared = True
            elif t.state == TaskState.PAUSED and cleared:
                events.append(TaskEvent(f"ec-{step_idx}", match_id, 2, obs.tick,
                                        EventKind.HAZARD_CLEARED, "route_hazard:defense", (knight,)))
            res = active_m.step(obs, events=events, receipts=rc)
            bridge.apply_directives(res.lease_directives)
            bridge.submit_proposals(res.order_proposals)
            if active_m.get_task(out.task.task_id).state == TaskState.COMPLETED:
                break

        audit(world)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.get_task(out.task.task_id).state, TaskState.COMPLETED)
        self.assertEqual(restored.get_task(out.task.task_id).resume_count, 1)
        self.assertNotIn(bait, world.units)

    def test_no_private_attribute_bypass_in_surrogate(self):
        src = Path(self.sur.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        bad = [
            (node.lineno, node.attr) for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr.startswith("_")
            and not (isinstance(node.value, ast.Name) and node.value.id == "self")
        ]
        self.assertEqual(bad, [])

    def test_cli_smoke(self):
        buf = StringIO()
        with redirect_stdout(buf):
            rc = self.sur.main(["--json"])
        self.assertEqual(rc, 0)
        rows = json.loads(buf.getvalue())
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["passed"] for r in rows))


if __name__ == "__main__":
    unittest.main()
