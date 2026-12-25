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

    def test_real_host_delayed_vs_normal_old_lease_revoked_and_repeat_revoke(self):
        from sim import Order, Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            ActionStatus,
            DecisionKind,
            EvaluationDecision,
            EventKind,
            Goal,
            InterruptCause,
            LeaseKind,
            LeaseState,
            PlanCandidate,
            ReceiptStatus,
            TaskConfig,
            TaskEvent,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            UnitOrderSpec,
        )

        def run_case(delay_old_revoked: bool) -> dict:
            match_id = "surrogate-order-control"
            world = World(
                Grid.plain(44, 24),
                [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                seed=11,
                rules=self.rules,
                hz=4,
                limit_s=20.0,
            )
            knight = world.spawn(2, "knight", (12.0, 12.0))
            world.spawn(7, "villager", (28.0, 12.0))
            bus = CommandControl(world)
            bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
            machine = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=0))
            machine.register_goal(Goal("g1", match_id, 2, "move", preferred_units=(knight,)))

            obs0 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            out = machine.propose_task(
                TaskProposalRequest(
                    "g1", "surrogate", (knight,), LeaseKind.SQUAD,
                    PlanCandidate("move_1", (UnitOrderSpec(knight, "move", point=(18.0, 12.0)),), route_tag="r1"),
                    lease_ttl_ticks=60,
                ),
                obs0,
            )
            assert out.accepted and out.lease_directive and out.order_proposal
            tid = out.task.task_id
            old_lease_id = out.lease.lease_id
            old_grant_seq = out.lease.grant_seq
            bridge.apply_directives((out.lease_directive,))
            bridge.submit_proposals((out.order_proposal,))

            # Tick 1: confirm initial move
            rc1 = bridge.translate_receipts(bus.step())
            obs1 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            machine.step(obs1, receipts=rc1)
            self.assertEqual(machine.get_task(tid).state, TaskState.EXECUTING)

            # Tick 2: pause task -> revoke old lease 1 (grant_seq=1)
            rc2 = bridge.translate_receipts(bus.step())
            obs2 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("haz:1",))

            class _PauseEval:
                def evaluate(self, ctx):
                    return EvaluationDecision(
                        kind=DecisionKind.INTERRUPT_PAUSE,
                        interrupt_cause=InterruptCause("haz:1", EventKind.HAZARD_DETECTED, "eh1", ctx.observation.tick,
                                                       hazardous_route_tag="r1"),
                    )

            res_p = machine.step(
                obs2,
                events=(TaskEvent("eh1", match_id, 2, obs2.tick, EventKind.HAZARD_DETECTED, "haz:1", (knight,), task_id=tid),),
                receipts=rc2,
                evaluator=_PauseEval(),
            )
            bridge.apply_directives(res_p.lease_directives)
            self.assertEqual(machine.get_task(tid).state, TaskState.PAUSED)

            # Tick 3: real CommandControl revokes old lease, issues real guard, emits REVOKED + ACCEPTED(guard) + RELEASED!
            rc3 = bridge.translate_receipts(bus.step())
            self.assertEqual(world.units[knight].order.verb, "guard")
            self.assertIsNone(bus.owner(2, knight))
            held_revoked = tuple(r for r in rc3 if r.status == ReceiptStatus.REVOKED)
            self.assertEqual(len(held_revoked), 1)
            self.assertEqual((held_revoked[0].lease_id, held_revoked[0].lease_grant_seq), (old_lease_id, old_grant_seq))
            deliver_rc3 = tuple(r for r in rc3 if r.status != ReceiptStatus.REVOKED) if delay_old_revoked else rc3
            obs3 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("haz:1",))
            machine.step(obs3, receipts=deliver_rc3)
            self.assertEqual(machine.get_lease(old_lease_id).state, LeaseState.RELEASED)

            # Tick 4: resume on new lease 2 (grant_seq=4) with fresh move order
            rc4 = bridge.translate_receipts(bus.step())
            obs4 = self.sur.observe_seat(match_id, world.observe(2), self.rules, cleared_causes=("haz:1",))

            class _ResumeEval:
                def evaluate(self, ctx):
                    return EvaluationDecision(
                        kind=DecisionKind.RESUME,
                        candidate=PlanCandidate("move_2", (UnitOrderSpec(knight, "move", point=(22.0, 12.0)),),
                                                route_tag="r2", route_safe=True),
                        compared_plan_ids=("move_1", "move_2", "abandon"),
                    )

            res_res = machine.step(
                obs4,
                events=(TaskEvent("ec1", match_id, 2, obs4.tick, EventKind.HAZARD_CLEARED, "haz:1", (knight,), task_id=tid),),
                receipts=rc4,
                evaluator=_ResumeEval(),
            )
            bridge.apply_directives(res_res.lease_directives)
            bridge.submit_proposals(res_res.order_proposals)
            new_lease_id = machine.get_task(tid).active_lease_id
            new_grant_seq = machine.get_task(tid).active_lease_grant_seq
            self.assertEqual((new_lease_id, new_grant_seq), (2, 4))

            # Tick 5: real CommandControl confirms new move on lease 2!
            rc5 = bridge.translate_receipts(bus.step())
            obs5 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            machine.step(obs5, receipts=rc5)
            self.assertEqual(machine.get_task(tid).state, TaskState.EXECUTING)
            self.assertEqual(machine.get_task(tid).current_action.status, ActionStatus.CONFIRMED)

            # Tick 6: in delayed branch, deliver the late real REVOKED receipt for lease 1 + repeat request_revoke(lease 1)!
            rc6 = bridge.translate_receipts(bus.step())
            obs6 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            res6 = machine.step(obs6, receipts=(rc6 + held_revoked) if delay_old_revoked else rc6)
            if delay_old_revoked:
                self.assertEqual(res6.rejected_receipts, ((held_revoked[0].receipt_id, "stale_closed_lease"),))
                self.assertEqual(machine.request_revoke(old_lease_id, tick=obs6.tick, reason="repeat_old"), ((), ()))
            bridge.apply_directives(res6.lease_directives)
            bridge.submit_proposals(res6.order_proposals)

            # Tick 7: verify real host and state machine continue executing cleanly
            rc7 = bridge.translate_receipts(bus.step())
            obs7 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            machine.step(obs7, receipts=rc7)
            audit(world)
            return {
                "task_state": machine.get_task(tid).state,
                "action_status": machine.get_task(tid).current_action.status,
                "active_lease_id": machine.get_task(tid).active_lease_id,
                "active_lease_state": machine.get_lease(new_lease_id).state,
                "host_owner_active": bus.owner(2, knight) is not None,
                "knight_pos": world.units[knight].pos,
                "knight_order_verb": world.units[knight].order.verb,
            }

        normal = run_case(delay_old_revoked=False)
        delayed = run_case(delay_old_revoked=True)
        self.assertEqual(normal["task_state"], TaskState.EXECUTING)
        self.assertEqual(delayed, normal)

    def test_real_host_two_unit_competing_resume_no_double_control(self):
        from sim import Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            DecisionKind,
            EvaluationDecision,
            EventKind,
            Goal,
            InterruptCause,
            LeaseKind,
            PlanCandidate,
            TaskConfig,
            TaskEvent,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            UnitOrderSpec,
        )

        match_id = "surrogate-two-unit-rival"
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
            limit_s=20.0,
        )
        k1 = world.spawn(2, "knight", (10.0, 12.0))
        k2 = world.spawn(2, "knight", (11.0, 14.0))
        world.spawn(7, "villager", (30.0, 12.0))
        bus = CommandControl(world)
        bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
        machine = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=0))
        machine.register_goal(Goal("g-orig", match_id, 2, "raid", preferred_units=(k1, k2)))
        machine.register_goal(Goal("g-rival", match_id, 2, "flank", preferred_units=(k2,)))

        obs0 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        out1 = machine.propose_task(
            TaskProposalRequest(
                "g-orig", "orig", (k1, k2), LeaseKind.SQUAD,
                PlanCandidate("p1", (UnitOrderSpec(k1, "move", point=(16.0, 12.0)),
                                     UnitOrderSpec(k2, "move", point=(16.0, 14.0))), route_tag="r1"),
                lease_ttl_ticks=60,
            ),
            obs0,
        )
        bridge.apply_directives((out1.lease_directive,))
        bridge.submit_proposals((out1.order_proposal,))

        # Confirm then pause & release on real CommandControl
        rc1 = bridge.translate_receipts(bus.step())
        obs1 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        machine.step(obs1, receipts=rc1)
        self.assertEqual(machine.get_task(out1.task.task_id).state, TaskState.EXECUTING)

        rc2 = bridge.translate_receipts(bus.step())
        obs2 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("haz:1",))

        class _PauseEval:
            def evaluate(self, ctx):
                return EvaluationDecision(
                    kind=DecisionKind.INTERRUPT_PAUSE,
                    interrupt_cause=InterruptCause("haz:1", EventKind.HAZARD_DETECTED, "eh1", ctx.observation.tick,
                                                   hazardous_route_tag="r1"),
                )

        res_p = machine.step(
            obs2,
            events=(TaskEvent("eh1", match_id, 2, obs2.tick, EventKind.HAZARD_DETECTED, "haz:1", (k1, k2)),),
            receipts=rc2,
            evaluator=_PauseEval(),
        )
        bridge.apply_directives(res_p.lease_directives)

        rc3 = bridge.translate_receipts(bus.step())
        obs3 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("haz:1",))
        machine.step(obs3, receipts=rc3)
        self.assertIsNone(machine.owner_of(k1))
        self.assertIsNone(machine.owner_of(k2))
        self.assertIsNone(bus.owner(2, k2))

        # Competing task legitimately acquires k2 on both TaskStateMachine and CommandControl!
        out2 = machine.propose_task(
            TaskProposalRequest(
                "g-rival", "rival", (k2,), LeaseKind.SQUAD,
                PlanCandidate("p_rival", (UnitOrderSpec(k2, "move", point=(24.0, 14.0)),)),
                lease_ttl_ticks=60,
            ),
            obs3,
        )
        self.assertTrue(out2.accepted)
        bridge.apply_directives((out2.lease_directive,))
        bridge.submit_proposals((out2.order_proposal,))
        rival_host_lease = bus.owner(2, k2)
        self.assertIsNotNone(rival_host_lease)

        rc4 = bridge.translate_receipts(bus.step())
        # Unit k1 disappears before T1 attempts resume!
        world.kill(world.units[k1], 0)
        obs4 = self.sur.observe_seat(match_id, world.observe(2), self.rules, cleared_causes=("haz:1",))

        class _ResumeEval:
            def evaluate(self, ctx):
                if ctx.task.task_id == out1.task.task_id:
                    return EvaluationDecision(
                        kind=DecisionKind.RESUME,
                        candidate=PlanCandidate("p_res", (UnitOrderSpec(k1, "guard"), UnitOrderSpec(k2, "guard")),
                                                route_tag="r2", route_safe=True),
                        compared_plan_ids=("p1", "p_res"),
                    )
                return EvaluationDecision(kind=DecisionKind.CONTINUE)

        res4 = machine.step(
            obs4,
            events=(TaskEvent("ec1", match_id, 2, obs4.tick, EventKind.HAZARD_CLEARED, "haz:1", (k1, k2)),),
            receipts=rc4,
            evaluator=_ResumeEval(),
        )
        self.assertEqual(machine.get_task(out1.task.task_id).state, TaskState.INVALIDATED)
        self.assertEqual(machine.get_task(out2.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(len(res4.base_yields), 1)
        by = res4.base_yields[0]
        self.assertEqual(by.unit_ids, ())
        self.assertEqual(by.contended_unit_ids, (k2,))
        self.assertEqual(by.invalid_unit_ids, (k1,))
        self.assertEqual(by.pending_handover_unit_ids, ())
        self.assertFalse(by.ownership_settled)
        # Rival keeps exclusive control in both TaskStateMachine and real CommandControl!
        self.assertEqual(machine.owner_of(k2).lease_id, out2.lease.lease_id)
        self.assertIs(bus.owner(2, k2), rival_host_lease)
        x_before = world.units[k2].pos[0]
        bus.step()
        self.assertGreater(world.units[k2].pos[0], x_before)
        audit(world)

    def test_real_host_receipt_correlation_and_snapshot_tamper_negatives(self):
        import copy
        from sim import Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            ActionStatus,
            DecisionKind,
            EvaluationDecision,
            Goal,
            HostReceipt,
            LeaseKind,
            PlanCandidate,
            ReceiptStatus,
            TaskConfig,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            UnitOrderSpec,
            canonical_digest,
        )

        match_id = "surrogate-rcpt-snap"
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(6, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
            limit_s=20.0,
        )
        k1 = world.spawn(2, "knight", (10.0, 12.0))
        k2 = world.spawn(2, "knight", (12.0, 14.0))
        k6 = world.spawn(6, "knight", (15.0, 18.0))
        world.spawn(7, "villager", (32.0, 12.0))
        bus = CommandControl(world)
        bridge2 = self.sur.CommandControlHostBridge(match_id, 2, bus)
        bridge6 = self.sur.CommandControlHostBridge(match_id, 6, bus)

        # Advance world to tick 5 before proposing guard!
        for _ in range(5):
            bus.step()
        self.assertEqual(world.tick, 5)

        m2 = TaskStateMachine(match_id, 2, config=TaskConfig(receipt_timeout_ticks=3))
        m6 = TaskStateMachine(match_id, 6, config=TaskConfig(receipt_timeout_ticks=3))
        m2.register_goal(Goal("ga", match_id, 2, "hold_a", preferred_units=(k1,)))
        m2.register_goal(Goal("gb", match_id, 2, "hold_b", preferred_units=(k2,)))
        m6.register_goal(Goal("g6", match_id, 6, "hold_6", preferred_units=(k6,)))

        obs2_t5 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        obs6_t5 = self.sur.observe_seat(match_id, world.observe(6), self.rules)
        oa = m2.propose_task(
            TaskProposalRequest("ga", "ca", (k1,), LeaseKind.SQUAD,
                                PlanCandidate("pa", (UnitOrderSpec(k1, "guard"),)), deadline_ticks=10),
            obs2_t5,
        )
        ob = m2.propose_task(
            TaskProposalRequest("gb", "cb", (k2,), LeaseKind.SQUAD,
                                PlanCandidate("pb", (UnitOrderSpec(k2, "guard"),)), deadline_ticks=30),
            obs2_t5,
        )
        o6 = m6.propose_task(
            TaskProposalRequest("g6", "c6", (k6,), LeaseKind.SQUAD,
                                PlanCandidate("p6", (UnitOrderSpec(k6, "guard"),))),
            obs6_t5,
        )
        bridge2.apply_directives((oa.lease_directive, ob.lease_directive))
        bridge2.submit_proposals((oa.order_proposal, ob.order_proposal))
        bridge6.apply_directives((o6.lease_directive,))
        bridge6.submit_proposals((o6.order_proposal,))

        # Real host executes tick 5 -> save authentic receipts to deliver 1 tick delayed at tick 6!
        cc_r5 = bus.step()
        real_rc2_t5 = bridge2.translate_receipts(cc_r5)
        real_rc6_t5 = bridge6.translate_receipts(cc_r5)

        obs2_t6 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        obs6_t6 = self.sur.observe_seat(match_id, world.observe(6), self.rules)
        # First inject tick-4 wrong-verb receipt and legacy empty-verb receipt for Task A -> both rejected!
        res_bad = m2.step(
            obs2_t6,
            receipts=(
                HostReceipt("bad-t4-move", match_id, 2, 4, oa.lease.lease_id, oa.lease.grant_seq, 1,
                            ReceiptStatus.ACCEPTED, unit_id=k1, order_verb="move"),
                HostReceipt("bad-legacy", match_id, 2, 5, oa.lease.lease_id, oa.lease.grant_seq, 1,
                            ReceiptStatus.ACCEPTED, unit_id=k1, order_verb=""),
            ),
        )
        self.assertEqual(res_bad.rejected_receipts, (
            ("bad-t4-move", "receipt_tick_before_lease_grant"),
            ("bad-legacy", "unproven_receipt_missing_verb"),
        ))
        self.assertEqual(m2.get_task(oa.task.task_id).state, TaskState.PROPOSED)
        self.assertEqual(m2.get_task(oa.task.task_id).current_action.status, ActionStatus.PROPOSED)

        # Now deliver authentic real CommandControl receipts (1 tick delayed) -> cleanly confirm EXECUTING!
        bus.step()
        obs2_t7 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        obs6_t7 = self.sur.observe_seat(match_id, world.observe(6), self.rules)
        m2.step(obs2_t7, receipts=real_rc2_t5)
        m6.step(obs6_t7, receipts=real_rc6_t5)
        self.assertEqual(m2.get_task(oa.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(m2.get_task(ob.task.task_id).state, TaskState.EXECUTING)

        # Legitimate snapshot round-trip succeeds with identical digest!
        snap2 = m2.to_dict()
        snap6 = m6.to_dict()
        restored2 = TaskStateMachine.from_dict(snap2)
        self.assertEqual(restored2.state_digest(), m2.state_digest())

        # Recomputed-SHA tamper #1: Task A points to Task B's lease -> rejected BEFORE any directive can be emitted!
        tampered_xref = copy.deepcopy(snap2)
        tampered_xref["body"]["tasks"][0]["active_lease_id"] = ob.lease.lease_id
        tampered_xref["body"]["tasks"][0]["active_lease_grant_seq"] = ob.lease.grant_seq
        tampered_xref["sha256"] = canonical_digest(tampered_xref["body"])
        self.assertRaises(ValueError, TaskStateMachine.from_dict, tampered_xref)

        # Recomputed-SHA tamper #2: legal seat 6 history spliced into seat 2 snapshot -> rejected, evaluator never sees it!
        tampered_cross_seat = copy.deepcopy(snap2)
        foreign_tr = copy.deepcopy(snap6["body"]["transitions"][-1])
        foreign_tr["seq"] = tampered_cross_seat["body"]["transition_seq"] + 1
        tampered_cross_seat["body"]["transitions"].append(foreign_tr)
        tampered_cross_seat["body"]["transition_seq"] += 1
        tampered_cross_seat["sha256"] = canonical_digest(tampered_cross_seat["body"])
        seen_history_seats: list[int] = []

        class _ProbeEval:
            def evaluate(self, ctx):
                seen_history_seats.extend(tr.seat for tr in ctx.own_history)
                return EvaluationDecision(kind=DecisionKind.CONTINUE)

        self.assertRaises(ValueError, TaskStateMachine.from_dict, tampered_cross_seat, evaluator=_ProbeEval())
        self.assertEqual(seen_history_seats, [])
        audit(world)

    def test_real_host_same_tick_release_resume_vs_next_tick_control_and_multitask_handover(self):
        from sim import Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            ActionStatus,
            DecisionKind,
            EvaluationDecision,
            EventKind,
            Goal,
            InterruptCause,
            LeaseKind,
            LeaseState,
            PlanCandidate,
            ReceiptStatus,
            TaskConfig,
            TaskEvent,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            UnitOrderSpec,
        )

        # Part A: Exact P2-1 target (tick 2 real release + same-tick cause clear -> grant 2 + move, NO contradictory BaseYield)
        # vs Positive control (cause clears 1 tick later on tick 3 -> tick 2 settled release, tick 3 separate grant).
        def run_single_unit(clear_same_tick: bool, delay_old_revoked: bool = False):
            match_id = f"surrogate-p21-{int(clear_same_tick)}-{int(delay_old_revoked)}"
            world = World(
                Grid.plain(44, 24),
                [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                seed=11,
                rules=self.rules,
                hz=4,
                limit_s=20.0,
            )
            knight = world.spawn(2, "knight", (12.0, 12.0))
            world.spawn(7, "villager", (28.0, 12.0))
            bus = CommandControl(world)
            bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
            machine = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=0))
            machine.register_goal(Goal("g1", match_id, 2, "move", preferred_units=(knight,)))

            obs0 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            out = machine.propose_task(
                TaskProposalRequest(
                    "g1", "c1", (knight,), LeaseKind.SQUAD,
                    PlanCandidate("p1", (UnitOrderSpec(knight, "move", point=(18.0, 12.0)),), route_tag="r1"),
                    lease_ttl_ticks=60,
                ),
                obs0,
            )
            assert out.accepted and out.lease_directive and out.order_proposal
            tid = out.task.task_id
            old_lid = out.lease.lease_id
            bridge.apply_directives((out.lease_directive,))
            bridge.submit_proposals((out.order_proposal,))

            # Tick 1: confirm initial move and pause immediately on hazard -> revoke lease 1
            rc1 = bridge.translate_receipts(bus.step())
            obs1 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("haz:1",))

            class _PauseEval:
                def evaluate(self, ctx):
                    return EvaluationDecision(
                        kind=DecisionKind.INTERRUPT_PAUSE,
                        interrupt_cause=InterruptCause("haz:1", EventKind.HAZARD_DETECTED, "eh1",
                                                       ctx.observation.tick, hazardous_route_tag="r1"),
                    )

            res1 = machine.step(
                obs1,
                events=(TaskEvent("eh1", match_id, 2, obs1.tick, EventKind.HAZARD_DETECTED, "haz:1",
                                  (knight,), task_id=tid),),
                receipts=rc1,
                evaluator=_PauseEval(),
            )
            bridge.apply_directives(res1.lease_directives)
            self.assertEqual(machine.get_task(tid).state, TaskState.PAUSED)

            # Tick 2: real CommandControl releases lease 1!
            rc2_all = bridge.translate_receipts(bus.step())
            held_rev = tuple(r for r in rc2_all if r.status == ReceiptStatus.REVOKED)
            rc2 = tuple(r for r in rc2_all if r.status != ReceiptStatus.REVOKED) if delay_old_revoked else rc2_all
            self.assertIsNone(bus.owner(2, knight))

            class _ResumeEval:
                def evaluate(self, ctx):
                    return EvaluationDecision(
                        kind=DecisionKind.RESUME,
                        candidate=PlanCandidate("p2", (UnitOrderSpec(knight, "move", point=(24.0, 12.0)),),
                                                route_tag="r2", route_safe=True),
                        compared_plan_ids=("p1", "p2", "abandon"),
                    )

            obs2 = self.sur.observe_seat(
                match_id, world.observe(2), self.rules,
                active_hazards=() if clear_same_tick else ("haz:1",),
                cleared_causes=("haz:1",) if clear_same_tick else (),
            )
            res2 = machine.step(
                obs2,
                events=(
                    (TaskEvent("ec1", match_id, 2, obs2.tick, EventKind.HAZARD_CLEARED, "haz:1",
                               (knight,), task_id=tid),)
                    if clear_same_tick else ()
                ),
                receipts=rc2,
                evaluator=_ResumeEval() if clear_same_tick else None,
            )
            bridge.apply_directives(res2.lease_directives)
            bridge.submit_proposals(res2.order_proposals)
            self.assertEqual(bridge.grant_errors, [])

            # Tick 3: confirm new move (in same-tick branch) OR clear cause & resume (in positive control)
            rc3 = bridge.translate_receipts(bus.step())
            obs3 = self.sur.observe_seat(
                match_id, world.observe(2), self.rules,
                cleared_causes=() if clear_same_tick else ("haz:1",),
            )
            res3 = machine.step(
                obs3,
                events=(
                    ()
                    if clear_same_tick
                    else (TaskEvent("ec1", match_id, 2, obs3.tick, EventKind.HAZARD_CLEARED, "haz:1",
                                    (knight,), task_id=tid),)
                ),
                receipts=rc3,
                evaluator=None if clear_same_tick else _ResumeEval(),
            )
            bridge.apply_directives(res3.lease_directives)
            bridge.submit_proposals(res3.order_proposals)
            self.assertEqual(bridge.grant_errors, [])

            # Tick 4: step host and deliver delayed old REVOKED (if any) -> must be rejected cleanly without affecting lease 2!
            rc4 = bridge.translate_receipts(bus.step())
            obs4 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            res4 = machine.step(obs4, receipts=(rc4 + held_rev) if delay_old_revoked else rc4)
            if delay_old_revoked:
                self.assertEqual(res4.rejected_receipts, ((held_rev[0].receipt_id, "stale_closed_lease"),))
            audit(world)
            return {
                "knight": knight,
                "tid": tid,
                "old_lid": old_lid,
                "machine": machine,
                "bus": bus,
                "world": world,
                "res2": res2,
                "res3": res3,
            }

        same = run_single_unit(clear_same_tick=True, delay_old_revoked=False)
        same_async = run_single_unit(clear_same_tick=True, delay_old_revoked=True)
        ctrl = run_single_unit(clear_same_tick=False, delay_old_revoked=False)

        # Target same-tick case: lease 2 + move granted at tick 2, ZERO contradictory BaseYield, host executes move!
        for case in (same, same_async):
            r2 = case["res2"]
            k = case["knight"]
            m = case["machine"]
            self.assertEqual(r2.tick, 2)
            self.assertEqual(len(r2.lease_directives), 1)
            self.assertEqual((r2.lease_directives[0].directive_kind, r2.lease_directives[0].lease_id), ("grant", 2))
            self.assertEqual(len(r2.order_proposals), 1)
            self.assertEqual(r2.order_proposals[0].lease_id, 2)
            self.assertEqual(r2.base_yields, ())
            self.assertEqual(m.owner_of(k).lease_id, 2)
            self.assertEqual(m.get_lease(case["old_lid"]).state, LeaseState.RELEASED)
            self.assertEqual(m.get_task(case["tid"]).state, TaskState.EXECUTING)
            self.assertEqual(m.get_task(case["tid"]).current_action.status, ActionStatus.CONFIRMED)
            self.assertIsNotNone(case["bus"].owner(2, k))
            self.assertEqual(case["world"].units[k].order.verb, "move")
            self.assertEqual(TaskStateMachine.from_json(m.to_json()).state_digest(), m.state_digest())

        # Positive control: tick 2 normal settled release (no grant), tick 3 separate grant (no yield)
        self.assertEqual(len(ctrl["res2"].base_yields), 1)
        self.assertEqual(ctrl["res2"].base_yields[0].unit_ids, (ctrl["knight"],))
        self.assertTrue(ctrl["res2"].base_yields[0].ownership_settled)
        self.assertEqual(ctrl["res2"].lease_directives, ())
        self.assertEqual(ctrl["res2"].order_proposals, ())
        self.assertEqual(len(ctrl["res3"].lease_directives), 1)
        self.assertEqual(ctrl["res3"].lease_directives[0].lease_id, 2)
        self.assertEqual(ctrl["res3"].base_yields, ())
        self.assertEqual(ctrl["machine"].get_task(ctrl["tid"]).state, TaskState.EXECUTING)

        # Part B: Real host multi-task same-tick 2-unit handover:
        # Task 1 releases (k1, k2) on tick 4; Task 2 legally resumes on (k2,) same tick -> k1 yielded, k2 contended!
        match_id = "surrogate-p21-multitask"
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
            limit_s=20.0,
        )
        k1 = world.spawn(2, "knight", (10.0, 10.0))
        k2 = world.spawn(2, "knight", (10.0, 14.0))
        world.spawn(7, "villager", (30.0, 12.0))
        bus = CommandControl(world)
        bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
        m = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=0))
        m.register_goal(Goal("g-two", match_id, 2, "squad", preferred_units=(k1, k2)))
        m.register_goal(Goal("g-k2", match_id, 2, "flank", preferred_units=(k2,)))

        obs0 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        o2 = m.propose_task(
            TaskProposalRequest("g-k2", "flank", (k2,), LeaseKind.SQUAD,
                                PlanCandidate("pk2", (UnitOrderSpec(k2, "move", point=(16.0, 14.0)),), route_tag="rk2")),
            obs0,
        )
        bridge.apply_directives((o2.lease_directive,))
        bridge.submit_proposals((o2.order_proposal,))
        rc1 = bridge.translate_receipts(bus.step())
        obs1 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("h2",))
        res_p2 = m.step(
            obs1,
            events=(TaskEvent("eh2", match_id, 2, obs1.tick, EventKind.HAZARD_DETECTED, "h2", (k2,),
                              task_id=o2.task.task_id),),
            receipts=rc1,
            evaluator=type("_E", (), {"evaluate": lambda self, ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("h2", EventKind.HAZARD_DETECTED, "eh2", ctx.observation.tick,
                                               hazardous_route_tag="rk2"),
            )})(),
        )
        bridge.apply_directives(res_p2.lease_directives)
        rc2 = bridge.translate_receipts(bus.step())
        obs2 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("h2",))
        m.step(obs2, receipts=rc2)
        self.assertIsNone(bus.owner(2, k2))

        o1 = m.propose_task(
            TaskProposalRequest("g-two", "squad", (k1, k2), LeaseKind.SQUAD,
                                PlanCandidate("psq", (UnitOrderSpec(k1, "move", point=(16.0, 10.0)),
                                                      UnitOrderSpec(k2, "move", point=(16.0, 14.0))), route_tag="rsq")),
            obs2,
        )
        self.assertTrue(o1.accepted)
        bridge.apply_directives((o1.lease_directive,))
        bridge.submit_proposals((o1.order_proposal,))
        rc3 = bridge.translate_receipts(bus.step())
        obs3 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("h1", "h2"))
        res_p1 = m.step(
            obs3,
            events=(TaskEvent("eh1", match_id, 2, obs3.tick, EventKind.HAZARD_DETECTED, "h1", (k1, k2),
                              task_id=o1.task.task_id),),
            receipts=rc3,
            evaluator=type("_E", (), {"evaluate": lambda self, ctx: (
                EvaluationDecision(
                    kind=DecisionKind.INTERRUPT_PAUSE,
                    interrupt_cause=InterruptCause("h1", EventKind.HAZARD_DETECTED, "eh1", ctx.observation.tick,
                                                   hazardous_route_tag="rsq"),
                )
                if ctx.task.task_id == o1.task.task_id
                else EvaluationDecision(kind=DecisionKind.CONTINUE)
            )})(),
        )
        bridge.apply_directives(res_p1.lease_directives)

        # Tick 4: o1's lease releases (k1, k2) AND h2 clears -> o2 resumes on k2 same tick; k1 returns to base!
        rc4 = bridge.translate_receipts(bus.step())
        obs4 = self.sur.observe_seat(match_id, world.observe(2), self.rules,
                                     active_hazards=("h1",), cleared_causes=("h2",))
        res4 = m.step(
            obs4,
            events=(TaskEvent("ec2", match_id, 2, obs4.tick, EventKind.HAZARD_CLEARED, "h2", (k2,),
                              task_id=o2.task.task_id),),
            receipts=rc4,
            evaluator=type("_E", (), {"evaluate": lambda self, ctx: (
                EvaluationDecision(
                    kind=DecisionKind.RESUME,
                    candidate=PlanCandidate("pk2_res", (UnitOrderSpec(k2, "move", point=(24.0, 14.0)),),
                                            route_tag="rk2_res", route_safe=True),
                    compared_plan_ids=("pk2", "pk2_res"),
                )
                if ctx.task.task_id == o2.task.task_id
                else EvaluationDecision(kind=DecisionKind.CONTINUE)
            )})(),
        )
        bridge.apply_directives(res4.lease_directives)
        bridge.submit_proposals(res4.order_proposals)
        self.assertEqual(bridge.grant_errors, [])
        self.assertEqual(len(res4.base_yields), 1)
        by4 = res4.base_yields[0]
        self.assertEqual(by4.unit_ids, (k1,))
        self.assertEqual(by4.contended_unit_ids, (k2,))
        self.assertEqual(by4.pending_handover_unit_ids, ())
        self.assertEqual(by4.invalid_unit_ids, ())
        self.assertFalse(by4.ownership_settled)
        self.assertIsNone(m.owner_of(k1))
        self.assertEqual(m.owner_of(k2).task_id, o2.task.task_id)
        self.assertIsNone(bus.owner(2, k1))
        self.assertIsNotNone(bus.owner(2, k2))

        rc5 = bridge.translate_receipts(bus.step())
        obs5 = self.sur.observe_seat(match_id, world.observe(2), self.rules, active_hazards=("h1",))
        m.step(obs5, receipts=rc5)
        self.assertEqual(m.get_task(o2.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(world.units[k2].order.verb, "move")
        audit(world)

    def test_real_host_competing_denial_and_public_ops_immediate_snapshot_recovery(self):
        import copy
        from sim import Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            Goal,
            LeaseKind,
            LeaseState,
            PlanCandidate,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            UnitOrderSpec,
            canonical_digest,
        )

        # Exact P2-2 on real public World + CommandControl:
        # Tick 2, original task still holds knight (last_tick=1 from tick 1), rival uses real tick-2 observation
        # -> correctly denied -> immediate save->restore MUST succeed and match uninterrupted execution!
        match_id = "surrogate-p22-deny-snap"
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
            limit_s=20.0,
        )
        k1 = world.spawn(2, "knight", (10.0, 12.0))
        k2 = world.spawn(2, "knight", (10.0, 16.0))
        world.spawn(7, "villager", (30.0, 12.0))
        bus = CommandControl(world)
        bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
        m = TaskStateMachine(match_id, 2)
        m.register_goal(Goal("g1", match_id, 2, "raid", preferred_units=(k1,)))
        m.register_goal(Goal("g-rival", match_id, 2, "steal", preferred_units=(k1,)))
        m.register_goal(Goal("g-aux", match_id, 2, "flank", preferred_units=(k2,)))

        obs0 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        out1 = m.propose_task(
            TaskProposalRequest("g1", "c1", (k1,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(k1, "move", point=(22.0, 12.0)),)),
                                lease_ttl_ticks=60),
            obs0,
        )
        self.assertTrue(out1.accepted)
        bridge.apply_directives((out1.lease_directive,))
        bridge.submit_proposals((out1.order_proposal,))

        # Tick 1: confirm out1 -> last_tick=1
        rc1 = bridge.translate_receipts(bus.step())
        obs1 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        m.step(obs1, receipts=rc1)
        self.assertEqual(m.last_tick, 1)
        self.assertEqual(m.get_task(out1.task.task_id).state, TaskState.EXECUTING)

        # Tick 2: host advances to tick 2; BEFORE calling m.step(obs2), rival applies for k1 with real obs2!
        rc2 = bridge.translate_receipts(bus.step())
        obs2 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        self.assertEqual(obs2.tick, 2)
        denied = m.propose_task(
            TaskProposalRequest("g-rival", "rival", (k1,), LeaseKind.SQUAD,
                                PlanCandidate("pr", (UnitOrderSpec(k1, "guard"),))),
            obs2,
        )
        self.assertFalse(denied.accepted)
        self.assertEqual(denied.reason, "lease_denied:unit_already_owned")
        self.assertEqual(m.last_tick, 2)
        self.assertEqual(m.transitions()[-1].tick, 2)
        self.assertEqual(m.authority_journal()[-1].tick, 2)

        # Immediately save -> restore MUST succeed!
        snap_after_deny = m.to_dict()
        restored = TaskStateMachine.from_dict(snap_after_deny)
        self.assertEqual(restored.state_digest(), m.state_digest())

        # Tampered snapshot lowering last_tick back to 1 (recomputed SHA) MUST STILL BE REJECTED!
        tampered = copy.deepcopy(snap_after_deny)
        tampered["body"]["last_tick"] = 1
        tampered["sha256"] = canonical_digest(tampered["body"])
        self.assertRaises(ValueError, TaskStateMachine.from_dict, tampered)

        # Same-tick valid proposal for k2 + step(obs2) on BOTH original and restored -> deterministic equivalence!
        out2_orig = m.propose_task(
            TaskProposalRequest("g-aux", "c2", (k2,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(k2, "move", point=(22.0, 16.0)),)),
                                lease_ttl_ticks=60),
            obs2,
        )
        out2_rest = restored.propose_task(
            TaskProposalRequest("g-aux", "c2", (k2,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(k2, "move", point=(22.0, 16.0)),)),
                                lease_ttl_ticks=60),
            obs2,
        )
        self.assertTrue(out2_orig.accepted and out2_rest.accepted)
        self.assertEqual(restored.state_digest(), m.state_digest())
        self.assertEqual(TaskStateMachine.from_json(m.to_json()).state_digest(), m.state_digest())

        bridge.apply_directives((out2_orig.lease_directive,))
        bridge.submit_proposals((out2_orig.order_proposal,))

        res2_orig = m.step(obs2, receipts=rc2)
        res2_rest = restored.step(obs2, receipts=rc2)
        self.assertEqual(res2_orig, res2_rest)
        self.assertEqual(restored.state_digest(), m.state_digest())

        # Tick 3: host confirms k2 move; test request_revoke at tick 4 (> last_tick=3) + immediate save->restore!
        rc3 = bridge.translate_receipts(bus.step())
        obs3 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        res3_orig = m.step(obs3, receipts=rc3)
        res3_rest = restored.step(obs3, receipts=rc3)
        self.assertEqual(res3_orig, res3_rest)
        self.assertEqual(m.get_task(out2_orig.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(restored.state_digest(), m.state_digest())

        # Tick 4: request_revoke BEFORE step(obs4) advances last_tick to 4 and restores cleanly!
        rc4_pre = bridge.translate_receipts(bus.step())
        obs4 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        self.assertEqual(obs4.tick, 4)
        dirs_orig, _ = m.request_revoke(out2_orig.lease.lease_id, tick=obs4.tick, reason="stop_flank")
        dirs_rest, _ = restored.request_revoke(out2_rest.lease.lease_id, tick=obs4.tick, reason="stop_flank")
        self.assertEqual(dirs_orig, dirs_rest)
        self.assertEqual(m.last_tick, 4)
        self.assertEqual(TaskStateMachine.from_json(m.to_json()).state_digest(), m.state_digest())
        self.assertEqual(restored.state_digest(), m.state_digest())
        bridge.apply_directives(dirs_orig)

        # Positive control: step(obs4) then competing proposal on k1 at same tick 4 -> save->restore also succeeds!
        self.assertEqual(m.step(obs4, receipts=rc4_pre), restored.step(obs4, receipts=rc4_pre))
        d4_orig = m.propose_task(
            TaskProposalRequest("g-rival", "rival", (k1,), LeaseKind.SQUAD,
                                PlanCandidate("pr4", (UnitOrderSpec(k1, "guard"),))),
            obs4,
        )
        d4_rest = restored.propose_task(
            TaskProposalRequest("g-rival", "rival", (k1,), LeaseKind.SQUAD,
                                PlanCandidate("pr4", (UnitOrderSpec(k1, "guard"),))),
            obs4,
        )
        self.assertFalse(d4_orig.accepted or d4_rest.accepted)
        self.assertEqual(TaskStateMachine.from_json(m.to_json()).state_digest(), m.state_digest())
        self.assertEqual(restored.state_digest(), m.state_digest())

        # Host settles k2 revoke on tick 5 while k1 keeps moving cleanly!
        rc5 = bridge.translate_receipts(bus.step())
        obs5 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        self.assertEqual(m.step(obs5, receipts=rc5), restored.step(obs5, receipts=rc5))
        self.assertEqual(m.get_lease(out2_orig.lease.lease_id).state, LeaseState.RELEASED)
        self.assertIsNone(bus.owner(2, k2))
        self.assertIsNotNone(bus.owner(2, k1))
        self.assertEqual(world.units[k1].order.verb, "move")
        audit(world)

    def test_real_host_async_cancel_before_exec_all_orders_and_stepwise_recovery(self):
        import itertools
        from sim import Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            ActionStatus,
            DecisionKind,
            EvaluationDecision,
            Goal,
            HostReceipt,
            LeaseKind,
            LeaseState,
            PlanCandidate,
            ReceiptStatus,
            TaskConfig,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            UnitOrderSpec,
        )

        # Part A: Real public World + CommandControl, host revokes queue lease BEFORE train command executes!
        # CommandControl emits exact (REVOKED, CANCELLED, RELEASED). Verify ALL 6 async permutations,
        # stepwise save/restore after EVERY receipt, zero preemption/duplicate/false-complete, and clean re-acquisition.
        class _ProbeCompleteEval:
            def __init__(self):
                self.calls = 0

            def evaluate(self, ctx):
                self.calls += 1
                return EvaluationDecision(kind=DecisionKind.COMPLETE, reason="must_not_run")

        perm_summaries: dict[tuple[str, ...], dict] = {}
        for perm in itertools.permutations(("revoked", "cancelled", "released")):
            def _run_queue_perm(stepwise_restore: bool, _perm=perm):
                match_id = "surrogate-async-cancel-q"
                world = World(
                    Grid.plain(36, 24),
                    [Slot(2, team=1, age=3, stock=(200, 0, 0, 0)), Slot(7, team=2, age=3)],
                    seed=11,
                    rules=self.rules,
                    hz=4,
                    limit_s=20.0,
                )
                tc = world.spawn(2, "town_center", (8.0, 12.0))
                world.spawn(7, "villager", (24.0, 12.0))
                bus = CommandControl(world)
                bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
                m = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=0))
                m.register_goal(Goal("gq1", match_id, 2, "train1", lease_kind=LeaseKind.QUEUE, preferred_units=(tc,)))
                m.register_goal(Goal("gq2", match_id, 2, "train2", lease_kind=LeaseKind.QUEUE, preferred_units=(tc,)))

                obs0 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
                out1 = m.propose_task(
                    TaskProposalRequest("gq1", "eco1", (tc,), LeaseKind.QUEUE,
                                        PlanCandidate("train_v1", (UnitOrderSpec(tc, "train", item="villager"),))),
                    obs0,
                )
                assert out1.accepted and out1.lease_directive and out1.order_proposal
                bridge.apply_directives((out1.lease_directive,))
                bridge.submit_proposals((out1.order_proposal,))

                # Host revokes the real CommandControl lease BEFORE bus.step() flushes the pending train command!
                cc_lease = bus.owner(2, tc)
                self.assertIsNotNone(cc_lease)
                bus.revoke(cc_lease)
                real_rcs = bridge.translate_receipts(bus.step())
                self.assertEqual([r.status.value for r in real_rcs], ["revoked", "cancelled", "released"])
                self.assertEqual(world.players[2].totals.get("spent", [0, 0, 0, 0])[0], 0)
                self.assertEqual(world.counts["queued"], 0)
                self.assertIsNone(bus.owner(2, tc))

                by_status = {r.status.value: r for r in real_rcs}
                obs1 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
                tid = out1.task.task_id
                lid = out1.lease.lease_id
                gseq = out1.lease.grant_seq
                probe_eval = _ProbeCompleteEval()
                released_seen = False

                for idx, st in enumerate(_perm):
                    rc = by_status[st]
                    res = m.step(obs1, receipts=(rc,), evaluator=probe_eval)
                    self.assertEqual(res.order_proposals, ())
                    self.assertEqual(probe_eval.calls, 0)
                    if st == "released":
                        released_seen = True

                    # Snapshot MUST recover cleanly after EVERY individual real receipt!
                    snap = m.to_json()
                    restored = TaskStateMachine.from_json(snap)
                    self.assertEqual(restored.state_digest(), m.state_digest())
                    if stepwise_restore:
                        m = restored

                    if not released_seen:
                        self.assertEqual(m.get_lease(lid).state, LeaseState.REVOKING)
                        self.assertEqual(m.owner_of(tc).lease_id, lid)
                        self.assertEqual(m.get_task(tid).state, TaskState.OUT_OF_CONTROL)
                        # Verify competing acquisition blocked and wrong/duplicate/cross-seat receipts isolated on clone
                        probe = TaskStateMachine.from_json(snap)
                        denied = probe.propose_task(
                            TaskProposalRequest("gq2", "rival", (tc,), LeaseKind.QUEUE,
                                                PlanCandidate("tv_r", (UnitOrderSpec(tc, "train", item="villager"),))),
                            obs1,
                        )
                        self.assertFalse(denied.accepted)
                        self.assertEqual(denied.reason, "lease_denied:unit_already_owned")
                        r_bad = probe.step(
                            obs1,
                            receipts=(
                                HostReceipt("fake-acc", match_id, 2, 0, lid, gseq, 1,
                                            ReceiptStatus.ACCEPTED, unit_id=tc, order_verb="train"),
                                HostReceipt("wrong-lease", match_id, 2, 0, lid + 5, gseq, 1,
                                            ReceiptStatus.CANCELLED, unit_id=tc, order_verb="train", reason="revoked"),
                            ),
                        )
                        self.assertEqual(dict(r_bad.rejected_receipts), {
                            "fake-acc": "accepted_for_non_active_lease",
                            "wrong-lease": "stale_or_unknown_lease",
                        })
                        self.assertRaises(
                            ValueError, probe.step, obs1,
                            receipts=(HostReceipt("xseat", match_id, 7, 0, lid, gseq, 1,
                                                  ReceiptStatus.CANCELLED, unit_id=tc, order_verb="train"),),
                        )
                    else:
                        self.assertEqual(m.get_lease(lid).state, LeaseState.RELEASED)
                        self.assertIsNone(m.owner_of(tc))
                        if idx > _perm.index("released"):
                            self.assertEqual(res.rejected_receipts, ((rc.receipt_id, "stale_closed_lease"),))

                # After handover completes, fresh task cleanly acquires TC and executes real villager training!
                out2 = m.propose_task(
                    TaskProposalRequest("gq2", "eco2", (tc,), LeaseKind.QUEUE,
                                        PlanCandidate("train_v2", (UnitOrderSpec(tc, "train", item="villager"),))),
                    obs1,
                )
                self.assertTrue(out2.accepted and out2.lease_directive and out2.order_proposal)
                self.assertGreater(out2.lease.grant_seq, m.get_lease(lid).revoke_seq)
                bridge.apply_directives((out2.lease_directive,))
                bridge.submit_proposals((out2.order_proposal,))
                rc2 = bridge.translate_receipts(bus.step())
                obs2 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
                m.step(obs2, receipts=rc2)
                self.assertEqual(m.get_task(out2.task.task_id).state, TaskState.EXECUTING)
                self.assertEqual(m.get_task(out2.task.task_id).current_action.status, ActionStatus.CONFIRMED)
                self.assertEqual(world.players[2].totals.get("spent", [0, 0, 0, 0])[0], 50)
                self.assertEqual(world.counts["queued"], 1)
                self.assertEqual(TaskStateMachine.from_json(m.to_json()).state_digest(), m.state_digest())
                audit(world)
                return m, tid, lid

            m_unint, tid_u, lid_u = _run_queue_perm(stepwise_restore=False)
            m_stepw, _, _ = _run_queue_perm(stepwise_restore=True)
            self.assertEqual(m_unint.state_digest(), m_stepw.state_digest())
            perm_summaries[perm] = {
                "task_state": m_unint.get_task(tid_u).state,
                "action_status": m_unint.get_task(tid_u).current_action.status,
                "lease_state": m_unint.get_lease(lid_u).state,
                "revoke_seq": m_unint.get_lease(lid_u).revoke_seq,
                "auth_journal": m_unint.authority_journal(),
                "transitions": m_unint.transitions(),
            }

        for key in ("task_state", "action_status", "lease_state", "revoke_seq", "auth_journal", "transitions"):
            self.assertEqual(perm_summaries[("revoked", "cancelled", "released")][key],
                             perm_summaries[("cancelled", "revoked", "released")][key])
            self.assertEqual(perm_summaries[("revoked", "cancelled", "released")][key],
                             perm_summaries[("cancelled", "released", "revoked")][key])

        # Part B: Real public World + CommandControl 2-unit squad revoked before execution ->
        # partial CANCELLED(k1) first -> stepwise restore -> CANCELLED(k2) -> ACCEPTED(guard, seq=0) -> REVOKED -> RELEASED!
        match_id = "surrogate-async-cancel-sq2"
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
            limit_s=20.0,
        )
        k1 = world.spawn(2, "knight", (10.0, 10.0))
        k2 = world.spawn(2, "knight", (10.0, 14.0))
        world.spawn(7, "villager", (30.0, 12.0))
        bus = CommandControl(world)
        bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
        ms = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=0))
        ms.register_goal(Goal("gsq1", match_id, 2, "sq1", preferred_units=(k1, k2)))
        ms.register_goal(Goal("gsq2", match_id, 2, "sq2", preferred_units=(k1, k2)))
        obs0 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        osq = ms.propose_task(
            TaskProposalRequest("gsq1", "sq", (k1, k2), LeaseKind.SQUAD,
                                PlanCandidate("pm1", (UnitOrderSpec(k1, "move", point=(18.0, 10.0)),
                                                      UnitOrderSpec(k2, "move", point=(18.0, 14.0))))),
            obs0,
        )
        assert osq.accepted and osq.lease_directive and osq.order_proposal
        bridge.apply_directives((osq.lease_directive,))
        bridge.submit_proposals((osq.order_proposal,))
        bus.revoke(bus.owner(2, k1))
        sq_rcs = bridge.translate_receipts(bus.step())

        rc_rev = next(r for r in sq_rcs if r.status == ReceiptStatus.REVOKED)
        rc_cans = [r for r in sq_rcs if r.status == ReceiptStatus.CANCELLED]
        rc_guards = [r for r in sq_rcs if r.status == ReceiptStatus.ACCEPTED and r.command_seq == 0]
        rc_rel = next(r for r in sq_rcs if r.status == ReceiptStatus.RELEASED)
        self.assertEqual(len(rc_cans), 2)
        self.assertEqual(len(rc_guards), 2)

        obs1 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        # Deliver in shuffled async order: CANCELLED[0] -> CANCELLED[1] -> guard[0] -> guard[1] -> REVOKED -> RELEASED
        seq_async = (rc_cans[0], rc_cans[1], rc_guards[0], rc_guards[1], rc_rev, rc_rel)
        ms_plain = TaskStateMachine.from_json(ms.to_json())
        ms_step = TaskStateMachine.from_json(ms.to_json())
        for idx, rc in enumerate(seq_async):
            r_p = ms_plain.step(obs1, receipts=(rc,))
            r_s = ms_step.step(obs1, receipts=(rc,))
            self.assertEqual(r_p.rejected_receipts, ())
            self.assertEqual(r_s.rejected_receipts, ())
            ms_step = TaskStateMachine.from_json(ms_step.to_json())
            self.assertEqual(ms_step.state_digest(), ms_plain.state_digest())
            if idx < len(seq_async) - 1:
                self.assertEqual(ms_step.get_lease(osq.lease.lease_id).state, LeaseState.REVOKING)
                self.assertEqual(ms_step.owner_of(k1).lease_id, osq.lease.lease_id)
                self.assertEqual(ms_step.owner_of(k2).lease_id, osq.lease.lease_id)
            else:
                self.assertEqual(ms_step.get_lease(osq.lease.lease_id).state, LeaseState.RELEASED)
                self.assertIsNone(ms_step.owner_of(k1))
                self.assertIsNone(ms_step.owner_of(k2))
        # Fresh acquisition succeeds on real host after handover completes!
        osq2 = ms_step.propose_task(
            TaskProposalRequest("gsq2", "sq2", (k1, k2), LeaseKind.SQUAD,
                                PlanCandidate("pm2", (UnitOrderSpec(k1, "move", point=(20.0, 10.0)),
                                                      UnitOrderSpec(k2, "move", point=(20.0, 14.0))))),
            obs1,
        )
        self.assertTrue(osq2.accepted and osq2.lease_directive and osq2.order_proposal)
        bridge.apply_directives((osq2.lease_directive,))
        bridge.submit_proposals((osq2.order_proposal,))
        rc_sq2 = bridge.translate_receipts(bus.step())
        obs2 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        ms_step.step(obs2, receipts=rc_sq2)
        self.assertEqual(ms_step.get_task(osq2.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(world.units[k1].order.verb, "move")
        self.assertEqual(world.units[k2].order.verb, "move")
        audit(world)

    def test_real_host_bounded_rollback_history_eviction_multi_round_and_continuous_recovery(self):
        import copy
        from sim import Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            DecisionKind,
            EvaluationDecision,
            Goal,
            HostReceipt,
            LeaseKind,
            LeaseState,
            PlanCandidate,
            ReceiptStatus,
            SeatObservation,
            TaskConfig,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            TransitionKind,
            UnitOrderSpec,
            canonical_digest,
        )

        class _ContEval:
            def evaluate(self, ctx):
                return EvaluationDecision(
                    kind=DecisionKind.CONTINUE,
                    commitment_ticks=1,
                    progress_metric=float(ctx.observation.tick),
                )

        # Part A: Real public World + CommandControl for BOTH small history (cap=4, tick 7+)
        # and default capacity (cap=256, tick 259+), plus normal monotonic control without rollback!
        for cap, target_tick in ((4, 10), (256, 261)):
            match_id = f"surrogate-rb-cap-{cap}"
            world = World(
                Grid.plain(44, 24),
                [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                seed=11,
                rules=self.rules,
                hz=4,
                limit_s=100.0,
            )
            k1 = world.spawn(2, "knight", (10.0, 10.0))
            k2 = world.spawn(2, "knight", (10.0, 14.0))
            world.spawn(7, "villager", (34.0, 12.0))
            bus = CommandControl(world)
            bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
            cfg = TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
            m = TaskStateMachine(match_id, 2, config=cfg, evaluator=_ContEval())
            m.register_goal(Goal("g1", match_id, 2, "hold1", preferred_units=(k1,)))
            m.register_goal(Goal("g2", match_id, 2, "hold2", preferred_units=(k2,)))

            # Advance real world cleanly to tick 5
            for _ in range(5):
                bus.step()
            obs5 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            self.assertEqual(obs5.tick, 5)

            # Tick 5: real host grant + proposal on k1
            o1 = m.propose_task(
                TaskProposalRequest("g1", "c1", (k1,), LeaseKind.SQUAD,
                                    PlanCandidate("p1", (UnitOrderSpec(k1, "guard"),)),
                                    lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1),
                obs5,
            )
            assert o1.accepted and o1.lease_directive and o1.order_proposal
            bridge.apply_directives((o1.lease_directive,))
            bridge.submit_proposals((o1.order_proposal,))

            # Simulate clock rollback observation to tick 2 -> safe fail-closed invalidation & UNKNOWN_HOLD!
            obs_rb = SeatObservation(
                match_id=match_id,
                seat=2,
                tick=2,
                hz=obs5.hz,
                own_units=obs5.own_units,
                visible_contacts=obs5.visible_contacts,
                memory_contacts=obs5.memory_contacts,
                allies=obs5.allies,
                stock=obs5.stock,
                pop=obs5.pop,
                pop_limit=obs5.pop_limit,
            )
            res_rb = m.step(obs_rb)
            self.assertTrue(res_rb.clock_rollback)
            self.assertTrue(m.clock_fault)
            self.assertEqual(m.get_task(o1.task.task_id).state, TaskState.INVALIDATED)
            self.assertEqual(m.get_lease(o1.lease.lease_id).state, LeaseState.UNKNOWN_HOLD)
            bridge.apply_directives(res_rb.lease_directives)
            m = TaskStateMachine.from_json(m.to_json(), evaluator=_ContEval())

            # Explicit recover_clock(5), advance real world to tick 6 -> settle old lease release & grant new task on k2!
            m.recover_clock(5)
            rc6 = bridge.translate_receipts(bus.step())
            obs6 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            self.assertEqual(obs6.tick, 6)
            m.step(obs6, receipts=rc6)
            self.assertEqual(m.get_lease(o1.lease.lease_id).state, LeaseState.RELEASED)
            self.assertIsNone(bus.owner(2, k1))

            o2 = m.propose_task(
                TaskProposalRequest("g2", "c2", (k2,), LeaseKind.SQUAD,
                                    PlanCandidate("p2", (UnitOrderSpec(k2, "guard"),)),
                                    lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1),
                obs6,
            )
            assert o2.accepted and o2.lease_directive and o2.order_proposal
            bridge.apply_directives((o2.lease_directive,))
            bridge.submit_proposals((o2.order_proposal,))

            # Step real host & machine past TIME_ROLLBACK eviction (tick 7+ for cap=4; tick 259+ for cap=256)!
            check_ticks = (
                set(range(7, target_tick + 1))
                if cap <= 8
                else {7, 8, 50, 257, 258, 259, 260, target_tick}
            )
            for t in range(7, target_tick + 1):
                rc_t = bridge.translate_receipts(bus.step())
                obs_t = self.sur.observe_seat(match_id, world.observe(2), self.rules)
                self.assertEqual(obs_t.tick, t)
                # Inject a late old-lease receipt on tick 8 -> must be rejected cleanly!
                extra = (
                    (HostReceipt("late-old", match_id, 2, 6, o1.lease.lease_id, o1.lease.grant_seq, 0,
                                 ReceiptStatus.REVOKED, reason="late"),)
                    if t == 8 else ()
                )
                res_t = m.step(obs_t, receipts=rc_t + extra)
                if t == 8:
                    self.assertEqual(res_t.rejected_receipts, (("late-old", "stale_closed_lease"),))
                if t in check_ticks:
                    restored = TaskStateMachine.from_json(m.to_json(), evaluator=_ContEval())
                    self.assertEqual(restored.state_digest(), m.state_digest())
                    m = restored

            self.assertFalse(any(tr.kind == TransitionKind.TIME_ROLLBACK for tr in m.transitions()))
            self.assertEqual(len(m.transitions()), cap)
            self.assertLessEqual(len(m.authority_journal()), cap)
            self.assertEqual(m.get_task(o2.task.task_id).state, TaskState.EXECUTING)
            # Re-sealed tampering removing the time_rollback authority proof MUST still be rejected!
            bad_snap = copy.deepcopy(m.to_dict())
            if any(r["action"] == "time_rollback" for r in bad_snap["body"]["authority_journal"]):
                bad_snap["body"]["authority_journal"] = [
                    r for r in bad_snap["body"]["authority_journal"] if r["action"] != "time_rollback"
                ]
                for i, r in enumerate(bad_snap["body"]["authority_journal"], start=1):
                    r["seq"] = i
                bad_snap["body"]["authority_seq"] = len(bad_snap["body"]["authority_journal"])
                bad_snap["body"]["leases"][0]["revoke_seq"] = 2
                bad_snap["body"]["leases"][1]["grant_seq"] = 4
                bad_snap["body"]["tasks"][1]["active_lease_grant_seq"] = 4
                bad_snap["sha256"] = canonical_digest(bad_snap["body"])
                self.assertRaises(ValueError, TaskStateMachine.from_dict, bad_snap)
            audit(world)

        # Part B: Second rollback round on real host (cap=4) + normal monotonic control without rollback!
        match_id = "surrogate-rb-multi"
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
            limit_s=20.0,
        )
        k1 = world.spawn(2, "knight", (10.0, 10.0))
        world.spawn(7, "villager", (34.0, 12.0))
        bus = CommandControl(world)
        bridge = self.sur.CommandControlHostBridge(match_id, 2, bus)
        m2 = TaskStateMachine(match_id, 2, config=TaskConfig(max_history_entries=4, event_debounce_ticks=0),
                              evaluator=_ContEval())
        for gid in ("g1", "g2", "g3"):
            m2.register_goal(Goal(gid, match_id, 2, gid, preferred_units=(k1,)))
        for _ in range(5):
            bus.step()
        # Round 1: tick 5 -> rollback to 2 -> recover(5) -> release -> tick 6 new task -> evict transitions
        o1 = m2.propose_task(
            TaskProposalRequest("g1", "c1", (k1,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(k1, "guard"),)), commitment_ticks=1),
            self.sur.observe_seat(match_id, world.observe(2), self.rules),
        )
        bridge.apply_directives((o1.lease_directive,))
        bridge.submit_proposals((o1.order_proposal,))
        obs5 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        r_rb1 = m2.step(SeatObservation(match_id, 2, 2, hz=obs5.hz, own_units=obs5.own_units))
        bridge.apply_directives(r_rb1.lease_directives)
        m2 = TaskStateMachine.from_json(m2.to_json(), evaluator=_ContEval())
        m2.recover_clock(5)
        rc6 = bridge.translate_receipts(bus.step())
        obs6 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        m2.step(obs6, receipts=rc6)
        o2 = m2.propose_task(
            TaskProposalRequest("g2", "c2", (k1,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(k1, "guard"),)), commitment_ticks=1),
            obs6,
        )
        bridge.apply_directives((o2.lease_directive,))
        bridge.submit_proposals((o2.order_proposal,))
        for _ in range(3):
            rc_i = bridge.translate_receipts(bus.step())
            obs_i = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            m2.step(obs_i, receipts=rc_i)
            m2 = TaskStateMachine.from_json(m2.to_json(), evaluator=_ContEval())
        self.assertEqual(m2.last_tick, 9)
        self.assertFalse(any(tr.kind == TransitionKind.TIME_ROLLBACK for tr in m2.transitions()))
        # Round 2: tick 9 -> rollback to 3 -> recover(9) -> release -> tick 10 new task -> evict transitions!
        obs9 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        r_rb2 = m2.step(SeatObservation(match_id, 2, 3, hz=obs9.hz, own_units=obs9.own_units))
        bridge.apply_directives(r_rb2.lease_directives)
        m2 = TaskStateMachine.from_json(m2.to_json(), evaluator=_ContEval())
        m2.recover_clock(9)
        rc10 = bridge.translate_receipts(bus.step())
        obs10 = self.sur.observe_seat(match_id, world.observe(2), self.rules)
        m2.step(obs10, receipts=rc10)
        o3 = m2.propose_task(
            TaskProposalRequest("g3", "c3", (k1,), LeaseKind.SQUAD,
                                PlanCandidate("p3", (UnitOrderSpec(k1, "guard"),)), commitment_ticks=1),
            obs10,
        )
        self.assertTrue(o3.accepted)
        bridge.apply_directives((o3.lease_directive,))
        bridge.submit_proposals((o3.order_proposal,))
        for _ in range(4):
            rc_j = bridge.translate_receipts(bus.step())
            obs_j = self.sur.observe_seat(match_id, world.observe(2), self.rules)
            m2.step(obs_j, receipts=rc_j)
            m2 = TaskStateMachine.from_json(m2.to_json(), evaluator=_ContEval())
        self.assertEqual(m2.get_task(o3.task.task_id).state, TaskState.EXECUTING)
        self.assertLessEqual(len(m2.authority_journal()), 4)
        self.assertLessEqual(len(m2.transitions()), 4)
        audit(world)

    def test_real_host_unmodified_pr131_legacy_rollback_boundary_and_monotonic_continuation(self):
        import copy
        import json
        from pathlib import Path
        import subprocess
        import sys
        import types
        from sim import Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools.command_control import CommandControl
        from tools.task_model import (
            DecisionKind,
            EvaluationDecision,
            Goal,
            HostReceipt,
            LeaseKind,
            LeaseState,
            PlanCandidate,
            ReceiptStatus,
            SeatObservation,
            TaskConfig,
            TaskProposalRequest,
            TaskState,
            TaskStateMachine,
            TransitionKind,
            UnitOrderSpec,
        )

        pr131_commit = "a6c499e8ee3efef950d1984bbd9b970cdca48434"
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{pr131_commit}:tools/task_model.py"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.skipTest(f"PR #131 commit {pr131_commit} not available in local git history")

        mod_name = "_test_surrogate_unmodified_pr131_task_model"
        tm131 = types.ModuleType(mod_name)
        sys.modules[mod_name] = tm131
        try:
            exec(compile(proc.stdout, f"{pr131_commit}:tools/task_model.py", "exec"), tm131.__dict__)

            class _ContEval:
                def evaluate(self, ctx):
                    return EvaluationDecision(
                        kind=DecisionKind.CONTINUE,
                        commitment_ticks=1,
                        progress_metric=float(ctx.observation.tick),
                    )

            def _to_131_obs(obs_cur: SeatObservation, *, tick: int | None = None):
                return tm131.SeatObservation(
                    match_id=obs_cur.match_id,
                    seat=obs_cur.seat,
                    tick=obs_cur.tick if tick is None else tick,
                    hz=obs_cur.hz,
                    own_units=tuple(
                        tm131.ObservedOwnUnit(
                            unit_id=u.unit_id,
                            kind=u.kind,
                            pos=u.pos,
                            hp=u.hp,
                            max_hp=u.max_hp,
                            finished=u.finished,
                            inside=u.inside,
                            is_producer=u.is_producer,
                            order_verb=u.order_verb,
                            order_target=u.order_target,
                            order_point=u.order_point,
                            order_item=u.order_item,
                            queue=u.queue,
                        )
                        for u in obs_cur.own_units
                    ),
                    visible_contacts=tuple(
                        tm131.ObservedContact(
                            contact_id=c.contact_id,
                            owner=c.owner,
                            kind=c.kind,
                            pos=c.pos,
                            hp=c.hp,
                            max_hp=c.max_hp,
                            finished=c.finished,
                            garrisoned_count=c.garrisoned_count,
                        )
                        for c in obs_cur.visible_contacts
                    ),
                    memory_contacts=tuple(
                        tm131.ObservedContact(
                            contact_id=c.contact_id,
                            owner=c.owner,
                            kind=c.kind,
                            pos=c.pos,
                            hp=c.hp,
                            max_hp=c.max_hp,
                            finished=c.finished,
                            garrisoned_count=c.garrisoned_count,
                        )
                        for c in obs_cur.memory_contacts
                    ),
                    allies=obs_cur.allies,
                    stock=obs_cur.stock,
                    pop=obs_cur.pop,
                    pop_limit=obs_cur.pop_limit,
                )

            def _to_131_receipts(rcs):
                return tuple(
                    tm131.HostReceipt(
                        receipt_id=r.receipt_id,
                        match_id=r.match_id,
                        seat=r.seat,
                        tick=r.tick,
                        lease_id=r.lease_id,
                        lease_grant_seq=r.lease_grant_seq,
                        command_seq=r.command_seq,
                        status=tm131.ReceiptStatus(r.status.value),
                        unit_id=r.unit_id,
                        action_id=r.action_id,
                        order_verb=r.order_verb,
                        reason=r.reason,
                    )
                    for r in rcs
                )

            for cap, target_tick in ((4, 10), (256, 261)):
                # Part 1: Real World + CommandControl + unmodified PR #131 rollback snapshot ->
                # self-recoverable in PR #131, immediately rejected on first load in current version!
                match_rb = f"surrogate-pr131-rb-cap-{cap}"
                world_rb = World(
                    Grid.plain(44, 24),
                    [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                    seed=11,
                    rules=self.rules,
                    hz=4,
                    limit_s=40.0,
                )
                k1 = world_rb.spawn(2, "knight", (10.0, 10.0))
                world_rb.spawn(7, "villager", (34.0, 12.0))
                bus_rb = CommandControl(world_rb)
                bridge_rb = self.sur.CommandControlHostBridge(match_rb, 2, bus_rb)
                m131_rb = tm131.TaskStateMachine(
                    match_rb, 2, config=tm131.TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
                )
                m131_rb.register_goal(tm131.Goal("g1", match_rb, 2, "hold1", preferred_units=(k1,)))
                for _ in range(5):
                    bus_rb.step()
                obs5_rb = self.sur.observe_seat(match_rb, world_rb.observe(2), self.rules)
                o1_131 = m131_rb.propose_task(
                    tm131.TaskProposalRequest(
                        "g1", "c1", (k1,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p1", (tm131.UnitOrderSpec(k1, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _to_131_obs(obs5_rb),
                )
                assert o1_131.accepted and o1_131.lease_directive and o1_131.order_proposal
                bridge_rb.apply_directives((o1_131.lease_directive,))
                bridge_rb.submit_proposals((o1_131.order_proposal,))
                res_rb131 = m131_rb.step(_to_131_obs(obs5_rb, tick=2))
                self.assertTrue(res_rb131.clock_rollback)
                snap_rb131 = m131_rb.to_dict()
                self.assertEqual(
                    tm131.TaskStateMachine.from_dict(snap_rb131).state_digest(),
                    snap_rb131["sha256"],
                )
                snap_rb131_before = copy.deepcopy(snap_rb131)
                with self.assertRaisesRegex(
                    ValueError,
                    r"legacy rollback snapshot without self-contained time_rollback authority record is unsupported",
                ):
                    TaskStateMachine.from_dict(snap_rb131)
                self.assertEqual(snap_rb131, snap_rb131_before)
                with self.assertRaisesRegex(
                    ValueError,
                    r"legacy rollback snapshot without self-contained time_rollback authority record is unsupported",
                ):
                    TaskStateMachine.from_json(json.dumps(snap_rb131))
                audit(world_rb)

                # Part 2: Real World + CommandControl + unmodified PR #131 NORMAL monotonic snapshot ->
                # accepted with identical digest, seamlessly resumed on the SAME live host past eviction,
                # followed by a new self-contained rollback + delayed old-lease receipt!
                match_ok = f"surrogate-pr131-mono-cap-{cap}"
                world_ok = World(
                    Grid.plain(44, 24),
                    [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                    seed=11,
                    rules=self.rules,
                    hz=4,
                    limit_s=100.0,
                )
                u1 = world_ok.spawn(2, "knight", (10.0, 10.0))
                u2 = world_ok.spawn(2, "knight", (10.0, 14.0))
                world_ok.spawn(7, "villager", (34.0, 12.0))
                bus_ok = CommandControl(world_ok)
                bridge_ok = self.sur.CommandControlHostBridge(match_ok, 2, bus_ok)
                m131_ok = tm131.TaskStateMachine(
                    match_ok, 2, config=tm131.TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
                )
                m131_ok.register_goal(tm131.Goal("g1", match_ok, 2, "hold1", preferred_units=(u1,)))
                m131_ok.register_goal(tm131.Goal("g2", match_ok, 2, "hold2", preferred_units=(u2,)))
                for _ in range(5):
                    bus_ok.step()
                obs5_ok = self.sur.observe_seat(match_ok, world_ok.observe(2), self.rules)
                o_mono = m131_ok.propose_task(
                    tm131.TaskProposalRequest(
                        "g1", "c1", (u1,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p1", (tm131.UnitOrderSpec(u1, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _to_131_obs(obs5_ok),
                )
                assert o_mono.accepted and o_mono.lease_directive and o_mono.order_proposal
                bridge_ok.apply_directives((o_mono.lease_directive,))
                bridge_ok.submit_proposals((o_mono.order_proposal,))
                rc6_ok = bridge_ok.translate_receipts(bus_ok.step())
                obs6_ok = self.sur.observe_seat(match_ok, world_ok.observe(2), self.rules)
                m131_ok.step(_to_131_obs(obs6_ok), receipts=_to_131_receipts(rc6_ok))
                self.assertEqual(m131_ok.get_task(o_mono.task.task_id).state.value, "executing")
                snap_mono131 = m131_ok.to_dict()

                # Branching from this real-host EXECUTING PR #131 state into a rollback produces
                # a non-self-contained action="revoke" legacy rollback snapshot -> rejected on first load!
                m131_exec_rb = tm131.TaskStateMachine.from_dict(snap_mono131)
                self.assertTrue(m131_exec_rb.step(_to_131_obs(obs6_ok, tick=2)).clock_rollback)
                snap_exec_rb131 = m131_exec_rb.to_dict()
                self.assertEqual(
                    tm131.TaskStateMachine.from_dict(snap_exec_rb131).state_digest(),
                    snap_exec_rb131["sha256"],
                )
                snap_exec_rb131_before = copy.deepcopy(snap_exec_rb131)
                with self.assertRaisesRegex(
                    ValueError,
                    r"legacy rollback snapshot without self-contained time_rollback authority record is unsupported",
                ):
                    TaskStateMachine.from_dict(snap_exec_rb131)
                self.assertEqual(snap_exec_rb131, snap_exec_rb131_before)

                # Load authentic PR #131 monotonic snapshot into current version with exact digest match
                m_cur = TaskStateMachine.from_dict(snap_mono131, evaluator=_ContEval())
                self.assertEqual(m_cur.state_digest(), snap_mono131["sha256"])

                check_ticks = (
                    set(range(7, target_tick + 1))
                    if cap <= 8
                    else {7, 8, 50, 257, 258, 259, 260, target_tick}
                )
                for t in range(7, target_tick + 1):
                    rc_t = bridge_ok.translate_receipts(bus_ok.step())
                    obs_t = self.sur.observe_seat(match_ok, world_ok.observe(2), self.rules)
                    self.assertEqual(obs_t.tick, t)
                    m_cur.step(obs_t, receipts=rc_t)
                    if t in check_ticks:
                        m_cur = TaskStateMachine.from_json(m_cur.to_json(), evaluator=_ContEval())
                self.assertEqual(m_cur.get_task(o_mono.task.task_id).state, TaskState.EXECUTING)

                # Trigger a new self-contained rollback under current version, recover, grant g2, evict!
                obs_top = self.sur.observe_seat(match_ok, world_ok.observe(2), self.rules)
                rb_cur = m_cur.step(SeatObservation(match_ok, 2, 3, hz=obs_top.hz, own_units=obs_top.own_units))
                self.assertTrue(rb_cur.clock_rollback)
                self.assertTrue(any(a.action == "time_rollback" for a in rb_cur.authority_records))
                bridge_ok.apply_directives(rb_cur.lease_directives)
                m_cur = TaskStateMachine.from_json(m_cur.to_json(), evaluator=_ContEval())
                m_cur.recover_clock(target_tick)
                rc_rel = bridge_ok.translate_receipts(bus_ok.step())
                obs_rel = self.sur.observe_seat(match_ok, world_ok.observe(2), self.rules)
                m_cur.step(obs_rel, receipts=rc_rel)
                self.assertEqual(m_cur.get_lease(o_mono.lease.lease_id).state, LeaseState.RELEASED)

                o_new = m_cur.propose_task(
                    TaskProposalRequest(
                        "g2", "c2", (u2,), LeaseKind.SQUAD,
                        PlanCandidate("p2", (UnitOrderSpec(u2, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    obs_rel,
                )
                assert o_new.accepted and o_new.lease_directive and o_new.order_proposal
                bridge_ok.apply_directives((o_new.lease_directive,))
                bridge_ok.submit_proposals((o_new.order_proposal,))
                for step_idx in range(5):
                    rc_s = bridge_ok.translate_receipts(bus_ok.step())
                    obs_s = self.sur.observe_seat(match_ok, world_ok.observe(2), self.rules)
                    extra = (
                        (HostReceipt(
                            "late-pr131", match_ok, 2, target_tick + 1,
                            o_mono.lease.lease_id, o_mono.lease.grant_seq, 0,
                            ReceiptStatus.REVOKED, reason="late",
                        ),)
                        if step_idx == 1 else ()
                    )
                    res_s = m_cur.step(obs_s, receipts=rc_s + extra)
                    if step_idx == 1:
                        self.assertEqual(res_s.rejected_receipts, (("late-pr131", "stale_closed_lease"),))
                    m_cur = TaskStateMachine.from_json(m_cur.to_json(), evaluator=_ContEval())
                self.assertEqual(m_cur.get_task(o_new.task.task_id).state, TaskState.EXECUTING)
                audit(world_ok)
        finally:
            sys.modules.pop(mod_name, None)


if __name__ == "__main__":
    unittest.main()
