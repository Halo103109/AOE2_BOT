"""Independent stdlib-only unit and boundary tests for tools.task_model.

Covers all lifecycle transitions, event re-evaluation (without hardcoding
under_attack => retreat), no duplicate orders on continue, pause/resume
legality, unresolved blockage abandonment, single-owner lease authority with
verifiable grant/revoke sequences, no preemption on contention or unknown
receipts, seat isolation, hidden-state invariance, capacity/debounce/progress/
commitment/deadline limits, clock rollback, new match, unit invalidation,
target visibility/vanishing, and fail-closed serialization recovery.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
import types
import unittest

from tools import task_model as tm
from tools.task_model import (
    ActionStatus,
    DecisionKind,
    EvaluationContext,
    EvaluationDecision,
    EventKind,
    Goal,
    GoalState,
    HostReceipt,
    InterruptCause,
    LeaseKind,
    LeaseState,
    ObservedContact,
    ObservedOwnUnit,
    PlanCandidate,
    ReceiptStatus,
    SeatObservation,
    TaskConfig,
    TaskEvent,
    TaskProposalRequest,
    TaskState,
    TaskStateMachine,
    TransitionKind,
    UnitOrderSpec,
)


class _FnEvaluator:
    def __init__(self, fn):
        self.fn = fn
        self.calls: list[EvaluationContext] = []

    def evaluate(self, ctx: EvaluationContext) -> EvaluationDecision:
        self.calls.append(ctx)
        return self.fn(ctx)


def _unit(
    unit_id: int = 10,
    *,
    kind: str = "knight",
    pos: tuple[float, float] = (10.0, 10.0),
    hp: float = 100.0,
    max_hp: float = 100.0,
    finished: bool = True,
    inside: bool = False,
    is_producer: bool = False,
    order_verb: str = "idle",
    order_target: int = 0,
    order_point: tuple[float, float] | None = None,
    order_item: str = "",
    queue: tuple[str, ...] = (),
) -> ObservedOwnUnit:
    return ObservedOwnUnit(
        unit_id=unit_id,
        kind=kind,
        pos=pos,
        hp=hp,
        max_hp=max_hp,
        finished=finished,
        inside=inside,
        is_producer=is_producer,
        order_verb=order_verb,
        order_target=order_target,
        order_point=order_point,
        order_item=order_item,
        queue=queue,
    )


def _obs(
    tick: int,
    *,
    match_id: str = "m1",
    seat: int = 2,
    own_units: tuple[ObservedOwnUnit, ...] | None = None,
    visible_contacts: tuple[ObservedContact, ...] = (),
    memory_contacts: tuple[ObservedContact, ...] = (),
    active_hazards: tuple[str, ...] = (),
    cleared_causes: tuple[str, ...] = (),
) -> SeatObservation:
    if own_units is None:
        own_units = (_unit(10),)
    return SeatObservation(
        match_id=match_id,
        seat=seat,
        tick=tick,
        own_units=own_units,
        visible_contacts=visible_contacts,
        memory_contacts=memory_contacts,
        allies=(seat,),
        stock=(200, 100, 100, 0),
        pop=10,
        pop_limit=20,
        active_hazards=active_hazards,
        cleared_causes=cleared_causes,
    )


def _confirm(
    machine: TaskStateMachine,
    outcome_or_prop,
    *,
    tick: int,
    receipt_id: str,
    obs: SeatObservation,
    evaluator=None,
):
    prop = outcome_or_prop.order_proposal if hasattr(outcome_or_prop, "order_proposal") else outcome_or_prop
    receipts = tuple(
        HostReceipt(
            receipt_id=f"{receipt_id}:{idx}",
            match_id=prop.match_id,
            seat=prop.seat,
            tick=tick,
            lease_id=prop.lease_id,
            lease_grant_seq=prop.lease_grant_seq,
            command_seq=prop.command_seq,
            status=ReceiptStatus.ACCEPTED,
            unit_id=o.unit_id,
            order_verb=o.verb,
        )
        for idx, o in enumerate(prop.orders)
    )
    return machine.step(obs, receipts=receipts, evaluator=evaluator)


class TaskModelStateMachineTests(unittest.TestCase):
    def test_pure_stdlib_and_no_private_external_access(self):
        src = Path(tm.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        for forbidden in ("sim", "training", "numpy", "torch"):
            self.assertNotIn(forbidden, imported)
        self.assertNotIn("tools", imported)
        bad_priv = [
            (node.lineno, node.attr) for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr.startswith("_")
            and not (node.attr.startswith("__") and node.attr.endswith("__"))
            and not (isinstance(node.value, ast.Name) and node.value.id in ("self", "machine", "cls"))
        ]
        self.assertEqual(bad_priv, [])

    def test_separation_of_proposal_vs_host_confirmation_and_continue_no_reissue(self):
        ev = _FnEvaluator(lambda ctx: EvaluationDecision(kind=DecisionKind.CONTINUE, reason="hold_plan"))
        m = TaskStateMachine("m1", 2, evaluator=ev)
        enemy = ObservedContact(contact_id=99, owner=7, kind="villager", pos=(14.0, 10.0))
        obs0 = _obs(0, own_units=(_unit(10),), visible_contacts=(enemy,))
        m.register_goal(Goal("g1", "m1", 2, "raid", target_contact_id=99, preferred_units=(10,)))

        cand = PlanCandidate("raid_direct", (UnitOrderSpec(10, "attack", target_id=99),), route_tag="direct")
        out = m.propose_task(TaskProposalRequest("g1", "planner", (10,), LeaseKind.SQUAD, cand, commitment_ticks=5), obs0)
        self.assertTrue(out.accepted)
        self.assertEqual(out.task.state, TaskState.PROPOSED)
        self.assertEqual(out.task.current_action.status, ActionStatus.PROPOSED)
        self.assertEqual(out.order_proposal.execution_stage, "reference_proposal_only")
        self.assertTrue(out.order_proposal.requires_host_receipt)
        self.assertEqual(out.order_proposal.command_seq, 1)

        # Before host receipt arrives, task remains PROPOSED (not EXECUTING!).
        res_wait = m.step(_obs(1, own_units=(_unit(10),), visible_contacts=(enemy,)))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.PROPOSED)
        self.assertEqual(res_wait.order_proposals, ())

        # Real host ACCEPTED receipt transitions PROPOSED -> EXECUTING.
        obs_exec = _obs(
            1,
            own_units=(_unit(10, order_verb="attack", order_target=99),),
            visible_contacts=(enemy,),
        )
        res_ack = _confirm(m, out, tick=1, receipt_id="rc-1", obs=obs_exec)
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(m.get_task(out.task.task_id).current_action.status, ActionStatus.CONFIRMED)
        self.assertEqual(res_ack.order_proposals, ())

        # Under attack event triggers re-evaluation ONLY (does NOT hardcode retreat!).
        # Evaluator chooses CONTINUE -> zero duplicate orders emitted!
        hit_ev = TaskEvent(
            event_id="ev-hit-1",
            match_id="m1",
            seat=2,
            tick=2,
            kind=EventKind.UNDER_ATTACK,
            cause_key="under_attack:unit:10",
            subject_units=(10,),
            task_id=out.task.task_id,
        )
        res_hit = m.step(
            _obs(2, own_units=(_unit(10, hp=98.0, order_verb="attack", order_target=99),), visible_contacts=(enemy,)),
            events=(hit_ev,),
        )
        self.assertEqual(len(ev.calls), 1)
        self.assertEqual(ev.calls[0].trigger_events[0].kind, EventKind.UNDER_ATTACK)
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(res_hit.order_proposals, ())
        self.assertEqual(m.get_lease(out.lease.lease_id).last_command_seq, 1)

        # Even if evaluator returns ADJUST with the exact same active confirmed order,
        # idempotency guard downgrades to CONTINUE without re-issuing!
        same_adj = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.ADJUST,
            candidate=PlanCandidate("raid_direct_dup", (UnitOrderSpec(10, "attack", target_id=99),)),
        ))
        res_dup = m.step(
            _obs(6, own_units=(_unit(10, hp=98.0, order_verb="attack", order_target=99),), visible_contacts=(enemy,)),
            evaluator=same_adj,
        )
        self.assertEqual(res_dup.order_proposals, ())
        self.assertEqual(m.get_lease(out.lease.lease_id).last_command_seq, 1)
        self.assertEqual(m.get_task(out.task.task_id).last_reason, "continue_identical_action_no_reissue")

    def test_adjust_transition_and_complete(self):
        m = TaskStateMachine("m1", 2, config=TaskConfig(require_host_release_ack=False))
        enemy = ObservedContact(99, 7, "villager", (15.0, 10.0))
        obs0 = _obs(0, own_units=(_unit(10),), visible_contacts=(enemy,))
        m.register_goal(Goal("g1", "m1", 2, "raid", target_contact_id=99, preferred_units=(10,)))
        out = m.propose_task(
            TaskProposalRequest("g1", "p", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "move", point=(13.0, 10.0)),)),
                                commitment_ticks=2),
            obs0,
        )
        _confirm(m, out, tick=0, receipt_id="r1",
                 obs=_obs(1, own_units=(_unit(10, order_verb="move", order_point=(13.0, 10.0)),), visible_contacts=(enemy,)))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.EXECUTING)

        # Commitment expires at tick 2 -> evaluator adjusts to attack target 99
        adj_ev = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.ADJUST,
            candidate=PlanCandidate("p2", (UnitOrderSpec(10, "attack", target_id=99),), route_tag="engage"),
            reason="close_enough_to_attack",
        ))
        res2 = m.step(
            _obs(2, own_units=(_unit(10, order_verb="move", order_point=(13.0, 10.0)),), visible_contacts=(enemy,)),
            evaluator=adj_ev,
        )
        self.assertEqual(len(res2.order_proposals), 1)
        self.assertEqual(res2.order_proposals[0].command_seq, 2)
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.ADJUSTING)
        self.assertEqual(m.get_task(out.task.task_id).adjust_count, 1)

        # Confirm adjusted order -> back to EXECUTING
        _confirm(m, res2.order_proposals[0], tick=2, receipt_id="r2",
                 obs=_obs(3, own_units=(_unit(10, order_verb="attack", order_target=99),), visible_contacts=(enemy,)))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.EXECUTING)

        # Target dies -> unit idle -> evaluator completes task & frees ownership
        comp_ev = _FnEvaluator(lambda ctx: EvaluationDecision(kind=DecisionKind.COMPLETE, reason="done"))
        res4 = m.step(_obs(4, own_units=(_unit(10, order_verb="idle"),)), evaluator=comp_ev)
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.COMPLETED)
        self.assertEqual(m.get_goal("g1").state, GoalState.SATISFIED)
        self.assertIsNone(m.owner_of(10))
        self.assertTrue(any(t.kind == TransitionKind.COMPLETE for t in res4.transitions))

    def test_pause_resume_legality_guards_and_safe_replanning(self):
        m = TaskStateMachine("m1", 2, config=TaskConfig(event_debounce_ticks=0))
        enemy = ObservedContact(99, 7, "villager", (20.0, 10.0))
        obs0 = _obs(0, own_units=(_unit(10),), visible_contacts=(enemy,))
        m.register_goal(Goal("g1", "m1", 2, "raid", target_contact_id=99, preferred_units=(10,)))
        cand_old = PlanCandidate("direct_raid", (UnitOrderSpec(10, "attack", target_id=99),), route_tag="north_pass")
        out = m.propose_task(TaskProposalRequest("g1", "p", (10,), LeaseKind.SQUAD, cand_old), obs0)
        _confirm(m, out, tick=0, receipt_id="r1",
                 obs=_obs(1, own_units=(_unit(10, order_verb="attack", order_target=99),), visible_contacts=(enemy,)))

        # Hazard event -> evaluator chooses INTERRUPT_PAUSE
        cause = InterruptCause("hazard:tower_north", EventKind.HAZARD_DETECTED, "ev-haz-1", 2,
                               summary="tower covering north pass", hazardous_route_tag="north_pass")
        pause_ev = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.INTERRUPT_PAUSE, interrupt_cause=cause, reason="tower_blocking"
        ))
        res_pause = m.step(
            _obs(2, own_units=(_unit(10, order_verb="attack", order_target=99),),
                 visible_contacts=(enemy,), active_hazards=("hazard:tower_north",)),
            events=(TaskEvent("ev-haz-1", "m1", 2, 2, EventKind.HAZARD_DETECTED, "hazard:tower_north", (10,)),),
            evaluator=pause_ev,
        )
        task = m.get_task(out.task.task_id)
        self.assertEqual(task.state, TaskState.PAUSED)
        self.assertEqual([t.kind for t in res_pause.transitions if t.task_id == task.task_id][:2],
                         [TransitionKind.INTERRUPT, TransitionKind.PAUSE])
        # Old lease is REVOKING (awaiting host release) -> still owns unit 10!
        self.assertEqual(m.get_lease(out.lease.lease_id).state, LeaseState.REVOKING)
        self.assertIsNotNone(m.owner_of(10))

        # Host releases old lease cleanly at tick 3
        rel_rc = HostReceipt("rc-rel-1", "m1", 2, 3, out.lease.lease_id, out.lease.grant_seq, 0,
                             ReceiptStatus.RELEASED, reason="hold")
        m.step(_obs(3, own_units=(_unit(10, order_verb="guard"),),
                    visible_contacts=(enemy,), active_hazards=("hazard:tower_north",)),
               receipts=(rel_rc,))
        self.assertIsNone(m.owner_of(10))

        # Guard 1: Cause NOT cleared -> replaying old plan/route MUST BE BLOCKED!
        replay_old = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.RESUME,
            candidate=PlanCandidate("direct_raid", (UnitOrderSpec(10, "attack", target_id=99),),
                                    plan_signature=cand_old.plan_signature, route_tag="north_pass", route_safe=True),
            compared_plan_ids=("direct_raid", "abandon"),
        ))
        res_blk1 = m.step(
            _obs(4, own_units=(_unit(10, order_verb="guard"),),
                 visible_contacts=(enemy,), active_hazards=("hazard:tower_north",)),
            events=(TaskEvent("ev-chk-1", "m1", 2, 4, EventKind.RESUME_CHECK, "hazard:tower_north", (10,)),),
            evaluator=replay_old,
        )
        self.assertEqual(res_blk1.order_proposals, ())
        self.assertEqual(task.state, TaskState.PAUSED)
        self.assertEqual(task.last_reason, "resume_blocked:cause_not_cleared_old_plan_forbidden")

        # Guard 2: Missing re-comparison list MUST BE BLOCKED even after cause clears!
        no_cmp = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.RESUME,
            candidate=PlanCandidate("fresh_raid", (UnitOrderSpec(10, "attack", target_id=99),),
                                    route_tag="north_cleared", route_safe=True),
            compared_plan_ids=(),
        ))
        res_blk2 = m.step(
            _obs(5, own_units=(_unit(10, order_verb="guard"),),
                 visible_contacts=(enemy,), cleared_causes=("hazard:tower_north",)),
            events=(TaskEvent("ev-clr-1", "m1", 2, 5, EventKind.HAZARD_CLEARED, "hazard:tower_north", (10,)),),
            evaluator=no_cmp,
        )
        self.assertEqual(res_blk2.order_proposals, ())
        self.assertEqual(task.last_reason, "resume_blocked:missing_recomparison")

        # Guard 3: Unsafe route (route_safe=False) MUST BE BLOCKED even after cause clears!
        unsafe_ev = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.RESUME,
            candidate=PlanCandidate("unsafe_plan", (UnitOrderSpec(10, "move", point=(19.0, 10.0)),),
                                    route_tag="still_hot", route_safe=False),
            compared_plan_ids=("unsafe_plan", "abandon"),
        ))
        res_blk3 = m.step(
            _obs(6, own_units=(_unit(10, order_verb="guard"),),
                 visible_contacts=(enemy,), cleared_causes=("hazard:tower_north",)),
            evaluator=unsafe_ev,
        )
        self.assertEqual(res_blk3.order_proposals, ())
        self.assertEqual(task.last_reason, "resume_blocked:route_still_dangerous")

        # Guard 4: Legitimate fresh re-comparison with safe plan -> RESUMING with fresh lease & higher grant_seq!
        safe_ev = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.RESUME,
            candidate=PlanCandidate("south_flank_raid", (UnitOrderSpec(10, "move", point=(18.0, 14.0)),),
                                    route_tag="south_flank", route_safe=True),
            compared_plan_ids=("direct_raid", "south_flank_raid", "abandon"),
            reason="recompared_safe_flank",
        ))
        res_ok = m.step(
            _obs(7, own_units=(_unit(10, order_verb="guard"),),
                 visible_contacts=(enemy,), cleared_causes=("hazard:tower_north",)),
            evaluator=safe_ev,
        )
        self.assertEqual(task.state, TaskState.RESUMING)
        self.assertEqual(len(res_ok.order_proposals), 1)
        self.assertEqual(len(res_ok.lease_directives), 1)
        new_lease = m.get_lease(task.active_lease_id)
        old_lease = m.get_lease(out.lease.lease_id)
        self.assertGreater(new_lease.lease_id, old_lease.lease_id)
        self.assertGreater(new_lease.grant_seq, old_lease.revoke_seq)
        self.assertEqual(res_ok.order_proposals[0].command_seq, 1)

        # Confirm resumed order -> EXECUTING!
        _confirm(m, res_ok.order_proposals[0], tick=7, receipt_id="r-res",
                 obs=_obs(8, own_units=(_unit(10, order_verb="move", order_point=(18.0, 14.0)),), visible_contacts=(enemy,)))
        self.assertEqual(task.state, TaskState.EXECUTING)
        self.assertEqual(task.resume_count, 1)

    def test_resume_allows_genuinely_different_safe_alternative_route_while_old_blocked(self):
        m = TaskStateMachine("m1", 2, config=TaskConfig(require_host_release_ack=False, event_debounce_ticks=0))
        obs0 = _obs(0, own_units=(_unit(10),))
        m.register_goal(Goal("g1", "m1", 2, "move_zone", target_point=(25.0, 10.0), preferred_units=(10,)))
        out = m.propose_task(
            TaskProposalRequest("g1", "p", (10,), LeaseKind.SQUAD,
                                PlanCandidate("north", (UnitOrderSpec(10, "move", point=(25.0, 10.0)),), route_tag="north")),
            obs0,
        )
        _confirm(m, out, tick=0, receipt_id="r1",
                 obs=_obs(1, own_units=(_unit(10, order_verb="move", order_point=(25.0, 10.0)),)))
        # Pause due to north route blocked
        m.step(
            _obs(2, own_units=(_unit(10, order_verb="move", order_point=(25.0, 10.0)),), active_hazards=("block:north",)),
            events=(TaskEvent("e1", "m1", 2, 2, EventKind.ROUTE_BLOCKED, "block:north", (10,)),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("block:north", EventKind.ROUTE_BLOCKED, "e1", 2, hazardous_route_tag="north"),
            )),
        )
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.PAUSED)

        # North is STILL blocked, but evaluator plans genuinely different safe south route -> ALLOWED!
        alt_ev = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.RESUME,
            candidate=PlanCandidate("south_detour", (UnitOrderSpec(10, "move", point=(25.0, 20.0)),),
                                    route_tag="south", route_safe=True),
            compared_plan_ids=("north", "south_detour", "abandon"),
            reason="safe_alternative_route",
        ))
        res = m.step(
            _obs(3, own_units=(_unit(10, order_verb="guard"),), active_hazards=("block:north",)),
            events=(TaskEvent("e2", "m1", 2, 3, EventKind.RESUME_CHECK, "block:north", (10,)),),
            evaluator=alt_ev,
        )
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.RESUMING)
        self.assertEqual(len(res.order_proposals), 1)
        self.assertEqual(res.order_proposals[0].plan_id, "south_detour")

    def test_no_preemption_on_contention_revoking_unknown_and_receipt_timeout(self):
        m = TaskStateMachine("m1", 2, config=TaskConfig(receipt_timeout_ticks=2))
        tc = _unit(20, kind="town_center", is_producer=True)
        k1 = _unit(10, kind="knight")
        obs0 = _obs(0, own_units=(k1, tc))
        m.register_goal(Goal("g-a", "m1", 2, "raid", preferred_units=(10,)))
        m.register_goal(Goal("g-b", "m1", 2, "urgent_defend", preferred_units=(10,)))
        m.register_goal(Goal("g-q1", "m1", 2, "eco1", lease_kind=LeaseKind.QUEUE, preferred_units=(20,)))
        m.register_goal(Goal("g-q2", "m1", 2, "eco2", lease_kind=LeaseKind.QUEUE, preferred_units=(20,)))

        # 1. Same-tick contention on knight: A wins, B denied without stealing!
        ra, rb = m.propose_batch((
            TaskProposalRequest("g-a", "ctrl_a", (10,), LeaseKind.SQUAD,
                                PlanCandidate("pa", (UnitOrderSpec(10, "guard"),))),
            TaskProposalRequest("g-b", "ctrl_b", (10,), LeaseKind.SQUAD,
                                PlanCandidate("pb", (UnitOrderSpec(10, "move", point=(5.0, 5.0)),))),
        ), obs0)
        self.assertTrue(ra.accepted)
        self.assertFalse(rb.accepted)
        self.assertEqual(rb.reason, "lease_denied:unit_already_owned")
        self.assertEqual(m.owner_of(10).lease_id, ra.lease.lease_id)

        # 2. Explicit receipt UNKNOWN on queue -> UNKNOWN_HOLD blocks competitor!
        rq1 = m.propose_task(
            TaskProposalRequest("g-q1", "eco1", (20,), LeaseKind.QUEUE,
                                PlanCandidate("pq1", (UnitOrderSpec(20, "train", item="villager"),))),
            obs0,
        )
        self.assertTrue(rq1.accepted)
        res_unk = m.step(
            _obs(1, own_units=(k1, tc)),
            receipts=(HostReceipt("rc-u1", "m1", 2, 0, rq1.lease.lease_id, rq1.lease.grant_seq, 1,
                                  ReceiptStatus.UNKNOWN, unit_id=20, reason="reply_timeout"),),
        )
        self.assertEqual(m.get_task(rq1.task.task_id).state, TaskState.OUT_OF_CONTROL)
        self.assertEqual(m.get_lease(rq1.lease.lease_id).state, LeaseState.UNKNOWN_HOLD)
        self.assertTrue(any(y.lease_id == rq1.lease.lease_id and not y.ownership_settled for y in res_unk.base_yields))

        rq2_blocked = m.propose_task(
            TaskProposalRequest("g-q2", "eco2", (20,), LeaseKind.QUEUE,
                                PlanCandidate("pq2", (UnitOrderSpec(20, "train", item="villager"),))),
            _obs(1, own_units=(k1, tc)),
        )
        self.assertFalse(rq2_blocked.accepted)
        self.assertEqual(rq2_blocked.reason, "lease_denied:unknown_hold")

        # 3. Missing receipt timeout on knight (ra never received a receipt by tick 2) -> UNKNOWN_HOLD!
        res_to = m.step(_obs(2, own_units=(k1, tc)))
        self.assertEqual(m.get_task(ra.task.task_id).state, TaskState.OUT_OF_CONTROL)
        self.assertEqual(m.get_lease(ra.lease.lease_id).state, LeaseState.UNKNOWN_HOLD)
        self.assertTrue(any(y.lease_id == ra.lease.lease_id and "receipt_timeout" in y.reason for y in res_to.base_yields))

        # Still blocked until RELEASED arrives!
        rb_still = m.propose_task(
            TaskProposalRequest("g-b", "ctrl_b", (10,), LeaseKind.SQUAD,
                                PlanCandidate("pb2", (UnitOrderSpec(10, "guard"),))),
            _obs(2, own_units=(k1, tc)),
        )
        self.assertFalse(rb_still.accepted)
        self.assertEqual(rb_still.reason, "lease_denied:unknown_hold")

        # Once host confirms RELEASED, new lease succeeds with strictly higher grant_seq!
        res_rel = m.step(
            _obs(3, own_units=(k1, tc)),
            receipts=(HostReceipt("rc-rel-q1", "m1", 2, 3, rq1.lease.lease_id, rq1.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="preserve_queue"),),
        )
        self.assertTrue(any(y.lease_id == rq1.lease.lease_id and y.ownership_settled for y in res_rel.base_yields))
        rq2_ok = m.propose_task(
            TaskProposalRequest("g-q2", "eco2", (20,), LeaseKind.QUEUE,
                                PlanCandidate("pq2", (UnitOrderSpec(20, "train", item="villager"),))),
            _obs(3, own_units=(k1, tc)),
        )
        self.assertTrue(rq2_ok.accepted)
        self.assertGreater(rq2_ok.lease.grant_seq, m.get_lease(rq1.lease.lease_id).revoke_seq)

    def test_partial_squad_rejection_and_control_lost_yield_to_base(self):
        m = TaskStateMachine("m1", 2)
        u1, u2 = _unit(10), _unit(11)
        m.register_goal(Goal("g1", "m1", 2, "raid", preferred_units=(10, 11)))
        cand = PlanCandidate("sq", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "attack", target_id=999)))
        out = m.propose_task(TaskProposalRequest("g1", "sq", (10, 11), LeaseKind.SQUAD, cand),
                             _obs(0, own_units=(u1, u2)))
        self.assertTrue(out.accepted)
        # Unit 10 accepted, unit 11 rejected -> whole task OUT_OF_CONTROL, NOT EXECUTING!
        res = m.step(
            _obs(1, own_units=(u1, u2)),
            receipts=(
                HostReceipt("r1", "m1", 2, 0, out.lease.lease_id, out.lease.grant_seq, 1,
                            ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard"),
                HostReceipt("r2", "m1", 2, 0, out.lease.lease_id, out.lease.grant_seq, 1,
                            ReceiptStatus.REJECTED, unit_id=11, order_verb="attack", reason="no_visible_enemy"),
            ),
        )
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.OUT_OF_CONTROL)
        self.assertEqual(m.get_lease(out.lease.lease_id).state, LeaseState.REVOKING)
        self.assertTrue(any("no_visible_enemy" in y.reason for y in res.base_yields))

        # External override -> control_lost detection
        m2 = TaskStateMachine("m1", 2, config=TaskConfig(require_host_release_ack=False))
        m2.register_goal(Goal("g2", "m1", 2, "move", preferred_units=(10,)))
        o2 = m2.propose_task(
            TaskProposalRequest("g2", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("mv", (UnitOrderSpec(10, "move", point=(15.0, 10.0)),))),
            _obs(0, own_units=(_unit(10),)),
        )
        _confirm(m2, o2, tick=0, receipt_id="rk",
                 obs=_obs(1, own_units=(_unit(10, order_verb="move", order_point=(15.0, 10.0)),)))
        # External script overwrote unit 10 to a different move point!
        res_cl = m2.step(_obs(2, own_units=(_unit(10, order_verb="move", order_point=(99.0, 99.0)),)))
        self.assertEqual(m2.get_task(o2.task.task_id).state, TaskState.OUT_OF_CONTROL)
        self.assertTrue(any("control_lost" in y.reason for y in res_cl.base_yields))
        self.assertIsNone(m2.owner_of(10))

    def test_no_suitable_candidate_yields_to_base_instead_of_forcing_action(self):
        m = TaskStateMachine("m1", 2, config=TaskConfig(require_host_release_ack=False))
        m.register_goal(Goal("g1", "m1", 2, "raid", preferred_units=(10,)))

        # At proposal time: candidate=None -> explicit BaseYield, no task/lease created!
        out_none = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD, candidate=None),
            _obs(0, own_units=(_unit(10),)),
        )
        self.assertFalse(out_none.accepted)
        self.assertEqual(out_none.reason, "no_suitable_candidate")
        self.assertIsNotNone(out_none.base_yield)
        self.assertIsNone(m.owner_of(10))

        # During execution: evaluator returns YIELD_TO_BASE -> releases cleanly to base!
        out = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(10, "guard"),)), commitment_ticks=1),
            _obs(0, own_units=(_unit(10),)),
        )
        _confirm(m, out, tick=0, receipt_id="r1", obs=_obs(1, own_units=(_unit(10, order_verb="guard"),)))
        res_y = m.step(
            _obs(2, own_units=(_unit(10, order_verb="guard"),)),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(kind=DecisionKind.YIELD_TO_BASE, reason="ambiguous")),
        )
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.ABANDONED)
        self.assertIsNone(m.owner_of(10))
        self.assertTrue(any("no_suitable_candidate:ambiguous" in y.reason and y.ownership_settled for y in res_y.base_yields))

    def test_boundaries_time_rollback_new_match_unit_invalid_and_lease_expiry(self):
        # 1. Time rollback -> fail closed, invalidates active tasks, blocks proposals until recovery/new match
        m = TaskStateMachine("m1", 2)
        m.register_goal(Goal("g1", "m1", 2, "raid", preferred_units=(10,)))
        out = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(10, "guard"),))),
            _obs(5, own_units=(_unit(10),)),
        )
        _confirm(m, out, tick=5, receipt_id="r5", obs=_obs(6, own_units=(_unit(10, order_verb="guard"),)))
        res_rb = m.step(_obs(4, own_units=(_unit(10, order_verb="guard"),)))
        self.assertTrue(res_rb.clock_rollback)
        self.assertTrue(m.clock_fault)
        self.assertEqual(m.last_tick, 6)  # Never rewinds clock!
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.INVALIDATED)
        self.assertEqual(res_rb.order_proposals, ())
        self.assertTrue(any("time_rollback" in y.reason for y in res_rb.base_yields))
        # Subsequent proposals blocked while clock_fault active
        blocked = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(10, "guard"),))),
            _obs(7, own_units=(_unit(10),)),
        )
        self.assertFalse(blocked.accepted)
        self.assertEqual(blocked.reason, "clock_rollback_fault")

        # 2. New match resets all state cleanly and rejects stale receipts/events
        res_nm = m.step(
            _obs(0, match_id="m2", own_units=(_unit(10),)),
            events=(TaskEvent("old-ev", "m1", 2, 0, EventKind.CUSTOM, "old"),),
            receipts=(HostReceipt("old-rc", "m1", 2, 0, 1, 1, 1, ReceiptStatus.ACCEPTED),),
        )
        self.assertTrue(res_nm.new_match_reset)
        self.assertFalse(m.clock_fault)
        self.assertEqual(m.match_id, "m2")
        self.assertEqual(m.match_generation, 2)
        self.assertEqual(m.tasks(), {})
        self.assertEqual(m.leases(), {})
        self.assertEqual(res_nm.dropped_events, (("old-ev", "stale_match_event"),))
        self.assertEqual(res_nm.rejected_receipts, (("old-rc", "stale_match_receipt"),))

        # 3. Unit invalidation (unit missing / inside / dead)
        m.register_goal(Goal("g2", "m2", 2, "raid", preferred_units=(10, 11)))
        o_sq = m.propose_task(
            TaskProposalRequest("g2", "c", (10, 11), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard")))),
            _obs(0, match_id="m2", own_units=(_unit(10), _unit(11))),
        )
        _confirm(m, o_sq, tick=0, receipt_id="r-m2",
                 obs=_obs(1, match_id="m2", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))
        res_dead = m.step(_obs(2, match_id="m2", own_units=(_unit(10, order_verb="guard"),)))  # unit 11 died!
        self.assertEqual(m.get_task(o_sq.task.task_id).state, TaskState.INVALIDATED)
        self.assertIn("unit_invalid:11", m.get_task(o_sq.task.task_id).last_reason)
        self.assertTrue(any("unit_invalid:11" in y.reason for y in res_dead.base_yields))

        # 4. Lease expiration (both idle -> INVALIDATED and in-flight -> OUT_OF_CONTROL + UNKNOWN_HOLD)
        m_exp = TaskStateMachine("m3", 2, config=TaskConfig(require_host_release_ack=False))
        m_exp.register_goal(Goal("g-e1", "m3", 2, "hold", preferred_units=(10,)))
        m_exp.register_goal(Goal("g-e2", "m3", 2, "hold2", preferred_units=(11,)))
        oe1 = m_exp.propose_task(
            TaskProposalRequest("g-e1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(10, "guard"),)), lease_ttl_ticks=2),
            _obs(0, match_id="m3", own_units=(_unit(10), _unit(11))),
        )
        oe2 = m_exp.propose_task(
            TaskProposalRequest("g-e2", "c", (11,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(11, "guard"),)), lease_ttl_ticks=2),
            _obs(0, match_id="m3", own_units=(_unit(10), _unit(11))),
        )
        # Confirm oe1 only; leave oe2 in-flight when TTL hits at tick 2
        _confirm(m_exp, oe1, tick=0, receipt_id="re1",
                 obs=_obs(1, match_id="m3", own_units=(_unit(10, order_verb="guard"), _unit(11))))
        m_exp.step(_obs(2, match_id="m3", own_units=(_unit(10, order_verb="guard"), _unit(11))))
        self.assertEqual(m_exp.get_task(oe1.task.task_id).state, TaskState.INVALIDATED)
        self.assertEqual(m_exp.get_lease(oe1.lease.lease_id).state, LeaseState.EXPIRED)
        self.assertIsNone(m_exp.owner_of(10))
        self.assertEqual(m_exp.get_task(oe2.task.task_id).state, TaskState.OUT_OF_CONTROL)
        self.assertEqual(m_exp.get_lease(oe2.lease.lease_id).state, LeaseState.UNKNOWN_HOLD)
        self.assertIsNotNone(m_exp.owner_of(11))

    def test_boundaries_target_visibility_vanished_dedup_debounce_stall_deadline_and_capacity(self):
        cfg = TaskConfig(
            event_debounce_ticks=3,
            default_stall_limit_ticks=3,
            max_goals_per_seat=2,
            max_active_tasks_per_seat=2,
            max_paused_tasks_per_seat=1,
            max_events_per_tick=2,
            require_host_release_ack=False,
        )
        seen_triggers: list[tuple[int, tuple[EventKind, ...]]] = []

        def decide(ctx: EvaluationContext) -> EvaluationDecision:
            seen_triggers.append((ctx.observation.tick, tuple(e.kind for e in ctx.trigger_events)))
            if any(e.kind == EventKind.TARGET_VANISHED for e in ctx.trigger_events):
                return EvaluationDecision(kind=DecisionKind.ABANDON, reason="target_gone")
            return EvaluationDecision(kind=DecisionKind.CONTINUE, reason="ok")

        m = TaskStateMachine("m1", 2, config=cfg, evaluator=_FnEvaluator(decide))
        enemy = ObservedContact(99, 7, "scout", (15.0, 10.0))
        m.register_goal(Goal("g1", "m1", 2, "raid", target_contact_id=99, preferred_units=(10,), deadline_tick=20))
        m.register_goal(Goal("g2", "m1", 2, "extra", preferred_units=(11,)))
        # Goal capacity enforced!
        self.assertRaises(ValueError, m.register_goal, Goal("g3", "m1", 2, "overflow", preferred_units=(12,)))

        out = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(10, "attack", target_id=99),)),
                                commitment_ticks=15, stall_limit_ticks=3),
            _obs(0, own_units=(_unit(10), _unit(11)), visible_contacts=(enemy,)),
        )
        _confirm(m, out, tick=0, receipt_id="r1",
                 obs=_obs(1, own_units=(_unit(10, order_verb="attack", order_target=99), _unit(11)), visible_contacts=(enemy,)))

        # Duplicate event_id + debounce + max_events_per_tick capacity
        e1 = TaskEvent("dup-1", "m1", 2, 2, EventKind.UNDER_ATTACK, "ua:10", (10,))
        e2_dup = TaskEvent("dup-1", "m1", 2, 2, EventKind.UNDER_ATTACK, "ua:10", (10,))
        e3_over = TaskEvent("over-3", "m1", 2, 2, EventKind.CUSTOM, "c:10", (10,))
        res2 = m.step(
            _obs(2, own_units=(_unit(10, order_verb="attack", order_target=99), _unit(11)), visible_contacts=(enemy,)),
            events=(e1, e2_dup, e3_over),
        )
        self.assertEqual(res2.ignored_duplicate_event_ids, ("dup-1",))
        self.assertEqual(res2.dropped_events, (("over-3", "capacity_exceeded:max_events_per_tick"),))

        # Semantic debounce within 3 ticks (tick 3 - tick 2 = 1 < 3) coalesces new event_id with same cause_key!
        # Also at tick 3 (3 - 0 >= stall_limit=3), PROGRESS_STALLED triggers!
        res3 = m.step(
            _obs(3, own_units=(_unit(10, order_verb="attack", order_target=99), _unit(11)), visible_contacts=(enemy,)),
            events=(TaskEvent("ua-2", "m1", 2, 3, EventKind.UNDER_ATTACK, "ua:10", (10,)),),
        )
        self.assertEqual(res3.debounced_event_ids, ("ua-2",))
        self.assertTrue(any(EventKind.PROGRESS_STALLED in kinds for _, kinds in seen_triggers))

        # Target moves into fog of war -> TARGET_NOT_VISIBLE synthesized
        m.step(_obs(4, own_units=(_unit(10, order_verb="attack", order_target=99), _unit(11)),
                    visible_contacts=(), memory_contacts=(enemy,)))
        self.assertTrue(any(EventKind.TARGET_NOT_VISIBLE in kinds for _, kinds in seen_triggers))

        # Target confirmed vanished -> goal VANISHED + evaluator decides ABANDON
        m.step(
            _obs(5, own_units=(_unit(10, order_verb="idle"), _unit(11))),
            events=(TaskEvent("van-1", "m1", 2, 5, EventKind.TARGET_VANISHED, "vanish:99", goal_id="g1"),),
        )
        self.assertEqual(m.get_goal("g1").state, GoalState.VANISHED)
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.ABANDONED)

        # Deadline expiration on task g2
        out2 = m.propose_task(
            TaskProposalRequest("g2", "c", (11,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(11, "guard"),)), deadline_ticks=3),
            _obs(5, own_units=(_unit(10), _unit(11))),
        )
        _confirm(m, out2, tick=5, receipt_id="r2",
                 obs=_obs(6, own_units=(_unit(10), _unit(11, order_verb="guard"))))
        m.step(_obs(8, own_units=(_unit(10), _unit(11, order_verb="guard"))))
        self.assertEqual(m.get_task(out2.task.task_id).state, TaskState.ABANDONED)
        self.assertEqual(m.get_task(out2.task.task_id).last_reason, "deadline_expired")

    def test_seat_isolation_and_hidden_opponent_invariance(self):
        m = TaskStateMachine("m1", 2)
        # Cross-seat goal, observation, event, receipt must all be rejected!
        self.assertRaises(ValueError, m.register_goal, Goal("g-x", "m1", 6, "raid"))
        self.assertRaises(ValueError, m.step, _obs(0, seat=6))
        self.assertRaises(ValueError, m.step, _obs(0, seat=2),
                          events=(TaskEvent("e1", "m1", 6, 0, EventKind.UNDER_ATTACK, "ua"),))
        self.assertRaises(ValueError, m.step, _obs(0, seat=2),
                          receipts=(HostReceipt("r1", "m1", 6, 0, 1, 1, 1, ReceiptStatus.ACCEPTED),))

        # Two isolated machines given identical SeatObservation produce byte-for-byte identical state!
        def run_with_hidden_metadata(_hidden_enemy_army: int) -> str:
            ev = _FnEvaluator(lambda ctx: EvaluationDecision(kind=DecisionKind.CONTINUE))
            sm = TaskStateMachine("m1", 2, evaluator=ev)
            enemy = ObservedContact(99, 7, "town_center", (22.0, 10.0), finished=True)
            sm.register_goal(Goal("g1", "m1", 2, "raid", target_contact_id=99, preferred_units=(10,)))
            o0 = _obs(0, own_units=(_unit(10),), visible_contacts=(enemy,))
            pr = sm.propose_task(
                TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                    PlanCandidate("p", (UnitOrderSpec(10, "attack", target_id=99),))),
                o0,
            )
            _confirm(sm, pr, tick=0, receipt_id="r0",
                     obs=_obs(1, own_units=(_unit(10, order_verb="attack", order_target=99),), visible_contacts=(enemy,)))
            sm.step(_obs(2, own_units=(_unit(10, order_verb="attack", order_target=99),), visible_contacts=(enemy,)))
            return sm.state_digest()

        self.assertEqual(run_with_hidden_metadata(0), run_with_hidden_metadata(50))

    def test_serialization_recovery_equivalence_and_tamper_rejection(self):
        enemy = ObservedContact(99, 7, "villager", (18.0, 10.0))

        def make_eval():
            def fn(ctx: EvaluationContext) -> EvaluationDecision:
                if ctx.is_resume_attempt:
                    if ctx.cause_cleared:
                        return EvaluationDecision(
                            kind=DecisionKind.RESUME,
                            candidate=PlanCandidate("flank_ok", (UnitOrderSpec(10, "attack", target_id=99),),
                                                    route_tag="flank_ok", route_safe=True),
                            compared_plan_ids=("direct", "flank_ok", "abandon"),
                            reason="resumed_after_restore",
                        )
                    return EvaluationDecision(kind=DecisionKind.CONTINUE)
                if "haz:1" in ctx.observation.active_hazards:
                    return EvaluationDecision(
                        kind=DecisionKind.INTERRUPT_PAUSE,
                        interrupt_cause=InterruptCause("haz:1", EventKind.HAZARD_DETECTED, "eh1", ctx.observation.tick,
                                                       hazardous_route_tag="direct"),
                    )
                return EvaluationDecision(kind=DecisionKind.CONTINUE)
            return _FnEvaluator(fn)

        def setup_to_paused() -> tuple[TaskStateMachine, str, int, int]:
            sm = TaskStateMachine("m-ser", 2, config=TaskConfig(event_debounce_ticks=0), evaluator=make_eval())
            sm.register_goal(Goal("g1", "m-ser", 2, "raid", target_contact_id=99, preferred_units=(10,)))
            out = sm.propose_task(
                TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                    PlanCandidate("direct", (UnitOrderSpec(10, "attack", target_id=99),), route_tag="direct")),
                _obs(0, match_id="m-ser", own_units=(_unit(10),), visible_contacts=(enemy,)),
            )
            _confirm(sm, out, tick=0, receipt_id="r0",
                     obs=_obs(1, match_id="m-ser", own_units=(_unit(10, order_verb="attack", order_target=99),),
                              visible_contacts=(enemy,)))
            sm.step(
                _obs(2, match_id="m-ser", own_units=(_unit(10, order_verb="attack", order_target=99),),
                     visible_contacts=(enemy,), active_hazards=("haz:1",)),
                events=(TaskEvent("eh1", "m-ser", 2, 2, EventKind.HAZARD_DETECTED, "haz:1", (10,)),),
            )
            return sm, out.task.task_id, out.lease.lease_id, out.lease.grant_seq

        uninterrupted, tid, lid, gseq = setup_to_paused()
        raw_json = uninterrupted.to_json()
        restored = TaskStateMachine.from_json(raw_json, evaluator=make_eval())
        self.assertEqual(uninterrupted.state_digest(), restored.state_digest())

        # Advance both identically: host release at tick 3, hazard cleared + resume at tick 4, confirm at tick 5
        rel = HostReceipt("rc-rel", "m-ser", 2, 3, lid, gseq, 0, ReceiptStatus.RELEASED, reason="hold")
        o3 = _obs(3, match_id="m-ser", own_units=(_unit(10, order_verb="guard"),),
                  visible_contacts=(enemy,), active_hazards=("haz:1",))
        o4 = _obs(4, match_id="m-ser", own_units=(_unit(10, order_verb="guard"),),
                  visible_contacts=(enemy,), cleared_causes=("haz:1",))
        ev4 = (TaskEvent("ec4", "m-ser", 2, 4, EventKind.HAZARD_CLEARED, "haz:1", (10,)),)

        for sm in (uninterrupted, restored):
            sm.step(o3, receipts=(rel,))
            r4 = sm.step(o4, events=ev4)
            self.assertEqual(len(r4.order_proposals), 1)
            _confirm(sm, r4.order_proposals[0], tick=4, receipt_id="r4",
                     obs=_obs(5, match_id="m-ser", own_units=(_unit(10, order_verb="attack", order_target=99),),
                              visible_contacts=(enemy,)))

        self.assertEqual(uninterrupted.state_digest(), restored.state_digest())
        self.assertEqual(restored.get_task(tid).state, TaskState.EXECUTING)
        self.assertEqual(restored.get_task(tid).resume_count, 1)

        # Fail-closed tamper / corruption checks on deserialization
        payload = json.loads(raw_json)
        bad_digest = copy.deepcopy(payload)
        bad_digest["body"]["authority_seq"] += 1
        self.assertRaises(ValueError, TaskStateMachine.from_dict, bad_digest)

        bad_schema = copy.deepcopy(payload)
        bad_schema["schema"] = "aoe2.task_model.v999"
        self.assertRaises(ValueError, TaskStateMachine.from_dict, bad_schema)

        bad_owners = copy.deepcopy(payload)
        bad_owners["body"]["unit_owners"] = []  # inconsistent with active/revoking lease!
        bad_owners["sha256"] = tm.canonical_digest(bad_owners["body"])
        self.assertRaises(ValueError, TaskStateMachine.from_dict, bad_owners)

        bad_seat = copy.deepcopy(payload)
        bad_seat["body"]["goals"][0]["seat"] = 9
        bad_seat["sha256"] = tm.canonical_digest(bad_seat["body"])
        self.assertRaises(ValueError, TaskStateMachine.from_dict, bad_seat)

    def test_receipt_correlation_stale_grant_seq_duplicates_and_event_time_guards(self):
        m = TaskStateMachine("m1", 2, config=TaskConfig(max_event_lag_ticks=3))
        m.register_goal(Goal("g1", "m1", 2, "raid", preferred_units=(10,)))
        out = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(10, "guard"),))),
            _obs(5, own_units=(_unit(10),)),
        )
        # Wrong lease_grant_seq, future receipt, future event, over-lag event -> all safely rejected/dropped
        res = m.step(
            _obs(6, own_units=(_unit(10),)),
            events=(
                TaskEvent("ev-future", "m1", 2, 8, EventKind.CUSTOM, "f"),
                TaskEvent("ev-lag", "m1", 2, 1, EventKind.CUSTOM, "l"),
            ),
            receipts=(
                HostReceipt("rc-bad-seq", "m1", 2, 5, out.lease.lease_id, out.lease.grant_seq + 99, 1,
                            ReceiptStatus.ACCEPTED, unit_id=10),
                HostReceipt("rc-future", "m1", 2, 9, out.lease.lease_id, out.lease.grant_seq, 1,
                            ReceiptStatus.ACCEPTED, unit_id=10),
            ),
        )
        self.assertEqual(res.dropped_events, (("ev-future", "future_tick_event"), ("ev-lag", "stale_lag_event")))
        self.assertEqual(res.rejected_receipts, (("rc-bad-seq", "stale_or_unknown_lease"),
                                                 ("rc-future", "future_tick_receipt")))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.PROPOSED)

        # Legacy/unproven format omitting order_verb and action_id must be conservatively rejected!
        legacy_rc = HostReceipt("rc-legacy-empty-verb", "m1", 2, 6, out.lease.lease_id, out.lease.grant_seq, 1,
                                ReceiptStatus.ACCEPTED, unit_id=10)
        res_legacy = m.step(_obs(6, own_units=(_unit(10, order_verb="guard"),)), receipts=(legacy_rc,))
        self.assertEqual(res_legacy.rejected_receipts, (("rc-legacy-empty-verb", "unproven_receipt_missing_verb"),))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.PROPOSED)
        self.assertEqual(m.get_task(out.task.task_id).current_action.status, ActionStatus.PROPOSED)

        # Valid receipt followed by exact duplicate receipt_id -> duplicate ignored cleanly
        good_rc = HostReceipt("rc-ok", "m1", 2, 6, out.lease.lease_id, out.lease.grant_seq, 1,
                              ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard")
        res_ok = m.step(_obs(6, own_units=(_unit(10, order_verb="guard"),)), receipts=(good_rc, good_rc))
        self.assertEqual(res_ok.ignored_duplicate_receipt_ids, ("rc-ok",))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.EXECUTING)

        # Unexpected ACCEPTED with different receipt_id after already confirmed -> fail-closed UNKNOWN_HOLD!
        bogus_rc = HostReceipt("rc-bogus", "m1", 2, 6, out.lease.lease_id, out.lease.grant_seq, 1,
                               ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard")
        res_bogus = m.step(_obs(6, own_units=(_unit(10, order_verb="guard"),)), receipts=(bogus_rc,))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.OUT_OF_CONTROL)
        self.assertEqual(m.get_lease(out.lease.lease_id).state, LeaseState.UNKNOWN_HOLD)
        self.assertEqual(res_bogus.rejected_receipts, (("rc-bogus", "unexpected_accepted_seq"),))

        # Serialization preserves UNKNOWN_HOLD lock across restore!
        restored = TaskStateMachine.from_json(m.to_json())
        self.assertEqual(restored.get_lease(out.lease.lease_id).state, LeaseState.UNKNOWN_HOLD)
        m_deny = restored.propose_task(
            TaskProposalRequest("g1", "rival", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(10, "guard"),))),
            _obs(7, own_units=(_unit(10, order_verb="guard"),)),
        )
        self.assertFalse(m_deny.accepted)
        self.assertEqual(m_deny.reason, "lease_denied:unknown_hold")

    def test_queue_kind_validation_paused_limits_revoking_resume_block_and_clock_recovery(self):
        tc = _unit(20, kind="town_center", is_producer=True, queue=())
        k1 = _unit(10, kind="knight")
        k2 = _unit(11, kind="knight")
        m = TaskStateMachine(
            "m1", 2,
            config=TaskConfig(max_paused_tasks_per_seat=1, max_resumes_per_task=1, event_debounce_ticks=0),
        )
        m.register_goal(Goal("g-q", "m1", 2, "eco", lease_kind=LeaseKind.QUEUE, preferred_units=(20,)))
        m.register_goal(Goal("g-s1", "m1", 2, "raid1", preferred_units=(10,)))
        m.register_goal(Goal("g-s2", "m1", 2, "raid2", preferred_units=(11,)))
        obs0 = _obs(0, own_units=(k1, k2, tc))

        # Wrong unit kind / count / verb rejections
        bad_q_multi = m.propose_task(
            TaskProposalRequest("g-q", "eco", (20, 21), LeaseKind.QUEUE,
                                PlanCandidate("q", (UnitOrderSpec(20, "train", item="villager"),
                                                    UnitOrderSpec(21, "train", item="villager")))),
            obs0,
        )
        self.assertFalse(bad_q_multi.accepted)
        self.assertEqual(bad_q_multi.reason, "invalid_queue_unit_count")

        bad_q_unit = m.propose_task(
            TaskProposalRequest("g-q", "eco", (10,), LeaseKind.QUEUE,
                                PlanCandidate("q", (UnitOrderSpec(10, "train", item="villager"),))),
            obs0,
        )
        self.assertFalse(bad_q_unit.accepted)
        self.assertEqual(bad_q_unit.reason, "unit_invalid:10")

        bad_verb = m.propose_task(
            TaskProposalRequest("g-q", "eco", (20,), LeaseKind.QUEUE,
                                PlanCandidate("q", (UnitOrderSpec(20, "attack", target_id=99),))),
            obs0,
        )
        self.assertFalse(bad_verb.accepted)
        self.assertTrue(bad_verb.reason.startswith("invalid_orders:"))

        # Pause task 1 (occupies the single paused slot); trying to resume BEFORE host RELEASED is blocked!
        o1 = m.propose_task(
            TaskProposalRequest("g-s1", "c1", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "move", point=(15.0, 10.0)),), route_tag="r1")),
            obs0,
        )
        o2 = m.propose_task(
            TaskProposalRequest("g-s2", "c2", (11,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(11, "move", point=(16.0, 10.0)),), route_tag="r2")),
            obs0,
        )
        _confirm(m, o1, tick=0, receipt_id="rk1",
                 obs=_obs(1, own_units=(_unit(10, order_verb="move", order_point=(15.0, 10.0)), k2, tc)))
        _confirm(m, o2, tick=0, receipt_id="rk2",
                 obs=_obs(1, own_units=(_unit(10, order_verb="move", order_point=(15.0, 10.0)),
                                        _unit(11, order_verb="move", order_point=(16.0, 10.0)), tc)))

        pause_eval = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.INTERRUPT_PAUSE,
            interrupt_cause=InterruptCause(f"h:{ctx.task.task_id}", EventKind.HAZARD_DETECTED,
                                           f"ev:{ctx.task.task_id}", ctx.observation.tick, hazardous_route_tag=ctx.task.route_tag),
        ))
        m.step(
            _obs(2, own_units=(_unit(10, order_verb="move", order_point=(15.0, 10.0)),
                               _unit(11, order_verb="move", order_point=(16.0, 10.0)), tc)),
            events=(
                TaskEvent("ep1", "m1", 2, 2, EventKind.HAZARD_DETECTED, f"h:{o1.task.task_id}", (10,), task_id=o1.task.task_id),
                TaskEvent("ep2", "m1", 2, 2, EventKind.HAZARD_DETECTED, f"h:{o2.task.task_id}", (11,), task_id=o2.task.task_id),
            ),
            evaluator=pause_eval,
        )
        # Task 1 paused (takes the 1 slot); Task 2 hit max_paused_tasks_per_seat -> fail-closed ABANDONED!
        self.assertEqual(m.get_task(o1.task.task_id).state, TaskState.PAUSED)
        self.assertEqual(m.get_task(o2.task.task_id).state, TaskState.ABANDONED)
        self.assertEqual(m.get_task(o2.task.task_id).last_reason, "capacity_exceeded:max_paused_tasks_per_seat")

        # Try resuming Task 1 while its old lease is STILL REVOKING (not yet RELEASED by host) -> BLOCKED!
        res_still_rev = m.step(
            _obs(3, own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"), tc),
                 cleared_causes=(f"h:{o1.task.task_id}",)),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.RESUME,
                candidate=PlanCandidate("p1_new", (UnitOrderSpec(10, "move", point=(18.0, 12.0)),),
                                        route_tag="r1_alt", route_safe=True),
                compared_plan_ids=("p1", "p1_new"),
            )),
        )
        self.assertEqual(res_still_rev.order_proposals, ())
        self.assertEqual(m.get_task(o1.task.task_id).state, TaskState.PAUSED)
        self.assertEqual(m.get_task(o1.task.task_id).last_reason, "lease_denied:unit_already_owned")

        # Unit dies while paused + host releases -> resume invalidates cleanly!
        m.step(
            _obs(4, own_units=(_unit(11, order_verb="guard"), tc), cleared_causes=(f"h:{o1.task.task_id}",)),
            receipts=(HostReceipt("rrel1", "m1", 2, 4, o1.lease.lease_id, o1.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="actor_lost"),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.RESUME,
                candidate=PlanCandidate("p1_new", (UnitOrderSpec(10, "move", point=(18.0, 12.0)),),
                                        route_tag="r1_alt", route_safe=True),
                compared_plan_ids=("p1", "p1_new"),
            )),
        )
        self.assertEqual(m.get_task(o1.task.task_id).state, TaskState.INVALIDATED)

        # Clock rollback & explicit recover_clock
        m.step(_obs(2, own_units=(_unit(11), tc)))
        self.assertTrue(m.clock_fault)
        self.assertRaises(ValueError, m.recover_clock, 3)  # cannot recover backwards below last_tick=4!
        m.recover_clock(5)
        self.assertFalse(m.clock_fault)
        self.assertEqual(m.last_tick, 5)

    def test_max_resumes_pause_timeout_queue_lifecycle_request_revoke_and_inflight_serialization(self):
        # 1. max_resumes_per_task enforcement + automatic pause_duration_exceeded recheck
        cfg = TaskConfig(
            max_resumes_per_task=1,
            max_pause_duration_ticks=3,
            require_host_release_ack=False,
            event_debounce_ticks=0,
        )
        seen_pause_reasons: list[str] = []

        def ev_fn(ctx: EvaluationContext) -> EvaluationDecision:
            if ctx.is_resume_attempt:
                seen_pause_reasons.append(ctx.trigger_reason)
                return EvaluationDecision(
                    kind=DecisionKind.RESUME,
                    candidate=PlanCandidate(f"p_res_{ctx.observation.tick}",
                                            (UnitOrderSpec(10, "move", point=(float(12 + ctx.observation.tick), 10.0)),),
                                            route_tag=f"r_{ctx.observation.tick}", route_safe=True),
                    compared_plan_ids=("old", f"p_res_{ctx.observation.tick}"),
                )
            return EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause(f"c:{ctx.observation.tick}", EventKind.HAZARD_DETECTED,
                                               f"e:{ctx.observation.tick}", ctx.observation.tick,
                                               hazardous_route_tag=ctx.task.route_tag),
            )

        m = TaskStateMachine("m-mr", 2, config=cfg, evaluator=_FnEvaluator(ev_fn))
        m.register_goal(Goal("g1", "m-mr", 2, "move", preferred_units=(10,)))
        o0 = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p0", (UnitOrderSpec(10, "move", point=(12.0, 10.0)),), route_tag="r0")),
            _obs(0, match_id="m-mr", own_units=(_unit(10),)),
        )
        # In-flight serialization round-trip before host confirms!
        m = TaskStateMachine.from_json(m.to_json(), evaluator=_FnEvaluator(ev_fn))
        _confirm(m, o0, tick=0, receipt_id="r0",
                 obs=_obs(1, match_id="m-mr", own_units=(_unit(10, order_verb="move", order_point=(12.0, 10.0)),)))
        # Pause #1 at tick 2 -> resume #1 at tick 3 -> confirm at tick 4
        m.step(_obs(2, match_id="m-mr", own_units=(_unit(10, order_verb="move", order_point=(12.0, 10.0)),)),
               events=(TaskEvent("eh1", "m-mr", 2, 2, EventKind.HAZARD_DETECTED, "c:2", (10,)),))
        r_res1 = m.step(_obs(3, match_id="m-mr", own_units=(_unit(10, order_verb="guard"),), cleared_causes=("c:2",)))
        self.assertEqual(m.get_task(o0.task.task_id).resume_count, 1)
        _confirm(m, r_res1.order_proposals[0], tick=3, receipt_id="r1",
                 obs=_obs(4, match_id="m-mr", own_units=(_unit(10, order_verb="move", order_point=(15.0, 10.0)),)))
        # Pause #2 at tick 5; wait 3 ticks with NO event -> auto pause_duration_exceeded trigger at tick 8!
        # Trying to resume a 2nd time hits max_resumes_exceeded!
        m.step(_obs(5, match_id="m-mr", own_units=(_unit(10, order_verb="move", order_point=(15.0, 10.0)),)),
               events=(TaskEvent("eh2", "m-mr", 2, 5, EventKind.HAZARD_DETECTED, "c:5", (10,)),))
        m.step(_obs(8, match_id="m-mr", own_units=(_unit(10, order_verb="guard"),)))
        self.assertIn("pause_duration_exceeded", seen_pause_reasons)
        self.assertEqual(m.get_task(o0.task.task_id).last_reason, "resume_blocked:max_resumes_exceeded")

        # 2. Queue natural completion + explicit cancel + external queue_changed control_lost + request_revoke
        mq = TaskStateMachine("m-q", 2, config=TaskConfig(require_host_release_ack=True))
        mq.register_goal(Goal("gq", "m-q", 2, "eco", lease_kind=LeaseKind.QUEUE, preferred_units=(20,)))
        oq = mq.propose_task(
            TaskProposalRequest("gq", "eco", (20,), LeaseKind.QUEUE,
                                PlanCandidate("tr1", (UnitOrderSpec(20, "train", item="villager"),)),
                                commitment_ticks=20),
            _obs(0, match_id="m-q", own_units=(_unit(20, kind="town_center", is_producer=True, queue=()),)),
        )
        _confirm(mq, oq, tick=0, receipt_id="rq0",
                 obs=_obs(1, match_id="m-q", own_units=(_unit(20, kind="town_center", is_producer=True, queue=("villager",)),)))
        # Natural head completion (queue empties) is consistent (NOT control_lost!)
        mq.step(_obs(2, match_id="m-q", own_units=(_unit(20, kind="town_center", is_producer=True, queue=()),)))
        self.assertEqual(mq.get_task(oq.task.task_id).state, TaskState.EXECUTING)
        # External actor injects unexpected militia into queue -> control_lost!
        mq.step(_obs(3, match_id="m-q", own_units=(_unit(20, kind="town_center", is_producer=True, queue=("militia",)),)))
        self.assertEqual(mq.get_task(oq.task.task_id).state, TaskState.OUT_OF_CONTROL)

        # 3. request_revoke + CANCELLED receipt
        mr = TaskStateMachine("m-rev", 2)
        mr.register_goal(Goal("gr", "m-rev", 2, "raid", preferred_units=(10,)))
        orv = mr.propose_task(
            TaskProposalRequest("gr", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(10, "guard"),))),
            _obs(0, match_id="m-rev", own_units=(_unit(10),)),
        )
        dirs, ylds = mr.request_revoke(orv.lease.lease_id, tick=0, reason="manual_stop")
        self.assertEqual(len(dirs), 1)
        self.assertEqual(dirs[0].directive_kind, "revoke")
        self.assertEqual(len(ylds), 1)
        self.assertEqual(mr.get_task(orv.task.task_id).state, TaskState.ABANDONED)
        mr.step(
            _obs(1, match_id="m-rev", own_units=(_unit(10, order_verb="guard"),)),
            receipts=(
                HostReceipt("rc-can", "m-rev", 2, 0, orv.lease.lease_id, orv.lease.grant_seq, 1,
                            ReceiptStatus.CANCELLED, unit_id=10, reason="revoked"),
                HostReceipt("rc-rel", "m-rev", 2, 0, orv.lease.lease_id, orv.lease.grant_seq, 0,
                            ReceiptStatus.RELEASED, reason="hold"),
            ),
        )
        self.assertEqual(mr.get_task(orv.task.task_id).current_action.status, ActionStatus.CANCELLED)
        self.assertIsNone(mr.owner_of(10))

    def test_stale_lease_receipts_events_and_repeated_request_revoke_isolation(self):
        m = TaskStateMachine("m-iso", 2, config=TaskConfig(event_debounce_ticks=0))
        m.register_goal(Goal("g1", "m-iso", 2, "move", preferred_units=(10,)))
        out = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "move", point=(14.0, 10.0)),), route_tag="r1")),
            _obs(0, match_id="m-iso", own_units=(_unit(10),)),
        )
        old_lease_id = out.lease.lease_id
        old_grant_seq = out.lease.grant_seq
        tid = out.task.task_id
        _confirm(m, out, tick=0, receipt_id="r0",
                 obs=_obs(1, match_id="m-iso", own_units=(_unit(10, order_verb="move", order_point=(14.0, 10.0)),)))

        # Pause at tick 2 -> lease 1 revoking -> released at tick 3
        m.step(
            _obs(2, match_id="m-iso", own_units=(_unit(10, order_verb="move", order_point=(14.0, 10.0)),),
                 active_hazards=("haz:1",)),
            events=(TaskEvent("eh1", "m-iso", 2, 2, EventKind.HAZARD_DETECTED, "haz:1", (10,), task_id=tid),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("haz:1", EventKind.HAZARD_DETECTED, "eh1", 2, hazardous_route_tag="r1"),
            )),
        )
        # Repeating request_revoke while lease 1 is already REVOKING must be a no-op (keep task PAUSED).
        self.assertEqual(m.request_revoke(old_lease_id, tick=2, reason="dup_revoking"), ((), ()))
        self.assertEqual(m.get_task(tid).state, TaskState.PAUSED)

        m.step(
            _obs(3, match_id="m-iso", own_units=(_unit(10, order_verb="guard"),), active_hazards=("haz:1",)),
            receipts=(
                HostReceipt("rc-guard-1", "m-iso", 2, 3, old_lease_id, old_grant_seq, 0,
                            ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard"),
                HostReceipt("rc-rel-1", "m-iso", 2, 3, old_lease_id, old_grant_seq, 0,
                            ReceiptStatus.RELEASED, reason="hold"),
            ),
        )
        self.assertEqual(m.get_lease(old_lease_id).state, LeaseState.RELEASED)
        self.assertIsNone(m.owner_of(10))

        # Resume on fresh lease 2 (grant_seq=4) at tick 4 and confirm move at tick 5
        res_res = m.step(
            _obs(4, match_id="m-iso", own_units=(_unit(10, order_verb="guard"),), cleared_causes=("haz:1",)),
            events=(TaskEvent("ec1", "m-iso", 2, 4, EventKind.HAZARD_CLEARED, "haz:1", (10,), task_id=tid),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.RESUME,
                candidate=PlanCandidate("p2", (UnitOrderSpec(10, "move", point=(18.0, 10.0)),),
                                        route_tag="r2", route_safe=True),
                compared_plan_ids=("p1", "p2", "abandon"),
            )),
        )
        self.assertEqual(len(res_res.order_proposals), 1)
        new_lease_id = m.get_task(tid).active_lease_id
        new_grant_seq = m.get_task(tid).active_lease_grant_seq
        self.assertGreater(new_lease_id, old_lease_id)
        self.assertGreater(new_grant_seq, old_grant_seq)
        _confirm(m, res_res.order_proposals[0], tick=4, receipt_id="r-new",
                 obs=_obs(5, match_id="m-iso", own_units=(_unit(10, order_verb="move", order_point=(18.0, 10.0)),)))
        self.assertEqual(m.get_task(tid).state, TaskState.EXECUTING)

        # Late receipts for closed old lease 1 (REVOKED, ACCEPTED, REJECTED, CANCELLED, UNKNOWN, RELEASED)
        # MUST all be rejected without touching resumed task or active lease 2!
        eval_probe = _FnEvaluator(lambda ctx: EvaluationDecision(kind=DecisionKind.CONTINUE))
        res_late = m.step(
            _obs(6, match_id="m-iso", own_units=(_unit(10, order_verb="move", order_point=(18.0, 10.0)),)),
            receipts=(
                HostReceipt("late-rev", "m-iso", 2, 3, old_lease_id, old_grant_seq, 0,
                            ReceiptStatus.REVOKED, reason="revoked"),
                HostReceipt("late-acc", "m-iso", 2, 3, old_lease_id, old_grant_seq, 1,
                            ReceiptStatus.ACCEPTED, unit_id=10, order_verb="move"),
                HostReceipt("late-rej", "m-iso", 2, 3, old_lease_id, old_grant_seq, 1,
                            ReceiptStatus.REJECTED, unit_id=10, order_verb="move", reason="late"),
                HostReceipt("late-can", "m-iso", 2, 3, old_lease_id, old_grant_seq, 1,
                            ReceiptStatus.CANCELLED, unit_id=10, order_verb="move", reason="revoked"),
                HostReceipt("late-unk", "m-iso", 2, 3, old_lease_id, old_grant_seq, 1,
                            ReceiptStatus.UNKNOWN, unit_id=10, order_verb="move", reason="timeout"),
                HostReceipt("late-rel", "m-iso", 2, 3, old_lease_id, old_grant_seq, 0,
                            ReceiptStatus.RELEASED, reason="hold"),
            ),
            events=(
                TaskEvent("ev-old-ext", "m-iso", 2, 3, EventKind.EXTERNAL_REVOKE, "ext:1", (10,), task_id=tid),
                TaskEvent("ev-old-pay", "m-iso", 2, 6, EventKind.CONTROL_LOST, "cl:1", (10,), task_id=tid,
                          payload={"lease_id": old_lease_id, "lease_grant_seq": old_grant_seq}),
            ),
            evaluator=eval_probe,
        )
        self.assertEqual(len(res_late.rejected_receipts), 6)
        self.assertTrue(all(reason == "stale_closed_lease" for _, reason in res_late.rejected_receipts))
        self.assertEqual(res_late.dropped_events, (("ev-old-ext", "stale_lease_event"),
                                                   ("ev-old-pay", "stale_lease_event")))
        self.assertEqual(eval_probe.calls, [])
        self.assertEqual(res_late.base_yields, ())
        self.assertEqual(res_late.lease_directives, ())
        self.assertEqual(m.get_task(tid).state, TaskState.EXECUTING)
        self.assertEqual(m.get_task(tid).current_action.status, ActionStatus.CONFIRMED)
        self.assertEqual(m.get_lease(new_lease_id).state, LeaseState.ACTIVE)
        self.assertEqual(m.owner_of(10).lease_id, new_lease_id)

        # Repeated request_revoke on released old lease 1, wrong grant_seq on lease 2, or outdated tick on lease 2
        # must all be no-ops and NEVER abandon resumed task or revoke lease 2!
        self.assertEqual(m.request_revoke(old_lease_id, tick=6, reason="repeat_old"), ((), ()))
        self.assertEqual(m.request_revoke(old_lease_id, tick=6, grant_seq=old_grant_seq, reason="repeat_old"), ((), ()))
        self.assertEqual(m.request_revoke(new_lease_id, tick=6, grant_seq=old_grant_seq, reason="wrong_gen"), ((), ()))
        self.assertEqual(m.request_revoke(new_lease_id, tick=2, reason="outdated_tick"), ((), ()))
        self.assertEqual(m.get_task(tid).state, TaskState.EXECUTING)
        self.assertEqual(m.get_lease(new_lease_id).state, LeaseState.ACTIVE)
        self.assertEqual(m.owner_of(10).lease_id, new_lease_id)

        # Snapshot round-trip after pause/resume + filtered stale events/receipts must pass all invariants!
        restored = TaskStateMachine.from_json(m.to_json())
        self.assertEqual(restored.state_digest(), m.state_digest())

    def test_two_unit_competing_resume_and_base_yield_ownership_partition(self):
        # Exact Issue 2: 2-unit task pauses & releases; rival legitimately acquires unit 11; unit 10 disappears.
        # Original task resume fails with unit_invalid:10 -> INVALIDATED, but BaseYield MUST NOT yield unit 11!
        m = TaskStateMachine("m-own", 2, config=TaskConfig(event_debounce_ticks=0))
        m.register_goal(Goal("g1", "m-own", 2, "squad_raid", preferred_units=(10, 11)))
        m.register_goal(Goal("g2", "m-own", 2, "rival_escort", preferred_units=(11,)))
        obs0 = _obs(0, match_id="m-own", own_units=(_unit(10), _unit(11)))
        out1 = m.propose_task(
            TaskProposalRequest("g1", "orig", (10, 11), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "move", point=(14.0, 10.0)),
                                                     UnitOrderSpec(11, "move", point=(14.0, 11.0))), route_tag="r1")),
            obs0,
        )
        _confirm(m, out1, tick=0, receipt_id="r1",
                 obs=_obs(1, match_id="m-own", own_units=(
                     _unit(10, order_verb="move", order_point=(14.0, 10.0)),
                     _unit(11, order_verb="move", order_point=(14.0, 11.0)),
                 )))

        # Pause T1 -> lease 1 REVOKING -> BaseYield has unit_ids=(), pending=(10,11), ownership_settled=False!
        res_p = m.step(
            _obs(2, match_id="m-own", own_units=(
                _unit(10, order_verb="move", order_point=(14.0, 10.0)),
                _unit(11, order_verb="move", order_point=(14.0, 11.0)),
            ), active_hazards=("haz:1",)),
            events=(TaskEvent("eh", "m-own", 2, 2, EventKind.HAZARD_DETECTED, "haz:1", (10, 11), task_id=out1.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("haz:1", EventKind.HAZARD_DETECTED, "eh", 2, hazardous_route_tag="r1"),
            )),
        )
        self.assertEqual(len(res_p.base_yields), 1)
        self.assertEqual(res_p.base_yields[0].unit_ids, ())
        self.assertEqual(res_p.base_yields[0].pending_handover_unit_ids, (10, 11))
        self.assertFalse(res_p.base_yields[0].ownership_settled)

        # Host releases lease 1 -> BaseYield has unit_ids=(10,11), ownership_settled=True!
        res_rel = m.step(
            _obs(3, match_id="m-own", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard")),
                 active_hazards=("haz:1",)),
            receipts=(HostReceipt("rrel", "m-own", 2, 3, out1.lease.lease_id, out1.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="hold"),),
        )
        self.assertEqual(res_rel.base_yields[0].unit_ids, (10, 11))
        self.assertTrue(res_rel.base_yields[0].ownership_settled)

        # Competing task T2 legitimately acquires unit 11!
        out2 = m.propose_task(
            TaskProposalRequest("g2", "rival", (11,), LeaseKind.SQUAD,
                                PlanCandidate("pr", (UnitOrderSpec(11, "move", point=(20.0, 11.0)),))),
            _obs(3, match_id="m-own", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))),
        )
        self.assertTrue(out2.accepted)
        _confirm(m, out2, tick=3, receipt_id="r2",
                 obs=_obs(4, match_id="m-own", own_units=(
                     _unit(10, order_verb="guard"),
                     _unit(11, order_verb="move", order_point=(20.0, 11.0)),
                 )))

        # Unit 10 disappears; hazard clears; T1 attempts resume -> rejected & INVALIDATED!
        res_inv = m.step(
            _obs(5, match_id="m-own", own_units=(_unit(11, order_verb="move", order_point=(20.0, 11.0)),),
                 cleared_causes=("haz:1",)),
            events=(TaskEvent("ec", "m-own", 2, 5, EventKind.HAZARD_CLEARED, "haz:1", (10, 11), task_id=out1.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: (
                EvaluationDecision(
                    kind=DecisionKind.RESUME,
                    candidate=PlanCandidate("p1_res", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard")),
                                            route_tag="r_new", route_safe=True),
                    compared_plan_ids=("p1", "p1_res"),
                )
                if ctx.is_resume_attempt
                else EvaluationDecision(kind=DecisionKind.CONTINUE)
            )),
        )
        self.assertEqual(m.get_task(out1.task.task_id).state, TaskState.INVALIDATED)
        self.assertEqual(m.get_task(out1.task.task_id).last_reason, "unit_invalid:10")
        self.assertEqual(len(res_inv.base_yields), 1)
        by = res_inv.base_yields[0]
        self.assertEqual(by.unit_ids, ())
        self.assertEqual(by.pending_handover_unit_ids, ())
        self.assertEqual(by.contended_unit_ids, (11,))
        self.assertEqual(by.invalid_unit_ids, (10,))
        self.assertFalse(by.ownership_settled)
        # Rival T2 MUST retain exclusive ownership of unit 11 (zero double control!)
        self.assertEqual(m.owner_of(11).lease_id, out2.lease.lease_id)
        self.assertEqual(m.get_task(out2.task.task_id).state, TaskState.EXECUTING)

        # Also check 3-unit case (10 dead, 11 rival-owned, 12 alive & free) + candidate=None yield partition!
        m.register_goal(Goal("g3", "m-own", 2, "three", preferred_units=(10, 11, 12)))
        out_none = m.propose_task(
            TaskProposalRequest("g3", "c3", (10, 11, 12), LeaseKind.SQUAD, candidate=None),
            _obs(5, match_id="m-own", own_units=(
                _unit(11, order_verb="move", order_point=(20.0, 11.0)),
                _unit(12, order_verb="idle"),
            )),
        )
        self.assertIsNotNone(out_none.base_yield)
        self.assertEqual(out_none.base_yield.unit_ids, (12,))
        self.assertEqual(out_none.base_yield.contended_unit_ids, (11,))
        self.assertEqual(out_none.base_yield.invalid_unit_ids, (10,))
        self.assertEqual(out_none.base_yield.pending_handover_unit_ids, ())
        self.assertFalse(out_none.base_yield.ownership_settled)

        # Reverse ID order symmetry: rival owns lower ID (10), higher ID (11) disappears!
        m2 = TaskStateMachine("m-sym", 2, config=TaskConfig(require_host_release_ack=False, event_debounce_ticks=0))
        m2.register_goal(Goal("ga", "m-sym", 2, "orig", preferred_units=(10, 11)))
        m2.register_goal(Goal("gb", "m-sym", 2, "rival", preferred_units=(10,)))
        oa = m2.propose_task(
            TaskProposalRequest("ga", "orig", (10, 11), LeaseKind.SQUAD,
                                PlanCandidate("pa", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard")), route_tag="ra")),
            _obs(0, match_id="m-sym", own_units=(_unit(10), _unit(11))),
        )
        _confirm(m2, oa, tick=0, receipt_id="ra0",
                 obs=_obs(1, match_id="m-sym", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))
        m2.step(
            _obs(2, match_id="m-sym", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard")),
                 active_hazards=("h",)),
            events=(TaskEvent("eh", "m-sym", 2, 2, EventKind.HAZARD_DETECTED, "h", (10, 11)),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("h", EventKind.HAZARD_DETECTED, "eh", 2, hazardous_route_tag="ra"),
            )),
        )
        ob = m2.propose_task(
            TaskProposalRequest("gb", "rival", (10,), LeaseKind.SQUAD,
                                PlanCandidate("pb", (UnitOrderSpec(10, "guard"),))),
            _obs(2, match_id="m-sym", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))),
        )
        self.assertTrue(ob.accepted)
        _confirm(m2, ob, tick=2, receipt_id="rb0",
                 obs=_obs(3, match_id="m-sym", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))
        res_sym = m2.step(
            _obs(4, match_id="m-sym", own_units=(_unit(10, order_verb="guard"),), cleared_causes=("h",)),
            events=(TaskEvent("ec", "m-sym", 2, 4, EventKind.HAZARD_CLEARED, "h", (10, 11)),),
            evaluator=_FnEvaluator(lambda ctx: (
                EvaluationDecision(
                    kind=DecisionKind.RESUME,
                    candidate=PlanCandidate("pa2", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard")),
                                            route_tag="rb", route_safe=True),
                    compared_plan_ids=("pa", "pa2"),
                )
                if ctx.is_resume_attempt
                else EvaluationDecision(kind=DecisionKind.CONTINUE)
            )),
        )
        self.assertEqual(m2.get_task(oa.task.task_id).state, TaskState.INVALIDATED)
        self.assertEqual(res_sym.base_yields[0].unit_ids, ())
        self.assertEqual(res_sym.base_yields[0].contended_unit_ids, (10,))
        self.assertEqual(res_sym.base_yields[0].invalid_unit_ids, (11,))
        self.assertFalse(res_sym.base_yields[0].ownership_settled)
        self.assertEqual(m2.owner_of(10).lease_id, ob.lease.lease_id)

        # Partial unit loss while active lease is revoking -> pending vs invalid separated, then released!
        m3 = TaskStateMachine("m-part", 2)
        m3.register_goal(Goal("gp", "m-part", 2, "sq", preferred_units=(10, 11)))
        op = m3.propose_task(
            TaskProposalRequest("gp", "c", (10, 11), LeaseKind.SQUAD,
                                PlanCandidate("pp", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard")))),
            _obs(0, match_id="m-part", own_units=(_unit(10), _unit(11))),
        )
        _confirm(m3, op, tick=0, receipt_id="rp0",
                 obs=_obs(1, match_id="m-part", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))
        res_loss = m3.step(_obs(2, match_id="m-part", own_units=(_unit(11, order_verb="guard"),)))
        self.assertEqual(res_loss.base_yields[0].unit_ids, ())
        self.assertEqual(res_loss.base_yields[0].pending_handover_unit_ids, (11,))
        self.assertEqual(res_loss.base_yields[0].invalid_unit_ids, (10,))
        self.assertFalse(res_loss.base_yields[0].ownership_settled)
        res_loss_rel = m3.step(
            _obs(3, match_id="m-part", own_units=(_unit(11, order_verb="guard"),)),
            receipts=(HostReceipt("rp-rel", "m-part", 2, 3, op.lease.lease_id, op.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="hold"),),
        )
        self.assertEqual(res_loss_rel.base_yields[0].unit_ids, (11,))
        self.assertEqual(res_loss_rel.base_yields[0].invalid_unit_ids, (10,))
        self.assertTrue(res_loss_rel.base_yields[0].ownership_settled)

        # Paused task abandoned while rival holds unit 11 -> yields ONLY free alive unit 10, never unit 11!
        m4 = TaskStateMachine("m-ab", 2, config=TaskConfig(require_host_release_ack=False, event_debounce_ticks=0))
        m4.register_goal(Goal("g-ab1", "m-ab", 2, "orig", preferred_units=(10, 11)))
        m4.register_goal(Goal("g-ab2", "m-ab", 2, "rival", preferred_units=(11,)))
        o_ab1 = m4.propose_task(
            TaskProposalRequest("g-ab1", "orig", (10, 11), LeaseKind.SQUAD,
                                PlanCandidate("pab", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard")), route_tag="rab")),
            _obs(0, match_id="m-ab", own_units=(_unit(10), _unit(11))),
        )
        _confirm(m4, o_ab1, tick=0, receipt_id="rab0",
                 obs=_obs(1, match_id="m-ab", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))
        m4.step(
            _obs(2, match_id="m-ab", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard")),
                 active_hazards=("h",)),
            events=(TaskEvent("eh-ab", "m-ab", 2, 2, EventKind.HAZARD_DETECTED, "h", (10, 11)),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("h", EventKind.HAZARD_DETECTED, "eh-ab", 2, hazardous_route_tag="rab"),
            )),
        )
        o_ab2 = m4.propose_task(
            TaskProposalRequest("g-ab2", "rival", (11,), LeaseKind.SQUAD,
                                PlanCandidate("pab2", (UnitOrderSpec(11, "guard"),))),
            _obs(2, match_id="m-ab", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))),
        )
        self.assertTrue(o_ab2.accepted)
        _confirm(m4, o_ab2, tick=2, receipt_id="rab2",
                 obs=_obs(3, match_id="m-ab", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))
        res_ab = m4.step(
            _obs(4, match_id="m-ab", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard")),
                 active_hazards=("h",)),
            events=(TaskEvent("chk-ab", "m-ab", 2, 4, EventKind.RESUME_CHECK, "h", (10, 11), task_id=o_ab1.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: (
                EvaluationDecision(kind=DecisionKind.ABANDON, reason="give_up")
                if ctx.is_resume_attempt
                else EvaluationDecision(kind=DecisionKind.CONTINUE)
            )),
        )
        self.assertEqual(m4.get_task(o_ab1.task.task_id).state, TaskState.ABANDONED)
        self.assertEqual(res_ab.base_yields[0].unit_ids, (10,))
        self.assertEqual(res_ab.base_yields[0].contended_unit_ids, (11,))
        self.assertFalse(res_ab.base_yields[0].ownership_settled)
        self.assertEqual(m4.owner_of(11).lease_id, o_ab2.lease.lease_id)

    def test_receipt_time_window_verb_action_correlation_and_legacy_rejection(self):
        # Exact Issue 3: tick 5 proposes guard; tick 4 receipt with verb=move MUST be rejected, never confirmed!
        m = TaskStateMachine("m-rc", 2, config=TaskConfig(receipt_timeout_ticks=3))
        m.register_goal(Goal("g1", "m-rc", 2, "hold", preferred_units=(10,)))
        m.register_goal(Goal("g-rival", "m-rc", 2, "steal", preferred_units=(10,)))
        out = m.propose_task(
            TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p-guard", (UnitOrderSpec(10, "guard"),)), commitment_ticks=2),
            _obs(5, match_id="m-rc", own_units=(_unit(10), _unit(11))),
        )
        self.assertEqual(out.order_proposal.execution_stage, "reference_proposal_only")
        self.assertTrue(out.order_proposal.requires_host_receipt)
        lid, gseq, act_id = out.lease.lease_id, out.lease.grant_seq, out.order_proposal.action_id

        res_bad = m.step(
            _obs(5, match_id="m-rc", own_units=(_unit(10), _unit(11))),
            receipts=(
                HostReceipt("r-t4-move", "m-rc", 2, 4, lid, gseq, 1, ReceiptStatus.ACCEPTED,
                            unit_id=10, order_verb="move"),
                HostReceipt("r-t5-move", "m-rc", 2, 5, lid, gseq, 1, ReceiptStatus.ACCEPTED,
                            unit_id=10, order_verb="move"),
                HostReceipt("r-bad-act", "m-rc", 2, 5, lid, gseq, 1, ReceiptStatus.ACCEPTED,
                            unit_id=10, order_verb="guard", action_id="act-999"),
                HostReceipt("r-no-unit", "m-rc", 2, 5, lid, gseq, 1, ReceiptStatus.ACCEPTED,
                            unit_id=None, order_verb="guard"),
                HostReceipt("r-wrong-unit", "m-rc", 2, 5, lid, gseq, 1, ReceiptStatus.ACCEPTED,
                            unit_id=11, order_verb="guard"),
                HostReceipt("r-legacy", "m-rc", 2, 5, lid, gseq, 1, ReceiptStatus.ACCEPTED,
                            unit_id=10, order_verb=""),
            ),
        )
        self.assertEqual(res_bad.rejected_receipts, (
            ("r-t4-move", "receipt_tick_before_lease_grant"),
            ("r-t5-move", "receipt_order_verb_mismatch"),
            ("r-bad-act", "receipt_action_mismatch"),
            ("r-no-unit", "receipt_missing_unit_id"),
            ("r-wrong-unit", "receipt_unit_not_in_lease"),
            ("r-legacy", "unproven_receipt_missing_verb"),
        ))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.PROPOSED)
        self.assertEqual(m.get_task(out.task.task_id).current_action.status, ActionStatus.PROPOSED)
        # No preemption allowed while awaiting valid receipt!
        rival = m.propose_task(
            TaskProposalRequest("g-rival", "rival", (10,), LeaseKind.SQUAD,
                                PlanCandidate("pr", (UnitOrderSpec(10, "guard"),))),
            _obs(5, match_id="m-rc", own_units=(_unit(10), _unit(11))),
        )
        self.assertFalse(rival.accepted)
        self.assertEqual(rival.reason, "lease_denied:unit_already_owned")

        # Legitimate delayed valid receipt (tick=5 delivered at obs.tick=6 with matching verb & action_id) confirms!
        res_ok = m.step(
            _obs(6, match_id="m-rc", own_units=(_unit(10, order_verb="guard"), _unit(11))),
            receipts=(HostReceipt("r-good-delayed", "m-rc", 2, 5, lid, gseq, 1, ReceiptStatus.ACCEPTED,
                                  unit_id=10, order_verb="guard", action_id=act_id),),
        )
        self.assertEqual(res_ok.rejected_receipts, ())
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(m.get_task(out.task.task_id).current_action.status, ActionStatus.CONFIRMED)
        self.assertEqual(m.get_task(out.task.task_id).current_action.confirmed_tick, 5)

        # On ADJUST at tick 7 (command_seq=2, move), receipt from tick 6 (< in_flight_sent_tick=7) is rejected!
        res_adj = m.step(
            _obs(7, match_id="m-rc", own_units=(_unit(10, order_verb="guard"), _unit(11))),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.ADJUST,
                candidate=PlanCandidate("p-move", (UnitOrderSpec(10, "move", point=(15.0, 10.0)),)),
            )),
        )
        self.assertEqual(len(res_adj.order_proposals), 1)
        res_adj_bad = m.step(
            _obs(7, match_id="m-rc", own_units=(_unit(10, order_verb="guard"), _unit(11))),
            receipts=(
                HostReceipt("r-pre-send", "m-rc", 2, 6, lid, gseq, 2, ReceiptStatus.ACCEPTED,
                            unit_id=10, order_verb="move"),
                HostReceipt("r-wrong-verb2", "m-rc", 2, 7, lid, gseq, 2, ReceiptStatus.ACCEPTED,
                            unit_id=10, order_verb="guard"),
            ),
        )
        self.assertEqual(res_adj_bad.rejected_receipts, (
            ("r-pre-send", "receipt_tick_before_command_sent"),
            ("r-wrong-verb2", "receipt_order_verb_mismatch"),
        ))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.ADJUSTING)
        self.assertEqual(m.get_task(out.task.task_id).current_action.status, ActionStatus.PROPOSED)

        # If no valid receipt arrives within receipt_timeout_ticks (7 + 3 = 10), fails closed to UNKNOWN_HOLD (no preemption)!
        m.step(_obs(10, match_id="m-rc", own_units=(_unit(10, order_verb="guard"), _unit(11))))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.OUT_OF_CONTROL)
        self.assertEqual(m.get_task(out.task.task_id).current_action.status, ActionStatus.UNKNOWN)
        self.assertEqual(m.get_lease(lid).state, LeaseState.UNKNOWN_HOLD)
        rival2 = m.propose_task(
            TaskProposalRequest("g-rival", "rival", (10,), LeaseKind.SQUAD,
                                PlanCandidate("pr2", (UnitOrderSpec(10, "guard"),))),
            _obs(10, match_id="m-rc", own_units=(_unit(10, order_verb="guard"), _unit(11))),
        )
        self.assertFalse(rival2.accepted)
        self.assertEqual(rival2.reason, "lease_denied:unknown_hold")

        # Multi-unit out-of-order delayed receipts confirm only once ALL units are proven!
        m_sq = TaskStateMachine("m-sq", 2, config=TaskConfig(receipt_timeout_ticks=3))
        m_sq.register_goal(Goal("gsq", "m-sq", 2, "squad", preferred_units=(10, 11)))
        osq = m_sq.propose_task(
            TaskProposalRequest("gsq", "c", (10, 11), LeaseKind.SQUAD,
                                PlanCandidate("psq", (UnitOrderSpec(10, "guard"),
                                                      UnitOrderSpec(11, "move", point=(14.0, 10.0))))),
            _obs(5, match_id="m-sq", own_units=(_unit(10), _unit(11))),
        )
        # Unit 11 arrives first at tick 5; task must remain PROPOSED until unit 10 arrives!
        r_part1 = m_sq.step(
            _obs(5, match_id="m-sq", own_units=(_unit(10), _unit(11, order_verb="move", order_point=(14.0, 10.0)))),
            receipts=(HostReceipt("rsq-11", "m-sq", 2, 5, osq.lease.lease_id, osq.lease.grant_seq, 1,
                                  ReceiptStatus.ACCEPTED, unit_id=11, order_verb="move"),),
        )
        self.assertEqual(r_part1.rejected_receipts, ())
        self.assertEqual(m_sq.get_task(osq.task.task_id).state, TaskState.PROPOSED)
        # Unit 10 arrives 1 tick delayed at tick 6 with explicit matching action_id -> now EXECUTING!
        r_part2 = m_sq.step(
            _obs(6, match_id="m-sq", own_units=(_unit(10, order_verb="guard"),
                                                _unit(11, order_verb="move", order_point=(14.0, 10.0)))),
            receipts=(HostReceipt("rsq-10", "m-sq", 2, 5, osq.lease.lease_id, osq.lease.grant_seq, 1,
                                  ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard",
                                  action_id=osq.order_proposal.action_id),),
        )
        self.assertEqual(r_part2.rejected_receipts, ())
        self.assertEqual(m_sq.get_task(osq.task.task_id).state, TaskState.EXECUTING)
        self.assertEqual(m_sq.get_task(osq.task.task_id).current_action.status, ActionStatus.CONFIRMED)

    def test_snapshot_semantic_validation_rejects_rehashed_invalid_and_cross_seat_snapshots(self):
        # Build a valid seat-2 machine with two active tasks A & B and a legal seat-6 machine in same match!
        m2 = TaskStateMachine("m-snap", 2, config=TaskConfig(event_debounce_ticks=0))
        m2.register_goal(Goal("ga", "m-snap", 2, "raid_a", preferred_units=(10,)))
        m2.register_goal(Goal("gb", "m-snap", 2, "raid_b", preferred_units=(11,)))
        oa = m2.propose_task(
            TaskProposalRequest("ga", "ca", (10,), LeaseKind.SQUAD,
                                PlanCandidate("pa", (UnitOrderSpec(10, "guard"),)), deadline_ticks=10),
            _obs(0, match_id="m-snap", seat=2, own_units=(_unit(10), _unit(11))),
        )
        ob = m2.propose_task(
            TaskProposalRequest("gb", "cb", (11,), LeaseKind.SQUAD,
                                PlanCandidate("pb", (UnitOrderSpec(11, "guard"),)), deadline_ticks=30),
            _obs(0, match_id="m-snap", seat=2, own_units=(_unit(10), _unit(11))),
        )
        _confirm(m2, oa, tick=0, receipt_id="ra",
                 obs=_obs(1, match_id="m-snap", seat=2, own_units=(_unit(10, order_verb="guard"), _unit(11))))
        _confirm(m2, ob, tick=0, receipt_id="rb",
                 obs=_obs(1, match_id="m-snap", seat=2,
                          own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))

        m6 = TaskStateMachine("m-snap", 6, config=TaskConfig(event_debounce_ticks=0))
        m6.register_goal(Goal("g6", "m-snap", 6, "ally_task", preferred_units=(30,)))
        o6 = m6.propose_task(
            TaskProposalRequest("g6", "c6", (30,), LeaseKind.SQUAD,
                                PlanCandidate("p6", (UnitOrderSpec(30, "guard"),))),
            _obs(0, match_id="m-snap", seat=6, own_units=(_unit(30),)),
        )
        _confirm(m6, o6, tick=0, receipt_id="r6",
                 obs=_obs(1, match_id="m-snap", seat=6, own_units=(_unit(30, order_verb="guard"),)))

        valid_snap = m2.to_dict()
        seat6_snap = m6.to_dict()
        restored = TaskStateMachine.from_dict(valid_snap)
        self.assertEqual(restored.state_digest(), m2.state_digest())

        def rehash(doc: dict) -> dict:
            doc["sha256"] = tm.canonical_digest(doc["body"])
            return doc

        # Negative 1: Task A references Task B's lease (recomputed SHA) -> rejected BEFORE any step/directive!
        bad_xref = copy.deepcopy(valid_snap)
        bad_xref["body"]["tasks"][0]["active_lease_id"] = ob.lease.lease_id
        bad_xref["body"]["tasks"][0]["active_lease_grant_seq"] = ob.lease.grant_seq
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_xref))

        # Negative 2: Swapped leases between Task A and Task B (recomputed SHA) -> rejected by reverse link!
        bad_swap = copy.deepcopy(valid_snap)
        bad_swap["body"]["tasks"][0]["active_lease_id"] = ob.lease.lease_id
        bad_swap["body"]["tasks"][0]["active_lease_grant_seq"] = ob.lease.grant_seq
        bad_swap["body"]["tasks"][1]["active_lease_id"] = oa.lease.lease_id
        bad_swap["body"]["tasks"][1]["active_lease_grant_seq"] = oa.lease.grant_seq
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_swap))

        # Negative 3: Another legal seat's TransitionRecord spliced into seat 2 snapshot (recomputed SHA) -> rejected!
        bad_cross_tr = copy.deepcopy(valid_snap)
        foreign_tr = copy.deepcopy(seat6_snap["body"]["transitions"][-1])
        foreign_tr["seq"] = bad_cross_tr["body"]["transition_seq"] + 1
        bad_cross_tr["body"]["transitions"].append(foreign_tr)
        bad_cross_tr["body"]["transition_seq"] += 1
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_cross_tr))

        # Negative 4: Another legal seat's AuthorityRecord spliced into seat 2 snapshot (recomputed SHA) -> rejected!
        bad_cross_auth = copy.deepcopy(valid_snap)
        foreign_auth = copy.deepcopy(seat6_snap["body"]["authority_journal"][-1])
        foreign_auth["seq"] = bad_cross_auth["body"]["authority_seq"] + 1
        bad_cross_auth["body"]["authority_journal"].append(foreign_auth)
        bad_cross_auth["body"]["authority_seq"] += 1
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_cross_auth))

        # Negative 5: Unknown state in transition / task / authority (recomputed SHA) -> rejected!
        bad_state_tr = copy.deepcopy(valid_snap)
        bad_state_tr["body"]["transitions"][-1]["to_state"] = "unknown_state"
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_state_tr))

        bad_state_task = copy.deepcopy(valid_snap)
        bad_state_task["body"]["tasks"][0]["state"] = "unknown_state"
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_state_task))

        bad_action_auth = copy.deepcopy(valid_snap)
        bad_action_auth["body"]["authority_journal"][0]["action"] = "hijack"
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_action_auth))

        # Negative 6: EXECUTING task with active_lease_id=None, or PAUSED task holding ACTIVE lease -> rejected!
        bad_no_lease = copy.deepcopy(valid_snap)
        bad_no_lease["body"]["tasks"][0]["active_lease_id"] = None
        bad_no_lease["body"]["tasks"][0]["active_lease_grant_seq"] = None
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_no_lease))

        bad_paused_active = copy.deepcopy(valid_snap)
        bad_paused_active["body"]["tasks"][0]["state"] = "paused"
        bad_paused_active["body"]["tasks"][0]["paused_tick"] = 1
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_paused_active))

        # Negative 7: Temporal and event-correlation violations (recomputed SHA) -> rejected!
        bad_future_tick = copy.deepcopy(valid_snap)
        bad_future_tick["body"]["tasks"][0]["updated_tick"] = 99
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_future_tick))

        bad_nonmono_tr = copy.deepcopy(valid_snap)
        bad_nonmono_tr["body"]["transitions"][-1]["tick"] = 0
        bad_nonmono_tr["body"]["transitions"][-2]["tick"] = 1
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_nonmono_tr))

        bad_ev_ref = copy.deepcopy(valid_snap)
        bad_ev_ref["body"]["transitions"][-1]["event_ids"] = ["forged-ev-999"]
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_ev_ref))

        # Negative 8: Forged lease grant_seq regression & missing body key -> rejected!
        bad_grant_seq = copy.deepcopy(valid_snap)
        bad_grant_seq["body"]["leases"][1]["grant_seq"] = bad_grant_seq["body"]["leases"][0]["grant_seq"]
        bad_grant_seq["body"]["tasks"][1]["active_lease_grant_seq"] = bad_grant_seq["body"]["leases"][0]["grant_seq"]
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_grant_seq))

        bad_keys = copy.deepcopy(valid_snap)
        del bad_keys["body"]["transitions"]
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_keys))

        # Edge-case legitimate snapshots round-trip cleanly: rollback, recover_clock, new_match, candidate=None
        m_rb = TaskStateMachine("m-edge", 2)
        m_rb.register_goal(Goal("ge", "m-edge", 2, "raid", preferred_units=(10,)))
        m_rb.propose_task(TaskProposalRequest("ge", "c", (10,), LeaseKind.SQUAD, candidate=None),
                          _obs(0, match_id="m-edge", own_units=(_unit(10),)))
        self.assertEqual(TaskStateMachine.from_json(m_rb.to_json()).state_digest(), m_rb.state_digest())
        oe = m_rb.propose_task(
            TaskProposalRequest("ge", "c", (10,), LeaseKind.SQUAD, PlanCandidate("p", (UnitOrderSpec(10, "guard"),))),
            _obs(4, match_id="m-edge", own_units=(_unit(10),)),
        )
        m_rb.step(_obs(2, match_id="m-edge", own_units=(_unit(10),)))  # rollback while in-flight
        self.assertEqual(TaskStateMachine.from_json(m_rb.to_json()).state_digest(), m_rb.state_digest())
        m_rb.recover_clock(5)
        self.assertEqual(TaskStateMachine.from_json(m_rb.to_json()).state_digest(), m_rb.state_digest())
        m_rb.reset_for_new_match("m-edge-2")
        self.assertEqual(TaskStateMachine.from_json(m_rb.to_json()).state_digest(), m_rb.state_digest())
        self.assertIsNotNone(oe.lease)

    def test_same_tick_release_and_grant_base_yield_mutual_exclusion(self):
        # P2-1A (same-task same-tick release + resume vs positive control one tick later)
        def run_same_task(clear_same_tick: bool):
            m = TaskStateMachine("m-st", 2, config=TaskConfig(event_debounce_ticks=0))
            m.register_goal(Goal("g1", "m-st", 2, "move", preferred_units=(10,)))
            out = m.propose_task(
                TaskProposalRequest(
                    "g1", "c1", (10,), LeaseKind.SQUAD,
                    PlanCandidate("p1", (UnitOrderSpec(10, "move", point=(14.0, 10.0)),), route_tag="r1"),
                ),
                _obs(0, match_id="m-st", own_units=(_unit(10),)),
            )
            tid = out.task.task_id
            old_lid = out.lease.lease_id
            old_gseq = out.lease.grant_seq
            # Tick 1: confirm + pause immediately on hazard
            res1 = m.step(
                _obs(1, match_id="m-st", own_units=(_unit(10, order_verb="move", order_point=(14.0, 10.0)),),
                     active_hazards=("haz:1",)),
                receipts=(HostReceipt("rc-acc1", "m-st", 2, 0, old_lid, old_gseq, 1,
                                      ReceiptStatus.ACCEPTED, unit_id=10, order_verb="move"),),
                events=(TaskEvent("eh1", "m-st", 2, 1, EventKind.HAZARD_DETECTED, "haz:1", (10,), task_id=tid),),
                evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                    kind=DecisionKind.INTERRUPT_PAUSE,
                    interrupt_cause=InterruptCause("haz:1", EventKind.HAZARD_DETECTED, "eh1", 1,
                                                   hazardous_route_tag="r1"),
                )),
            )
            self.assertEqual(m.get_task(tid).state, TaskState.PAUSED)
            self.assertEqual(res1.base_yields[0].unit_ids, ())
            self.assertEqual(res1.base_yields[0].pending_handover_unit_ids, (10,))
            self.assertFalse(res1.base_yields[0].ownership_settled)

            resume_eval = _FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.RESUME,
                candidate=PlanCandidate("p2", (UnitOrderSpec(10, "move", point=(20.0, 10.0)),),
                                        route_tag="r2", route_safe=True),
                compared_plan_ids=("p1", "p2"),
            ))
            # Tick 2: host releases old lease 1; clear cause either same tick (tick 2) or next tick (tick 3)
            res2 = m.step(
                _obs(2, match_id="m-st", own_units=(_unit(10, order_verb="guard"),),
                     active_hazards=() if clear_same_tick else ("haz:1",),
                     cleared_causes=("haz:1",) if clear_same_tick else ()),
                receipts=(
                    HostReceipt("rc-rev1", "m-st", 2, 2, old_lid, old_gseq, 0, ReceiptStatus.REVOKED, reason="revoked"),
                    HostReceipt("rc-g1", "m-st", 2, 2, old_lid, old_gseq, 0,
                                ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard"),
                    HostReceipt("rc-rel1", "m-st", 2, 2, old_lid, old_gseq, 0, ReceiptStatus.RELEASED, reason="hold"),
                ),
                events=(
                    (TaskEvent("ec1", "m-st", 2, 2, EventKind.HAZARD_CLEARED, "haz:1", (10,), task_id=tid),)
                    if clear_same_tick else ()
                ),
                evaluator=resume_eval if clear_same_tick else None,
            )
            res3 = None
            if not clear_same_tick:
                res3 = m.step(
                    _obs(3, match_id="m-st", own_units=(_unit(10, order_verb="guard"),), cleared_causes=("haz:1",)),
                    events=(TaskEvent("ec1", "m-st", 2, 3, EventKind.HAZARD_CLEARED, "haz:1", (10,), task_id=tid),),
                    evaluator=resume_eval,
                )
            return m, tid, res2, res3

        # Target same-tick case: lease 2 + move granted on tick 2, NO contradictory BaseYield!
        m_same, tid_same, res2_same, _ = run_same_task(clear_same_tick=True)
        self.assertEqual(m_same.get_task(tid_same).state, TaskState.RESUMING)
        self.assertEqual(m_same.owner_of(10).lease_id, 2)
        self.assertEqual(len(res2_same.lease_directives), 1)
        self.assertEqual((res2_same.lease_directives[0].directive_kind, res2_same.lease_directives[0].lease_id),
                         ("grant", 2))
        self.assertEqual(len(res2_same.order_proposals), 1)
        self.assertEqual(res2_same.order_proposals[0].lease_id, 2)
        self.assertEqual(res2_same.base_yields, ())
        # Snapshot after same-tick release+resume restores cleanly!
        self.assertEqual(TaskStateMachine.from_json(m_same.to_json()).state_digest(), m_same.state_digest())

        # Positive control (cause clears 1 tick later): tick 2 yields settled (10,), tick 3 grants lease 2 with no yield!
        m_ctrl, tid_ctrl, res2_ctrl, res3_ctrl = run_same_task(clear_same_tick=False)
        self.assertEqual(len(res2_ctrl.base_yields), 1)
        self.assertEqual(res2_ctrl.base_yields[0].unit_ids, (10,))
        self.assertTrue(res2_ctrl.base_yields[0].ownership_settled)
        self.assertEqual(res2_ctrl.lease_directives, ())
        self.assertEqual(res2_ctrl.order_proposals, ())
        self.assertEqual(m_ctrl.get_task(tid_ctrl).state, TaskState.RESUMING)
        self.assertEqual(m_ctrl.owner_of(10).lease_id, 2)
        self.assertEqual(res3_ctrl.base_yields, ())
        self.assertEqual(len(res3_ctrl.lease_directives), 1)
        self.assertEqual(res3_ctrl.lease_directives[0].lease_id, 2)

        # P2-1B: Multi-task same-tick handover across 3 units (1 invalid, 1 taken by task-2, 1 genuinely yielded)
        m_mt = TaskStateMachine("m-mt", 2, config=TaskConfig(event_debounce_ticks=0))
        m_mt.register_goal(Goal("g1", "m-mt", 2, "orig", preferred_units=(10, 11, 12)))
        m_mt.register_goal(Goal("g2", "m-mt", 2, "takeover", preferred_units=(11,)))
        # First create and pause task-2 on unit 11 (so it is PAUSED and waiting to resume on unit 11)
        o2 = m_mt.propose_task(
            TaskProposalRequest("g2", "c2", (11,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(11, "guard"),), route_tag="r2")),
            _obs(0, match_id="m-mt", own_units=(_unit(10), _unit(11), _unit(12))),
        )
        _confirm(m_mt, o2, tick=0, receipt_id="r2-0",
                 obs=_obs(1, match_id="m-mt", own_units=(_unit(10), _unit(11, order_verb="guard"), _unit(12))))
        m_mt.step(
            _obs(2, match_id="m-mt", own_units=(_unit(10), _unit(11, order_verb="guard"), _unit(12)),
                 active_hazards=("h2",)),
            events=(TaskEvent("eh2", "m-mt", 2, 2, EventKind.HAZARD_DETECTED, "h2", (11,), task_id=o2.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("h2", EventKind.HAZARD_DETECTED, "eh2", 2, hazardous_route_tag="r2"),
            )),
        )
        m_mt.step(
            _obs(3, match_id="m-mt", own_units=(_unit(10), _unit(11, order_verb="guard"), _unit(12)),
                 active_hazards=("h2",)),
            receipts=(HostReceipt("r2-rel", "m-mt", 2, 3, o2.lease.lease_id, o2.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="hold"),),
        )
        # Now task-1 acquires (10, 11, 12), confirms, and pauses
        o1 = m_mt.propose_task(
            TaskProposalRequest("g1", "c1", (10, 11, 12), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard"),
                                                     UnitOrderSpec(12, "guard")), route_tag="r1")),
            _obs(3, match_id="m-mt", own_units=(_unit(10), _unit(11, order_verb="guard"), _unit(12))),
        )
        self.assertTrue(o1.accepted)
        _confirm(m_mt, o1, tick=3, receipt_id="r1-0",
                 obs=_obs(4, match_id="m-mt", own_units=(_unit(10, order_verb="guard"),
                                                         _unit(11, order_verb="guard"),
                                                         _unit(12, order_verb="guard"))))
        m_mt.step(
            _obs(5, match_id="m-mt", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"),
                                                _unit(12, order_verb="guard")), active_hazards=("h1", "h2")),
            events=(TaskEvent("eh1", "m-mt", 2, 5, EventKind.HAZARD_DETECTED, "h1", (10, 11, 12),
                              task_id=o1.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: (
                EvaluationDecision(kind=DecisionKind.INTERRUPT_PAUSE,
                                   interrupt_cause=InterruptCause("h1", EventKind.HAZARD_DETECTED, "eh1", 5,
                                                                  hazardous_route_tag="r1"))
                if ctx.task.task_id == o1.task.task_id
                else EvaluationDecision(kind=DecisionKind.CONTINUE)
            )),
        )
        # Tick 6: unit 10 died, o1's lease releases in Step 1, AND o2 legally resumes on unit 11 in Step 4!
        res6 = m_mt.step(
            _obs(6, match_id="m-mt", own_units=(_unit(11, order_verb="guard"), _unit(12, order_verb="guard")),
                 active_hazards=("h1",), cleared_causes=("h2",)),
            receipts=(HostReceipt("r1-rel", "m-mt", 2, 6, o1.lease.lease_id, o1.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="hold"),),
            events=(TaskEvent("ec2", "m-mt", 2, 6, EventKind.HAZARD_CLEARED, "h2", (11,), task_id=o2.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: (
                EvaluationDecision(
                    kind=DecisionKind.RESUME,
                    candidate=PlanCandidate("p2_new", (UnitOrderSpec(11, "move", point=(19.0, 11.0)),),
                                            route_tag="r2_new", route_safe=True),
                    compared_plan_ids=("p2", "p2_new"),
                )
                if ctx.task.task_id == o2.task.task_id
                else EvaluationDecision(kind=DecisionKind.CONTINUE)
            )),
        )
        new_o2_lease_id = m_mt.get_task(o2.task.task_id).active_lease_id
        self.assertIsNotNone(new_o2_lease_id)
        self.assertEqual(m_mt.owner_of(11).lease_id, new_o2_lease_id)
        self.assertIsNone(m_mt.owner_of(12))
        self.assertEqual(len(res6.base_yields), 1)
        by6 = res6.base_yields[0]
        self.assertEqual(by6.unit_ids, (12,))
        self.assertEqual(by6.contended_unit_ids, (11,))
        self.assertEqual(by6.invalid_unit_ids, (10,))
        self.assertEqual(by6.pending_handover_unit_ids, ())
        self.assertFalse(by6.ownership_settled)

        # P2-1C: Immediate-release mode (require_host_release_ack=False) where task-1 pauses (10, 11) in Step 4
        # and task-2 (higher task_id) legally resumes on (11,) in the exact same Step 4!
        m_imm = TaskStateMachine("m-imm", 2, config=TaskConfig(require_host_release_ack=False, event_debounce_ticks=0))
        m_imm.register_goal(Goal("ga", "m-imm", 2, "a", preferred_units=(10, 11)))
        m_imm.register_goal(Goal("gb", "m-imm", 2, "b", preferred_units=(11,)))
        # Create task-1 on (10, 11) and confirm; wait - create task-2 paused on (11,) first so task_id order tests
        # BOTH pause->resume and invalidation->resume in same Step 4!
        oa = m_imm.propose_task(
            TaskProposalRequest("ga", "ca", (10, 11), LeaseKind.SQUAD,
                                PlanCandidate("pa", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard")),
                                              route_tag="ra")),
            _obs(0, match_id="m-imm", own_units=(_unit(10), _unit(11))),
        )
        _confirm(m_imm, oa, tick=0, receipt_id="ra-0",
                 obs=_obs(1, match_id="m-imm", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))
        # Pause oa at tick 2 -> immediately releases 10, 11
        m_imm.step(
            _obs(2, match_id="m-imm", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard")),
                 active_hazards=("ha",)),
            events=(TaskEvent("eha", "m-imm", 2, 2, EventKind.HAZARD_DETECTED, "ha", (10, 11),
                              task_id=oa.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("ha", EventKind.HAZARD_DETECTED, "eha", 2, hazardous_route_tag="ra"),
            )),
        )
        # Task-2 acquires 11, confirms, pauses at tick 4
        ob = m_imm.propose_task(
            TaskProposalRequest("gb", "cb", (11,), LeaseKind.SQUAD,
                                PlanCandidate("pb", (UnitOrderSpec(11, "guard"),), route_tag="rb")),
            _obs(2, match_id="m-imm", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))),
        )
        _confirm(m_imm, ob, tick=2, receipt_id="rb-0",
                 obs=_obs(3, match_id="m-imm", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))))
        m_imm.step(
            _obs(4, match_id="m-imm", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard")),
                 active_hazards=("ha", "hb")),
            events=(TaskEvent("ehb", "m-imm", 2, 4, EventKind.HAZARD_DETECTED, "hb", (11,), task_id=ob.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: (
                EvaluationDecision(kind=DecisionKind.INTERRUPT_PAUSE,
                                   interrupt_cause=InterruptCause("hb", EventKind.HAZARD_DETECTED, "ehb", 4,
                                                                  hazardous_route_tag="rb"))
                if ctx.task.task_id == ob.task.task_id
                else EvaluationDecision(kind=DecisionKind.CONTINUE)
            )),
        )
        # Tick 5: unit 10 disappears; task-1 (oa) attempts resume BEFORE task-2 (ob), fails unit_invalid:10,
        # AND task-2 (ob) resumes on unit 11 in the SAME Step 4!
        # Without post-settlement normalization, oa's BaseYield would falsely claim unit_ids=(11,), settled=True!
        res_imm = m_imm.step(
            _obs(5, match_id="m-imm", own_units=(_unit(11, order_verb="guard"),), cleared_causes=("ha", "hb")),
            events=(
                TaskEvent("eca", "m-imm", 2, 5, EventKind.HAZARD_CLEARED, "ha", (10, 11), task_id=oa.task.task_id),
                TaskEvent("ecb", "m-imm", 2, 5, EventKind.HAZARD_CLEARED, "hb", (11,), task_id=ob.task.task_id),
            ),
            evaluator=_FnEvaluator(lambda ctx: (
                EvaluationDecision(
                    kind=DecisionKind.RESUME,
                    candidate=PlanCandidate("pa2", (UnitOrderSpec(10, "guard"), UnitOrderSpec(11, "guard")),
                                            route_tag="ra2", route_safe=True),
                    compared_plan_ids=("pa", "pa2"),
                )
                if ctx.task.task_id == oa.task.task_id
                else EvaluationDecision(
                    kind=DecisionKind.RESUME,
                    candidate=PlanCandidate("pb2", (UnitOrderSpec(11, "move", point=(22.0, 11.0)),),
                                            route_tag="rb2", route_safe=True),
                    compared_plan_ids=("pb", "pb2"),
                )
            )),
        )
        self.assertEqual(m_imm.get_task(oa.task.task_id).state, TaskState.INVALIDATED)
        self.assertEqual(m_imm.get_task(ob.task.task_id).state, TaskState.RESUMING)
        self.assertEqual(m_imm.owner_of(11).task_id, ob.task.task_id)
        self.assertEqual(len(res_imm.base_yields), 1)
        by_imm = res_imm.base_yields[0]
        self.assertEqual(by_imm.unit_ids, ())
        self.assertEqual(by_imm.contended_unit_ids, (11,))
        self.assertEqual(by_imm.invalid_unit_ids, (10,))
        self.assertEqual(by_imm.pending_handover_unit_ids, ())
        self.assertFalse(by_imm.ownership_settled)

    def test_public_operations_clock_boundary_snapshot_recoverability_and_strict_negatives(self):
        # P2-2: Every valid public operation must leave a strictly recoverable snapshot and deterministic continuation.
        def assert_roundtrip(machine: TaskStateMachine) -> TaskStateMachine:
            raw = machine.to_json()
            restored = TaskStateMachine.from_json(raw)
            self.assertEqual(restored.state_digest(), machine.state_digest())
            self.assertEqual(restored.last_tick, machine.last_tick)
            return restored

        # 1. Competing denial at tick 2 while last_tick=1 -> immediate save->restore succeeds & stays deterministic!
        m = TaskStateMachine("m-p22", 2, config=TaskConfig(event_debounce_ticks=0))
        assert_roundtrip(m)
        m.register_goal(Goal("g1", "m-p22", 2, "hold", preferred_units=(10,)))
        m.register_goal(Goal("g2", "m-p22", 2, "rival", preferred_units=(10,)))
        m.register_goal(Goal("g3", "m-p22", 2, "aux", preferred_units=(11,)))
        m.register_goal(Goal("g-exp", "m-p22", 2, "short", preferred_units=(12,), deadline_tick=2))
        assert_roundtrip(m)

        o1 = m.propose_task(
            TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "guard"),))),
            _obs(0, match_id="m-p22", own_units=(_unit(10), _unit(11), _unit(12))),
        )
        self.assertTrue(o1.accepted)
        assert_roundtrip(m)
        _confirm(m, o1, tick=0, receipt_id="r1",
                 obs=_obs(1, match_id="m-p22", own_units=(_unit(10, order_verb="guard"), _unit(11), _unit(12))))
        self.assertEqual(m.last_tick, 1)
        assert_roundtrip(m)

        # Tick 2 competing proposal BEFORE tick-2 step -> denied, last_tick advances to 2, save->restore succeeds!
        obs2 = _obs(2, match_id="m-p22", own_units=(_unit(10, order_verb="guard"), _unit(11), _unit(12)))
        denied = m.propose_task(
            TaskProposalRequest("g2", "rival", (10,), LeaseKind.SQUAD,
                                PlanCandidate("pr", (UnitOrderSpec(10, "guard"),))),
            obs2,
        )
        self.assertFalse(denied.accepted)
        self.assertEqual(denied.reason, "lease_denied:unit_already_owned")
        self.assertEqual(m.last_tick, 2)
        self.assertEqual(m.transitions()[-1].tick, 2)
        restored_after_deny = assert_roundtrip(m)

        # Same-tick multiple public ops on BOTH original and restored:
        # register_goal(created_tick=2) -> candidate=None -> unit_invalid -> goal_deadline_expired -> valid propose ->
        # outdated request_revoke(tick=1) ignored -> valid request_revoke(tick=2) -> step(obs2)
        for inst in (m, restored_after_deny):
            inst.register_goal(Goal("g-t2", "m-p22", 2, "t2_goal", preferred_units=(11,), created_tick=2))
            assert_roundtrip(inst)

            none_out = inst.propose_task(
                TaskProposalRequest("g-t2", "c-none", (11,), LeaseKind.SQUAD, candidate=None),
                obs2,
            )
            self.assertFalse(none_out.accepted)
            self.assertEqual(none_out.reason, "no_suitable_candidate")
            assert_roundtrip(inst)

            inv_out = inst.propose_task(
                TaskProposalRequest("g-t2", "c-inv", (999,), LeaseKind.SQUAD,
                                    PlanCandidate("pinv", (UnitOrderSpec(999, "guard"),))),
                obs2,
            )
            self.assertFalse(inv_out.accepted)
            self.assertEqual(inv_out.reason, "unit_invalid:999")
            assert_roundtrip(inst)

            exp_out = inst.propose_task(
                TaskProposalRequest("g-exp", "c-exp", (12,), LeaseKind.SQUAD,
                                    PlanCandidate("pexp", (UnitOrderSpec(12, "guard"),))),
                obs2,
            )
            self.assertFalse(exp_out.accepted)
            self.assertEqual(exp_out.reason, "goal_deadline_expired")
            assert_roundtrip(inst)

            o3 = inst.propose_task(
                TaskProposalRequest("g3", "c3", (11,), LeaseKind.SQUAD,
                                    PlanCandidate("p3", (UnitOrderSpec(11, "guard"),))),
                obs2,
            )
            self.assertTrue(o3.accepted)
            assert_roundtrip(inst)

            # Outdated tick request_revoke (tick=1 >= granted_tick=0, but < last_tick=2) MUST be ignored!
            self.assertEqual(inst.request_revoke(o1.lease.lease_id, tick=1, reason="stale_before_last_tick"),
                             ((), ()))
            self.assertEqual(inst.get_lease(o1.lease.lease_id).state, LeaseState.ACTIVE)
            assert_roundtrip(inst)

            # Valid tick-2 request_revoke -> advances/keeps last_tick=2, snapshot recoverable!
            dirs, ylds = inst.request_revoke(o1.lease.lease_id, tick=2, reason="manual_t2")
            self.assertEqual(len(dirs), 1)
            self.assertEqual(len(ylds), 1)
            assert_roundtrip(inst)

            # Same-tick step(obs2) succeeds cleanly!
            res2 = inst.step(obs2)
            self.assertFalse(res2.clock_rollback)
            assert_roundtrip(inst)

        self.assertEqual(restored_after_deny.state_digest(), m.state_digest())

        # 2. Advancing tick via request_revoke (tick 4 > last_tick 2) and register_goal (created_tick 5 > last_tick 4)
        m2 = TaskStateMachine("m-adv", 2)
        m2.register_goal(Goal("g1", "m-adv", 2, "hold", preferred_units=(10,)))
        o_adv = m2.propose_task(
            TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "guard"),))),
            _obs(0, match_id="m-adv", own_units=(_unit(10),)),
        )
        _confirm(m2, o_adv, tick=0, receipt_id="r-adv",
                 obs=_obs(1, match_id="m-adv", own_units=(_unit(10, order_verb="guard"),)))
        dirs_adv, _ = m2.request_revoke(o_adv.lease.lease_id, tick=4, reason="later_revoke")
        self.assertEqual(len(dirs_adv), 1)
        self.assertEqual(m2.last_tick, 4)
        assert_roundtrip(m2)
        m2.register_goal(Goal("g-late", "m-adv", 2, "late", preferred_units=(10,), created_tick=5))
        self.assertEqual(m2.last_tick, 5)
        assert_roundtrip(m2)
        # Backwards proposal/step below tick 5 MUST now detect rollback!
        rb_prop = m2.propose_task(
            TaskProposalRequest("g-late", "c2", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(10, "guard"),))),
            _obs(4, match_id="m-adv", own_units=(_unit(10),)),
        )
        self.assertFalse(rb_prop.accepted)
        self.assertEqual(rb_prop.reason, "clock_rollback_fault")
        assert_roundtrip(m2)

        # 3. Rollback boundary: step(tick < last_tick), THEN subsequent step(tick > last_tick) while clock_fault=True,
        # THEN recover_clock -> ALL intermediate snapshots MUST be recoverable!
        res_rb1 = m2.step(_obs(3, match_id="m-adv", own_units=(_unit(10),)))
        self.assertTrue(res_rb1.clock_rollback)
        self.assertTrue(m2.clock_fault)
        self.assertEqual(m2.last_tick, 5)
        assert_roundtrip(m2)
        # Stepping forward while clock_fault is still active keeps last_tick frozen at 5 and stays recoverable!
        res_rb2 = m2.step(_obs(8, match_id="m-adv", own_units=(_unit(10),)))
        self.assertTrue(res_rb2.clock_rollback)
        self.assertTrue(m2.clock_fault)
        self.assertEqual(m2.last_tick, 5)
        assert_roundtrip(m2)
        # Advancing goal created_tick during clock_fault is rejected
        self.assertRaises(ValueError, m2.register_goal,
                          Goal("g-cf", "m-adv", 2, "cf", created_tick=9))
        m2.recover_clock(8)
        self.assertFalse(m2.clock_fault)
        self.assertEqual(m2.last_tick, 8)
        assert_roundtrip(m2)

        # 4. Brand-new machine (last_tick=None) -> unit_invalid / candidate=None at tick 3 advances last_tick=3
        m3 = TaskStateMachine("m-fresh", 2)
        m3.register_goal(Goal("g1", "m-fresh", 2, "raid", preferred_units=(10,)))
        m3.propose_task(
            TaskProposalRequest("g1", "c", (999,), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(999, "guard"),))),
            _obs(3, match_id="m-fresh", own_units=(_unit(10),)),
        )
        self.assertEqual(m3.last_tick, 3)
        assert_roundtrip(m3)
        self.assertTrue(m3.step(_obs(1, match_id="m-fresh", own_units=(_unit(10),))).clock_rollback)
        assert_roundtrip(m3)

        # 5. Strict validation negatives MUST NOT be loosened (recomputed SHA tampered snapshots still rejected!)
        snap_ok = m.to_dict()

        def rehash(doc: dict) -> dict:
            doc["sha256"] = tm.canonical_digest(doc["body"])
            return doc

        # Tamper A: rewind last_tick below transition/authority tick
        bad_lt = copy.deepcopy(snap_ok)
        bad_lt["body"]["last_tick"] = 1
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_lt))

        # Tamper B: forge last_tick=None on a machine with deny authority / YIELD_TO_BASE / non-zero goal
        m_nil = TaskStateMachine("m-nil", 2)
        m_nil.register_goal(Goal("g1", "m-nil", 2, "raid", preferred_units=(10,)))
        m_nil.propose_task(TaskProposalRequest("g1", "c", (10,), LeaseKind.SQUAD, candidate=None),
                           _obs(2, match_id="m-nil", own_units=(_unit(10),)))
        bad_nil_tr = copy.deepcopy(m_nil.to_dict())
        bad_nil_tr["body"]["last_tick"] = None
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_nil_tr))

        m_nil_auth = TaskStateMachine("m-nil-a", 2)
        m_nil_auth.register_goal(Goal("g1", "m-nil-a", 2, "raid", preferred_units=(10,)))
        m_nil_auth.propose_task(
            TaskProposalRequest("g1", "c", (999,), LeaseKind.SQUAD,
                                PlanCandidate("p", (UnitOrderSpec(999, "guard"),))),
            _obs(2, match_id="m-nil-a", own_units=(_unit(10),)),
        )
        bad_nil_auth = copy.deepcopy(m_nil_auth.to_dict())
        bad_nil_auth["body"]["last_tick"] = None
        self.assertRaises(ValueError, TaskStateMachine.from_dict, rehash(bad_nil_auth))

    def test_async_cancellation_handover_all_orders_stepwise_recovery_and_isolation(self):
        import itertools

        def _make_proposed_queue(match_id: str = "m-ac"):
            tc = _unit(20, kind="town_center", is_producer=True, order_verb="idle")
            m = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=0))
            m.register_goal(Goal("gq", match_id, 2, "train", lease_kind=LeaseKind.QUEUE, preferred_units=(20,)))
            m.register_goal(Goal("gq-rival", match_id, 2, "rival", lease_kind=LeaseKind.QUEUE, preferred_units=(20,)))
            out = m.propose_task(
                TaskProposalRequest("gq", "eco1", (20,), LeaseKind.QUEUE,
                                    PlanCandidate("tv1", (UnitOrderSpec(20, "train", item="villager"),))),
                _obs(0, match_id=match_id, own_units=(tc,)),
            )
            self.assertTrue(out.accepted and out.lease and out.task and out.order_proposal)
            return m, out, tc

        # 1. All 6 async permutations of (REVOKED, CANCELLED, RELEASED) on QUEUE PROPOSED task,
        # verifying uninterrupted vs step-by-step save/restore equivalence, handover protection, and isolation!
        order_outcomes: dict[tuple[str, ...], dict] = {}
        for perm in itertools.permutations(("revoked", "cancelled", "released")):
            def _run_perm(stepwise_restore: bool, _perm=perm):
                m, out, tc = _make_proposed_queue(match_id="m-ac-q")
                tid = out.task.task_id
                lid = out.lease.lease_id
                gseq = out.lease.grant_seq
                rc_map = {
                    "revoked": HostReceipt("rc-rev", "m-ac-q", 2, 0, lid, gseq, 0,
                                           ReceiptStatus.REVOKED, reason="revoked"),
                    "cancelled": HostReceipt("rc-can", "m-ac-q", 2, 0, lid, gseq, 1,
                                             ReceiptStatus.CANCELLED, unit_id=20, order_verb="train", reason="revoked"),
                    "released": HostReceipt("rc-rel", "m-ac-q", 2, 0, lid, gseq, 0,
                                            ReceiptStatus.RELEASED, reason="preserve_queue"),
                }
                eval_probe = _FnEvaluator(lambda ctx: EvaluationDecision(kind=DecisionKind.COMPLETE))
                obs1 = _obs(1, match_id="m-ac-q", own_units=(tc,))
                released_seen = False
                step_results = []
                for idx, kind in enumerate(_perm):
                    res = m.step(obs1, receipts=(rc_map[kind],), evaluator=eval_probe)
                    step_results.append(res)
                    self.assertEqual(res.order_proposals, ())
                    self.assertEqual(res.evaluated_task_ids, ())
                    self.assertEqual(eval_probe.calls, [])
                    if kind == "released":
                        released_seen = True
                    # Every intermediate receipt MUST produce a strictly recoverable snapshot!
                    raw_snap = m.to_json()
                    restored = TaskStateMachine.from_json(raw_snap)
                    self.assertEqual(restored.state_digest(), m.state_digest())
                    if stepwise_restore:
                        m = restored

                    if not released_seen:
                        # Before RELEASED: lease holds REVOKING ownership, no preemption, no false EXECUTING/COMPLETED!
                        self.assertEqual(m.get_lease(lid).state, LeaseState.REVOKING)
                        self.assertEqual(m.owner_of(20).lease_id, lid)
                        self.assertEqual(m.get_task(tid).state, TaskState.OUT_OF_CONTROL)
                        # Check preemption blocked on a clone so we don't perturb digest comparison
                        probe_m = TaskStateMachine.from_json(raw_snap)
                        denied = probe_m.propose_task(
                            TaskProposalRequest("gq-rival", "rival", (20,), LeaseKind.QUEUE,
                                                PlanCandidate("tvr", (UnitOrderSpec(20, "train", item="villager"),))),
                            obs1,
                        )
                        self.assertFalse(denied.accepted)
                        self.assertEqual(denied.reason, "lease_denied:unit_already_owned")
                        # Bogus ACCEPTED(seq=1) cannot falsely claim EXECUTING/CONFIRMED!
                        r_acc = probe_m.step(
                            obs1,
                            receipts=(HostReceipt("bogus-acc", "m-ac-q", 2, 0, lid, gseq, 1,
                                                  ReceiptStatus.ACCEPTED, unit_id=20, order_verb="train"),),
                        )
                        self.assertEqual(r_acc.rejected_receipts, (("bogus-acc", "accepted_for_non_active_lease"),))
                        self.assertEqual(probe_m.get_task(tid).state, TaskState.OUT_OF_CONTROL)
                        # Duplicate CANCELLED (same id vs fresh id), wrong lease/grant/seat/match strictly isolated!
                        if kind == "cancelled":
                            r_dup_id = probe_m.step(obs1, receipts=(rc_map["cancelled"],))
                            self.assertEqual(r_dup_id.ignored_duplicate_receipt_ids, ("rc-can",))
                            r_dup_new = probe_m.step(
                                obs1,
                                receipts=(
                                    HostReceipt("rc-can-dup2", "m-ac-q", 2, 0, lid, gseq, 1,
                                                ReceiptStatus.CANCELLED, unit_id=20, order_verb="train", reason="revoked"),
                                    HostReceipt("rc-wrong-gseq", "m-ac-q", 2, 0, lid, gseq + 9, 1,
                                                ReceiptStatus.CANCELLED, unit_id=20, order_verb="train", reason="revoked"),
                                    HostReceipt("rc-wrong-lid", "m-ac-q", 2, 0, lid + 9, gseq, 1,
                                                ReceiptStatus.CANCELLED, unit_id=20, order_verb="train", reason="revoked"),
                                    HostReceipt("rc-wrong-match", "other-match", 2, 0, lid, gseq, 1,
                                                ReceiptStatus.CANCELLED, unit_id=20, order_verb="train", reason="revoked"),
                                ),
                            )
                            self.assertEqual(dict(r_dup_new.rejected_receipts), {
                                "rc-can-dup2": "stale_or_unexpected_cancelled_seq",
                                "rc-wrong-gseq": "stale_or_unknown_lease",
                                "rc-wrong-lid": "stale_or_unknown_lease",
                                "rc-wrong-match": "stale_match_receipt",
                            })
                            self.assertRaises(
                                ValueError, probe_m.step, obs1,
                                receipts=(HostReceipt("rc-xseat", "m-ac-q", 6, 0, lid, gseq, 1,
                                                      ReceiptStatus.CANCELLED, unit_id=20, order_verb="train"),),
                            )
                    else:
                        self.assertEqual(m.get_lease(lid).state, LeaseState.RELEASED)
                        self.assertIsNone(m.owner_of(20))
                        self.assertIsNone(m.get_task(tid).active_lease_id)
                        self.assertEqual(m.get_task(tid).state, TaskState.OUT_OF_CONTROL)
                        if idx > _perm.index("released"):
                            self.assertEqual(res.rejected_receipts, ((rc_map[kind].receipt_id, "stale_closed_lease"),))

                # After RELEASED, rival can legally acquire with grant_seq > old revoke_seq!
                reacq = m.propose_task(
                    TaskProposalRequest("gq-rival", "eco2", (20,), LeaseKind.QUEUE,
                                        PlanCandidate("tv2", (UnitOrderSpec(20, "train", item="villager"),))),
                    obs1,
                )
                self.assertTrue(reacq.accepted)
                self.assertGreater(reacq.lease.grant_seq, m.get_lease(lid).revoke_seq)
                self.assertEqual(TaskStateMachine.from_json(m.to_json()).state_digest(), m.state_digest())
                return m, tid, lid

            m_plain, tid_p, lid_p = _run_perm(stepwise_restore=False)
            m_step, _, _ = _run_perm(stepwise_restore=True)
            self.assertEqual(m_plain.state_digest(), m_step.state_digest())
            order_outcomes[perm] = {
                "task_state": m_plain.get_task(tid_p).state,
                "task_reason": m_plain.get_task(tid_p).last_reason,
                "action_status": m_plain.get_task(tid_p).current_action.status,
                "lease_state": m_plain.get_lease(lid_p).state,
                "revoke_seq": m_plain.get_lease(lid_p).revoke_seq,
                "auth_journal": m_plain.authority_journal(),
                "transitions": m_plain.transitions(),
            }

        # (REVOKED, CANCELLED, RELEASED), (CANCELLED, REVOKED, RELEASED), and (CANCELLED, RELEASED, REVOKED)
        # converge to identical final semantic state, authority journal, and transition history!
        for k in ("task_state", "task_reason", "action_status", "lease_state", "revoke_seq", "auth_journal", "transitions"):
            self.assertEqual(order_outcomes[("revoked", "cancelled", "released")][k],
                             order_outcomes[("cancelled", "revoked", "released")][k])
            self.assertEqual(order_outcomes[("revoked", "cancelled", "released")][k],
                             order_outcomes[("cancelled", "released", "revoked")][k])

        # 2. ADJUSTING and RESUMING tasks receiving CANCELLED first (including invalidation reason="timeout")!
        m_adj = TaskStateMachine("m-adj-can", 2, config=TaskConfig(event_debounce_ticks=0))
        m_adj.register_goal(Goal("g1", "m-adj-can", 2, "move", preferred_units=(10,)))
        oa = m_adj.propose_task(
            TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "move", point=(14.0, 10.0)),), route_tag="r1"),
                                commitment_ticks=1),
            _obs(0, match_id="m-adj-can", own_units=(_unit(10),)),
        )
        _confirm(m_adj, oa, tick=0, receipt_id="rc-a1",
                 obs=_obs(1, match_id="m-adj-can", own_units=(_unit(10, order_verb="move", order_point=(14.0, 10.0)),)))
        res_adj = m_adj.step(
            _obs(2, match_id="m-adj-can", own_units=(_unit(10, order_verb="move", order_point=(14.0, 10.0)),)),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.ADJUST,
                candidate=PlanCandidate("p2", (UnitOrderSpec(10, "move", point=(20.0, 10.0)),), route_tag="r2"),
            )),
        )
        self.assertEqual(m_adj.get_task(oa.task.task_id).state, TaskState.ADJUSTING)
        self.assertEqual(res_adj.order_proposals[0].command_seq, 2)
        # Stale CANCELLED(seq=1) for already-confirmed order MUST be rejected without disturbing ADJUSTING!
        r_stale_c = m_adj.step(
            _obs(2, match_id="m-adj-can", own_units=(_unit(10, order_verb="move", order_point=(14.0, 10.0)),)),
            receipts=(HostReceipt("rc-stale-c1", "m-adj-can", 2, 2, oa.lease.lease_id, oa.lease.grant_seq, 1,
                                  ReceiptStatus.CANCELLED, unit_id=10, order_verb="move", reason="timeout"),),
        )
        self.assertEqual(r_stale_c.rejected_receipts, (("rc-stale-c1", "stale_or_unexpected_cancelled_seq"),))
        self.assertEqual(m_adj.get_task(oa.task.task_id).state, TaskState.ADJUSTING)
        # Real CANCELLED(seq=2, reason="timeout") arrives first -> INVALIDATED + REVOKING, snapshot recoverable!
        m_adj.step(
            _obs(3, match_id="m-adj-can", own_units=(_unit(10, order_verb="guard"),)),
            receipts=(HostReceipt("rc-can-2", "m-adj-can", 2, 2, oa.lease.lease_id, oa.lease.grant_seq, 2,
                                  ReceiptStatus.CANCELLED, unit_id=10, order_verb="move", reason="timeout"),),
        )
        m_adj = TaskStateMachine.from_json(m_adj.to_json())
        self.assertEqual(m_adj.get_task(oa.task.task_id).state, TaskState.INVALIDATED)
        self.assertEqual(m_adj.get_task(oa.task.task_id).current_action.status, ActionStatus.CANCELLED)
        self.assertEqual(m_adj.get_lease(oa.lease.lease_id).state, LeaseState.REVOKING)
        # Guard fallback ACCEPTED(seq=0), REVOKED, RELEASED arrive after -> all clean and recoverable!
        r_tail = m_adj.step(
            _obs(3, match_id="m-adj-can", own_units=(_unit(10, order_verb="guard"),)),
            receipts=(
                HostReceipt("rc-grd", "m-adj-can", 2, 2, oa.lease.lease_id, oa.lease.grant_seq, 0,
                            ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard"),
                HostReceipt("rc-rev", "m-adj-can", 2, 2, oa.lease.lease_id, oa.lease.grant_seq, 0,
                            ReceiptStatus.REVOKED, reason="timeout"),
                HostReceipt("rc-rel", "m-adj-can", 2, 2, oa.lease.lease_id, oa.lease.grant_seq, 0,
                            ReceiptStatus.RELEASED, reason="hold"),
            ),
        )
        self.assertEqual(r_tail.rejected_receipts, ())
        m_adj = TaskStateMachine.from_json(m_adj.to_json())
        self.assertEqual(m_adj.get_lease(oa.lease.lease_id).state, LeaseState.RELEASED)
        self.assertIsNone(m_adj.owner_of(10))

        # 2b. RESUMING task receiving CANCELLED first (reason="actor_lost") -> INVALIDATED + REVOKING, recoverable!
        m_res = TaskStateMachine("m-res-can", 2, config=TaskConfig(event_debounce_ticks=0))
        m_res.register_goal(Goal("g1", "m-res-can", 2, "move", preferred_units=(10,)))
        ores = m_res.propose_task(
            TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "move", point=(14.0, 10.0)),), route_tag="r1")),
            _obs(0, match_id="m-res-can", own_units=(_unit(10),)),
        )
        _confirm(m_res, ores, tick=0, receipt_id="rr-1",
                 obs=_obs(1, match_id="m-res-can", own_units=(_unit(10, order_verb="move", order_point=(14.0, 10.0)),)))
        m_res.step(
            _obs(2, match_id="m-res-can", own_units=(_unit(10, order_verb="move", order_point=(14.0, 10.0)),),
                 active_hazards=("h1",)),
            events=(TaskEvent("eh1", "m-res-can", 2, 2, EventKind.HAZARD_DETECTED, "h1", (10,), task_id=ores.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause("h1", EventKind.HAZARD_DETECTED, "eh1", 2, hazardous_route_tag="r1"),
            )),
        )
        m_res.step(
            _obs(3, match_id="m-res-can", own_units=(_unit(10, order_verb="guard"),), active_hazards=("h1",)),
            receipts=(HostReceipt("rr-rel", "m-res-can", 2, 3, ores.lease.lease_id, ores.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="hold"),),
        )
        m_res.step(
            _obs(4, match_id="m-res-can", own_units=(_unit(10, order_verb="guard"),), cleared_causes=("h1",)),
            events=(TaskEvent("ec1", "m-res-can", 2, 4, EventKind.HAZARD_CLEARED, "h1", (10,), task_id=ores.task.task_id),),
            evaluator=_FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.RESUME,
                candidate=PlanCandidate("p2", (UnitOrderSpec(10, "move", point=(20.0, 10.0)),), route_tag="r2", route_safe=True),
                compared_plan_ids=("p1", "p2"),
            )),
        )
        self.assertEqual(m_res.get_task(ores.task.task_id).state, TaskState.RESUMING)
        res_lid = m_res.get_task(ores.task.task_id).active_lease_id
        res_gseq = m_res.get_task(ores.task.task_id).active_lease_grant_seq
        m_res.step(
            _obs(5, match_id="m-res-can", own_units=()),
            receipts=(HostReceipt("rr-can", "m-res-can", 2, 4, res_lid, res_gseq, 1,
                                  ReceiptStatus.CANCELLED, unit_id=10, order_verb="move", reason="actor_lost"),),
        )
        m_res = TaskStateMachine.from_json(m_res.to_json())
        self.assertEqual(m_res.get_task(ores.task.task_id).state, TaskState.INVALIDATED)
        self.assertEqual(m_res.get_lease(res_lid).state, LeaseState.REVOKING)
        m_res.step(
            _obs(5, match_id="m-res-can", own_units=()),
            receipts=(
                HostReceipt("rr-rev2", "m-res-can", 2, 4, res_lid, res_gseq, 0, ReceiptStatus.REVOKED, reason="actor_lost"),
                HostReceipt("rr-rel2", "m-res-can", 2, 4, res_lid, res_gseq, 0, ReceiptStatus.RELEASED, reason="actor_lost"),
            ),
        )
        m_res = TaskStateMachine.from_json(m_res.to_json())
        self.assertEqual(m_res.get_lease(res_lid).state, LeaseState.RELEASED)
        self.assertIsNone(m_res.owner_of(10))

        # 3. 2-unit SQUAD partial async CANCELLED: u10 arrives first (in_flight stays 1 for u11), duplicate u10 rejected!
        m_sq = TaskStateMachine("m-sq-can", 2, config=TaskConfig(event_debounce_ticks=0))
        m_sq.register_goal(Goal("gsq", "m-sq-can", 2, "squad", preferred_units=(10, 11)))
        osq = m_sq.propose_task(
            TaskProposalRequest("gsq", "c1", (10, 11), LeaseKind.SQUAD,
                                PlanCandidate("psq", (UnitOrderSpec(10, "move", point=(14.0, 10.0)),
                                                      UnitOrderSpec(11, "move", point=(14.0, 12.0))))),
            _obs(0, match_id="m-sq-can", own_units=(_unit(10), _unit(11))),
        )
        obs1_sq = _obs(1, match_id="m-sq-can", own_units=(_unit(10, order_verb="guard"), _unit(11, order_verb="guard")))
        # Unit 10 cancelled first -> lease REVOKING, task OUT_OF_CONTROL, pending_ack_units=(11,), snapshot recovers!
        m_sq.step(
            obs1_sq,
            receipts=(HostReceipt("sq-c10", "m-sq-can", 2, 0, osq.lease.lease_id, osq.lease.grant_seq, 1,
                                  ReceiptStatus.CANCELLED, unit_id=10, order_verb="move", reason="revoked"),),
        )
        m_sq = TaskStateMachine.from_json(m_sq.to_json())
        self.assertEqual(m_sq.get_lease(osq.lease.lease_id).state, LeaseState.REVOKING)
        self.assertEqual(m_sq.get_lease(osq.lease.lease_id).pending_ack_units, (11,))
        self.assertEqual(m_sq.get_task(osq.task.task_id).state, TaskState.OUT_OF_CONTROL)
        self.assertEqual(m_sq.get_task(osq.task.task_id).current_action.status, ActionStatus.CANCELLED)
        # Duplicate CANCELLED for u10 + bogus ACCEPTED for u11 both rejected!
        r_bad = m_sq.step(
            obs1_sq,
            receipts=(
                HostReceipt("sq-c10-dup", "m-sq-can", 2, 0, osq.lease.lease_id, osq.lease.grant_seq, 1,
                            ReceiptStatus.CANCELLED, unit_id=10, order_verb="move", reason="revoked"),
                HostReceipt("sq-a11-bogus", "m-sq-can", 2, 0, osq.lease.lease_id, osq.lease.grant_seq, 1,
                            ReceiptStatus.ACCEPTED, unit_id=11, order_verb="move"),
            ),
        )
        self.assertEqual(dict(r_bad.rejected_receipts), {
            "sq-c10-dup": "duplicate_or_unexpected_cancelled_unit",
            "sq-a11-bogus": "accepted_for_non_active_lease",
        })
        # Unit 11 cancelled -> in_flight clears, snapshot recovers, then guard+REVOKED+RELEASED settle cleanly!
        m_sq.step(
            obs1_sq,
            receipts=(HostReceipt("sq-c11", "m-sq-can", 2, 0, osq.lease.lease_id, osq.lease.grant_seq, 1,
                                  ReceiptStatus.CANCELLED, unit_id=11, order_verb="move", reason="revoked"),),
        )
        m_sq = TaskStateMachine.from_json(m_sq.to_json())
        self.assertIsNone(m_sq.get_lease(osq.lease.lease_id).in_flight_seq)
        m_sq.step(
            obs1_sq,
            receipts=(
                HostReceipt("sq-g10", "m-sq-can", 2, 0, osq.lease.lease_id, osq.lease.grant_seq, 0,
                            ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard"),
                HostReceipt("sq-g11", "m-sq-can", 2, 0, osq.lease.lease_id, osq.lease.grant_seq, 0,
                            ReceiptStatus.ACCEPTED, unit_id=11, order_verb="guard"),
                HostReceipt("sq-rev", "m-sq-can", 2, 0, osq.lease.lease_id, osq.lease.grant_seq, 0,
                            ReceiptStatus.REVOKED, reason="revoked"),
                HostReceipt("sq-rel", "m-sq-can", 2, 0, osq.lease.lease_id, osq.lease.grant_seq, 0,
                            ReceiptStatus.RELEASED, reason="hold"),
            ),
        )
        m_sq = TaskStateMachine.from_json(m_sq.to_json())
        self.assertEqual(m_sq.get_lease(osq.lease.lease_id).state, LeaseState.RELEASED)
        self.assertIsNone(m_sq.owner_of(10))
        self.assertIsNone(m_sq.owner_of(11))

    def test_bounded_rollback_history_eviction_multi_round_legacy_and_fake_rollback_negatives(self):
        cont_eval = _FnEvaluator(lambda ctx: EvaluationDecision(
            kind=DecisionKind.CONTINUE,
            commitment_ticks=1,
            progress_metric=float(ctx.observation.tick),
        ))

        def _rehash(doc: dict) -> dict:
            doc["sha256"] = tm.canonical_digest(doc["body"])
            return doc

        # 1. Exact Repro 2: history_capacity=4 (eviction by tick 7) AND default 256 (eviction by tick 259),
        # plus normal monotonic control without rollback!
        for cap, end_tick in ((4, 10), (256, 262)):
            mid = f"m-rb-cap-{cap}"
            cfg = TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
            m = TaskStateMachine(mid, 2, config=cfg, evaluator=cont_eval)
            m.register_goal(Goal("g1", mid, 2, "hold1", preferred_units=(10,)))
            m.register_goal(Goal("g2", mid, 2, "hold2", preferred_units=(11,)))
            units = (_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))

            o1 = m.propose_task(
                TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                    PlanCandidate("p1", (UnitOrderSpec(10, "guard"),)),
                                    lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1),
                _obs(5, match_id=mid, own_units=units),
            )
            self.assertTrue(o1.accepted)
            rb_res = m.step(_obs(2, match_id=mid, own_units=units))
            self.assertTrue(rb_res.clock_rollback)
            self.assertTrue(any(a.action == "time_rollback" and a.reason == "clock_rollback:5->2"
                                for a in rb_res.authority_records))
            self.assertEqual(TaskStateMachine.from_json(m.to_json()).state_digest(), m.state_digest())

            m.recover_clock(5)
            o2 = m.propose_task(
                TaskProposalRequest("g2", "c2", (11,), LeaseKind.SQUAD,
                                    PlanCandidate("p2", (UnitOrderSpec(11, "guard"),)),
                                    lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1),
                _obs(6, match_id=mid, own_units=units),
            )
            self.assertTrue(o2.accepted)
            m.step(
                _obs(6, match_id=mid, own_units=units),
                receipts=(HostReceipt("rc-o2", mid, 2, 6, o2.lease.lease_id, o2.lease.grant_seq, 1,
                                      ReceiptStatus.ACCEPTED, unit_id=11, order_verb="guard"),),
            )
            for t in range(7, end_tick + 1):
                m.step(_obs(t, match_id=mid, own_units=units))
                restored = TaskStateMachine.from_json(m.to_json(), evaluator=cont_eval)
                self.assertEqual(restored.state_digest(), m.state_digest())
                self.assertLessEqual(len(m.transitions()), cap)
                self.assertLessEqual(len(m.authority_journal()), cap)

            # TIME_ROLLBACK is evicted from transitions, yet authority_journal still retains 5->2 & restores cleanly!
            self.assertFalse(any(tr.kind == TransitionKind.TIME_ROLLBACK for tr in m.transitions()))
            self.assertEqual(len(m.transitions()), cap)
            ticks_in_auth = [a.tick for a in m.authority_journal()]
            self.assertEqual(ticks_in_auth[:3], [5, 2, 2])
            self.assertEqual(TaskStateMachine.from_json(m.to_json()).state_digest(), m.state_digest())

            # Normal monotonic positive control (no rollback) at same capacity & horizon
            mid_ok = f"m-mono-cap-{cap}"
            m_ok = TaskStateMachine(mid_ok, 2, config=cfg, evaluator=cont_eval)
            m_ok.register_goal(Goal("g1", mid_ok, 2, "hold1", preferred_units=(10,)))
            o_ok = m_ok.propose_task(
                TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                    PlanCandidate("p1", (UnitOrderSpec(10, "guard"),)),
                                    lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1),
                _obs(5, match_id=mid_ok, own_units=units),
            )
            m_ok.step(
                _obs(6, match_id=mid_ok, own_units=units),
                receipts=(HostReceipt("rc-ok", mid_ok, 2, 5, o_ok.lease.lease_id, o_ok.lease.grant_seq, 1,
                                      ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard"),),
            )
            for t in range(7, end_tick + 1):
                m_ok.step(_obs(t, match_id=mid_ok, own_units=units))
            self.assertFalse(any(a.action == "time_rollback" for a in m_ok.authority_journal()))
            self.assertEqual(TaskStateMachine.from_json(m_ok.to_json()).state_digest(), m_ok.state_digest())

        # 2. Multi-round rollbacks, old-lease receipts, fallback UNKNOWN escalation, and authority_journal eviction!
        m_multi = TaskStateMachine("m-multi-rb", 2, config=TaskConfig(max_history_entries=4, event_debounce_ticks=0),
                                   evaluator=cont_eval)
        units_m = (_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))
        for gid in ("g1", "g2", "g3", "g4"):
            m_multi.register_goal(Goal(gid, "m-multi-rb", 2, gid, preferred_units=(10,)))

        # Round 1: tick 5 -> rollback to 2 -> recover(5) -> release L1 at tick 6 -> grant L2 at tick 6 -> evict tr!
        o1 = m_multi.propose_task(
            TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "guard"),)), commitment_ticks=1),
            _obs(5, match_id="m-multi-rb", own_units=units_m),
        )
        m_multi.step(_obs(2, match_id="m-multi-rb", own_units=units_m))
        m_multi = TaskStateMachine.from_json(m_multi.to_json(), evaluator=cont_eval)
        m_multi.recover_clock(5)
        m_multi.step(
            _obs(6, match_id="m-multi-rb", own_units=units_m),
            receipts=(HostReceipt("rel-1", "m-multi-rb", 2, 6, o1.lease.lease_id, o1.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="hold"),),
        )
        o2 = m_multi.propose_task(
            TaskProposalRequest("g2", "c2", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(10, "guard"),)), commitment_ticks=1),
            _obs(6, match_id="m-multi-rb", own_units=units_m),
        )
        m_multi.step(
            _obs(7, match_id="m-multi-rb", own_units=units_m),
            receipts=(
                HostReceipt("acc-2", "m-multi-rb", 2, 6, o2.lease.lease_id, o2.lease.grant_seq, 1,
                            ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard"),
                HostReceipt("late-1", "m-multi-rb", 2, 6, o1.lease.lease_id, o1.lease.grant_seq, 0,
                            ReceiptStatus.REVOKED, reason="late"),
            ),
        )
        for t in (8, 9, 10):
            m_multi.step(_obs(t, match_id="m-multi-rb", own_units=units_m))
            m_multi = TaskStateMachine.from_json(m_multi.to_json(), evaluator=cont_eval)

        # Round 2: tick 10 -> rollback to 3 (L2 was EXECUTING -> REVOKING) -> recover(10) -> UNKNOWN(guard, seq=0)
        # escalates L2 to UNKNOWN_HOLD -> RELEASED -> grant L3 -> evict BOTH transitions and old authority rollback!
        m_multi.step(_obs(3, match_id="m-multi-rb", own_units=units_m))
        m_multi = TaskStateMachine.from_json(m_multi.to_json(), evaluator=cont_eval)
        m_multi.recover_clock(10)
        m_multi.step(
            _obs(11, match_id="m-multi-rb", own_units=units_m),
            receipts=(HostReceipt("unk-g2", "m-multi-rb", 2, 11, o2.lease.lease_id, o2.lease.grant_seq, 0,
                                  ReceiptStatus.UNKNOWN, unit_id=10, order_verb="guard", reason="reply_timeout"),),
        )
        m_multi = TaskStateMachine.from_json(m_multi.to_json(), evaluator=cont_eval)
        self.assertEqual(m_multi.get_lease(o2.lease.lease_id).state, LeaseState.UNKNOWN_HOLD)
        m_multi.step(
            _obs(12, match_id="m-multi-rb", own_units=units_m),
            receipts=(HostReceipt("rel-2", "m-multi-rb", 2, 12, o2.lease.lease_id, o2.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="hold"),),
        )
        m_multi = TaskStateMachine.from_json(m_multi.to_json(), evaluator=cont_eval)
        o3 = m_multi.propose_task(
            TaskProposalRequest("g3", "c3", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p3", (UnitOrderSpec(10, "guard"),)), commitment_ticks=1),
            _obs(12, match_id="m-multi-rb", own_units=units_m),
        )
        self.assertTrue(o3.accepted)
        r_late2 = m_multi.step(
            _obs(13, match_id="m-multi-rb", own_units=units_m),
            receipts=(
                HostReceipt("acc-3", "m-multi-rb", 2, 12, o3.lease.lease_id, o3.lease.grant_seq, 1,
                            ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard"),
                HostReceipt("late-2", "m-multi-rb", 2, 12, o2.lease.lease_id, o2.lease.grant_seq, 0,
                            ReceiptStatus.REVOKED, reason="late"),
            ),
        )
        self.assertEqual(r_late2.rejected_receipts, (("late-2", "stale_closed_lease"),))
        for t in (14, 15, 16, 17):
            m_multi.step(_obs(t, match_id="m-multi-rb", own_units=units_m))
            m_multi = TaskStateMachine.from_json(m_multi.to_json(), evaluator=cont_eval)
        self.assertLessEqual(len(m_multi.authority_journal()), 4)
        self.assertLessEqual(len(m_multi.transitions()), 4)

        # 3. Legacy PR #131 non-self-contained rollback snapshot boundary:
        # Authentic PR #131 rollback snapshot (backward authority tick without action="time_rollback",
        # even while TIME_ROLLBACK is still in transitions) MUST be rejected on first load without
        # mutating the caller's input (never accepted only to fail later after history eviction).
        m_leg_src = TaskStateMachine("m-leg", 2, config=TaskConfig(max_history_entries=8, event_debounce_ticks=0))
        m_leg_src.register_goal(Goal("g1", "m-leg", 2, "hold1", preferred_units=(10,)))
        m_leg_src.register_goal(Goal("g2", "m-leg", 2, "hold2", preferred_units=(11,)))
        m_leg_src.propose_task(
            TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "guard"),))),
            _obs(5, match_id="m-leg", own_units=units_m),
        )
        m_leg_src.step(_obs(2, match_id="m-leg", own_units=units_m))
        m_leg_src.recover_clock(5)
        m_leg_src.propose_task(
            TaskProposalRequest("g2", "c2", (11,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(11, "guard"),))),
            _obs(6, match_id="m-leg", own_units=units_m),
        )
        legacy_snap = copy.deepcopy(m_leg_src.to_dict())
        # Remove the new action="time_rollback" entry and compact authority seqs to match exact PR #131 format!
        legacy_snap["body"]["authority_journal"] = [
            rec for rec in legacy_snap["body"]["authority_journal"] if rec["action"] != "time_rollback"
        ]
        for new_seq, rec in enumerate(legacy_snap["body"]["authority_journal"], start=1):
            rec["seq"] = new_seq
        legacy_snap["body"]["authority_seq"] = len(legacy_snap["body"]["authority_journal"])
        legacy_snap["body"]["leases"][0]["revoke_seq"] = 2
        legacy_snap["body"]["leases"][1]["grant_seq"] = 3
        legacy_snap["body"]["tasks"][1]["active_lease_grant_seq"] = 3
        _rehash(legacy_snap)
        legacy_snap_before = copy.deepcopy(legacy_snap)
        with self.assertRaisesRegex(
            ValueError,
            r"legacy rollback snapshot without self-contained time_rollback authority record is unsupported",
        ):
            TaskStateMachine.from_dict(legacy_snap)
        self.assertEqual(legacy_snap, legacy_snap_before)
        with self.assertRaisesRegex(
            ValueError,
            r"legacy rollback snapshot without self-contained time_rollback authority record is unsupported",
        ):
            TaskStateMachine.from_json(json.dumps(legacy_snap))

        # Tampered variants of legacy rollback snapshot must still fail with their exact tamper errors
        leg_cross_seat = copy.deepcopy(legacy_snap)
        leg_cross_seat["body"]["authority_journal"][1]["seat"] = 6
        with self.assertRaisesRegex(ValueError, r"seat/match mismatch"):
            TaskStateMachine.from_dict(_rehash(leg_cross_seat))

        leg_cross_task = copy.deepcopy(legacy_snap)
        leg_cross_task["body"]["authority_journal"][1]["task_id"] = leg_cross_task["body"]["tasks"][1]["task_id"]
        with self.assertRaisesRegex(ValueError, r"task/unit mismatch"):
            TaskStateMachine.from_dict(_rehash(leg_cross_task))

        leg_bad_state = copy.deepcopy(legacy_snap)
        leg_bad_state["body"]["tasks"][0]["state"] = "abandoned"
        leg_bad_state["body"]["tasks"][0]["last_reason"] = "manual"
        with self.assertRaisesRegex(ValueError, r"non-monotonic transition tick without rollback"):
            TaskStateMachine.from_dict(_rehash(leg_bad_state))

        # Simultaneous 4-task rollback with max_history_entries=4 evicts the new time_rollback header
        # immediately while leaving a monotonic tick-2 journal; current version MUST still recover cleanly!
        m_burst4 = TaskStateMachine("m-burst4", 2, config=TaskConfig(max_history_entries=4, event_debounce_ticks=0),
                                    evaluator=cont_eval)
        units4 = tuple(_unit(10 + i, order_verb="guard") for i in range(4))
        for i in range(4):
            m_burst4.register_goal(Goal(f"gb{i}", "m-burst4", 2, f"hold{i}", preferred_units=(10 + i,)))
            ob = m_burst4.propose_task(
                TaskProposalRequest(f"gb{i}", f"c{i}", (10 + i,), LeaseKind.SQUAD,
                                    PlanCandidate(f"p{i}", (UnitOrderSpec(10 + i, "guard"),)), commitment_ticks=1),
                _obs(5, match_id="m-burst4", own_units=units4),
            )
            self.assertTrue(ob.accepted)
        rb4 = m_burst4.step(_obs(2, match_id="m-burst4", own_units=units4))
        self.assertTrue(rb4.clock_rollback)
        self.assertFalse(any(a.action == "time_rollback" for a in m_burst4.authority_journal()))
        self.assertEqual([a.tick for a in m_burst4.authority_journal()], [2, 2, 2, 2])
        self.assertEqual(TaskStateMachine.from_json(m_burst4.to_json()).state_digest(), m_burst4.state_digest())

        # 4. Strict negative controls (re-sealed tampering & fake rollbacks MUST all be rejected!)
        # Build a clean monotonic snapshot (with revoke + release + second active task) for tampering
        m_base = TaskStateMachine("m-neg", 2, config=TaskConfig(max_history_entries=16, event_debounce_ticks=0))
        m_base.register_goal(Goal("g1", "m-neg", 2, "hold1", preferred_units=(10,)))
        m_base.register_goal(Goal("g2", "m-neg", 2, "hold2", preferred_units=(11,)))
        ob1 = m_base.propose_task(
            TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                PlanCandidate("p1", (UnitOrderSpec(10, "guard"),))),
            _obs(5, match_id="m-neg", own_units=units_m),
        )
        m_base.request_revoke(ob1.lease.lease_id, tick=6, reason="manual_stop")
        m_base.step(
            _obs(7, match_id="m-neg", own_units=units_m),
            receipts=(HostReceipt("r-neg-rel", "m-neg", 2, 7, ob1.lease.lease_id, ob1.lease.grant_seq, 0,
                                  ReceiptStatus.RELEASED, reason="hold"),),
        )
        ob2 = m_base.propose_task(
            TaskProposalRequest("g2", "c2", (11,), LeaseKind.SQUAD,
                                PlanCandidate("p2", (UnitOrderSpec(11, "guard"),))),
            _obs(8, match_id="m-neg", own_units=units_m),
        )
        _confirm(m_base, ob2, tick=8, receipt_id="r-neg-acc2", obs=_obs(8, match_id="m-neg", own_units=units_m))
        base_snap = m_base.to_dict()

        # Neg A: Direct backward authority tick without rollback proof
        bad_a = copy.deepcopy(base_snap)
        bad_a["body"]["authority_journal"][1]["tick"] = 2
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_a))

        # Neg B: Forged reason="time_rollback" on revoke without rollback proof
        bad_b = copy.deepcopy(base_snap)
        bad_b["body"]["authority_journal"][1]["tick"] = 2
        bad_b["body"]["authority_journal"][1]["reason"] = "time_rollback"
        bad_b["body"]["leases"][0]["revoke_reason"] = "time_rollback"
        bad_b["body"]["tasks"][0]["state"] = "invalidated"
        bad_b["body"]["tasks"][0]["last_reason"] = "time_rollback"
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_b))

        # Neg C: Deleting time_rollback proof from a post-eviction rollback snapshot -> rejected!
        m_ev = TaskStateMachine("m-ev", 2, config=TaskConfig(max_history_entries=4, event_debounce_ticks=0),
                                evaluator=cont_eval)
        m_ev.register_goal(Goal("g1", "m-ev", 2, "h1", preferred_units=(10,)))
        m_ev.register_goal(Goal("g2", "m-ev", 2, "h2", preferred_units=(11,)))
        m_ev.propose_task(TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                              PlanCandidate("p1", (UnitOrderSpec(10, "guard"),)), commitment_ticks=1),
                          _obs(5, match_id="m-ev", own_units=units_m))
        m_ev.step(_obs(2, match_id="m-ev", own_units=units_m))
        m_ev.recover_clock(5)
        oe2 = m_ev.propose_task(TaskProposalRequest("g2", "c2", (11,), LeaseKind.SQUAD,
                                                    PlanCandidate("p2", (UnitOrderSpec(11, "guard"),)), commitment_ticks=1),
                                _obs(6, match_id="m-ev", own_units=units_m))
        m_ev.step(_obs(6, match_id="m-ev", own_units=units_m),
                  receipts=(HostReceipt("r-ev2", "m-ev", 2, 6, oe2.lease.lease_id, oe2.lease.grant_seq, 1,
                                        ReceiptStatus.ACCEPTED, unit_id=11, order_verb="guard"),))
        for t in (7, 8):
            m_ev.step(_obs(t, match_id="m-ev", own_units=units_m))
        ev_snap = m_ev.to_dict()
        bad_c = copy.deepcopy(ev_snap)
        bad_c["body"]["authority_journal"] = [r for r in bad_c["body"]["authority_journal"] if r["action"] != "time_rollback"]
        for i, r in enumerate(bad_c["body"]["authority_journal"], start=1):
            r["seq"] = i
        bad_c["body"]["authority_seq"] = len(bad_c["body"]["authority_journal"])
        bad_c["body"]["leases"][0]["revoke_seq"] = 2
        bad_c["body"]["leases"][1]["grant_seq"] = 3
        bad_c["body"]["tasks"][1]["active_lease_grant_seq"] = 3
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_c))

        # Neg D: Orphan/dangling fake time_rollback authority record at end of monotonic journal
        bad_d = copy.deepcopy(base_snap)
        bad_d["body"]["authority_seq"] += 1
        bad_d["body"]["authority_journal"].append({
            "seq": bad_d["body"]["authority_seq"],
            "tick": 2,
            "match_id": "m-neg",
            "seat": 2,
            "lease_id": None,
            "task_id": None,
            "action": "time_rollback",
            "unit_ids": [],
            "reason": "clock_rollback:8->2",
        })
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_d))

        # Neg E: Forged time_rollback with invalid reason / to >= from / from > last_tick / lease_id set
        for mut in (
            lambda r: r.__setitem__("reason", "clock_rollback:2->5"),
            lambda r: r.__setitem__("reason", "clock_rollback:99->2"),
            lambda r: r.__setitem__("reason", "fake_reason"),
            lambda r: r.__setitem__("tick", 3),
            lambda r: r.__setitem__("lease_id", 1),
            lambda r: r.__setitem__("unit_ids", [10]),
        ):
            bad_e = copy.deepcopy(ev_snap)
            mut(bad_e["body"]["authority_journal"][1])
            self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_e))

        # Neg F: Forged time_rollback paired with non-INVALIDATED task (e.g. ABANDONED) -> rejected!
        bad_f = copy.deepcopy(ev_snap)
        bad_f["body"]["tasks"][0]["state"] = "abandoned"
        bad_f["body"]["tasks"][0]["last_reason"] = "manual"
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_f))

        # Neg G: Tampered post-rollback grant tick lowered below high-water mark (4 < 5, even though 4 > 2!)
        bad_g = copy.deepcopy(ev_snap)
        bad_g["body"]["authority_journal"][3]["tick"] = 4
        bad_g["body"]["leases"][1]["granted_tick"] = 4
        bad_g["body"]["tasks"][1]["created_tick"] = 4
        bad_g["body"]["tasks"][1]["current_action"]["proposed_tick"] = 4
        bad_g["body"]["tasks"][1]["current_action"]["confirmed_tick"] = 4
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_g))

        # Neg H: Fake TIME_ROLLBACK transition with to >= from OR appended while an ACTIVE lease exists!
        bad_h1 = copy.deepcopy(base_snap)
        bad_h1["body"]["transition_seq"] += 1
        bad_h1["body"]["transitions"].append({
            "seq": bad_h1["body"]["transition_seq"],
            "tick": 2,
            "match_id": "m-neg",
            "seat": 2,
            "kind": "time_rollback",
            "task_id": None,
            "lease_id": None,
            "from_state": "8",
            "to_state": "2",
            "reason": "clock_moved_backwards",
            "event_ids": [],
        })
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_h1))

        bad_h2 = copy.deepcopy(base_snap)
        bad_h2["body"]["transition_seq"] += 1
        bad_h2["body"]["transitions"].append({
            "seq": bad_h2["body"]["transition_seq"],
            "tick": 8,
            "match_id": "m-neg",
            "seat": 2,
            "kind": "time_rollback",
            "task_id": None,
            "lease_id": None,
            "from_state": "8",
            "to_state": "9",
            "reason": "clock_moved_backwards",
            "event_ids": [],
        })
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_h2))

        # Neg I: Cross-seat time_rollback authority record spliced into seat 2 snapshot -> rejected!
        bad_i = copy.deepcopy(ev_snap)
        bad_i["body"]["authority_journal"][1]["seat"] = 6
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_i))

        # Neg J: Cross-task mismatch on rollback authority record -> rejected!
        bad_j = copy.deepcopy(ev_snap)
        bad_j["body"]["authority_journal"][2]["task_id"] = bad_j["body"]["tasks"][1]["task_id"]
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_j))

        # Neg K: Forged time_rollback excusing a backward GRANT tick -> rejected!
        bad_k = copy.deepcopy(base_snap)
        bad_k["body"]["authority_journal"].insert(1, {
            "seq": 2,
            "tick": 2,
            "match_id": "m-neg",
            "seat": 2,
            "lease_id": None,
            "task_id": None,
            "action": "time_rollback",
            "unit_ids": [],
            "reason": "clock_rollback:5->2",
        })
        for i, r in enumerate(bad_k["body"]["authority_journal"], start=1):
            r["seq"] = i
        bad_k["body"]["authority_seq"] = len(bad_k["body"]["authority_journal"])
        bad_k["body"]["leases"][0]["revoke_seq"] = 3
        bad_k["body"]["leases"][1]["grant_seq"] = 5
        bad_k["body"]["tasks"][1]["active_lease_grant_seq"] = 5
        bad_k["body"]["authority_journal"][4]["tick"] = 2
        bad_k["body"]["leases"][1]["granted_tick"] = 2
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_k))

        # Neg L: Forged time_rollback while an earlier pre-rollback lease remains ACTIVE -> rejected!
        m_two = TaskStateMachine("m-two-neg", 2, config=TaskConfig(max_history_entries=16))
        m_two.register_goal(Goal("g1", "m-two-neg", 2, "h1", preferred_units=(10,)))
        m_two.register_goal(Goal("g2", "m-two-neg", 2, "h2", preferred_units=(11,)))
        ot1 = m_two.propose_task(TaskProposalRequest("g1", "c1", (10,), LeaseKind.SQUAD,
                                                     PlanCandidate("p1", (UnitOrderSpec(10, "guard"),))),
                                 _obs(5, match_id="m-two-neg", own_units=units_m))
        m_two.propose_task(TaskProposalRequest("g2", "c2", (11,), LeaseKind.SQUAD,
                                               PlanCandidate("p2", (UnitOrderSpec(11, "guard"),))),
                           _obs(5, match_id="m-two-neg", own_units=units_m))
        m_two.step(_obs(2, match_id="m-two-neg", own_units=units_m))
        bad_l = copy.deepcopy(m_two.to_dict())
        # Forgedly restore earlier task-1 / lease-1 to ACTIVE/PROPOSED while keeping rollback proof for task-2!
        bad_l["body"]["clock_fault"] = False
        bad_l["body"]["leases"][0]["state"] = "active"
        bad_l["body"]["leases"][0]["revoke_seq"] = None
        bad_l["body"]["leases"][0]["revoke_reason"] = ""
        bad_l["body"]["tasks"][0]["state"] = "proposed"
        bad_l["body"]["tasks"][0]["last_reason"] = "proposed"
        # Drop lease-1's rollback authority record & renumber remaining
        bad_l["body"]["authority_journal"] = [
            r for r in bad_l["body"]["authority_journal"]
            if not (r["lease_id"] == ot1.lease.lease_id and r["action"] == "unknown_hold")
        ]
        for i, r in enumerate(bad_l["body"]["authority_journal"], start=1):
            r["seq"] = i
        bad_l["body"]["authority_seq"] = len(bad_l["body"]["authority_journal"])
        bad_l["body"]["leases"][1]["revoke_seq"] = bad_l["body"]["authority_seq"]
        bad_l["body"]["transitions"] = [
            tr for tr in bad_l["body"]["transitions"]
            if tr["kind"] != "time_rollback" and tr["reason"] != "time_rollback"
        ]
        for i, tr in enumerate(bad_l["body"]["transitions"], start=1):
            tr["seq"] = i
        bad_l["body"]["transition_seq"] = len(bad_l["body"]["transitions"])
        self.assertRaises(ValueError, TaskStateMachine.from_dict, _rehash(bad_l))

    def test_unmodified_pr131_legacy_rollback_rejection_and_monotonic_continuation(self):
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

        mod_name = "_test_unmodified_pr131_task_model"
        tm131 = types.ModuleType(mod_name)
        sys.modules[mod_name] = tm131
        try:
            exec(compile(proc.stdout, f"{pr131_commit}:tools/task_model.py", "exec"), tm131.__dict__)

            def _obs131(tick: int, mid: str, units=None):
                if units is None:
                    units = (
                        tm131.ObservedOwnUnit(10, "knight", (10.0, 10.0), 100.0, 100.0, order_verb="guard"),
                        tm131.ObservedOwnUnit(11, "knight", (11.0, 10.0), 100.0, 100.0, order_verb="guard"),
                    )
                return tm131.SeatObservation(match_id=mid, seat=2, tick=tick, own_units=units)

            cont_eval = _FnEvaluator(lambda ctx: EvaluationDecision(
                kind=DecisionKind.CONTINUE,
                commitment_ticks=1,
                progress_metric=float(ctx.observation.tick),
            ))
            units_new = (_unit(10, order_verb="guard"), _unit(11, order_verb="guard"))

            for cap, end_tick in ((4, 10), (256, 262)):
                # A. Real unmodified PR #131 non-self-contained rollback snapshots:
                # 1) PROPOSED -> rollback (action="unknown_hold")
                # 2) Post-recover_clock + new proposal while TIME_ROLLBACK is still in transitions
                # 3) EXECUTING -> rollback (action="revoke")
                # 4) require_host_release_ack=False -> rollback (action="invalidate")
                mid_rb = f"pr131-rb-cap-{cap}"
                m131 = tm131.TaskStateMachine(
                    mid_rb, 2, config=tm131.TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
                )
                m131.register_goal(tm131.Goal("g1", mid_rb, 2, "hold1", preferred_units=(10,)))
                m131.register_goal(tm131.Goal("g2", mid_rb, 2, "hold2", preferred_units=(11,)))
                o1 = m131.propose_task(
                    tm131.TaskProposalRequest(
                        "g1", "c1", (10,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p1", (tm131.UnitOrderSpec(10, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs131(5, mid_rb),
                )
                self.assertTrue(o1.accepted)
                rb = m131.step(_obs131(2, mid_rb))
                self.assertTrue(rb.clock_rollback)
                snap_rb_hold = m131.to_dict()
                # Verify PR #131 itself recovers this authentic snapshot
                self.assertEqual(tm131.TaskStateMachine.from_dict(snap_rb_hold).state_digest(), snap_rb_hold["sha256"])

                # Also advance PR #131 past recover_clock + new proposal (TIME_ROLLBACK still present)
                m131_post = tm131.TaskStateMachine.from_dict(snap_rb_hold)
                m131_post.recover_clock(5)
                o2_131 = m131_post.propose_task(
                    tm131.TaskProposalRequest(
                        "g2", "c2", (11,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p2", (tm131.UnitOrderSpec(11, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs131(6, mid_rb),
                )
                self.assertTrue(o2_131.accepted)
                snap_rb_post = m131_post.to_dict()
                self.assertEqual(tm131.TaskStateMachine.from_dict(snap_rb_post).state_digest(), snap_rb_post["sha256"])

                # EXECUTING -> rollback (action="revoke")
                mid_exec_rb = f"pr131-exec-rb-cap-{cap}"
                m131_ex = tm131.TaskStateMachine(
                    mid_exec_rb, 2, config=tm131.TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
                )
                m131_ex.register_goal(tm131.Goal("g1", mid_exec_rb, 2, "hold1", preferred_units=(10,)))
                o_ex = m131_ex.propose_task(
                    tm131.TaskProposalRequest(
                        "g1", "c1", (10,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p1", (tm131.UnitOrderSpec(10, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs131(5, mid_exec_rb),
                )
                m131_ex.step(
                    _obs131(5, mid_exec_rb),
                    receipts=(tm131.HostReceipt(
                        "acc-ex", mid_exec_rb, 2, 5, o_ex.lease.lease_id, o_ex.lease.grant_seq, 1,
                        tm131.ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard",
                    ),),
                )
                m131_ex.step(_obs131(2, mid_exec_rb))
                snap_rb_revoke = m131_ex.to_dict()
                self.assertEqual(
                    tm131.TaskStateMachine.from_dict(snap_rb_revoke).state_digest(),
                    snap_rb_revoke["sha256"],
                )

                # require_host_release_ack=False -> rollback (action="invalidate")
                mid_inv_rb = f"pr131-inv-rb-cap-{cap}"
                m131_inv = tm131.TaskStateMachine(
                    mid_inv_rb,
                    2,
                    config=tm131.TaskConfig(
                        max_history_entries=cap,
                        event_debounce_ticks=0,
                        require_host_release_ack=False,
                    ),
                )
                m131_inv.register_goal(tm131.Goal("g1", mid_inv_rb, 2, "hold1", preferred_units=(10,)))
                o_inv = m131_inv.propose_task(
                    tm131.TaskProposalRequest(
                        "g1", "c1", (10,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p1", (tm131.UnitOrderSpec(10, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs131(5, mid_inv_rb),
                )
                m131_inv.step(
                    _obs131(5, mid_inv_rb),
                    receipts=(tm131.HostReceipt(
                        "acc-inv", mid_inv_rb, 2, 5, o_inv.lease.lease_id, o_inv.lease.grant_seq, 1,
                        tm131.ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard",
                    ),),
                )
                m131_inv.step(_obs131(2, mid_inv_rb))
                snap_rb_inv = m131_inv.to_dict()
                self.assertEqual(tm131.TaskStateMachine.from_dict(snap_rb_inv).state_digest(), snap_rb_inv["sha256"])

                for snap_legacy in (snap_rb_hold, snap_rb_post, snap_rb_revoke, snap_rb_inv):
                    snap_copy = copy.deepcopy(snap_legacy)
                    with self.assertRaisesRegex(
                        ValueError,
                        r"legacy rollback snapshot without self-contained time_rollback authority record is unsupported",
                    ):
                        TaskStateMachine.from_dict(snap_legacy)
                    self.assertEqual(snap_legacy, snap_copy)
                    with self.assertRaisesRegex(
                        ValueError,
                        r"legacy rollback snapshot without self-contained time_rollback authority record is unsupported",
                    ):
                        TaskStateMachine.from_json(json.dumps(snap_legacy))

                # Also: cap=4 clock_fault_active steps evicting TIME_ROLLBACK(5->2) inside PR #131 itself
                if cap == 4:
                    m131_cf = tm131.TaskStateMachine.from_dict(snap_rb_hold)
                    for _ in range(4):
                        m131_cf.step(_obs131(6, mid_rb))
                    snap_cf_evicted = m131_cf.to_dict()
                    self.assertEqual(
                        tm131.TaskStateMachine.from_dict(snap_cf_evicted).state_digest(),
                        snap_cf_evicted["sha256"],
                    )
                    cf_copy = copy.deepcopy(snap_cf_evicted)
                    with self.assertRaises(ValueError):
                        TaskStateMachine.from_dict(snap_cf_evicted)
                    self.assertEqual(snap_cf_evicted, cf_copy)

                # B. Real unmodified PR #131 normal monotonic snapshots MUST remain accepted and
                # continuously recoverable across eviction, new rollbacks, and delayed old receipts!
                mid_mono = f"pr131-mono-cap-{cap}"
                m131_ok = tm131.TaskStateMachine(
                    mid_mono, 2, config=tm131.TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
                )
                m131_ok.register_goal(tm131.Goal("g1", mid_mono, 2, "hold1", preferred_units=(10,)))
                m131_ok.register_goal(tm131.Goal("g2", mid_mono, 2, "hold2", preferred_units=(11,)))
                o_ok = m131_ok.propose_task(
                    tm131.TaskProposalRequest(
                        "g1", "c1", (10,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p1", (tm131.UnitOrderSpec(10, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs131(5, mid_mono),
                )
                # Include a competing denial record too (normal monotonic non-rollback history)
                deny_ok = m131_ok.propose_task(
                    tm131.TaskProposalRequest(
                        "g2", "c2", (10,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p2", (tm131.UnitOrderSpec(10, "guard"),)),
                    ),
                    _obs131(5, mid_mono),
                )
                self.assertFalse(deny_ok.accepted)
                m131_ok.step(
                    _obs131(6, mid_mono),
                    receipts=(tm131.HostReceipt(
                        "acc-ok", mid_mono, 2, 5, o_ok.lease.lease_id, o_ok.lease.grant_seq, 1,
                        tm131.ReceiptStatus.ACCEPTED, unit_id=10, order_verb="guard",
                    ),),
                )
                snap_mono = m131_ok.to_dict()
                restored_mono = TaskStateMachine.from_dict(snap_mono, evaluator=cont_eval)
                self.assertEqual(restored_mono.state_digest(), snap_mono["sha256"])

                # Continue in current version through eviction AND a new self-contained rollback!
                check_ticks = set(range(7, end_tick + 1)) if cap <= 8 else {7, 8, 258, 259, end_tick}
                for t in range(7, end_tick + 1):
                    restored_mono.step(_obs(t, match_id=mid_mono, own_units=units_new))
                    if t in check_ticks:
                        restored_mono = TaskStateMachine.from_json(restored_mono.to_json(), evaluator=cont_eval)
                rb_new = restored_mono.step(_obs(3, match_id=mid_mono, own_units=units_new))
                self.assertTrue(rb_new.clock_rollback)
                self.assertTrue(any(a.action == "time_rollback" for a in rb_new.authority_records))
                restored_mono = TaskStateMachine.from_json(restored_mono.to_json(), evaluator=cont_eval)
                restored_mono.recover_clock(end_tick)
                restored_mono.step(
                    _obs(end_tick + 1, match_id=mid_mono, own_units=units_new),
                    receipts=(HostReceipt(
                        "rel-ok", mid_mono, 2, end_tick + 1, o_ok.lease.lease_id, o_ok.lease.grant_seq, 0,
                        ReceiptStatus.RELEASED, reason="hold",
                    ),),
                )
                o_after = restored_mono.propose_task(
                    TaskProposalRequest(
                        "g2", "c2", (11,), LeaseKind.SQUAD,
                        PlanCandidate("p2", (UnitOrderSpec(11, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs(end_tick + 1, match_id=mid_mono, own_units=units_new),
                )
                self.assertTrue(o_after.accepted)
                r_after = restored_mono.step(
                    _obs(end_tick + 2, match_id=mid_mono, own_units=units_new),
                    receipts=(
                        HostReceipt("acc-after", mid_mono, 2, end_tick + 1, o_after.lease.lease_id,
                                    o_after.lease.grant_seq, 1, ReceiptStatus.ACCEPTED,
                                    unit_id=11, order_verb="guard"),
                        HostReceipt("late-old", mid_mono, 2, end_tick + 1, o_ok.lease.lease_id,
                                    o_ok.lease.grant_seq, 0, ReceiptStatus.REVOKED, reason="late"),
                    ),
                )
                self.assertEqual(r_after.rejected_receipts, (("late-old", "stale_closed_lease"),))
                for t in range(end_tick + 3, end_tick + 8):
                    restored_mono.step(_obs(t, match_id=mid_mono, own_units=units_new))
                    restored_mono = TaskStateMachine.from_json(restored_mono.to_json(), evaluator=cont_eval)

                # C. Safe monotonic-journal PR #131 rollback snapshots (e.g. idle rollback OR
                # grant@1 -> step@5 -> rollback 5->2 where authority ticks [1, 2] are already monotonic)
                # remain accepted AND continuously recoverable past TIME_ROLLBACK eviction!
                mid_idle = f"pr131-idle-rb-cap-{cap}"
                m131_idle = tm131.TaskStateMachine(
                    mid_idle, 2, config=tm131.TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
                )
                m131_idle.register_goal(tm131.Goal("g1", mid_idle, 2, "hold1", preferred_units=(10,)))
                m131_idle.step(_obs131(5, mid_idle))
                m131_idle.step(_obs131(2, mid_idle))
                snap_idle = m131_idle.to_dict()
                r_idle = TaskStateMachine.from_dict(snap_idle, evaluator=cont_eval)
                self.assertEqual(r_idle.state_digest(), snap_idle["sha256"])
                r_idle.recover_clock(5)
                o_idle = r_idle.propose_task(
                    TaskProposalRequest(
                        "g1", "c1", (10,), LeaseKind.SQUAD,
                        PlanCandidate("p1", (UnitOrderSpec(10, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs(6, match_id=mid_idle, own_units=units_new),
                )
                r_idle.step(
                    _obs(6, match_id=mid_idle, own_units=units_new),
                    receipts=(HostReceipt("acc-idle", mid_idle, 2, 6, o_idle.lease.lease_id,
                                          o_idle.lease.grant_seq, 1, ReceiptStatus.ACCEPTED,
                                          unit_id=10, order_verb="guard"),),
                )
                for t in range(7, end_tick + 1):
                    r_idle.step(_obs(t, match_id=mid_idle, own_units=units_new))
                    if t in check_ticks:
                        r_idle = TaskStateMachine.from_json(r_idle.to_json(), evaluator=cont_eval)
                self.assertFalse(any(tr.kind == TransitionKind.TIME_ROLLBACK for tr in r_idle.transitions()))

                mid_ma = f"pr131-monoauth-rb-cap-{cap}"
                m131_ma = tm131.TaskStateMachine(
                    mid_ma, 2, config=tm131.TaskConfig(max_history_entries=cap, event_debounce_ticks=0)
                )
                m131_ma.register_goal(tm131.Goal("g1", mid_ma, 2, "hold1", preferred_units=(10,)))
                m131_ma.register_goal(tm131.Goal("g2", mid_ma, 2, "hold2", preferred_units=(11,)))
                o_ma1 = m131_ma.propose_task(
                    tm131.TaskProposalRequest(
                        "g1", "c1", (10,), tm131.LeaseKind.SQUAD,
                        tm131.PlanCandidate("p1", (tm131.UnitOrderSpec(10, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs131(1, mid_ma),
                )
                m131_ma.step(
                    _obs131(1, mid_ma),
                    receipts=(tm131.HostReceipt("acc-ma1", mid_ma, 2, 1, o_ma1.lease.lease_id,
                                                o_ma1.lease.grant_seq, 1, tm131.ReceiptStatus.ACCEPTED,
                                                unit_id=10, order_verb="guard"),),
                )
                m131_ma.step(_obs131(5, mid_ma))
                m131_ma.step(_obs131(2, mid_ma))
                snap_ma = m131_ma.to_dict()
                r_ma = TaskStateMachine.from_dict(snap_ma, evaluator=cont_eval)
                self.assertEqual(r_ma.state_digest(), snap_ma["sha256"])
                r_ma.recover_clock(5)
                o_ma2 = r_ma.propose_task(
                    TaskProposalRequest(
                        "g2", "c2", (11,), LeaseKind.SQUAD,
                        PlanCandidate("p2", (UnitOrderSpec(11, "guard"),)),
                        lease_ttl_ticks=350, deadline_ticks=350, commitment_ticks=1,
                    ),
                    _obs(6, match_id=mid_ma, own_units=units_new),
                )
                r_ma.step(
                    _obs(6, match_id=mid_ma, own_units=units_new),
                    receipts=(HostReceipt("acc-ma2", mid_ma, 2, 6, o_ma2.lease.lease_id,
                                          o_ma2.lease.grant_seq, 1, ReceiptStatus.ACCEPTED,
                                          unit_id=11, order_verb="guard"),),
                )
                for t in range(7, end_tick + 1):
                    r_ma.step(_obs(t, match_id=mid_ma, own_units=units_new))
                    if t in check_ticks:
                        r_ma = TaskStateMachine.from_json(r_ma.to_json(), evaluator=cont_eval)
                self.assertFalse(any(tr.kind == TransitionKind.TIME_ROLLBACK for tr in r_ma.transitions()))
        finally:
            sys.modules.pop(mod_name, None)


if __name__ == "__main__":
    unittest.main()
