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

        # Valid receipt followed by exact duplicate receipt_id -> duplicate ignored cleanly
        good_rc = HostReceipt("rc-ok", "m1", 2, 6, out.lease.lease_id, out.lease.grant_seq, 1,
                              ReceiptStatus.ACCEPTED, unit_id=10)
        res_ok = m.step(_obs(6, own_units=(_unit(10, order_verb="guard"),)), receipts=(good_rc, good_rc))
        self.assertEqual(res_ok.ignored_duplicate_receipt_ids, ("rc-ok",))
        self.assertEqual(m.get_task(out.task.task_id).state, TaskState.EXECUTING)

        # Unexpected ACCEPTED with different receipt_id after already confirmed -> fail-closed UNKNOWN_HOLD!
        bogus_rc = HostReceipt("rc-bogus", "m1", 2, 6, out.lease.lease_id, out.lease.grant_seq, 1,
                               ReceiptStatus.ACCEPTED, unit_id=10)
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


if __name__ == "__main__":
    unittest.main()
