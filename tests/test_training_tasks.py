"""Pure standard-library unit & boundary tests for training.tasks (T5 preparation).

Requires ZERO ``sim``, ``tools.command_control``, ``training.loop``, ``numpy``, or ``torch``
dependencies. Verifies:
- AST isolation: core ``training/tasks/{__init__,schema,progress,menu,scorers,evidence,controller}.py``
  contain zero forbidden imports and zero private-attribute bypasses on ``tools.task_model``
  or ``tools.task_host_adapter``.
- Independent squad-level candidate menus, legal masks, features, and decisions for the
  same goal type (both with a shared scorer and with independent per-squad scorers).
- Event-driven re-comparison vs low-frequency periodic review trigger classification.
- Persistent task intent and zero duplicate orders on CONTINUE (including UNDER_ATTACK).
- Duplicate and out-of-order event resilience (zero decision jitter, identical moment_id).
- Observation changes updating legal masks, features, and decisions dynamically.
- Resume legality: uncleared cause masks out & blocks old route/plan, allows safe distinct
  alternative detour, and allows fresh re-comparison & new lease grant_seq after clearance.
- Fail-closed guards returning to base on: no legal candidates, expired/missing/mismatched
  lease, vanished/expired goal, unavailable units, NaN/Inf/non-numeric/wrong-length scores,
  illegal masked selection, scorer exception, disallowed trained-weight claims, tick &
  time_ms clock rollback.
- Strict 5-layer evidence separation (static suggestion, action request, host acceptance,
  state transition, observed effect + causal boundary), including unexecuted proposals,
  host rejection, host unknown, contention, and control loss.
- Save/restore serialization (to_dict/from_dict, to_json/from_json) deterministic equivalence
  and fail-closed tamper/mismatch rejection.
- Same-match different seats, different matches (match_generation), and hidden opponent
  state invariance (zero referee G channel).
- Queue lease task decision moments.
- Unchanged frozen ``training/loop`` protocol/identity fingerprints.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import json
from pathlib import Path
import unittest

import training.tasks as tt
from tools.task_host_adapter import (
    HostRawSnapshot,
    ObservationSource,
    RawContactSample,
    RawOwnUnitSample,
)
from tools.task_model import (
    DecisionKind,
    EventKind,
    Goal,
    GoalState,
    HostReceipt,
    LeaseKind,
    LeaseState,
    ObservedContact,
    ObservedOwnUnit,
    ReceiptStatus,
    SeatObservation,
    TaskConfig,
    TaskEvent,
    TaskState,
    TransitionKind,
    UnitOrderSpec,
)
from training.tasks import (
    CANDIDATE_SLOTS,
    FORMAL_TACTICAL_Q_LABELS,
    LIVE_HOST_VERIFIED,
    USES_TRAINED_WEIGHTS,
    AcceptanceProvenance,
    BaseYieldBaselineScorer,
    CausalAttributionStatus,
    CausalBoundary,
    ContinueHoldBaselineScorer,
    DeterministicFeatureScorer,
    ForcedCandidateScorer,
    ObservedEffectRecord,
    ScorerOutput,
    SeatTaskDecisionController,
    TaskDecisionMoment,
    TaskMenuConfig,
    TriggerKind,
    select_with_guards,
)


def _unit(
    uid: int,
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
        unit_id=uid,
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
    own_units: tuple[ObservedOwnUnit, ...],
    visible_contacts: tuple[ObservedContact, ...] = (),
    memory_contacts: tuple[ObservedContact, ...] = (),
    active_hazards: tuple[str, ...] = (),
    cleared_causes: tuple[str, ...] = (),
    stock: tuple[int, int, int, int] = (200, 200, 100, 0),
) -> SeatObservation:
    return SeatObservation(
        match_id=match_id,
        seat=seat,
        tick=tick,
        hz=4,
        own_units=own_units,
        visible_contacts=visible_contacts,
        memory_contacts=memory_contacts,
        allies=(seat,),
        stock=stock,
        pop=10,
        pop_limit=20,
        active_hazards=active_hazards,
        cleared_causes=cleared_causes,
    )


def _accept_receipts(
    ctrl: SeatTaskDecisionController,
    proposals,
    *,
    tick: int,
    prefix: str = "rc",
) -> tuple[HostReceipt, ...]:
    out = []
    idx = 0
    for prop in proposals:
        for order in prop.orders:
            idx += 1
            out.append(HostReceipt(
                receipt_id=f"{prefix}-{tick}-{prop.proposal_id}-{idx}",
                match_id=ctrl.match_id,
                seat=ctrl.seat,
                tick=tick,
                lease_id=prop.lease_id,
                lease_grant_seq=prop.lease_grant_seq,
                command_seq=prop.command_seq,
                status=ReceiptStatus.ACCEPTED,
                unit_id=order.unit_id,
                order_verb=order.verb,
                action_id=prop.action_id,
            ))
    return tuple(out)


def _submit_and_accept(ctrl: SeatTaskDecisionController, proposals, *, tick: int) -> tuple[HostReceipt, ...]:
    """Record the proposals as handed to the host, then return the host's exact acceptances."""
    marked = ctrl.mark_proposals_submitted([p.proposal_id for p in proposals])
    assert len(marked) == len(proposals)
    return _accept_receipts(ctrl, proposals, tick=tick)


def _release_receipts(
    ctrl: SeatTaskDecisionController,
    directives,
    *,
    tick: int,
    prefix: str = "rel",
) -> tuple[HostReceipt, ...]:
    out = []
    for idx, d in enumerate(directives, 1):
        if d.directive_kind == "revoke":
            out.append(HostReceipt(
                receipt_id=f"{prefix}-{tick}-{d.lease_id}-{idx}",
                match_id=ctrl.match_id,
                seat=ctrl.seat,
                tick=tick,
                lease_id=d.lease_id,
                lease_grant_seq=d.grant_seq,
                command_seq=0,
                status=ReceiptStatus.RELEASED,
                reason="hold",
            ))
    return tuple(out)


class _FaultyScorer:
    scorer_version = "v1"

    def __init__(self, mode: str, *, trained: bool = False) -> None:
        self.mode = mode
        self.scorer_id = f"test.faulty.{mode}"
        self.uses_trained_weights = trained

    def score(self, moment: TaskDecisionMoment):
        if self.mode == "exception":
            raise RuntimeError("boom")
        if self.mode == "wrong_type":
            return {"not": "ScorerOutput"}
        if self.mode == "nan":
            return ScorerOutput(scores=[float("nan")] * len(moment.candidates))
        if self.mode == "inf":
            return ScorerOutput(scores=[float("inf")] * len(moment.candidates))
        if self.mode == "bool_score":
            return ScorerOutput(scores=[True] * len(moment.candidates))
        if self.mode == "wrong_len":
            return ScorerOutput(scores=[0.5, 0.2])
        if self.mode == "missing_legal":
            return ScorerOutput(scores={"yield_to_base": 0.1})
        if self.mode == "unknown_key":
            return ScorerOutput(scores={"nonexistent_slot": 1.0})
        if self.mode == "illegal_pick":
            illegal = next(c.candidate_id for c in moment.candidates if not c.legal)
            return ScorerOutput(
                scores={c.candidate_id: 0.5 for c in moment.candidates},
                selected_candidate_id=illegal,
            )
        if self.mode == "bad_commit":
            return ScorerOutput(
                scores={c.candidate_id: 0.5 for c in moment.candidates},
                commitment_ticks=0,
            )
        return ScorerOutput(scores={c.candidate_id: 0.5 for c in moment.candidates})


class TrainingTasksCoreStdlibTests(unittest.TestCase):
    def test_ast_zero_forbidden_imports_and_no_private_bypass(self):
        pkg_dir = Path(tt.__file__).resolve().parent
        core_files = [
            "__init__.py",
            "schema.py",
            "evidence.py",
            "menu.py",
            "progress.py",
            "scorers.py",
            "controller.py",
        ]
        forbidden = (
            "sim",
            "tools.command_control",
            "command_control",
            "training.loop",
            "numpy",
            "torch",
        )
        for fname in core_files:
            src = (pkg_dir / fname).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden:
                            self.assertFalse(
                                alias.name == bad or alias.name.startswith(bad + "."),
                                f"{fname} has forbidden import {alias.name}",
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in forbidden:
                        self.assertFalse(
                            mod == bad or mod.startswith(bad + "."),
                            f"{fname} has forbidden from-import {mod}",
                        )
            # Ensure zero private attribute access on external TaskStateMachine / adapter objects
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
                    if isinstance(node.value, ast.Attribute) and node.value.attr in (
                        "_machine", "_obs_adapter", "_event_extractor",
                    ):
                        self.fail(f"{fname}:{node.lineno} accessed private attr {node.attr} on {node.value.attr}")

    def test_explicit_scope_flags_and_frozen_loop_untouched(self):
        self.assertFalse(USES_TRAINED_WEIGHTS)
        self.assertFalse(LIVE_HOST_VERIFIED)
        self.assertFalse(FORMAL_TACTICAL_Q_LABELS)
        self.assertEqual(len(CANDIDATE_SLOTS), 13)
        self.assertEqual(CANDIDATE_SLOTS[0][0], "yield_to_base")

        # Verify frozen training/loop identities remain completely untouched
        from training.loop import actions as loop_actions
        from training.loop import comparison as loop_comp
        from training.loop import identity as loop_id
        from training.loop import observation as loop_obs
        from training.loop import representation as loop_rep
        from training.loop import study as loop_study

        self.assertEqual(loop_id.VERSION, "ab.loop.runner.v4")
        self.assertEqual(loop_obs.SCHEMA, "ab.loop.view.v1")
        self.assertEqual(loop_rep.VERSION, "ab.loop.seat.v3")
        self.assertEqual(loop_study.SCHEMA, "ab.loop.study.v1")
        self.assertEqual(loop_comp.SCHEMA, "ab.loop.q-comparison.v2")
        self.assertEqual(loop_comp.EXECUTION, "ab.loop.q-execution.v3")
        self.assertEqual(len(loop_actions.ACTIONS), 40)

    def test_independent_squads_same_goal_type_shared_and_distinct_scorers(self):
        ctrl = SeatTaskDecisionController(
            "m-indep",
            2,
            task_config=TaskConfig(event_debounce_ticks=1),
            menu_config=TaskMenuConfig(defense_danger_radius=7.5),
            scorer=DeterministicFeatureScorer("balanced"),
        )
        # Squad A (unit 10) faces visible enemy tower near target 101; Squad B (unit 20) faces isolated villager 102
        obs0 = _obs(
            0,
            match_id="m-indep",
            seat=2,
            own_units=(
                _unit(10, pos=(10.0, 20.0)),
                _unit(20, pos=(10.0, 4.0)),
            ),
            visible_contacts=(
                ObservedContact(101, 7, "villager", (16.0, 20.0), hp=25.0),
                ObservedContact(102, 7, "villager", (12.0, 4.0), hp=25.0),
                ObservedContact(103, 7, "tower", (20.0, 20.0), hp=850.0),
            ),
        )
        ctrl.register_goal(Goal("g-a", "m-indep", 2, "raid", target_contact_id=101, preferred_units=(10,)))
        ctrl.register_goal(Goal("g-b", "m-indep", 2, "raid", target_contact_id=102, preferred_units=(20,)))

        pa = ctrl.propose_squad_task(
            goal_id="g-a", squad_id="sq_a", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0,
        )
        pb = ctrl.propose_squad_task(
            goal_id="g-b", squad_id="sq_b", unit_ids=(20,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0,
        )
        self.assertTrue(pa.proposal_outcome.accepted and pb.proposal_outcome.accepted)
        # Same goal kind ("raid") and same scorer, yet independent legal masks & selections!
        self.assertFalse(pa.moment.candidate_by_id("adjust_engage_primary").legal)
        self.assertTrue(pb.moment.candidate_by_id("adjust_engage_primary").legal)
        self.assertIn(pa.scorer_result.selected_candidate.candidate_id, ("adjust_detour_north", "adjust_detour_south"))
        self.assertEqual(pb.scorer_result.selected_candidate.candidate_id, "adjust_engage_primary")
        self.assertNotEqual(pa.moment.moment_id, pb.moment.moment_id)

        # Now confirm both and test distinct per-squad scorers on identical threat event!
        ta = pa.proposal_outcome.task.task_id
        tb = pb.proposal_outcome.task.task_id
        pa_ord = pa.proposal_outcome.order_proposal.orders[0]
        pb_ord = pb.proposal_outcome.order_proposal.orders[0]
        ctrl.set_scorer(DeterministicFeatureScorer("cautious"), squad_id="sq_a")
        ctrl.set_scorer(ContinueHoldBaselineScorer(), squad_id="sq_b")

        obs1 = _obs(
            1,
            match_id="m-indep",
            seat=2,
            own_units=(
                _unit(10, pos=(10.5, 20.0), order_verb=pa_ord.verb, order_target=pa_ord.target_id, order_point=pa_ord.point),
                _unit(20, pos=(10.5, 4.0), order_verb=pb_ord.verb, order_target=pb_ord.target_id, order_point=pb_ord.point),
            ),
            visible_contacts=obs0.visible_contacts,
        )
        rc1 = _submit_and_accept(ctrl, (pa.proposal_outcome.order_proposal, pb.proposal_outcome.order_proposal), tick=1)
        ctrl.step(obs1, receipts=rc1, extract_events=False)
        self.assertEqual(ctrl.machine.get_task(ta).state, TaskState.EXECUTING)
        self.assertEqual(ctrl.machine.get_task(tb).state, TaskState.EXECUTING)

        # Trigger UNDER_ATTACK on both squads at tick 2 -> sq_a (cautious, low HP) disengages while sq_b continues!
        obs2 = _obs(
            2,
            match_id="m-indep",
            seat=2,
            own_units=(
                _unit(10, pos=(10.8, 20.0), hp=25.0, order_verb=pa_ord.verb, order_target=pa_ord.target_id, order_point=pa_ord.point),
                _unit(20, pos=(10.8, 4.0), hp=25.0, order_verb=pb_ord.verb, order_target=pb_ord.target_id, order_point=pb_ord.point),
            ),
            visible_contacts=obs0.visible_contacts,
        )
        ev_a = TaskEvent("ev-hit-a", "m-indep", 2, 2, EventKind.UNDER_ATTACK, "hit:a", subject_units=(10,), task_id=ta)
        ev_b = TaskEvent("ev-hit-b", "m-indep", 2, 2, EventKind.UNDER_ATTACK, "hit:b", subject_units=(20,), task_id=tb)
        rep2 = ctrl.step(obs2, external_events=(ev_a, ev_b), extract_events=False)
        sug_by_sq = {s.squad_id: s.suggested_candidate_id for s in rep2.suggestions}
        self.assertIn(sug_by_sq["sq_a"], ("adjust_disengage_safe", "interrupt_pause"))
        self.assertEqual(sug_by_sq["sq_b"], "continue_current")
        ctrl.ledger.verify_layer_separation()

    def test_continue_no_duplicate_orders_and_periodic_vs_event_trigger(self):
        ctrl = SeatTaskDecisionController(
            "m-cont",
            2,
            task_config=TaskConfig(default_commitment_ticks=4, event_debounce_ticks=1),
            scorer=DeterministicFeatureScorer("balanced"),
        )
        obs0 = _obs(
            0, match_id="m-cont", seat=2,
            own_units=(_unit(10, pos=(10.0, 10.0)),),
            visible_contacts=(ObservedContact(50, 7, "villager", (11.5, 10.0), hp=25.0),),
        )
        ctrl.register_goal(Goal("g1", "m-cont", 2, "raid", target_contact_id=50, preferred_units=(10,)))
        p = ctrl.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0, commitment_ticks=4,
        )
        tid = p.proposal_outcome.task.task_id
        prop0 = p.proposal_outcome.order_proposal
        self.assertEqual(p.moment.trigger_kind, TriggerKind.INITIAL_PROPOSAL)

        # Tick 1: confirm order
        obs1 = _obs(
            1, match_id="m-cont", seat=2,
            own_units=(_unit(10, pos=(10.3, 10.0), order_verb="attack", order_target=50),),
            visible_contacts=(ObservedContact(50, 7, "villager", (11.5, 10.0), hp=25.0),),
        )
        ctrl.step(obs1, receipts=_submit_and_accept(ctrl, (prop0,), tick=1), extract_events=False)
        self.assertEqual(ctrl.machine.get_task(tid).state, TaskState.EXECUTING)

        # Tick 2: genuine UNDER_ATTACK event inside commitment window -> EVENT_RECOMPARE -> CONTINUE, ZERO orders!
        obs2 = _obs(
            2, match_id="m-cont", seat=2,
            own_units=(_unit(10, pos=(10.6, 10.0), hp=97.0, order_verb="attack", order_target=50),),
            visible_contacts=(ObservedContact(50, 7, "villager", (11.5, 10.0), hp=20.0),),
        )
        ev_hit = TaskEvent("ev-ua-2", "m-cont", 2, 2, EventKind.UNDER_ATTACK, "ua:10", subject_units=(10,), task_id=tid)
        r2 = ctrl.step(obs2, external_events=(ev_hit,), extract_events=False)
        self.assertEqual(len(r2.moments), 1)
        self.assertEqual(r2.moments[0].trigger_kind, TriggerKind.EVENT_RECOMPARE)
        self.assertEqual(r2.suggestions[0].suggested_candidate_id, "continue_current")
        self.assertEqual(len(r2.machine_result.order_proposals), 0)
        self.assertEqual(ctrl.machine.get_lease(prop0.lease_id).last_command_seq, 1)
        self.assertTrue(any(req.request_kind == "no_order_continue" and not req.emits_new_order
                            for req in r2.action_requests))

        # Tick 4: commitment expires with no external event -> PERIODIC_REVIEW -> CONTINUE, still ZERO orders!
        obs4 = _obs(
            4, match_id="m-cont", seat=2,
            own_units=(_unit(10, pos=(11.0, 10.0), hp=94.0, order_verb="attack", order_target=50),),
            visible_contacts=(ObservedContact(50, 7, "villager", (11.5, 10.0), hp=10.0),),
        )
        r4 = ctrl.step(obs4, extract_events=False)
        self.assertEqual(len(r4.moments), 1)
        self.assertEqual(r4.moments[0].trigger_kind, TriggerKind.PERIODIC_REVIEW)
        self.assertEqual(r4.suggestions[0].suggested_candidate_id, "continue_current")
        self.assertEqual(len(r4.machine_result.order_proposals), 0)
        self.assertEqual(ctrl.machine.get_lease(prop0.lease_id).last_command_seq, 1)

    def test_duplicate_and_out_of_order_events_produce_zero_jitter(self):
        def _run(order_reversed: bool):
            ctrl = SeatTaskDecisionController(
                "m-ev", 2, task_config=TaskConfig(event_debounce_ticks=2),
                scorer=DeterministicFeatureScorer("balanced"),
            )
            obs0 = _obs(
                0, match_id="m-ev", seat=2,
                own_units=(_unit(10, pos=(10.0, 10.0)),),
                visible_contacts=(ObservedContact(50, 7, "villager", (12.0, 10.0), hp=25.0),),
            )
            ctrl.register_goal(Goal("g1", "m-ev", 2, "raid", target_contact_id=50, preferred_units=(10,)))
            p = ctrl.propose_squad_task(
                goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
                observation_or_frame=obs0, commitment_ticks=12,
            )
            tid = p.proposal_outcome.task.task_id
            obs1 = _obs(
                1, match_id="m-ev", seat=2,
                own_units=(_unit(10, pos=(10.4, 10.0), order_verb="attack", order_target=50),),
                visible_contacts=obs0.visible_contacts,
            )
            ctrl.step(obs1, receipts=_submit_and_accept(ctrl, (p.proposal_outcome.order_proposal,), tick=1),
                      extract_events=False)

            e1 = TaskEvent("ev-1", "m-ev", 2, 2, EventKind.UNDER_ATTACK, "ua:10", subject_units=(10,), task_id=tid)
            e2 = TaskEvent("ev-2", "m-ev", 2, 3, EventKind.CUSTOM, "note:10", subject_units=(10,), task_id=tid)
            e3 = TaskEvent("ev-1", "m-ev", 2, 2, EventKind.UNDER_ATTACK, "ua:10", subject_units=(10,), task_id=tid)
            batch = (e2, e3, e1) if order_reversed else (e1, e2, e3)
            obs3 = _obs(
                3, match_id="m-ev", seat=2,
                own_units=(_unit(10, pos=(10.8, 10.0), hp=95.0, order_verb="attack", order_target=50),),
                visible_contacts=obs0.visible_contacts,
            )
            r3 = ctrl.step(obs3, external_events=batch, extract_events=False)

            # Re-submit already-seen event_id on tick 4 -> ignored without triggering re-evaluation!
            obs4 = _obs(
                4, match_id="m-ev", seat=2,
                own_units=(_unit(10, pos=(11.1, 10.0), hp=95.0, order_verb="attack", order_target=50),),
                visible_contacts=obs0.visible_contacts,
            )
            r4 = ctrl.step(obs4, external_events=(e1,), extract_events=False)
            return r3, r4, ctrl.state_digest()

        r3_a, r4_a, dig_a = _run(order_reversed=False)
        r3_b, r4_b, dig_b = _run(order_reversed=True)
        self.assertEqual(r3_a.moments[0].moment_id, r3_b.moments[0].moment_id)
        self.assertEqual(r3_a.suggestions[0].suggested_candidate_id, r3_b.suggestions[0].suggested_candidate_id)
        self.assertEqual(dig_a, dig_b)
        self.assertEqual(r3_a.batch_duplicate_event_ids, ("ev-1",))
        self.assertEqual(r4_a.machine_result.ignored_duplicate_event_ids, ("ev-1",))
        self.assertEqual(len(r4_a.moments), 0)

    def test_observation_change_and_resume_cause_recheck_without_dangerous_old_replay(self):
        ctrl = SeatTaskDecisionController(
            "m-res", 2,
            task_config=TaskConfig(event_debounce_ticks=1),
            menu_config=TaskMenuConfig(defense_danger_radius=7.5),
            scorer=DeterministicFeatureScorer("balanced"),
        )
        obs0 = _obs(
            0, match_id="m-res", seat=2,
            own_units=(_unit(10, pos=(10.0, 12.0)),),
            visible_contacts=(ObservedContact(50, 7, "villager", (16.0, 12.0), hp=25.0),),
        )
        ctrl.register_goal(Goal("g1", "m-res", 2, "raid", target_contact_id=50, preferred_units=(10,)))
        p = ctrl.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0,
        )
        tid = p.proposal_outcome.task.task_id
        l1 = p.proposal_outcome.lease.lease_id
        g1 = p.proposal_outcome.lease.grant_seq

        obs1 = _obs(
            1, match_id="m-res", seat=2,
            own_units=(_unit(10, pos=(11.0, 12.0), order_verb="attack", order_target=50),),
            visible_contacts=obs0.visible_contacts,
        )
        ctrl.step(obs1, receipts=_submit_and_accept(ctrl, (p.proposal_outcome.order_proposal,), tick=1),
                  extract_events=False)

        # Tick 2: observation changes — enemy tower enters sight! Hazard detected -> PAUSE
        obs2 = _obs(
            2, match_id="m-res", seat=2,
            own_units=(_unit(10, pos=(12.0, 12.0), order_verb="attack", order_target=50),),
            visible_contacts=(
                ObservedContact(50, 7, "villager", (16.0, 12.0), hp=25.0),
                ObservedContact(60, 7, "tower", (20.0, 12.0), hp=850.0),
            ),
            active_hazards=("route_hazard:defense:unit:10",),
        )
        ev_haz = TaskEvent(
            "ev-haz-2", "m-res", 2, 2, EventKind.HAZARD_DETECTED,
            "route_hazard:defense:unit:10", subject_units=(10,), task_id=tid,
        )
        r2 = ctrl.step(obs2, external_events=(ev_haz,), extract_events=False)
        self.assertEqual(ctrl.machine.get_task(tid).state, TaskState.PAUSED)
        self.assertFalse(r2.moments[0].candidate_by_id("adjust_engage_primary").legal)

        # Tick 3: host releases lease 1 cleanly
        obs3 = _obs(
            3, match_id="m-res", seat=2,
            own_units=(_unit(10, pos=(12.0, 12.0), order_verb="guard"),),
            visible_contacts=obs2.visible_contacts,
            active_hazards=("route_hazard:defense:unit:10",),
        )
        ctrl.step(obs3, receipts=_release_receipts(ctrl, r2.machine_result.lease_directives, tick=3),
                  extract_events=False)
        self.assertIsNone(ctrl.machine.owner_of(10))

        # Tick 4: cause NOT cleared -> resume_primary_cleared MUST be masked illegal!
        # Probe on a fork with ForcedCandidateScorer trying to replay old route -> fail-closed!
        fork_bad = copy.deepcopy(ctrl)
        ev_probe = TaskEvent(
            "ev-probe-4", "m-res", 2, 4, EventKind.RESUME_CHECK,
            "route_hazard:defense:unit:10", subject_units=(10,), task_id=tid,
        )
        obs4 = _obs(
            4, match_id="m-res", seat=2,
            own_units=(_unit(10, pos=(12.0, 12.0), order_verb="guard"),),
            visible_contacts=obs2.visible_contacts,
            active_hazards=("route_hazard:defense:unit:10",),
        )
        r4_bad = fork_bad.step(obs4, external_events=(ev_probe,), extract_events=False,
                               scorer=ForcedCandidateScorer("resume_primary_cleared"))
        self.assertFalse(r4_bad.moments[0].candidate_by_id("resume_primary_cleared").legal)
        self.assertTrue(r4_bad.suggestions[0].fallback_triggered)
        self.assertIn("illegal_candidate_selected", r4_bad.suggestions[0].fallback_reason)
        self.assertEqual(len(r4_bad.machine_result.order_proposals), 0)

        # Meanwhile, on another fork with flank_first scorer, safe distinct detour IS allowed!
        fork_flank = copy.deepcopy(ctrl)
        obs4_flank = _obs(
            4, match_id="m-res", seat=2,
            own_units=(_unit(10, pos=(12.0, 12.0), order_verb="guard"),),
            visible_contacts=(
                ObservedContact(50, 7, "villager", (16.0, 12.0), hp=25.0),
                ObservedContact(60, 7, "tower", (22.0, 12.0), hp=850.0),
            ),
            active_hazards=("route_hazard:defense:unit:10",),
        )
        r4_flank = fork_flank.step(obs4_flank, external_events=(ev_probe,), extract_events=False,
                                   scorer=DeterministicFeatureScorer("flank_first"))
        self.assertTrue(r4_flank.moments[0].candidate_by_id("resume_detour_north").legal)
        self.assertEqual(r4_flank.suggestions[0].suggested_candidate_id, "resume_detour_north")
        self.assertEqual(fork_flank.machine.get_task(tid).state, TaskState.RESUMING)

        # Tick 5 on main ctrl: tower destroyed -> HAZARD_CLEARED -> resume_primary_cleared becomes legal & resumes!
        obs5 = _obs(
            5, match_id="m-res", seat=2,
            own_units=(_unit(10, pos=(12.0, 12.0), order_verb="guard"),),
            visible_contacts=(ObservedContact(50, 7, "villager", (16.0, 12.0), hp=25.0),),
            cleared_causes=("route_hazard:defense:unit:10",),
        )
        ev_clr = TaskEvent(
            "ev-clr-5", "m-res", 2, 5, EventKind.HAZARD_CLEARED,
            "route_hazard:defense:unit:10", subject_units=(10,), task_id=tid,
        )
        r5 = ctrl.step(obs5, external_events=(ev_clr,), extract_events=False)
        self.assertTrue(r5.moments[0].candidate_by_id("resume_primary_cleared").legal)
        self.assertEqual(r5.suggestions[0].suggested_candidate_id, "resume_primary_cleared")
        self.assertEqual(ctrl.machine.get_task(tid).state, TaskState.RESUMING)
        l2 = ctrl.machine.get_task(tid).active_lease_id
        g2 = ctrl.machine.get_task(tid).active_lease_grant_seq
        self.assertGreater(l2, l1)
        self.assertGreater(g2, ctrl.machine.get_lease(l1).revoke_seq)
        self.assertGreater(ctrl.machine.get_lease(l1).revoke_seq, g1)

    def test_fail_closed_guards_scorer_errors_expired_lease_vanished_goal_and_trained_weights(self):
        # 1. All faulty scorer modes fall back cleanly to yield_to_base with zero takeover
        ctrl = SeatTaskDecisionController("m-guard", 2, scorer=DeterministicFeatureScorer("balanced"))
        obs0 = _obs(
            0, match_id="m-guard", seat=2,
            own_units=(_unit(10, pos=(10.0, 10.0)),),
            visible_contacts=(ObservedContact(50, 7, "villager", (12.0, 10.0), hp=25.0),),
        )
        ctrl.register_goal(Goal("g1", "m-guard", 2, "raid", target_contact_id=50, preferred_units=(10,)))
        for mode in ("exception", "wrong_type", "nan", "inf", "bool_score", "wrong_len",
                     "missing_legal", "unknown_key", "illegal_pick", "bad_commit"):
            with self.subTest(fault_mode=mode):
                c = copy.deepcopy(ctrl)
                rep = c.propose_squad_task(
                    goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
                    observation_or_frame=obs0, scorer=_FaultyScorer(mode),
                )
                self.assertTrue(rep.scorer_result.fallback_triggered)
                self.assertEqual(rep.scorer_result.selected_candidate.candidate_id, "yield_to_base")
                self.assertFalse(rep.proposal_outcome.accepted)
                self.assertIsNone(c.machine.owner_of(10))

        # 2. Scorer claiming trained weights is rejected by default in T5 prep
        c_trained = copy.deepcopy(ctrl)
        rep_tr = c_trained.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0, scorer=_FaultyScorer("ok", trained=True),
        )
        self.assertTrue(rep_tr.scorer_result.fallback_triggered)
        self.assertEqual(rep_tr.scorer_result.fallback_reason, "trained_weights_forbidden_in_t5_prep")
        self.assertIsNone(c_trained.machine.owner_of(10))

        # 3. Vanished goal -> authority_proven=False -> only yield_to_base legal -> fail-closed
        c_van = copy.deepcopy(ctrl)
        p = c_van.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0,
        )
        tid = p.proposal_outcome.task.task_id
        obs1 = _obs(
            1, match_id="m-guard", seat=2,
            own_units=(_unit(10, pos=(10.3, 10.0), order_verb="attack", order_target=50),),
            visible_contacts=obs0.visible_contacts,
        )
        c_van.step(obs1, receipts=_submit_and_accept(c_van, (p.proposal_outcome.order_proposal,), tick=1),
                   extract_events=False)
        ev_van = TaskEvent("ev-van-2", "m-guard", 2, 2, EventKind.TARGET_VANISHED, "van:50",
                           subject_units=(10,), task_id=tid, goal_id="g1")
        obs2 = _obs(
            2, match_id="m-guard", seat=2,
            own_units=(_unit(10, pos=(10.5, 10.0), order_verb="attack", order_target=50),),
        )
        r2 = c_van.step(obs2, external_events=(ev_van,), extract_events=False)
        self.assertFalse(r2.moments[0].authority_proven)
        self.assertEqual(r2.moments[0].legal_indices, (0,))
        self.assertTrue(r2.suggestions[0].fallback_triggered)
        self.assertEqual(len(r2.machine_result.order_proposals), 0)
        self.assertEqual(c_van.machine.get_task(tid).state, TaskState.ABANDONED)

        # 4. Direct expired lease check on TaskMenuBuilder + select_with_guards
        c_exp = copy.deepcopy(ctrl)
        p_exp = c_exp.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0, lease_ttl_ticks=5,
        )
        tid_e = p_exp.proposal_outcome.task.task_id
        c_exp.step(obs1, receipts=_submit_and_accept(c_exp, (p_exp.proposal_outcome.order_proposal,), tick=1),
                   extract_events=False)
        obs_exp = _obs(
            5, match_id="m-guard", seat=2,
            own_units=(_unit(10, pos=(10.5, 10.0), order_verb="attack", order_target=50),),
            visible_contacts=obs0.visible_contacts,
        )
        # Menu builder called directly at tick 5 >= expires_tick 5 must mark authority_proven=False
        sq_id = tt.SquadIdentity("m-guard", 1, 2, "sq1", LeaseKind.SQUAD, (10,))
        m_exp = c_exp.menu_builder.build_moment(
            observation=obs_exp, match_generation=1, time_ms=1250, decision_seq=99,
            squad=sq_id, goal=c_exp.machine.get_goal("g1"), task=c_exp.machine.get_task(tid_e),
            lease=c_exp.machine.get_lease(p_exp.proposal_outcome.lease.lease_id),
            task_config=c_exp.machine.config, trigger_reason="lease_expired_probe",
        )
        self.assertFalse(m_exp.authority_proven)
        self.assertEqual(m_exp.authority_issue, "lease_expired")
        self.assertEqual(m_exp.legal_indices, (0,))
        s_exp = select_with_guards(m_exp, ContinueHoldBaselineScorer(), suggestion_record_id="sug-exp")
        self.assertTrue(s_exp.fallback_triggered)
        self.assertEqual(s_exp.evaluation_decision.kind, DecisionKind.YIELD_TO_BASE)

        # 5. Missing unit (unit unavailable) -> no illegal takeover
        obs_missing = _obs(0, match_id="m-guard", seat=2, own_units=(), visible_contacts=obs0.visible_contacts)
        c_miss = copy.deepcopy(ctrl)
        rep_miss = c_miss.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs_missing,
        )
        self.assertFalse(rep_miss.moment.authority_proven)
        self.assertEqual(rep_miss.moment.authority_issue, "squad_units_unavailable")
        self.assertTrue(rep_miss.scorer_result.fallback_triggered)
        self.assertFalse(rep_miss.proposal_outcome.accepted)

    def test_five_layer_separation_unexecuted_rejection_unknown_and_causal_invariants(self):
        ctrl = SeatTaskDecisionController("m-5l", 2, scorer=DeterministicFeatureScorer("balanced"))
        obs0 = _obs(
            0, match_id="m-5l", seat=2,
            own_units=(_unit(10, pos=(10.0, 10.0)),),
            visible_contacts=(ObservedContact(50, 7, "villager", (12.0, 10.0), hp=25.0),),
        )
        ctrl.register_goal(Goal("g1", "m-5l", 2, "raid", target_contact_id=50, preferred_units=(10,)))
        p = ctrl.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0,
        )
        pid = p.proposal_outcome.order_proposal.proposal_id
        # Proposal NOT submitted to host -> Layer 2 submitted_to_host=False, Layer 3 not_submitted!
        self.assertFalse(p.action_requests[0].submitted_to_host)
        accs = ctrl.record_unexecuted_proposals((pid,), tick=0, provenance=AcceptanceProvenance.SHADOW_UNEXECUTED)
        self.assertEqual(accs[0].status, "not_submitted")
        self.assertFalse(accs[0].can_prove_real_live_execution)

        # Cannot forge accepted status under SHADOW_UNEXECUTED or claim formal Q labels
        with self.assertRaises(ValueError):
            tt.AcceptanceRecord(
                record_id="bad-1", moment_id=p.moment.moment_id, match_id="m-5l",
                match_generation=1, seat=2, task_id=p.proposal_outcome.task.task_id,
                squad_id="sq1", tick=0, receipt_id=None, lease_id=1, lease_grant_seq=1,
                command_seq=1, unit_id=10, order_verb="attack", status="accepted",
                provenance=AcceptanceProvenance.SHADOW_UNEXECUTED,
            )
        with self.assertRaises(ValueError):
            CausalBoundary(
                attribution_status=CausalAttributionStatus.EXECUTED_AND_OBSERVED,
                suggested_plan_executed=True,
                unexecuted_proposal=True,
            )
        with self.assertRaises(ValueError):
            CausalBoundary(
                attribution_status=CausalAttributionStatus.EXECUTED_AND_OBSERVED,
                suggested_plan_executed=True,
                unexecuted_proposal=False,
                is_formal_q_label=True,
            )
        with self.assertRaises(ValueError):
            CausalBoundary(
                attribution_status=CausalAttributionStatus.EXECUTED_AND_OBSERVED,
                suggested_plan_executed=True,
                unexecuted_proposal=False,
                not_full_match_outcome=False,
            )
        with self.assertRaises(ValueError):
            CausalBoundary(
                attribution_status=CausalAttributionStatus.EXECUTED_AND_OBSERVED,
                suggested_plan_executed=True,
                unexecuted_proposal=False,
                live_verified=True,
            )

        # Valid Layer 5 record for unexecuted proposal
        eff = ObservedEffectRecord(
            record_id=ctrl.ledger.next_id("eff", 2),
            moment_id=p.moment.moment_id,
            match_id="m-5l",
            match_generation=1,
            seat=2,
            task_id=p.proposal_outcome.task.task_id,
            goal_id="g1",
            squad_id="sq1",
            start_tick=0,
            end_tick=2,
            unit_ids=(10,),
            start_positions={10: (10.0, 10.0)},
            end_positions={10: (10.0, 10.0)},
            mean_displacement=0.0,
            start_total_hp=100.0,
            end_total_hp=100.0,
            hp_delta=0.0,
            units_lost=0,
            under_attack_ticks=0,
            final_task_state=TaskState.OUT_OF_CONTROL.value,
            completed=False,
            abandoned=False,
            invalidated=False,
            out_of_control=True,
            yielded_to_base=True,
            visible_enemies_start=1,
            visible_enemies_end=1,
            visible_hazards_seen=(),
            target_visible_start=True,
            target_visible_end=True,
            causal_boundary=CausalBoundary(
                attribution_status=CausalAttributionStatus.NOT_EXECUTED_ON_HOST,
                suggested_plan_executed=False,
                unexecuted_proposal=True,
                payment_occurred=False,
                evidence_source="offline_stdlib_unit",
            ),
        )
        ctrl.ledger.add_effect(eff)
        ctrl.ledger.verify_layer_separation()

    def test_clock_rollback_tick_and_time_ms_fail_closed(self):
        # 1. Tick rollback
        ctrl = SeatTaskDecisionController("m-rb", 2, scorer=DeterministicFeatureScorer("balanced"))
        obs0 = _obs(
            2, match_id="m-rb", seat=2,
            own_units=(_unit(10, pos=(10.0, 10.0)),),
            visible_contacts=(ObservedContact(50, 7, "villager", (12.0, 10.0), hp=25.0),),
        )
        ctrl.register_goal(Goal("g1", "m-rb", 2, "raid", target_contact_id=50, preferred_units=(10,), created_tick=2))
        p = ctrl.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0,
        )
        tid = p.proposal_outcome.task.task_id
        obs3 = _obs(
            3, match_id="m-rb", seat=2,
            own_units=(_unit(10, pos=(10.4, 10.0), order_verb="attack", order_target=50),),
            visible_contacts=obs0.visible_contacts,
        )
        ctrl.step(obs3, receipts=_submit_and_accept(ctrl, (p.proposal_outcome.order_proposal,), tick=3),
                  extract_events=False)

        obs_back = _obs(
            1, match_id="m-rb", seat=2,
            own_units=(_unit(10, pos=(10.4, 10.0), order_verb="attack", order_target=50),),
            visible_contacts=obs0.visible_contacts,
        )
        r_rb = ctrl.step(obs_back, extract_events=False)
        self.assertTrue(r_rb.clock_rollback)
        self.assertTrue(ctrl.machine.clock_fault)
        self.assertEqual(len(r_rb.machine_result.order_proposals), 0)
        self.assertEqual(ctrl.machine.get_task(tid).state, TaskState.INVALIDATED)

        # 2. time_ms rollback while tick stays non-decreasing
        ctrl_ms = SeatTaskDecisionController("m-rb-ms", 2, scorer=DeterministicFeatureScorer("balanced"))
        snap_t2 = HostRawSnapshot(
            match_id="m-rb-ms", seat=2, tick=2, hz=4, time_ms=600,
            own_units=(RawOwnUnitSample(10, "knight", (10.0, 10.0), 100.0, 100.0),),
            contacts=(RawContactSample(50, 7, "villager", (12.0, 10.0), True, hp=25.0),),
            allies=(2,),
        )
        ctrl_ms.register_goal(Goal("g1", "m-rb-ms", 2, "raid", target_contact_id=50, preferred_units=(10,), created_tick=2))
        p_ms = ctrl_ms.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=snap_t2,
        )
        snap_t3 = HostRawSnapshot(
            match_id="m-rb-ms", seat=2, tick=3, hz=4, time_ms=900,
            own_units=(RawOwnUnitSample(10, "knight", (10.3, 10.0), 100.0, 100.0, order_verb="attack", order_target=50),),
            contacts=(RawContactSample(50, 7, "villager", (12.0, 10.0), True, hp=25.0),),
            allies=(2,),
        )
        ctrl_ms.step(snap_t3, receipts=_submit_and_accept(ctrl_ms, (p_ms.proposal_outcome.order_proposal,), tick=3),
                     extract_events=False)
        snap_ms_back = HostRawSnapshot(
            match_id="m-rb-ms", seat=2, tick=3, hz=4, time_ms=700,
            own_units=(RawOwnUnitSample(10, "knight", (10.3, 10.0), 100.0, 100.0, order_verb="attack", order_target=50),),
            contacts=(RawContactSample(50, 7, "villager", (12.0, 10.0), True, hp=25.0),),
            allies=(2,),
        )
        r_ms = ctrl_ms.step(snap_ms_back, extract_events=False)
        self.assertTrue(r_ms.clock_rollback)
        self.assertEqual(len(r_ms.machine_result.order_proposals), 0)
        self.assertNotEqual(ctrl_ms.machine.get_task(p_ms.proposal_outcome.task.task_id).state, TaskState.EXECUTING)

    def test_save_restore_equivalence_and_tamper_rejection(self):
        ctrl = SeatTaskDecisionController("m-sr", 2, scorer=DeterministicFeatureScorer("balanced"))
        obs0 = _obs(
            0, match_id="m-sr", seat=2,
            own_units=(_unit(10, pos=(10.0, 10.0)),),
            visible_contacts=(ObservedContact(50, 7, "villager", (12.0, 10.0), hp=25.0),),
        )
        ctrl.register_goal(Goal("g1", "m-sr", 2, "raid", target_contact_id=50, preferred_units=(10,)))
        p = ctrl.propose_squad_task(
            goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=obs0, commitment_ticks=2,
        )
        ctrl.mark_proposals_submitted((p.proposal_outcome.order_proposal.proposal_id,))
        raw_json = ctrl.to_json()
        restored = SeatTaskDecisionController.from_json(raw_json, scorer=DeterministicFeatureScorer("balanced"))
        self.assertEqual(ctrl.state_digest(), restored.state_digest())

        obs1 = _obs(
            1, match_id="m-sr", seat=2,
            own_units=(_unit(10, pos=(10.4, 10.0), order_verb="attack", order_target=50),),
            visible_contacts=obs0.visible_contacts,
        )
        rc1 = _accept_receipts(ctrl, (p.proposal_outcome.order_proposal,), tick=1)
        r_orig = ctrl.step(obs1, receipts=rc1, extract_events=False)
        r_rest = restored.step(obs1, receipts=rc1, extract_events=False)
        self.assertEqual(r_orig.frame.digest(), r_rest.frame.digest())
        self.assertEqual(ctrl.state_digest(), restored.state_digest())

        # Tampered snapshot digest rejected fail-closed
        tampered = json.loads(raw_json)
        tampered["body"]["decision_seq"] = 999
        with self.assertRaises(ValueError):
            SeatTaskDecisionController.from_dict(tampered)

        # Cross-seat corrupted snapshot rejected even with recomputed digest
        bad_seat = json.loads(raw_json)
        bad_seat["body"]["seat"] = 7
        bad_seat["sha256"] = tt.controller.canonical_digest(bad_seat["body"])
        with self.assertRaises(ValueError):
            SeatTaskDecisionController.from_dict(bad_seat)

        # Dangling task/lease reference rejected even with recomputed digest
        bad_ref = json.loads(raw_json)
        bad_ref["body"]["squad_by_task"]["task-999"] = "ghost_sq"
        bad_ref["sha256"] = tt.controller.canonical_digest(bad_ref["body"])
        with self.assertRaises(ValueError):
            SeatTaskDecisionController.from_dict(bad_ref)

        bad_lease_ref = json.loads(raw_json)
        bad_lease_ref["body"]["lease_to_task"]["999"] = "task-1"
        bad_lease_ref["sha256"] = tt.controller.canonical_digest(bad_lease_ref["body"])
        with self.assertRaises(ValueError):
            SeatTaskDecisionController.from_dict(bad_lease_ref)

        # Empty all-False legal_mask -> fail-closed no_legal_candidates fallback
        empty_moment = dataclasses.replace(
            p.moment,
            candidates=tuple(
                dataclasses.replace(
                    c, legal=False, illegal_reason="forced_empty_menu_test", candidate_digest=""
                )
                for c in p.moment.candidates
            ),
            legal_mask=(False,) * len(CANDIDATE_SLOTS),
            legal_indices=(),
            moment_id="",
        )
        res_empty = select_with_guards(
            empty_moment, ContinueHoldBaselineScorer(), suggestion_record_id="sug-empty"
        )
        self.assertTrue(res_empty.fallback_triggered)
        self.assertEqual(res_empty.fallback_reason, "no_legal_candidates")
        self.assertEqual(res_empty.evaluation_decision.kind, DecisionKind.YIELD_TO_BASE)

        # UNPROVEN_SOURCE cannot forge accepted status
        with self.assertRaises(ValueError):
            tt.AcceptanceRecord(
                record_id="bad-unproven", moment_id=p.moment.moment_id, match_id="m-sr",
                match_generation=1, seat=2, task_id=p.proposal_outcome.task.task_id,
                squad_id="sq1", tick=0, receipt_id=None, lease_id=1, lease_grant_seq=1,
                command_seq=1, unit_id=10, order_verb="attack", status="accepted",
                provenance=AcceptanceProvenance.UNPROVEN_SOURCE,
            )

    def test_same_match_different_seats_different_matches_and_queue_task(self):
        c2 = SeatTaskDecisionController("m-shared", 2, scorer=DeterministicFeatureScorer("balanced"))
        c7 = SeatTaskDecisionController("m-shared", 7, scorer=DeterministicFeatureScorer("balanced"))
        o2 = _obs(0, match_id="m-shared", seat=2, own_units=(_unit(10, pos=(10.0, 10.0)),),
                  visible_contacts=(ObservedContact(50, 7, "villager", (12.0, 10.0), hp=25.0),))
        o7 = _obs(0, match_id="m-shared", seat=7, own_units=(_unit(10, pos=(10.0, 10.0)),),
                  visible_contacts=(ObservedContact(50, 2, "villager", (12.0, 10.0), hp=25.0),))
        c2.register_goal(Goal("g1", "m-shared", 2, "raid", target_contact_id=50, preferred_units=(10,)))
        c7.register_goal(Goal("g1", "m-shared", 7, "raid", target_contact_id=50, preferred_units=(10,)))
        p2 = c2.propose_squad_task(goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD, observation_or_frame=o2)
        p7 = c7.propose_squad_task(goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD, observation_or_frame=o7)
        self.assertNotEqual(p2.moment.moment_id, p7.moment.moment_id)
        with self.assertRaises(ValueError):
            c2.step(o7)

        # Different match_id produces distinct moment_id and match_generation increments on reset
        c2_b = copy.deepcopy(c2)
        c2_b.reset_for_new_match("m-other")
        self.assertEqual(c2_b.match_generation, 2)
        o2_b = _obs(0, match_id="m-other", seat=2, own_units=(_unit(10, pos=(10.0, 10.0)),),
                    visible_contacts=(ObservedContact(50, 7, "villager", (12.0, 10.0), hp=25.0),))
        c2_b.register_goal(Goal("g1", "m-other", 2, "raid", target_contact_id=50, preferred_units=(10,)))
        p2_b = c2_b.propose_squad_task(goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD, observation_or_frame=o2_b)
        self.assertNotEqual(p2.moment.moment_id, p2_b.moment.moment_id)

        # LeaseKind.QUEUE task masks squad-only detour slots illegal and allows queue primary
        cq = SeatTaskDecisionController("m-q", 2, scorer=DeterministicFeatureScorer("balanced"))
        oq = _obs(0, match_id="m-q", seat=2,
                  own_units=(_unit(30, kind="town_center", pos=(6.0, 6.0), hp=2400.0, max_hp=2400.0, is_producer=True),))
        cq.register_goal(Goal("gq", "m-q", 2, "train", target_item="villager", preferred_units=(30,), lease_kind=LeaseKind.QUEUE))
        pq = cq.propose_squad_task(goal_id="gq", squad_id="tc_prod", unit_ids=(30,), lease_kind=LeaseKind.QUEUE, observation_or_frame=oq)
        self.assertTrue(pq.proposal_outcome.accepted)
        self.assertFalse(pq.moment.candidate_by_id("adjust_detour_north").legal)
        self.assertEqual(pq.moment.candidate_by_id("adjust_detour_north").illegal_reason, "squad_only_candidate")
        self.assertEqual(pq.scorer_result.selected_candidate.candidate_id, "adjust_engage_primary")
        self.assertEqual(pq.proposal_outcome.order_proposal.orders[0].verb, "train")
        self.assertEqual(pq.proposal_outcome.order_proposal.orders[0].item, "villager")

        # BaseYieldBaselineScorer always yields cleanly without takeover
        cb = SeatTaskDecisionController("m-base", 2, scorer=BaseYieldBaselineScorer())
        ob = _obs(0, match_id="m-base", seat=2, own_units=(_unit(10, pos=(10.0, 10.0)),),
                  visible_contacts=(ObservedContact(50, 7, "villager", (12.0, 10.0), hp=25.0),))
        cb.register_goal(Goal("g1", "m-base", 2, "raid", target_contact_id=50, preferred_units=(10,)))
        pb = cb.propose_squad_task(goal_id="g1", squad_id="sq1", unit_ids=(10,), lease_kind=LeaseKind.SQUAD, observation_or_frame=ob)
        self.assertFalse(pb.proposal_outcome.accepted)
        self.assertEqual(pb.scorer_result.selected_candidate.candidate_id, "yield_to_base")
        self.assertIsNone(cb.machine.owner_of(10))


if __name__ == "__main__":
    unittest.main()
