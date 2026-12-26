"""Seat-isolated training-side task decision controller wrapping TaskStateMachine.

Pure Python standard library ONLY. Directly reuses unmodified ``tools.task_model.TaskStateMachine``,
``tools.task_host_adapter.PerXsObservationAdapter``, and ``tools.task_host_adapter.HostEventExtractor``
through their public APIs only — NO parallel state machine is implemented.

Strict boundaries:
- Never modifies ``tools/task_model.py``, ``tools/task_host_adapter.py``, ``tools/command_control.py``,
  or ``training/loop/**``.
- Never executes commands directly on a live host or simulator ``World``.
- Separates all 5 evidence layers in ``TaskEvidenceLedger``.
- Canonicalizes duplicate and out-of-order incoming events to eliminate decision jitter.
- Supports full fail-closed save/restore serialization (``to_dict``/``from_dict``).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping, Sequence

from tools.task_host_adapter import (
    AnnotatedEvent,
    HostEventExtractor,
    HostRawSnapshot,
    ObservationSource,
    ObservedHostFrame,
    PerXsObservationAdapter,
    RawContactSample,
    RawOwnUnitSample,
)
from tools.task_model import (
    DecisionKind,
    EvaluationContext,
    EvaluationDecision,
    Goal,
    HostReceipt,
    LeaseKind,
    ProposalOutcome,
    SeatObservation,
    StepResult,
    TaskConfig,
    TaskEvent,
    TaskProposalRequest,
    TaskState,
    TaskStateMachine,
    TransitionKind,
    canonical_digest,
    canonical_encode,
)
from .evidence import (
    AcceptanceRecord,
    ActionRequestRecord,
    StateTransitionEvidence,
    SuggestionRecord,
    TaskEvidenceLedger,
)
from .menu import TaskMenuBuilder, TaskMenuConfig
from .schema import (
    CONTROLLER_SCHEMA_VERSION,
    AcceptanceProvenance,
    SquadIdentity,
    TaskDecisionMoment,
    is_int,
    require,
)
from .scorers import (
    CandidateScorer,
    DeterministicFeatureScorer,
    ScorerDecisionResult,
    select_with_guards,
)

CONTROLLER_SNAPSHOT_KEYS = frozenset((
    "match_id",
    "seat",
    "evidence_source",
    "decision_seq",
    "machine",
    "obs_adapter",
    "event_extractor",
    "ledger",
    "squad_by_task",
    "squad_specs",
    "last_moment_by_task",
    "proposal_to_moment",
    "lease_to_task",
    "lease_to_moment",
    "last_frame",
))


def raw_snapshot_from_observation(
    observation: SeatObservation,
    *,
    time_ms: int | None = None,
    source: ObservationSource = ObservationSource.DERIVED_SEAT_LOCAL,
    unknown_fields: Sequence[str] = (),
    unit_group_map: Mapping[int, int] | None = None,
) -> HostRawSnapshot:
    """Wrap a pure ``SeatObservation`` into a ``HostRawSnapshot`` for unified tracking."""
    require(isinstance(observation, SeatObservation), "expected SeatObservation")
    gmap = unit_group_map or {}
    own = tuple(
        RawOwnUnitSample(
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
            group_slot=gmap.get(u.unit_id),
            source=source,
        )
        for u in observation.own_units
    )
    contacts = tuple(
        [
            RawContactSample(
                contact_id=c.contact_id,
                owner=c.owner,
                kind=c.kind,
                pos=c.pos,
                visible=True,
                finished=c.finished,
                hp=c.hp,
                source=source,
            )
            for c in observation.visible_contacts
        ]
        + [
            RawContactSample(
                contact_id=c.contact_id,
                owner=c.owner,
                kind=c.kind,
                pos=c.pos,
                visible=False,
                finished=c.finished,
                hp=c.hp,
                source=source,
            )
            for c in observation.memory_contacts
        ]
    )
    return HostRawSnapshot(
        match_id=observation.match_id,
        seat=observation.seat,
        tick=observation.tick,
        hz=observation.hz,
        time_ms=time_ms,
        own_units=own,
        contacts=contacts,
        allies=observation.allies,
        stock=observation.stock,
        pop=observation.pop,
        pop_limit=observation.pop_limit,
        active_hazards=observation.active_hazards,
        cleared_causes=observation.cleared_causes,
        source=source,
        unknown_fields=tuple(unknown_fields),
    )


def canonicalize_events(
    events: Sequence[TaskEvent],
    *,
    seat: int,
) -> tuple[tuple[TaskEvent, ...], tuple[str, ...]]:
    """Validate seat isolation, deduplicate in-batch event_ids, and sort canonically.

    Canonical ordering guarantees that out-of-order submission of events in the same tick
    or lag window produces bit-for-bit identical evaluation contexts, moment IDs, and
    decisions without jitter.
    """
    seen: set[str] = set()
    unique: list[TaskEvent] = []
    batch_dups: list[str] = []
    for ev in events:
        require(isinstance(ev, TaskEvent), "expected TaskEvent")
        require(ev.seat == seat, "cross-seat event rejected")
        if ev.event_id in seen:
            batch_dups.append(ev.event_id)
            continue
        seen.add(ev.event_id)
        unique.append(ev)
    unique.sort(key=lambda e: (
        e.tick,
        e.kind.value,
        e.cause_key,
        e.task_id or "",
        e.goal_id or "",
        e.subject_units,
        e.event_id,
    ))
    return tuple(unique), tuple(batch_dups)


@dataclass(frozen=True, slots=True)
class SquadProposalReport:
    """Audited result of proposing a new squad task through a replaceable scorer."""
    moment: TaskDecisionMoment
    scorer_result: ScorerDecisionResult
    proposal_outcome: ProposalOutcome | None
    action_requests: tuple[ActionRequestRecord, ...]
    state_transitions: tuple[StateTransitionEvidence, ...]


@dataclass(frozen=True, slots=True)
class TaskStepReport:
    """Audited result of advancing one seat by one seat-visible observation step."""
    frame: ObservedHostFrame
    extracted_events: tuple[AnnotatedEvent, ...]
    canonical_events: tuple[TaskEvent, ...]
    batch_duplicate_event_ids: tuple[str, ...]
    moments: tuple[TaskDecisionMoment, ...]
    suggestions: tuple[SuggestionRecord, ...]
    action_requests: tuple[ActionRequestRecord, ...]
    acceptances: tuple[AcceptanceRecord, ...]
    state_transitions: tuple[StateTransitionEvidence, ...]
    machine_result: StepResult
    clock_rollback: bool
    new_match_reset: bool


class _GuardedControllerEvaluator:
    """Adapter bridging ``SeatTaskDecisionController`` into ``TaskStateMachine``'s ``TaskEvaluator``."""

    def __init__(
        self,
        controller: SeatTaskDecisionController,
        frame: ObservedHostFrame,
        *,
        override_scorer: CandidateScorer | None = None,
        allow_trained_weights: bool = False,
    ) -> None:
        self._controller = controller
        self._frame = frame
        self._override_scorer = override_scorer
        self._allow_trained_weights = allow_trained_weights
        self.results: list[ScorerDecisionResult] = []
        self.by_task_id: dict[str, ScorerDecisionResult] = {}

    def evaluate(self, ctx: EvaluationContext) -> EvaluationDecision:
        res = self._controller._evaluate_task_context(
            ctx,
            self._frame,
            override_scorer=self._override_scorer,
            allow_trained_weights=self._allow_trained_weights,
        )
        self.results.append(res)
        self.by_task_id[ctx.task.task_id] = res
        return res.evaluation_decision


class SeatTaskDecisionController:
    """Single-seat training-side task decision controller over unmodified TaskStateMachine."""

    def __init__(
        self,
        match_id: str,
        seat: int,
        *,
        task_config: TaskConfig | None = None,
        menu_config: TaskMenuConfig | None = None,
        scorer: CandidateScorer | None = None,
        squad_scorers: Mapping[str, CandidateScorer] | None = None,
        evidence_source: str = "offline_stdlib_unit",
        max_ledger_entries: int = 2048,
        route_blocked_ticks: int = 3,
        progress_stall_ticks: int = 5,
        hazard_margin: float = 1.5,
        allow_trained_weights: bool = False,
    ) -> None:
        require(isinstance(match_id, str) and bool(match_id.strip()), "invalid match_id")
        require(is_int(seat) and seat >= 0, "invalid seat")
        require(isinstance(evidence_source, str) and bool(evidence_source.strip()),
                "invalid evidence_source")
        self._evidence_source = evidence_source
        self._allow_trained_weights = bool(allow_trained_weights)
        self._menu = TaskMenuBuilder(menu_config)
        self._scorer: CandidateScorer = scorer or DeterministicFeatureScorer("balanced")
        self._squad_scorers: dict[str, CandidateScorer] = dict(squad_scorers or {})

        self._machine = TaskStateMachine(match_id, seat, config=task_config)
        self._obs_adapter = PerXsObservationAdapter(match_id, seat, hazard_margin=hazard_margin)
        self._event_extractor = HostEventExtractor(
            route_blocked_ticks=route_blocked_ticks,
            progress_stall_ticks=progress_stall_ticks,
        )
        self._ledger = TaskEvidenceLedger(max_entries_per_stream=max_ledger_entries)

        self._decision_seq: int = 0
        self._squad_by_task: dict[str, str] = {}
        self._squad_specs: dict[str, tuple[str, tuple[int, ...]]] = {}
        self._last_moment_by_task: dict[str, str] = {}
        self._proposal_to_moment: dict[str, str] = {}
        self._lease_to_task: dict[int, str] = {}
        self._lease_to_moment: dict[int, str] = {}
        self._last_frame: ObservedHostFrame | None = None

    @property
    def match_id(self) -> str:
        return self._machine.match_id

    @property
    def seat(self) -> int:
        return self._machine.seat

    @property
    def match_generation(self) -> int:
        return self._obs_adapter.tracker.match_generation

    @property
    def machine(self) -> TaskStateMachine:
        return self._machine

    @property
    def obs_adapter(self) -> PerXsObservationAdapter:
        return self._obs_adapter

    @property
    def event_extractor(self) -> HostEventExtractor:
        return self._event_extractor

    @property
    def ledger(self) -> TaskEvidenceLedger:
        return self._ledger

    @property
    def menu_builder(self) -> TaskMenuBuilder:
        return self._menu

    @property
    def last_frame(self) -> ObservedHostFrame | None:
        return self._last_frame

    @property
    def scorer(self) -> CandidateScorer:
        return self._scorer

    def set_scorer(self, scorer: CandidateScorer, *, squad_id: str | None = None) -> None:
        if squad_id is None:
            self._scorer = scorer
        else:
            require(isinstance(squad_id, str) and bool(squad_id.strip()), "invalid squad_id")
            self._squad_scorers[squad_id] = scorer

    def scorer_for_squad(self, squad_id: str) -> CandidateScorer:
        return self._squad_scorers.get(squad_id, self._scorer)

    def squad_id_for_task(self, task_id: str | None) -> str:
        if task_id is None:
            return "seat_unassigned"
        return self._squad_by_task.get(task_id, f"task:{task_id}")

    def register_goal(self, goal: Goal) -> Goal:
        return self._machine.register_goal(goal)

    def reset_for_new_match(self, new_match_id: str, *, reason: str = "new_match") -> None:
        self._obs_adapter.reset_for_new_match(new_match_id)
        self._event_extractor.reset()
        self._machine.reset_for_new_match(new_match_id, reason=reason)
        self._squad_by_task.clear()
        self._squad_specs.clear()
        self._last_moment_by_task.clear()
        self._proposal_to_moment.clear()
        self._lease_to_task.clear()
        self._lease_to_moment.clear()
        self._last_frame = None

    def recover_clock(self, tick: int, *, time_ms: int | None = None) -> None:
        self._obs_adapter.recover_clock(tick, time_ms=time_ms)
        self._machine.recover_clock(tick)
        self._last_frame = None

    def _build_squad_identity(
        self,
        squad_id: str,
        lease_kind: LeaseKind,
        unit_ids: tuple[int, ...],
        frame: ObservedHostFrame | None,
    ) -> SquadIdentity:
        tracks = frame.unit_tracks if frame is not None else self._obs_adapter.tracker.all_unit_tracks()
        u_gens: dict[int, int] = {}
        group_slots: set[int] = set()
        group_gens: dict[int, int] = {}
        for uid in unit_ids:
            tr = tracks.get(uid)
            if tr is not None:
                u_gens[uid] = tr.unit_generation
                if tr.group_slot is not None and tr.group_generation is not None:
                    group_slots.add(tr.group_slot)
                    group_gens[tr.group_slot] = tr.group_generation
        g_slot = next(iter(group_slots)) if len(group_slots) == 1 else None
        g_gen = group_gens.get(g_slot) if g_slot is not None else None
        return SquadIdentity(
            match_id=self.match_id,
            match_generation=self.match_generation,
            seat=self.seat,
            squad_id=squad_id,
            lease_kind=lease_kind,
            unit_ids=unit_ids,
            unit_generations=u_gens,
            group_slot=g_slot,
            group_generation=g_gen,
        )

    def _ensure_frame(
        self,
        obs_or_frame: ObservedHostFrame | HostRawSnapshot | SeatObservation,
    ) -> ObservedHostFrame:
        if isinstance(obs_or_frame, ObservedHostFrame):
            require(
                obs_or_frame.observation.seat == self.seat
                and obs_or_frame.observation.match_id == self.match_id,
                "cross-seat or cross-match frame rejected",
            )
            return obs_or_frame
        if isinstance(obs_or_frame, SeatObservation):
            require(obs_or_frame.seat == self.seat, "cross-seat observation rejected")
            snap = raw_snapshot_from_observation(obs_or_frame)
            frame = self._obs_adapter.adapt(snap)
            self._last_frame = frame
            return frame
        if isinstance(obs_or_frame, HostRawSnapshot):
            require(obs_or_frame.seat == self.seat, "cross-seat snapshot rejected")
            frame = self._obs_adapter.adapt(obs_or_frame)
            self._last_frame = frame
            return frame
        raise TypeError("expected ObservedHostFrame, HostRawSnapshot, or SeatObservation")

    def _evaluate_task_context(
        self,
        ctx: EvaluationContext,
        frame: ObservedHostFrame,
        *,
        override_scorer: CandidateScorer | None = None,
        allow_trained_weights: bool = False,
    ) -> ScorerDecisionResult:
        task = ctx.task
        squad_id = self.squad_id_for_task(task.task_id)
        squad = self._build_squad_identity(squad_id, task.lease_kind, task.unit_ids, frame)
        self._decision_seq += 1
        moment = self._menu.build_moment(
            observation=ctx.observation,
            match_generation=frame.match_generation,
            time_ms=frame.time_ms,
            decision_seq=self._decision_seq,
            squad=squad,
            goal=ctx.goal,
            task=task,
            lease=ctx.lease,
            task_config=self._machine.config,
            trigger_reason=ctx.trigger_reason,
            trigger_events=ctx.trigger_events,
            own_history=ctx.own_history,
            observation_source=frame.source,
            unknown_fields=frame.unknown_fields,
            clock_fault=(
                frame.clock_rollback
                or self._obs_adapter.tracker.clock_fault
                or self._machine.clock_fault
            ),
            owner_lookup=self._machine.owner_of,
            evidence_source=self._evidence_source,
        )
        active_scorer = override_scorer if override_scorer is not None else self.scorer_for_squad(squad_id)
        sug_id = self._ledger.next_id("sug", self.seat)
        res = select_with_guards(
            moment,
            active_scorer,
            suggestion_record_id=sug_id,
            allow_trained_weights=allow_trained_weights,
        )
        self._ledger.add_moment(moment)
        self._ledger.add_suggestion(res.suggestion_record)
        self._last_moment_by_task[task.task_id] = moment.moment_id
        return res

    def propose_squad_task(
        self,
        *,
        goal_id: str,
        squad_id: str,
        unit_ids: Sequence[int],
        lease_kind: LeaseKind,
        observation_or_frame: ObservedHostFrame | HostRawSnapshot | SeatObservation,
        controller_name: str | None = None,
        scorer: CandidateScorer | None = None,
        lease_ttl_ticks: int | None = None,
        commitment_ticks: int | None = None,
        deadline_ticks: int | None = None,
        stall_limit_ticks: int | None = None,
    ) -> SquadProposalReport:
        """Build an INITIAL_PROPOSAL moment for one squad, score it, and propose to TaskStateMachine."""
        frame = self._ensure_frame(observation_or_frame)
        obs = frame.observation
        goal = self._machine.get_goal(goal_id)
        require(goal is not None, f"unknown goal_id: {goal_id!r}")
        uids = tuple(sorted(unit_ids))
        squad = self._build_squad_identity(squad_id, lease_kind, uids, frame)

        self._decision_seq += 1
        moment = self._menu.build_moment(
            observation=obs,
            match_generation=frame.match_generation,
            time_ms=frame.time_ms,
            decision_seq=self._decision_seq,
            squad=squad,
            goal=goal,
            task=None,
            lease=None,
            task_config=self._machine.config,
            trigger_reason="initial_proposal",
            trigger_events=(),
            own_history=(),
            observation_source=frame.source,
            unknown_fields=frame.unknown_fields,
            clock_fault=(
                frame.clock_rollback
                or self._obs_adapter.tracker.clock_fault
                or self._machine.clock_fault
            ),
            owner_lookup=self._machine.owner_of,
            evidence_source=self._evidence_source,
        )
        active_scorer = scorer if scorer is not None else self.scorer_for_squad(squad_id)
        sug_id = self._ledger.next_id("sug", self.seat)
        sres = select_with_guards(
            moment,
            active_scorer,
            suggestion_record_id=sug_id,
            allow_trained_weights=self._allow_trained_weights,
        )
        self._ledger.add_moment(moment)
        self._ledger.add_suggestion(sres.suggestion_record)

        requests: list[ActionRequestRecord] = []
        transitions: list[StateTransitionEvidence] = []
        chosen = sres.selected_candidate
        pre_tr_seq = self._machine.transitions()[-1].seq if self._machine.transitions() else 0

        if chosen.decision_kind == DecisionKind.YIELD_TO_BASE or chosen.plan is None:
            outcome = self._machine.propose_task(
                TaskProposalRequest(
                    goal_id=goal_id,
                    controller=controller_name or f"tasks:{squad_id}",
                    unit_ids=uids,
                    lease_kind=lease_kind,
                    candidate=None,
                    lease_ttl_ticks=lease_ttl_ticks,
                    commitment_ticks=commitment_ticks,
                    deadline_ticks=deadline_ticks,
                    stall_limit_ticks=stall_limit_ticks,
                ),
                obs,
            )
            req = ActionRequestRecord(
                record_id=self._ledger.next_id("req", self.seat),
                moment_id=moment.moment_id,
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                task_id=None,
                squad_id=squad_id,
                tick=obs.tick,
                request_kind="base_yield",
                emits_new_order=False,
                submitted_to_host=False,
                execution_stage="reference_proposal_only",
                reason=sres.fallback_reason or outcome.reason,
            )
            self._ledger.add_action_request(req)
            requests.append(req)
        else:
            outcome = self._machine.propose_task(
                TaskProposalRequest(
                    goal_id=goal_id,
                    controller=controller_name or f"tasks:{squad_id}",
                    unit_ids=uids,
                    lease_kind=lease_kind,
                    candidate=chosen.plan,
                    lease_ttl_ticks=lease_ttl_ticks,
                    commitment_ticks=commitment_ticks or sres.evaluation_decision.commitment_ticks,
                    deadline_ticks=deadline_ticks,
                    stall_limit_ticks=stall_limit_ticks,
                ),
                obs,
            )
            if outcome.accepted and outcome.task is not None and outcome.lease is not None:
                tid = outcome.task.task_id
                self._squad_by_task[tid] = squad_id
                self._squad_specs[squad_id] = (lease_kind.value, uids)
                self._last_moment_by_task[tid] = moment.moment_id
                self._lease_to_task[outcome.lease.lease_id] = tid
                self._lease_to_moment[outcome.lease.lease_id] = moment.moment_id
                if outcome.order_proposal is not None:
                    prop = outcome.order_proposal
                    self._proposal_to_moment[prop.proposal_id] = moment.moment_id
                    req = ActionRequestRecord(
                        record_id=self._ledger.next_id("req", self.seat),
                        moment_id=moment.moment_id,
                        match_id=self.match_id,
                        match_generation=self.match_generation,
                        seat=self.seat,
                        task_id=tid,
                        squad_id=squad_id,
                        tick=obs.tick,
                        request_kind="order_proposal",
                        proposal_id=prop.proposal_id,
                        action_id=prop.action_id,
                        lease_id=prop.lease_id,
                        lease_grant_seq=prop.lease_grant_seq,
                        command_seq=prop.command_seq,
                        orders=prop.orders,
                        emits_new_order=True,
                        submitted_to_host=False,
                        execution_stage="reference_proposal_only",
                        reason=f"plan={prop.plan_id}",
                    )
                    self._ledger.add_action_request(req)
                    requests.append(req)
            else:
                req = ActionRequestRecord(
                    record_id=self._ledger.next_id("req", self.seat),
                    moment_id=moment.moment_id,
                    match_id=self.match_id,
                    match_generation=self.match_generation,
                    seat=self.seat,
                    task_id=None,
                    squad_id=squad_id,
                    tick=obs.tick,
                    request_kind="blocked_no_request",
                    emits_new_order=False,
                    submitted_to_host=False,
                    execution_stage="reference_proposal_only",
                    reason=outcome.reason,
                )
                self._ledger.add_action_request(req)
                requests.append(req)

        for tr in self._machine.transitions():
            if tr.seq > pre_tr_seq:
                ev_rec = StateTransitionEvidence(
                    record_id=self._ledger.next_id("trn", self.seat),
                    moment_id=moment.moment_id,
                    match_id=self.match_id,
                    match_generation=self.match_generation,
                    seat=self.seat,
                    task_id=tr.task_id,
                    squad_id=squad_id,
                    lease_id=tr.lease_id,
                    tick=tr.tick,
                    transition_seq=tr.seq,
                    transition_kind=tr.kind.value,
                    from_state=tr.from_state,
                    to_state=tr.to_state,
                    reason=tr.reason,
                    event_ids=tr.event_ids,
                )
                self._ledger.add_transition(ev_rec)
                transitions.append(ev_rec)

        return SquadProposalReport(
            moment=moment,
            scorer_result=sres,
            proposal_outcome=outcome,
            action_requests=tuple(requests),
            state_transitions=tuple(transitions),
        )

    def mark_proposals_submitted(
        self,
        proposal_ids: Sequence[str],
        *,
        execution_stage: str = "submitted_to_offline_surrogate",
    ) -> tuple[ActionRequestRecord, ...]:
        """Explicitly record Layer 2 proposals actually dispatched to an external host adapter."""
        updated: list[ActionRequestRecord] = []
        for pid in proposal_ids:
            rec = self._ledger.mark_proposal_submitted(
                pid, submitted_to_host=True, execution_stage=execution_stage
            )
            if rec is not None:
                updated.append(rec)
        return tuple(updated)

    def record_unexecuted_proposals(
        self,
        proposal_ids: Sequence[str],
        *,
        tick: int,
        provenance: AcceptanceProvenance = AcceptanceProvenance.SHADOW_UNEXECUTED,
        reason: str = "not_submitted_to_host",
    ) -> tuple[AcceptanceRecord, ...]:
        """Explicitly log Layer 3 non-execution evidence for proposals never sent to a host."""
        require(
            provenance in (
                AcceptanceProvenance.NOT_SUBMITTED_TO_HOST,
                AcceptanceProvenance.SHADOW_UNEXECUTED,
            ),
            "unexecuted proposal provenance must be NOT_SUBMITTED_TO_HOST or SHADOW_UNEXECUTED",
        )
        out: list[AcceptanceRecord] = []
        req_by_pid = {r.proposal_id: r for r in self._ledger.action_requests if r.proposal_id}
        for pid in proposal_ids:
            req = req_by_pid.get(pid)
            rec = AcceptanceRecord(
                record_id=self._ledger.next_id("acc", self.seat),
                moment_id=req.moment_id if req is not None else self._proposal_to_moment.get(pid),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                task_id=req.task_id if req is not None else None,
                squad_id=req.squad_id if req is not None else "seat_unassigned",
                tick=tick,
                receipt_id=None,
                lease_id=req.lease_id if req is not None else None,
                lease_grant_seq=req.lease_grant_seq if req is not None else None,
                command_seq=req.command_seq if req is not None else 0,
                unit_id=req.orders[0].unit_id if (req is not None and req.orders) else None,
                order_verb=req.orders[0].verb if (req is not None and req.orders) else "",
                status="not_submitted",
                provenance=provenance,
                can_prove_real_live_execution=False,
                reason=reason,
            )
            self._ledger.add_acceptance(rec)
            out.append(rec)
        return tuple(out)

    def step(
        self,
        snapshot_or_obs: HostRawSnapshot | SeatObservation,
        *,
        external_events: Sequence[TaskEvent] = (),
        receipts: Sequence[HostReceipt] = (),
        receipt_provenance: AcceptanceProvenance = AcceptanceProvenance.OFFLINE_COMMAND_CONTROL_SURROGATE,
        extract_events: bool = True,
        scorer: CandidateScorer | None = None,
    ) -> TaskStepReport:
        """Advance one tick using seat-visible observation, canonical events, and host receipts."""
        if isinstance(snapshot_or_obs, SeatObservation):
            require(snapshot_or_obs.seat == self.seat, "cross-seat observation rejected")
            snapshot = raw_snapshot_from_observation(snapshot_or_obs)
        elif isinstance(snapshot_or_obs, HostRawSnapshot):
            require(snapshot_or_obs.seat == self.seat, "cross-seat snapshot rejected")
            snapshot = snapshot_or_obs
        else:
            raise TypeError("expected HostRawSnapshot or SeatObservation")

        for rc in receipts:
            require(isinstance(rc, HostReceipt), "expected HostReceipt")
            require(rc.seat == self.seat, "cross-seat receipt rejected")

        frame = self._obs_adapter.adapt(snapshot)
        self._last_frame = frame
        obs = frame.observation

        if frame.new_match_reset:
            self._event_extractor.reset()
            self._squad_by_task.clear()
            self._squad_specs.clear()
            self._last_moment_by_task.clear()
            self._proposal_to_moment.clear()
            self._lease_to_task.clear()
            self._lease_to_moment.clear()

        extracted: tuple[AnnotatedEvent, ...] = ()
        if extract_events and not frame.clock_rollback:
            extracted = self._event_extractor.extract(
                snapshot,
                frame,
                tracked_goals=tuple(self._machine.goals().values()),
            )

        raw_events = tuple(e.event for e in extracted) + tuple(external_events)
        canonical_evs, batch_dups = canonicalize_events(raw_events, seat=self.seat)

        # Layer 3: log authentic host receipts before machine step (strictly separated from Layer 1/2)
        step_acceptances: list[AcceptanceRecord] = []
        for rc in receipts:
            tid = self._lease_to_task.get(rc.lease_id)
            mid = self._lease_to_moment.get(rc.lease_id) or (
                self._last_moment_by_task.get(tid) if tid is not None else None
            )
            acc = AcceptanceRecord(
                record_id=self._ledger.next_id("acc", self.seat),
                moment_id=mid,
                match_id=rc.match_id,
                match_generation=frame.match_generation,
                seat=rc.seat,
                task_id=tid,
                squad_id=self.squad_id_for_task(tid),
                tick=rc.tick,
                receipt_id=rc.receipt_id,
                lease_id=rc.lease_id,
                lease_grant_seq=rc.lease_grant_seq,
                command_seq=rc.command_seq,
                unit_id=rc.unit_id,
                order_verb=rc.order_verb,
                status=rc.status.value,
                provenance=receipt_provenance,
                can_prove_real_live_execution=(
                    receipt_provenance == AcceptanceProvenance.REAL_HOST_READBACK
                ),
                reason=rc.reason,
            )
            self._ledger.add_acceptance(acc)
            step_acceptances.append(acc)

        # Handle time_ms rollback even if tick did not move backwards (fail-closed!)
        if frame.clock_rollback and not self._machine.clock_fault and (
            self._machine.last_tick is None or obs.tick >= self._machine.last_tick
        ):
            pre_seq = self._machine.transitions()[-1].seq if self._machine.transitions() else 0
            mres = self._machine.step(obs, events=(), receipts=(), evaluator=None)
            extra_directives = list(mres.lease_directives)
            extra_yields = list(mres.base_yields)
            for lid, lease in sorted(self._machine.leases().items()):
                if lease.state.value == "active":
                    ds, ys = self._machine.request_revoke(lid, tick=obs.tick, reason="time_ms_rollback")
                    extra_directives.extend(ds)
                    extra_yields.extend(ys)
            all_tr = tuple(t for t in self._machine.transitions() if t.seq > pre_seq)
            mres = StepResult(
                match_id=mres.match_id,
                seat=mres.seat,
                tick=mres.tick,
                clock_rollback=True,
                new_match_reset=mres.new_match_reset,
                order_proposals=(),
                lease_directives=tuple(extra_directives),
                base_yields=tuple(extra_yields),
                transitions=all_tr,
                authority_records=mres.authority_records,
                ignored_duplicate_event_ids=mres.ignored_duplicate_event_ids,
                debounced_event_ids=mres.debounced_event_ids,
                dropped_events=tuple((e.event_id, "time_ms_rollback") for e in canonical_evs),
                ignored_duplicate_receipt_ids=mres.ignored_duplicate_receipt_ids,
                rejected_receipts=tuple((r.receipt_id, "time_ms_rollback") for r in receipts),
                evaluated_task_ids=(),
            )
            eval_adapter = None
        else:
            eval_adapter = _GuardedControllerEvaluator(
                self,
                frame,
                override_scorer=scorer,
                allow_trained_weights=self._allow_trained_weights,
            )
            mres = self._machine.step(
                obs,
                events=canonical_evs,
                receipts=receipts,
                evaluator=eval_adapter,
            )

        # Track newly granted leases (e.g., on RESUME)
        for d in mres.lease_directives:
            if d.directive_kind == "grant":
                self._lease_to_task[d.lease_id] = d.task_id
                mid = self._last_moment_by_task.get(d.task_id)
                if mid is not None:
                    self._lease_to_moment[d.lease_id] = mid

        step_moments = tuple(r.moment for r in eval_adapter.results) if eval_adapter else ()
        step_suggestions = tuple(r.suggestion_record for r in eval_adapter.results) if eval_adapter else ()

        # Layer 2: record exact action requests emitted (and explicit no-order continues / blocks)
        step_requests: list[ActionRequestRecord] = []
        props_by_task = {p.task_id: p for p in mres.order_proposals}
        for prop in mres.order_proposals:
            mid = self._last_moment_by_task.get(prop.task_id)
            if mid is not None:
                self._proposal_to_moment[prop.proposal_id] = mid
                self._lease_to_moment[prop.lease_id] = mid
            self._lease_to_task[prop.lease_id] = prop.task_id
            req = ActionRequestRecord(
                record_id=self._ledger.next_id("req", self.seat),
                moment_id=mid,
                match_id=self.match_id,
                match_generation=frame.match_generation,
                seat=self.seat,
                task_id=prop.task_id,
                squad_id=self.squad_id_for_task(prop.task_id),
                tick=obs.tick,
                request_kind="order_proposal",
                proposal_id=prop.proposal_id,
                action_id=prop.action_id,
                lease_id=prop.lease_id,
                lease_grant_seq=prop.lease_grant_seq,
                command_seq=prop.command_seq,
                orders=prop.orders,
                emits_new_order=True,
                submitted_to_host=False,
                execution_stage="reference_proposal_only",
                reason=f"plan={prop.plan_id}",
            )
            self._ledger.add_action_request(req)
            step_requests.append(req)

        if eval_adapter is not None:
            directives_by_task = {d.task_id: d for d in mres.lease_directives}
            for tid, sres in eval_adapter.by_task_id.items():
                if tid in props_by_task:
                    continue
                dk = sres.evaluation_decision.kind
                d_for_task = directives_by_task.get(tid)
                if dk == DecisionKind.CONTINUE:
                    rk = "no_order_continue"
                elif dk in (DecisionKind.INTERRUPT_PAUSE, DecisionKind.COMPLETE) and d_for_task is not None:
                    rk = "lease_directive"
                elif dk in (DecisionKind.YIELD_TO_BASE, DecisionKind.ABANDON):
                    rk = "base_yield"
                else:
                    rk = "blocked_no_request"
                req = ActionRequestRecord(
                    record_id=self._ledger.next_id("req", self.seat),
                    moment_id=sres.moment.moment_id,
                    match_id=self.match_id,
                    match_generation=frame.match_generation,
                    seat=self.seat,
                    task_id=tid,
                    squad_id=sres.moment.squad.squad_id,
                    tick=obs.tick,
                    request_kind=rk,
                    lease_id=d_for_task.lease_id if d_for_task is not None else None,
                    lease_grant_seq=d_for_task.grant_seq if d_for_task is not None else None,
                    emits_new_order=False,
                    submitted_to_host=False,
                    execution_stage="reference_proposal_only",
                    reason=sres.fallback_reason or sres.evaluation_decision.reason,
                )
                self._ledger.add_action_request(req)
                step_requests.append(req)

        # Layer 4: record exact TaskStateMachine transitions
        step_transitions: list[StateTransitionEvidence] = []
        for tr in mres.transitions:
            mid = self._last_moment_by_task.get(tr.task_id) if tr.task_id is not None else None
            ev_rec = StateTransitionEvidence(
                record_id=self._ledger.next_id("trn", self.seat),
                moment_id=mid,
                match_id=tr.match_id,
                match_generation=frame.match_generation,
                seat=tr.seat,
                task_id=tr.task_id,
                squad_id=self.squad_id_for_task(tr.task_id),
                lease_id=tr.lease_id,
                tick=tr.tick,
                transition_seq=tr.seq,
                transition_kind=tr.kind.value,
                from_state=tr.from_state,
                to_state=tr.to_state,
                reason=tr.reason,
                event_ids=tr.event_ids,
            )
            self._ledger.add_transition(ev_rec)
            step_transitions.append(ev_rec)

        return TaskStepReport(
            frame=frame,
            extracted_events=extracted,
            canonical_events=canonical_evs,
            batch_duplicate_event_ids=batch_dups,
            moments=step_moments,
            suggestions=step_suggestions,
            action_requests=tuple(step_requests),
            acceptances=tuple(step_acceptances),
            state_transitions=tuple(step_transitions),
            machine_result=mres,
            clock_rollback=frame.clock_rollback or mres.clock_rollback,
            new_match_reset=frame.new_match_reset or mres.new_match_reset,
        )

    def to_dict(self) -> dict[str, Any]:
        body = {
            "match_id": self.match_id,
            "seat": self.seat,
            "evidence_source": self._evidence_source,
            "decision_seq": self._decision_seq,
            "machine": self._machine.to_dict(),
            "obs_adapter": self._obs_adapter.to_dict(),
            "event_extractor": self._event_extractor.to_dict(),
            "ledger": self._ledger.to_dict(),
            "squad_by_task": dict(sorted(self._squad_by_task.items())),
            "squad_specs": {
                k: [v[0], list(v[1])] for k, v in sorted(self._squad_specs.items())
            },
            "last_moment_by_task": dict(sorted(self._last_moment_by_task.items())),
            "proposal_to_moment": dict(sorted(self._proposal_to_moment.items())),
            "lease_to_task": {str(k): v for k, v in sorted(self._lease_to_task.items())},
            "lease_to_moment": {str(k): v for k, v in sorted(self._lease_to_moment.items())},
            "last_frame": self._last_frame.to_dict() if self._last_frame is not None else None,
        }
        return {
            "schema": CONTROLLER_SCHEMA_VERSION,
            "body": body,
            "sha256": canonical_digest(body),
        }

    def state_digest(self) -> str:
        return self.to_dict()["sha256"]

    def to_json(self) -> str:
        return canonical_encode(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        scorer: CandidateScorer | None = None,
        squad_scorers: Mapping[str, CandidateScorer] | None = None,
        menu_config: TaskMenuConfig | None = None,
        allow_trained_weights: bool = False,
    ) -> SeatTaskDecisionController:
        try:
            require(isinstance(data, dict) and set(data) == {"schema", "body", "sha256"},
                    "invalid controller snapshot envelope")
            require(data["schema"] == CONTROLLER_SCHEMA_VERSION,
                    f"unsupported controller schema: {data['schema']!r}")
            body = data["body"]
            require(isinstance(body, dict) and set(body) == CONTROLLER_SNAPSHOT_KEYS,
                    "invalid controller snapshot body keys")
            require(isinstance(data["sha256"], str) and canonical_digest(body) == data["sha256"],
                    "controller snapshot digest mismatch")

            machine = TaskStateMachine.from_dict(body["machine"])
            obs_adapter = PerXsObservationAdapter.from_dict(body["obs_adapter"])
            extractor = HostEventExtractor.from_dict(body["event_extractor"])
            ledger = TaskEvidenceLedger.from_dict(body["ledger"])
            require(
                machine.match_id == body["match_id"]
                and machine.seat == body["seat"]
                and obs_adapter.tracker.match_id == machine.match_id
                and obs_adapter.tracker.seat == machine.seat
                and obs_adapter.tracker.match_generation == machine.match_generation,
                "cross-seat, cross-match, or match_generation controller snapshot mismatch",
            )
            require(is_int(body["decision_seq"]) and body["decision_seq"] >= 0,
                    "invalid decision_seq")
            require(body["decision_seq"] >= len(ledger.moments),
                    "decision_seq smaller than recorded ledger moments")
            for m in ledger.moments:
                require(m.seat == machine.seat, "cross-seat moment in controller ledger")
                require(m.decision_seq <= body["decision_seq"], "ledger moment decision_seq exceeds controller")
            for stream in (
                ledger.suggestions, ledger.action_requests, ledger.acceptances,
                ledger.state_transitions, ledger.observed_effects,
            ):
                for rec in stream:
                    require(rec.seat == machine.seat, "cross-seat record in controller ledger")

            ctrl = cls(
                machine.match_id,
                machine.seat,
                task_config=machine.config,
                menu_config=menu_config,
                scorer=scorer,
                squad_scorers=squad_scorers,
                evidence_source=body["evidence_source"],
                max_ledger_entries=ledger.max_entries,
                allow_trained_weights=allow_trained_weights,
            )
            ctrl._machine = machine
            ctrl._obs_adapter = obs_adapter
            ctrl._event_extractor = extractor
            ctrl._ledger = ledger
            ctrl._decision_seq = body["decision_seq"]

            known_tasks = machine.tasks()
            known_leases = machine.leases()
            ctrl._squad_by_task = {str(k): str(v) for k, v in body["squad_by_task"].items()}
            for tid, sid in ctrl._squad_by_task.items():
                require(tid in known_tasks and bool(sid.strip()),
                        f"squad_by_task references unknown task or blank squad: {tid!r}")

            ctrl._squad_specs = {}
            for k, v in body["squad_specs"].items():
                require(isinstance(k, str) and bool(k.strip()) and isinstance(v, list) and len(v) == 2,
                        "invalid squad_specs entry")
                lk = LeaseKind(v[0])
                uids = tuple(int(u) for u in v[1])
                require(bool(uids) and all(u >= 0 for u in uids) and list(uids) == sorted(set(uids)),
                        "invalid squad_specs unit_ids")
                if lk == LeaseKind.QUEUE:
                    require(len(uids) == 1, "queue squad_specs must have 1 unit")
                ctrl._squad_specs[k] = (lk.value, uids)

            ctrl._last_moment_by_task = {str(k): str(v) for k, v in body["last_moment_by_task"].items()}
            for tid, mid in ctrl._last_moment_by_task.items():
                require(tid in known_tasks and len(mid) == 64, "invalid last_moment_by_task entry")

            ctrl._proposal_to_moment = {str(k): str(v) for k, v in body["proposal_to_moment"].items()}
            for pid, mid in ctrl._proposal_to_moment.items():
                require(bool(pid.strip()) and len(mid) == 64, "invalid proposal_to_moment entry")

            ctrl._lease_to_task = {int(k): str(v) for k, v in body["lease_to_task"].items()}
            for lid, tid in ctrl._lease_to_task.items():
                require(lid in known_leases and known_leases[lid].task_id == tid,
                        f"lease_to_task mismatch for lease {lid}")

            ctrl._lease_to_moment = {int(k): str(v) for k, v in body["lease_to_moment"].items()}
            for lid, mid in ctrl._lease_to_moment.items():
                require(lid in known_leases and len(mid) == 64,
                        f"lease_to_moment mismatch for lease {lid}")

            ctrl._last_frame = (
                ObservedHostFrame.from_dict(body["last_frame"])
                if body["last_frame"] is not None
                else None
            )
            if ctrl._last_frame is not None:
                require(
                    ctrl._last_frame.observation.match_id == machine.match_id
                    and ctrl._last_frame.observation.seat == machine.seat
                    and ctrl._last_frame.match_generation == machine.match_generation,
                    "last_frame seat/match/generation mismatch",
                )
            ledger.verify_layer_separation(allow_trained_weights=allow_trained_weights)
            return ctrl
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed controller snapshot: {exc}") from exc

    @classmethod
    def from_json(
        cls,
        raw: str,
        *,
        scorer: CandidateScorer | None = None,
        squad_scorers: Mapping[str, CandidateScorer] | None = None,
        menu_config: TaskMenuConfig | None = None,
        allow_trained_weights: bool = False,
    ) -> SeatTaskDecisionController:
        require(isinstance(raw, str), "expected JSON string")
        return cls.from_dict(
            json.loads(raw),
            scorer=scorer,
            squad_scorers=squad_scorers,
            menu_config=menu_config,
            allow_trained_weights=allow_trained_weights,
        )
