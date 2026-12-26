"""Seat-visible candidate menu and bounded feature builder for task decision moments.

Pure Python standard library ONLY. Consumes strictly seat-visible ``SeatObservation``,
``Goal``, ``TaskInstance``, ``UnitLease``, own task history, and trigger events.
Never touches referee state, hidden opponent state, or ``sim.World``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

from tools.task_host_adapter import ObservationSource
from tools.task_model import (
    DecisionKind,
    EventKind,
    Goal,
    GoalState,
    LeaseKind,
    LeaseState,
    ObservedContact,
    ObservedOwnUnit,
    PlanCandidate,
    SeatObservation,
    TaskConfig,
    TaskEvent,
    TaskInstance,
    TaskState,
    TERMINAL_TASK_STATES,
    TransitionKind,
    TransitionRecord,
    UnitLease,
    UnitOrderSpec,
    canonical_digest,
)
from .progress import PROGRESS_UNKNOWN_FIELD, TaskProgressTracker
from .schema import (
    CANDIDATE_FEATURE_NAMES,
    CANDIDATE_SLOTS,
    OBSERVATION_FEATURE_NAMES,
    SquadIdentity,
    TaskCandidateSpec,
    TaskDecisionMoment,
    TaskIntentSummary,
    TriggerKind,
    clamp01,
    is_finite_number,
    norm_pos,
    require,
)

DEFENSE_KINDS = frozenset((
    "town_center",
    "castle",
    "tower",
    "watch_tower",
    "guard_tower",
    "keep",
))

PERIODIC_TRIGGER_REASONS = frozenset((
    "commitment_expired",
    "action_completed",
    "pause_duration_exceeded",
    "periodic_review",
))


@dataclass(frozen=True, slots=True)
class TaskMenuConfig:
    """Bounded deterministic parameters for seat-visible candidate generation."""
    detour_offset: float = 5.5
    disengage_distance: float = 6.5
    defense_danger_radius: float = 8.5
    near_enemy_radius: float = 8.0
    arrival_radius: float = 1.75
    min_coord: float = 0.5
    max_coord: float = 250.0
    default_commitment_ticks: int = 8

    def __post_init__(self) -> None:
        for name in (
            "detour_offset", "disengage_distance", "defense_danger_radius",
            "near_enemy_radius", "arrival_radius",
        ):
            val = getattr(self, name)
            require(is_finite_number(val) and val > 0.0, f"{name} must be positive finite number")
        require(is_finite_number(self.min_coord) and is_finite_number(self.max_coord)
                and self.max_coord > self.min_coord, "invalid coord bounds")
        require(type(self.default_commitment_ticks) is int and self.default_commitment_ticks > 0,
                "invalid default_commitment_ticks")


def _clamp_point(pt: tuple[float, float], cfg: TaskMenuConfig) -> tuple[float, float]:
    return (
        round(max(cfg.min_coord, min(cfg.max_coord, float(pt[0]))), 3),
        round(max(cfg.min_coord, min(cfg.max_coord, float(pt[1]))), 3),
    )


def _point_to_segment_distance(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = p[0] - a[0], p[1] - a[1]
    seg_len2 = vx * vx + vy * vy
    if seg_len2 <= 1e-12:
        return math.hypot(wx, wy)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len2))
    cx, cy = a[0] + t * vx, a[1] + t * vy
    return math.hypot(p[0] - cx, p[1] - cy)


def _enemy_contacts(obs: SeatObservation, *, include_memory: bool = False) -> tuple[ObservedContact, ...]:
    friendly = set(obs.allies) | {obs.seat}
    vis = [c for c in obs.visible_contacts if c.owner not in friendly]
    if not include_memory:
        return tuple(vis)
    vis_ids = {c.contact_id for c in vis}
    mem = [c for c in obs.memory_contacts if c.owner not in friendly and c.contact_id not in vis_ids]
    return tuple(vis + mem)


def _visible_or_known_defenses(obs: SeatObservation) -> tuple[ObservedContact, ...]:
    return tuple(
        c for c in _enemy_contacts(obs, include_memory=True)
        if c.finished and c.kind in DEFENSE_KINDS
    )


def _squad_centroid(units: Sequence[ObservedOwnUnit]) -> tuple[float, float]:
    if not units:
        return (0.0, 0.0)
    n = float(len(units))
    return (
        sum(u.pos[0] for u in units) / n,
        sum(u.pos[1] for u in units) / n,
    )


def _squad_hazards(
    obs: SeatObservation,
    squad_id: str,
    unit_ids: Sequence[int],
    *,
    defenses: Sequence[ObservedContact],
    squad_units: Sequence[ObservedOwnUnit],
    cfg: TaskMenuConfig,
) -> tuple[str, ...]:
    """Identify seat-visible hazards strictly scoped to this squad."""
    uid_set = set(unit_ids)
    matched: set[str] = set()
    for h in obs.active_hazards:
        if ":unit:" in h:
            tail = h.rsplit(":unit:", 1)[-1]
            if tail.isdigit() and int(tail) in uid_set:
                matched.add(h)
        elif ":squad:" in h:
            tail = h.rsplit(":squad:", 1)[-1]
            if tail == squad_id:
                matched.add(h)
        else:
            # Generic seat-level hazard key (e.g. "route_hazard:defense")
            matched.add(h)
    for d in defenses:
        for u in squad_units:
            if math.hypot(u.pos[0] - d.pos[0], u.pos[1] - d.pos[1]) <= cfg.defense_danger_radius:
                matched.add(f"route_hazard:defense:unit:{u.unit_id}")
    return tuple(sorted(matched))


def _route_is_safe(
    start: tuple[float, float],
    dest: tuple[float, float],
    defenses: Sequence[ObservedContact],
    cfg: TaskMenuConfig,
    *,
    active_squad_hazards: Sequence[str],
    is_direct_route: bool,
) -> bool:
    if is_direct_route and any("defense" in h or "route_blocked" in h for h in active_squad_hazards):
        return False
    for d in defenses:
        if _point_to_segment_distance(d.pos, start, dest) <= cfg.defense_danger_radius:
            return False
    return True


def classify_trigger_kind(
    *,
    is_initial_proposal: bool,
    trigger_reason: str,
    trigger_events: Sequence[TaskEvent],
) -> TriggerKind:
    if is_initial_proposal:
        return TriggerKind.INITIAL_PROPOSAL
    non_periodic = [e for e in trigger_events if e.kind != EventKind.COMMITMENT_EXPIRED]
    if non_periodic:
        return TriggerKind.EVENT_RECOMPARE
    if trigger_reason in PERIODIC_TRIGGER_REASONS:
        return TriggerKind.PERIODIC_REVIEW
    return TriggerKind.EVENT_RECOMPARE


class TaskMenuBuilder:
    """Deterministic builder producing seat-visible TaskDecisionMoments for one squad/task."""

    def __init__(self, config: TaskMenuConfig | None = None) -> None:
        self._cfg = config or TaskMenuConfig()

    @property
    def config(self) -> TaskMenuConfig:
        return self._cfg

    def build_moment(
        self,
        *,
        observation: SeatObservation,
        match_generation: int,
        time_ms: int,
        decision_seq: int,
        squad: SquadIdentity,
        goal: Goal,
        task: TaskInstance | None,
        lease: UnitLease | None,
        task_config: TaskConfig,
        trigger_reason: str,
        trigger_events: Sequence[TaskEvent] = (),
        own_history: Sequence[TransitionRecord] = (),
        observation_source: ObservationSource = ObservationSource.DERIVED_SEAT_LOCAL,
        unknown_fields: Sequence[str] = (),
        clock_fault: bool = False,
        owner_lookup: Callable[[int], UnitLease | None] | None = None,
        evidence_source: str = "offline_stdlib_unit",
        progress: TaskProgressTracker | None = None,
    ) -> TaskDecisionMoment:
        """Build a canonical, seat-visible-only TaskDecisionMoment with legal mask & features."""
        require(observation.match_id == squad.match_id and observation.seat == squad.seat,
                "cross-match or cross-seat observation rejected by TaskMenuBuilder")
        require(goal.match_id == observation.match_id and goal.seat == observation.seat,
                "cross-match or cross-seat goal rejected by TaskMenuBuilder")
        for ev in trigger_events:
            require(ev.match_id == observation.match_id and ev.seat == observation.seat,
                    "cross-match or cross-seat event rejected by TaskMenuBuilder")

        is_initial = task is None
        is_executing = task is not None and task.state == TaskState.EXECUTING
        is_paused = task is not None and task.state == TaskState.PAUSED
        own_map = {u.unit_id: u for u in observation.own_units}
        squad_units = tuple(own_map[uid] for uid in squad.unit_ids if uid in own_map)
        all_units_available = (
            len(squad_units) == len(squad.unit_ids)
            and all(u.is_available_for(squad.lease_kind) for u in squad_units)
        )

        # Authority & integrity check (fail-closed -> only yield_to_base remains legal)
        authority_proven = True
        authority_issue = ""
        if clock_fault:
            authority_proven, authority_issue = False, "clock_fault"
        elif goal.state != GoalState.ACTIVE:
            authority_proven, authority_issue = False, f"goal_{goal.state.value}"
        elif goal.deadline_tick is not None and observation.tick >= goal.deadline_tick:
            authority_proven, authority_issue = False, "goal_deadline_expired"
        elif not all_units_available:
            authority_proven, authority_issue = False, "squad_units_unavailable"
        elif task is not None and task.state in TERMINAL_TASK_STATES:
            authority_proven, authority_issue = False, f"task_terminal:{task.state.value}"
        elif task is not None and observation.tick >= task.deadline_tick:
            authority_proven, authority_issue = False, "task_deadline_expired"
        elif is_executing:
            assert task is not None
            if lease is None:
                authority_proven, authority_issue = False, "missing_active_lease"
            elif lease.state != LeaseState.ACTIVE:
                authority_proven, authority_issue = False, f"lease_not_active:{lease.state.value}"
            elif (
                task.active_lease_id != lease.lease_id
                or task.active_lease_grant_seq != lease.grant_seq
            ):
                authority_proven, authority_issue = False, "lease_binding_mismatch"
            elif observation.tick >= lease.expires_tick:
                authority_proven, authority_issue = False, "lease_expired"
            elif lease.unit_ids != task.unit_ids:
                authority_proven, authority_issue = False, "lease_units_mismatch"
            elif owner_lookup is not None:
                for uid in task.unit_ids:
                    cur_owner = owner_lookup(uid)
                    if cur_owner is None or cur_owner.lease_id != lease.lease_id:
                        authority_proven, authority_issue = False, "unproven_unit_ownership"
                        break
        elif is_initial and owner_lookup is not None:
            for uid in squad.unit_ids:
                if owner_lookup(uid) is not None:
                    authority_proven, authority_issue = False, "units_already_owned"
                    break

        # Canonical sorted trigger events for zero-jitter reproducibility
        sorted_events = tuple(sorted(
            trigger_events,
            key=lambda e: (e.tick, e.kind.value, e.cause_key, e.event_id),
        ))
        trigger_event_ids = tuple(e.event_id for e in sorted_events)
        trigger_cause_keys = tuple(e.cause_key for e in sorted_events)
        trigger_kind = classify_trigger_kind(
            is_initial_proposal=is_initial,
            trigger_reason=trigger_reason,
            trigger_events=sorted_events,
        )

        # Seat-visible targets, enemies, defenses, hazards
        centroid = _squad_centroid(squad_units)
        visible_enemies = _enemy_contacts(observation, include_memory=False)
        defenses = _visible_or_known_defenses(observation)
        squad_hazards = _squad_hazards(
            observation, squad.squad_id, squad.unit_ids,
            defenses=defenses, squad_units=squad_units, cfg=self._cfg,
        )

        target_contact: ObservedContact | None = None
        target_in_memory = False
        if goal.target_contact_id is not None:
            target_contact = observation.visible_contact(goal.target_contact_id)
            if target_contact is None:
                mem = next((c for c in observation.memory_contacts
                            if c.contact_id == goal.target_contact_id), None)
                if mem is not None:
                    target_in_memory = True
                    target_contact_pos: tuple[float, float] | None = mem.pos
                else:
                    target_contact_pos = None
            else:
                target_contact_pos = target_contact.pos
        else:
            target_contact_pos = None

        dest_anchor: tuple[float, float] | None = (
            target_contact.pos
            if target_contact is not None
            else (goal.target_point if goal.target_point is not None else target_contact_pos)
        )

        nearest_def_dist = min(
            (math.hypot(centroid[0] - d.pos[0], centroid[1] - d.pos[1]) for d in defenses),
            default=999.0,
        )
        nearest_def = min(
            defenses,
            key=lambda d: math.hypot(centroid[0] - d.pos[0], centroid[1] - d.pos[1]),
            default=None,
        )

        # Interrupt cause & clearance (aligned with TaskStateMachine._validate_resume_legality)
        cause = task.interrupt_cause if task is not None else None
        cause_cleared = (
            cause is None
            or (cause.cleared and cause.cause_key not in observation.active_hazards)
        )
        within_commitment = (
            task is not None and observation.tick < task.commitment_until_tick
        )

        history_list = tuple(own_history)
        history_digest = canonical_digest([h.to_dict() for h in history_list])
        intent = TaskIntentSummary(
            task_id=task.task_id if task is not None else None,
            goal_id=goal.goal_id,
            goal_kind=goal.kind,
            task_state=task.state.value if task is not None else "unopened",
            plan_id=task.plan_id if task is not None else "",
            plan_signature=task.plan_signature if task is not None else "",
            route_tag=task.route_tag if task is not None else "",
            commitment_until_tick=task.commitment_until_tick if task is not None else observation.tick,
            within_commitment=within_commitment,
            deadline_tick=task.deadline_tick if task is not None else goal.deadline_tick,
            progress_metric=task.progress.metric if task is not None else 0.0,
            last_progress_tick=task.progress.last_progress_tick if task is not None else observation.tick,
            stalled=task.progress.stalled if task is not None else False,
            resume_count=task.resume_count if task is not None else 0,
            adjust_count=task.adjust_count if task is not None else 0,
            interrupt_cause=cause,
            cause_cleared=cause_cleared,
            suspended_plan_signature=task.suspended_plan_signature if task is not None else None,
            suspended_action_signature=task.suspended_action_signature if task is not None else None,
            suspended_route_tag=task.suspended_route_tag if task is not None else None,
            active_lease_id=task.active_lease_id if task is not None else None,
            active_lease_grant_seq=task.active_lease_grant_seq if task is not None else None,
            lease_expires_tick=lease.expires_tick if lease is not None else None,
            own_history_digest=history_digest,
            own_history_count=len(history_list),
        )

        obs_features = self._build_observation_features(
            observation=observation,
            squad=squad,
            squad_units=squad_units,
            centroid=centroid,
            goal=goal,
            task=task,
            lease=lease,
            target_contact=target_contact,
            target_in_memory=target_in_memory,
            visible_enemies=visible_enemies,
            defenses=defenses,
            nearest_def_dist=nearest_def_dist,
            squad_hazards=squad_hazards,
            trigger_kind=trigger_kind,
            trigger_events=sorted_events,
            history=history_list,
            is_initial=is_initial,
            is_executing=is_executing,
            is_paused=is_paused,
            within_commitment=within_commitment,
            cause_cleared=cause_cleared,
            progress=progress,
        )
        moment_unknowns = set(unknown_fields)
        if is_executing and progress is not None and not progress.measurable:
            moment_unknowns.add(PROGRESS_UNKNOWN_FIELD)

        # Build canonical 13-slot candidate menu
        candidates = self._build_candidates(
            observation=observation,
            squad=squad,
            squad_units=squad_units,
            centroid=centroid,
            goal=goal,
            task=task,
            lease=lease,
            task_config=task_config,
            target_contact=target_contact,
            target_in_memory=target_in_memory,
            dest_anchor=dest_anchor,
            defenses=defenses,
            nearest_def=nearest_def,
            visible_enemies=visible_enemies,
            squad_hazards=squad_hazards,
            is_initial=is_initial,
            is_executing=is_executing,
            is_paused=is_paused,
            cause_cleared=cause_cleared,
            authority_proven=authority_proven,
            authority_issue=authority_issue,
            owner_lookup=owner_lookup,
        )
        legal_mask = tuple(c.legal for c in candidates)
        legal_indices = tuple(i for i, ok in enumerate(legal_mask) if ok)

        return TaskDecisionMoment(
            match_id=observation.match_id,
            match_generation=match_generation,
            seat=observation.seat,
            tick=observation.tick,
            time_ms=time_ms,
            decision_seq=decision_seq,
            squad=squad,
            intent=intent,
            trigger_kind=trigger_kind,
            trigger_reason=trigger_reason,
            trigger_event_ids=trigger_event_ids,
            trigger_cause_keys=trigger_cause_keys,
            active_squad_hazards=squad_hazards,
            observation_digest=observation.digest(),
            observation_source=observation_source.value,
            unknown_fields=tuple(moment_unknowns),
            observation_features=obs_features,
            candidates=candidates,
            legal_mask=legal_mask,
            legal_indices=legal_indices,
            authority_proven=authority_proven,
            authority_issue=authority_issue,
            evidence_source=evidence_source,
        )

    def _build_observation_features(
        self,
        *,
        observation: SeatObservation,
        squad: SquadIdentity,
        squad_units: Sequence[ObservedOwnUnit],
        centroid: tuple[float, float],
        goal: Goal,
        task: TaskInstance | None,
        lease: UnitLease | None,
        target_contact: ObservedContact | None,
        target_in_memory: bool,
        visible_enemies: Sequence[ObservedContact],
        defenses: Sequence[ObservedContact],
        nearest_def_dist: float,
        squad_hazards: Sequence[str],
        trigger_kind: TriggerKind,
        trigger_events: Sequence[TaskEvent],
        history: Sequence[TransitionRecord],
        is_initial: bool,
        is_executing: bool,
        is_paused: bool,
        within_commitment: bool,
        cause_cleared: bool,
        progress: TaskProgressTracker | None,
    ) -> tuple[float, ...]:
        n = len(squad_units)
        if n > 0:
            hp_ratios = [clamp01(u.hp / u.max_hp) for u in squad_units]
            mean_hp_ratio = clamp01(sum(hp_ratios) / n)
            min_hp_ratio = min(hp_ratios)
            wounded_frac = clamp01(sum(1 for r in hp_ratios if r < 0.999) / n)
            idle_frac = clamp01(sum(1 for u in squad_units if u.order_verb == "idle") / n)
            atk_frac = clamp01(sum(1 for u in squad_units if u.order_verb in ("attack", "assault")) / n)
            mov_frac = clamp01(sum(1 for u in squad_units if u.order_verb == "move") / n)
            grd_frac = clamp01(sum(1 for u in squad_units if u.order_verb == "guard") / n)
        else:
            mean_hp_ratio = min_hp_ratio = wounded_frac = 0.0
            idle_frac = atk_frac = mov_frac = grd_frac = 0.0

        has_target_contact = 1.0 if goal.target_contact_id is not None else 0.0
        target_visible = 1.0 if target_contact is not None else 0.0
        target_mem = 1.0 if target_in_memory else 0.0
        target_dist = (
            norm_pos(math.hypot(centroid[0] - target_contact.pos[0], centroid[1] - target_contact.pos[1]), 15.0)
            if target_contact is not None and n > 0
            else 1.0
        )
        target_hp_ratio = (
            norm_pos(target_contact.hp, 100.0)
            if target_contact is not None and target_contact.hp is not None
            else 0.0
        )
        has_target_pt = 1.0 if goal.target_point is not None else 0.0
        target_pt_dist = (
            norm_pos(math.hypot(centroid[0] - goal.target_point[0], centroid[1] - goal.target_point[1]), 15.0)
            if goal.target_point is not None and n > 0
            else 1.0
        )

        near_enemies = sum(
            1 for c in visible_enemies
            if n > 0 and math.hypot(centroid[0] - c.pos[0], centroid[1] - c.pos[1]) <= self._cfg.near_enemy_radius
        )
        ev_kinds = {e.kind for e in trigger_events}
        deadline_rem = (
            max(0, task.deadline_tick - observation.tick)
            if task is not None
            else (max(0, goal.deadline_tick - observation.tick) if goal.deadline_tick is not None else 240)
        )
        lease_rem = max(0, lease.expires_tick - observation.tick) if lease is not None else 0
        commit_rem = max(0, task.commitment_until_tick - observation.tick) if task is not None else 0
        # Prefer the tick of the last effect this seat saw over the tick T0 was told about it.
        last_effect = progress.last_effect_tick if progress is not None else None
        since_prog = 0
        stalled = False
        if task is not None:
            since_prog = max(0, observation.tick - (
                last_effect if last_effect is not None else task.progress.last_progress_tick
            ))
            stalled = task.progress.stalled and (
                last_effect is None or since_prog >= task.progress.stall_limit_ticks
            )
        pop_ratio = clamp01(observation.pop / max(1, observation.pop_limit))

        recent_continue = sum(1 for h in history if h.kind == TransitionKind.CONTINUE)
        recent_adjust = sum(1 for h in history if h.kind == TransitionKind.ADJUST)
        recent_pause = sum(1 for h in history if h.kind == TransitionKind.PAUSE)

        vec = (
            norm_pos(n, 8.0),
            mean_hp_ratio,
            min_hp_ratio,
            wounded_frac,
            1.0 if squad.lease_kind == LeaseKind.QUEUE else 0.0,
            idle_frac,
            atk_frac,
            mov_frac,
            grd_frac,
            has_target_contact,
            target_visible,
            target_mem,
            target_dist,
            target_hp_ratio,
            has_target_pt,
            target_pt_dist,
            norm_pos(len(visible_enemies), 10.0),
            norm_pos(near_enemies, 6.0),
            norm_pos(len(defenses), 4.0),
            norm_pos(nearest_def_dist, 12.0),
            norm_pos(len(observation.active_hazards), 4.0),
            1.0 if squad_hazards else 0.0,
            norm_pos(len(observation.cleared_causes), 4.0),
            1.0 if is_executing else 0.0,
            1.0 if is_paused else 0.0,
            1.0 if is_initial else 0.0,
            1.0 if within_commitment else 0.0,
            norm_pos(commit_rem, 16.0),
            norm_pos(deadline_rem, 120.0),
            norm_pos(lease_rem, 40.0),
            norm_pos(task.progress.metric, 40.0) if task is not None else 0.0,
            norm_pos(since_prog, 24.0),
            1.0 if stalled else 0.0,
            norm_pos(task.resume_count, 4.0) if task is not None else 0.0,
            norm_pos(task.adjust_count, 6.0) if task is not None else 0.0,
            1.0 if cause_cleared else 0.0,
            1.0 if trigger_kind == TriggerKind.EVENT_RECOMPARE else 0.0,
            1.0 if trigger_kind == TriggerKind.PERIODIC_REVIEW else 0.0,
            1.0 if EventKind.UNDER_ATTACK in ev_kinds else 0.0,
            1.0 if EventKind.HAZARD_DETECTED in ev_kinds else 0.0,
            1.0 if EventKind.ROUTE_BLOCKED in ev_kinds else 0.0,
            1.0 if EventKind.TARGET_NOT_VISIBLE in ev_kinds else 0.0,
            1.0 if EventKind.PROGRESS_STALLED in ev_kinds else 0.0,
            1.0 if EventKind.RESUME_CHECK in ev_kinds else 0.0,
            norm_pos(len(trigger_events), 4.0),
            norm_pos(observation.stock[0], 500.0),
            norm_pos(observation.stock[1], 500.0),
            norm_pos(observation.stock[2], 500.0),
            norm_pos(observation.stock[3], 500.0),
            pop_ratio,
            norm_pos(len(history), 16.0),
            norm_pos(recent_continue, 8.0),
            norm_pos(recent_adjust, 6.0),
            norm_pos(recent_pause, 4.0),
        )
        require(len(vec) == len(OBSERVATION_FEATURE_NAMES), "observation feature length drift")
        return vec

    def _compute_detour_points(
        self,
        centroid: tuple[float, float],
        dest: tuple[float, float] | None,
        nearest_def: ObservedContact | None,
        visible_enemies: Sequence[ObservedContact],
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        cfg = self._cfg
        if dest is not None:
            dx, dy = dest[0] - centroid[0], dest[1] - centroid[1]
            dist = math.hypot(dx, dy)
            mid = ((centroid[0] + dest[0]) * 0.5, (centroid[1] + dest[1]) * 0.5)
            if dist > 1e-3:
                ux, uy = dx / dist, dy / dist
                nx, ny = -uy, ux
            else:
                nx, ny = 0.0, -1.0
        else:
            mid = centroid
            nx, ny = 0.0, -1.0

        # Ensure north is smaller-y (or negative-x tie) and south is opposite deterministically
        if ny > 0.0 or (abs(ny) <= 1e-9 and nx > 0.0):
            nx, ny = -nx, -ny
        north_pt = _clamp_point((mid[0] + cfg.detour_offset * nx, mid[1] + cfg.detour_offset * ny), cfg)
        south_pt = _clamp_point((mid[0] - cfg.detour_offset * nx, mid[1] - cfg.detour_offset * ny), cfg)

        # Disengage point moves directly away from nearest visible defense or enemy
        threat_pos = (
            nearest_def.pos
            if nearest_def is not None
            else (
                min(visible_enemies, key=lambda c: math.hypot(c.pos[0] - centroid[0], c.pos[1] - centroid[1])).pos
                if visible_enemies
                else None
            )
        )
        if threat_pos is not None:
            rx, ry = centroid[0] - threat_pos[0], centroid[1] - threat_pos[1]
            rdist = math.hypot(rx, ry)
            if rdist > 1e-3:
                ux, uy = rx / rdist, ry / rdist
            else:
                ux, uy = -1.0, 0.0
        else:
            ux, uy = -1.0, 0.0
        disengage_pt = _clamp_point(
            (centroid[0] + cfg.disengage_distance * ux, centroid[1] + cfg.disengage_distance * uy),
            cfg,
        )
        return north_pt, south_pt, disengage_pt

    def _build_candidates(
        self,
        *,
        observation: SeatObservation,
        squad: SquadIdentity,
        squad_units: Sequence[ObservedOwnUnit],
        centroid: tuple[float, float],
        goal: Goal,
        task: TaskInstance | None,
        lease: UnitLease | None,
        task_config: TaskConfig,
        target_contact: ObservedContact | None,
        target_in_memory: bool,
        dest_anchor: tuple[float, float] | None,
        defenses: Sequence[ObservedContact],
        nearest_def: ObservedContact | None,
        visible_enemies: Sequence[ObservedContact],
        squad_hazards: Sequence[str],
        is_initial: bool,
        is_executing: bool,
        is_paused: bool,
        cause_cleared: bool,
        authority_proven: bool,
        authority_issue: str,
        owner_lookup: Callable[[int], UnitLease | None] | None,
    ) -> tuple[TaskCandidateSpec, ...]:
        cfg = self._cfg
        north_pt, south_pt, disengage_pt = self._compute_detour_points(
            centroid, dest_anchor, nearest_def, visible_enemies
        )
        is_queue = squad.lease_kind == LeaseKind.QUEUE

        # Build reusable PlanCandidates when units are known
        primary_plan: PlanCandidate | None = None
        primary_illegal = ""
        if is_queue:
            if goal.target_item:
                verb = "research" if goal.kind == "research" else "train"
                primary_plan = PlanCandidate(
                    plan_id=f"{goal.kind}_primary_{goal.target_item}",
                    orders=(UnitOrderSpec(squad.unit_ids[0], verb, item=goal.target_item),),
                    route_tag="queue_primary",
                    route_safe=True,
                    commitment_ticks=cfg.default_commitment_ticks,
                )
            else:
                primary_illegal = "missing_goal_target_item"
        else:
            if target_contact is not None:
                route_safe = _route_is_safe(
                    centroid, target_contact.pos, defenses, cfg,
                    active_squad_hazards=squad_hazards, is_direct_route=True,
                )
                primary_plan = PlanCandidate(
                    plan_id=f"{goal.kind}_direct",
                    orders=tuple(
                        UnitOrderSpec(uid, "attack", target_id=target_contact.contact_id)
                        for uid in squad.unit_ids
                    ),
                    route_tag="route_direct",
                    route_safe=route_safe,
                    commitment_ticks=cfg.default_commitment_ticks,
                )
            elif goal.target_point is not None:
                route_safe = _route_is_safe(
                    centroid, goal.target_point, defenses, cfg,
                    active_squad_hazards=squad_hazards, is_direct_route=True,
                )
                primary_plan = PlanCandidate(
                    plan_id=f"{goal.kind}_move_direct",
                    orders=tuple(
                        UnitOrderSpec(uid, "move", point=goal.target_point)
                        for uid in squad.unit_ids
                    ),
                    route_tag="route_direct",
                    route_safe=route_safe,
                    commitment_ticks=cfg.default_commitment_ticks,
                )
            else:
                primary_illegal = "no_visible_target_or_point"

        def _make_move_plan(plan_id: str, route_tag: str, pt: tuple[float, float]) -> PlanCandidate:
            safe = _route_is_safe(
                centroid, pt, defenses, cfg,
                active_squad_hazards=(), is_direct_route=False,
            )
            return PlanCandidate(
                plan_id=plan_id,
                orders=tuple(UnitOrderSpec(uid, "move", point=pt) for uid in squad.unit_ids),
                route_tag=route_tag,
                route_safe=safe,
                commitment_ticks=cfg.default_commitment_ticks,
            )

        detour_north_plan = None if is_queue else _make_move_plan("detour_north", "route_detour_north", north_pt)
        detour_south_plan = None if is_queue else _make_move_plan("detour_south", "route_detour_south", south_pt)
        disengage_plan = None if is_queue else _make_move_plan("disengage_safe", "route_disengage_safe", disengage_pt)
        guard_plan = None if is_queue else PlanCandidate(
            plan_id="guard_hold",
            orders=tuple(UnitOrderSpec(uid, "guard") for uid in squad.unit_ids),
            route_tag="route_guard_hold",
            route_safe=not any("defense" in h for h in squad_hazards),
            commitment_ticks=cfg.default_commitment_ticks,
        )

        # Resume prerequisite checks (mirrors TaskStateMachine._validate_resume_legality!)
        resume_units_free = True
        if owner_lookup is not None:
            for uid in squad.unit_ids:
                if owner_lookup(uid) is not None:
                    resume_units_free = False
                    break

        def _check_resume_plan(plan: PlanCandidate | None, missing_reason: str) -> tuple[bool, str]:
            if not is_paused or task is None:
                return False, "not_paused"
            if not authority_proven:
                return False, authority_issue
            if task.resume_count >= task_config.max_resumes_per_task:
                return False, "max_resumes_exceeded"
            if not resume_units_free:
                return False, "units_owned_or_pending_handover"
            if plan is None:
                return False, missing_reason
            if not plan.route_safe:
                return False, "route_unsafe_visible_defense"
            same_plan = (
                task.suspended_plan_signature is not None
                and plan.plan_signature == task.suspended_plan_signature
            )
            same_action = (
                task.suspended_action_signature is not None
                and plan.orders_signature() == task.suspended_action_signature
            )
            same_route = (
                bool(task.suspended_route_tag)
                and plan.route_tag == task.suspended_route_tag
            )
            if not cause_cleared and (same_plan or same_action or same_route):
                return False, "cause_not_cleared_old_route_forbidden"
            return True, ""

        # Completion evidence (strictly seat-visible!)
        goal_completed_evidence = False
        if is_executing and authority_proven:
            if is_queue:
                goal_completed_evidence = all(not u.queue for u in squad_units)
            elif goal.target_contact_id is not None:
                goal_completed_evidence = (
                    target_contact is None
                    and not target_in_memory
                    and all(u.order_verb == "idle" for u in squad_units)
                )
            elif goal.target_point is not None:
                goal_completed_evidence = all(
                    math.hypot(u.pos[0] - goal.target_point[0], u.pos[1] - goal.target_point[1])
                    <= cfg.arrival_radius
                    for u in squad_units
                )

        def _cand_features(
            kind: DecisionKind,
            plan: PlanCandidate | None,
            *,
            emits_new_order: bool,
            is_detour_or_defensive: bool = False,
            dest_pt: tuple[float, float] | None = None,
        ) -> tuple[float, ...]:
            preserves_plan = (
                kind == DecisionKind.CONTINUE
                or (task is not None and plan is not None and plan.plan_signature == task.plan_signature)
            )
            preserves_route = (
                kind == DecisionKind.CONTINUE
                or (task is not None and plan is not None and plan.route_tag == task.route_tag)
            )
            changes_orders = (
                emits_new_order
                and (
                    task is None
                    or task.current_action is None
                    or plan is None
                    or task.current_action.signature() != plan.orders_signature()
                )
            )
            matches_susp_plan = (
                task is not None and plan is not None
                and task.suspended_plan_signature is not None
                and plan.plan_signature == task.suspended_plan_signature
            )
            matches_susp_route = (
                task is not None and plan is not None
                and bool(task.suspended_route_tag)
                and plan.route_tag == task.suspended_route_tag
            )
            route_safe = True if plan is None else plan.route_safe
            disp = (
                norm_pos(math.hypot(dest_pt[0] - centroid[0], dest_pt[1] - centroid[1]), 12.0)
                if dest_pt is not None and squad_units
                else 0.0
            )
            moves_away = 0.0
            if dest_pt is not None and nearest_def is not None and squad_units:
                d_before = math.hypot(centroid[0] - nearest_def.pos[0], centroid[1] - nearest_def.pos[1])
                d_after = math.hypot(dest_pt[0] - nearest_def.pos[0], dest_pt[1] - nearest_def.pos[1])
                moves_away = 1.0 if d_after > d_before + 0.5 else 0.0
            moves_toward = 0.0
            if dest_pt is not None and dest_anchor is not None and squad_units:
                t_before = math.hypot(centroid[0] - dest_anchor[0], centroid[1] - dest_anchor[1])
                t_after = math.hypot(dest_pt[0] - dest_anchor[0], dest_pt[1] - dest_anchor[1])
                moves_toward = 1.0 if t_after + 0.25 < t_before else 0.0
            targets_vis = (
                1.0
                if plan is not None and any(
                    o.verb == "attack" and observation.visible_contact(o.target_id) is not None
                    for o in plan.orders
                )
                else 0.0
            )
            vec = (
                1.0 if kind == DecisionKind.YIELD_TO_BASE else 0.0,
                1.0 if kind == DecisionKind.CONTINUE else 0.0,
                1.0 if kind == DecisionKind.ADJUST else 0.0,
                1.0 if kind == DecisionKind.INTERRUPT_PAUSE else 0.0,
                1.0 if kind == DecisionKind.RESUME else 0.0,
                1.0 if kind == DecisionKind.COMPLETE else 0.0,
                1.0 if kind == DecisionKind.ABANDON else 0.0,
                1.0 if emits_new_order else 0.0,
                1.0 if preserves_plan else 0.0,
                1.0 if preserves_route else 0.0,
                1.0 if changes_orders else 0.0,
                1.0 if matches_susp_plan else 0.0,
                1.0 if matches_susp_route else 0.0,
                1.0 if route_safe else 0.0,
                1.0 if kind == DecisionKind.RESUME or (is_initial and kind == DecisionKind.ADJUST) else 0.0,
                disp,
                moves_away,
                moves_toward,
                norm_pos(len(plan.orders), 8.0) if plan is not None else 0.0,
                targets_vis,
                1.0 if is_detour_or_defensive else 0.0,
                1.0 if kind == DecisionKind.YIELD_TO_BASE else 0.0,
            )
            require(len(vec) == len(CANDIDATE_FEATURE_NAMES), "candidate feature length drift")
            return vec

        specs: list[TaskCandidateSpec] = []
        for slot_idx, (cid, kind) in enumerate(CANDIDATE_SLOTS):
            legal = False
            illegal_reason = ""
            plan: PlanCandidate | None = None
            emits_new_order = False
            detour_flag = False
            dest_pt: tuple[float, float] | None = None

            if cid == "yield_to_base":
                # Fallback slot is ALWAYS legal so fail-closed yield never deadlocks.
                legal = True
                illegal_reason = ""
                detour_flag = True

            elif cid == "continue_current":
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif is_initial:
                    legal, illegal_reason = False, "initial_proposal_only"
                elif is_executing or is_paused:
                    legal = True
                else:
                    legal, illegal_reason = False, "task_not_executing_or_paused"

            elif cid == "adjust_engage_primary":
                plan = primary_plan
                dest_pt = dest_anchor
                emits_new_order = True
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif is_paused:
                    legal, illegal_reason = False, "paused_use_resume_slot"
                elif plan is None:
                    legal, illegal_reason = False, primary_illegal or "no_primary_plan"
                elif not plan.route_safe:
                    legal, illegal_reason = False, "route_unsafe_visible_defense"
                else:
                    legal = True

            elif cid == "adjust_detour_north":
                plan = detour_north_plan
                dest_pt = north_pt
                emits_new_order = True
                detour_flag = True
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif is_queue:
                    legal, illegal_reason = False, "squad_only_candidate"
                elif is_paused:
                    legal, illegal_reason = False, "paused_use_resume_slot"
                elif plan is None or not plan.route_safe:
                    legal, illegal_reason = False, "route_unsafe_visible_defense"
                else:
                    legal = True

            elif cid == "adjust_detour_south":
                plan = detour_south_plan
                dest_pt = south_pt
                emits_new_order = True
                detour_flag = True
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif is_queue:
                    legal, illegal_reason = False, "squad_only_candidate"
                elif is_paused:
                    legal, illegal_reason = False, "paused_use_resume_slot"
                elif plan is None or not plan.route_safe:
                    legal, illegal_reason = False, "route_unsafe_visible_defense"
                else:
                    legal = True

            elif cid == "adjust_disengage_safe":
                plan = disengage_plan
                dest_pt = disengage_pt
                emits_new_order = True
                detour_flag = True
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif is_queue:
                    legal, illegal_reason = False, "squad_only_candidate"
                elif is_paused:
                    legal, illegal_reason = False, "paused_use_resume_slot"
                elif plan is None or not plan.route_safe:
                    legal, illegal_reason = False, "route_unsafe_visible_defense"
                else:
                    legal = True

            elif cid == "adjust_guard_hold":
                plan = guard_plan
                dest_pt = centroid
                emits_new_order = True
                detour_flag = True
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif is_queue:
                    legal, illegal_reason = False, "squad_only_candidate"
                elif is_paused:
                    legal, illegal_reason = False, "paused_use_resume_slot"
                elif plan is None or not plan.route_safe:
                    legal, illegal_reason = False, "route_unsafe_visible_defense"
                else:
                    legal = True

            elif cid == "interrupt_pause":
                detour_flag = True
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif not is_executing:
                    legal, illegal_reason = False, "not_executing"
                else:
                    legal = True

            elif cid == "resume_primary_cleared":
                plan = (
                    PlanCandidate(
                        plan_id=f"{primary_plan.plan_id}_resumed",
                        orders=primary_plan.orders,
                        route_tag=primary_plan.route_tag,
                        route_safe=primary_plan.route_safe,
                        commitment_ticks=primary_plan.commitment_ticks,
                    )
                    if primary_plan is not None
                    else None
                )
                dest_pt = dest_anchor
                emits_new_order = True
                legal, illegal_reason = _check_resume_plan(
                    plan, primary_illegal or "no_primary_plan"
                )

            elif cid == "resume_detour_north":
                plan = (
                    PlanCandidate(
                        plan_id="resume_detour_north",
                        orders=detour_north_plan.orders,
                        route_tag="route_detour_north",
                        route_safe=detour_north_plan.route_safe,
                        commitment_ticks=detour_north_plan.commitment_ticks,
                    )
                    if detour_north_plan is not None
                    else None
                )
                dest_pt = north_pt
                emits_new_order = True
                detour_flag = True
                if is_queue:
                    legal, illegal_reason = False, "squad_only_candidate"
                else:
                    legal, illegal_reason = _check_resume_plan(plan, "no_detour_plan")

            elif cid == "resume_detour_south":
                plan = (
                    PlanCandidate(
                        plan_id="resume_detour_south",
                        orders=detour_south_plan.orders,
                        route_tag="route_detour_south",
                        route_safe=detour_south_plan.route_safe,
                        commitment_ticks=detour_south_plan.commitment_ticks,
                    )
                    if detour_south_plan is not None
                    else None
                )
                dest_pt = south_pt
                emits_new_order = True
                detour_flag = True
                if is_queue:
                    legal, illegal_reason = False, "squad_only_candidate"
                else:
                    legal, illegal_reason = _check_resume_plan(plan, "no_detour_plan")

            elif cid == "complete_task":
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif not is_executing:
                    legal, illegal_reason = False, "not_executing"
                elif not goal_completed_evidence:
                    legal, illegal_reason = False, "goal_not_visibly_complete"
                else:
                    legal = True

            elif cid == "abandon_task":
                detour_flag = True
                if not authority_proven:
                    legal, illegal_reason = False, authority_issue
                elif is_initial:
                    legal, illegal_reason = False, "initial_proposal_only"
                elif is_executing or is_paused:
                    legal = True
                else:
                    legal, illegal_reason = False, "task_not_executing_or_paused"

            tags = {
                "candidate_id": cid,
                "decision_kind": kind.value,
                "plan_id": plan.plan_id if plan is not None else "",
                "route_tag": plan.route_tag if plan is not None else "",
                "verb": plan.orders[0].verb if plan is not None and plan.orders else "",
            }
            feats = _cand_features(
                kind,
                plan,
                emits_new_order=emits_new_order and legal,
                is_detour_or_defensive=detour_flag,
                dest_pt=dest_pt,
            )
            specs.append(TaskCandidateSpec(
                slot_index=slot_idx,
                candidate_id=cid,
                decision_kind=kind,
                legal=legal,
                illegal_reason=illegal_reason,
                plan=plan,
                features=feats,
                tags=tags,
            ))
        return tuple(specs)
