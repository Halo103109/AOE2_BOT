"""Replaceable task candidate scoring interface, fail-closed guards, and public test scorers.

Pure Python standard library ONLY.

Strict T5 preparation boundaries:
- Explicitly does NOT load or use trained pi/V/Q weights (``uses_trained_weights = False``).
- Never claims trained AI strength.
- Fails closed to ``DecisionKind.YIELD_TO_BASE`` on unproven authority, expired lease,
  clock fault, missing input, no legal candidates, scorer exceptions, any malformed field of
  the scorer output, illegal masked picks, or forbidden trained-weight claims. Only
  ``Exception`` is contained; ``KeyboardInterrupt``/``SystemExit`` still propagate.
- Does NOT hardcode one universal tactic for all tasks: pluggable scorers and profiles
  produce independent squad-level selections over the same canonical feature space.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from tools.task_model import (
    DecisionKind,
    EvaluationDecision,
    EventKind,
    InterruptCause,
    canonical_encode,
)
from .evidence import SuggestionRecord
from .progress import PROGRESS_UNKNOWN_FIELD
from .schema import (
    CANDIDATE_FEATURE_NAMES,
    CANDIDATE_SLOT_IDS,
    CANDIDATE_SLOT_INDEX,
    OBSERVATION_FEATURE_NAMES,
    TaskCandidateSpec,
    TaskDecisionMoment,
    is_finite_number,
    is_int,
    require,
)

_OBS_IDX: dict[str, int] = {name: i for i, name in enumerate(OBSERVATION_FEATURE_NAMES)}
_CAND_IDX: dict[str, int] = {name: i for i, name in enumerate(CANDIDATE_FEATURE_NAMES)}


@dataclass(frozen=True, slots=True)
class ScorerOutput:
    """Raw output returned by a pluggable ``CandidateScorer`` (validated by ``select_with_guards``)."""
    scores: Mapping[str, Any] | Sequence[Any]
    selected_candidate_id: str | None = None
    commitment_ticks: int | None = None
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class CandidateScorer(Protocol):
    """Pluggable scoring interface for deterministic baselines and future neural V/Q/pi models."""
    scorer_id: str
    scorer_version: str
    uses_trained_weights: bool

    def score(self, moment: TaskDecisionMoment) -> ScorerOutput:
        ...


@dataclass(frozen=True, slots=True)
class ScorerDecisionResult:
    """Validated, fail-closed result binding a decision moment to Layer 1 suggestion & T0 decision."""
    moment: TaskDecisionMoment
    selected_candidate: TaskCandidateSpec
    evaluation_decision: EvaluationDecision
    suggestion_record: SuggestionRecord
    fallback_triggered: bool
    fallback_reason: str = ""


def _infer_interrupt_cause(moment: TaskDecisionMoment, reason: str) -> InterruptCause:
    obs_f = moment.observation_features
    hazard_flag = obs_f[_OBS_IDX["squad_hazard_active"]] > 0.5 or obs_f[_OBS_IDX["trigger_hazard"]] > 0.5
    blocked_flag = obs_f[_OBS_IDX["trigger_route_blocked"]] > 0.5
    stalled_flag = obs_f[_OBS_IDX["is_stalled"]] > 0.5 or obs_f[_OBS_IDX["trigger_stalled"]] > 0.5
    ev_id = (
        moment.trigger_event_ids[0]
        if moment.trigger_event_ids
        else f"sys:pause:{moment.squad.squad_id}:{moment.tick}"
    )
    uid0 = moment.squad.unit_ids[0]
    if hazard_flag:
        exact_haz = (
            moment.active_squad_hazards[0]
            if moment.active_squad_hazards
            else (
                next((k for k in moment.trigger_cause_keys if "hazard" in k), None)
                or f"route_hazard:defense:unit:{uid0}"
            )
        )
        cause_key = exact_haz
        ev_kind = EventKind.HAZARD_DETECTED
        summary = reason or "visible defense hazard detected on squad route"
    elif blocked_flag:
        exact_blk = (
            next((k for k in moment.trigger_cause_keys if "blocked" in k), None)
            or f"route_blocked:unit:{uid0}"
        )
        cause_key = exact_blk
        ev_kind = EventKind.ROUTE_BLOCKED
        summary = reason or "observable route blockage for squad"
    elif stalled_flag:
        exact_stl = (
            next((k for k in moment.trigger_cause_keys if "stalled" in k), None)
            or f"progress_stalled:{moment.intent.task_id or moment.squad.squad_id}"
        )
        cause_key = exact_stl
        ev_kind = EventKind.PROGRESS_STALLED
        summary = reason or "task progress stalled"
    else:
        cause_key = (
            moment.trigger_cause_keys[0]
            if moment.trigger_cause_keys
            else f"interrupt:{moment.intent.task_id or moment.squad.squad_id}"
        )
        ev_kind = EventKind.PAUSE_REQUESTED
        summary = reason or "task paused for re-evaluation"
    return InterruptCause(
        cause_key=cause_key,
        event_kind=ev_kind,
        event_id=ev_id,
        detected_tick=moment.tick,
        summary=summary,
        hazardous_route_tag=moment.intent.route_tag,
    )


def _normalize_scores(
    raw_scores: Any,
    moment: TaskDecisionMoment,
) -> tuple[dict[str, float] | None, str]:
    if isinstance(raw_scores, (str, bytes)):
        return None, "invalid_scores_type"
    if isinstance(raw_scores, Mapping):
        out: dict[str, float] = {}
        for k, v in raw_scores.items():
            if not isinstance(k, str) or k not in CANDIDATE_SLOT_INDEX:
                return None, f"unknown_score_key:{k!r}"
            if not is_finite_number(v):
                return None, f"non_finite_score:{k}"
            out[k] = float(v)
        for idx in moment.legal_indices:
            cid = moment.candidates[idx].candidate_id
            if cid not in out:
                return None, f"missing_legal_score:{cid}"
        return out, ""
    if isinstance(raw_scores, Sequence):
        if len(raw_scores) != len(moment.candidates):
            return None, f"score_length_mismatch:{len(raw_scores)}!={len(moment.candidates)}"
        out = {}
        for idx, v in enumerate(raw_scores):
            cid = moment.candidates[idx].candidate_id
            if not is_finite_number(v):
                return None, f"non_finite_score:{cid}"
            out[cid] = float(v)
        return out, ""
    return None, "invalid_scores_type"


MAX_REASON_CHARS = 512


class _ScorerRejected(Exception):
    """A scorer output that must fall back to the base controller, with an exact reason."""

    def __init__(self, reason: str, scores: dict[str, float] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.scores = scores


def _printable(text: str) -> str:
    """Bounded text that always survives UTF-8 serialization (lone surrogates are escaped)."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")[:MAX_REASON_CHARS]


def _is_plain_text(value: Any) -> bool:
    if type(value) is not str or len(value) > MAX_REASON_CHARS:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _scorer_identity(scorer: Any) -> tuple[str, str, bool, str]:
    """``(scorer_id, version, claims_trained_weights, error)``; unreadable claims count as trained."""
    try:
        sid, version = scorer.scorer_id, scorer.scorer_version
        trained = scorer.uses_trained_weights
    except Exception as exc:
        return "unknown_scorer", "unknown", True, f"invalid_scorer_identity:{type(exc).__name__}"
    if not (_is_plain_text(sid) and sid.strip() and _is_plain_text(version) and version.strip()):
        return "unknown_scorer", "unknown", trained is not False, "invalid_scorer_identity"
    return sid, version, trained is not False, ""


def _decide(
    moment: TaskDecisionMoment,
    output: Any,
    *,
    scorer_id: str,
    uses_trained: bool,
    max_commitment_ticks: int | None,
    observed_progress: float | None,
) -> tuple[TaskCandidateSpec, EvaluationDecision, dict[str, float]]:
    """Validate every field of a scorer output and build the T0 decision from it."""
    if not isinstance(output, ScorerOutput):
        raise _ScorerRejected("invalid_scorer_output_type")
    score_map, err = _normalize_scores(output.scores, moment)
    if score_map is None:
        raise _ScorerRejected(f"invalid_scores:{err}")

    commitment = output.commitment_ticks
    if commitment is not None and (
        not is_int(commitment) or commitment <= 0
        or (max_commitment_ticks is not None and commitment > max_commitment_ticks)
    ):
        raise _ScorerRejected("invalid_commitment_ticks", score_map)
    if not _is_plain_text(output.reason):
        raise _ScorerRejected("invalid_reason", score_map)
    try:
        metadata_ok = type(output.metadata) is dict
        canonical_encode(output.metadata)
    except Exception:
        metadata_ok = False
    if not metadata_ok:
        raise _ScorerRejected("invalid_metadata", score_map)

    # Resolve the selection strictly inside legal_mask
    selected = output.selected_candidate_id
    if selected is not None:
        if type(selected) is not str:
            raise _ScorerRejected("invalid_selected_candidate_type", score_map)
        idx = CANDIDATE_SLOT_INDEX.get(selected)
        if idx is None or not moment.legal_mask[idx]:
            raise _ScorerRejected(f"illegal_candidate_selected:{selected}", score_map)
        chosen = moment.candidates[idx]
    else:
        best_idx = max(
            moment.legal_indices,
            key=lambda i: (score_map[moment.candidates[i].candidate_id], -i),
        )
        chosen = moment.candidates[best_idx]

    kind = chosen.decision_kind
    if kind in (DecisionKind.ADJUST, DecisionKind.RESUME):
        if chosen.plan is None or not chosen.plan.route_safe:
            raise _ScorerRejected("selected_plan_missing_or_unsafe", score_map)

    reason = output.reason if output.reason.strip() else f"selected:{chosen.candidate_id}"
    extra: dict[str, Any] = {}
    if kind in (DecisionKind.ADJUST, DecisionKind.RESUME):
        extra = {"candidate": chosen.plan, "commitment_ticks": commitment}
    elif kind == DecisionKind.CONTINUE:
        # Continuing is not progress: report only effects this seat has actually observed.
        extra = {"commitment_ticks": commitment, "progress_metric": observed_progress}
    elif kind == DecisionKind.INTERRUPT_PAUSE:
        extra = {"interrupt_cause": _infer_interrupt_cause(moment, reason)}
    elif kind not in (DecisionKind.YIELD_TO_BASE, DecisionKind.COMPLETE, DecisionKind.ABANDON):
        raise _ScorerRejected(f"unsupported_decision_kind:{kind.value}", score_map)
    decision = EvaluationDecision(
        kind=kind,
        compared_plan_ids=moment.legal_candidate_ids(),
        reason=reason,
        metadata={
            "moment_id": moment.moment_id,
            "candidate_id": chosen.candidate_id,
            "scorer_id": scorer_id,
            "uses_trained_weights": uses_trained,
        },
        **extra,
    )
    return chosen, decision, score_map


def select_with_guards(
    moment: TaskDecisionMoment,
    scorer: CandidateScorer,
    *,
    suggestion_record_id: str,
    allow_trained_weights: bool = False,
    max_commitment_ticks: int | None = None,
    observed_progress: float | None = None,
) -> ScorerDecisionResult:
    """Evaluate a decision moment through a pluggable scorer with strict fail-closed guards.

    Everything the scorer controls, from its identity attributes to the construction of the T0
    decision and the Layer 1 record, happens inside one failure boundary. Any fault there falls
    back to ``yield_to_base`` with an explicit reason. ``observed_progress`` is the caller's
    seat-visible progress metric; without it a CONTINUE claims no progress.
    """
    require(isinstance(moment, TaskDecisionMoment), "expected TaskDecisionMoment")
    fallback_spec = moment.candidates[0]
    require(fallback_spec.candidate_id == "yield_to_base", "slot 0 must be yield_to_base")
    moment.verify_identity()
    legal_ids = moment.legal_candidate_ids()
    scorer_id, scorer_version, uses_trained, identity_error = _scorer_identity(scorer)

    def _record(chosen: TaskCandidateSpec, scores: dict[str, float], fallback: str) -> SuggestionRecord:
        return SuggestionRecord(
            record_id=suggestion_record_id,
            moment_id=moment.moment_id,
            match_id=moment.match_id,
            match_generation=moment.match_generation,
            seat=moment.seat,
            task_id=moment.intent.task_id,
            goal_id=moment.intent.goal_id,
            squad_id=moment.squad.squad_id,
            tick=moment.tick,
            scorer_id=scorer_id,
            scorer_version=scorer_version,
            uses_trained_weights=uses_trained and allow_trained_weights,
            legal_candidate_ids=legal_ids,
            scores=scores,
            suggested_candidate_id=chosen.candidate_id,
            suggested_decision_kind=chosen.decision_kind,
            fallback_triggered=bool(fallback),
            fallback_reason=fallback,
            is_static_suggestion_only=True,
        )

    def _make_fallback(raw_reason: str, scores: dict[str, float] | None = None) -> ScorerDecisionResult:
        reason = _printable(raw_reason)
        return ScorerDecisionResult(
            moment=moment,
            selected_candidate=fallback_spec,
            evaluation_decision=EvaluationDecision(
                kind=DecisionKind.YIELD_TO_BASE,
                compared_plan_ids=legal_ids,
                reason=reason,
                metadata={"fallback": True, "moment_id": moment.moment_id},
            ),
            suggestion_record=_record(fallback_spec, scores or {}, reason),
            fallback_triggered=True,
            fallback_reason=reason,
        )

    if identity_error:
        return _make_fallback(identity_error)
    if uses_trained and not allow_trained_weights:
        return _make_fallback("trained_weights_forbidden_in_t5_prep")
    if not moment.authority_proven:
        return _make_fallback(f"authority_unproven:{moment.authority_issue}")
    if not moment.legal_indices:
        return _make_fallback("no_legal_candidates")
    if moment.legal_indices == (0,):
        return _make_fallback("no_active_legal_candidate")

    # The scorer sees a private copy, so it cannot edit the candidates it is judged against.
    view = copy.deepcopy(moment)
    try:
        output = scorer.score(view)
    except Exception as exc:
        return _make_fallback(f"scorer_exception:{type(exc).__name__}")
    try:
        if view != moment:
            raise _ScorerRejected("scorer_mutated_moment")
        chosen, decision, scores = _decide(
            moment,
            output,
            scorer_id=scorer_id,
            uses_trained=uses_trained,
            max_commitment_ticks=max_commitment_ticks,
            observed_progress=observed_progress,
        )
        record = _record(chosen, scores, "")
    except _ScorerRejected as exc:
        return _make_fallback(exc.reason, exc.scores)
    except Exception as exc:
        return _make_fallback(f"invalid_scorer_output:{type(exc).__name__}")
    return ScorerDecisionResult(
        moment=moment,
        selected_candidate=chosen,
        evaluation_decision=decision,
        suggestion_record=record,
        fallback_triggered=False,
        fallback_reason="",
    )


class BaseYieldBaselineScorer:
    """Simple deterministic baseline: always yields control to the base controller."""
    scorer_id = "baseline.yield_to_base"
    scorer_version = "v1"
    uses_trained_weights = False

    def score(self, moment: TaskDecisionMoment) -> ScorerOutput:
        scores = {cid: (1.0 if cid == "yield_to_base" else 0.0) for cid in CANDIDATE_SLOT_IDS}
        return ScorerOutput(
            scores=scores,
            selected_candidate_id="yield_to_base",
            reason="baseline_always_yield_to_base",
        )


class ContinueHoldBaselineScorer:
    """Simple deterministic baseline: holds current plan without re-issuing, completes when done."""
    scorer_id = "baseline.continue_hold"
    scorer_version = "v1"
    uses_trained_weights = False

    def score(self, moment: TaskDecisionMoment) -> ScorerOutput:
        scores = {cid: 0.0 for cid in CANDIDATE_SLOT_IDS}
        scores["yield_to_base"] = 0.1
        scores["adjust_engage_primary"] = 0.6
        scores["adjust_detour_north"] = 0.4
        scores["continue_current"] = 0.8
        scores["resume_primary_cleared"] = 0.7
        scores["complete_task"] = 1.0
        return ScorerOutput(scores=scores, reason="baseline_continue_hold")


VALID_PROFILES = frozenset(("balanced", "cautious", "aggressive", "flank_first"))


class DeterministicFeatureScorer:
    """Transparent, configurable deterministic public test scorer over moment features.

    Explicitly NOT a trained model (``uses_trained_weights = False``). Exists to test
    end-to-end candidate ranking, profile variation, per-squad independence, and clean
    swappability before future pi/V/Q networks exist.
    """
    scorer_version = "v1"
    uses_trained_weights = False

    def __init__(
        self,
        profile: str = "balanced",
        *,
        slot_bias: Mapping[str, float] | None = None,
        abandon_after_pause_ticks: int | None = None,
    ) -> None:
        require(profile in VALID_PROFILES, f"unknown test scorer profile: {profile!r}")
        self.profile = profile
        self.scorer_id = f"test.deterministic_feature_scorer.{profile}"
        bias: dict[str, float] = {}
        if slot_bias is not None:
            for k, v in slot_bias.items():
                require(k in CANDIDATE_SLOT_INDEX and is_finite_number(v),
                        f"invalid slot_bias entry: {k!r}={v!r}")
                bias[k] = float(v)
        self._slot_bias = bias
        if abandon_after_pause_ticks is not None:
            require(is_int(abandon_after_pause_ticks) and abandon_after_pause_ticks >= 0,
                    "invalid abandon_after_pause_ticks")
        self._abandon_after_pause_ticks = abandon_after_pause_ticks

    def score(self, moment: TaskDecisionMoment) -> ScorerOutput:
        obs_f = moment.observation_features
        hazard = obs_f[_OBS_IDX["squad_hazard_active"]] > 0.5 or obs_f[_OBS_IDX["trigger_hazard"]] > 0.5
        # A stall timer that ran out while progress was not visible is not evidence of a blockage.
        stalled = (
            obs_f[_OBS_IDX["is_stalled"]] > 0.5
            and PROGRESS_UNKNOWN_FIELD not in moment.unknown_fields
        )
        blocked = obs_f[_OBS_IDX["trigger_route_blocked"]] > 0.5 or stalled
        target_invis = obs_f[_OBS_IDX["trigger_target_invisible"]] > 0.5
        has_target = obs_f[_OBS_IDX["has_target_contact"]] > 0.5
        target_vis = obs_f[_OBS_IDX["target_visible"]] > 0.5
        target_mem = obs_f[_OBS_IDX["target_in_memory"]] > 0.5
        min_hp = obs_f[_OBS_IDX["squad_min_hp_ratio"]]
        is_paused = obs_f[_OBS_IDX["is_paused"]] > 0.5
        is_initial = obs_f[_OBS_IDX["is_initial_proposal"]] > 0.5
        cause_cleared = obs_f[_OBS_IDX["cause_cleared"]] > 0.5

        scores: dict[str, float] = {cid: 0.0 for cid in CANDIDATE_SLOT_IDS}
        scores["yield_to_base"] = 0.05
        scores["abandon_task"] = 0.02

        if is_initial:
            scores["adjust_engage_primary"] = 0.90
            scores["adjust_detour_north"] = 0.72 if self.profile == "flank_first" else 0.55
            scores["adjust_detour_south"] = 0.68 if self.profile == "flank_first" else 0.50
            scores["adjust_guard_hold"] = 0.25
            scores["adjust_disengage_safe"] = 0.10
        elif is_paused:
            if cause_cleared:
                scores["resume_primary_cleared"] = 0.95
                scores["resume_detour_north"] = 0.70
                scores["resume_detour_south"] = 0.65
                scores["continue_current"] = 0.20
            else:
                if self.profile == "flank_first":
                    scores["resume_detour_north"] = 0.88
                    scores["resume_detour_south"] = 0.84
                    scores["continue_current"] = 0.45
                elif self.profile == "cautious":
                    scores["continue_current"] = 0.60
                    scores["resume_detour_north"] = 0.30
                    scores["resume_detour_south"] = 0.25
                else:
                    scores["continue_current"] = 0.65
                    scores["resume_detour_north"] = 0.40
                    scores["resume_detour_south"] = 0.35
                if moment.trigger_reason == "pause_duration_exceeded":
                    scores["abandon_task"] = 0.92
                elif (
                    self._abandon_after_pause_ticks is not None
                    and moment.intent.interrupt_cause is not None
                    and moment.tick - moment.intent.interrupt_cause.detected_tick
                    >= self._abandon_after_pause_ticks
                ):
                    scores["abandon_task"] = 0.92
        else:
            # EXECUTING task
            scores["complete_task"] = 1.00
            if hazard:
                if self.profile == "aggressive":
                    scores["continue_current"] = 0.80
                    scores["adjust_detour_north"] = 0.70
                    scores["interrupt_pause"] = 0.55
                elif self.profile == "flank_first":
                    scores["adjust_detour_north"] = 0.90
                    scores["adjust_detour_south"] = 0.85
                    scores["interrupt_pause"] = 0.75
                    scores["adjust_disengage_safe"] = 0.65
                    scores["continue_current"] = 0.15
                elif self.profile == "cautious":
                    scores["interrupt_pause"] = 0.92
                    scores["adjust_disengage_safe"] = 0.85
                    scores["continue_current"] = 0.10
                else:
                    scores["interrupt_pause"] = 0.88
                    scores["adjust_disengage_safe"] = 0.72
                    scores["adjust_detour_north"] = 0.68
                    scores["continue_current"] = 0.15
            elif blocked:
                if self.profile == "cautious":
                    scores["interrupt_pause"] = 0.86
                    scores["adjust_detour_north"] = 0.62
                else:
                    scores["adjust_detour_north"] = 0.86
                    scores["adjust_detour_south"] = 0.80
                    scores["interrupt_pause"] = 0.72
                scores["continue_current"] = 0.15
            elif target_invis and has_target and not target_vis and target_mem:
                scores["yield_to_base"] = 0.75
                scores["continue_current"] = 0.30
            elif self.profile == "cautious" and min_hp < 0.35:
                scores["adjust_disengage_safe"] = 0.84
                scores["interrupt_pause"] = 0.78
                scores["continue_current"] = 0.30
            else:
                # Normal continuation (including light UNDER_ATTACK without defense hazard):
                # keep confirmed plan with ZERO duplicate orders!
                scores["continue_current"] = 0.92
                scores["adjust_engage_primary"] = 0.40
                scores["interrupt_pause"] = 0.10

        # Add gentle feature-derived tie refinement and optional caller slot biases
        for cand in moment.candidates:
            cid = cand.candidate_id
            if cand.features[_CAND_IDX["route_safe"]] < 0.5:
                scores[cid] -= 0.5
            if cid in self._slot_bias:
                scores[cid] += self._slot_bias[cid]
            scores[cid] = round(scores[cid], 6)

        return ScorerOutput(
            scores=scores,
            reason=f"deterministic_feature_score:{self.profile}",
        )


class ForcedCandidateScorer:
    """Counterfactual wrapper forcing one legal candidate at a target moment, then delegating."""
    scorer_version = "v1"
    uses_trained_weights = False

    def __init__(
        self,
        forced_candidate_id: str,
        *,
        continuation: CandidateScorer | None = None,
        target_task_id: str | None = None,
        target_squad_id: str | None = None,
        target_tick: int | None = None,
    ) -> None:
        self.forced_candidate_id = forced_candidate_id
        self.continuation: CandidateScorer = continuation or DeterministicFeatureScorer("balanced")
        self.target_task_id = target_task_id
        self.target_squad_id = target_squad_id
        self.target_tick = target_tick
        self.forced_applied = False
        self.scorer_id = f"counterfactual.force.{forced_candidate_id}"

    def score(self, moment: TaskDecisionMoment) -> ScorerOutput:
        matches_task = self.target_task_id is None or moment.intent.task_id == self.target_task_id
        matches_squad = self.target_squad_id is None or moment.squad.squad_id == self.target_squad_id
        matches_tick = self.target_tick is None or moment.tick == self.target_tick
        if not self.forced_applied and matches_task and matches_squad and matches_tick:
            self.forced_applied = True
            scores = {
                cid: (1.0 if cid == self.forced_candidate_id else 0.0)
                for cid in CANDIDATE_SLOT_IDS
            }
            return ScorerOutput(
                scores=scores,
                selected_candidate_id=self.forced_candidate_id,
                reason=f"counterfactual_forced:{self.forced_candidate_id}",
            )
        return self.continuation.score(moment)
