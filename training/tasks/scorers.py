"""Replaceable task candidate scoring interface, fail-closed guards, and public test scorers.

Pure Python standard library ONLY.

Strict T5 preparation boundaries:
- Explicitly does NOT load or use trained pi/V/Q weights (``uses_trained_weights = False``).
- Never claims trained AI strength.
- Fails closed to ``DecisionKind.YIELD_TO_BASE`` on unproven authority, expired lease,
  clock fault, missing input, no legal candidates, scorer exceptions, NaN/Inf/non-numeric
  scores, illegal masked picks, or forbidden trained-weight claims.
- Does NOT hardcode one universal tactic for all tasks: pluggable scorers and profiles
  produce independent squad-level selections over the same canonical feature space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from tools.task_model import (
    DecisionKind,
    EvaluationDecision,
    EventKind,
    InterruptCause,
)
from .evidence import SuggestionRecord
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


def select_with_guards(
    moment: TaskDecisionMoment,
    scorer: CandidateScorer,
    *,
    suggestion_record_id: str,
    allow_trained_weights: bool = False,
) -> ScorerDecisionResult:
    """Evaluate a decision moment through a pluggable scorer with strict fail-closed guards.

    Always returns a valid ``ScorerDecisionResult``. Any missing input, unproven authority,
    no legal candidates, scorer exception, NaN/Inf/invalid score, illegal masked choice,
    or disallowed trained-weight claim falls back cleanly to ``yield_to_base``.
    """
    require(isinstance(moment, TaskDecisionMoment), "expected TaskDecisionMoment")
    fallback_spec = moment.candidates[0]
    require(fallback_spec.candidate_id == "yield_to_base", "slot 0 must be yield_to_base")

    scorer_id = str(getattr(scorer, "scorer_id", "unknown_scorer") or "unknown_scorer")
    scorer_version = str(getattr(scorer, "scorer_version", "unknown") or "unknown")
    uses_trained = getattr(scorer, "uses_trained_weights", True)
    uses_trained_bool = uses_trained if isinstance(uses_trained, bool) else True

    legal_ids = moment.legal_candidate_ids()

    def _make_fallback(reason: str, scores_map: dict[str, float] | None = None) -> ScorerDecisionResult:
        decision = EvaluationDecision(
            kind=DecisionKind.YIELD_TO_BASE,
            compared_plan_ids=legal_ids,
            reason=reason,
            metadata={"fallback": True, "moment_id": moment.moment_id},
        )
        rec = SuggestionRecord(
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
            uses_trained_weights=False if not allow_trained_weights else uses_trained_bool,
            legal_candidate_ids=legal_ids,
            scores=scores_map or {},
            suggested_candidate_id="yield_to_base",
            suggested_decision_kind=DecisionKind.YIELD_TO_BASE,
            fallback_triggered=True,
            fallback_reason=reason,
            is_static_suggestion_only=True,
        )
        return ScorerDecisionResult(
            moment=moment,
            selected_candidate=fallback_spec,
            evaluation_decision=decision,
            suggestion_record=rec,
            fallback_triggered=True,
            fallback_reason=reason,
        )

    # Guard 1: forbid trained weights in T5 prep unless explicitly unlocked
    if not allow_trained_weights and uses_trained is not False:
        return _make_fallback("trained_weights_forbidden_in_t5_prep")

    # Guard 2: unproven authority / expired lease / clock fault / invalid goal or units
    if not moment.authority_proven:
        return _make_fallback(f"authority_unproven:{moment.authority_issue}")

    # Guard 3: empty legal mask
    if not moment.legal_indices:
        return _make_fallback("no_legal_candidates")

    # Guard 4: only base fallback is legal
    if moment.legal_indices == (0,):
        return _make_fallback("no_active_legal_candidate")

    # Guard 5: invoke scorer safely
    try:
        output = scorer.score(moment)
    except Exception as exc:
        return _make_fallback(f"scorer_exception:{type(exc).__name__}")

    if not isinstance(output, ScorerOutput):
        return _make_fallback("invalid_scorer_output_type")

    score_map, err = _normalize_scores(output.scores, moment)
    if score_map is None:
        return _make_fallback(f"invalid_scores:{err}")

    if output.commitment_ticks is not None:
        if not is_int(output.commitment_ticks) or output.commitment_ticks <= 0:
            return _make_fallback("invalid_commitment_ticks")

    # Guard 6: resolve selection strictly inside legal_mask
    if output.selected_candidate_id is not None:
        if not isinstance(output.selected_candidate_id, str):
            return _make_fallback("invalid_selected_candidate_type", score_map)
        idx = CANDIDATE_SLOT_INDEX.get(output.selected_candidate_id)
        if idx is None or not moment.legal_mask[idx]:
            return _make_fallback(
                f"illegal_candidate_selected:{output.selected_candidate_id}",
                score_map,
            )
        chosen = moment.candidates[idx]
    else:
        best_idx = max(
            moment.legal_indices,
            key=lambda i: (score_map[moment.candidates[i].candidate_id], -i),
        )
        chosen = moment.candidates[best_idx]

    # Guard 7: double-check candidate invariants before returning to TaskStateMachine
    if chosen.decision_kind in (DecisionKind.ADJUST, DecisionKind.RESUME):
        if chosen.plan is None or not chosen.plan.route_safe:
            return _make_fallback("selected_plan_missing_or_unsafe", score_map)

    reason = output.reason or f"selected:{chosen.candidate_id}"
    meta = {
        "moment_id": moment.moment_id,
        "candidate_id": chosen.candidate_id,
        "scorer_id": scorer_id,
        "uses_trained_weights": uses_trained_bool,
    }
    if chosen.decision_kind == DecisionKind.YIELD_TO_BASE:
        decision = EvaluationDecision(
            kind=DecisionKind.YIELD_TO_BASE,
            compared_plan_ids=legal_ids,
            reason=reason,
            metadata=meta,
        )
    elif chosen.decision_kind == DecisionKind.CONTINUE:
        decision = EvaluationDecision(
            kind=DecisionKind.CONTINUE,
            compared_plan_ids=legal_ids,
            commitment_ticks=output.commitment_ticks,
            progress_metric=float(moment.tick),
            reason=reason,
            metadata=meta,
        )
    elif chosen.decision_kind == DecisionKind.ADJUST:
        decision = EvaluationDecision(
            kind=DecisionKind.ADJUST,
            candidate=chosen.plan,
            compared_plan_ids=legal_ids,
            commitment_ticks=output.commitment_ticks,
            reason=reason,
            metadata=meta,
        )
    elif chosen.decision_kind == DecisionKind.INTERRUPT_PAUSE:
        decision = EvaluationDecision(
            kind=DecisionKind.INTERRUPT_PAUSE,
            compared_plan_ids=legal_ids,
            interrupt_cause=_infer_interrupt_cause(moment, reason),
            reason=reason,
            metadata=meta,
        )
    elif chosen.decision_kind == DecisionKind.RESUME:
        decision = EvaluationDecision(
            kind=DecisionKind.RESUME,
            candidate=chosen.plan,
            compared_plan_ids=legal_ids,
            commitment_ticks=output.commitment_ticks,
            reason=reason,
            metadata=meta,
        )
    elif chosen.decision_kind == DecisionKind.COMPLETE:
        decision = EvaluationDecision(
            kind=DecisionKind.COMPLETE,
            compared_plan_ids=legal_ids,
            reason=reason,
            metadata=meta,
        )
    elif chosen.decision_kind == DecisionKind.ABANDON:
        decision = EvaluationDecision(
            kind=DecisionKind.ABANDON,
            compared_plan_ids=legal_ids,
            reason=reason,
            metadata=meta,
        )
    else:
        return _make_fallback(f"unsupported_decision_kind:{chosen.decision_kind.value}", score_map)

    rec = SuggestionRecord(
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
        uses_trained_weights=uses_trained_bool,
        legal_candidate_ids=legal_ids,
        scores=score_map,
        suggested_candidate_id=chosen.candidate_id,
        suggested_decision_kind=chosen.decision_kind,
        fallback_triggered=False,
        fallback_reason="",
        is_static_suggestion_only=True,
    )
    return ScorerDecisionResult(
        moment=moment,
        selected_candidate=chosen,
        evaluation_decision=decision,
        suggestion_record=rec,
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
        blocked = obs_f[_OBS_IDX["trigger_route_blocked"]] > 0.5 or obs_f[_OBS_IDX["is_stalled"]] > 0.5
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
