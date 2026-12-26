"""Independent training-side task decision preparation package (T5 prep).

Pure Python standard library core with ZERO dependency on ``sim``, ``training/loop``,
``tools/command_control.py``, ``numpy``, or ``torch``. Public offline short surrogate
scenarios live separately in ``training.tasks.surrogate`` and are NOT imported here.

Explicit scope declarations:
- ``USES_TRAINED_WEIGHTS = False`` (no trained pi/V/Q weights loaded or claimed)
- ``LIVE_HOST_VERIFIED = False`` (no live game execution or takeover)
- ``FORMAL_TACTICAL_Q_LABELS = False`` (no formal tactical Q labels or reward changes)
"""
from .controller import (
    SeatTaskDecisionController,
    SquadProposalReport,
    TaskStepReport,
    canonicalize_events,
    raw_snapshot_from_observation,
)
from .evidence import (
    AcceptanceRecord,
    ActionRequestRecord,
    CausalBoundary,
    ObservedEffectRecord,
    StateTransitionEvidence,
    SuggestionRecord,
    TaskEvidenceLedger,
)
from .menu import TaskMenuBuilder, TaskMenuConfig, classify_trigger_kind
from .schema import (
    CANDIDATE_CATALOG_ID,
    CANDIDATE_FEATURE_NAMES,
    CANDIDATE_SCHEMA_ID,
    CANDIDATE_SLOT_IDS,
    CANDIDATE_SLOT_INDEX,
    CANDIDATE_SLOTS,
    CONTROLLER_SCHEMA_VERSION,
    EVIDENCE_SCHEMA_VERSION,
    FORMAL_TACTICAL_Q_LABELS,
    LIVE_HOST_VERIFIED,
    MOMENT_SCHEMA_VERSION,
    OBSERVATION_FEATURE_NAMES,
    OBSERVATION_SCHEMA_ID,
    PACKAGE_SCHEMA_VERSION,
    SURROGATE_SCHEMA_VERSION,
    USES_TRAINED_WEIGHTS,
    AcceptanceProvenance,
    CausalAttributionStatus,
    SquadIdentity,
    TaskCandidateSpec,
    TaskDecisionMoment,
    TaskIntentSummary,
    TriggerKind,
)
from .scorers import (
    BaseYieldBaselineScorer,
    CandidateScorer,
    ContinueHoldBaselineScorer,
    DeterministicFeatureScorer,
    ForcedCandidateScorer,
    ScorerDecisionResult,
    ScorerOutput,
    select_with_guards,
)

__all__ = (
    "PACKAGE_SCHEMA_VERSION",
    "MOMENT_SCHEMA_VERSION",
    "EVIDENCE_SCHEMA_VERSION",
    "CONTROLLER_SCHEMA_VERSION",
    "SURROGATE_SCHEMA_VERSION",
    "USES_TRAINED_WEIGHTS",
    "LIVE_HOST_VERIFIED",
    "FORMAL_TACTICAL_Q_LABELS",
    "CANDIDATE_SLOTS",
    "CANDIDATE_SLOT_IDS",
    "CANDIDATE_SLOT_INDEX",
    "CANDIDATE_CATALOG_ID",
    "OBSERVATION_FEATURE_NAMES",
    "OBSERVATION_SCHEMA_ID",
    "CANDIDATE_FEATURE_NAMES",
    "CANDIDATE_SCHEMA_ID",
    "TriggerKind",
    "AcceptanceProvenance",
    "CausalAttributionStatus",
    "SquadIdentity",
    "TaskIntentSummary",
    "TaskCandidateSpec",
    "TaskDecisionMoment",
    "SuggestionRecord",
    "ActionRequestRecord",
    "AcceptanceRecord",
    "StateTransitionEvidence",
    "CausalBoundary",
    "ObservedEffectRecord",
    "TaskEvidenceLedger",
    "TaskMenuConfig",
    "TaskMenuBuilder",
    "classify_trigger_kind",
    "ScorerOutput",
    "CandidateScorer",
    "ScorerDecisionResult",
    "select_with_guards",
    "BaseYieldBaselineScorer",
    "ContinueHoldBaselineScorer",
    "DeterministicFeatureScorer",
    "ForcedCandidateScorer",
    "raw_snapshot_from_observation",
    "canonicalize_events",
    "SquadProposalReport",
    "TaskStepReport",
    "SeatTaskDecisionController",
)
