"""Stage 2 PER/XS host observation, readback correlation, and read-only shadow bypass adapter.

Pure Python standard library ONLY (zero dependency on ``sim``, ``tools/command_control.py``,
``training/loop``, or live game scripts). Wraps the unmodified reference state machine in
``tools/task_model.py`` through its public API only.

Strict Stage 2 boundaries:
- Read-only shadow/bypass mode ONLY: collects seat-local observations, tracks stable unit
  and control-group generations, extracts observable seat-local events, audits command-to-
  readback correlation, and logs shadow candidate proposals WITHOUT ever injecting orders
  into any production execution path or modifying base controller authority.
- Never treats command issuance, PER rule firing, XS ``ack=2`` callbacks, or synchronous
  simulator replies as real host execution receipts. Only genuine post-order seat-local
  readback evidence with exact identity/generation/time/state proof may record command
  effectiveness; anything unproven MUST be marked ``unknown``.
- Separates observations, seat-local events, base actual orders, shadow candidates (all
  explicitly tagged ``executed_on_host=False``), and readback correlations, correlatable by
  ``(match_id, match_generation, seat, unit_id, unit_generation, group_slot,
  group_generation, tick)``.
- Does NOT load untrained pi/V/Q weights, read referee/hidden opponent state, modify any
  existing PER/XS production package, or claim live game validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
import re
from typing import Any, Sequence

from tools.task_model import (
    ActionStatus,
    AuthorityRecord,
    BaseYield,
    EventKind,
    Goal,
    HostReceipt,
    LeaseDirective,
    LeaseKind,
    LeaseState,
    ObservedContact,
    ObservedOwnUnit,
    OrderProposal,
    PlanCandidate,
    ProposalOutcome,
    ReceiptStatus,
    SeatObservation,
    StepResult,
    TaskConfig,
    TaskEvaluator,
    TaskEvent,
    TaskProposalRequest,
    TaskState,
    TaskStateMachine,
    TransitionKind,
    TransitionRecord,
    UnitOrderSpec,
    canonical_digest,
    canonical_encode,
)

ADAPTER_SCHEMA_VERSION = "aoe2.task_host_shadow.v1"
SHADOW_SNAPSHOT_BODY_KEYS = frozenset((
    "host_profile",
    "obs_adapter",
    "event_extractor",
    "correlator",
    "machine",
    "journal",
    "last_frame",
    "awaiting_post_recovery_frame",
    "cand_seq",
    "base_order_seq",
    "cmd_seq",
))
LIVE_HOST_VERIFIED = False
PER_GROUP_SLOT_MIN = 0
PER_GROUP_SLOT_MAX = 19
PER_RULE_LIMIT = 10_000

# Fields in unknown_fields indicating that real PER/XS execution receipt proof is absent.
EXECUTION_RECEIPT_GAP_FIELDS: frozenset[str] = frozenset((
    "real_per_xs_execution_receipt",
    "real_per_xs_execution_receipt_channel",
    "live_order_and_queue_readback_correlation",
    "real_host_readback",
    "real_execution_receipt",
))

# Documented Goal banks already occupied by existing repository PER/XS packages.
OCCUPIED_GOAL_RANGES: dict[str, tuple[int, int]] = {
    "ab_core_xs_and_net_scores": (12000, 12173),
    "apprentice_xs_mlp_io": (12300, 12701),
    "net_fork_contact_and_route": (12800, 13081),
    "j2_k_production_caller": (15855, 15863),
}

# PER actions that mutate game commands, group slots, search registers, timers, chat,
# escrow, diplomacy, or strategic numbers and are forbidden in a read-only shadow fragment.
MUTATING_PER_ACTIONS: frozenset[str] = frozenset((
    "train",
    "up-train",
    "build",
    "up-build",
    "up-build-line",
    "up-build-place",
    "research",
    "up-research",
    "up-target-objects",
    "up-target-point",
    "up-target-buy",
    "attack-now",
    "up-reset-attack-now",
    "delete-unit",
    "delete-building",
    "up-delete-objects",
    "up-delete-distant-farms",
    "resign",
    "up-ungarrison",
    "up-garrison",
    "up-set-attack-stance",
    "up-reset-unit",
    "up-reset-building",
    "up-drop-resources",
    "up-gather-inside",
    "up-create-group",
    "up-reset-group",
    "up-set-group",
    "up-modify-group-flag",
    "set-strategic-number",
    "up-modify-sn",
    "up-retreat-now",
    "up-retreat-to",
    "up-retask-gatherers",
    "up-assign-builders",
    "up-set-offense-priority",
    "up-set-defense-priority",
    "up-reset-target-priorities",
    "up-cc-add-resource",
    "fe-cc-effect-amount",
    "tribute-to-player",
    "up-send-flare",
    "up-set-timer",
    "enable-timer",
    "disable-timer",
    "up-change-name",
    "up-jump-rule",
    "up-jump-direct",
    "up-jump-dynamic",
    "chat-to-all",
    "chat-to-allies",
    "chat-to-player",
    "up-chat-data-to-all",
    "up-chat-data-to-allies",
    "up-chat-data-to-player",
    "up-modify-escrow",
    "set-escrow-percentage",
    "release-escrow",
    "buy-commodity",
    "sell-commodity",
    "up-buy-commodity",
    "up-sell-commodity",
    "set-stance",
    "up-set-stance",
    "set-signal",
    "up-set-signal",
    "up-set-shared-goal",
    "up-modify-flag",
    "set-difficulty-parameter",
    "up-set-indirect-goal",
    "up-set-target-object",
    "up-set-target-by-id",
    "up-set-target-point",
    "up-reset-search",
    "up-full-reset-search",
    "up-reset-filters",
    "up-find-local",
    "up-find-remote",
    "up-find-status-local",
    "up-find-status-remote",
    "up-find-resource",
    "up-find-player",
    "up-find-next-player",
    "up-find-player-flare",
    "up-add-object-by-id",
    "up-add-object-cost",
    "up-remove-objects",
    "up-filter-status",
    "up-filter-distance",
    "up-filter-garrison",
    "up-filter-include",
    "up-filter-exclude",
    "up-filter-range",
    "up-filter-health",
    "up-filter-attack",
    "up-clean-search",
))

_PER_LOGIC_OPS: frozenset[str] = frozenset((
    "and",
    "or",
    "not",
    "nand",
    "nor",
    "xor",
    "xnor",
))

# Explicitly allowlisted read-only PER facts: op -> (min_args, max_args, read_goal_arg_spans)
_READONLY_PER_FACTS: dict[str, tuple[int, int, dict[int, int]]] = {
    "true": (0, 0, {}),
    "false": (0, 0, {}),
    "goal": (2, 2, {0: 1}),
    "up-compare-goal": (3, 3, {0: 1}),
    "up-compare-flag": (3, 3, {0: 1}),
    "up-compare-const": (3, 3, {}),
    "up-compare-sn": (3, 3, {}),
    "up-compare-text": (3, 3, {}),
    "up-point-explored": (3, 3, {0: 2}),
    "up-point-elevation": (3, 3, {0: 2}),
    "up-point-terrain": (3, 3, {0: 2}),
    "up-point-contains": (4, 4, {0: 2}),
    "up-point-distance": (4, 4, {0: 2, 1: 2}),
    "up-allied-goal": (3, 3, {1: 1}),
    "up-allied-sn": (3, 3, {}),
    "game-time": (2, 2, {}),
    "current-age": (2, 2, {}),
    "population": (2, 2, {}),
    "population-headroom": (2, 2, {}),
    "housing-headroom": (2, 2, {}),
    "unit-type-count": (3, 3, {}),
    "unit-type-count-total": (3, 3, {}),
    "building-type-count": (3, 3, {}),
    "building-type-count-total": (3, 3, {}),
    "military-population": (2, 2, {}),
    "civilian-population": (2, 2, {}),
    "food-amount": (2, 2, {}),
    "wood-amount": (2, 2, {}),
    "gold-amount": (2, 2, {}),
    "stone-amount": (2, 2, {}),
    "research-completed": (1, 1, {}),
    "research-available": (1, 1, {}),
    "strategic-number": (3, 3, {}),
    "up-research-status": (3, 3, {}),
    "up-object-data": (3, 3, {}),
    "up-enemy-buildings-in-town": (2, 2, {}),
    "up-enemy-units-in-town": (2, 2, {}),
    "up-enemy-villagers-in-town": (2, 2, {}),
    "up-players-in-game": (3, 3, {}),
    "up-gaia-type-count": (3, 3, {}),
    "up-gaia-type-count-total": (3, 3, {}),
    "up-pending-objects": (3, 3, {}),
    "up-pending-placement": (1, 1, {}),
    "up-remaining-boar-amount": (2, 2, {}),
    "up-group-size": (3, 3, {}),
    "up-timer-status": (3, 3, {}),
    "up-attacker-class": (2, 2, {}),
    "up-projectile-detected": (3, 3, {}),
    "up-projectile-target": (3, 3, {}),
    "up-resource-amount": (3, 3, {}),
    "up-resource-percent": (3, 3, {}),
    "up-idle-unit-count": (3, 3, {}),
    "up-villager-type-count": (3, 3, {}),
    "up-villager-type-count-total": (3, 3, {}),
    "up-can-build": (3, 3, {}),
    "up-can-train": (3, 3, {}),
    "up-can-research": (3, 3, {}),
    "up-can-build-line": (4, 4, {}),
}

# Explicitly allowlisted read-only PER actions (shadow-goal read/write + logging + no-op):
# op -> (min_args, max_args, write_goal_arg_spans, read_goal_arg_spans)
_READONLY_PER_ACTIONS: dict[str, tuple[int, int, dict[int, int], dict[int, int]]] = {
    "do-nothing": (0, 0, {}, {}),
    "disable-self": (0, 0, {}, {}),
    "set-goal": (2, 2, {0: 1}, {}),
    "up-modify-goal": (3, 3, {0: 1}, {}),
    "up-get-fact": (3, 3, {2: 1}, {}),
    "up-get-fact-min": (4, 4, {3: 1}, {}),
    "up-get-fact-max": (4, 4, {3: 1}, {}),
    "up-get-fact-sum": (4, 4, {3: 1}, {}),
    "up-get-player-fact": (4, 4, {3: 1}, {}),
    "up-get-focus-fact": (3, 3, {2: 1}, {}),
    "up-get-target-fact": (3, 3, {2: 1}, {}),
    "up-get-object-data": (2, 2, {1: 1}, {}),
    "up-get-object-target-data": (2, 2, {1: 1}, {}),
    "up-get-object-type-data": (3, 3, {2: 1}, {}),
    "up-get-point": (2, 2, {1: 2}, {}),
    "up-copy-point": (2, 2, {0: 2}, {1: 2}),
    "up-add-point": (4, 4, {0: 2}, {1: 2}),
    "up-bound-point": (2, 2, {0: 2}, {1: 2}),
    "up-bound-precise-point": (4, 4, {0: 2}, {1: 2}),
    "up-get-point-distance": (3, 3, {2: 1}, {0: 2, 1: 2}),
    "up-get-path-distance": (3, 3, {2: 1}, {0: 2}),
    "up-get-point-elevation": (2, 2, {1: 1}, {0: 2}),
    "up-get-point-terrain": (2, 2, {1: 1}, {0: 2}),
    "up-get-point-zone": (2, 2, {1: 1}, {0: 2}),
    "up-get-point-contains": (3, 3, {2: 1}, {0: 2}),
    "up-get-search-state": (1, 1, {0: 4}, {}),
    "up-get-threat-data": (4, 4, {0: 1, 1: 1, 2: 1, 3: 1}, {}),
    "up-get-timer": (2, 2, {1: 1}, {}),
    "up-get-cost-delta": (1, 1, {0: 4}, {}),
    "up-get-group-size": (2, 2, {1: 1}, {}),
    "up-get-rule-id": (1, 1, {0: 1}, {}),
    "up-get-victory-data": (3, 3, {0: 1, 1: 1, 2: 1}, {}),
    "up-log-data": (3, 3, {}, {2: 1}),
    "xs-script-call": (1, 1, {}, {}),
}

_PER_TYPED_OPS: frozenset[str] = frozenset((
    "==", "!=", "<", ">", "<=", ">=", "=", "+", "-", "*", "/", "%",
    "mod", "z/", "neg", "min", "max", "and", "or", "xor", "b:",
))

# Known mutating XS engine functions forbidden in read-only fragments.
MUTATING_XS_FUNCTIONS: frozenset[str] = frozenset((
    "xsEffectAmount",
    "xsTaskAmount",
    "xsResearchTechnology",
    "xsEnableRule",
    "xsDisableRule",
    "xsDisableSelf",
    "xsSetRulePriority",
    "xsSetRuleMinInterval",
    "xsSetRuleMaxInterval",
    "xsChatData",
    "xsSetTriggerVariable",
    "xsArrayCreateInt",
    "xsArraySetInt",
    "xsArrayCreateFloat",
    "xsArraySetFloat",
    "xsArrayCreateBool",
    "xsArraySetBool",
    "xsArrayCreateString",
    "xsArraySetString",
    "xsArrayCreateVector",
    "xsArraySetVector",
    "xsGetRandomNumber",
    "xsGetRandomNumberLH",
    "xsCreateFile",
    "xsOpenFile",
    "xsWriteInt",
    "xsWriteFloat",
    "xsWriteString",
    "xsCloseFile",
    "xsSetPlayerAttribute",
    "xsModifyPlayerAttribute",
))

_READONLY_XS_BUILTINS: dict[str, int] = {
    "xsGetGoal": 1,
    "xsSetGoal": 2,
    "xsGetGameTime": 0,
    "xsGetTime": 0,
}

_XS_TYPE_KEYWORDS: frozenset[str] = frozenset(("void", "int", "bool", "float", "string", "vector"))
_XS_QUALIFIER_KEYWORDS: frozenset[str] = frozenset(("extern", "const", "mutable", "static"))
_XS_CONTROL_KEYWORDS: frozenset[str] = frozenset((
    "if", "else", "while", "for", "switch", "case", "default", "return", "break", "continue",
))
_PER_INT_RE = re.compile(r"^-?\d+$")
_PER_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")


def _has_execution_receipt_gap(unknown_fields: Sequence[str]) -> bool:
    for raw in unknown_fields:
        low = str(raw).strip().lower()
        if low in EXECUTION_RECEIPT_GAP_FIELDS:
            return True
        if "execution_receipt" in low or "real_per_xs" in low:
            return True
    return False


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return (type(value) is int or type(value) is float) and math.isfinite(value)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _parse_sequenced_id(raw_id: Any, prefix: str) -> int | None:
    """Parse ``f'{prefix}{seq}'`` where ``seq`` is a canonical positive ASCII int (>= 1)."""
    if not isinstance(raw_id, str) or not raw_id.startswith(prefix):
        return None
    seq_part = raw_id[len(prefix):]
    if not seq_part or seq_part[0] == "0":
        return None
    if not all("0" <= ch <= "9" for ch in seq_part):
        return None
    return int(seq_part)


def _norm_point(point: Any) -> tuple[float, float] | None:
    if point is None:
        return None
    _require(
        isinstance(point, (tuple, list))
        and len(point) == 2
        and _is_number(point[0])
        and _is_number(point[1]),
        "point must be a 2-element sequence of finite numbers",
    )
    return (float(point[0]), float(point[1]))


def _norm_str_tuple(items: Sequence[str]) -> tuple[str, ...]:
    vals = tuple(sorted({str(x) for x in items}))
    _require(all(isinstance(x, str) and bool(x.strip()) for x in vals),
             "entries must be non-empty strings")
    return vals


def _norm_int_tuple(items: Sequence[int]) -> tuple[int, ...]:
    vals = tuple(sorted(set(items)))
    _require(all(_is_int(x) and x >= 0 for x in vals), "entries must be non-negative ints")
    return vals


def _points_close(a: tuple[float, float] | None, b: tuple[float, float] | None, tol: float = 1e-3) -> bool:
    if a is None or b is None:
        return a is b
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= tol


def _orders_match(expected: UnitOrderSpec, observed: UnitOrderSpec) -> bool:
    if expected.unit_id != observed.unit_id or expected.verb != observed.verb:
        return False
    if expected.target_id != observed.target_id:
        return False
    if expected.item != observed.item:
        return False
    return _points_close(expected.point, observed.point)


class ObservationSource(str, Enum):
    DIRECT_HOST_READBACK = "direct_host_readback"
    DERIVED_SEAT_LOCAL = "derived_seat_local"
    APPROXIMATED_HOST_SERVICE = "approximated_host_service"
    OFFLINE_SIMULATOR_SURROGATE = "offline_simulator_surrogate"
    UNAVAILABLE_UNKNOWN = "unavailable_unknown"


class CapabilityStatus(str, Enum):
    AVAILABLE_OFFLINE = "available_public_offline"
    APPROXIMATED_OFFLINE = "approximated_offline_only"
    MISSING_REQUIRES_LIVE_HOST = "missing_requires_live_host"


class ReadbackSourceKind(str, Enum):
    REAL_HOST_READBACK = "real_host_readback"
    COMMAND_ISSUED_ONLY = "command_issued_only"
    RULE_FIRED_ONLY = "rule_fired_only"
    XS_ACK_ONLY = "xs_ack_only"
    SYNC_SURROGATE_REPLY = "sync_surrogate_reply"
    OFFLINE_SIMULATOR_OBSERVATION = "offline_simulator_observation"
    DERIVED_SEAT_OBSERVATION = "derived_seat_observation"
    UNKNOWN_SOURCE = "unknown_source"
    MISSING = "missing"


class CorrelationStatus(str, Enum):
    PENDING = "pending"
    PROVEN_EFFECTIVE = "proven_effective"
    PROVEN_REJECTED = "proven_rejected"
    PROVEN_RELEASED = "proven_released"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CapabilityItem:
    """Explicit public availability vs live-host gap record for one observation/readback channel."""
    channel: str
    status: CapabilityStatus
    public_evidence: str
    gap_reason: str
    live_verification_required: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "status": self.status.value,
            "public_evidence": self.public_evidence,
            "gap_reason": self.gap_reason,
            "live_verification_required": self.live_verification_required,
        }


@dataclass(frozen=True, slots=True)
class HostCapabilityReport:
    """Read-only capability & gap audit report for a specific host profile."""
    host_profile: str
    live_verified: bool
    read_only_compatible: bool
    can_prove_real_execution: bool
    items: tuple[CapabilityItem, ...]
    missing_channels: tuple[str, ...]
    approximated_channels: tuple[str, ...]

    def __post_init__(self) -> None:
        _require(isinstance(self.host_profile, str) and bool(self.host_profile.strip()),
                 "invalid host_profile")
        _require(self.live_verified is False,
                 "Stage 2 offline adapter MUST NOT claim live_verified=True")
        _require(self.can_prove_real_execution is False,
                 "Stage 2 offline adapter MUST NOT claim can_prove_real_execution=True without live verification")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": ADAPTER_SCHEMA_VERSION,
            "host_profile": self.host_profile,
            "live_verified": self.live_verified,
            "read_only_compatible": self.read_only_compatible,
            "can_prove_real_execution": self.can_prove_real_execution,
            "missing_channels": list(self.missing_channels),
            "approximated_channels": list(self.approximated_channels),
            "items": [item.to_dict() for item in self.items],
        }


def build_host_capability_report(host_profile: str) -> HostCapabilityReport:
    """Return an explicit, audited capability and gap report for a known host profile.

    No profile claims live AoE2 DE verification. Missing channels remain explicitly
    marked ``missing_requires_live_host``.
    """
    profiles: dict[str, tuple[bool, bool, tuple[CapabilityItem, ...]]] = {
        "pinned_sim_command_control": (
            True,
            False,
            (
                CapabilityItem(
                    channel="seat_visible_units_and_contacts",
                    status=CapabilityStatus.AVAILABLE_OFFLINE,
                    public_evidence="sim.World.observe(seat) -> View(own, visible, memory, stock, pop)",
                    gap_reason="Simulator View approximates real DE LOS, garrison visibility, and projectile cues",
                    live_verification_required="Calibrate object search radius, LOS edges, and garrison flags in live DE",
                ),
                CapabilityItem(
                    channel="unit_identity_and_group_slots",
                    status=CapabilityStatus.APPROXIMATED_OFFLINE,
                    public_evidence="Monotonic sim unit IDs; no native PER 0..19 control groups in pinned 472b7a8",
                    gap_reason="Pinned 472b7a8 sim/per lacks up-create-group/up-set-group slot reuse semantics",
                    live_verification_required="Verify DE unique-id stability across garrison/upgrade/load and group slots 0..19",
                ),
                CapabilityItem(
                    channel="order_and_queue_readback",
                    status=CapabilityStatus.AVAILABLE_OFFLINE,
                    public_evidence="Post-step View.own exposes unit.order and unit.queue; tools/command_control.py is sync surrogate only",
                    gap_reason="Synchronous CommandControl receipts do NOT exist in real AoE2 DE PER/XS",
                    live_verification_required="Measure post-order object_data-action/order/target/train-count latency in live DE",
                ),
                CapabilityItem(
                    channel="under_attack_and_route_blocked_events",
                    status=CapabilityStatus.APPROXIMATED_OFFLINE,
                    public_evidence="Derived seat-locally from HP delta, visible defenses, and stalled movement in View",
                    gap_reason="Pinned 472b7a8 View lacks native threat/warning channels and engine pathfinder failure codes",
                    live_verification_required="Calibrate object_data-under-attack, up-get-threat-data, and path-block detection in live DE",
                ),
                CapabilityItem(
                    channel="real_per_xs_execution_receipt_channel",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="None in public code; CommandControl is offline surrogate only",
                    gap_reason="Native AoE2 DE PER/XS has no synchronous per-order execution receipt protocol",
                    live_verification_required="User-authorized live host readback correlation experiment with controlled orders",
                ),
            ),
        ),
        "sim_per_legacy_subset": (
            True,
            False,
            (
                CapabilityItem(
                    channel="seat_visible_units_and_contacts",
                    status=CapabilityStatus.AVAILABLE_OFFLINE,
                    public_evidence="sim/per/controller.py consumes View for one seat",
                    gap_reason="Legacy subset supports only basic facts/actions without XS or up-get-object-data",
                    live_verification_required="Full PER/XS runtime verification on authorized live host",
                ),
                CapabilityItem(
                    channel="unit_identity_and_group_slots",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="tools/per_xs_host.py census shows 103..231 missing ops vs real scripts",
                    gap_reason="Legacy sim/per lacks up-find-local/remote handles, up-create-group, and XS callbacks",
                    live_verification_required="Live DE group slot & handle lifecycle audit",
                ),
                CapabilityItem(
                    channel="real_per_xs_execution_receipt_channel",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="sim/per/controller.py records local blocked failures only",
                    gap_reason="No real host execution readback or engine drop/override calibration",
                    live_verification_required="User-authorized live DE command-to-readback calibration",
                ),
            ),
        ),
        "sim_per_host_offline": (
            True,
            False,
            (
                CapabilityItem(
                    channel="seat_visible_units_and_contacts",
                    status=CapabilityStatus.AVAILABLE_OFFLINE,
                    public_evidence="AOE2_sim sim/per/host_objects.py + host_search.py over seat-local View",
                    gap_reason="Several object-data fields (35/36/50..53/63/22/79) remain explicitly approximated",
                    live_verification_required="Verify DE object_data fields against live game logs",
                ),
                CapabilityItem(
                    channel="unit_identity_and_group_slots",
                    status=CapabilityStatus.AVAILABLE_OFFLINE,
                    public_evidence="host_objects.py handles + host_search.py group slots 0..19 (max 40 units)",
                    gap_reason="Offline handle table does not prove DE save/load persistence or engine group eviction",
                    live_verification_required="Test DE save/load and garrison handle/group persistence in live host",
                ),
                CapabilityItem(
                    channel="scan_summary_and_preview",
                    status=CapabilityStatus.AVAILABLE_OFFLINE,
                    public_evidence="ScriptMatch.scan_summary / scan_probe / frame(seat).receipts (offline simulator)",
                    gap_reason="scan_summary exposes post-scan final Goal values only; multiple intra-scan writes collapse",
                    live_verification_required="Verify live Goal write ordering and XS synchronous scan semantics in DE",
                ),
                CapabilityItem(
                    channel="real_per_xs_execution_receipt_channel",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="ScriptMatch receipts come from offline sim World.issue, not AoE2 DE engine",
                    gap_reason="Offline simulator receipts cannot prove real AoE2 DE command acceptance or async override latency",
                    live_verification_required="User-authorized live DE readback correlation test",
                ),
            ),
        ),
        "ab_net_wire_telemetry": (
            True,
            False,
            (
                CapabilityItem(
                    channel="per_request_and_xs_score_wire_frames",
                    status=CapabilityStatus.AVAILABLE_OFFLINE,
                    public_evidence="tools/net_*_wire.py (net_wire, net_raid_wire, net_early_wire, net_fork_wire, net_arc_wire, net_contact_wire)",
                    gap_reason="Wire frames record requests, rule hits, candidate waypoints, and XS ack=2 only",
                    live_verification_required="Attach post-order object/queue readback frames in future authorized live host",
                ),
                CapabilityItem(
                    channel="real_per_xs_execution_receipt_channel",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="tools/host_k_check.py explicitly notes: request identified, acceptance cannot be",
                    gap_reason="No engine execution/acceptance/completion readback exists in current wire formats",
                    live_verification_required="User-authorized live host readback correlation stream",
                ),
                CapabilityItem(
                    channel="rule_and_goal_headroom",
                    status=CapabilityStatus.APPROXIMATED_OFFLINE,
                    public_evidence="AB-NetK uses 9,254/10,000 rules; Goals 12000..13081 & 15855..15863 occupied",
                    gap_reason="Static budget check only; live DE package compatibility and load stability unverified",
                    live_verification_required="Read-only live load & zero-diff shadow validation after user authorization",
                ),
            ),
        ),
        "live_aoe2de_per_xs_unverified": (
            True,
            False,
            (
                CapabilityItem(
                    channel="live_scan_timing_and_clock_stability",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="None (live host execution is prohibited without explicit user authorization)",
                    gap_reason="game-time / timeMilli cadence jitter, pause/resume, and save/load clock behavior unmeasured",
                    live_verification_required="Controlled live DE timestamp log across normal play, pause, and save/load",
                ),
                CapabilityItem(
                    channel="live_object_handle_and_group_slot_stability",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="Static AIREF documentation only",
                    gap_reason="Handle survival across garrison/upgrade/load and group slot 0..19 contention unverified",
                    live_verification_required="Controlled live DE handle & group-slot reuse log",
                ),
                CapabilityItem(
                    channel="live_order_and_queue_readback_correlation",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="No live post-order object_data / queue readback protocol deployed",
                    gap_reason="Engine silent drops, pathing aborts, auto-attack overrides, and multi-scan latency unmeasured",
                    live_verification_required="Controlled live DE readback correlation trials before any write authority",
                ),
                CapabilityItem(
                    channel="live_multi_seat_isolation",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="Offline single-seat isolation tests only",
                    gap_reason="Multi-AI Goal/XS isolation under 2..8 seats and save/load not yet verified in live DE",
                    live_verification_required="Controlled multi-AI live DE isolation check",
                ),
                CapabilityItem(
                    channel="live_xs_scoping_and_runtime_semantics",
                    status=CapabilityStatus.MISSING_REQUIRES_LIVE_HOST,
                    public_evidence="Public simulator XS interpreter (AOE2_sim sim/per/xs_host.py) shares flat function-local bindings across nested blocks; tools/xs_eval.py rejects inner redeclaration",
                    gap_reason="Real AoE2 DE XS block-scoping, inner redeclaration, const shadowing, and runtime error semantics are unverified on live host",
                    live_verification_required="Controlled live DE XS scoping & syntax audit before claiming live safety",
                ),
            ),
        ),
    }
    if host_profile not in profiles:
        raise ValueError(f"unknown host profile: {host_profile!r}")
    read_only_ok, can_prove, items = profiles[host_profile]
    missing = tuple(i.channel for i in items if i.status == CapabilityStatus.MISSING_REQUIRES_LIVE_HOST)
    approx = tuple(i.channel for i in items if i.status == CapabilityStatus.APPROXIMATED_OFFLINE)
    return HostCapabilityReport(
        host_profile=host_profile,
        live_verified=False,
        read_only_compatible=read_only_ok,
        can_prove_real_execution=can_prove,
        items=items,
        missing_channels=missing,
        approximated_channels=approx,
    )


def _tokenize_per(per_text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Single-pass PER lexer: properly respects quoted strings before ';' line comments."""
    tokens: list[tuple[str, str]] = []
    errors: list[str] = []
    i = 0
    n = len(per_text)
    while i < n:
        ch = per_text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == ";":
            while i < n and per_text[i] not in "\r\n":
                i += 1
            continue
        if ch == '"':
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = per_text[i]
                if c == "\\":
                    if i + 1 >= n:
                        break
                    buf.append(per_text[i + 1])
                    i += 2
                    continue
                if c == '"':
                    closed = True
                    i += 1
                    break
                buf.append(c)
                i += 1
            if not closed:
                errors.append("per_unterminated_string")
                break
            tokens.append(("STR", "".join(buf)))
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        start = i
        while i < n and per_text[i] not in ' \t\r\n();"':
            i += 1
        tokens.append(("ATOM", per_text[start:i]))
    return tokens, errors


def _parse_per_sexprs(tokens: Sequence[tuple[str, str]]) -> tuple[list[Any], list[str]]:
    """Parse PER tokens into nested S-expressions with strict parenthesis checking."""
    forms: list[Any] = []
    stack: list[list[Any]] = []
    errors: list[str] = []
    for kind, val in tokens:
        if kind == "LPAREN":
            lst: list[Any] = []
            if stack:
                stack[-1].append(lst)
            else:
                forms.append(lst)
            stack.append(lst)
        elif kind == "RPAREN":
            if not stack:
                errors.append("per_unbalanced_parentheses")
            else:
                stack.pop()
        else:
            if kind == "ATOM" and val.startswith("#"):
                errors.append(f"per_preprocessor_directive:{val.lower()}")
            item = (kind, val)
            if stack:
                stack[-1].append(item)
            else:
                errors.append(f"per_top_level_non_list:{val}")
    if stack:
        errors.append("per_unbalanced_parentheses")
    return forms, errors


def _normalize_per_args(raw_args: Sequence[Any]) -> tuple[list[tuple[str, Any]], list[str]]:
    """Coalesce UserPatch typed prefixes (c:, g:, s:) and operator goal-modes (g:==, g:+)."""
    out: list[tuple[str, Any]] = []
    errors: list[str] = []
    i = 0
    n = len(raw_args)
    next_mode: str | None = None
    while i < n:
        tok = raw_args[i]
        if isinstance(tok, list):
            out.append((next_mode or "list", tok))
            next_mode = None
            i += 1
            continue
        kind, val = tok
        if kind == "STR":
            out.append((next_mode or "str", val))
            next_mode = None
            i += 1
            continue
        low = val.lower()
        if low in ("c:", "g:", "s:"):
            if i + 1 >= n:
                errors.append(f"per_dangling_prefix:{low}")
                break
            nxt = raw_args[i + 1]
            prefix = low[0]
            if isinstance(nxt, list):
                errors.append(f"per_prefix_before_list:{low}")
                out.append((prefix, nxt))
            else:
                out.append((prefix, nxt[1]))
            next_mode = None
            i += 2
            continue
        if len(low) > 2 and low[1] == ":" and low[0] in ("c", "g", "s"):
            prefix = low[0]
            rest = val[2:]
            if rest.lower() in _PER_TYPED_OPS:
                out.append(("op", val))
                next_mode = prefix
            else:
                out.append((prefix, rest))
                next_mode = None
            i += 1
            continue
        out.append((next_mode or "bare", val))
        next_mode = None
        i += 1
    return out, errors


def _analyze_per_fragment(per_text: str) -> dict[str, Any]:
    tokens, tok_errors = _tokenize_per(per_text)
    forms, parse_errors = _parse_per_sexprs(tokens)
    unsupported: list[str] = list(tok_errors) + list(parse_errors)
    mutating_ops: set[str] = set()
    unknown_ops: set[str] = set()
    uncertain_goals: list[str] = []
    read_goals: set[int] = set()
    written_goals: set[int] = set()
    xs_callbacks: list[str] = []
    consts: dict[str, int | None] = {}
    fragment_rules = 0

    def _resolve_goal_arg(op: str, mode: str, val: Any, *, span: int, is_write: bool, is_explicit_g_ref: bool = False) -> None:
        if isinstance(val, list):
            unsupported.append(f"per_nested_list_goal_arg:{op}")
            return
        if mode == "str":
            uncertain_goals.append(f"per_string_goal_arg:{op}:{val}")
            return
        if mode == "s":
            uncertain_goals.append(f"per_sn_indirect_goal:{op}:{val}")
            return
        if mode == "g" and not is_explicit_g_ref:
            # Output/goal parameter itself already expects a goal ID; g: here is double-indirection!
            uncertain_goals.append(f"per_indirect_goal:{op}:{val}")
            if isinstance(val, str) and _PER_INT_RE.match(val):
                gid = int(val)
                if gid > 0:
                    (written_goals if is_write else read_goals).add(gid)
            return
        if not isinstance(val, str):
            uncertain_goals.append(f"per_unresolved_goal:{op}:{val}")
            return
        resolved: int | None = None
        if _PER_INT_RE.match(val):
            resolved = int(val)
        else:
            key = val.lower()
            if key in consts:
                resolved = consts[key]
        if resolved is None:
            uncertain_goals.append(f"per_unresolved_goal_alias:{op}:{val}")
            return
        if resolved <= 0:
            uncertain_goals.append(f"per_invalid_goal_id:{op}:{resolved}")
            return
        bucket = written_goals if is_write else read_goals
        for offset in range(span):
            bucket.add(resolved + offset)

    def _inspect_call(form: list[Any], role: str) -> None:
        if not form:
            unsupported.append(f"per_empty_form:{role}")
            return
        head = form[0]
        if not (isinstance(head, tuple) and head[0] == "ATOM"):
            unsupported.append(f"per_non_atom_head:{role}")
            return
        op = head[1].lower()
        raw_args = form[1:]

        if role == "fact" and op in _PER_LOGIC_OPS:
            if op == "not":
                if len(raw_args) != 1:
                    unsupported.append("per_arity_mismatch:not")
            elif len(raw_args) < 2:
                unsupported.append(f"per_arity_mismatch:{op}")
            for sub in raw_args:
                if isinstance(sub, list):
                    _inspect_call(sub, "fact")
                else:
                    unsupported.append(f"per_logic_non_list_arg:{op}")
            return

        # Inspect any unexpected nested lists inside non-logic calls so hidden mutators cannot hide
        for sub in raw_args:
            if isinstance(sub, list):
                unsupported.append(f"per_unexpected_nested_list:{op}")
                _inspect_call(sub, role)

        norm_args, arg_errs = _normalize_per_args(raw_args)
        unsupported.extend(arg_errs)

        if op in MUTATING_PER_ACTIONS:
            mutating_ops.add(op)
            return

        if op == "up-get-indirect-goal":
            uncertain_goals.append("per_indirect_goal:up-get-indirect-goal")
            if len(norm_args) >= 2:
                _resolve_goal_arg(op, norm_args[0][0], norm_args[0][1], span=1, is_write=False)
                _resolve_goal_arg(op, norm_args[1][0], norm_args[1][1], span=1, is_write=True)
            return

        if role == "fact":
            if op not in _READONLY_PER_FACTS:
                unknown_ops.add(op)
                return
            min_a, max_a, read_pos = _READONLY_PER_FACTS[op]
            if not (min_a <= len(norm_args) <= max_a):
                unsupported.append(f"per_arity_mismatch:{op}")
            for idx, span in read_pos.items():
                if idx < len(norm_args):
                    _resolve_goal_arg(op, norm_args[idx][0], norm_args[idx][1], span=span, is_write=False)
            for idx, (mode, val) in enumerate(norm_args):
                if idx not in read_pos and mode == "g":
                    _resolve_goal_arg(op, mode, val, span=1, is_write=False, is_explicit_g_ref=True)
            return

        # role == "action" (or bare top-level call analyzed defensively)
        if op not in _READONLY_PER_ACTIONS:
            if role == "top_level" and op in _READONLY_PER_FACTS:
                min_a, max_a, read_pos = _READONLY_PER_FACTS[op]
                for idx, span in read_pos.items():
                    if idx < len(norm_args):
                        _resolve_goal_arg(op, norm_args[idx][0], norm_args[idx][1], span=span, is_write=False)
                return
            unknown_ops.add(op)
            return

        min_a, max_a, write_pos, read_pos = _READONLY_PER_ACTIONS[op]
        if not (min_a <= len(norm_args) <= max_a):
            unsupported.append(f"per_arity_mismatch:{op}")
        if op == "xs-script-call":
            if len(norm_args) == 1 and norm_args[0][0] == "str" and isinstance(norm_args[0][1], str) and norm_args[0][1].strip():
                xs_callbacks.append(norm_args[0][1].strip())
            else:
                unsupported.append("per_xs_script_call_requires_literal_target")
            return
        for idx, span in write_pos.items():
            if idx < len(norm_args):
                _resolve_goal_arg(op, norm_args[idx][0], norm_args[idx][1], span=span, is_write=True)
        for idx, span in read_pos.items():
            if idx < len(norm_args):
                mode, val = norm_args[idx]
                # up-log-data accepts c: constant as arg 2 (not a goal); bare/g: arg is a goal ID
                if op == "up-log-data" and mode == "c":
                    continue
                _resolve_goal_arg(op, mode, val, span=span, is_write=False)
        for idx, (mode, val) in enumerate(norm_args):
            if idx not in write_pos and idx not in read_pos and mode == "g":
                _resolve_goal_arg(op, mode, val, span=1, is_write=False, is_explicit_g_ref=True)

    for form in forms:
        if not isinstance(form, list) or not form:
            unsupported.append("per_empty_top_level_form")
            continue
        head = form[0]
        if not (isinstance(head, tuple) and head[0] == "ATOM"):
            unsupported.append("per_non_atom_top_level_head")
            continue
        head_op = head[1].lower()
        if head_op == "defconst":
            if len(form) != 3 or not (isinstance(form[1], tuple) and form[1][0] == "ATOM") or not (isinstance(form[2], tuple) and form[2][0] == "ATOM"):
                unsupported.append("per_malformed_defconst")
                continue
            cname = form[1][1].lower()
            cval_raw = form[2][1]
            if not _PER_IDENT_RE.match(cname):
                unsupported.append(f"per_invalid_defconst_name:{cname}")
                continue
            resolved_c: int | None = None
            if _PER_INT_RE.match(cval_raw):
                resolved_c = int(cval_raw)
            elif cval_raw.lower() in consts:
                resolved_c = consts[cval_raw.lower()]
            else:
                unsupported.append(f"per_non_literal_defconst:{cname}")
            if cname in consts and consts[cname] != resolved_c:
                unsupported.append(f"per_redefined_defconst:{cname}")
                consts[cname] = None
            else:
                consts[cname] = resolved_c
        elif head_op == "defrule":
            fragment_rules += 1
            arrow_positions = [
                idx for idx, item in enumerate(form[1:], start=1)
                if isinstance(item, tuple) and item == ("ATOM", "=>")
            ]
            if len(arrow_positions) != 1:
                unsupported.append("per_malformed_defrule")
                # Still inspect any list children defensively so mutators/goal writes are surfaced
                for child in form[1:]:
                    if isinstance(child, list):
                        _inspect_call(child, "top_level")
                continue
            arrow_idx = arrow_positions[0]
            facts = form[1:arrow_idx]
            actions = form[arrow_idx + 1:]
            if not facts or not actions:
                unsupported.append("per_malformed_defrule_empty_side")
            for f in facts:
                if isinstance(f, list):
                    _inspect_call(f, "fact")
                else:
                    unsupported.append("per_non_list_fact")
            for a in actions:
                if isinstance(a, list):
                    _inspect_call(a, "action")
                else:
                    unsupported.append("per_non_list_action")
        else:
            unsupported.append(f"per_unexpected_top_level_form:{head_op}")
            _inspect_call(form, "top_level")

    return {
        "fragment_rules": fragment_rules,
        "mutating_ops": mutating_ops,
        "unknown_ops": unknown_ops,
        "unsupported_syntax": unsupported,
        "uncertain_goal_refs": uncertain_goals,
        "read_goals": read_goals,
        "written_goals": written_goals,
        "xs_callbacks": xs_callbacks,
    }


def _tokenize_xs(xs_text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Single-pass XS lexer handling strings, chars, // and /* */ comments, numbers, and ops."""
    tokens: list[tuple[str, str]] = []
    errors: list[str] = []
    i = 0
    n = len(xs_text)
    two_char_ops = frozenset(("==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "++", "--", "<<", ">>"))
    single_ops = frozenset("+-*/%<>=!&|^~?:")
    puncts = frozenset("(){}[];,")

    while i < n:
        ch = xs_text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "/" and i + 1 < n and xs_text[i + 1] == "/":
            i += 2
            while i < n and xs_text[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and xs_text[i + 1] == "*":
            i += 2
            closed = False
            while i + 1 < n:
                if xs_text[i] == "*" and xs_text[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                errors.append("xs_unterminated_block_comment")
                break
            continue
        if ch == '"':
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = xs_text[i]
                if c == "\\":
                    if i + 1 >= n:
                        break
                    buf.append(xs_text[i + 1])
                    i += 2
                    continue
                if c == '"':
                    closed = True
                    i += 1
                    break
                buf.append(c)
                i += 1
            if not closed:
                errors.append("xs_unterminated_string")
                break
            tokens.append(("STR", "".join(buf)))
            continue
        if ch == "'":
            i += 1
            closed = False
            while i < n:
                c = xs_text[i]
                if c == "\\":
                    if i + 1 >= n:
                        break
                    i += 2
                    continue
                if c == "'":
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                errors.append("xs_unterminated_char")
                break
            tokens.append(("CHAR", "'"))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (xs_text[i].isalnum() or xs_text[i] == "_"):
                i += 1
            tokens.append(("IDENT", xs_text[start:i]))
            continue
        if ch.isdigit():
            start = i
            if ch == "0" and i + 1 < n and xs_text[i + 1] in "xX":
                i += 2
                while i < n and xs_text[i] in "0123456789abcdefABCDEF":
                    i += 1
                tokens.append(("INT", xs_text[start:i]))
            else:
                while i < n and xs_text[i].isdigit():
                    i += 1
                if i < n and xs_text[i] == "." and i + 1 < n and xs_text[i + 1].isdigit():
                    i += 1
                    while i < n and xs_text[i].isdigit():
                        i += 1
                    tokens.append(("FLOAT", xs_text[start:i]))
                else:
                    tokens.append(("INT", xs_text[start:i]))
            continue
        if i + 1 < n and xs_text[i:i + 2] in two_char_ops:
            tokens.append(("OP", xs_text[i:i + 2]))
            i += 2
            continue
        if ch in puncts:
            tokens.append(("PUNCT", ch))
            i += 1
            continue
        if ch in single_ops:
            tokens.append(("OP", ch))
            i += 1
            continue
        errors.append(f"xs_unsupported_char:{ch}")
        i += 1

    # Verify balanced (), {}, []
    delim_stack: list[str] = []
    match_open = {")": "(", "}": "{", "]": "["}
    for kind, val in tokens:
        if kind != "PUNCT":
            continue
        if val in "({[":
            delim_stack.append(val)
        elif val in ")}]":
            if not delim_stack or delim_stack[-1] != match_open[val]:
                errors.append("xs_unbalanced_delimiters")
                break
            delim_stack.pop()
    if delim_stack:
        errors.append("xs_unbalanced_delimiters")
    return tokens, errors


def _join_xs_vals(a: set[int] | None, b: set[int] | None) -> set[int] | None:
    if a is None or b is None:
        return None
    merged = a | b
    return merged if len(merged) <= 32 else None


def _combine_xs_vals(lhs: set[int] | None, rhs: set[int] | None, op: str) -> set[int] | None:
    if lhs is None or rhs is None:
        return None
    res: set[int] = set()
    for a in lhs:
        for b in rhs:
            if op == "+":
                res.add(a + b)
            elif op == "-":
                res.add(a - b)
            elif op == "*":
                res.add(a * b)
            else:
                return None
            if len(res) > 32:
                return None
    return res if res else None


def _eval_xs_int_expr(
    expr_tokens: Sequence[tuple[str, str]],
    var_vals: dict[str, set[int] | None],
) -> set[int] | None:
    """Conservatively evaluate a pure integer constant/alias XS expression.

    Returns a bounded non-empty ``set[int]`` of all possible integer values, or ``None``
    if the expression depends on any dynamic/unknown value or unsupported operator.
    """
    if not expr_tokens:
        return None
    pos = [0]
    n = len(expr_tokens)

    def _parse_add() -> set[int] | None:
        val = _parse_mul()
        while pos[0] < n and expr_tokens[pos[0]][0] == "OP" and expr_tokens[pos[0]][1] in ("+", "-"):
            op = expr_tokens[pos[0]][1]
            pos[0] += 1
            rhs = _parse_mul()
            val = _combine_xs_vals(val, rhs, op)
        return val

    def _parse_mul() -> set[int] | None:
        val = _parse_unary()
        while pos[0] < n and expr_tokens[pos[0]][0] == "OP" and expr_tokens[pos[0]][1] == "*":
            op = expr_tokens[pos[0]][1]
            pos[0] += 1
            rhs = _parse_unary()
            val = _combine_xs_vals(val, rhs, op)
        return val

    def _parse_unary() -> set[int] | None:
        if pos[0] < n and expr_tokens[pos[0]][0] == "OP" and expr_tokens[pos[0]][1] in ("+", "-"):
            op = expr_tokens[pos[0]][1]
            pos[0] += 1
            inner = _parse_unary()
            if inner is None:
                return None
            return inner if op == "+" else {-v for v in inner}
        return _parse_primary()

    def _parse_primary() -> set[int] | None:
        if pos[0] >= n:
            return None
        kind, val = expr_tokens[pos[0]]
        if kind == "INT":
            pos[0] += 1
            try:
                return {int(val, 0)}
            except ValueError:
                return None
        if kind == "IDENT":
            pos[0] += 1
            if pos[0] < n and expr_tokens[pos[0]] == ("PUNCT", "("):
                return None
            resolved = var_vals.get(val)
            return set(resolved) if resolved else None
        if kind == "PUNCT" and val == "(":
            pos[0] += 1
            inner = _parse_add()
            if pos[0] >= n or expr_tokens[pos[0]] != ("PUNCT", ")"):
                return None
            pos[0] += 1
            return inner
        return None

    result = _parse_add()
    if pos[0] != n:
        return None
    return result


def _analyze_xs_fragment(xs_text: str) -> dict[str, Any]:
    """Order-independent interprocedural static analysis for read-only XS fragments.

    Semantics and safety boundary:
    - Does NOT conflate textual definition order with runtime call order: computes an
      order-independent whole-program fixpoint over all global variables and persistent
      static locals across every function body.
    - Models function-flat local bindings across nested blocks/if/else/loops matching the
      supported public simulator XS interpreter (``AOE2_sim`` ``sim/per/xs_host.py`` and
      synthetic short interpreter), where an inner ``int g = ...;`` mutates the function's
      shared ``local`` mapping rather than disappearing at ``}``.
    - Conservatively rejects scoping ambiguity where flat function-local semantics and
      lexical block scoping (or ``tools/xs_eval.py`` / unverified live AoE2 DE XS) could
      diverge: inner local redeclaration, nested-block shadowing of globals, block-escaped
      local references, and ``const`` reassignment/missing-initializer.
    - Clean function-top-level local shadowing of a global, immutable ``const`` bindings,
      and non-colliding inner-block locals that never escape their block remain accepted.
    - Never claims live AoE2 DE XS safety (live game XS scoping remains unverified).
    """
    tokens, tok_errors = _tokenize_xs(xs_text)
    unsupported: list[str] = list(tok_errors)
    mutating_ops: set[str] = set()
    unknown_ops: set[str] = set()
    uncertain_goals: list[str] = []
    read_goals: set[int] = set()
    written_goals: set[int] = set()
    defined_funcs: set[str] = set()

    @dataclass
    class _XsFuncState:
        locals: dict[str, set[int] | None]
        statics: set[str]
        consts: set[str]
        lexical_decls: list[set[str]]
        escaped_locals: set[str]
        ambiguous_locals: set[str]

    def _find_matching_in(seq: Sequence[tuple[str, str]], start_idx: int, open_ch: str, close_ch: str) -> int:
        depth = 0
        for j in range(start_idx, len(seq)):
            if seq[j] == ("PUNCT", open_ch):
                depth += 1
            elif seq[j] == ("PUNCT", close_ch):
                depth -= 1
                if depth == 0:
                    return j
        return -1

    def _split_top_level(seq: Sequence[tuple[str, str]], sep: str) -> list[list[tuple[str, str]]]:
        if not seq:
            return []
        parts: list[list[tuple[str, str]]] = [[]]
        depth = 0
        for tok in seq:
            if tok[0] == "PUNCT" and tok[1] in "([{":
                depth += 1
            elif tok[0] == "PUNCT" and tok[1] in ")]}":
                depth -= 1
            elif tok == ("PUNCT", sep) and depth == 0:
                parts.append([])
                continue
            parts[-1].append(tok)
        return parts

    # Scan for forbidden top-level/embedded keywords anywhere in tokens
    for kind, val in tokens:
        if kind == "IDENT" and val == "include":
            unsupported.append("xs_include_not_allowed")
        elif kind == "IDENT" and val == "rule":
            unsupported.append("xs_rule_declaration_not_allowed")

    def _classify_simple_stmt(stmt: list[tuple[str, str]]) -> tuple[Any, ...]:
        if not stmt:
            return ("empty",)
        # 1) Variable declaration: [qualifiers...] <type> <name> [= expr] [, ...]
        s_idx = 0
        is_static = False
        is_const = False
        while s_idx < len(stmt) and stmt[s_idx][0] == "IDENT" and stmt[s_idx][1] in _XS_QUALIFIER_KEYWORDS:
            if stmt[s_idx][1] == "static":
                is_static = True
            elif stmt[s_idx][1] == "const":
                is_const = True
            s_idx += 1
        if s_idx < len(stmt) and stmt[s_idx][0] == "IDENT" and stmt[s_idx][1] in _XS_TYPE_KEYWORDS:
            vtype = stmt[s_idx][1]
            s_idx += 1
            decls_raw = _split_top_level(stmt[s_idx:], ",")
            parsed_decls: list[tuple[str, list[tuple[str, str]] | None, list[tuple[str, str]] | None]] = []
            for decl in decls_raw:
                if not decl or decl[0][0] != "IDENT":
                    unsupported.append("xs_unsupported_declaration")
                    continue
                vname = decl[0][1]
                if len(decl) == 1:
                    parsed_decls.append((vname, None, None))
                elif len(decl) >= 3 and decl[1] == ("OP", "="):
                    parsed_decls.append((vname, decl[2:], None))
                else:
                    parsed_decls.append((vname, None, decl[1:]))
                    unsupported.append(f"xs_unsupported_declaration:{vname}")
            return ("decl", is_static, is_const, vtype, parsed_decls)

        # 2) Assignment statement: <ident> (=|+=|-=|*=|/=|%=) <expr>
        if (
            len(stmt) >= 3
            and stmt[0][0] == "IDENT"
            and stmt[1][0] == "OP"
            and stmt[1][1] in ("=", "+=", "-=", "*=", "/=", "%=")
        ):
            return ("assign", stmt[0][1], stmt[1][1], stmt[2:])

        # 3) Prefix/postfix increment/decrement
        if len(stmt) == 2 and (
            (stmt[0][0] == "IDENT" and stmt[1][0] == "OP" and stmt[1][1] in ("++", "--"))
            or (stmt[1][0] == "IDENT" and stmt[0][0] == "OP" and stmt[0][1] in ("++", "--"))
        ):
            vname = stmt[0][1] if stmt[0][0] == "IDENT" else stmt[1][1]
            op = stmt[1][1] if stmt[0][0] == "IDENT" else stmt[0][1]
            return ("incdec", vname, op)

        # 4) Return / break / continue
        if stmt[0][0] == "IDENT" and stmt[0][1] == "return":
            return ("return", stmt[1:])
        if len(stmt) == 1 and stmt[0][0] == "IDENT" and stmt[0][1] in ("break", "continue"):
            return ("jump", stmt[0][1])

        # 5) Well-formed function call statement
        if len(stmt) >= 3 and stmt[0][0] == "IDENT" and stmt[1] == ("PUNCT", "("):
            close_idx = _find_matching_in(stmt, 1, "(", ")")
            if close_idx == len(stmt) - 1:
                return ("call", stmt)

        return ("unsupported", stmt[0][1], stmt)

    def _parse_stmt_at(seq: Sequence[tuple[str, str]], idx: int) -> tuple[tuple[Any, ...], int]:
        m = len(seq)
        while idx < m and seq[idx] == ("PUNCT", ";"):
            idx += 1
        if idx >= m:
            return ("empty",), idx
        kind, val = seq[idx]

        # Compound block { ... }
        if kind == "PUNCT" and val == "{":
            close_b = _find_matching_in(seq, idx, "{", "}")
            if close_b == -1:
                unsupported.append("xs_unclosed_block")
                return ("empty",), m
            inner = _parse_stmts(seq[idx + 1:close_b])
            return ("block", inner), close_b + 1

        # switch labels: case <expr>: / default:
        if kind == "IDENT" and val in ("case", "default"):
            colon = idx + 1
            depth = 0
            while colon < m:
                tk, tv = seq[colon]
                if tk == "PUNCT" and tv in "([":
                    depth += 1
                elif tk == "PUNCT" and tv in ")]":
                    depth -= 1
                elif depth == 0 and tk == "OP" and tv == ":":
                    break
                colon += 1
            if colon < m and seq[colon] == ("OP", ":"):
                return ("label", list(seq[idx + 1:colon])), colon + 1
            unsupported.append(f"xs_malformed_switch_label:{val}")
            return ("empty",), colon

        # if (cond) then_stmt [else else_stmt]
        if kind == "IDENT" and val == "if":
            if idx + 1 < m and seq[idx + 1] == ("PUNCT", "("):
                close_p = _find_matching_in(seq, idx + 1, "(", ")")
                if close_p != -1:
                    cond_toks = list(seq[idx + 2:close_p])
                    then_stmt, next_idx = _parse_stmt_at(seq, close_p + 1)
                    else_stmt: tuple[Any, ...] | None = None
                    if next_idx < m and seq[next_idx] == ("IDENT", "else"):
                        else_stmt, next_idx = _parse_stmt_at(seq, next_idx + 1)
                    return ("if", cond_toks, then_stmt, else_stmt), next_idx
            unsupported.append("xs_malformed_if")
            return ("empty",), idx + 1

        # while (cond) body_stmt
        if kind == "IDENT" and val == "while":
            if idx + 1 < m and seq[idx + 1] == ("PUNCT", "("):
                close_p = _find_matching_in(seq, idx + 1, "(", ")")
                if close_p != -1:
                    cond_toks = list(seq[idx + 2:close_p])
                    body_stmt, next_idx = _parse_stmt_at(seq, close_p + 1)
                    return ("while", cond_toks, body_stmt), next_idx
            unsupported.append("xs_malformed_while")
            return ("empty",), idx + 1

        # do body_stmt while (cond);
        if kind == "IDENT" and val == "do":
            body_stmt, next_idx = _parse_stmt_at(seq, idx + 1)
            if next_idx + 1 < m and seq[next_idx] == ("IDENT", "while") and seq[next_idx + 1] == ("PUNCT", "("):
                close_p = _find_matching_in(seq, next_idx + 1, "(", ")")
                if close_p != -1:
                    cond_toks = list(seq[next_idx + 2:close_p])
                    end_idx = close_p + 1
                    if end_idx < m and seq[end_idx] == ("PUNCT", ";"):
                        end_idx += 1
                    return ("do_while", body_stmt, cond_toks), end_idx
            unsupported.append("xs_malformed_do_while")
            return ("empty",), next_idx

        # for (init; cond; step) body_stmt
        if kind == "IDENT" and val == "for":
            if idx + 1 < m and seq[idx + 1] == ("PUNCT", "("):
                close_p = _find_matching_in(seq, idx + 1, "(", ")")
                if close_p != -1:
                    header_parts = _split_top_level(seq[idx + 2:close_p], ";")
                    body_stmt, next_idx = _parse_stmt_at(seq, close_p + 1)
                    if len(header_parts) != 3:
                        unsupported.append("xs_malformed_for")
                        return ("for", [], list(seq[idx + 2:close_p]), [], body_stmt), next_idx
                    return ("for", header_parts[0], header_parts[1], header_parts[2], body_stmt), next_idx
            unsupported.append("xs_malformed_for")
            return ("empty",), idx + 1

        # switch (cond) body_stmt
        if kind == "IDENT" and val == "switch":
            if idx + 1 < m and seq[idx + 1] == ("PUNCT", "("):
                close_p = _find_matching_in(seq, idx + 1, "(", ")")
                if close_p != -1:
                    cond_toks = list(seq[idx + 2:close_p])
                    body_stmt, next_idx = _parse_stmt_at(seq, close_p + 1)
                    return ("switch", cond_toks, body_stmt), next_idx
            unsupported.append("xs_malformed_switch")
            return ("empty",), idx + 1

        # Simple statement up to ';' or '{' or '}'
        stmt_start = idx
        depth = 0
        while idx < m:
            tk, tv = seq[idx]
            if tk == "PUNCT" and tv in "([":
                depth += 1
            elif tk == "PUNCT" and tv in ")]":
                depth -= 1
            elif depth == 0 and tk == "PUNCT" and tv in (";", "{", "}"):
                break
            idx += 1
        raw_stmt = list(seq[stmt_start:idx])
        if idx < m and seq[idx] == ("PUNCT", ";"):
            idx += 1
        elif idx == stmt_start:
            # Unexpected stray token (e.g. '}')
            unsupported.append(f"xs_unexpected_token:{seq[idx][1]}")
            idx += 1
        return _classify_simple_stmt(raw_stmt), idx

    def _parse_stmts(seq: Sequence[tuple[str, str]]) -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = []
        idx = 0
        m = len(seq)
        while idx < m:
            if seq[idx] == ("PUNCT", ";"):
                idx += 1
                continue
            node, next_idx = _parse_stmt_at(seq, idx)
            if node[0] != "empty":
                out.append(node)
            idx = next_idx if next_idx > idx else idx + 1
        return out

    # Phase 1: Parse top-level items (function definitions + top-level decls/statements)
    func_defs: list[tuple[str, list[str], list[list[tuple[str, str]]], list[tuple[Any, ...]]]] = []
    top_stmts: list[tuple[Any, ...]] = []
    n = len(tokens)
    i = 0
    while i < n:
        if tokens[i] == ("PUNCT", ";"):
            i += 1
            continue
        # Check for function definition: [qualifiers...] <type> <name> ( ... ) { ... }
        q_idx = i
        while q_idx < n and tokens[q_idx][0] == "IDENT" and tokens[q_idx][1] in _XS_QUALIFIER_KEYWORDS:
            q_idx += 1
        is_func_def = False
        if (
            q_idx + 2 < n
            and tokens[q_idx][0] == "IDENT"
            and tokens[q_idx][1] in _XS_TYPE_KEYWORDS
            and tokens[q_idx + 1][0] == "IDENT"
            and tokens[q_idx + 2] == ("PUNCT", "(")
        ):
            close_p = _find_matching_in(tokens, q_idx + 2, "(", ")")
            if close_p != -1 and close_p + 1 < n and tokens[close_p + 1] == ("PUNCT", "{"):
                close_b = _find_matching_in(tokens, close_p + 1, "{", "}")
                if close_b != -1:
                    is_func_def = True
                    fname = tokens[q_idx + 1][1]
                    if fname in _READONLY_XS_BUILTINS or fname in MUTATING_XS_FUNCTIONS:
                        unsupported.append(f"xs_reserved_function_name:{fname}")
                    if fname in defined_funcs:
                        unsupported.append(f"xs_duplicate_function:{fname}")
                    defined_funcs.add(fname)
                    param_parts = _split_top_level(tokens[q_idx + 3:close_p], ",")
                    f_params: list[str] = []
                    f_param_defaults: list[list[tuple[str, str]]] = []
                    for part in param_parts:
                        p_idx = 0
                        while p_idx < len(part) and part[p_idx][0] == "IDENT" and part[p_idx][1] in _XS_QUALIFIER_KEYWORDS:
                            p_idx += 1
                        if (
                            p_idx + 1 < len(part)
                            and part[p_idx][0] == "IDENT"
                            and part[p_idx][1] in _XS_TYPE_KEYWORDS
                            and part[p_idx + 1][0] == "IDENT"
                        ):
                            pname = part[p_idx + 1][1]
                            if pname in f_params:
                                unsupported.append(f"xs_duplicate_param:{fname}:{pname}")
                            f_params.append(pname)
                            if p_idx + 2 < len(part) and part[p_idx + 2] == ("OP", "="):
                                f_param_defaults.append(part[p_idx + 3:])
                        elif part:
                            unsupported.append(f"xs_unsupported_param:{fname}")
                    body_ast = _parse_stmts(tokens[close_p + 2:close_b])
                    func_defs.append((fname, f_params, f_param_defaults, body_ast))
                    i = close_b + 1
        if not is_func_def:
            node, next_i = _parse_stmt_at(tokens, i)
            if node[0] != "empty":
                top_stmts.append(node)
            i = next_i if next_i > i else i + 1

    # Abstract state across the whole program
    global_vals: dict[str, set[int] | None] = {}
    global_consts: set[str] = set()
    static_locals: dict[tuple[str, str], set[int] | None] = {}
    seen_top_decls: set[str] = set()

    def _copy_state(st: _XsFuncState) -> _XsFuncState:
        return _XsFuncState(
            locals={k: (None if v is None else set(v)) for k, v in st.locals.items()},
            statics=set(st.statics),
            consts=set(st.consts),
            lexical_decls=[set(s) for s in st.lexical_decls],
            escaped_locals=set(st.escaped_locals),
            ambiguous_locals=set(st.ambiguous_locals),
        )

    def _build_env(
        func_name: str | None,
        st: _XsFuncState,
    ) -> dict[str, set[int] | None]:
        env: dict[str, set[int] | None] = {
            k: (None if v is None else set(v)) for k, v in global_vals.items()
        }
        for k, v in st.locals.items():
            if func_name is not None and k in st.statics:
                sv = static_locals.get((func_name, k))
                env[k] = None if sv is None else set(sv)
            else:
                env[k] = None if v is None else set(v)
        return env

    def _expr_var_refs(expr_tokens: Sequence[tuple[str, str]]) -> list[str]:
        refs: list[str] = []
        m = len(expr_tokens)
        for k in range(m):
            tk, tv = expr_tokens[k]
            if (
                tk == "IDENT"
                and tv not in _XS_CONTROL_KEYWORDS
                and tv not in _XS_TYPE_KEYWORDS
                and tv not in _XS_QUALIFIER_KEYWORDS
                and not (k + 1 < m and expr_tokens[k + 1] == ("PUNCT", "("))
            ):
                refs.append(tv)
        return refs

    def _audit_expr_scope_refs(
        expr_tokens: Sequence[tuple[str, str]],
        st: _XsFuncState,
        *,
        collect_calls: bool,
    ) -> bool:
        """Check variable references for escaped-block or scope-ambiguous bindings."""
        tainted = False
        for ref in _expr_var_refs(expr_tokens):
            if ref in st.escaped_locals:
                tainted = True
                if collect_calls:
                    unsupported.append(f"xs_scope_ambiguity:escaped_block_local:{ref}")
            if ref in st.ambiguous_locals:
                tainted = True
        return tainted

    def _merge_branch_states(
        a: _XsFuncState,
        b: _XsFuncState,
        target: _XsFuncState,
    ) -> None:
        all_keys = set(a.locals.keys()) | set(b.locals.keys())
        new_locals: dict[str, set[int] | None] = {}
        new_escaped = set(a.escaped_locals) | set(b.escaped_locals)
        new_ambiguous = set(a.ambiguous_locals) | set(b.ambiguous_locals)
        for k in all_keys:
            in_a = k in a.locals
            in_b = k in b.locals
            if in_a and in_b:
                new_locals[k] = _join_xs_vals(a.locals[k], b.locals[k])
            else:
                present = a.locals[k] if in_a else b.locals[k]
                if k in global_vals:
                    new_locals[k] = _join_xs_vals(present, global_vals[k])
                else:
                    new_locals[k] = None if present is None else set(present)
                new_escaped.add(k)
                new_ambiguous.add(k)
        target.locals = new_locals
        target.statics = set(a.statics) | set(b.statics)
        target.consts = set(a.consts) | set(b.consts)
        target.escaped_locals = new_escaped
        target.ambiguous_locals = new_ambiguous

    def _weak_update_global(name: str, new_vals: set[int] | None, *, allow_create: bool) -> bool:
        if name not in global_vals:
            if allow_create:
                global_vals[name] = None if new_vals is None else set(new_vals)
            else:
                # Undeclared global mutated inside a function -> conservatively unknown
                global_vals[name] = None
            return True
        old_vals = global_vals[name]
        merged = _join_xs_vals(old_vals, new_vals)
        if merged != old_vals:
            global_vals[name] = merged
            return True
        return False

    def _weak_update_static(func_name: str, name: str, new_vals: set[int] | None) -> bool:
        key = (func_name, name)
        if key not in static_locals:
            static_locals[key] = None if new_vals is None else set(new_vals)
            return True
        old_vals = static_locals[key]
        merged = _join_xs_vals(old_vals, new_vals)
        if merged != old_vals:
            static_locals[key] = merged
            return True
        return False

    def _assign_var(
        name: str,
        op: str,
        rhs_tokens: Sequence[tuple[str, str]] | None,
        *,
        func_name: str | None,
        st: _XsFuncState,
        weak_local: bool,
        top_level: bool,
        collect_calls: bool = False,
        freeze_globals: bool = False,
    ) -> bool:
        env = _build_env(func_name, st)
        cur_val = env.get(name)
        rhs_ambig = _audit_expr_scope_refs(rhs_tokens or (), st, collect_calls=collect_calls)
        if op == "=":
            new_vals = _eval_xs_int_expr(rhs_tokens or (), env)
        elif op in ("+=", "-=", "*="):
            rhs_vals = _eval_xs_int_expr(rhs_tokens or (), env)
            new_vals = _combine_xs_vals(cur_val, rhs_vals, op[0])
        elif op in ("++", "--"):
            delta = 1 if op == "++" else -1
            new_vals = None if cur_val is None else {v + delta for v in cur_val}
        else:
            new_vals = None

        # Flat function-local resolution first (matching sim/per/xs_host.py)
        if name in st.locals:
            if collect_calls:
                if name in st.escaped_locals:
                    unsupported.append(f"xs_scope_ambiguity:escaped_block_local:{name}")
                if name in st.consts:
                    unsupported.append(f"xs_const_reassignment:{name}")
            if rhs_ambig:
                st.ambiguous_locals.add(name)
            changed = False
            if func_name is not None and name in st.statics:
                if not freeze_globals:
                    changed = _weak_update_static(func_name, name, new_vals) or changed
            else:
                if weak_local or name in st.consts:
                    st.locals[name] = _join_xs_vals(st.locals[name], new_vals)
                else:
                    st.locals[name] = None if new_vals is None else set(new_vals)
            # If assigning outside a nested block that shadowed a global, also weak-update the
            # global conservatively (sound under lexical block scoping too).
            if name in st.escaped_locals and name in global_vals and not freeze_globals:
                changed = _weak_update_global(name, new_vals, allow_create=False) or changed
            return changed

        # Global variable: ALWAYS weak-update during fixpoint; frozen during final audit pass
        if collect_calls and name in global_consts:
            unsupported.append(f"xs_const_reassignment:{name}")
        if freeze_globals:
            return False
        return _weak_update_global(name, new_vals, allow_create=top_level)

    def _scan_expr_side_effects(
        expr_tokens: Sequence[tuple[str, str]],
        *,
        func_name: str | None,
        st: _XsFuncState,
        top_level: bool,
        collect_calls: bool = False,
        freeze_globals: bool = False,
    ) -> bool:
        """Conservatively widen any variable mutated inline inside an expression."""
        changed = False
        assign_ops = frozenset(("=", "+=", "-=", "*=", "/=", "%=", "++", "--"))
        m = len(expr_tokens)
        for k in range(m):
            tok = expr_tokens[k]
            if tok[0] != "IDENT":
                continue
            vname = tok[1]
            has_mut = (
                (k + 1 < m and expr_tokens[k + 1][0] == "OP" and expr_tokens[k + 1][1] in assign_ops)
                or (k > 0 and expr_tokens[k - 1][0] == "OP" and expr_tokens[k - 1][1] in ("++", "--"))
            )
            if has_mut:
                changed = _assign_var(
                    vname,
                    "=",
                    None,
                    func_name=func_name,
                    st=st,
                    weak_local=True,
                    top_level=top_level,
                    collect_calls=collect_calls,
                    freeze_globals=freeze_globals,
                ) or changed
        return changed

    def _inspect_calls_in_slice(
        slice_tokens: Sequence[tuple[str, str]],
        env: dict[str, set[int] | None],
        st: _XsFuncState,
    ) -> None:
        j = 0
        m = len(slice_tokens)
        while j < m:
            tok = slice_tokens[j]
            if (
                tok[0] == "IDENT"
                and tok[1] not in _XS_CONTROL_KEYWORDS
                and tok[1] not in _XS_TYPE_KEYWORDS
                and tok[1] not in _XS_QUALIFIER_KEYWORDS
                and j + 1 < m
                and slice_tokens[j + 1] == ("PUNCT", "(")
            ):
                close_rel = _find_matching_in(slice_tokens, j + 1, "(", ")")
                if close_rel == -1:
                    unsupported.append(f"xs_unclosed_call:{tok[1]}")
                    break
                fname = tok[1]
                arg_tokens = slice_tokens[j + 2:close_rel]
                args = _split_top_level(arg_tokens, ",")
                # Inspect nested calls inside arguments first
                _inspect_calls_in_slice(arg_tokens, env, st)

                if fname in ("xsGetGoal", "xsSetGoal"):
                    expected_arity = 1 if fname == "xsGetGoal" else 2
                    if len(args) != expected_arity:
                        unsupported.append(f"xs_arity_mismatch:{fname}")
                    else:
                        gvals = _eval_xs_int_expr(args[0], env)
                        expr_repr = "".join(t[1] for t in args[0])
                        arg0_refs = _expr_var_refs(args[0])
                        if any(r in st.escaped_locals or r in st.ambiguous_locals for r in arg0_refs):
                            uncertain_goals.append(f"xs_ambiguous_scope_goal:{fname}:{expr_repr}")
                        if gvals is None or not gvals:
                            uncertain_goals.append(f"xs_unresolved_goal:{fname}:{expr_repr}")
                        else:
                            positive_vals = {v for v in gvals if v > 0}
                            if fname == "xsGetGoal":
                                read_goals.update(positive_vals)
                            else:
                                written_goals.update(positive_vals)
                            if any(v <= 0 for v in gvals):
                                uncertain_goals.append(f"xs_unresolved_goal:{fname}:{expr_repr}")
                            elif len(gvals) > 1:
                                uncertain_goals.append(f"xs_non_unique_goal:{fname}:{expr_repr}")
                elif fname in _READONLY_XS_BUILTINS:
                    if len(args) != _READONLY_XS_BUILTINS[fname]:
                        unsupported.append(f"xs_arity_mismatch:{fname}")
                elif fname in defined_funcs:
                    pass
                elif fname in MUTATING_XS_FUNCTIONS:
                    mutating_ops.add(fname)
                else:
                    unknown_ops.add(fname)
                j = close_rel + 1
                continue
            j += 1

    def _exec_in_nested_scope(
        body_nodes: Sequence[tuple[Any, ...]],
        *,
        func_name: str | None,
        st: _XsFuncState,
        weak_local: bool,
        top_level: bool,
        collect_calls: bool,
        freeze_globals: bool,
        avail_reenter: set[str] | None = None,
        reenter_baseline: frozenset[str] = frozenset(),
    ) -> bool:
        pre_locals = {k: (None if v is None else set(v)) for k, v in st.locals.items()}
        pre_statics = set(st.statics)
        pre_in_lex = {k for frame in st.lexical_decls for k in frame}
        st.lexical_decls.append(set())
        changed = False
        try:
            for sub in body_nodes:
                changed = _exec_stmt(
                    sub, func_name=func_name, st=st, weak_local=weak_local,
                    top_level=top_level, collect_calls=collect_calls,
                    freeze_globals=freeze_globals,
                    avail_reenter=avail_reenter,
                    reenter_baseline=reenter_baseline,
                ) or changed
        finally:
            popped = st.lexical_decls.pop()
            for vname in popped:
                if vname in pre_locals:
                    # Redeclared a local that existed prior to this nested block:
                    # public simulator (flat) retains inner value while lexical scoping would
                    # retain pre_locals[vname]. Join BOTH so static analysis covers BOTH!
                    if vname not in reenter_baseline or vname in pre_in_lex:
                        st.locals[vname] = _join_xs_vals(pre_locals[vname], st.locals.get(vname))
                        st.ambiguous_locals.add(vname)
                    if vname in pre_statics:
                        st.statics.add(vname)
                    if vname not in pre_in_lex:
                        st.escaped_locals.add(vname)
                elif vname in global_vals:
                    # Nested-block declaration shadowed a global: public simulator retains the
                    # local binding after block exit while lexical scoping reverts to global.
                    st.locals[vname] = _join_xs_vals(global_vals[vname], st.locals.get(vname))
                    st.escaped_locals.add(vname)
                    st.ambiguous_locals.add(vname)
                else:
                    # Fresh nested-block local: persists in flat local dict in public simulator
                    # but leaves lexical scope -> flag only if accessed/redeclared outside block.
                    st.escaped_locals.add(vname)
        return changed

    def _exec_stmt(
        node: tuple[Any, ...],
        *,
        func_name: str | None,
        st: _XsFuncState,
        weak_local: bool,
        top_level: bool,
        collect_calls: bool,
        freeze_globals: bool = False,
        avail_reenter: set[str] | None = None,
        reenter_baseline: frozenset[str] = frozenset(),
    ) -> bool:
        """Abstractly execute one statement; returns True if global/static state grew."""
        kind = node[0]
        changed = False
        eff_freeze = freeze_globals or collect_calls

        if kind == "empty":
            return False

        if kind == "label":
            expr_toks = node[1]
            _audit_expr_scope_refs(expr_toks, st, collect_calls=collect_calls)
            changed = _scan_expr_side_effects(
                expr_toks, func_name=func_name, st=st, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            ) or changed
            if collect_calls:
                _inspect_calls_in_slice(expr_toks, _build_env(func_name, st), st)
            return changed

        if kind == "block":
            return _exec_in_nested_scope(
                node[1], func_name=func_name, st=st, weak_local=weak_local,
                top_level=top_level, collect_calls=collect_calls,
                freeze_globals=eff_freeze,
                avail_reenter=avail_reenter,
                reenter_baseline=reenter_baseline,
            )

        if kind == "decl":
            _, is_static, is_const, _vtype, decls = node
            for vname, init_toks, err_toks in decls:
                init_ambig = False
                if init_toks is not None:
                    init_ambig = _audit_expr_scope_refs(init_toks, st, collect_calls=collect_calls)
                    changed = _scan_expr_side_effects(
                        init_toks, func_name=func_name, st=st, top_level=top_level,
                        collect_calls=collect_calls, freeze_globals=eff_freeze,
                    ) or changed
                    env = _build_env(func_name, st)
                    if collect_calls:
                        _inspect_calls_in_slice(init_toks, env, st)
                    init_vals = _eval_xs_int_expr(init_toks, env)
                else:
                    if is_const and collect_calls:
                        unsupported.append(f"xs_const_without_initializer:{vname}")
                    if err_toks is not None:
                        _audit_expr_scope_refs(err_toks, st, collect_calls=collect_calls)
                        changed = _scan_expr_side_effects(
                            err_toks, func_name=func_name, st=st, top_level=top_level,
                            collect_calls=collect_calls, freeze_globals=eff_freeze,
                        ) or changed
                        if collect_calls:
                            _inspect_calls_in_slice(err_toks, _build_env(func_name, st), st)
                    init_vals = None

                if top_level and not st.lexical_decls:
                    if is_const:
                        global_consts.add(vname)
                    if collect_calls:
                        if vname in seen_top_decls:
                            unsupported.append(f"xs_scope_ambiguity:duplicate_global:{vname}")
                        seen_top_decls.add(vname)
                    if not eff_freeze:
                        changed = _weak_update_global(vname, init_vals, allow_create=True) or changed
                    continue

                nested = (len(st.lexical_decls) > 1) if func_name is not None else (len(st.lexical_decls) >= 1)
                already_in_lex = any(vname in frame for frame in st.lexical_decls)
                reentered_loop_local = (
                    avail_reenter is not None
                    and vname in avail_reenter
                    and not already_in_lex
                )
                if reentered_loop_local:
                    assert avail_reenter is not None
                    avail_reenter.remove(vname)

                if vname in st.locals and not reentered_loop_local:
                    if collect_calls:
                        unsupported.append(f"xs_scope_ambiguity:redeclared_local:{vname}")
                    st.ambiguous_locals.add(vname)
                    st.escaped_locals.discard(vname)
                    if func_name is not None and is_static:
                        st.statics.add(vname)
                        st.locals[vname] = None if init_vals is None else set(init_vals)
                        if not eff_freeze:
                            changed = _weak_update_static(func_name, vname, init_vals) or changed
                    else:
                        if func_name is not None and vname in st.statics:
                            prev_sv = static_locals.get((func_name, vname))
                            st.statics.discard(vname)
                            st.locals[vname] = (
                                _join_xs_vals(prev_sv, init_vals)
                                if weak_local
                                else (None if init_vals is None else set(init_vals))
                            )
                        elif weak_local:
                            st.locals[vname] = _join_xs_vals(st.locals[vname], init_vals)
                        else:
                            st.locals[vname] = None if init_vals is None else set(init_vals)
                    if is_const:
                        st.consts.add(vname)
                elif nested and vname in global_vals and not reentered_loop_local:
                    if collect_calls:
                        unsupported.append(f"xs_scope_ambiguity:nested_shadows_global:{vname}")
                    st.ambiguous_locals.add(vname)
                    st.escaped_locals.discard(vname)
                    if func_name is not None and is_static:
                        st.statics.add(vname)
                        st.locals[vname] = None if init_vals is None else set(init_vals)
                        if not eff_freeze:
                            changed = _weak_update_static(func_name, vname, init_vals) or changed
                    else:
                        st.locals[vname] = None if init_vals is None else set(init_vals)
                    if is_const:
                        st.consts.add(vname)
                else:
                    st.escaped_locals.discard(vname)
                    if func_name is not None and is_static:
                        st.statics.add(vname)
                        st.locals[vname] = None
                        if not eff_freeze:
                            changed = _weak_update_static(func_name, vname, init_vals) or changed
                    else:
                        if weak_local and vname in st.locals:
                            st.locals[vname] = _join_xs_vals(st.locals[vname], init_vals)
                        else:
                            st.locals[vname] = None if init_vals is None else set(init_vals)
                    if is_const:
                        st.consts.add(vname)

                if init_ambig:
                    st.ambiguous_locals.add(vname)
                st.lexical_decls[-1].add(vname)
            return changed

        if kind == "assign":
            _, vname, op, rhs_toks = node
            changed = _scan_expr_side_effects(
                rhs_toks, func_name=func_name, st=st, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            ) or changed
            if collect_calls:
                _inspect_calls_in_slice(rhs_toks, _build_env(func_name, st), st)
            changed = _assign_var(
                vname, op, rhs_toks, func_name=func_name, st=st,
                weak_local=weak_local, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            ) or changed
            return changed

        if kind == "incdec":
            _, vname, op = node
            return _assign_var(
                vname, op, None, func_name=func_name, st=st,
                weak_local=weak_local, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            )

        if kind == "return":
            expr_toks = node[1]
            _audit_expr_scope_refs(expr_toks, st, collect_calls=collect_calls)
            changed = _scan_expr_side_effects(
                expr_toks, func_name=func_name, st=st, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            ) or changed
            if collect_calls:
                _inspect_calls_in_slice(expr_toks, _build_env(func_name, st), st)
            return changed

        if kind == "jump":
            return False

        if kind == "call":
            expr_toks = node[1]
            _audit_expr_scope_refs(expr_toks, st, collect_calls=collect_calls)
            changed = _scan_expr_side_effects(
                expr_toks, func_name=func_name, st=st, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            ) or changed
            if collect_calls:
                _inspect_calls_in_slice(expr_toks, _build_env(func_name, st), st)
            return changed

        if kind == "unsupported":
            _, label, raw_toks = node
            if collect_calls:
                unsupported.append(f"xs_unsupported_statement:{label}")
            _audit_expr_scope_refs(raw_toks, st, collect_calls=collect_calls)
            changed = _scan_expr_side_effects(
                raw_toks, func_name=func_name, st=st, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            ) or changed
            if collect_calls:
                _inspect_calls_in_slice(raw_toks, _build_env(func_name, st), st)
            return changed

        if kind == "if":
            _, cond_toks, then_stmt, else_stmt = node
            _audit_expr_scope_refs(cond_toks, st, collect_calls=collect_calls)
            changed = _scan_expr_side_effects(
                cond_toks, func_name=func_name, st=st, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            ) or changed
            if collect_calls:
                _inspect_calls_in_slice(cond_toks, _build_env(func_name, st), st)
            before = _copy_state(st)
            then_st = _copy_state(before)
            then_reenter = set(avail_reenter) if avail_reenter is not None else None
            changed = _exec_in_nested_scope(
                (then_stmt,), func_name=func_name, st=then_st, weak_local=weak_local,
                top_level=top_level, collect_calls=collect_calls,
                freeze_globals=eff_freeze,
                avail_reenter=then_reenter,
                reenter_baseline=reenter_baseline,
            ) or changed
            else_st = _copy_state(before)
            else_reenter = set(avail_reenter) if avail_reenter is not None else None
            if else_stmt is not None:
                changed = _exec_in_nested_scope(
                    (else_stmt,), func_name=func_name, st=else_st, weak_local=weak_local,
                    top_level=top_level, collect_calls=collect_calls,
                    freeze_globals=eff_freeze,
                    avail_reenter=else_reenter,
                    reenter_baseline=reenter_baseline,
                ) or changed
            if avail_reenter is not None and then_reenter is not None and else_reenter is not None:
                avail_reenter.intersection_update(then_reenter & else_reenter)
            _merge_branch_states(then_st, else_st, st)
            return changed

        if kind == "switch":
            _, cond_toks, body_stmt = node
            _audit_expr_scope_refs(cond_toks, st, collect_calls=collect_calls)
            changed = _scan_expr_side_effects(
                cond_toks, func_name=func_name, st=st, top_level=top_level,
                collect_calls=collect_calls, freeze_globals=eff_freeze,
            ) or changed
            if collect_calls:
                _inspect_calls_in_slice(cond_toks, _build_env(func_name, st), st)
            before = _copy_state(st)
            body_st = _copy_state(before)
            changed = _exec_in_nested_scope(
                (body_stmt,), func_name=func_name, st=body_st, weak_local=True,
                top_level=top_level, collect_calls=collect_calls,
                freeze_globals=eff_freeze,
                avail_reenter=avail_reenter,
                reenter_baseline=reenter_baseline,
            ) or changed
            _merge_branch_states(before, body_st, st)
            return changed

        if kind in ("while", "do_while", "for"):
            pre_for_locals: dict[str, set[int] | None] | None = None
            pre_for_statics: set[str] = set()
            pre_for_in_lex: set[str] = set()
            pushed_for = False
            if kind == "for":
                _, init_toks, cond_toks, step_toks, body_stmt = node
                pre_for_locals = {k: (None if v is None else set(v)) for k, v in st.locals.items()}
                pre_for_statics = set(st.statics)
                pre_for_in_lex = {k for frame in st.lexical_decls for k in frame}
                st.lexical_decls.append(set())
                pushed_for = True
                if init_toks:
                    init_node = _classify_simple_stmt(init_toks)
                    changed = _exec_stmt(
                        init_node, func_name=func_name, st=st, weak_local=weak_local,
                        top_level=top_level, collect_calls=collect_calls,
                        freeze_globals=eff_freeze,
                        avail_reenter=avail_reenter,
                        reenter_baseline=reenter_baseline,
                    ) or changed
                step_node = _classify_simple_stmt(step_toks) if step_toks else ("empty",)
            elif kind == "while":
                _, cond_toks, body_stmt = node
                step_node = ("empty",)
            else:
                _, body_stmt, cond_toks = node
                step_node = ("empty",)

            try:
                pre_loop_locals = set(st.locals.keys())
                loop_reenter_pool: set[str] = set()
                max_loop_iters = max(40, 35 * (len(st.locals) + 2))
                for _iter in range(max_loop_iters):
                    before_loop = _copy_state(st)
                    iter_st = _copy_state(before_loop)
                    iter_reenter = set(loop_reenter_pool)
                    iter_baseline = frozenset(loop_reenter_pool)
                    g_changed = _scan_expr_side_effects(
                        cond_toks, func_name=func_name, st=iter_st, top_level=top_level,
                        collect_calls=False, freeze_globals=eff_freeze,
                    )
                    g_changed = _exec_in_nested_scope(
                        (body_stmt,), func_name=func_name, st=iter_st, weak_local=True,
                        top_level=top_level, collect_calls=False,
                        freeze_globals=eff_freeze,
                        avail_reenter=iter_reenter,
                        reenter_baseline=iter_baseline,
                    ) or g_changed
                    if step_node[0] != "empty":
                        g_changed = _exec_stmt(
                            step_node, func_name=func_name, st=iter_st, weak_local=True,
                            top_level=top_level, collect_calls=False,
                            freeze_globals=eff_freeze,
                        ) or g_changed
                    # Fresh loop-body-only locals may re-execute on subsequent iterations
                    # without being flagged as outer-local redeclarations.
                    for k in iter_st.locals:
                        if k not in pre_loop_locals and k not in global_vals:
                            loop_reenter_pool.add(k)
                    _merge_branch_states(before_loop, iter_st, st)
                    local_changed = (
                        st.locals != before_loop.locals
                        or st.statics != before_loop.statics
                        or st.consts != before_loop.consts
                        or st.escaped_locals != before_loop.escaped_locals
                        or st.ambiguous_locals != before_loop.ambiguous_locals
                    )
                    changed = changed or g_changed
                    if not local_changed and not g_changed:
                        break
                else:
                    # Conservative widening if loop did not converge within bound
                    for k in list(st.locals.keys()):
                        st.locals[k] = None

                if collect_calls:
                    _audit_expr_scope_refs(cond_toks, st, collect_calls=True)
                    _inspect_calls_in_slice(cond_toks, _build_env(func_name, st), st)
                    audit_st = _copy_state(st)
                    audit_reenter = set(loop_reenter_pool)
                    audit_baseline = frozenset(loop_reenter_pool)
                    _exec_in_nested_scope(
                        (body_stmt,), func_name=func_name, st=audit_st, weak_local=True,
                        top_level=top_level, collect_calls=True,
                        freeze_globals=True,
                        avail_reenter=audit_reenter,
                        reenter_baseline=audit_baseline,
                    )
                    if step_node[0] != "empty":
                        _exec_stmt(
                            step_node, func_name=func_name, st=audit_st, weak_local=True,
                            top_level=top_level, collect_calls=True,
                            freeze_globals=True,
                        )
            finally:
                if pushed_for:
                    assert pre_for_locals is not None
                    popped_for = st.lexical_decls.pop()
                    for vname in popped_for:
                        if vname in pre_for_locals:
                            if vname not in reenter_baseline or vname in pre_for_in_lex:
                                st.locals[vname] = _join_xs_vals(pre_for_locals[vname], st.locals.get(vname))
                                st.ambiguous_locals.add(vname)
                            if vname in pre_for_statics:
                                st.statics.add(vname)
                            if vname not in pre_for_in_lex:
                                st.escaped_locals.add(vname)
                        elif vname in global_vals:
                            st.locals[vname] = _join_xs_vals(global_vals[vname], st.locals.get(vname))
                            st.escaped_locals.add(vname)
                            st.ambiguous_locals.add(vname)
                        else:
                            st.escaped_locals.add(vname)
            return changed

        return changed

    # Phase 2: Order-independent whole-program fixpoint for globals and persistent static locals
    # Step 2a: Seed initial global bindings from top-level declarations/statements
    top_state_seed = _XsFuncState(
        locals={}, statics=set(), consts=set(), lexical_decls=[],
        escaped_locals=set(), ambiguous_locals=set(),
    )
    for stmt in top_stmts:
        _exec_stmt(
            stmt, func_name=None, st=top_state_seed,
            weak_local=False, top_level=True, collect_calls=False,
        )
    # Step 2b: Iterate all function bodies to fixpoint regardless of textual definition order
    max_fp_iters = max(40, 35 * (len(global_vals) + len(func_defs) + 1))
    for _fp in range(max_fp_iters):
        fp_changed = False
        for fname, f_params, f_param_defaults, body_ast in func_defs:
            f_state = _XsFuncState(
                locals={p: None for p in f_params},
                statics=set(),
                consts=set(),
                lexical_decls=[set(f_params)],
                escaped_locals=set(),
                ambiguous_locals=set(),
            )
            for def_toks in f_param_defaults:
                fp_changed = _scan_expr_side_effects(
                    def_toks, func_name=fname, st=f_state, top_level=False,
                ) or fp_changed
            for stmt in body_ast:
                fp_changed = _exec_stmt(
                    stmt, func_name=fname, st=f_state,
                    weak_local=False, top_level=False, collect_calls=False,
                ) or fp_changed
        if not fp_changed:
            break
    else:
        for k in list(global_vals.keys()):
            global_vals[k] = None
        for k in list(static_locals.keys()):
            static_locals[k] = None

    # Phase 3: Audit all calls & Goal accesses using the converged whole-program abstract state
    top_state_audit = _XsFuncState(
        locals={}, statics=set(), consts=set(), lexical_decls=[],
        escaped_locals=set(), ambiguous_locals=set(),
    )
    for stmt in top_stmts:
        _exec_stmt(
            stmt, func_name=None, st=top_state_audit,
            weak_local=False, top_level=True, collect_calls=True,
        )
    for fname, f_params, f_param_defaults, body_ast in func_defs:
        f_state = _XsFuncState(
            locals={p: None for p in f_params},
            statics=set(),
            consts=set(),
            lexical_decls=[set(f_params)],
            escaped_locals=set(),
            ambiguous_locals=set(),
        )
        env0 = _build_env(fname, f_state)
        for def_toks in f_param_defaults:
            _audit_expr_scope_refs(def_toks, f_state, collect_calls=True)
            _inspect_calls_in_slice(def_toks, env0, f_state)
        for stmt in body_ast:
            _exec_stmt(
                stmt, func_name=fname, st=f_state,
                weak_local=False, top_level=False, collect_calls=True,
            )

    return {
        "defined_funcs": defined_funcs,
        "mutating_ops": mutating_ops,
        "unknown_ops": unknown_ops,
        "unsupported_syntax": unsupported,
        "uncertain_goal_refs": uncertain_goals,
        "read_goals": read_goals,
        "written_goals": written_goals,
    }


def inspect_readonly_per_xs_fragment(
    per_text: str,
    xs_text: str = "",
    *,
    base_rule_count: int = 0,
    occupied_goal_ranges: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Read-only static audit contract for a candidate shadow PER/XS fragment.

    Never executes PER/XS and never writes or patches any package. Uses proper single-pass
    PER and XS lexers (respecting quotes before comments, nested forms, constant/variable
    aliases, multi-goal output spans, and strict allowlists):
    - Rejects any mutating action, unknown op, unsupported syntax, or indirect/unresolved
      Goal reference (fail-closed).
    - Checks rule-count headroom against the 10,000 PER rule ceiling.
    - Detects Goal bank collisions across both PER and XS reads/writes.
    - Explicitly declares that live execution receipt readback remains unverified.
    """
    _require(isinstance(per_text, str), "per_text must be str")
    _require(isinstance(xs_text, str), "xs_text must be str")
    _require(_is_int(base_rule_count) and 0 <= base_rule_count <= PER_RULE_LIMIT,
             "invalid base_rule_count")
    ranges = OCCUPIED_GOAL_RANGES if occupied_goal_ranges is None else occupied_goal_ranges

    per_info = _analyze_per_fragment(per_text) if per_text.strip() else {
        "fragment_rules": 0,
        "mutating_ops": set(),
        "unknown_ops": set(),
        "unsupported_syntax": [],
        "uncertain_goal_refs": [],
        "read_goals": set(),
        "written_goals": set(),
        "xs_callbacks": [],
    }
    xs_info = _analyze_xs_fragment(xs_text) if xs_text.strip() else {
        "defined_funcs": set(),
        "mutating_ops": set(),
        "unknown_ops": set(),
        "unsupported_syntax": [],
        "uncertain_goal_refs": [],
        "read_goals": set(),
        "written_goals": set(),
    }

    unknown_ops_set = set(per_info["unknown_ops"]) | set(xs_info["unknown_ops"])
    for cb in per_info["xs_callbacks"]:
        if cb not in xs_info["defined_funcs"]:
            unknown_ops_set.add(f"xs-script-call:{cb}")

    fragment_rules = per_info["fragment_rules"]
    mutating_ops = sorted(per_info["mutating_ops"] | xs_info["mutating_ops"])
    unknown_ops = sorted(unknown_ops_set)
    unsupported_syntax = sorted(set(per_info["unsupported_syntax"] + xs_info["unsupported_syntax"]))
    uncertain_goal_refs = sorted(set(per_info["uncertain_goal_refs"] + xs_info["uncertain_goal_refs"]))

    read_goals = sorted(per_info["read_goals"] | xs_info["read_goals"])
    written_goals = sorted(per_info["written_goals"] | xs_info["written_goals"])
    referenced_goals = sorted(set(read_goals) | set(written_goals))

    collisions: list[dict[str, Any]] = []
    for g in referenced_goals:
        for bank_name, (lo, hi) in sorted(ranges.items()):
            if lo <= g <= hi:
                collisions.append({"goal": g, "bank": bank_name, "range": [lo, hi]})

    total_rules = base_rule_count + fragment_rules
    within_rule_budget = total_rules <= PER_RULE_LIMIT
    is_read_only = (
        len(mutating_ops) == 0
        and len(unknown_ops) == 0
        and len(unsupported_syntax) == 0
    )
    passes_readonly_contract = (
        is_read_only
        and within_rule_budget
        and not collisions
        and not uncertain_goal_refs
    )

    return {
        "schema": ADAPTER_SCHEMA_VERSION,
        "live_verified": False,
        "executed": False,
        "base_rule_count": base_rule_count,
        "fragment_rules": fragment_rules,
        "total_rules": total_rules,
        "rule_headroom": PER_RULE_LIMIT - total_rules,
        "within_rule_budget": within_rule_budget,
        "is_read_only": is_read_only,
        "mutating_ops": mutating_ops,
        "unknown_ops": unknown_ops,
        "unsupported_syntax": unsupported_syntax,
        "uncertain_goal_refs": uncertain_goal_refs,
        "read_goals": read_goals,
        "written_goals": written_goals,
        "referenced_goals": referenced_goals,
        "goal_collisions": collisions,
        "passes_readonly_contract": passes_readonly_contract,
        "has_real_execution_receipt_channel": False,
        "xs_scope_semantics": {
            "public_simulator": "function_flat_local_shared_across_blocks (AOE2_sim sim/per/xs_host.py); tools/xs_eval.py rejects inner local redeclaration",
            "static_audit_policy": "models function-flat local sharing and conservatively rejects inner redeclaration, nested global shadowing, and block-escaped local references",
            "live_game_aoe2de": "unverified (live_verified=False; does not claim live AoE2 DE XS safety)",
        },
        "real_host_gaps": list(build_host_capability_report("live_aoe2de_per_xs_unverified").missing_channels),
    }


@dataclass(frozen=True, slots=True)
class RawOwnUnitSample:
    """Raw seat-local host sample for one owned unit, with explicit source & unknown fields."""
    unit_id: int
    kind: str
    pos: tuple[float, float]
    hp: float
    max_hp: float
    finished: bool = True
    inside: bool = False
    is_producer: bool = False
    order_verb: str | None = "idle"
    order_target: int | None = 0
    order_point: tuple[float, float] | None = None
    order_item: str | None = ""
    queue: tuple[str, ...] | None = ()
    group_slot: int | None = None
    under_attack_flag: bool | None = None
    path_blocked_flag: bool | None = None
    progress_percent: int | None = None
    source: ObservationSource = ObservationSource.DIRECT_HOST_READBACK
    unknown_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(_is_int(self.unit_id) and self.unit_id >= 0, "invalid unit_id")
        _require(isinstance(self.kind, str) and bool(self.kind.strip()), "invalid unit kind")
        object.__setattr__(self, "pos", _norm_point(self.pos))
        _require(_is_number(self.hp) and _is_number(self.max_hp) and self.max_hp > 0, "invalid hp")
        object.__setattr__(self, "hp", float(self.hp))
        object.__setattr__(self, "max_hp", float(self.max_hp))
        _require(
            isinstance(self.finished, bool)
            and isinstance(self.inside, bool)
            and isinstance(self.is_producer, bool),
            "flags must be bool",
        )
        unknown = set(self.unknown_fields)
        if self.order_verb is None:
            unknown.add("order_verb")
        else:
            _require(isinstance(self.order_verb, str) and bool(self.order_verb.strip()),
                     "invalid order_verb")
        if self.order_target is None:
            unknown.add("order_target")
        else:
            _require(_is_int(self.order_target), "invalid order_target")
        object.__setattr__(self, "order_point", _norm_point(self.order_point))
        if self.order_item is None:
            unknown.add("order_item")
        else:
            _require(isinstance(self.order_item, str), "invalid order_item")
        if self.queue is None:
            unknown.add("queue")
        else:
            q = tuple(self.queue)
            _require(all(isinstance(item, str) for item in q), "queue items must be str")
            object.__setattr__(self, "queue", q)
        if self.group_slot is not None:
            _require(
                _is_int(self.group_slot)
                and PER_GROUP_SLOT_MIN <= self.group_slot <= PER_GROUP_SLOT_MAX,
                f"group_slot must be int in [{PER_GROUP_SLOT_MIN}, {PER_GROUP_SLOT_MAX}]",
            )
        if self.under_attack_flag is not None:
            _require(isinstance(self.under_attack_flag, bool), "under_attack_flag must be bool or None")
        if self.path_blocked_flag is not None:
            _require(isinstance(self.path_blocked_flag, bool), "path_blocked_flag must be bool or None")
        if self.progress_percent is not None:
            _require(_is_int(self.progress_percent) and 0 <= self.progress_percent <= 100,
                     "progress_percent must be int in [0, 100]")
        _require(isinstance(self.source, ObservationSource), "invalid source")
        object.__setattr__(self, "unknown_fields", _norm_str_tuple(tuple(unknown)))

    def to_observed_own_unit(self) -> ObservedOwnUnit:
        return ObservedOwnUnit(
            unit_id=self.unit_id,
            kind=self.kind,
            pos=self.pos,
            hp=self.hp,
            max_hp=self.max_hp,
            finished=self.finished,
            inside=self.inside,
            is_producer=self.is_producer,
            order_verb=self.order_verb if self.order_verb is not None else "unknown",
            order_target=self.order_target if self.order_target is not None else 0,
            order_point=self.order_point,
            order_item=self.order_item if self.order_item is not None else "",
            queue=self.queue if self.queue is not None else (),
        )


@dataclass(frozen=True, slots=True)
class RawContactSample:
    """Raw seat-visible or seat-memorized external contact. Contains NO hidden opponent state."""
    contact_id: int
    owner: int
    kind: str
    pos: tuple[float, float]
    visible: bool = True
    finished: bool = True
    hp: float | None = None
    is_defense_hazard: bool = False
    threat_radius: float | None = None
    source: ObservationSource = ObservationSource.DIRECT_HOST_READBACK
    unknown_fields: tuple[str, ...] = ("enemy_garrison", "enemy_techs")

    def __post_init__(self) -> None:
        _require(_is_int(self.contact_id) and self.contact_id >= 0, "invalid contact_id")
        _require(_is_int(self.owner) and self.owner >= 0, "invalid owner")
        _require(isinstance(self.kind, str) and bool(self.kind.strip()), "invalid contact kind")
        object.__setattr__(self, "pos", _norm_point(self.pos))
        _require(isinstance(self.visible, bool) and isinstance(self.finished, bool),
                 "visible/finished must be bool")
        _require(isinstance(self.is_defense_hazard, bool), "is_defense_hazard must be bool")
        unknown = set(self.unknown_fields)
        if self.hp is None:
            unknown.add("hp")
        else:
            _require(_is_number(self.hp), "hp must be finite")
            object.__setattr__(self, "hp", float(self.hp))
        if self.threat_radius is not None:
            _require(_is_number(self.threat_radius) and self.threat_radius >= 0.0,
                     "invalid threat_radius")
            object.__setattr__(self, "threat_radius", float(self.threat_radius))
        _require(isinstance(self.source, ObservationSource), "invalid source")
        object.__setattr__(self, "unknown_fields", _norm_str_tuple(tuple(unknown)))

    def to_observed_contact(self) -> ObservedContact:
        return ObservedContact(
            contact_id=self.contact_id,
            owner=self.owner,
            kind=self.kind,
            pos=self.pos,
            finished=self.finished,
            hp=self.hp if self.visible else None,
        )


@dataclass(frozen=True, slots=True)
class RawGroupSlotSample:
    """Raw seat-local PER control group slot membership snapshot (slots 0..19)."""
    group_slot: int
    member_unit_ids: tuple[int, ...] = ()
    slot_reset: bool = False
    source: ObservationSource = ObservationSource.DIRECT_HOST_READBACK
    unknown_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(
            _is_int(self.group_slot)
            and PER_GROUP_SLOT_MIN <= self.group_slot <= PER_GROUP_SLOT_MAX,
            f"group_slot must be int in [{PER_GROUP_SLOT_MIN}, {PER_GROUP_SLOT_MAX}]",
        )
        object.__setattr__(self, "member_unit_ids", _norm_int_tuple(self.member_unit_ids))
        _require(isinstance(self.slot_reset, bool), "slot_reset must be bool")
        _require(isinstance(self.source, ObservationSource), "invalid source")
        object.__setattr__(self, "unknown_fields", _norm_str_tuple(self.unknown_fields))


@dataclass(frozen=True, slots=True)
class RawThreatSample:
    """Raw seat-local threat/under-attack record. Unseen attackers MUST leave attacker fields None."""
    tick: int
    victim_unit_id: int | None = None
    attacker_seat: int | None = None
    attacker_kind: str | None = None
    source: ObservationSource = ObservationSource.DIRECT_HOST_READBACK
    unknown_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(_is_int(self.tick) and self.tick >= 0, "invalid threat tick")
        unknown = set(self.unknown_fields)
        if self.victim_unit_id is not None:
            _require(_is_int(self.victim_unit_id) and self.victim_unit_id >= 0,
                     "invalid victim_unit_id")
        else:
            unknown.add("victim_unit_id")
        if self.attacker_seat is not None:
            _require(_is_int(self.attacker_seat) and self.attacker_seat >= 0,
                     "invalid attacker_seat")
        else:
            unknown.add("attacker_seat")
        if self.attacker_kind is not None:
            _require(isinstance(self.attacker_kind, str) and bool(self.attacker_kind.strip()),
                     "invalid attacker_kind")
        else:
            unknown.add("attacker_kind")
        _require(isinstance(self.source, ObservationSource), "invalid source")
        object.__setattr__(self, "unknown_fields", _norm_str_tuple(tuple(unknown)))


@dataclass(frozen=True, slots=True)
class HostRawSnapshot:
    """Single-seat raw observation snapshot from a PER/XS host or public simulator View."""
    match_id: str
    seat: int
    tick: int
    hz: int = 4
    time_ms: int | None = None
    own_units: tuple[RawOwnUnitSample, ...] = ()
    contacts: tuple[RawContactSample, ...] = ()
    group_slots: tuple[RawGroupSlotSample, ...] = ()
    threats: tuple[RawThreatSample, ...] = ()
    allies: tuple[int, ...] = ()
    stock: tuple[int, int, int, int] = (0, 0, 0, 0)
    pop: int = 0
    pop_limit: int = 0
    active_hazards: tuple[str, ...] = ()
    cleared_causes: tuple[str, ...] = ()
    source: ObservationSource = ObservationSource.DIRECT_HOST_READBACK
    unknown_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid tick")
        _require(_is_int(self.hz) and self.hz > 0, "invalid hz")
        resolved_ms = (self.tick * 1000 // self.hz) if self.time_ms is None else self.time_ms
        _require(_is_int(resolved_ms) and resolved_ms >= 0, "invalid time_ms")
        object.__setattr__(self, "time_ms", resolved_ms)

        own = tuple(sorted(self.own_units, key=lambda u: u.unit_id))
        _require(len({u.unit_id for u in own}) == len(own), "duplicate unit_id in raw snapshot")
        object.__setattr__(self, "own_units", own)

        contacts = tuple(sorted(self.contacts, key=lambda c: (not c.visible, c.contact_id)))
        object.__setattr__(self, "contacts", contacts)

        slots = tuple(sorted(self.group_slots, key=lambda g: g.group_slot))
        _require(len({g.group_slot for g in slots}) == len(slots),
                 "duplicate group_slot in raw snapshot")
        object.__setattr__(self, "group_slots", slots)

        object.__setattr__(self, "threats", tuple(self.threats))
        object.__setattr__(self, "allies", _norm_int_tuple(self.allies))
        stock = tuple(self.stock)
        _require(len(stock) == 4 and all(_is_int(x) for x in stock), "stock must be 4 ints")
        object.__setattr__(self, "stock", stock)
        _require(_is_int(self.pop) and _is_int(self.pop_limit), "invalid pop/pop_limit")
        object.__setattr__(self, "active_hazards", _norm_str_tuple(self.active_hazards))
        object.__setattr__(self, "cleared_causes", _norm_str_tuple(self.cleared_causes))
        _require(isinstance(self.source, ObservationSource), "invalid source")
        object.__setattr__(self, "unknown_fields", _norm_str_tuple(self.unknown_fields))


@dataclass(frozen=True, slots=True)
class UnitIdentityTrack:
    """Stable seat-local unit identity and generation record."""
    match_id: str
    match_generation: int
    seat: int
    unit_id: int
    unit_generation: int
    kind: str
    is_producer: bool
    first_seen_tick: int
    last_seen_tick: int
    alive: bool
    retired_tick: int | None = None
    retired_reason: str = ""
    group_slot: int | None = None
    group_generation: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "unit_id": self.unit_id,
            "unit_generation": self.unit_generation,
            "kind": self.kind,
            "is_producer": self.is_producer,
            "first_seen_tick": self.first_seen_tick,
            "last_seen_tick": self.last_seen_tick,
            "alive": self.alive,
            "retired_tick": self.retired_tick,
            "retired_reason": self.retired_reason,
            "group_slot": self.group_slot,
            "group_generation": self.group_generation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UnitIdentityTrack:
        _require(isinstance(data, dict), "UnitIdentityTrack must be dict")
        return cls(
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            unit_id=data["unit_id"],
            unit_generation=data["unit_generation"],
            kind=data["kind"],
            is_producer=data["is_producer"],
            first_seen_tick=data["first_seen_tick"],
            last_seen_tick=data["last_seen_tick"],
            alive=data["alive"],
            retired_tick=data.get("retired_tick"),
            retired_reason=data.get("retired_reason", ""),
            group_slot=data.get("group_slot"),
            group_generation=data.get("group_generation"),
        )


@dataclass(frozen=True, slots=True)
class GroupSlotTrack:
    """Stable seat-local PER control group slot and generation record."""
    match_id: str
    match_generation: int
    seat: int
    group_slot: int
    group_generation: int
    member_unit_ids: tuple[int, ...]
    member_unit_generations: dict[int, int]
    created_tick: int
    last_seen_tick: int
    active: bool
    reuse_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "group_slot": self.group_slot,
            "group_generation": self.group_generation,
            "member_unit_ids": list(self.member_unit_ids),
            "member_unit_generations": {
                str(k): v for k, v in sorted(self.member_unit_generations.items())
            },
            "created_tick": self.created_tick,
            "last_seen_tick": self.last_seen_tick,
            "active": self.active,
            "reuse_reason": self.reuse_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroupSlotTrack:
        _require(isinstance(data, dict), "GroupSlotTrack must be dict")
        raw_gens = data.get("member_unit_generations", {})
        _require(isinstance(raw_gens, dict), "member_unit_generations must be dict")
        gens = {int(k): int(v) for k, v in raw_gens.items()}
        return cls(
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            group_slot=data["group_slot"],
            group_generation=data["group_generation"],
            member_unit_ids=tuple(data["member_unit_ids"]),
            member_unit_generations=gens,
            created_tick=data["created_tick"],
            last_seen_tick=data["last_seen_tick"],
            active=data["active"],
            reuse_reason=data.get("reuse_reason", ""),
        )


def _observed_own_unit_from_dict(data: dict[str, Any]) -> ObservedOwnUnit:
    _require(isinstance(data, dict), "ObservedOwnUnit must be dict")
    _require(set(data) == {
        "unit_id", "kind", "pos", "hp", "max_hp", "finished", "inside",
        "is_producer", "order_verb", "order_target", "order_point", "order_item", "queue",
    }, "invalid ObservedOwnUnit keys")
    pt = data["order_point"]
    return ObservedOwnUnit(
        unit_id=data["unit_id"],
        kind=data["kind"],
        pos=(data["pos"][0], data["pos"][1]),
        hp=data["hp"],
        max_hp=data["max_hp"],
        finished=data["finished"],
        inside=data["inside"],
        is_producer=data["is_producer"],
        order_verb=data["order_verb"],
        order_target=data["order_target"],
        order_point=(pt[0], pt[1]) if pt is not None else None,
        order_item=data["order_item"],
        queue=tuple(data["queue"]),
    )


def _observed_contact_from_dict(data: dict[str, Any]) -> ObservedContact:
    _require(isinstance(data, dict), "ObservedContact must be dict")
    _require(set(data) == {"contact_id", "owner", "kind", "pos", "finished", "hp"},
             "invalid ObservedContact keys")
    return ObservedContact(
        contact_id=data["contact_id"],
        owner=data["owner"],
        kind=data["kind"],
        pos=(data["pos"][0], data["pos"][1]),
        finished=data["finished"],
        hp=data["hp"],
    )


def _seat_observation_from_dict(data: dict[str, Any]) -> SeatObservation:
    _require(isinstance(data, dict), "SeatObservation must be dict")
    _require(set(data) == {
        "match_id", "seat", "tick", "hz", "own_units", "visible_contacts",
        "memory_contacts", "allies", "stock", "pop", "pop_limit",
        "active_hazards", "cleared_causes",
    }, "invalid SeatObservation keys")
    _require(isinstance(data["own_units"], list), "own_units must be list")
    _require(isinstance(data["visible_contacts"], list), "visible_contacts must be list")
    _require(isinstance(data["memory_contacts"], list), "memory_contacts must be list")
    _require(isinstance(data["allies"], list), "allies must be list")
    _require(isinstance(data["stock"], list) and len(data["stock"]) == 4, "stock must be 4-list")
    _require(isinstance(data["active_hazards"], list), "active_hazards must be list")
    _require(isinstance(data["cleared_causes"], list), "cleared_causes must be list")
    return SeatObservation(
        match_id=data["match_id"],
        seat=data["seat"],
        tick=data["tick"],
        hz=data["hz"],
        own_units=tuple(_observed_own_unit_from_dict(u) for u in data["own_units"]),
        visible_contacts=tuple(_observed_contact_from_dict(c) for c in data["visible_contacts"]),
        memory_contacts=tuple(_observed_contact_from_dict(c) for c in data["memory_contacts"]),
        allies=tuple(data["allies"]),
        stock=(data["stock"][0], data["stock"][1], data["stock"][2], data["stock"][3]),
        pop=data["pop"],
        pop_limit=data["pop_limit"],
        active_hazards=tuple(data["active_hazards"]),
        cleared_causes=tuple(data["cleared_causes"]),
    )


@dataclass(frozen=True, slots=True)
class ObservedHostFrame:
    """Normalized seat-local observation frame with stable generations and provenance."""
    observation: SeatObservation
    match_generation: int
    time_ms: int
    source: ObservationSource
    unknown_fields: tuple[str, ...]
    unit_tracks: dict[int, UnitIdentityTrack]
    group_tracks: dict[int, GroupSlotTrack]
    unit_sources: dict[int, ObservationSource]
    unit_unknown_fields: dict[int, tuple[str, ...]]
    contact_sources: dict[int, ObservationSource]
    contact_unknown_fields: dict[int, tuple[str, ...]]
    hazard_units: dict[str, tuple[int, ...]]
    newly_retired_units: tuple[tuple[int, int, str], ...]
    rotated_group_slots: tuple[tuple[int, int, int, str], ...]
    clock_rollback: bool
    new_match_reset: bool

    def digest(self) -> str:
        return canonical_digest(self.summary_dict())

    def summary_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.observation.match_id,
            "match_generation": self.match_generation,
            "seat": self.observation.seat,
            "tick": self.observation.tick,
            "time_ms": self.time_ms,
            "obs_digest": self.observation.digest(),
            "source": self.source.value,
            "unknown_fields": list(self.unknown_fields),
            "clock_rollback": self.clock_rollback,
            "new_match_reset": self.new_match_reset,
            "live_unit_generations": {
                str(uid): tr.unit_generation
                for uid, tr in sorted(self.unit_tracks.items())
                if tr.alive
            },
            "active_group_generations": {
                str(slot): tr.group_generation
                for slot, tr in sorted(self.group_tracks.items())
                if tr.active
            },
            "unit_unknown_fields": {
                str(uid): list(uf) for uid, uf in sorted(self.unit_unknown_fields.items())
            },
            "newly_retired_units": [list(x) for x in self.newly_retired_units],
            "rotated_group_slots": [list(x) for x in self.rotated_group_slots],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.to_dict(),
            "match_generation": self.match_generation,
            "time_ms": self.time_ms,
            "source": self.source.value,
            "unknown_fields": list(self.unknown_fields),
            "unit_tracks": [tr.to_dict() for _, tr in sorted(self.unit_tracks.items())],
            "group_tracks": [tr.to_dict() for _, tr in sorted(self.group_tracks.items())],
            "unit_sources": {str(k): v.value for k, v in sorted(self.unit_sources.items())},
            "unit_unknown_fields": {str(k): list(v) for k, v in sorted(self.unit_unknown_fields.items())},
            "contact_sources": {str(k): v.value for k, v in sorted(self.contact_sources.items())},
            "contact_unknown_fields": {str(k): list(v) for k, v in sorted(self.contact_unknown_fields.items())},
            "hazard_units": {k: list(v) for k, v in sorted(self.hazard_units.items())},
            "newly_retired_units": [list(x) for x in self.newly_retired_units],
            "rotated_group_slots": [list(x) for x in self.rotated_group_slots],
            "clock_rollback": self.clock_rollback,
            "new_match_reset": self.new_match_reset,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObservedHostFrame:
        _require(isinstance(data, dict), "ObservedHostFrame must be dict")
        _require(set(data) == {
            "observation", "match_generation", "time_ms", "source", "unknown_fields",
            "unit_tracks", "group_tracks", "unit_sources", "unit_unknown_fields",
            "contact_sources", "contact_unknown_fields", "hazard_units",
            "newly_retired_units", "rotated_group_slots", "clock_rollback", "new_match_reset",
        }, "invalid ObservedHostFrame keys")
        obs = _seat_observation_from_dict(data["observation"])
        mg = data["match_generation"]
        tms = data["time_ms"]
        _require(_is_int(mg) and mg >= 1, "invalid frame match_generation")
        _require(_is_int(tms) and tms >= 0, "invalid frame time_ms")
        src = ObservationSource(data["source"])
        _require(isinstance(data["unknown_fields"], list), "frame unknown_fields must be list")
        uf = _norm_str_tuple(data["unknown_fields"])
        _require(isinstance(data["clock_rollback"], bool), "invalid frame clock_rollback")
        _require(isinstance(data["new_match_reset"], bool), "invalid frame new_match_reset")

        _require(isinstance(data["unit_tracks"], list), "unit_tracks must be list")
        unit_tracks: dict[int, UnitIdentityTrack] = {}
        for item in data["unit_tracks"]:
            tr = UnitIdentityTrack.from_dict(item)
            _require(
                tr.match_id == obs.match_id and tr.seat == obs.seat and tr.match_generation == mg,
                "frame unit_track identity mismatch",
            )
            _require(tr.unit_id not in unit_tracks, "duplicate frame unit_track")
            unit_tracks[tr.unit_id] = tr

        _require(isinstance(data["group_tracks"], list), "group_tracks must be list")
        group_tracks: dict[int, GroupSlotTrack] = {}
        for item in data["group_tracks"]:
            gtr = GroupSlotTrack.from_dict(item)
            _require(
                gtr.match_id == obs.match_id and gtr.seat == obs.seat and gtr.match_generation == mg,
                "frame group_track identity mismatch",
            )
            _require(gtr.group_slot not in group_tracks, "duplicate frame group_track")
            group_tracks[gtr.group_slot] = gtr

        _require(isinstance(data["unit_sources"], dict), "unit_sources must be dict")
        unit_sources = {int(k): ObservationSource(v) for k, v in data["unit_sources"].items()}
        _require(isinstance(data["unit_unknown_fields"], dict), "unit_unknown_fields must be dict")
        unit_unknown_fields = {
            int(k): _norm_str_tuple(v) for k, v in data["unit_unknown_fields"].items()
        }
        _require(isinstance(data["contact_sources"], dict), "contact_sources must be dict")
        contact_sources = {int(k): ObservationSource(v) for k, v in data["contact_sources"].items()}
        _require(isinstance(data["contact_unknown_fields"], dict), "contact_unknown_fields must be dict")
        contact_unknown_fields = {
            int(k): _norm_str_tuple(v) for k, v in data["contact_unknown_fields"].items()
        }
        _require(isinstance(data["hazard_units"], dict), "hazard_units must be dict")
        hazard_units = {str(k): _norm_int_tuple(v) for k, v in data["hazard_units"].items()}

        _require(isinstance(data["newly_retired_units"], list), "newly_retired_units must be list")
        retired: list[tuple[int, int, str]] = []
        for row in data["newly_retired_units"]:
            _require(
                isinstance(row, list) and len(row) == 3
                and _is_int(row[0]) and row[0] >= 0
                and _is_int(row[1]) and row[1] >= 1
                and isinstance(row[2], str),
                "invalid newly_retired_units entry",
            )
            retired.append((row[0], row[1], row[2]))

        _require(isinstance(data["rotated_group_slots"], list), "rotated_group_slots must be list")
        rotated: list[tuple[int, int, int, str]] = []
        for row in data["rotated_group_slots"]:
            _require(
                isinstance(row, list) and len(row) == 4
                and _is_int(row[0]) and PER_GROUP_SLOT_MIN <= row[0] <= PER_GROUP_SLOT_MAX
                and _is_int(row[1]) and row[1] >= 0
                and _is_int(row[2]) and row[2] >= 0
                and isinstance(row[3], str),
                "invalid rotated_group_slots entry",
            )
            rotated.append((row[0], row[1], row[2], row[3]))

        return cls(
            observation=obs,
            match_generation=mg,
            time_ms=tms,
            source=src,
            unknown_fields=uf,
            unit_tracks=unit_tracks,
            group_tracks=group_tracks,
            unit_sources=unit_sources,
            unit_unknown_fields=unit_unknown_fields,
            contact_sources=contact_sources,
            contact_unknown_fields=contact_unknown_fields,
            hazard_units=hazard_units,
            newly_retired_units=tuple(retired),
            rotated_group_slots=tuple(rotated),
            clock_rollback=data["clock_rollback"],
            new_match_reset=data["new_match_reset"],
        )


class IdentityTracker:
    """Tracks monotonic unit and control-group generations for a single seat within a match."""

    def __init__(self, match_id: str, seat: int) -> None:
        _require(isinstance(match_id, str) and bool(match_id.strip()), "invalid match_id")
        _require(_is_int(seat) and seat >= 0, "invalid seat")
        self._match_id: str = match_id
        self._seat: int = seat
        self._match_generation: int = 1
        self._last_tick: int | None = None
        self._last_time_ms: int | None = None
        self._clock_fault: bool = False
        self._units: dict[int, UnitIdentityTrack] = {}
        self._groups: dict[int, GroupSlotTrack] = {}

    @property
    def match_id(self) -> str:
        return self._match_id

    @property
    def seat(self) -> int:
        return self._seat

    @property
    def match_generation(self) -> int:
        return self._match_generation

    @property
    def last_tick(self) -> int | None:
        return self._last_tick

    @property
    def last_time_ms(self) -> int | None:
        return self._last_time_ms

    @property
    def clock_fault(self) -> bool:
        return self._clock_fault

    def unit_track(self, unit_id: int) -> UnitIdentityTrack | None:
        return self._units.get(unit_id)

    def group_track(self, group_slot: int) -> GroupSlotTrack | None:
        return self._groups.get(group_slot)

    def all_unit_tracks(self) -> dict[int, UnitIdentityTrack]:
        return dict(self._units)

    def all_group_tracks(self) -> dict[int, GroupSlotTrack]:
        return dict(self._groups)

    def reset_for_new_match(self, new_match_id: str) -> None:
        _require(isinstance(new_match_id, str) and bool(new_match_id.strip()),
                 "invalid new_match_id")
        self._match_id = new_match_id
        self._match_generation += 1
        self._last_tick = None
        self._last_time_ms = None
        self._clock_fault = False
        self._units.clear()
        self._groups.clear()

    def recover_clock(self, tick: int, *, time_ms: int | None = None) -> None:
        _require(_is_int(tick) and tick >= 0, "invalid recovery tick")
        _require(self._last_tick is None or tick >= self._last_tick,
                 "recovery tick cannot move backwards")
        if time_ms is not None:
            _require(_is_int(time_ms) and time_ms >= 0, "invalid recovery time_ms")
            _require(self._last_time_ms is None or time_ms >= self._last_time_ms,
                     "recovery time_ms cannot move backwards")
            self._last_time_ms = time_ms
        elif self._last_time_ms is None:
            self._last_time_ms = tick * 250
        self._last_tick = tick
        self._clock_fault = False

    def update(
        self,
        snapshot: HostRawSnapshot,
    ) -> tuple[
        bool,
        bool,
        tuple[tuple[int, int, str], ...],
        tuple[tuple[int, int, int, str], ...],
    ]:
        """Update unit and group-slot generations from one raw seat snapshot.

        Returns ``(clock_rollback, new_match_reset, newly_retired_units, rotated_group_slots)``.
        """
        _require(isinstance(snapshot, HostRawSnapshot), "expected HostRawSnapshot")
        _require(snapshot.seat == self._seat, "cross-seat snapshot rejected")

        new_match_reset = False
        if snapshot.match_id != self._match_id:
            self.reset_for_new_match(snapshot.match_id)
            new_match_reset = True

        assert snapshot.time_ms is not None
        tick_back = self._last_tick is not None and snapshot.tick < self._last_tick
        ms_back = self._last_time_ms is not None and snapshot.time_ms < self._last_time_ms
        if self._clock_fault or tick_back or ms_back:
            self._clock_fault = True
            return True, new_match_reset, (), ()

        self._last_tick = snapshot.tick
        self._last_time_ms = snapshot.time_ms

        live_raw = {u.unit_id: u for u in snapshot.own_units if u.hp > 0.0}
        newly_retired: list[tuple[int, int, str]] = []

        # 1. Retire missing or dead units
        for uid, prev in sorted(self._units.items()):
            if prev.alive and uid not in live_raw:
                reason = "unit_dead_or_missing"
                self._units[uid] = UnitIdentityTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    unit_id=uid,
                    unit_generation=prev.unit_generation,
                    kind=prev.kind,
                    is_producer=prev.is_producer,
                    first_seen_tick=prev.first_seen_tick,
                    last_seen_tick=prev.last_seen_tick,
                    alive=False,
                    retired_tick=snapshot.tick,
                    retired_reason=reason,
                    group_slot=prev.group_slot,
                    group_generation=prev.group_generation,
                )
                newly_retired.append((uid, prev.unit_generation, reason))

        # 2. Update/create live unit generations
        for uid, raw in sorted(live_raw.items()):
            prev = self._units.get(uid)
            if prev is None:
                self._units[uid] = UnitIdentityTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    unit_id=uid,
                    unit_generation=1,
                    kind=raw.kind,
                    is_producer=raw.is_producer,
                    first_seen_tick=snapshot.tick,
                    last_seen_tick=snapshot.tick,
                    alive=True,
                )
            elif not prev.alive:
                # Same numeric unit ID reappeared after prior retirement -> MUST increment generation!
                self._units[uid] = UnitIdentityTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    unit_id=uid,
                    unit_generation=prev.unit_generation + 1,
                    kind=raw.kind,
                    is_producer=raw.is_producer,
                    first_seen_tick=snapshot.tick,
                    last_seen_tick=snapshot.tick,
                    alive=True,
                    retired_reason="reused_after_retirement",
                )
            elif prev.kind != raw.kind or prev.is_producer != raw.is_producer:
                # Kind or producer-class mismatch -> fail-closed generation rotation!
                newly_retired.append((uid, prev.unit_generation, "kind_mismatch_or_reused"))
                self._units[uid] = UnitIdentityTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    unit_id=uid,
                    unit_generation=prev.unit_generation + 1,
                    kind=raw.kind,
                    is_producer=raw.is_producer,
                    first_seen_tick=snapshot.tick,
                    last_seen_tick=snapshot.tick,
                    alive=True,
                    retired_reason="kind_mismatch_or_reused",
                )
            else:
                self._units[uid] = UnitIdentityTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    unit_id=uid,
                    unit_generation=prev.unit_generation,
                    kind=prev.kind,
                    is_producer=prev.is_producer,
                    first_seen_tick=prev.first_seen_tick,
                    last_seen_tick=snapshot.tick,
                    alive=True,
                    group_slot=prev.group_slot,
                    group_generation=prev.group_generation,
                )

        # 3. Reconcile PER control group slots (0..19) from explicit slot records + unit annotations
        slot_members: dict[int, set[int]] = {}
        slot_resets: dict[int, bool] = {}
        for gs in snapshot.group_slots:
            slot_members[gs.group_slot] = {u for u in gs.member_unit_ids if u in live_raw}
            slot_resets[gs.group_slot] = gs.slot_reset
        for uid, raw in live_raw.items():
            if raw.group_slot is not None:
                slot_members.setdefault(raw.group_slot, set()).add(uid)

        rotated_groups: list[tuple[int, int, int, str]] = []
        observed_active_slots: set[int] = set()
        for slot, members_set in sorted(slot_members.items()):
            members = tuple(sorted(members_set))
            member_gens = {u: self._units[u].unit_generation for u in members}
            prev_g = self._groups.get(slot)
            if not members:
                if prev_g is not None and prev_g.active:
                    self._groups[slot] = GroupSlotTrack(
                        match_id=self._match_id,
                        match_generation=self._match_generation,
                        seat=self._seat,
                        group_slot=slot,
                        group_generation=prev_g.group_generation,
                        member_unit_ids=(),
                        member_unit_generations={},
                        created_tick=prev_g.created_tick,
                        last_seen_tick=snapshot.tick,
                        active=False,
                        reuse_reason="group_emptied",
                    )
                    rotated_groups.append((slot, prev_g.group_generation, 0, "group_emptied"))
                continue

            observed_active_slots.add(slot)
            if prev_g is None:
                self._groups[slot] = GroupSlotTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    group_slot=slot,
                    group_generation=1,
                    member_unit_ids=members,
                    member_unit_generations=member_gens,
                    created_tick=snapshot.tick,
                    last_seen_tick=snapshot.tick,
                    active=True,
                )
            elif not prev_g.active:
                new_gen = prev_g.group_generation + 1
                self._groups[slot] = GroupSlotTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    group_slot=slot,
                    group_generation=new_gen,
                    member_unit_ids=members,
                    member_unit_generations=member_gens,
                    created_tick=snapshot.tick,
                    last_seen_tick=snapshot.tick,
                    active=True,
                    reuse_reason="slot_reused_after_empty",
                )
                rotated_groups.append((slot, prev_g.group_generation, new_gen, "slot_reused_after_empty"))
            elif slot_resets.get(slot, False):
                new_gen = prev_g.group_generation + 1
                self._groups[slot] = GroupSlotTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    group_slot=slot,
                    group_generation=new_gen,
                    member_unit_ids=members,
                    member_unit_generations=member_gens,
                    created_tick=snapshot.tick,
                    last_seen_tick=snapshot.tick,
                    active=True,
                    reuse_reason="explicit_slot_reset",
                )
                rotated_groups.append((slot, prev_g.group_generation, new_gen, "explicit_slot_reset"))
            elif (
                members != prev_g.member_unit_ids
                or member_gens != prev_g.member_unit_generations
            ):
                new_gen = prev_g.group_generation + 1
                self._groups[slot] = GroupSlotTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    group_slot=slot,
                    group_generation=new_gen,
                    member_unit_ids=members,
                    member_unit_generations=member_gens,
                    created_tick=snapshot.tick,
                    last_seen_tick=snapshot.tick,
                    active=True,
                    reuse_reason="slot_membership_changed",
                )
                rotated_groups.append((slot, prev_g.group_generation, new_gen, "slot_membership_changed"))
            else:
                self._groups[slot] = GroupSlotTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    group_slot=slot,
                    group_generation=prev_g.group_generation,
                    member_unit_ids=members,
                    member_unit_generations=member_gens,
                    created_tick=prev_g.created_tick,
                    last_seen_tick=snapshot.tick,
                    active=True,
                )

        # Deactivate any previously active group slot omitted from this snapshot when slots are reported
        for slot, prev_g in sorted(self._groups.items()):
            if prev_g.active and slot not in observed_active_slots:
                self._groups[slot] = GroupSlotTrack(
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    group_slot=slot,
                    group_generation=prev_g.group_generation,
                    member_unit_ids=(),
                    member_unit_generations={},
                    created_tick=prev_g.created_tick,
                    last_seen_tick=snapshot.tick,
                    active=False,
                    reuse_reason="group_absent",
                )
                rotated_groups.append((slot, prev_g.group_generation, 0, "group_absent"))

        # Bind active group slot/generation back onto live UnitIdentityTrack entries
        unit_to_group: dict[int, tuple[int, int]] = {}
        for slot, gtrack in sorted(self._groups.items()):
            if gtrack.active:
                for u in gtrack.member_unit_ids:
                    unit_to_group.setdefault(u, (slot, gtrack.group_generation))
        for uid, tr in list(self._units.items()):
            if not tr.alive:
                continue
            gpair = unit_to_group.get(uid)
            self._units[uid] = UnitIdentityTrack(
                match_id=tr.match_id,
                match_generation=tr.match_generation,
                seat=tr.seat,
                unit_id=tr.unit_id,
                unit_generation=tr.unit_generation,
                kind=tr.kind,
                is_producer=tr.is_producer,
                first_seen_tick=tr.first_seen_tick,
                last_seen_tick=tr.last_seen_tick,
                alive=True,
                group_slot=gpair[0] if gpair else None,
                group_generation=gpair[1] if gpair else None,
            )

        return False, new_match_reset, tuple(newly_retired), tuple(rotated_groups)

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self._match_id,
            "seat": self._seat,
            "match_generation": self._match_generation,
            "last_tick": self._last_tick,
            "last_time_ms": self._last_time_ms,
            "clock_fault": self._clock_fault,
            "units": [tr.to_dict() for _, tr in sorted(self._units.items())],
            "groups": [tr.to_dict() for _, tr in sorted(self._groups.items())],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IdentityTracker:
        _require(isinstance(data, dict), "IdentityTracker must be dict")
        _require(set(data) == {
            "match_id", "seat", "match_generation", "last_tick", "last_time_ms",
            "clock_fault", "units", "groups",
        }, "invalid IdentityTracker keys")
        tracker = cls(data["match_id"], data["seat"])
        _require(_is_int(data["match_generation"]) and data["match_generation"] >= 1,
                 "invalid match_generation")
        tracker._match_generation = data["match_generation"]
        lt = data["last_tick"]
        lm = data["last_time_ms"]
        _require(lt is None or (_is_int(lt) and lt >= 0), "invalid last_tick")
        _require(lm is None or (_is_int(lm) and lm >= 0), "invalid last_time_ms")
        _require((lt is None) == (lm is None), "last_tick and last_time_ms presence mismatch")
        _require(isinstance(data["clock_fault"], bool), "invalid clock_fault")
        tracker._last_tick = lt
        tracker._last_time_ms = lm
        tracker._clock_fault = data["clock_fault"]
        _require(isinstance(data["units"], list), "units must be list")
        _require(isinstance(data["groups"], list), "groups must be list")
        for item in data["units"]:
            tr = UnitIdentityTrack.from_dict(item)
            _require(
                tr.match_id == tracker._match_id
                and tr.seat == tracker._seat
                and tr.match_generation == tracker._match_generation,
                "unit track seat/match/generation mismatch",
            )
            _require(_is_int(tr.unit_generation) and tr.unit_generation >= 1,
                     "invalid unit_generation in tracker snapshot")
            _require(
                _is_int(tr.first_seen_tick) and _is_int(tr.last_seen_tick)
                and 0 <= tr.first_seen_tick <= tr.last_seen_tick,
                "invalid unit track tick bounds",
            )
            _require(tr.unit_id not in tracker._units, "duplicate unit_id in tracker snapshot")
            if tracker._last_tick is not None:
                _require(tr.last_seen_tick <= tracker._last_tick,
                         "unit track last_seen_tick exceeds tracker last_tick")
            else:
                raise ValueError("unit tracks present when tracker last_tick is None")
            if not tr.alive:
                _require(tr.retired_tick is not None and _is_int(tr.retired_tick),
                         "retired unit track requires retired_tick")
            if tr.group_slot is not None:
                _require(
                    _is_int(tr.group_slot)
                    and PER_GROUP_SLOT_MIN <= tr.group_slot <= PER_GROUP_SLOT_MAX
                    and _is_int(tr.group_generation)
                    and tr.group_generation >= 1,
                    "invalid unit track group binding",
                )
            else:
                _require(tr.group_generation is None, "unit track group_generation without group_slot")
            tracker._units[tr.unit_id] = tr
        for item in data["groups"]:
            tr = GroupSlotTrack.from_dict(item)
            _require(
                tr.match_id == tracker._match_id
                and tr.seat == tracker._seat
                and tr.match_generation == tracker._match_generation,
                "group track seat/match/generation mismatch",
            )
            _require(
                _is_int(tr.group_slot)
                and PER_GROUP_SLOT_MIN <= tr.group_slot <= PER_GROUP_SLOT_MAX,
                "invalid group_slot in tracker snapshot",
            )
            _require(_is_int(tr.group_generation) and tr.group_generation >= 1,
                     "invalid group_generation in tracker snapshot")
            _require(
                _is_int(tr.created_tick) and _is_int(tr.last_seen_tick)
                and 0 <= tr.created_tick <= tr.last_seen_tick,
                "invalid group track tick bounds",
            )
            _require(tr.group_slot not in tracker._groups, "duplicate group_slot in tracker snapshot")
            if tracker._last_tick is not None:
                _require(tr.last_seen_tick <= tracker._last_tick,
                         "group track last_seen_tick exceeds tracker last_tick")
            else:
                raise ValueError("group tracks present when tracker last_tick is None")
            tracker._groups[tr.group_slot] = tr
        # Cross-check live unit <-> active group bindings
        for gtr in tracker._groups.values():
            if gtr.active:
                _require(bool(gtr.member_unit_ids), "active group track must have members")
                for uid in gtr.member_unit_ids:
                    utr = tracker._units.get(uid)
                    _require(utr is not None and utr.alive, "active group references missing/dead unit")
                    _require(
                        gtr.member_unit_generations.get(uid) == utr.unit_generation,
                        "active group member_unit_generations mismatch",
                    )
        for utr in tracker._units.values():
            if utr.alive and utr.group_slot is not None:
                gtr = tracker._groups.get(utr.group_slot)
                _require(
                    gtr is not None
                    and gtr.active
                    and gtr.group_generation == utr.group_generation
                    and utr.unit_id in gtr.member_unit_ids,
                    "live unit group binding disagrees with group track",
                )
        return tracker


class PerXsObservationAdapter:
    """Converts raw seat-local PER/XS or simulator snapshots into canonical frames."""

    def __init__(self, match_id: str, seat: int, *, hazard_margin: float = 1.5) -> None:
        _require(_is_number(hazard_margin) and hazard_margin >= 0.0, "invalid hazard_margin")
        self._tracker = IdentityTracker(match_id, seat)
        self._hazard_margin = float(hazard_margin)
        self._prev_hazards: set[str] = set()

    @property
    def tracker(self) -> IdentityTracker:
        return self._tracker

    def reset_for_new_match(self, new_match_id: str) -> None:
        self._tracker.reset_for_new_match(new_match_id)
        self._prev_hazards.clear()

    def recover_clock(self, tick: int, *, time_ms: int | None = None) -> None:
        self._tracker.recover_clock(tick, time_ms=time_ms)

    def adapt(self, snapshot: HostRawSnapshot) -> ObservedHostFrame:
        rollback, new_match, retired, rotated = self._tracker.update(snapshot)
        if new_match:
            self._prev_hazards.clear()

        own_units = tuple(u.to_observed_own_unit() for u in snapshot.own_units)
        visible_contacts = tuple(c.to_observed_contact() for c in snapshot.contacts if c.visible)
        memory_contacts = tuple(c.to_observed_contact() for c in snapshot.contacts if not c.visible)

        # Derive visible/known defense hazards strictly per affected unit from seat-visible/memory contacts + public radii.
        derived_hazards: set[str] = set(snapshot.active_hazards)
        hazard_units_map: dict[str, set[int]] = {}
        live_mobile = [u for u in snapshot.own_units if u.hp > 0.0 and not u.is_producer and not u.inside]
        for explicit_h in snapshot.active_hazards:
            hazard_units_map[explicit_h] = {u.unit_id for u in live_mobile}
        for c in snapshot.contacts:
            if c.owner in snapshot.allies or c.owner == snapshot.seat or not c.finished:
                continue
            if c.is_defense_hazard and c.threat_radius is not None:
                for u in live_mobile:
                    if math.hypot(u.pos[0] - c.pos[0], u.pos[1] - c.pos[1]) <= c.threat_radius + self._hazard_margin:
                        hkey = f"route_hazard:defense:unit:{u.unit_id}"
                        derived_hazards.add(hkey)
                        hazard_units_map.setdefault(hkey, set()).add(u.unit_id)

        cleared: set[str] = set(snapshot.cleared_causes)
        if not rollback:
            for prev_h in self._prev_hazards:
                if prev_h not in derived_hazards:
                    cleared.add(prev_h)
            self._prev_hazards = set(derived_hazards)

        obs = SeatObservation(
            match_id=snapshot.match_id,
            seat=snapshot.seat,
            tick=snapshot.tick,
            hz=snapshot.hz,
            own_units=own_units,
            visible_contacts=visible_contacts,
            memory_contacts=memory_contacts,
            allies=snapshot.allies,
            stock=snapshot.stock,
            pop=snapshot.pop,
            pop_limit=snapshot.pop_limit,
            active_hazards=tuple(sorted(derived_hazards)),
            cleared_causes=tuple(sorted(cleared)),
        )
        assert snapshot.time_ms is not None
        return ObservedHostFrame(
            observation=obs,
            match_generation=self._tracker.match_generation,
            time_ms=snapshot.time_ms,
            source=snapshot.source,
            unknown_fields=snapshot.unknown_fields,
            unit_tracks=self._tracker.all_unit_tracks(),
            group_tracks=self._tracker.all_group_tracks(),
            unit_sources={u.unit_id: u.source for u in snapshot.own_units},
            unit_unknown_fields={u.unit_id: u.unknown_fields for u in snapshot.own_units},
            contact_sources={c.contact_id: c.source for c in snapshot.contacts},
            contact_unknown_fields={c.contact_id: c.unknown_fields for c in snapshot.contacts},
            hazard_units={k: tuple(sorted(v)) for k, v in sorted(hazard_units_map.items())},
            newly_retired_units=retired,
            rotated_group_slots=rotated,
            clock_rollback=rollback,
            new_match_reset=new_match,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tracker": self._tracker.to_dict(),
            "hazard_margin": self._hazard_margin,
            "prev_hazards": sorted(self._prev_hazards),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerXsObservationAdapter:
        _require(isinstance(data, dict), "PerXsObservationAdapter must be dict")
        _require(set(data) == {"tracker", "hazard_margin", "prev_hazards"},
                 "invalid PerXsObservationAdapter keys")
        tracker = IdentityTracker.from_dict(data["tracker"])
        adapter = cls(tracker.match_id, tracker.seat, hazard_margin=data["hazard_margin"])
        adapter._tracker = tracker
        _require(isinstance(data["prev_hazards"], list), "prev_hazards must be list")
        _require(all(isinstance(x, str) for x in data["prev_hazards"]), "prev_hazards must be str list")
        adapter._prev_hazards = set(data["prev_hazards"])
        return adapter


@dataclass(frozen=True, slots=True)
class AnnotatedEvent:
    """Seat-local observable event with provenance, unknown fields, and stable generations."""
    event: TaskEvent
    match_generation: int
    source: ObservationSource
    unknown_fields: tuple[str, ...]
    unit_generations: dict[int, int]
    group_slots: tuple[int, ...] = ()
    group_generations: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event.event_id,
            "match_id": self.event.match_id,
            "match_generation": self.match_generation,
            "seat": self.event.seat,
            "tick": self.event.tick,
            "kind": self.event.kind.value,
            "cause_key": self.event.cause_key,
            "subject_units": list(self.event.subject_units),
            "unit_generations": {str(k): v for k, v in sorted(self.unit_generations.items())},
            "group_slots": list(self.group_slots),
            "group_generations": {str(k): v for k, v in sorted(self.group_generations.items())},
            "task_id": self.event.task_id,
            "goal_id": self.event.goal_id,
            "source": self.source.value,
            "unknown_fields": list(self.unknown_fields),
            "payload": self.event.payload,
        }


class HostEventExtractor:
    """Extracts observable seat-local events without hardcoding any tactical response."""

    def __init__(
        self,
        *,
        route_blocked_ticks: int = 3,
        progress_stall_ticks: int = 5,
        move_epsilon: float = 0.05,
        combat_reach_margin: float = 2.0,
    ) -> None:
        _require(_is_int(route_blocked_ticks) and route_blocked_ticks > 0,
                 "invalid route_blocked_ticks")
        _require(_is_int(progress_stall_ticks) and progress_stall_ticks > 0,
                 "invalid progress_stall_ticks")
        _require(_is_number(move_epsilon) and move_epsilon >= 0.0, "invalid move_epsilon")
        _require(_is_number(combat_reach_margin) and combat_reach_margin >= 0.0,
                 "invalid combat_reach_margin")
        self._route_blocked_ticks = route_blocked_ticks
        self._progress_stall_ticks = progress_stall_ticks
        self._move_epsilon = float(move_epsilon)
        self._combat_reach_margin = float(combat_reach_margin)
        self._seq: int = 0
        self._prev_hp: dict[int, float] = {}
        self._prev_pos: dict[int, tuple[float, float]] = {}
        self._prev_unit_gen: dict[int, int] = {}
        self._no_move_ticks: dict[int, int] = {}
        self._blocked_units: set[int] = set()
        self._stalled_units: set[int] = set()
        self._prev_hazards: set[str] = set()
        self._prev_visible_contact_ids: set[int] = set()

    def reset(self) -> None:
        self._prev_hp.clear()
        self._prev_pos.clear()
        self._prev_unit_gen.clear()
        self._no_move_ticks.clear()
        self._blocked_units.clear()
        self._stalled_units.clear()
        self._prev_hazards.clear()
        self._prev_visible_contact_ids.clear()

    def _next_id(self, prefix: str, tick: int) -> str:
        self._seq += 1
        return f"{prefix}-{tick}-{self._seq}"

    def _unit_meta(
        self,
        frame: ObservedHostFrame,
        unit_ids: Sequence[int],
    ) -> tuple[dict[int, int], tuple[int, ...], dict[int, int]]:
        u_gens: dict[int, int] = {}
        g_slots: set[int] = set()
        g_gens: dict[int, int] = {}
        for u in unit_ids:
            tr = frame.unit_tracks.get(u)
            if tr is not None:
                u_gens[u] = tr.unit_generation
                if tr.group_slot is not None and tr.group_generation is not None:
                    g_slots.add(tr.group_slot)
                    g_gens[tr.group_slot] = tr.group_generation
        return u_gens, tuple(sorted(g_slots)), g_gens

    def extract(
        self,
        snapshot: HostRawSnapshot,
        frame: ObservedHostFrame,
        *,
        tracked_goals: Sequence[Goal] = (),
    ) -> tuple[AnnotatedEvent, ...]:
        if frame.new_match_reset:
            self.reset()
        if frame.clock_rollback:
            return ()

        obs = frame.observation
        out: list[AnnotatedEvent] = []
        raw_own = {u.unit_id: u for u in snapshot.own_units}
        vis_map = {c.contact_id: c for c in obs.visible_contacts}
        mem_ids = {c.contact_id for c in obs.memory_contacts}

        # 1. Retired / dead units or generation-rotated units
        for uid, old_gen, reason in frame.newly_retired_units:
            self._prev_hp.pop(uid, None)
            self._prev_pos.pop(uid, None)
            self._prev_unit_gen.pop(uid, None)
            self._no_move_ticks.pop(uid, None)
            self._blocked_units.discard(uid)
            self._stalled_units.discard(uid)
            tr = frame.unit_tracks.get(uid)
            g_slots = (tr.group_slot,) if (tr and tr.group_slot is not None) else ()
            g_gens = {tr.group_slot: tr.group_generation} if (tr and tr.group_slot is not None and tr.group_generation is not None) else {}
            ev = TaskEvent(
                event_id=self._next_id("ev-unit-invalid", obs.tick),
                match_id=obs.match_id,
                seat=obs.seat,
                tick=obs.tick,
                kind=EventKind.UNIT_INVALID,
                cause_key=f"unit_invalid:{uid}:gen{old_gen}:{reason}",
                subject_units=(uid,),
                payload={"unit_generation": old_gen, "reason": reason},
            )
            out.append(AnnotatedEvent(
                event=ev,
                match_generation=frame.match_generation,
                source=frame.source,
                unknown_fields=(),
                unit_generations={uid: old_gen},
                group_slots=g_slots,
                group_generations=g_gens,
            ))

        # 2. Control group slot reuse / rotation
        for slot, old_gen, new_gen, reason in frame.rotated_group_slots:
            if new_gen > 0:
                gtrack = frame.group_tracks.get(slot)
                members = gtrack.member_unit_ids if gtrack is not None else ()
                u_gens = dict(gtrack.member_unit_generations) if gtrack is not None else {}
                ev = TaskEvent(
                    event_id=self._next_id("ev-group-reuse", obs.tick),
                    match_id=obs.match_id,
                    seat=obs.seat,
                    tick=obs.tick,
                    kind=EventKind.CUSTOM,
                    cause_key=f"group_slot_reused:{slot}:gen{old_gen}->{new_gen}",
                    subject_units=members,
                    payload={
                        "group_slot": slot,
                        "old_group_generation": old_gen,
                        "new_group_generation": new_gen,
                        "reason": reason,
                    },
                )
                out.append(AnnotatedEvent(
                    event=ev,
                    match_generation=frame.match_generation,
                    source=frame.source,
                    unknown_fields=(),
                    unit_generations=u_gens,
                    group_slots=(slot,),
                    group_generations={slot: new_gen},
                ))

        # 3. Seat-local threat records (under attack from explicit host threat signal)
        threat_victims: set[int] = set()
        for th in snapshot.threats:
            if th.tick > obs.tick:
                continue
            subjects = (th.victim_unit_id,) if th.victim_unit_id is not None else ()
            if th.victim_unit_id is not None:
                threat_victims.add(th.victim_unit_id)
            u_gens, g_slots, g_gens = self._unit_meta(frame, subjects)
            ev = TaskEvent(
                event_id=self._next_id("ev-threat", obs.tick),
                match_id=obs.match_id,
                seat=obs.seat,
                tick=obs.tick,
                kind=EventKind.UNDER_ATTACK,
                cause_key=(
                    f"under_attack:unit:{th.victim_unit_id}"
                    if th.victim_unit_id is not None
                    else "under_attack:seat"
                ),
                subject_units=subjects,
                payload={
                    "threat_tick": th.tick,
                    "attacker_seat": th.attacker_seat,
                    "attacker_kind": th.attacker_kind,
                },
            )
            out.append(AnnotatedEvent(
                event=ev,
                match_generation=frame.match_generation,
                source=th.source,
                unknown_fields=th.unknown_fields,
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
            ))

        # 4. Per-unit HP drop, explicit under_attack_flag, route_blocked, and progress stall
        for u in obs.own_units:
            raw = raw_own[u.unit_id]
            tr = frame.unit_tracks.get(u.unit_id)
            cur_gen = tr.unit_generation if tr is not None else 1
            prev_gen = self._prev_unit_gen.get(u.unit_id)
            same_gen = prev_gen == cur_gen

            u_gens, g_slots, g_gens = self._unit_meta(frame, (u.unit_id,))
            if same_gen and u.unit_id in self._prev_hp and u.hp < self._prev_hp[u.unit_id]:
                if u.unit_id not in threat_victims:
                    hp_loss = round(self._prev_hp[u.unit_id] - u.hp, 6)
                    ev = TaskEvent(
                        event_id=self._next_id("ev-hp-hit", obs.tick),
                        match_id=obs.match_id,
                        seat=obs.seat,
                        tick=obs.tick,
                        kind=EventKind.UNDER_ATTACK,
                        cause_key=f"under_attack:unit:{u.unit_id}",
                        subject_units=(u.unit_id,),
                        payload={"hp_loss": hp_loss, "unit_generation": cur_gen},
                    )
                    out.append(AnnotatedEvent(
                        event=ev,
                        match_generation=frame.match_generation,
                        source=ObservationSource.DERIVED_SEAT_LOCAL,
                        unknown_fields=("attacker_id", "attacker_kind"),
                        unit_generations=u_gens,
                        group_slots=g_slots,
                        group_generations=g_gens,
                    ))
            elif raw.under_attack_flag is True and u.unit_id not in threat_victims:
                ev = TaskEvent(
                    event_id=self._next_id("ev-uaf-hit", obs.tick),
                    match_id=obs.match_id,
                    seat=obs.seat,
                    tick=obs.tick,
                    kind=EventKind.UNDER_ATTACK,
                    cause_key=f"under_attack:unit:{u.unit_id}",
                    subject_units=(u.unit_id,),
                    payload={"unit_generation": cur_gen, "flag": True},
                )
                out.append(AnnotatedEvent(
                    event=ev,
                    match_generation=frame.match_generation,
                    source=raw.source,
                    unknown_fields=_norm_str_tuple((*raw.unknown_fields, "attacker_id")),
                    unit_generations=u_gens,
                    group_slots=g_slots,
                    group_generations=g_gens,
                ))

            # Route blocked & progress stalled (mobile units only)
            if not u.is_producer and u.hp > 0.0 and not u.inside:
                order_unknown = "order_verb" in raw.unknown_fields
                active_motion = (not order_unknown) and u.order_verb in ("move", "attack", "assault")
                moved = False
                if same_gen and u.unit_id in self._prev_pos:
                    prev_p = self._prev_pos[u.unit_id]
                    moved = math.hypot(u.pos[0] - prev_p[0], u.pos[1] - prev_p[1]) > self._move_epsilon

                # Check whether unit is already in combat/arrival proximity to its target/destination
                in_proximity = False
                if active_motion:
                    if u.order_verb == "attack" and u.order_target in vis_map:
                        t_pos = vis_map[u.order_target].pos
                        in_proximity = math.hypot(u.pos[0] - t_pos[0], u.pos[1] - t_pos[1]) <= self._combat_reach_margin
                    elif u.order_point is not None:
                        in_proximity = math.hypot(u.pos[0] - u.order_point[0], u.pos[1] - u.order_point[1]) <= 0.75

                if raw.path_blocked_flag is True:
                    self._blocked_units.add(u.unit_id)
                    ev = TaskEvent(
                        event_id=self._next_id("ev-route-blocked", obs.tick),
                        match_id=obs.match_id,
                        seat=obs.seat,
                        tick=obs.tick,
                        kind=EventKind.ROUTE_BLOCKED,
                        cause_key=f"route_blocked:unit:{u.unit_id}",
                        subject_units=(u.unit_id,),
                        payload={"unit_generation": cur_gen, "explicit_flag": True},
                    )
                    out.append(AnnotatedEvent(
                        event=ev,
                        match_generation=frame.match_generation,
                        source=raw.source,
                        unknown_fields=raw.unknown_fields,
                        unit_generations=u_gens,
                        group_slots=g_slots,
                        group_generations=g_gens,
                    ))
                elif active_motion and same_gen and not moved and not in_proximity:
                    ticks_stuck = self._no_move_ticks.get(u.unit_id, 0) + 1
                    self._no_move_ticks[u.unit_id] = ticks_stuck
                    if ticks_stuck == self._route_blocked_ticks:
                        self._blocked_units.add(u.unit_id)
                        ev = TaskEvent(
                            event_id=self._next_id("ev-route-blocked", obs.tick),
                            match_id=obs.match_id,
                            seat=obs.seat,
                            tick=obs.tick,
                            kind=EventKind.ROUTE_BLOCKED,
                            cause_key=f"route_blocked:unit:{u.unit_id}",
                            subject_units=(u.unit_id,),
                            payload={"unit_generation": cur_gen, "no_move_ticks": ticks_stuck},
                        )
                        out.append(AnnotatedEvent(
                            event=ev,
                            match_generation=frame.match_generation,
                            source=ObservationSource.DERIVED_SEAT_LOCAL,
                            unknown_fields=("engine_pathfinder_reason",),
                            unit_generations=u_gens,
                            group_slots=g_slots,
                            group_generations=g_gens,
                        ))
                    if ticks_stuck >= self._progress_stall_ticks and u.unit_id not in self._stalled_units:
                        self._stalled_units.add(u.unit_id)
                        ev = TaskEvent(
                            event_id=self._next_id("ev-progress-stalled", obs.tick),
                            match_id=obs.match_id,
                            seat=obs.seat,
                            tick=obs.tick,
                            kind=EventKind.PROGRESS_STALLED,
                            cause_key=f"progress_stalled:unit:{u.unit_id}",
                            subject_units=(u.unit_id,),
                            payload={"unit_generation": cur_gen, "stalled_ticks": ticks_stuck},
                        )
                        out.append(AnnotatedEvent(
                            event=ev,
                            match_generation=frame.match_generation,
                            source=ObservationSource.DERIVED_SEAT_LOCAL,
                            unknown_fields=("engine_pathfinder_reason",),
                            unit_generations=u_gens,
                            group_slots=g_slots,
                            group_generations=g_gens,
                        ))
                else:
                    if u.unit_id in self._blocked_units and (moved or raw.path_blocked_flag is False):
                        self._blocked_units.discard(u.unit_id)
                        ev = TaskEvent(
                            event_id=self._next_id("ev-route-cleared", obs.tick),
                            match_id=obs.match_id,
                            seat=obs.seat,
                            tick=obs.tick,
                            kind=EventKind.ROUTE_CLEARED,
                            cause_key=f"route_blocked:unit:{u.unit_id}",
                            subject_units=(u.unit_id,),
                            payload={"unit_generation": cur_gen},
                        )
                        out.append(AnnotatedEvent(
                            event=ev,
                            match_generation=frame.match_generation,
                            source=ObservationSource.DERIVED_SEAT_LOCAL,
                            unknown_fields=(),
                            unit_generations=u_gens,
                            group_slots=g_slots,
                            group_generations=g_gens,
                        ))
                    self._no_move_ticks[u.unit_id] = 0
                    self._stalled_units.discard(u.unit_id)

            self._prev_hp[u.unit_id] = u.hp
            self._prev_pos[u.unit_id] = u.pos
            self._prev_unit_gen[u.unit_id] = cur_gen

        # 5. Visible defense hazards detected / cleared (scoped strictly to affected units!)
        mobile_ids = tuple(u.unit_id for u in obs.own_units if not u.is_producer and u.hp > 0.0 and not u.inside)
        cur_hazards = set(obs.active_hazards)
        for haz in sorted(cur_hazards):
            affected = frame.hazard_units.get(haz, mobile_ids)
            u_gens_h, g_slots_h, g_gens_h = self._unit_meta(frame, affected)
            ev = TaskEvent(
                event_id=self._next_id("ev-hazard", obs.tick),
                match_id=obs.match_id,
                seat=obs.seat,
                tick=obs.tick,
                kind=EventKind.HAZARD_DETECTED,
                cause_key=haz,
                subject_units=affected,
                payload={"hazard": haz},
            )
            out.append(AnnotatedEvent(
                event=ev,
                match_generation=frame.match_generation,
                source=ObservationSource.DERIVED_SEAT_LOCAL,
                unknown_fields=("enemy_garrison", "enemy_techs"),
                unit_generations=u_gens_h,
                group_slots=g_slots_h,
                group_generations=g_gens_h,
            ))
        for clr in sorted(set(obs.cleared_causes)):
            if clr in self._prev_hazards or clr not in cur_hazards:
                affected_clr = mobile_ids
                if ":unit:" in clr:
                    suffix = clr.rsplit(":unit:", 1)[-1]
                    if suffix.isdigit():
                        affected_clr = (int(suffix),)
                u_gens_c, g_slots_c, g_gens_c = self._unit_meta(frame, affected_clr)
                ev = TaskEvent(
                    event_id=self._next_id("ev-hazard-cleared", obs.tick),
                    match_id=obs.match_id,
                    seat=obs.seat,
                    tick=obs.tick,
                    kind=EventKind.HAZARD_CLEARED,
                    cause_key=clr,
                    subject_units=affected_clr,
                    payload={"cleared": clr},
                )
                out.append(AnnotatedEvent(
                    event=ev,
                    match_generation=frame.match_generation,
                    source=ObservationSource.DERIVED_SEAT_LOCAL,
                    unknown_fields=(),
                    unit_generations=u_gens_c,
                    group_slots=g_slots_c,
                    group_generations=g_gens_c,
                ))
        self._prev_hazards = cur_hazards

        # 6. Tracked goal target visibility transitions (strictly seat-visible!)
        cur_vis_ids = set(vis_map)
        for g in tracked_goals:
            if g.target_contact_id is None:
                continue
            cid = g.target_contact_id
            u_gens_g, g_slots_g, g_gens_g = self._unit_meta(frame, g.preferred_units)
            if cid not in cur_vis_ids and cid in self._prev_visible_contact_ids:
                ev = TaskEvent(
                    event_id=self._next_id("ev-target-not-visible", obs.tick),
                    match_id=obs.match_id,
                    seat=obs.seat,
                    tick=obs.tick,
                    kind=EventKind.TARGET_NOT_VISIBLE,
                    cause_key=f"target_not_visible:{cid}",
                    subject_units=g.preferred_units,
                    goal_id=g.goal_id,
                    payload={"contact_id": cid, "in_memory": cid in mem_ids},
                )
                out.append(AnnotatedEvent(
                    event=ev,
                    match_generation=frame.match_generation,
                    source=ObservationSource.DERIVED_SEAT_LOCAL,
                    unknown_fields=("target_live_pos", "target_hp", "target_alive"),
                    unit_generations=u_gens_g,
                    group_slots=g_slots_g,
                    group_generations=g_gens_g,
                ))
            elif cid in cur_vis_ids and cid not in self._prev_visible_contact_ids and self._prev_visible_contact_ids:
                ev = TaskEvent(
                    event_id=self._next_id("ev-target-spotted", obs.tick),
                    match_id=obs.match_id,
                    seat=obs.seat,
                    tick=obs.tick,
                    kind=EventKind.TARGET_SPOTTED,
                    cause_key=f"target_spotted:{cid}",
                    subject_units=g.preferred_units,
                    goal_id=g.goal_id,
                    payload={"contact_id": cid},
                )
                out.append(AnnotatedEvent(
                    event=ev,
                    match_generation=frame.match_generation,
                    source=frame.contact_sources.get(cid, frame.source),
                    unknown_fields=frame.contact_unknown_fields.get(cid, ("enemy_garrison", "enemy_techs")),
                    unit_generations=u_gens_g,
                    group_slots=g_slots_g,
                    group_generations=g_gens_g,
                ))
        self._prev_visible_contact_ids = cur_vis_ids
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_blocked_ticks": self._route_blocked_ticks,
            "progress_stall_ticks": self._progress_stall_ticks,
            "move_epsilon": self._move_epsilon,
            "combat_reach_margin": self._combat_reach_margin,
            "seq": self._seq,
            "prev_hp": {str(k): v for k, v in sorted(self._prev_hp.items())},
            "prev_pos": {str(k): list(v) for k, v in sorted(self._prev_pos.items())},
            "prev_unit_gen": {str(k): v for k, v in sorted(self._prev_unit_gen.items())},
            "no_move_ticks": {str(k): v for k, v in sorted(self._no_move_ticks.items())},
            "blocked_units": sorted(self._blocked_units),
            "stalled_units": sorted(self._stalled_units),
            "prev_hazards": sorted(self._prev_hazards),
            "prev_visible_contact_ids": sorted(self._prev_visible_contact_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HostEventExtractor:
        _require(isinstance(data, dict), "HostEventExtractor must be dict")
        _require(set(data) == {
            "route_blocked_ticks", "progress_stall_ticks", "move_epsilon", "combat_reach_margin",
            "seq", "prev_hp", "prev_pos", "prev_unit_gen", "no_move_ticks",
            "blocked_units", "stalled_units", "prev_hazards", "prev_visible_contact_ids",
        }, "invalid HostEventExtractor keys")
        ex = cls(
            route_blocked_ticks=data["route_blocked_ticks"],
            progress_stall_ticks=data["progress_stall_ticks"],
            move_epsilon=data["move_epsilon"],
            combat_reach_margin=data["combat_reach_margin"],
        )
        _require(_is_int(data["seq"]) and data["seq"] >= 0, "invalid extractor seq")
        ex._seq = data["seq"]
        ex._prev_hp = {int(k): float(v) for k, v in data["prev_hp"].items()}
        ex._prev_pos = {int(k): (float(v[0]), float(v[1])) for k, v in data["prev_pos"].items()}
        ex._prev_unit_gen = {int(k): int(v) for k, v in data["prev_unit_gen"].items()}
        ex._no_move_ticks = {int(k): int(v) for k, v in data["no_move_ticks"].items()}
        ex._blocked_units = {int(x) for x in data["blocked_units"]}
        ex._stalled_units = {int(x) for x in data["stalled_units"]}
        ex._prev_hazards = set(data["prev_hazards"])
        ex._prev_visible_contact_ids = {int(x) for x in data["prev_visible_contact_ids"]}
        return ex


@dataclass(slots=True)
class TrackedCommand:
    """One command registered for strict post-order readback correlation."""
    command_id: str
    origin: str  # "base_controller" | "shadow_candidate" | "external_host_test"
    dispatched_to_host: bool
    match_id: str
    match_generation: int
    seat: int
    sent_tick: int
    expires_tick: int | None
    unit_id: int
    unit_generation: int
    lease_kind: LeaseKind
    expected_order: UnitOrderSpec
    group_slot: int | None = None
    group_generation: int | None = None
    lease_id: int | None = None
    lease_grant_seq: int | None = None
    command_seq: int = 0
    action_id: str | None = None
    pre_order_queue: tuple[str, ...] = ()
    status: CorrelationStatus = CorrelationStatus.PENDING
    status_reason: str = "awaiting_real_readback"
    proven_tick: int | None = None
    proven_readback_id: str | None = None
    revoked_readback_ids: tuple[str, ...] = ()
    revoked_proven_readback_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(isinstance(self.command_id, str) and bool(self.command_id.strip()),
                 "invalid command_id")
        _require(self.origin in ("base_controller", "shadow_candidate", "external_host_test"),
                 f"invalid command origin: {self.origin!r}")
        _require(isinstance(self.dispatched_to_host, bool), "dispatched_to_host must be bool")
        if self.origin == "shadow_candidate":
            _require(not self.dispatched_to_host,
                     "shadow_candidate command MUST NEVER have dispatched_to_host=True")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.match_generation) and self.match_generation >= 1,
                 "invalid match_generation")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.sent_tick) and self.sent_tick >= 0, "invalid sent_tick")
        if self.expires_tick is not None:
            _require(_is_int(self.expires_tick) and self.expires_tick > self.sent_tick,
                     "invalid expires_tick")
        _require(_is_int(self.unit_id) and self.unit_id >= 0, "invalid unit_id")
        _require(_is_int(self.unit_generation) and self.unit_generation >= 1,
                 "invalid unit_generation")
        _require(isinstance(self.lease_kind, LeaseKind), "invalid lease_kind")
        _require(isinstance(self.expected_order, UnitOrderSpec), "invalid expected_order")
        _require(self.expected_order.unit_id == self.unit_id, "order unit_id mismatch")
        if self.group_slot is not None:
            _require(
                _is_int(self.group_slot)
                and PER_GROUP_SLOT_MIN <= self.group_slot <= PER_GROUP_SLOT_MAX,
                "invalid group_slot",
            )
            _require(_is_int(self.group_generation) and self.group_generation >= 1,
                     "group_slot requires valid group_generation")
        else:
            _require(self.group_generation is None, "group_generation requires group_slot")
        if self.lease_id is not None or self.lease_grant_seq is not None:
            _require(
                _is_int(self.lease_id) and self.lease_id > 0
                and _is_int(self.lease_grant_seq) and self.lease_grant_seq > 0,
                "lease_id and lease_grant_seq must both be positive ints when set",
            )
        _require(_is_int(self.command_seq) and self.command_seq >= 0, "invalid command_seq")
        if self.action_id is not None:
            _require(isinstance(self.action_id, str) and bool(self.action_id.strip()),
                     "invalid action_id")
        _require(isinstance(self.status, CorrelationStatus), "invalid correlation status")
        _require(isinstance(self.status_reason, str), "invalid status_reason")
        rev_rids = tuple(self.revoked_readback_ids)
        _require(
            all(isinstance(x, str) and bool(x.strip()) for x in rev_rids)
            and len(set(rev_rids)) == len(rev_rids),
            "invalid revoked_readback_ids",
        )
        self.revoked_readback_ids = tuple(sorted(rev_rids))
        rev_proven = tuple(self.revoked_proven_readback_ids)
        _require(
            all(isinstance(x, str) and bool(x.strip()) for x in rev_proven)
            and len(set(rev_proven)) == len(rev_proven),
            "invalid revoked_proven_readback_ids",
        )
        self.revoked_proven_readback_ids = tuple(sorted(rev_proven))
        _require(
            set(self.revoked_proven_readback_ids).issubset(set(self.revoked_readback_ids)),
            "revoked_proven_readback_ids must be subset of revoked_readback_ids",
        )
        _require(
            len(self.revoked_proven_readback_ids) <= 1,
            "TrackedCommand can hold at most one revoked_proven_readback_id",
        )
        if not self.dispatched_to_host:
            _require(
                self.status in (CorrelationStatus.PENDING, CorrelationStatus.UNKNOWN),
                "undispatched command MUST NEVER have proven correlation status",
            )
            _require(
                self.proven_tick is None and self.proven_readback_id is None,
                "undispatched command MUST NOT carry proven_tick or proven_readback_id",
            )
            _require(
                not self.revoked_readback_ids and not self.revoked_proven_readback_ids,
                "undispatched command MUST NOT carry revoked_readback_ids",
            )
        if self.status in (CorrelationStatus.PROVEN_EFFECTIVE, CorrelationStatus.PROVEN_REJECTED):
            _require(
                self.dispatched_to_host and self.origin != "shadow_candidate",
                "only dispatched non-shadow commands may be proven",
            )
            _require(
                _is_int(self.proven_tick) and self.proven_tick > self.sent_tick,
                "proven command requires strictly post-order proven_tick",
            )
            if self.expires_tick is not None:
                _require(self.proven_tick < self.expires_tick,
                         "proven_tick cannot be at or after expires_tick")
            _require(
                isinstance(self.proven_readback_id, str) and bool(self.proven_readback_id.strip()),
                "proven command requires proven_readback_id",
            )
            _require(
                not self.revoked_readback_ids and not self.revoked_proven_readback_ids,
                "proven command cannot carry revoked_readback_ids",
            )
        elif self.status == CorrelationStatus.PROVEN_RELEASED:
            raise ValueError("TrackedCommand cannot carry PROVEN_RELEASED status")
        elif self.status == CorrelationStatus.PENDING:
            _require(
                self.proven_tick is None and self.proven_readback_id is None,
                "pending command cannot carry proven_tick or proven_readback_id",
            )
            _require(
                not self.revoked_readback_ids and not self.revoked_proven_readback_ids,
                "pending command cannot carry revoked_readback_ids",
            )
        else:
            if self.status_reason in _REVOCATION_REASONS:
                _require(
                    self.proven_tick is None and self.proven_readback_id is None,
                    "revoked command cannot retain proven_tick or proven_readback_id",
                )
                _require(
                    bool(self.revoked_readback_ids),
                    "revoked command requires non-empty revoked_readback_ids",
                )
                if (
                    self.status_reason == "duplicate_or_conflicting_readback"
                    and self.revoked_proven_readback_ids
                ):
                    _require(
                        len(self.revoked_readback_ids) >= 2,
                        "duplicate_or_conflicting_readback command with revoked proof requires distinct conflicting readback_id",
                    )
            else:
                _require(
                    not self.revoked_readback_ids and not self.revoked_proven_readback_ids,
                    "non-revoked UNKNOWN command cannot carry revoked_readback_ids",
                )
                if self.proven_tick is not None:
                    _require(_is_int(self.proven_tick) and self.proven_tick >= 0, "invalid proven_tick")
                if self.proven_readback_id is not None:
                    _require(isinstance(self.proven_readback_id, str) and bool(self.proven_readback_id.strip()),
                             "invalid proven_readback_id")
        self.pre_order_queue = tuple(self.pre_order_queue)

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "origin": self.origin,
            "dispatched_to_host": self.dispatched_to_host,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "sent_tick": self.sent_tick,
            "expires_tick": self.expires_tick,
            "unit_id": self.unit_id,
            "unit_generation": self.unit_generation,
            "lease_kind": self.lease_kind.value,
            "expected_order": self.expected_order.to_dict(),
            "group_slot": self.group_slot,
            "group_generation": self.group_generation,
            "lease_id": self.lease_id,
            "lease_grant_seq": self.lease_grant_seq,
            "command_seq": self.command_seq,
            "action_id": self.action_id,
            "pre_order_queue": list(self.pre_order_queue),
            "status": self.status.value,
            "status_reason": self.status_reason,
            "proven_tick": self.proven_tick,
            "proven_readback_id": self.proven_readback_id,
            "revoked_readback_ids": list(self.revoked_readback_ids),
            "revoked_proven_readback_ids": list(self.revoked_proven_readback_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackedCommand:
        _require(isinstance(data, dict), "TrackedCommand must be dict")
        _require(set(data) == {
            "command_id", "origin", "dispatched_to_host", "match_id", "match_generation",
            "seat", "sent_tick", "expires_tick", "unit_id", "unit_generation", "lease_kind",
            "expected_order", "group_slot", "group_generation", "lease_id", "lease_grant_seq",
            "command_seq", "action_id", "pre_order_queue", "status", "status_reason",
            "proven_tick", "proven_readback_id", "revoked_readback_ids",
            "revoked_proven_readback_ids",
        }, "invalid TrackedCommand keys")
        _require(isinstance(data["pre_order_queue"], list), "pre_order_queue must be list")
        _require(isinstance(data["revoked_readback_ids"], list), "revoked_readback_ids must be list")
        _require(
            isinstance(data["revoked_proven_readback_ids"], list),
            "revoked_proven_readback_ids must be list",
        )
        return cls(
            command_id=data["command_id"],
            origin=data["origin"],
            dispatched_to_host=data["dispatched_to_host"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            sent_tick=data["sent_tick"],
            expires_tick=data["expires_tick"],
            unit_id=data["unit_id"],
            unit_generation=data["unit_generation"],
            lease_kind=LeaseKind(data["lease_kind"]),
            expected_order=UnitOrderSpec.from_dict(data["expected_order"]),
            group_slot=data["group_slot"],
            group_generation=data["group_generation"],
            lease_id=data["lease_id"],
            lease_grant_seq=data["lease_grant_seq"],
            command_seq=data["command_seq"],
            action_id=data["action_id"],
            pre_order_queue=tuple(data["pre_order_queue"]),
            status=CorrelationStatus(data["status"]),
            status_reason=data["status_reason"],
            proven_tick=data["proven_tick"],
            proven_readback_id=data["proven_readback_id"],
            revoked_readback_ids=tuple(data["revoked_readback_ids"]),
            revoked_proven_readback_ids=tuple(data["revoked_proven_readback_ids"]),
        )


@dataclass(frozen=True, slots=True)
class ReadbackEvidence:
    """One readback or non-readback signal evaluated by ``ReadbackCorrelator``.

    ONLY ``source_kind == ReadbackSourceKind.REAL_HOST_READBACK`` can prove command
    effectiveness. ``COMMAND_ISSUED_ONLY``, ``RULE_FIRED_ONLY``, ``XS_ACK_ONLY``,
    ``SYNC_SURROGATE_REPLY``, and ``MISSING`` MUST ALWAYS resolve to ``UNKNOWN``.
    """
    readback_id: str
    source_kind: ReadbackSourceKind
    match_id: str
    match_generation: int
    seat: int
    tick: int
    unit_id: int | None = None
    unit_generation: int | None = None
    group_slot: int | None = None
    group_generation: int | None = None
    command_id: str | None = None
    lease_id: int | None = None
    lease_grant_seq: int | None = None
    command_seq: int | None = None
    action_id: str | None = None
    observed_order: UnitOrderSpec | None = None
    observed_queue: tuple[str, ...] | None = None
    cancel_refund_confirmed: bool = False
    explicit_rejection_reason: str = ""
    explicit_release_reason: str = ""
    unknown_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(isinstance(self.readback_id, str) and bool(self.readback_id.strip()),
                 "invalid readback_id")
        _require(isinstance(self.source_kind, ReadbackSourceKind), "invalid source_kind")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.match_generation) and self.match_generation >= 1,
                 "invalid match_generation")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid readback tick")
        if self.unit_id is not None:
            _require(_is_int(self.unit_id) and self.unit_id >= 0, "invalid unit_id")
        if self.unit_generation is not None:
            _require(_is_int(self.unit_generation) and self.unit_generation >= 1,
                     "invalid unit_generation")
        if self.group_slot is not None:
            _require(PER_GROUP_SLOT_MIN <= self.group_slot <= PER_GROUP_SLOT_MAX,
                     "invalid group_slot")
        if self.group_generation is not None:
            _require(_is_int(self.group_generation) and self.group_generation >= 1,
                     "invalid group_generation")
        if self.observed_queue is not None:
            q = tuple(self.observed_queue)
            _require(all(isinstance(x, str) for x in q), "observed_queue must be str tuple")
            object.__setattr__(self, "observed_queue", q)
        _require(isinstance(self.cancel_refund_confirmed, bool), "cancel_refund_confirmed must be bool")
        object.__setattr__(self, "unknown_fields", _norm_str_tuple(self.unknown_fields))


@dataclass(frozen=True, slots=True)
class ReadbackCorrelationRecord:
    """Audit log entry recording one command-to-readback correlation decision."""
    correlation_id: str
    match_id: str
    match_generation: int
    seat: int
    tick: int
    command_id: str | None
    command_origin: str | None
    readback_id: str | None
    source_kind: ReadbackSourceKind
    unit_id: int | None
    unit_generation: int | None
    group_slot: int | None
    group_generation: int | None
    lease_id: int | None
    lease_grant_seq: int | None
    command_seq: int
    status: CorrelationStatus
    reason: str
    emitted_host_receipt: bool
    host_receipt_status: str | None = None
    readback_latency_ticks: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "tick": self.tick,
            "command_id": self.command_id,
            "command_origin": self.command_origin,
            "readback_id": self.readback_id,
            "source_kind": self.source_kind.value,
            "unit_id": self.unit_id,
            "unit_generation": self.unit_generation,
            "group_slot": self.group_slot,
            "group_generation": self.group_generation,
            "lease_id": self.lease_id,
            "lease_grant_seq": self.lease_grant_seq,
            "command_seq": self.command_seq,
            "status": self.status.value,
            "reason": self.reason,
            "emitted_host_receipt": self.emitted_host_receipt,
            "host_receipt_status": self.host_receipt_status,
            "readback_latency_ticks": self.readback_latency_ticks,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReadbackCorrelationRecord:
        _require(isinstance(data, dict), "ReadbackCorrelationRecord must be dict")
        _require(set(data) == {
            "correlation_id", "match_id", "match_generation", "seat", "tick",
            "command_id", "command_origin", "readback_id", "source_kind",
            "unit_id", "unit_generation", "group_slot", "group_generation",
            "lease_id", "lease_grant_seq", "command_seq", "status", "reason",
            "emitted_host_receipt", "host_receipt_status", "readback_latency_ticks",
        }, "invalid ReadbackCorrelationRecord keys")
        _require(isinstance(data["correlation_id"], str) and bool(data["correlation_id"].strip()),
                 "invalid correlation_id")
        _require(isinstance(data["match_id"], str) and bool(data["match_id"].strip()),
                 "invalid match_id")
        _require(_is_int(data["match_generation"]) and data["match_generation"] >= 1,
                 "invalid match_generation")
        _require(_is_int(data["seat"]) and data["seat"] >= 0, "invalid seat")
        _require(_is_int(data["tick"]) and data["tick"] >= 0, "invalid tick")
        _require(_is_int(data["command_seq"]) and data["command_seq"] >= 0, "invalid command_seq")
        _require(isinstance(data["reason"], str), "invalid reason")
        _require(isinstance(data["emitted_host_receipt"], bool), "invalid emitted_host_receipt")
        cid = data["command_id"]
        _require(cid is None or (isinstance(cid, str) and bool(cid.strip())), "invalid command_id")
        rid = data["readback_id"]
        _require(rid is None or (isinstance(rid, str) and bool(rid.strip())), "invalid readback_id")
        uid = data["unit_id"]
        _require(uid is None or (_is_int(uid) and uid >= 0), "invalid unit_id")
        ugen = data["unit_generation"]
        _require(ugen is None or (_is_int(ugen) and ugen >= 1), "invalid unit_generation")
        gslot = data["group_slot"]
        _require(
            gslot is None or (_is_int(gslot) and PER_GROUP_SLOT_MIN <= gslot <= PER_GROUP_SLOT_MAX),
            "invalid group_slot",
        )
        ggen = data["group_generation"]
        _require(ggen is None or (_is_int(ggen) and ggen >= 1), "invalid group_generation")
        lid = data["lease_id"]
        _require(lid is None or _is_int(lid), "invalid lease_id")
        lgs = data["lease_grant_seq"]
        _require(lgs is None or _is_int(lgs), "invalid lease_grant_seq")
        lat = data["readback_latency_ticks"]
        _require(lat is None or (_is_int(lat) and lat >= 0), "invalid readback_latency_ticks")
        sk = ReadbackSourceKind(data["source_kind"])
        st = CorrelationStatus(data["status"])
        origin = data["command_origin"]
        if origin is not None:
            _require(origin in ("base_controller", "shadow_candidate", "external_host_test"),
                     "invalid command_origin")
        hrs = data["host_receipt_status"]
        if data["emitted_host_receipt"]:
            _require(isinstance(hrs, str) and hrs in {r.value for r in ReceiptStatus},
                     "emitted_host_receipt requires valid host_receipt_status")
        else:
            _require(hrs is None, "host_receipt_status must be None when emitted_host_receipt=False")
        if origin == "shadow_candidate":
            _require(
                st == CorrelationStatus.UNKNOWN and not data["emitted_host_receipt"],
                "shadow_candidate correlation record must stay UNKNOWN without receipt",
            )
        if st == CorrelationStatus.PROVEN_EFFECTIVE:
            _require(
                sk == ReadbackSourceKind.REAL_HOST_READBACK and origin != "shadow_candidate",
                "PROVEN_EFFECTIVE record requires real_host_readback and non-shadow origin",
            )
        return cls(
            correlation_id=data["correlation_id"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            tick=data["tick"],
            command_id=data["command_id"],
            command_origin=origin,
            readback_id=data["readback_id"],
            source_kind=sk,
            unit_id=data["unit_id"],
            unit_generation=data["unit_generation"],
            group_slot=data["group_slot"],
            group_generation=data["group_generation"],
            lease_id=data["lease_id"],
            lease_grant_seq=data["lease_grant_seq"],
            command_seq=data["command_seq"],
            status=st,
            reason=data["reason"],
            emitted_host_receipt=data["emitted_host_receipt"],
            host_receipt_status=hrs,
            readback_latency_ticks=data["readback_latency_ticks"],
        )


def _readback_payload_digest(ev: ReadbackEvidence) -> str:
    """Canonical digest of all semantic fields of a ReadbackEvidence record."""
    return canonical_digest({
        "readback_id": ev.readback_id,
        "source_kind": ev.source_kind.value,
        "match_id": ev.match_id,
        "match_generation": ev.match_generation,
        "seat": ev.seat,
        "tick": ev.tick,
        "unit_id": ev.unit_id,
        "unit_generation": ev.unit_generation,
        "group_slot": ev.group_slot,
        "group_generation": ev.group_generation,
        "command_id": ev.command_id,
        "lease_id": ev.lease_id,
        "lease_grant_seq": ev.lease_grant_seq,
        "command_seq": ev.command_seq,
        "action_id": ev.action_id,
        "observed_order": ev.observed_order.to_dict() if ev.observed_order is not None else None,
        "observed_queue": list(ev.observed_queue) if ev.observed_queue is not None else None,
        "cancel_refund_confirmed": ev.cancel_refund_confirmed,
        "explicit_rejection_reason": ev.explicit_rejection_reason,
        "explicit_release_reason": ev.explicit_release_reason,
        "unknown_fields": list(ev.unknown_fields),
    })


_CONFLICTED_READBACK_DIGEST = "<CONFLICTED>"
_REVOCATION_REASONS = frozenset((
    "conflicting_duplicate_readback_id",
    "duplicate_or_conflicting_readback",
))


def _queue_readback_proves_order(
    pre_queue: tuple[str, ...],
    expected: UnitOrderSpec,
    observed_queue: tuple[str, ...],
    *,
    cancel_refund_confirmed: bool,
) -> tuple[bool, str]:
    """Verify whether a real queue readback unambiguously proves a train/research/cancel order."""
    if expected.verb in ("train", "research"):
        item = expected.item
        # Exact append without prefix completion
        if observed_queue == pre_queue + (item,):
            return True, "queue_appended_exact"
        # Prefix completion + exact append: len(observed) <= len(pre) + 1, tail is item,
        # and observed[:-1] is a suffix of pre_queue with at least one newly added occurrence.
        if (
            observed_queue
            and observed_queue[-1] == item
            and len(observed_queue) <= len(pre_queue) + 1
        ):
            prefix_len = len(observed_queue) - 1
            if prefix_len == 0:
                # Only provable if pre_queue had item count < observed or pre_queue was empty/completed
                if not pre_queue:
                    return True, "queue_started_from_empty"
                # If pre_queue ended with the same item, we cannot distinguish completion from new enqueue!
                if pre_queue[-1] != item:
                    return True, "queue_prefix_completed_and_appended"
                return False, "ambiguous_queue_same_item_prefix_completion"
            if pre_queue[len(pre_queue) - prefix_len:] == observed_queue[:-1]:
                # Check if pre_queue itself could have naturally shrunk to observed_queue
                if len(observed_queue) <= len(pre_queue) and pre_queue[len(pre_queue) - len(observed_queue):] == observed_queue:
                    return False, "ambiguous_queue_could_be_natural_completion"
                return True, "queue_prefix_completed_and_appended"
        return False, "queue_state_does_not_prove_enqueue"

    if expected.verb == "cancel":
        if not pre_queue:
            return False, "cancel_on_empty_pre_queue"
        if observed_queue != pre_queue[1:]:
            return False, "queue_state_does_not_match_cancel"
        if not cancel_refund_confirmed:
            # Natural completion of queue head produces the exact same queue suffix!
            return False, "ambiguous_queue_head_removal_without_refund_proof"
        return True, "queue_cancel_proven_with_refund"

    return False, f"unsupported_queue_verb:{expected.verb}"


class ReadbackCorrelator:
    """Strict command-to-readback correlator: proves execution ONLY on real readback evidence.

    Never promotes ``COMMAND_ISSUED_ONLY``, ``RULE_FIRED_ONLY``, ``XS_ACK_ONLY``,
    ``SYNC_SURROGATE_REPLY``, ``OFFLINE_SIMULATOR_OBSERVATION``, ``DERIVED_SEAT_OBSERVATION``,
    ``UNKNOWN_SOURCE``, ``MISSING``, unexecuted ``shadow_candidate`` commands, missing
    required identity fields, same-tick echoes, expired reception windows, or hosts lacking
    live execution proof capability to ``PROVEN_EFFECTIVE``.
    """

    def __init__(
        self,
        match_id: str,
        seat: int,
        *,
        max_readback_delay_ticks: int = 2,
        max_seen_readback_ids: int = 512,
        host_can_prove_real_execution: bool | None = None,
        host_profile: str | None = None,
    ) -> None:
        _require(isinstance(match_id, str) and bool(match_id.strip()), "invalid match_id")
        _require(_is_int(seat) and seat >= 0, "invalid seat")
        _require(_is_int(max_readback_delay_ticks) and max_readback_delay_ticks >= 0,
                 "invalid max_readback_delay_ticks")
        _require(_is_int(max_seen_readback_ids) and max_seen_readback_ids > 0,
                 "invalid max_seen_readback_ids")
        if host_profile is not None:
            cap = build_host_capability_report(host_profile)
            cap_can_prove = bool(cap.live_verified and cap.can_prove_real_execution)
            if host_can_prove_real_execution is not None:
                _require(isinstance(host_can_prove_real_execution, bool),
                         "host_can_prove_real_execution must be bool")
                _require(
                    not (host_can_prove_real_execution and not cap_can_prove),
                    f"host_profile {host_profile!r} cannot prove real execution",
                )
            effective_can_prove = cap_can_prove
        else:
            if host_can_prove_real_execution is None:
                effective_can_prove = True
            else:
                _require(isinstance(host_can_prove_real_execution, bool),
                         "host_can_prove_real_execution must be bool")
                effective_can_prove = host_can_prove_real_execution

        self._match_id = match_id
        self._seat = seat
        self._match_generation = 1
        self._max_delay = max_readback_delay_ticks
        self._max_seen = max_seen_readback_ids
        self._host_profile = host_profile
        self._host_can_prove_real_execution = effective_can_prove
        self._last_obs_tick: int | None = None
        self._corr_seq = 0
        self._rcpt_seq = 0
        self._commands: dict[str, TrackedCommand] = {}
        self._seen_readback_ids: list[str] = []
        self._seen_readback_set: set[str] = set()
        self._seen_readback_digests: dict[str, str] = {}
        self._seen_readback_cmds: dict[str, str] = {}
        # Match-lifetime set of conflicted/revoked readback IDs and per-ID auditable
        # command/proof associations: NEVER evicted by ``max_seen_readback_ids`` cache
        # capacity within the same match/seat lifecycle.
        self._revoked_readback_ids: set[str] = set()
        self._revoked_readback_links: dict[str, dict[str, Any]] = {}

    @property
    def match_id(self) -> str:
        return self._match_id

    @property
    def seat(self) -> int:
        return self._seat

    @property
    def match_generation(self) -> int:
        return self._match_generation

    @property
    def host_profile(self) -> str | None:
        return self._host_profile

    @property
    def host_can_prove_real_execution(self) -> bool:
        return self._host_can_prove_real_execution

    @property
    def last_obs_tick(self) -> int | None:
        return self._last_obs_tick

    @property
    def max_delay(self) -> int:
        return self._max_delay

    @property
    def max_seen(self) -> int:
        return self._max_seen

    @property
    def corr_seq(self) -> int:
        return self._corr_seq

    @property
    def rcpt_seq(self) -> int:
        return self._rcpt_seq

    @property
    def seen_readback_ids(self) -> tuple[str, ...]:
        return tuple(self._seen_readback_ids)

    @property
    def revoked_readback_ids(self) -> frozenset[str]:
        return frozenset(self._revoked_readback_ids)

    @property
    def revoked_readback_links(self) -> dict[str, dict[str, Any]]:
        return {
            rid: {
                "command_ids": sorted(link["command_ids"]),
                "proven_command_id": link["proven_command_id"],
                "reasons": sorted(link["reasons"]),
            }
            for rid, link in sorted(self._revoked_readback_links.items())
        }

    def get_command(self, command_id: str) -> TrackedCommand | None:
        return self._commands.get(command_id)

    def commands(self) -> dict[str, TrackedCommand]:
        return dict(self._commands)

    def reset_for_new_match(self, new_match_id: str, match_generation: int) -> None:
        _require(isinstance(new_match_id, str) and bool(new_match_id.strip()),
                 "invalid new_match_id")
        _require(_is_int(match_generation) and match_generation >= 1, "invalid match_generation")
        self._match_id = new_match_id
        self._match_generation = match_generation
        self._last_obs_tick = None
        self._commands.clear()
        self._seen_readback_ids.clear()
        self._seen_readback_set.clear()
        self._seen_readback_digests.clear()
        self._seen_readback_cmds.clear()
        self._revoked_readback_ids.clear()
        self._revoked_readback_links.clear()

    def _next_corr_id(self) -> str:
        self._corr_seq += 1
        return f"corr-{self._seat}-{self._corr_seq}"

    def _next_rcpt_id(self) -> str:
        self._rcpt_seq += 1
        return f"hrcpt-{self._seat}-{self._rcpt_seq}"

    def _revoke_readback_id(
        self,
        readback_id: str,
        *,
        reason: str,
        command: TrackedCommand | None = None,
        was_proven_id: bool = False,
    ) -> None:
        _require(isinstance(readback_id, str) and bool(readback_id.strip()), "invalid readback_id")
        _require(reason in _REVOCATION_REASONS, f"invalid revocation reason: {reason!r}")
        self._revoked_readback_ids.add(readback_id)
        if readback_id in self._seen_readback_set:
            self._seen_readback_digests[readback_id] = _CONFLICTED_READBACK_DIGEST
        link = self._revoked_readback_links.get(readback_id)
        if link is None:
            link = {
                "command_ids": set(),
                "proven_command_id": None,
                "reasons": set(),
            }
            self._revoked_readback_links[readback_id] = link
        link["reasons"].add(reason)
        if command is not None and command.dispatched_to_host:
            link["command_ids"].add(command.command_id)
            if readback_id not in command.revoked_readback_ids:
                command.revoked_readback_ids = tuple(
                    sorted(set(command.revoked_readback_ids) | {readback_id})
                )
            if was_proven_id:
                _require(
                    link["proven_command_id"] in (None, command.command_id),
                    "revoked readback_id cannot belong to two proven commands",
                )
                link["proven_command_id"] = command.command_id
                if readback_id not in command.revoked_proven_readback_ids:
                    command.revoked_proven_readback_ids = tuple(
                        sorted(set(command.revoked_proven_readback_ids) | {readback_id})
                    )

    def _remember_readback_id(
        self,
        readback_id: str,
        payload_digest: str,
        *,
        command_id: str | None = None,
    ) -> None:
        if readback_id not in self._seen_readback_set:
            self._seen_readback_ids.append(readback_id)
            self._seen_readback_set.add(readback_id)
        self._seen_readback_digests[readback_id] = payload_digest
        if command_id is not None:
            self._seen_readback_cmds[readback_id] = command_id
        if payload_digest == _CONFLICTED_READBACK_DIGEST:
            self._revoke_readback_id(
                readback_id,
                reason="conflicting_duplicate_readback_id",
            )
        while len(self._seen_readback_ids) > self._max_seen:
            oldest = self._seen_readback_ids.pop(0)
            self._seen_readback_set.discard(oldest)
            self._seen_readback_digests.pop(oldest, None)
            self._seen_readback_cmds.pop(oldest, None)

    def register_command(self, cmd: TrackedCommand) -> ReadbackCorrelationRecord | None:
        """Register a tracked command.

        If ``cmd.dispatched_to_host`` is False (e.g. an unexecuted shadow candidate),
        immediately marks it ``UNKNOWN`` (never proven effective) and returns an audit record.
        """
        _require(isinstance(cmd, TrackedCommand), "expected TrackedCommand")
        _require(cmd.seat == self._seat, "cross-seat command rejected")
        _require(cmd.match_id == self._match_id and cmd.match_generation == self._match_generation,
                 "cross-match command rejected")
        _require(cmd.command_id not in self._commands, f"duplicate command_id {cmd.command_id!r}")
        _require(
            not cmd.revoked_readback_ids and not cmd.revoked_proven_readback_ids,
            "newly registered command cannot carry revoked_readback_ids",
        )
        if not self._host_can_prove_real_execution:
            _require(
                cmd.status in (CorrelationStatus.PENDING, CorrelationStatus.UNKNOWN),
                "offline host correlator cannot register already-proven command",
            )
        self._commands[cmd.command_id] = cmd
        if not cmd.dispatched_to_host:
            cmd.status = CorrelationStatus.UNKNOWN
            cmd.status_reason = "shadow_candidate_not_executed_on_host"
            cmd.proven_tick = None
            cmd.proven_readback_id = None
            return ReadbackCorrelationRecord(
                correlation_id=self._next_corr_id(),
                match_id=self._match_id,
                match_generation=self._match_generation,
                seat=self._seat,
                tick=cmd.sent_tick,
                command_id=cmd.command_id,
                command_origin=cmd.origin,
                readback_id=None,
                source_kind=ReadbackSourceKind.MISSING,
                unit_id=cmd.unit_id,
                unit_generation=cmd.unit_generation,
                group_slot=cmd.group_slot,
                group_generation=cmd.group_generation,
                lease_id=cmd.lease_id,
                lease_grant_seq=cmd.lease_grant_seq,
                command_seq=cmd.command_seq,
                status=CorrelationStatus.UNKNOWN,
                reason="shadow_candidate_not_executed_on_host",
                emitted_host_receipt=False,
                host_receipt_status=None,
            )
        return None

    def _emit_receipt(
        self,
        cmd: TrackedCommand,
        *,
        tick: int,
        status: ReceiptStatus,
        reason: str,
    ) -> HostReceipt | None:
        if cmd.lease_id is None or cmd.lease_grant_seq is None:
            return None
        is_lifecycle = status in (ReceiptStatus.RELEASED, ReceiptStatus.REVOKED)
        return HostReceipt(
            receipt_id=self._next_rcpt_id(),
            match_id=self._match_id,
            seat=self._seat,
            tick=tick,
            lease_id=cmd.lease_id,
            lease_grant_seq=cmd.lease_grant_seq,
            command_seq=0 if is_lifecycle else cmd.command_seq,
            status=status,
            unit_id=None if is_lifecycle else cmd.unit_id,
            order_verb="" if is_lifecycle else cmd.expected_order.verb,
            reason=reason,
            action_id=None if is_lifecycle else cmd.action_id,
        )

    def _match_command(
        self,
        ev: ReadbackEvidence,
        *,
        allow_already_decided: bool = True,
    ) -> tuple[TrackedCommand | None, str]:
        if ev.command_id is not None:
            cmd = self._commands.get(ev.command_id)
            if cmd is None:
                return None, "unknown_command_id"
            return cmd, ""

        has_exact_lease_key = (
            ev.lease_id is not None
            and ev.lease_grant_seq is not None
            and ev.command_seq is not None
        )
        candidates: list[TrackedCommand] = []
        for cmd in self._commands.values():
            if not cmd.dispatched_to_host:
                continue
            if cmd.status != CorrelationStatus.PENDING:
                if not (allow_already_decided and has_exact_lease_key):
                    continue
            if ev.lease_id is not None and cmd.lease_id != ev.lease_id:
                continue
            if ev.lease_grant_seq is not None and cmd.lease_grant_seq != ev.lease_grant_seq:
                continue
            if ev.command_seq is not None and cmd.command_seq != ev.command_seq:
                continue
            if ev.unit_id is not None and cmd.unit_id != ev.unit_id:
                continue
            if ev.unit_generation is not None and cmd.unit_generation != ev.unit_generation:
                continue
            candidates.append(cmd)
        if not candidates:
            return None, "no_matching_pending_command"
        if len(candidates) > 1:
            return None, "ambiguous_multi_command_match"
        return candidates[0], ""

    def _check_command_identity(
        self,
        ev: ReadbackEvidence,
        cmd: TrackedCommand,
        unit_tracks: dict[int, UnitIdentityTrack],
        group_tracks: dict[int, GroupSlotTrack],
    ) -> str:
        """Strictly verify ALL required command correlation fields & live generations."""
        if ev.unit_id != cmd.unit_id or ev.unit_generation != cmd.unit_generation:
            return "stale_or_mismatched_unit_generation"
        if cmd.group_slot is not None:
            if ev.group_slot != cmd.group_slot or ev.group_generation != cmd.group_generation:
                return "stale_or_mismatched_group_generation"
        elif ev.group_slot is not None:
            return "unexpected_group_slot"
        if cmd.lease_id is not None:
            if ev.lease_id is None:
                return "missing_required_field:lease_id"
            if ev.lease_id != cmd.lease_id:
                return "mismatched_lease_id"
        elif ev.lease_id is not None:
            return "mismatched_lease_id"
        if cmd.lease_grant_seq is not None:
            if ev.lease_grant_seq is None:
                return "missing_required_field:lease_grant_seq"
            if ev.lease_grant_seq != cmd.lease_grant_seq:
                return "mismatched_lease_grant_seq"
        elif ev.lease_grant_seq is not None:
            return "mismatched_lease_grant_seq"
        if cmd.command_seq > 0 or cmd.lease_id is not None:
            if ev.command_seq is None:
                return "missing_required_field:command_seq"
            if ev.command_seq != cmd.command_seq:
                return "mismatched_command_seq"
        elif ev.command_seq is not None and ev.command_seq != cmd.command_seq:
            return "mismatched_command_seq"
        if cmd.action_id is not None:
            if ev.action_id is None:
                return "missing_required_field:action_id"
            if ev.action_id != cmd.action_id:
                return "mismatched_action_id"
        elif ev.action_id is not None:
            return "mismatched_action_id"

        utr = unit_tracks.get(cmd.unit_id)
        if utr is None or not utr.alive or utr.unit_generation != cmd.unit_generation:
            return "unit_retired_or_generation_rotated"
        if cmd.group_slot is not None:
            gtr = group_tracks.get(cmd.group_slot)
            if (
                gtr is None
                or not gtr.active
                or gtr.group_generation != cmd.group_generation
                or cmd.unit_id not in gtr.member_unit_ids
            ):
                return "group_slot_retired_or_reused"
        return ""

    def ingest_evidence(
        self,
        evidence_list: Sequence[ReadbackEvidence],
        *,
        obs_tick: int,
        unit_tracks: dict[int, UnitIdentityTrack],
        group_tracks: dict[int, GroupSlotTrack],
    ) -> tuple[tuple[ReadbackCorrelationRecord, ...], tuple[HostReceipt, ...]]:
        """Evaluate explicit readback/non-readback evidence records at ``obs_tick``."""
        _require(_is_int(obs_tick) and obs_tick >= 0, "invalid obs_tick")
        for ev in evidence_list:
            _require(isinstance(ev, ReadbackEvidence), "expected ReadbackEvidence")
            _require(ev.seat == self._seat, "cross-seat readback rejected")

        if self._last_obs_tick is not None and obs_tick < self._last_obs_tick:
            # Fail-closed when reception obs_tick moves backwards relative to prior high-water mark
            rollback_recs: list[ReadbackCorrelationRecord] = []
            for ev in evidence_list:
                rollback_recs.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=ev.match_id,
                    match_generation=ev.match_generation,
                    seat=ev.seat,
                    tick=obs_tick,
                    command_id=ev.command_id,
                    command_origin=None,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=ev.unit_id,
                    unit_generation=ev.unit_generation,
                    group_slot=ev.group_slot,
                    group_generation=ev.group_generation,
                    lease_id=ev.lease_id,
                    lease_grant_seq=ev.lease_grant_seq,
                    command_seq=ev.command_seq or 0,
                    status=CorrelationStatus.UNKNOWN,
                    reason="obs_tick_clock_rollback",
                    emitted_host_receipt=False,
                ))
            return tuple(rollback_recs), ()

        self._last_obs_tick = obs_tick

        records: list[ReadbackCorrelationRecord] = []
        receipts: list[HostReceipt] = []

        # Pre-scan BEFORE processing any record so conflicting duplicate groups (whether sharing
        # the same readback_id with divergent payloads — same-batch OR cross-batch across
        # different commands — or using distinct readback_ids against the same command/lease)
        # are detected first and no command can prematurely confirm or stay PROVEN_EFFECTIVE.
        batch_digests_by_id: dict[str, set[str]] = {}
        batch_cmds_by_id: dict[str, set[str]] = {}
        batch_real_ids_by_cmd: dict[str, set[str]] = {}
        batch_distinct_decided_cmds: set[str] = set()
        batch_release_digests_by_lease: dict[tuple[int, int], set[str]] = {}
        ev_digests: list[str] = []

        proven_cmds_by_rid: dict[str, set[str]] = {}
        for existing_cmd in self._commands.values():
            if existing_cmd.proven_readback_id is not None:
                proven_cmds_by_rid.setdefault(existing_cmd.proven_readback_id, set()).add(
                    existing_cmd.command_id
                )

        for ev in evidence_list:
            dig = _readback_payload_digest(ev)
            ev_digests.append(dig)
            if ev.match_id != self._match_id or ev.match_generation != self._match_generation:
                continue
            batch_digests_by_id.setdefault(ev.readback_id, set()).add(dig)
            matched_cmd, _ = self._match_command(ev)
            if matched_cmd is not None and matched_cmd.dispatched_to_host:
                batch_cmds_by_id.setdefault(ev.readback_id, set()).add(matched_cmd.command_id)
            prev_dig = self._seen_readback_digests.get(ev.readback_id)
            is_exact_prior_replay = (
                ev.readback_id not in self._revoked_readback_ids
                and prev_dig is not None
                and prev_dig == dig
            )
            if (
                ev.source_kind == ReadbackSourceKind.REAL_HOST_READBACK
                and not ev.explicit_release_reason
                and not is_exact_prior_replay
                and matched_cmd is not None
                and matched_cmd.dispatched_to_host
            ):
                batch_real_ids_by_cmd.setdefault(matched_cmd.command_id, set()).add(ev.readback_id)
                if (
                    matched_cmd.status != CorrelationStatus.PENDING
                    and matched_cmd.proven_readback_id is not None
                    and ev.readback_id != matched_cmd.proven_readback_id
                    and not self._check_command_identity(ev, matched_cmd, unit_tracks, group_tracks)
                ):
                    batch_distinct_decided_cmds.add(matched_cmd.command_id)
            if (
                ev.source_kind == ReadbackSourceKind.REAL_HOST_READBACK
                and ev.explicit_release_reason
                and ev.lease_id is not None
                and ev.lease_grant_seq is not None
                and not is_exact_prior_replay
            ):
                batch_release_digests_by_lease.setdefault(
                    (ev.lease_id, ev.lease_grant_seq), set()
                ).add(dig)

        conflicting_readback_ids: set[str] = set()
        for rid, digs in batch_digests_by_id.items():
            prev_dig = self._seen_readback_digests.get(rid)
            is_revoked = rid in self._revoked_readback_ids
            evicted_proven_conflict = (
                rid in proven_cmds_by_rid
                and (
                    prev_dig is None
                    or any(cid not in proven_cmds_by_rid[rid] for cid in batch_cmds_by_id.get(rid, ()))
                )
            )
            if (
                len(digs) > 1
                or is_revoked
                or (prev_dig is not None and (prev_dig == _CONFLICTED_READBACK_DIGEST or prev_dig not in digs))
                or evicted_proven_conflict
            ):
                conflicting_readback_ids.add(rid)

        multi_real_cmd_ids: set[str] = {
            cid for cid, rids in batch_real_ids_by_cmd.items() if len(rids) > 1
        }
        related_cmds_by_conflict_rid: dict[str, set[str]] = {}
        # Fixpoint closure: revoking any command ALSO invalidates its prior proven_readback_id
        # (e.g., A proven by "shared", B proven by "other", then B reuses "shared" -> "other"
        # is also conflicted/revoked and cannot confirm another command in the same batch).
        while True:
            changed = False
            for rid in list(conflicting_readback_ids):
                rel = related_cmds_by_conflict_rid.setdefault(rid, set())
                before = len(rel)
                rel.update(batch_cmds_by_id.get(rid, ()))
                prev_cid = self._seen_readback_cmds.get(rid)
                if prev_cid is not None and prev_cid in self._commands:
                    rel.add(prev_cid)
                rel.update(proven_cmds_by_rid.get(rid, ()))
                if len(rel) != before:
                    changed = True
                for cid in list(rel):
                    c = self._commands.get(cid)
                    if (
                        c is not None
                        and c.dispatched_to_host
                        and c.proven_readback_id is not None
                        and c.proven_readback_id not in conflicting_readback_ids
                    ):
                        conflicting_readback_ids.add(c.proven_readback_id)
                        changed = True
            for cid in multi_real_cmd_ids | batch_distinct_decided_cmds:
                c = self._commands.get(cid)
                if (
                    c is not None
                    and c.dispatched_to_host
                    and c.proven_readback_id is not None
                    and c.proven_readback_id not in conflicting_readback_ids
                ):
                    conflicting_readback_ids.add(c.proven_readback_id)
                    changed = True
            if not changed:
                break

        conflicting_cmd_ids: set[str] = set(multi_real_cmd_ids)
        for rel in related_cmds_by_conflict_rid.values():
            conflicting_cmd_ids.update(rel)

        conflicting_release_leases: set[tuple[int, int]] = {
            lkey for lkey, digs in batch_release_digests_by_lease.items() if len(digs) > 1
        }
        conflict_receipt_emitted: set[str] = set()
        handled_cross_batch_conflict_cmds: set[tuple[str, str]] = set()

        def _apply_readback_id_conflict(
            target_cmd: TrackedCommand,
            ev_ref: ReadbackEvidence,
        ) -> HostReceipt | None:
            was_already_proven = target_cmd.status == CorrelationStatus.PROVEN_EFFECTIVE
            old_proven_rid = target_cmd.proven_readback_id
            target_cmd.status = CorrelationStatus.UNKNOWN
            target_cmd.status_reason = "conflicting_duplicate_readback_id"
            target_cmd.proven_tick = None
            target_cmd.proven_readback_id = None
            if old_proven_rid is not None:
                self._revoke_readback_id(
                    old_proven_rid,
                    reason="conflicting_duplicate_readback_id",
                    command=target_cmd,
                    was_proven_id=True,
                )
            self._revoke_readback_id(
                ev_ref.readback_id,
                reason="conflicting_duplicate_readback_id",
                command=target_cmd,
                was_proven_id=(old_proven_rid == ev_ref.readback_id),
            )
            if target_cmd.command_id in conflict_receipt_emitted:
                return None
            conflict_receipt_emitted.add(target_cmd.command_id)
            rc_status = ReceiptStatus.REVOKED if was_already_proven else ReceiptStatus.UNKNOWN
            rc_tick = min(obs_tick, max(target_cmd.sent_tick, min(ev_ref.tick, obs_tick)))
            emitted = self._emit_receipt(
                target_cmd,
                tick=rc_tick,
                status=rc_status,
                reason="conflicting_duplicate_readback_id",
            )
            if emitted is not None:
                receipts.append(emitted)
            return emitted

        for ev, ev_dig in zip(evidence_list, ev_digests):
            if ev.match_id != self._match_id or ev.match_generation != self._match_generation:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=ev.match_id,
                    match_generation=ev.match_generation,
                    seat=ev.seat,
                    tick=obs_tick,
                    command_id=ev.command_id,
                    command_origin=None,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=ev.unit_id,
                    unit_generation=ev.unit_generation,
                    group_slot=ev.group_slot,
                    group_generation=ev.group_generation,
                    lease_id=ev.lease_id,
                    lease_grant_seq=ev.lease_grant_seq,
                    command_seq=ev.command_seq or 0,
                    status=CorrelationStatus.UNKNOWN,
                    reason="stale_match_readback",
                    emitted_host_receipt=False,
                ))
                continue

            # Rule 0: Conflicting reuse of same readback_id (same-batch or cross-batch across
            # same OR different commands) -> NEVER confirm, downgrade & revoke ALL related commands!
            if ev.readback_id in conflicting_readback_ids or ev.readback_id in self._revoked_readback_ids:
                matched_cmd, _ = self._match_command(ev)
                other_cids = sorted(
                    related_cmds_by_conflict_rid.get(ev.readback_id, set())
                    - batch_cmds_by_id.get(ev.readback_id, set())
                )
                self._remember_readback_id(
                    ev.readback_id,
                    _CONFLICTED_READBACK_DIGEST,
                    command_id=(
                        matched_cmd.command_id
                        if matched_cmd is not None and matched_cmd.dispatched_to_host
                        else None
                    ),
                )
                rc: HostReceipt | None = None
                if matched_cmd is not None and matched_cmd.dispatched_to_host:
                    rc = _apply_readback_id_conflict(matched_cmd, ev)
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=matched_cmd.command_id if matched_cmd is not None else ev.command_id,
                    command_origin=matched_cmd.origin if matched_cmd is not None else None,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=matched_cmd.unit_id if matched_cmd is not None else ev.unit_id,
                    unit_generation=matched_cmd.unit_generation if matched_cmd is not None else ev.unit_generation,
                    group_slot=matched_cmd.group_slot if matched_cmd is not None else ev.group_slot,
                    group_generation=matched_cmd.group_generation if matched_cmd is not None else ev.group_generation,
                    lease_id=matched_cmd.lease_id if matched_cmd is not None else ev.lease_id,
                    lease_grant_seq=matched_cmd.lease_grant_seq if matched_cmd is not None else ev.lease_grant_seq,
                    command_seq=matched_cmd.command_seq if matched_cmd is not None else (ev.command_seq or 0),
                    status=CorrelationStatus.UNKNOWN,
                    reason="conflicting_duplicate_readback_id",
                    emitted_host_receipt=rc is not None,
                    host_receipt_status=rc.status.value if rc is not None else None,
                ))
                for other_cid in other_cids:
                    if (ev.readback_id, other_cid) in handled_cross_batch_conflict_cmds:
                        continue
                    handled_cross_batch_conflict_cmds.add((ev.readback_id, other_cid))
                    other_cmd = self._commands.get(other_cid)
                    if other_cmd is None or not other_cmd.dispatched_to_host:
                        continue
                    if (
                        other_cmd.status == CorrelationStatus.UNKNOWN
                        and other_cmd.proven_tick is None
                        and other_cmd.proven_readback_id is None
                    ):
                        continue
                    other_rc = _apply_readback_id_conflict(other_cmd, ev)
                    records.append(ReadbackCorrelationRecord(
                        correlation_id=self._next_corr_id(),
                        match_id=self._match_id,
                        match_generation=self._match_generation,
                        seat=self._seat,
                        tick=obs_tick,
                        command_id=other_cmd.command_id,
                        command_origin=other_cmd.origin,
                        readback_id=ev.readback_id,
                        source_kind=ev.source_kind,
                        unit_id=other_cmd.unit_id,
                        unit_generation=other_cmd.unit_generation,
                        group_slot=other_cmd.group_slot,
                        group_generation=other_cmd.group_generation,
                        lease_id=other_cmd.lease_id,
                        lease_grant_seq=other_cmd.lease_grant_seq,
                        command_seq=other_cmd.command_seq,
                        status=CorrelationStatus.UNKNOWN,
                        reason="conflicting_duplicate_readback_id",
                        emitted_host_receipt=other_rc is not None,
                        host_receipt_status=other_rc.status.value if other_rc is not None else None,
                    ))
                continue

            # Exact idempotent replay of an identical readback payload
            if ev.readback_id in self._seen_readback_set:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=ev.command_id,
                    command_origin=None,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=ev.unit_id,
                    unit_generation=ev.unit_generation,
                    group_slot=ev.group_slot,
                    group_generation=ev.group_generation,
                    lease_id=ev.lease_id,
                    lease_grant_seq=ev.lease_grant_seq,
                    command_seq=ev.command_seq or 0,
                    status=CorrelationStatus.UNKNOWN,
                    reason="duplicate_readback_id_ignored",
                    emitted_host_receipt=False,
                ))
                continue
            self._remember_readback_id(ev.readback_id, ev_dig)

            # Explicit host release proof (lifecycle receipt, command_seq == 0)
            if ev.explicit_release_reason:
                rel_err = ""
                if ev.source_kind != ReadbackSourceKind.REAL_HOST_READBACK:
                    rel_err = f"unproven_source:{ev.source_kind.value}"
                elif not self._host_can_prove_real_execution:
                    rel_err = "host_cannot_prove_real_execution"
                elif _has_execution_receipt_gap(ev.unknown_fields):
                    rel_err = "insufficient_readback_evidence:missing_real_execution_receipt_channel"
                elif ev.lease_id is None or ev.lease_grant_seq is None:
                    rel_err = "missing_required_field:lease_identity"
                elif (ev.lease_id, ev.lease_grant_seq) in conflicting_release_leases:
                    rel_err = "conflicting_release_readback"
                elif ev.tick > obs_tick:
                    rel_err = "future_tick_release_readback"
                else:
                    if ev.unit_id is not None:
                        if ev.unit_generation is None:
                            rel_err = "missing_required_field:unit_generation"
                        else:
                            utr = unit_tracks.get(ev.unit_id)
                            if utr is not None and utr.unit_generation != ev.unit_generation:
                                rel_err = "stale_generation_release_readback"
                    if not rel_err and ev.group_slot is not None:
                        if ev.group_generation is None:
                            rel_err = "missing_required_field:group_generation"
                        else:
                            gtr = group_tracks.get(ev.group_slot)
                            if gtr is not None and gtr.group_generation != ev.group_generation:
                                rel_err = "stale_generation_release_readback"
                if rel_err:
                    records.append(ReadbackCorrelationRecord(
                        correlation_id=self._next_corr_id(),
                        match_id=self._match_id,
                        match_generation=self._match_generation,
                        seat=self._seat,
                        tick=obs_tick,
                        command_id=ev.command_id,
                        command_origin=None,
                        readback_id=ev.readback_id,
                        source_kind=ev.source_kind,
                        unit_id=ev.unit_id,
                        unit_generation=ev.unit_generation,
                        group_slot=ev.group_slot,
                        group_generation=ev.group_generation,
                        lease_id=ev.lease_id,
                        lease_grant_seq=ev.lease_grant_seq,
                        command_seq=0,
                        status=CorrelationStatus.UNKNOWN,
                        reason=rel_err,
                        emitted_host_receipt=False,
                    ))
                    continue
                assert ev.lease_id is not None and ev.lease_grant_seq is not None
                rc = HostReceipt(
                    receipt_id=self._next_rcpt_id(),
                    match_id=self._match_id,
                    seat=self._seat,
                    tick=ev.tick,
                    lease_id=ev.lease_id,
                    lease_grant_seq=ev.lease_grant_seq,
                    command_seq=0,
                    status=ReceiptStatus.RELEASED,
                    reason=ev.explicit_release_reason,
                )
                receipts.append(rc)
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=ev.command_id,
                    command_origin=None,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=ev.unit_id,
                    unit_generation=ev.unit_generation,
                    group_slot=ev.group_slot,
                    group_generation=ev.group_generation,
                    lease_id=ev.lease_id,
                    lease_grant_seq=ev.lease_grant_seq,
                    command_seq=0,
                    status=CorrelationStatus.PROVEN_RELEASED,
                    reason=ev.explicit_release_reason,
                    emitted_host_receipt=True,
                    host_receipt_status=ReceiptStatus.RELEASED.value,
                ))
                continue

            cmd, err = self._match_command(ev)
            if cmd is None:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=ev.command_id,
                    command_origin=None,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=ev.unit_id,
                    unit_generation=ev.unit_generation,
                    group_slot=ev.group_slot,
                    group_generation=ev.group_generation,
                    lease_id=ev.lease_id,
                    lease_grant_seq=ev.lease_grant_seq,
                    command_seq=ev.command_seq or 0,
                    status=CorrelationStatus.UNKNOWN,
                    reason=err,
                    emitted_host_receipt=False,
                ))
                continue
            self._seen_readback_cmds[ev.readback_id] = cmd.command_id

            # Rule 1: Unexecuted shadow candidate can NEVER be proven effective!
            if not cmd.dispatched_to_host:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason="shadow_candidate_not_executed_on_host",
                    emitted_host_receipt=False,
                ))
                continue

            # Rule 2: Non-real-readback sources NEVER prove execution!
            if ev.source_kind != ReadbackSourceKind.REAL_HOST_READBACK:
                reason = f"unproven_source:{ev.source_kind.value}"
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason=reason,
                    emitted_host_receipt=False,
                ))
                continue

            # Rule 3: Duplicate / conflicting distinct readback in same batch or for already-decided command -> UNKNOWN!
            if cmd.command_id in conflicting_cmd_ids:
                was_already_proven = cmd.status == CorrelationStatus.PROVEN_EFFECTIVE
                old_proven_rid = cmd.proven_readback_id
                cmd.status = CorrelationStatus.UNKNOWN
                cmd.status_reason = "duplicate_or_conflicting_readback"
                cmd.proven_tick = None
                cmd.proven_readback_id = None
                if old_proven_rid is not None:
                    self._revoke_readback_id(
                        old_proven_rid,
                        reason="duplicate_or_conflicting_readback",
                        command=cmd,
                        was_proven_id=True,
                    )
                self._revoke_readback_id(
                    ev.readback_id,
                    reason="duplicate_or_conflicting_readback",
                    command=cmd,
                    was_proven_id=(old_proven_rid == ev.readback_id),
                )
                rc = None
                if cmd.command_id not in conflict_receipt_emitted:
                    conflict_receipt_emitted.add(cmd.command_id)
                    rc_status = (
                        ReceiptStatus.REVOKED if was_already_proven else ReceiptStatus.UNKNOWN
                    )
                    rc = self._emit_receipt(
                        cmd,
                        tick=min(ev.tick, obs_tick),
                        status=rc_status,
                        reason="duplicate_or_conflicting_readback",
                    )
                    if rc is not None:
                        receipts.append(rc)
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason="duplicate_or_conflicting_readback",
                    emitted_host_receipt=rc is not None,
                    host_receipt_status=rc.status.value if rc is not None else None,
                ))
                continue

            if cmd.status != CorrelationStatus.PENDING:
                id_err = self._check_command_identity(ev, cmd, unit_tracks, group_tracks)
                if id_err:
                    records.append(ReadbackCorrelationRecord(
                        correlation_id=self._next_corr_id(),
                        match_id=self._match_id,
                        match_generation=self._match_generation,
                        seat=self._seat,
                        tick=obs_tick,
                        command_id=cmd.command_id,
                        command_origin=cmd.origin,
                        readback_id=ev.readback_id,
                        source_kind=ev.source_kind,
                        unit_id=ev.unit_id,
                        unit_generation=ev.unit_generation,
                        group_slot=ev.group_slot,
                        group_generation=ev.group_generation,
                        lease_id=cmd.lease_id,
                        lease_grant_seq=cmd.lease_grant_seq,
                        command_seq=cmd.command_seq,
                        status=CorrelationStatus.UNKNOWN,
                        reason=id_err,
                        emitted_host_receipt=False,
                    ))
                    continue
                was_already_proven = cmd.status == CorrelationStatus.PROVEN_EFFECTIVE
                was_already_unknown = cmd.status == CorrelationStatus.UNKNOWN
                old_proven_rid = cmd.proven_readback_id
                cmd.status = CorrelationStatus.UNKNOWN
                cmd.status_reason = "duplicate_or_conflicting_readback"
                cmd.proven_tick = None
                cmd.proven_readback_id = None
                if old_proven_rid is not None:
                    self._revoke_readback_id(
                        old_proven_rid,
                        reason="duplicate_or_conflicting_readback",
                        command=cmd,
                        was_proven_id=True,
                    )
                self._revoke_readback_id(
                    ev.readback_id,
                    reason="duplicate_or_conflicting_readback",
                    command=cmd,
                    was_proven_id=(old_proven_rid == ev.readback_id),
                )
                rc = None
                if (was_already_proven or not was_already_unknown) and cmd.command_id not in conflict_receipt_emitted:
                    conflict_receipt_emitted.add(cmd.command_id)
                    rc_status = (
                        ReceiptStatus.REVOKED if was_already_proven else ReceiptStatus.UNKNOWN
                    )
                    rc = self._emit_receipt(
                        cmd,
                        tick=min(ev.tick, obs_tick),
                        status=rc_status,
                        reason="duplicate_or_conflicting_readback",
                    )
                    if rc is not None:
                        receipts.append(rc)
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason="duplicate_or_conflicting_readback",
                    emitted_host_receipt=rc is not None,
                    host_receipt_status=rc.status.value if rc is not None else None,
                ))
                continue

            # Rule 4: Host execution-proof capability and receipt-channel availability
            if not self._host_can_prove_real_execution:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason="host_cannot_prove_real_execution",
                    emitted_host_receipt=False,
                ))
                continue

            if _has_execution_receipt_gap(ev.unknown_fields):
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason="insufficient_readback_evidence:missing_real_execution_receipt_channel",
                    emitted_host_receipt=False,
                ))
                continue

            # Rule 5: Exact unit/group/lease/command_seq/action_id identity & live generation check
            identity_err = self._check_command_identity(ev, cmd, unit_tracks, group_tracks)
            if identity_err:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=ev.unit_id,
                    unit_generation=ev.unit_generation,
                    group_slot=ev.group_slot,
                    group_generation=ev.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason=identity_err,
                    emitted_host_receipt=False,
                ))
                continue

            # Rule 6: Strict post-order business time, reception time, delay window & lease expiry
            time_err = ""
            if ev.tick == cmd.sent_tick or obs_tick <= cmd.sent_tick:
                time_err = "same_tick_command_echo_not_proof"
            elif ev.tick < cmd.sent_tick:
                time_err = "readback_predates_command"
            elif ev.tick > obs_tick:
                time_err = "future_tick_readback"
            elif cmd.expires_tick is not None and ev.tick >= cmd.expires_tick:
                time_err = "readback_after_lease_expired"
            elif cmd.expires_tick is not None and obs_tick >= cmd.expires_tick:
                time_err = "readback_received_after_lease_expired"
            elif ev.tick - cmd.sent_tick > self._max_delay:
                time_err = "readback_out_of_time_window"
            elif obs_tick - cmd.sent_tick > self._max_delay:
                time_err = "readback_received_after_delay_window"

            if time_err:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason=time_err,
                    emitted_host_receipt=False,
                ))
                continue

            # Rule 7: Explicit host rejection readback
            if ev.explicit_rejection_reason:
                cmd.status = CorrelationStatus.PROVEN_REJECTED
                cmd.status_reason = ev.explicit_rejection_reason
                cmd.proven_tick = ev.tick
                cmd.proven_readback_id = ev.readback_id
                rc = self._emit_receipt(
                    cmd, tick=ev.tick, status=ReceiptStatus.REJECTED,
                    reason=ev.explicit_rejection_reason,
                )
                if rc is not None:
                    receipts.append(rc)
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.PROVEN_REJECTED,
                    reason=ev.explicit_rejection_reason,
                    emitted_host_receipt=rc is not None,
                    host_receipt_status=rc.status.value if rc is not None else None,
                    readback_latency_ticks=ev.tick - cmd.sent_tick,
                ))
                continue

            # Rule 8: Required fields must NOT be unknown
            unknown_set = set(ev.unknown_fields)
            missing_req = ""
            if cmd.lease_kind == LeaseKind.QUEUE:
                if "queue" in unknown_set or ev.observed_queue is None:
                    missing_req = "insufficient_readback_evidence:unknown_queue"
            else:
                if "order_verb" in unknown_set or ev.observed_order is None:
                    missing_req = "insufficient_readback_evidence:unknown_order_verb"
                elif cmd.expected_order.target_id > 0 and "order_target" in unknown_set:
                    missing_req = "insufficient_readback_evidence:unknown_order_target"
                elif cmd.expected_order.point is not None and "order_point" in unknown_set:
                    missing_req = "insufficient_readback_evidence:unknown_order_point"

            if missing_req:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason=missing_req,
                    emitted_host_receipt=False,
                ))
                continue

            # Rule 9: Exact post-order state proof
            proven = False
            proof_reason = ""
            if cmd.lease_kind == LeaseKind.QUEUE:
                assert ev.observed_queue is not None
                proven, proof_reason = _queue_readback_proves_order(
                    cmd.pre_order_queue,
                    cmd.expected_order,
                    ev.observed_queue,
                    cancel_refund_confirmed=ev.cancel_refund_confirmed,
                )
            else:
                assert ev.observed_order is not None
                if _orders_match(cmd.expected_order, ev.observed_order):
                    proven = True
                    proof_reason = "order_state_matched_exact"
                else:
                    proof_reason = "readback_order_state_mismatch"

            if not proven:
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason=proof_reason,
                    emitted_host_receipt=False,
                ))
                continue

            # All proof gates passed -> PROVEN_EFFECTIVE!
            cmd.status = CorrelationStatus.PROVEN_EFFECTIVE
            cmd.status_reason = proof_reason
            cmd.proven_tick = ev.tick
            cmd.proven_readback_id = ev.readback_id
            rc = self._emit_receipt(
                cmd, tick=ev.tick, status=ReceiptStatus.ACCEPTED, reason=proof_reason
            )
            if rc is not None:
                receipts.append(rc)
            records.append(ReadbackCorrelationRecord(
                correlation_id=self._next_corr_id(),
                match_id=self._match_id,
                match_generation=self._match_generation,
                seat=self._seat,
                tick=obs_tick,
                command_id=cmd.command_id,
                command_origin=cmd.origin,
                readback_id=ev.readback_id,
                source_kind=ev.source_kind,
                unit_id=cmd.unit_id,
                unit_generation=cmd.unit_generation,
                group_slot=cmd.group_slot,
                group_generation=cmd.group_generation,
                lease_id=cmd.lease_id,
                lease_grant_seq=cmd.lease_grant_seq,
                command_seq=cmd.command_seq,
                status=CorrelationStatus.PROVEN_EFFECTIVE,
                reason=proof_reason,
                emitted_host_receipt=rc is not None,
                host_receipt_status=rc.status.value if rc is not None else None,
                readback_latency_ticks=ev.tick - cmd.sent_tick,
            ))

        return tuple(records), tuple(receipts)

    def _classify_frame_source(
        self,
        frame: ObservedHostFrame,
        unit_src: ObservationSource,
        combined_unknown: tuple[str, ...],
    ) -> tuple[ReadbackSourceKind, str]:
        """Map passive frame provenance to an honest ReadbackSourceKind without elevation."""
        offline_sources = (
            ObservationSource.OFFLINE_SIMULATOR_SURROGATE,
            ObservationSource.APPROXIMATED_HOST_SERVICE,
        )
        if frame.source in offline_sources or unit_src in offline_sources:
            return (
                ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                "unproven_source:offline_simulator_observation",
            )
        if frame.source == ObservationSource.DERIVED_SEAT_LOCAL or unit_src == ObservationSource.DERIVED_SEAT_LOCAL:
            return (
                ReadbackSourceKind.DERIVED_SEAT_OBSERVATION,
                "unproven_source:derived_seat_observation",
            )
        if frame.source != ObservationSource.DIRECT_HOST_READBACK or unit_src != ObservationSource.DIRECT_HOST_READBACK:
            return (
                ReadbackSourceKind.UNKNOWN_SOURCE,
                "unproven_source:unknown_source",
            )
        if _has_execution_receipt_gap(combined_unknown):
            return (
                ReadbackSourceKind.UNKNOWN_SOURCE,
                "insufficient_readback_evidence:missing_real_execution_receipt_channel",
            )
        if not self._host_can_prove_real_execution:
            if self._host_profile in ("pinned_sim_command_control", "sim_per_legacy_subset", "sim_per_host_offline"):
                return (
                    ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                    "host_cannot_prove_real_execution",
                )
            return (
                ReadbackSourceKind.UNKNOWN_SOURCE,
                "host_cannot_prove_real_execution",
            )
        return ReadbackSourceKind.REAL_HOST_READBACK, ""

    def correlate_from_frame(
        self,
        frame: ObservedHostFrame,
        *,
        skip_unit_ids: frozenset[int] = frozenset(),
    ) -> tuple[tuple[ReadbackCorrelationRecord, ...], tuple[HostReceipt, ...]]:
        """Attempt passive post-order readback correlation from seat-local ``frame``.

        Strict provenance boundaries:
        - NEVER elevates offline simulator, approximated, derived, or unknown-source frames
          or frames declaring missing real PER/XS execution receipts into ``REAL_HOST_READBACK``.
        - NEVER proves execution on hosts whose capability lacks ``can_prove_real_execution``.
        - NEVER self-attests ``lease_id``/``lease_grant_seq``/``command_seq``/``action_id`` from
          the pending ``TrackedCommand`` onto a passive frame observation.
        - Only considers strictly post-order ticks (``cmd.sent_tick < frame.observation.tick``).
        """
        _require(isinstance(frame, ObservedHostFrame), "expected ObservedHostFrame")
        obs = frame.observation
        _require(obs.seat == self._seat, "cross-seat frame rejected")
        _require(
            obs.match_id == self._match_id and frame.match_generation == self._match_generation,
            "cross-match frame rejected",
        )
        pending_by_unit: dict[int, list[TrackedCommand]] = {}
        for cmd in self._commands.values():
            if (
                cmd.dispatched_to_host
                and cmd.status == CorrelationStatus.PENDING
                and cmd.sent_tick < obs.tick
                and cmd.unit_id not in skip_unit_ids
            ):
                pending_by_unit.setdefault(cmd.unit_id, []).append(cmd)

        ev_list: list[ReadbackEvidence] = []
        direct_records: list[ReadbackCorrelationRecord] = []
        direct_receipts: list[HostReceipt] = []

        for uid, cmds in sorted(pending_by_unit.items()):
            unit_src = frame.unit_sources.get(uid, frame.source)
            combined_unknown = _norm_str_tuple((
                *frame.unknown_fields,
                *frame.unit_unknown_fields.get(uid, ()),
            ))
            honest_source, block_reason = self._classify_frame_source(
                frame, unit_src, combined_unknown
            )

            if len(cmds) > 1:
                # Multiple pending dispatched commands on same unit -> ambiguous attribution -> UNKNOWN!
                for cmd in cmds:
                    cmd.status = CorrelationStatus.UNKNOWN
                    cmd.status_reason = "ambiguous_multi_command_match"
                    rc = self._emit_receipt(
                        cmd, tick=obs.tick, status=ReceiptStatus.UNKNOWN,
                        reason="ambiguous_multi_command_match",
                    )
                    if rc is not None:
                        direct_receipts.append(rc)
                    direct_records.append(ReadbackCorrelationRecord(
                        correlation_id=self._next_corr_id(),
                        match_id=self._match_id,
                        match_generation=self._match_generation,
                        seat=self._seat,
                        tick=obs.tick,
                        command_id=cmd.command_id,
                        command_origin=cmd.origin,
                        readback_id=None,
                        source_kind=honest_source,
                        unit_id=cmd.unit_id,
                        unit_generation=cmd.unit_generation,
                        group_slot=cmd.group_slot,
                        group_generation=cmd.group_generation,
                        lease_id=cmd.lease_id,
                        lease_grant_seq=cmd.lease_grant_seq,
                        command_seq=cmd.command_seq,
                        status=CorrelationStatus.UNKNOWN,
                        reason="ambiguous_multi_command_match",
                        emitted_host_receipt=rc is not None,
                        host_receipt_status=rc.status.value if rc is not None else None,
                    ))
                continue

            cmd = cmds[0]
            u = obs.own_unit(uid)
            utr = frame.unit_tracks.get(uid)
            if u is None or utr is None or not utr.alive:
                continue

            if block_reason:
                # Record honest simulated/unproven evidence as UNKNOWN; never elevate or emit ACCEPTED.
                direct_records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs.tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=f"frame-obs-{self._match_generation}-{obs.tick}-{uid}-{cmd.command_id}",
                    source_kind=honest_source,
                    unit_id=uid,
                    unit_generation=utr.unit_generation,
                    group_slot=utr.group_slot,
                    group_generation=utr.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason=block_reason,
                    emitted_host_receipt=False,
                ))
                continue

            # Do NOT fabricate lease_id/lease_grant_seq/command_seq/action_id from cmd onto a passive frame.
            ev_list.append(ReadbackEvidence(
                readback_id=f"frame-rb-{self._match_generation}-{obs.tick}-{uid}-{cmd.command_id}",
                source_kind=honest_source,
                match_id=obs.match_id,
                match_generation=frame.match_generation,
                seat=obs.seat,
                tick=obs.tick,
                unit_id=uid,
                unit_generation=utr.unit_generation,
                group_slot=utr.group_slot,
                group_generation=utr.group_generation,
                command_id=cmd.command_id,
                lease_id=None,
                lease_grant_seq=None,
                command_seq=None,
                action_id=None,
                observed_order=u.observed_order_spec(),
                observed_queue=u.queue,
                unknown_fields=combined_unknown,
            ))

        recs, rcpts = self.ingest_evidence(
            ev_list,
            obs_tick=obs.tick,
            unit_tracks=frame.unit_tracks,
            group_tracks=frame.group_tracks,
        )
        return (tuple(direct_records) + recs, tuple(direct_receipts) + rcpts)

    def expire_timeouts(
        self,
        obs_tick: int,
    ) -> tuple[tuple[ReadbackCorrelationRecord, ...], tuple[HostReceipt, ...]]:
        """Fail-closed any pending dispatched command whose readback window has expired."""
        _require(_is_int(obs_tick) and obs_tick >= 0, "invalid obs_tick")
        if self._last_obs_tick is None or obs_tick > self._last_obs_tick:
            self._last_obs_tick = obs_tick
        records: list[ReadbackCorrelationRecord] = []
        receipts: list[HostReceipt] = []
        for cmd in sorted(self._commands.values(), key=lambda c: c.command_id):
            if not cmd.dispatched_to_host or cmd.status != CorrelationStatus.PENDING:
                continue
            expired_delay = obs_tick - cmd.sent_tick >= self._max_delay
            expired_lease = cmd.expires_tick is not None and obs_tick >= cmd.expires_tick
            if expired_delay or expired_lease:
                reason = "readback_timeout_missing" if expired_delay else "readback_lease_expired"
                cmd.status = CorrelationStatus.UNKNOWN
                cmd.status_reason = reason
                cmd.proven_tick = None
                cmd.proven_readback_id = None
                rc = self._emit_receipt(
                    cmd, tick=obs_tick, status=ReceiptStatus.UNKNOWN, reason=reason
                )
                if rc is not None:
                    receipts.append(rc)
                records.append(ReadbackCorrelationRecord(
                    correlation_id=self._next_corr_id(),
                    match_id=self._match_id,
                    match_generation=self._match_generation,
                    seat=self._seat,
                    tick=obs_tick,
                    command_id=cmd.command_id,
                    command_origin=cmd.origin,
                    readback_id=None,
                    source_kind=ReadbackSourceKind.MISSING,
                    unit_id=cmd.unit_id,
                    unit_generation=cmd.unit_generation,
                    group_slot=cmd.group_slot,
                    group_generation=cmd.group_generation,
                    lease_id=cmd.lease_id,
                    lease_grant_seq=cmd.lease_grant_seq,
                    command_seq=cmd.command_seq,
                    status=CorrelationStatus.UNKNOWN,
                    reason=reason,
                    emitted_host_receipt=rc is not None,
                    host_receipt_status=rc.status.value if rc is not None else None,
                ))
        return tuple(records), tuple(receipts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self._match_id,
            "seat": self._seat,
            "match_generation": self._match_generation,
            "max_delay": self._max_delay,
            "max_seen": self._max_seen,
            "host_profile": self._host_profile,
            "host_can_prove_real_execution": self._host_can_prove_real_execution,
            "last_obs_tick": self._last_obs_tick,
            "corr_seq": self._corr_seq,
            "rcpt_seq": self._rcpt_seq,
            "commands": [c.to_dict() for _, c in sorted(self._commands.items())],
            "seen_readback_ids": list(self._seen_readback_ids),
            "seen_readback_digests": {
                k: v for k, v in sorted(self._seen_readback_digests.items())
            },
            "seen_readback_cmds": {
                k: v for k, v in sorted(self._seen_readback_cmds.items())
            },
            "revoked_readback_ids": sorted(self._revoked_readback_ids),
            "revoked_readback_links": self.revoked_readback_links,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReadbackCorrelator:
        _require(isinstance(data, dict), "ReadbackCorrelator must be dict")
        _require(set(data) == {
            "match_id", "seat", "match_generation", "max_delay", "max_seen",
            "host_profile", "host_can_prove_real_execution", "last_obs_tick",
            "corr_seq", "rcpt_seq", "commands", "seen_readback_ids",
            "seen_readback_digests", "seen_readback_cmds", "revoked_readback_ids",
            "revoked_readback_links",
        }, "invalid ReadbackCorrelator keys")
        hp = data["host_profile"]
        _require(hp is None or isinstance(hp, str), "invalid host_profile")
        hcp = data["host_can_prove_real_execution"]
        _require(isinstance(hcp, bool), "host_can_prove_real_execution must be bool")
        corr = cls(
            data["match_id"],
            data["seat"],
            max_readback_delay_ticks=data["max_delay"],
            max_seen_readback_ids=data["max_seen"],
            host_can_prove_real_execution=hcp,
            host_profile=hp,
        )
        _require(_is_int(data["match_generation"]) and data["match_generation"] >= 1,
                 "invalid match_generation")
        _require(_is_int(data["corr_seq"]) and data["corr_seq"] >= 0, "invalid corr_seq")
        _require(_is_int(data["rcpt_seq"]) and data["rcpt_seq"] >= 0, "invalid rcpt_seq")
        lot = data["last_obs_tick"]
        _require(lot is None or (_is_int(lot) and lot >= 0), "invalid last_obs_tick")
        corr._match_generation = data["match_generation"]
        corr._corr_seq = data["corr_seq"]
        corr._rcpt_seq = data["rcpt_seq"]
        corr._last_obs_tick = lot

        _require(isinstance(data["seen_readback_ids"], list), "seen_readback_ids must be list")
        seen = list(data["seen_readback_ids"])
        _require(
            all(isinstance(x, str) and bool(x.strip()) for x in seen)
            and len(seen) <= corr._max_seen
            and len(set(seen)) == len(seen),
            "invalid seen_readback_ids",
        )
        raw_digs = data["seen_readback_digests"]
        _require(isinstance(raw_digs, dict) and set(raw_digs) == set(seen),
                 "seen_readback_digests keys must match seen_readback_ids")
        _require(all(isinstance(v, str) and bool(v.strip()) for v in raw_digs.values()),
                 "invalid seen_readback_digests values")
        raw_cmds = data["seen_readback_cmds"]
        _require(isinstance(raw_cmds, dict) and set(raw_cmds).issubset(set(seen)),
                 "seen_readback_cmds keys must be subset of seen_readback_ids")
        _require(all(isinstance(v, str) and bool(v.strip()) for v in raw_cmds.values()),
                 "invalid seen_readback_cmds values")
        raw_revoked = data["revoked_readback_ids"]
        _require(isinstance(raw_revoked, list), "revoked_readback_ids must be list")
        _require(
            all(isinstance(x, str) and bool(x.strip()) for x in raw_revoked)
            and len(set(raw_revoked)) == len(raw_revoked),
            "invalid revoked_readback_ids",
        )
        revoked_set = set(raw_revoked)
        raw_links = data["revoked_readback_links"]
        _require(isinstance(raw_links, dict), "revoked_readback_links must be dict")
        _require(
            set(raw_links) == revoked_set,
            "revoked_readback_links keys must exactly match revoked_readback_ids",
        )
        parsed_links: dict[str, dict[str, Any]] = {}
        for rid, ldata in raw_links.items():
            _require(
                isinstance(ldata, dict)
                and set(ldata) == {"command_ids", "proven_command_id", "reasons"},
                "invalid revoked_readback_links entry",
            )
            l_cids = ldata["command_ids"]
            _require(
                isinstance(l_cids, list)
                and all(isinstance(x, str) and bool(x.strip()) for x in l_cids)
                and len(set(l_cids)) == len(l_cids),
                "invalid revoked_readback_links command_ids",
            )
            l_pcid = ldata["proven_command_id"]
            _require(
                l_pcid is None or (isinstance(l_pcid, str) and bool(l_pcid.strip())),
                "invalid revoked_readback_links proven_command_id",
            )
            if l_pcid is not None:
                _require(
                    l_pcid in l_cids,
                    "revoked_readback_links proven_command_id must appear in command_ids",
                )
                _require(
                    corr._host_can_prove_real_execution,
                    "offline host correlator snapshot cannot contain revoked proven_command_id",
                )
            l_reasons = ldata["reasons"]
            _require(
                isinstance(l_reasons, list)
                and bool(l_reasons)
                and all(isinstance(x, str) and x in _REVOCATION_REASONS for x in l_reasons)
                and len(set(l_reasons)) == len(l_reasons),
                "invalid revoked_readback_links reasons",
            )
            if not l_cids:
                _require(
                    l_pcid is None,
                    "commandless revoked_readback_links entry cannot carry proven_command_id",
                )
                _require(
                    set(l_reasons) == {"conflicting_duplicate_readback_id"},
                    "commandless revoked_readback_links entry must only carry conflicting_duplicate_readback_id",
                )
            parsed_links[rid] = {
                "command_ids": set(l_cids),
                "proven_command_id": l_pcid,
                "reasons": set(l_reasons),
            }
        for rid, dig in raw_digs.items():
            if dig == _CONFLICTED_READBACK_DIGEST:
                _require(
                    rid in revoked_set,
                    "conflicted seen_readback_digests entry missing from revoked_readback_ids",
                )
            elif rid in revoked_set:
                _require(
                    False,
                    "revoked_readback_id has non-conflicted digest in seen_readback_digests",
                )
        if len(seen) < corr._max_seen:
            _require(
                revoked_set.issubset(set(seen)),
                "revoked_readback_id missing from non-full seen_readback_ids",
            )
        if seen or revoked_set:
            _require(
                corr._last_obs_tick is not None,
                "seen or revoked readbacks require non-null last_obs_tick",
            )
        _require(
            corr._corr_seq >= len(revoked_set),
            "corr_seq smaller than revoked_readback_ids count",
        )
        corr._seen_readback_ids = seen
        corr._seen_readback_set = set(seen)
        corr._seen_readback_digests = dict(raw_digs)
        corr._seen_readback_cmds = dict(raw_cmds)
        corr._revoked_readback_ids = revoked_set
        corr._revoked_readback_links = parsed_links

        _require(isinstance(data["commands"], list), "commands must be list")
        seen_proven_rids: set[str] = set()
        seen_revoked_proven_rids: set[str] = set()
        undispatched_cmd_count = 0
        for item in data["commands"]:
            cmd = TrackedCommand.from_dict(item)
            _require(
                cmd.seat == corr._seat
                and cmd.match_id == corr._match_id
                and cmd.match_generation == corr._match_generation,
                "tracked command seat/match/generation mismatch",
            )
            _require(cmd.command_id not in corr._commands, "duplicate command_id in correlator snapshot")
            if not cmd.dispatched_to_host:
                undispatched_cmd_count += 1
                _require(
                    cmd.status == CorrelationStatus.UNKNOWN
                    and cmd.proven_tick is None
                    and cmd.proven_readback_id is None
                    and not cmd.revoked_readback_ids
                    and not cmd.revoked_proven_readback_ids,
                    "undispatched command in correlator snapshot MUST be UNKNOWN without proof or revocations",
                )
            if not corr._host_can_prove_real_execution:
                _require(
                    cmd.status in (CorrelationStatus.PENDING, CorrelationStatus.UNKNOWN),
                    "offline host correlator snapshot cannot contain proven commands",
                )
                _require(
                    not cmd.revoked_proven_readback_ids,
                    "offline host correlator snapshot cannot contain revoked_proven_readback_ids",
                )
            if cmd.status_reason in _REVOCATION_REASONS:
                _require(
                    cmd.status == CorrelationStatus.UNKNOWN
                    and bool(cmd.revoked_readback_ids),
                    "revoked command requires UNKNOWN status and non-empty revoked_readback_ids",
                )
                _require(
                    set(cmd.revoked_readback_ids).issubset(corr._revoked_readback_ids),
                    "command revoked_readback_ids missing from correlator revoked_readback_ids",
                )
                linked_reasons: set[str] = set()
                for rev_rid in cmd.revoked_readback_ids:
                    link = corr._revoked_readback_links[rev_rid]
                    _require(
                        cmd.command_id in link["command_ids"],
                        "command missing from correlator revoked_readback_links command_ids",
                    )
                    linked_reasons.update(link["reasons"])
                _require(
                    cmd.status_reason in linked_reasons,
                    "command revocation status_reason unsupported by revoked_readback_links",
                )
                for rev_prid in cmd.revoked_proven_readback_ids:
                    _require(
                        rev_prid not in seen_revoked_proven_rids,
                        "duplicate revoked_proven_readback_id across multiple commands",
                    )
                    seen_revoked_proven_rids.add(rev_prid)
                    _require(
                        corr._revoked_readback_links[rev_prid]["proven_command_id"] == cmd.command_id,
                        "command revoked_proven_readback_id disagrees with revoked_readback_links",
                    )
            if cmd.status in (CorrelationStatus.PROVEN_EFFECTIVE, CorrelationStatus.PROVEN_REJECTED):
                _require(
                    cmd.proven_tick is not None
                    and cmd.proven_tick - cmd.sent_tick <= corr._max_delay,
                    "proven command exceeds max_readback_delay_ticks",
                )
                if corr._last_obs_tick is not None:
                    _require(cmd.proven_tick <= corr._last_obs_tick,
                             "proven_tick exceeds correlator last_obs_tick")
                assert cmd.proven_readback_id is not None
                _require(
                    cmd.proven_readback_id not in corr._revoked_readback_ids,
                    "proven_readback_id is revoked in revoked_readback_ids",
                )
                _require(
                    cmd.proven_readback_id not in seen_proven_rids,
                    "duplicate proven_readback_id across multiple commands",
                )
                seen_proven_rids.add(cmd.proven_readback_id)
                if cmd.proven_readback_id in corr._seen_readback_digests:
                    _require(
                        corr._seen_readback_digests[cmd.proven_readback_id] != _CONFLICTED_READBACK_DIGEST,
                        "proven_readback_id conflicted in seen_readback_digests",
                    )
                if cmd.proven_readback_id in corr._seen_readback_cmds:
                    _require(
                        corr._seen_readback_cmds[cmd.proven_readback_id] == cmd.command_id,
                        "proven_readback_id belongs to a different command in seen_readback_cmds",
                    )
                if len(corr._seen_readback_ids) < corr._max_seen:
                    _require(
                        cmd.proven_readback_id in corr._seen_readback_set,
                        "proven_readback_id missing in seen_readback_ids",
                    )
            corr._commands[cmd.command_id] = cmd

        # Reverse cross-check: seen_readback_cmds and every revoked_readback_links entry must
        # match concrete dispatched commands in corr._commands.
        for scid in corr._seen_readback_cmds.values():
            _require(
                scid in corr._commands,
                "seen_readback_cmds references unknown command_id",
            )
        for rid, link in corr._revoked_readback_links.items():
            for cid in link["command_ids"]:
                _require(
                    cid in corr._commands,
                    "revoked_readback_links references unknown command_id",
                )
                linked_cmd = corr._commands[cid]
                _require(
                    linked_cmd.dispatched_to_host
                    and linked_cmd.status == CorrelationStatus.UNKNOWN
                    and linked_cmd.status_reason in _REVOCATION_REASONS,
                    "revoked_readback_links command must be dispatched revoked UNKNOWN command",
                )
                _require(
                    rid in linked_cmd.revoked_readback_ids,
                    "revoked_readback_links command missing rid in cmd.revoked_readback_ids",
                )
            pcid = link["proven_command_id"]
            if pcid is not None:
                p_cmd = corr._commands[pcid]
                _require(
                    rid in p_cmd.revoked_proven_readback_ids,
                    "revoked_readback_links proven_command_id missing rid in cmd.revoked_proven_readback_ids",
                )
        distinct_recorded_rids = (
            corr._seen_readback_set
            | corr._revoked_readback_ids
            | seen_proven_rids
        )
        extra_conflict_rec = (
            1
            if seen_revoked_proven_rids
            and all(
                corr._revoked_readback_links[rid]["proven_command_id"] is not None
                for rid in corr._revoked_readback_ids
            )
            else 0
        )
        min_corr_seq = (
            len(distinct_recorded_rids)
            + extra_conflict_rec
            + undispatched_cmd_count
        )
        _require(
            corr._corr_seq >= min_corr_seq,
            "corr_seq smaller than minimum correlation count implied by correlator state",
        )
        return corr


@dataclass(frozen=True, slots=True)
class ObservedBaseOrder:
    """Actual order observed from the unmodified base controller (separate from shadow candidates)."""
    base_order_id: str
    match_id: str
    match_generation: int
    seat: int
    tick: int
    unit_id: int
    unit_generation: int
    group_slot: int | None
    group_generation: int | None
    order: UnitOrderSpec
    lease_kind: LeaseKind
    source: str = "base_controller"
    command_id: str = ""

    def __post_init__(self) -> None:
        _require(isinstance(self.base_order_id, str) and bool(self.base_order_id.strip()),
                 "invalid base_order_id")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()),
                 "invalid match_id")
        _require(_is_int(self.match_generation) and self.match_generation >= 1,
                 "invalid match_generation")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid tick")
        _require(_is_int(self.unit_id) and self.unit_id >= 0, "invalid unit_id")
        _require(_is_int(self.unit_generation) and self.unit_generation >= 1,
                 "invalid unit_generation")
        if self.group_slot is not None:
            _require(
                _is_int(self.group_slot)
                and PER_GROUP_SLOT_MIN <= self.group_slot <= PER_GROUP_SLOT_MAX,
                "invalid group_slot",
            )
            _require(_is_int(self.group_generation) and self.group_generation >= 1,
                     "invalid group_generation")
        else:
            _require(self.group_generation is None, "group_generation without group_slot")
        _require(isinstance(self.order, UnitOrderSpec), "invalid order")
        _require(self.order.unit_id == self.unit_id, "ObservedBaseOrder order.unit_id mismatch")
        _require(isinstance(self.lease_kind, LeaseKind), "invalid lease_kind")
        _require(isinstance(self.source, str) and bool(self.source.strip()), "invalid source")
        _require(isinstance(self.command_id, str), "invalid command_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_order_id": self.base_order_id,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "tick": self.tick,
            "unit_id": self.unit_id,
            "unit_generation": self.unit_generation,
            "group_slot": self.group_slot,
            "group_generation": self.group_generation,
            "order": self.order.to_dict(),
            "lease_kind": self.lease_kind.value,
            "source": self.source,
            "command_id": self.command_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObservedBaseOrder:
        _require(isinstance(data, dict), "ObservedBaseOrder must be dict")
        _require(set(data) == {
            "base_order_id", "match_id", "match_generation", "seat", "tick",
            "unit_id", "unit_generation", "group_slot", "group_generation",
            "order", "lease_kind", "source", "command_id",
        }, "invalid ObservedBaseOrder keys")
        _require(isinstance(data["base_order_id"], str) and bool(data["base_order_id"].strip()),
                 "invalid base_order_id")
        _require(isinstance(data["match_id"], str) and bool(data["match_id"].strip()),
                 "invalid match_id")
        _require(_is_int(data["match_generation"]) and data["match_generation"] >= 1,
                 "invalid match_generation")
        _require(_is_int(data["seat"]) and data["seat"] >= 0, "invalid seat")
        _require(_is_int(data["tick"]) and data["tick"] >= 0, "invalid tick")
        _require(_is_int(data["unit_id"]) and data["unit_id"] >= 0, "invalid unit_id")
        _require(_is_int(data["unit_generation"]) and data["unit_generation"] >= 1,
                 "invalid unit_generation")
        gs = data["group_slot"]
        gg = data["group_generation"]
        if gs is not None:
            _require(_is_int(gs) and PER_GROUP_SLOT_MIN <= gs <= PER_GROUP_SLOT_MAX,
                     "invalid group_slot")
            _require(_is_int(gg) and gg >= 1, "invalid group_generation")
        else:
            _require(gg is None, "group_generation without group_slot")
        _require(isinstance(data["source"], str) and bool(data["source"].strip()), "invalid source")
        _require(isinstance(data["command_id"], str), "invalid command_id")
        return cls(
            base_order_id=data["base_order_id"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            tick=data["tick"],
            unit_id=data["unit_id"],
            unit_generation=data["unit_generation"],
            group_slot=gs,
            group_generation=gg,
            order=UnitOrderSpec.from_dict(data["order"]),
            lease_kind=LeaseKind(data["lease_kind"]),
            source=data["source"],
            command_id=data["command_id"],
        )


@dataclass(frozen=True, slots=True)
class ShadowCandidateRecord:
    """Unexecuted shadow candidate proposal, directive, yield, or transition record.

    Invariant: ``executed_on_host`` is ALWAYS ``False`` and ``execution_stage`` is ALWAYS
    ``"shadow_candidate_only"`` in Stage 2 read-only bypass mode.
    """
    record_id: str
    match_id: str
    match_generation: int
    seat: int
    tick: int
    candidate_kind: str  # "order_proposal" | "lease_directive" | "base_yield" | "proposal_denied" | "transition"
    task_id: str | None
    goal_id: str | None
    lease_id: int | None
    grant_seq: int | None
    revoke_seq: int | None
    command_seq: int
    unit_ids: tuple[int, ...]
    unit_generations: dict[int, int]
    group_slots: tuple[int, ...]
    group_generations: dict[int, int]
    reason: str
    executed_on_host: bool = False
    execution_stage: str = "shadow_candidate_only"
    control_authority: str = "base_only"
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(self.executed_on_host is False,
                 "Stage 2 shadow bypass MUST NEVER mark executed_on_host=True")
        _require(self.execution_stage == "shadow_candidate_only",
                 "Stage 2 shadow candidate must keep execution_stage='shadow_candidate_only'")
        _require(self.control_authority == "base_only",
                 "Stage 2 shadow bypass must keep control_authority='base_only'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "tick": self.tick,
            "candidate_kind": self.candidate_kind,
            "task_id": self.task_id,
            "goal_id": self.goal_id,
            "lease_id": self.lease_id,
            "grant_seq": self.grant_seq,
            "revoke_seq": self.revoke_seq,
            "command_seq": self.command_seq,
            "unit_ids": list(self.unit_ids),
            "unit_generations": {str(k): v for k, v in sorted(self.unit_generations.items())},
            "group_slots": list(self.group_slots),
            "group_generations": {str(k): v for k, v in sorted(self.group_generations.items())},
            "reason": self.reason,
            "executed_on_host": self.executed_on_host,
            "execution_stage": self.execution_stage,
            "control_authority": self.control_authority,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShadowCandidateRecord:
        _require(isinstance(data, dict), "ShadowCandidateRecord must be dict")
        _require(set(data) == {
            "record_id", "match_id", "match_generation", "seat", "tick", "candidate_kind",
            "task_id", "goal_id", "lease_id", "grant_seq", "revoke_seq", "command_seq",
            "unit_ids", "unit_generations", "group_slots", "group_generations",
            "reason", "executed_on_host", "execution_stage", "control_authority", "detail",
        }, "invalid ShadowCandidateRecord keys")
        _require(isinstance(data["record_id"], str) and bool(data["record_id"].strip()),
                 "invalid record_id")
        _require(isinstance(data["match_id"], str) and bool(data["match_id"].strip()),
                 "invalid match_id")
        _require(_is_int(data["match_generation"]) and data["match_generation"] >= 1,
                 "invalid match_generation")
        _require(_is_int(data["seat"]) and data["seat"] >= 0, "invalid seat")
        _require(_is_int(data["tick"]) and data["tick"] >= 0, "invalid tick")
        _require(
            data["candidate_kind"] in (
                "order_proposal", "lease_directive", "base_yield", "proposal_denied", "transition"
            ),
            "invalid candidate_kind",
        )
        _require(_is_int(data["command_seq"]) and data["command_seq"] >= 0, "invalid command_seq")
        _require(isinstance(data["unit_ids"], list), "unit_ids must be list")
        _require(isinstance(data["unit_generations"], dict), "unit_generations must be dict")
        _require(isinstance(data["group_slots"], list), "group_slots must be list")
        _require(isinstance(data["group_generations"], dict), "group_generations must be dict")
        _require(isinstance(data["detail"], dict), "detail must be dict")
        return cls(
            record_id=data["record_id"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            tick=data["tick"],
            candidate_kind=data["candidate_kind"],
            task_id=data["task_id"],
            goal_id=data["goal_id"],
            lease_id=data["lease_id"],
            grant_seq=data["grant_seq"],
            revoke_seq=data["revoke_seq"],
            command_seq=data["command_seq"],
            unit_ids=tuple(data["unit_ids"]),
            unit_generations={int(k): int(v) for k, v in data["unit_generations"].items()},
            group_slots=tuple(data["group_slots"]),
            group_generations={int(k): int(v) for k, v in data["group_generations"].items()},
            reason=data["reason"],
            executed_on_host=data["executed_on_host"],
            execution_stage=data["execution_stage"],
            control_authority=data["control_authority"],
            detail=dict(data["detail"]),
        )


class ShadowJournal:
    """Strictly separated, queryable shadow log correlatable by match/seat/unit/generation/tick."""

    def __init__(self, *, max_entries_per_stream: int = 2048) -> None:
        _require(_is_int(max_entries_per_stream) and max_entries_per_stream > 0,
                 "invalid max_entries_per_stream")
        self._max_entries = max_entries_per_stream
        self.observations: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.base_actual_orders: list[dict[str, Any]] = []
        self.shadow_candidates: list[dict[str, Any]] = []
        self.readback_correlations: list[dict[str, Any]] = []

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def _append(self, bucket: list[dict[str, Any]], row: dict[str, Any]) -> None:
        bucket.append(row)
        if len(bucket) > self._max_entries:
            del bucket[:-self._max_entries]

    def add_observation(self, frame: ObservedHostFrame) -> None:
        self._append(self.observations, frame.summary_dict())

    def add_event(self, ev: AnnotatedEvent) -> None:
        self._append(self.events, ev.to_dict())

    def add_base_order(self, order: ObservedBaseOrder) -> None:
        self._append(self.base_actual_orders, order.to_dict())

    def add_shadow_candidate(self, cand: ShadowCandidateRecord) -> None:
        self._append(self.shadow_candidates, cand.to_dict())

    def add_correlation(self, corr: ReadbackCorrelationRecord) -> None:
        self._append(self.readback_correlations, corr.to_dict())

    def correlate(
        self,
        *,
        match_id: str | None = None,
        match_generation: int | None = None,
        seat: int | None = None,
        unit_id: int | None = None,
        unit_generation: int | None = None,
        group_slot: int | None = None,
        group_generation: int | None = None,
        min_tick: int | None = None,
        max_tick: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return correlated slices across all five separated streams."""

        def _matches_common(row: dict[str, Any]) -> bool:
            if match_id is not None and row.get("match_id") != match_id:
                return False
            if match_generation is not None and row.get("match_generation") != match_generation:
                return False
            if seat is not None and row.get("seat") != seat:
                return False
            tick = row.get("tick")
            if min_tick is not None and (tick is None or tick < min_tick):
                return False
            if max_tick is not None and (tick is None or tick > max_tick):
                return False
            return True

        def _matches_obs(row: dict[str, Any]) -> bool:
            if not _matches_common(row):
                return False
            if unit_id is not None:
                gens = row.get("live_unit_generations", {})
                if str(unit_id) not in gens:
                    return False
                if unit_generation is not None and gens[str(unit_id)] != unit_generation:
                    return False
            if group_slot is not None:
                ggens = row.get("active_group_generations", {})
                if str(group_slot) not in ggens:
                    return False
                if group_generation is not None and ggens[str(group_slot)] != group_generation:
                    return False
            return True

        def _matches_multi(row: dict[str, Any], units_key: str) -> bool:
            if not _matches_common(row):
                return False
            if unit_id is not None:
                if unit_id not in row.get(units_key, ()):
                    return False
                if unit_generation is not None:
                    ug = row.get("unit_generations", {}).get(str(unit_id))
                    if ug != unit_generation:
                        return False
            if group_slot is not None:
                if group_slot not in row.get("group_slots", ()):
                    return False
                if group_generation is not None:
                    gg = row.get("group_generations", {}).get(str(group_slot))
                    if gg != group_generation:
                        return False
            return True

        def _matches_single(row: dict[str, Any]) -> bool:
            if not _matches_common(row):
                return False
            if unit_id is not None and row.get("unit_id") != unit_id:
                return False
            if unit_generation is not None and row.get("unit_generation") != unit_generation:
                return False
            if group_slot is not None and row.get("group_slot") != group_slot:
                return False
            if group_generation is not None and row.get("group_generation") != group_generation:
                return False
            return True

        return {
            "observations": [r for r in self.observations if _matches_obs(r)],
            "events": [r for r in self.events if _matches_multi(r, "subject_units")],
            "base_actual_orders": [r for r in self.base_actual_orders if _matches_single(r)],
            "shadow_candidates": [r for r in self.shadow_candidates if _matches_multi(r, "unit_ids")],
            "readback_correlations": [r for r in self.readback_correlations if _matches_single(r)],
        }

    def verify_separation_invariants(self) -> None:
        """Verify strict stream separation and read-only shadow guarantees."""
        for row in self.shadow_candidates:
            _require(row.get("executed_on_host") is False,
                     "shadow candidate illegally marked executed_on_host=True")
            _require(row.get("execution_stage") == "shadow_candidate_only",
                     "shadow candidate missing shadow_candidate_only execution_stage")
            _require(row.get("control_authority") == "base_only",
                     "shadow candidate missing base_only control_authority")
        base_ids = {r.get("base_order_id") for r in self.base_actual_orders}
        cand_ids = {r.get("record_id") for r in self.shadow_candidates}
        _require(not (base_ids & cand_ids), "base order ID collided with shadow candidate ID")
        for row in self.readback_correlations:
            if row.get("status") == CorrelationStatus.PROVEN_EFFECTIVE.value:
                _require(
                    row.get("source_kind") == ReadbackSourceKind.REAL_HOST_READBACK.value,
                    "PROVEN_EFFECTIVE correlation without real_host_readback source",
                )
                _require(
                    row.get("command_origin") != "shadow_candidate",
                    "shadow_candidate command illegally marked PROVEN_EFFECTIVE",
                )

    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_entries": self._max_entries,
            "observations": list(self.observations),
            "events": list(self.events),
            "base_actual_orders": list(self.base_actual_orders),
            "shadow_candidates": list(self.shadow_candidates),
            "readback_correlations": list(self.readback_correlations),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShadowJournal:
        _require(isinstance(data, dict), "ShadowJournal must be dict")
        _require(set(data) == {
            "max_entries", "observations", "events", "base_actual_orders",
            "shadow_candidates", "readback_correlations",
        }, "invalid ShadowJournal keys")
        j = cls(max_entries_per_stream=data["max_entries"])
        for key in ("observations", "events", "base_actual_orders",
                    "shadow_candidates", "readback_correlations"):
            rows = data[key]
            _require(isinstance(rows, list), f"journal.{key} must be list")
            _require(len(rows) <= j._max_entries, f"journal.{key} exceeds max_entries")
            setattr(j, key, list(rows))
        for row in j.observations:
            _require(isinstance(row, dict), "journal observation row must be dict")
            _require(isinstance(row.get("match_id"), str) and bool(row["match_id"].strip()),
                     "invalid observation match_id")
            _require(_is_int(row.get("match_generation")) and row["match_generation"] >= 1,
                     "invalid observation match_generation")
            _require(_is_int(row.get("seat")) and row["seat"] >= 0, "invalid observation seat")
            _require(_is_int(row.get("tick")) and row["tick"] >= 0, "invalid observation tick")
            _require(_is_int(row.get("time_ms")) and row["time_ms"] >= 0, "invalid observation time_ms")
            ObservationSource(row["source"])
            _require(isinstance(row.get("clock_rollback"), bool), "invalid observation clock_rollback")
        for row in j.events:
            _require(isinstance(row, dict), "journal event row must be dict")
            _require(isinstance(row.get("event_id"), str) and bool(row["event_id"].strip()),
                     "invalid event_id")
            _require(isinstance(row.get("match_id"), str) and bool(row["match_id"].strip()),
                     "invalid event match_id")
            _require(_is_int(row.get("match_generation")) and row["match_generation"] >= 1,
                     "invalid event match_generation")
            _require(_is_int(row.get("seat")) and row["seat"] >= 0, "invalid event seat")
            _require(_is_int(row.get("tick")) and row["tick"] >= 0, "invalid event tick")
            EventKind(row["kind"])
            ObservationSource(row["source"])
        for row in j.base_actual_orders:
            ObservedBaseOrder.from_dict(row)
        for row in j.shadow_candidates:
            ShadowCandidateRecord.from_dict(row)
        for row in j.readback_correlations:
            ReadbackCorrelationRecord.from_dict(row)
        j.verify_separation_invariants()
        return j


@dataclass(frozen=True, slots=True)
class ShadowStepReport:
    """Read-only telemetry returned by one ``ShadowBypassSession.observe_step`` call."""
    frame: ObservedHostFrame
    events: tuple[AnnotatedEvent, ...]
    base_orders: tuple[ObservedBaseOrder, ...]
    readback_correlations: tuple[ReadbackCorrelationRecord, ...]
    shadow_candidates: tuple[ShadowCandidateRecord, ...]
    machine_result: StepResult
    host_control_modified: bool = False


class ShadowBypassSession:
    """Read-only shadow bypass adapter binding PER/XS host observations to ``TaskStateMachine``.

    Guarantees:
    - Holds NO reference to any live ``World``, ``CommandControl``, or base controller.
    - NEVER executes proposed orders or alters base controller authority.
    - Strictly enforces unmodified ``TaskStateMachine`` ownership, handover, cooldown,
      debounce, clock-rollback, cross-match reset, and snapshot invariants via public API only.
    - Separates events, base actual orders, shadow candidates (all marked
      ``executed_on_host=False``), and readback correlations in ``ShadowJournal``.
    """

    def __init__(
        self,
        match_id: str,
        seat: int,
        *,
        task_config: TaskConfig | None = None,
        evaluator: TaskEvaluator | None = None,
        max_readback_delay_ticks: int = 2,
        max_seen_readback_ids: int = 512,
        max_journal_entries: int = 2048,
        route_blocked_ticks: int = 3,
        progress_stall_ticks: int = 5,
        hazard_margin: float = 1.5,
        host_profile: str = "pinned_sim_command_control",
    ) -> None:
        self._match_id = match_id
        self._seat = seat
        self._host_profile = host_profile
        self._capability = build_host_capability_report(host_profile)
        self._obs_adapter = PerXsObservationAdapter(match_id, seat, hazard_margin=hazard_margin)
        self._event_extractor = HostEventExtractor(
            route_blocked_ticks=route_blocked_ticks,
            progress_stall_ticks=progress_stall_ticks,
        )
        self._correlator = ReadbackCorrelator(
            match_id,
            seat,
            max_readback_delay_ticks=max_readback_delay_ticks,
            max_seen_readback_ids=max_seen_readback_ids,
            host_profile=host_profile,
        )
        self._machine = TaskStateMachine(
            match_id,
            seat,
            config=task_config,
            evaluator=evaluator,
        )
        self._journal = ShadowJournal(max_entries_per_stream=max_journal_entries)
        self._cand_seq = 0
        self._base_order_seq = 0
        self._cmd_seq = 0
        self._last_frame: ObservedHostFrame | None = None
        self._awaiting_post_recovery_frame: bool = False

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
    def capability_report(self) -> HostCapabilityReport:
        return self._capability

    @property
    def machine(self) -> TaskStateMachine:
        return self._machine

    @property
    def correlator(self) -> ReadbackCorrelator:
        return self._correlator

    @property
    def tracker(self) -> IdentityTracker:
        return self._obs_adapter.tracker

    @property
    def journal(self) -> ShadowJournal:
        return self._journal

    @property
    def last_frame(self) -> ObservedHostFrame | None:
        return self._last_frame

    @property
    def awaiting_post_recovery_frame(self) -> bool:
        return self._awaiting_post_recovery_frame

    def _validate_session_frame(
        self,
        frame: ObservedHostFrame,
        *,
        allow_rollback_frame: bool = False,
    ) -> None:
        _require(isinstance(frame, ObservedHostFrame), "expected ObservedHostFrame")
        _require(frame.observation.seat == self.seat, "cross-seat observation frame rejected")
        _require(frame.observation.match_id == self.match_id, "cross-match observation frame rejected")
        _require(
            frame.match_generation == self.match_generation,
            "stale or mismatched match_generation frame rejected",
        )
        _require(
            self._last_frame is not None,
            "no active observed frame in session (observe_step required first)",
        )
        _require(
            frame == self._last_frame,
            "observation frame does not match current session frame",
        )
        if not allow_rollback_frame:
            _require(
                not frame.clock_rollback
                and not self._obs_adapter.tracker.clock_fault
                and not self._machine.clock_fault,
                "cannot record base order during clock_rollback fault",
            )

    def _require_live_unit_track(
        self,
        unit_id: int,
        frame: ObservedHostFrame,
    ) -> tuple[ObservedOwnUnit, UnitIdentityTrack]:
        u_obs = frame.observation.own_unit(unit_id)
        _require(
            u_obs is not None and u_obs.hp > 0.0,
            f"unit {unit_id} is not a live own unit in current seat frame",
        )
        tr = frame.unit_tracks.get(unit_id)
        tracker_tr = self._obs_adapter.tracker.unit_track(unit_id)
        _require(
            tr is not None
            and tr.alive
            and tr == tracker_tr
            and tr.match_id == self.match_id
            and tr.match_generation == self.match_generation
            and tr.seat == self.seat,
            f"unit {unit_id} identity track missing or mismatched in seat tracker",
        )
        if tr.group_slot is not None:
            gtr = frame.group_tracks.get(tr.group_slot)
            _require(
                gtr is not None
                and gtr.active
                and gtr.group_generation == tr.group_generation
                and unit_id in gtr.member_unit_ids
                and gtr == self._obs_adapter.tracker.group_track(tr.group_slot),
                f"unit {unit_id} group slot binding inconsistent with seat tracker",
            )
        return u_obs, tr

    def _next_cand_id(self) -> str:
        self._cand_seq += 1
        return f"scand-{self._seat}-{self._cand_seq}"

    def _next_base_order_id(self) -> str:
        self._base_order_seq += 1
        return f"border-{self._seat}-{self._base_order_seq}"

    def _next_cmd_id(self, prefix: str) -> str:
        self._cmd_seq += 1
        return f"{prefix}-{self._seat}-{self._cmd_seq}"

    def _unit_meta(
        self,
        unit_ids: Sequence[int],
        frame: ObservedHostFrame | None = None,
    ) -> tuple[dict[int, int], tuple[int, ...], dict[int, int]]:
        tracks = frame.unit_tracks if frame is not None else self._obs_adapter.tracker.all_unit_tracks()
        u_gens: dict[int, int] = {}
        g_slots: set[int] = set()
        g_gens: dict[int, int] = {}
        for u in unit_ids:
            tr = tracks.get(u)
            if tr is not None:
                u_gens[u] = tr.unit_generation
                if tr.group_slot is not None and tr.group_generation is not None:
                    g_slots.add(tr.group_slot)
                    g_gens[tr.group_slot] = tr.group_generation
        return u_gens, tuple(sorted(g_slots)), g_gens

    def register_goal(self, goal: Goal) -> Goal:
        return self._machine.register_goal(goal)

    def reset_for_new_match(self, new_match_id: str, *, reason: str = "new_match") -> tuple[TransitionRecord, ...]:
        self._obs_adapter.reset_for_new_match(new_match_id)
        self._event_extractor.reset()
        self._correlator.reset_for_new_match(new_match_id, self._obs_adapter.tracker.match_generation)
        self._last_frame = None
        self._awaiting_post_recovery_frame = False
        return self._machine.reset_for_new_match(new_match_id, reason=reason)

    def recover_clock(self, tick: int, *, time_ms: int | None = None) -> None:
        was_fault = self._obs_adapter.tracker.clock_fault or self._machine.clock_fault
        prev_tick = self._obs_adapter.tracker.last_tick
        prev_time_ms = self._obs_adapter.tracker.last_time_ms
        self._obs_adapter.recover_clock(tick, time_ms=time_ms)
        self._machine.recover_clock(tick)
        clock_advanced = (
            prev_tick is None
            or tick > prev_tick
            or (time_ms is not None and prev_time_ms is not None and time_ms > prev_time_ms)
        )
        if was_fault or clock_advanced:
            self._last_frame = None
            self._awaiting_post_recovery_frame = True

    def _log_proposal_outcome(
        self,
        outcome: ProposalOutcome,
        *,
        tick: int,
        request: TaskProposalRequest,
        frame: ObservedHostFrame,
        candidate_origin: str,
    ) -> list[ShadowCandidateRecord]:
        out: list[ShadowCandidateRecord] = []
        u_gens, g_slots, g_gens = self._unit_meta(request.unit_ids, frame)
        if not outcome.accepted:
            rec = ShadowCandidateRecord(
                record_id=self._next_cand_id(),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                tick=tick,
                candidate_kind="proposal_denied",
                task_id=None,
                goal_id=request.goal_id,
                lease_id=None,
                grant_seq=None,
                revoke_seq=None,
                command_seq=0,
                unit_ids=tuple(sorted(request.unit_ids)),
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
                reason=outcome.reason,
                detail={"origin": candidate_origin},
            )
            self._journal.add_shadow_candidate(rec)
            out.append(rec)
        if outcome.lease_directive is not None:
            d = outcome.lease_directive
            rec = ShadowCandidateRecord(
                record_id=self._next_cand_id(),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                tick=tick,
                candidate_kind="lease_directive",
                task_id=d.task_id,
                goal_id=request.goal_id,
                lease_id=d.lease_id,
                grant_seq=d.grant_seq,
                revoke_seq=d.revoke_seq,
                command_seq=0,
                unit_ids=d.unit_ids,
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
                reason=f"{d.directive_kind}:{d.reason}",
                detail={"directive_kind": d.directive_kind, "origin": candidate_origin},
            )
            self._journal.add_shadow_candidate(rec)
            out.append(rec)
        if outcome.order_proposal is not None:
            p = outcome.order_proposal
            rec = ShadowCandidateRecord(
                record_id=self._next_cand_id(),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                tick=tick,
                candidate_kind="order_proposal",
                task_id=p.task_id,
                goal_id=request.goal_id,
                lease_id=p.lease_id,
                grant_seq=p.lease_grant_seq,
                revoke_seq=None,
                command_seq=p.command_seq,
                unit_ids=tuple(o.unit_id for o in p.orders),
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
                reason=f"plan={p.plan_id}",
                detail={
                    "proposal_id": p.proposal_id,
                    "action_id": p.action_id,
                    "orders": [o.to_dict() for o in p.orders],
                    "origin": candidate_origin,
                },
            )
            self._journal.add_shadow_candidate(rec)
            out.append(rec)
        if outcome.base_yield is not None:
            y = outcome.base_yield
            rec = ShadowCandidateRecord(
                record_id=self._next_cand_id(),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                tick=tick,
                candidate_kind="base_yield",
                task_id=y.task_id,
                goal_id=y.goal_id,
                lease_id=y.lease_id,
                grant_seq=None,
                revoke_seq=None,
                command_seq=0,
                unit_ids=y.unit_ids,
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
                reason=y.reason,
                detail={
                    "ownership_settled": y.ownership_settled,
                    "pending_handover_unit_ids": list(y.pending_handover_unit_ids),
                    "contended_unit_ids": list(y.contended_unit_ids),
                    "invalid_unit_ids": list(y.invalid_unit_ids),
                },
            )
            self._journal.add_shadow_candidate(rec)
            out.append(rec)
        return out

    def propose_shadow_candidate(
        self,
        request: TaskProposalRequest,
        frame: ObservedHostFrame,
    ) -> ProposalOutcome:
        """Propose an UNEXECUTED shadow candidate task (never sent to the real host).

        Registers the candidate order in ``ReadbackCorrelator`` with ``dispatched_to_host=False``
        so it is permanently logged as ``UNKNOWN`` (``shadow_candidate_not_executed_on_host``)
        and NEVER falsely promoted to ``PROVEN_EFFECTIVE``.
        """
        self._validate_session_frame(frame, allow_rollback_frame=True)
        if self._obs_adapter.tracker.clock_fault and not self._machine.clock_fault:
            outcome = ProposalOutcome(accepted=False, reason="clock_rollback_fault")
        else:
            outcome = self._machine.propose_task(request, frame.observation)
        self._log_proposal_outcome(
            outcome,
            tick=frame.observation.tick,
            request=request,
            frame=frame,
            candidate_origin="shadow_candidate",
        )
        if outcome.accepted and outcome.order_proposal is not None and outcome.lease is not None:
            prop = outcome.order_proposal
            lease = outcome.lease
            for order in prop.orders:
                u_obs, tr = self._require_live_unit_track(order.unit_id, frame)
                cmd = TrackedCommand(
                    command_id=self._next_cmd_id("scmd"),
                    origin="shadow_candidate",
                    dispatched_to_host=False,
                    match_id=self.match_id,
                    match_generation=self.match_generation,
                    seat=self.seat,
                    sent_tick=frame.observation.tick,
                    expires_tick=lease.expires_tick,
                    unit_id=order.unit_id,
                    unit_generation=tr.unit_generation,
                    lease_kind=lease.kind,
                    expected_order=order,
                    group_slot=tr.group_slot,
                    group_generation=tr.group_generation,
                    lease_id=lease.lease_id,
                    lease_grant_seq=lease.grant_seq,
                    command_seq=prop.command_seq,
                    action_id=prop.action_id,
                    pre_order_queue=u_obs.queue,
                )
                corr = self._correlator.register_command(cmd)
                if corr is not None:
                    self._journal.add_correlation(corr)
        return outcome

    def propose_observed_base_task(
        self,
        request: TaskProposalRequest,
        frame: ObservedHostFrame,
        *,
        base_orders: Sequence[UnitOrderSpec],
    ) -> ProposalOutcome:
        """Open a shadow-observed task bound to orders actually dispatched by the base controller.

        Does NOT execute anything on the host and does NOT mark the order effective immediately.
        The base orders are logged separately in ``base_actual_orders`` and correlated strictly
        against subsequent post-step real host readbacks before ``TaskStateMachine`` can enter
        ``EXECUTING``. On offline/unverified host profiles where real execution proof is
        unavailable, correlation remains ``UNKNOWN`` and T0 tasks never falsely enter ``EXECUTING``.
        """
        self._validate_session_frame(frame, allow_rollback_frame=True)
        _require(request.candidate is not None, "observed base task requires candidate matching base_orders")
        _require(
            isinstance(base_orders, Sequence) and not isinstance(base_orders, (str, bytes)),
            "base_orders must be sequence of UnitOrderSpec",
        )
        base_map: dict[int, UnitOrderSpec] = {}
        for bo in base_orders:
            _require(isinstance(bo, UnitOrderSpec), "base_orders entries must be UnitOrderSpec")
            _require(bo.unit_id not in base_map, f"duplicate unit_id {bo.unit_id} in base_orders")
            if not frame.clock_rollback:
                self._require_live_unit_track(bo.unit_id, frame)
            base_map[bo.unit_id] = bo
        for o in request.candidate.orders:
            _require(
                o.unit_id in base_map and _orders_match(o, base_map[o.unit_id]),
                "observed base task orders must exactly match actually dispatched base_orders",
            )
        if self._obs_adapter.tracker.clock_fault and not self._machine.clock_fault:
            outcome = ProposalOutcome(accepted=False, reason="clock_rollback_fault")
        else:
            outcome = self._machine.propose_task(request, frame.observation)
        self._log_proposal_outcome(
            outcome,
            tick=frame.observation.tick,
            request=request,
            frame=frame,
            candidate_origin="observed_base_task_shadow",
        )
        if outcome.accepted and outcome.order_proposal is not None and outcome.lease is not None:
            prop = outcome.order_proposal
            lease = outcome.lease
            for order in prop.orders:
                u_obs, tr = self._require_live_unit_track(order.unit_id, frame)
                cmd_id = self._next_cmd_id("bcmd")
                cmd = TrackedCommand(
                    command_id=cmd_id,
                    origin="base_controller",
                    dispatched_to_host=True,
                    match_id=self.match_id,
                    match_generation=self.match_generation,
                    seat=self.seat,
                    sent_tick=frame.observation.tick,
                    expires_tick=lease.expires_tick,
                    unit_id=order.unit_id,
                    unit_generation=tr.unit_generation,
                    lease_kind=lease.kind,
                    expected_order=order,
                    group_slot=tr.group_slot,
                    group_generation=tr.group_generation,
                    lease_id=lease.lease_id,
                    lease_grant_seq=lease.grant_seq,
                    command_seq=prop.command_seq,
                    action_id=prop.action_id,
                    pre_order_queue=u_obs.queue,
                )
                self._correlator.register_command(cmd)
                self._journal.add_base_order(ObservedBaseOrder(
                    base_order_id=self._next_base_order_id(),
                    match_id=self.match_id,
                    match_generation=self.match_generation,
                    seat=self.seat,
                    tick=frame.observation.tick,
                    unit_id=order.unit_id,
                    unit_generation=tr.unit_generation,
                    group_slot=tr.group_slot,
                    group_generation=tr.group_generation,
                    order=order,
                    lease_kind=lease.kind,
                    source="base_controller",
                    command_id=cmd_id,
                ))
        return outcome

    def record_base_order(
        self,
        order: UnitOrderSpec,
        frame: ObservedHostFrame,
        *,
        lease_kind: LeaseKind = LeaseKind.SQUAD,
        source: str = "base_controller",
        expires_tick: int | None = None,
    ) -> ObservedBaseOrder:
        """Record an actual base-controller order separately for readback correlation."""
        _require(isinstance(order, UnitOrderSpec), "expected UnitOrderSpec")
        _require(isinstance(lease_kind, LeaseKind), "invalid lease_kind")
        self._validate_session_frame(frame, allow_rollback_frame=False)
        u_obs, tr = self._require_live_unit_track(order.unit_id, frame)
        cmd_id = self._next_cmd_id("bcmd")
        cmd = TrackedCommand(
            command_id=cmd_id,
            origin="base_controller",
            dispatched_to_host=True,
            match_id=self.match_id,
            match_generation=self.match_generation,
            seat=self.seat,
            sent_tick=frame.observation.tick,
            expires_tick=expires_tick,
            unit_id=order.unit_id,
            unit_generation=tr.unit_generation,
            lease_kind=lease_kind,
            expected_order=order,
            group_slot=tr.group_slot,
            group_generation=tr.group_generation,
            pre_order_queue=u_obs.queue,
        )
        self._correlator.register_command(cmd)
        rec = ObservedBaseOrder(
            base_order_id=self._next_base_order_id(),
            match_id=self.match_id,
            match_generation=self.match_generation,
            seat=self.seat,
            tick=frame.observation.tick,
            unit_id=order.unit_id,
            unit_generation=tr.unit_generation,
            group_slot=tr.group_slot,
            group_generation=tr.group_generation,
            order=order,
            lease_kind=lease_kind,
            source=source,
            command_id=cmd_id,
        )
        self._journal.add_base_order(rec)
        return rec

    def observe_step(
        self,
        snapshot: HostRawSnapshot,
        *,
        base_orders: Sequence[tuple[UnitOrderSpec, LeaseKind]] = (),
        extra_readbacks: Sequence[ReadbackEvidence] = (),
        extra_events: Sequence[AnnotatedEvent] = (),
        auto_correlate_frame: bool = True,
        skip_frame_correlation_units: frozenset[int] = frozenset(),
        evaluator: TaskEvaluator | None = None,
    ) -> ShadowStepReport:
        """Advance the read-only shadow bypass session by one seat-local host snapshot."""
        frame = self._obs_adapter.adapt(snapshot)
        self._last_frame = frame
        self._awaiting_post_recovery_frame = False
        obs = frame.observation

        if frame.new_match_reset:
            self._event_extractor.reset()
            self._correlator.reset_for_new_match(obs.match_id, frame.match_generation)

        self._journal.add_observation(frame)

        recorded_base_orders: list[ObservedBaseOrder] = []
        all_correlations: list[ReadbackCorrelationRecord] = []
        all_receipts: list[HostReceipt] = []
        extracted_events: list[AnnotatedEvent] = []
        step_candidates: list[ShadowCandidateRecord] = []

        if not frame.clock_rollback:
            # 1. Explicit readback / non-readback evidence (rule_fired_only, xs_ack_only,
            #    sync_surrogate_reply, delayed/duplicate/conflicting real readbacks, release acks)
            if extra_readbacks:
                recs, rcpts = self._correlator.ingest_evidence(
                    extra_readbacks,
                    obs_tick=obs.tick,
                    unit_tracks=frame.unit_tracks,
                    group_tracks=frame.group_tracks,
                )
                all_correlations.extend(recs)
                all_receipts.extend(rcpts)

            # 2. Passive post-step real seat readback correlation for pending dispatched commands
            if auto_correlate_frame:
                recs, rcpts = self._correlator.correlate_from_frame(
                    frame,
                    skip_unit_ids=skip_frame_correlation_units,
                )
                all_correlations.extend(recs)
                all_receipts.extend(rcpts)

            # 3. Expire pending commands whose real readback never arrived
            t_recs, t_rcpts = self._correlator.expire_timeouts(obs.tick)
            all_correlations.extend(t_recs)
            all_receipts.extend(t_rcpts)

            # 4. Record any newly dispatched base orders observed at this tick (awaiting future readback)
            for order_spec, lkind in base_orders:
                recorded_base_orders.append(
                    self.record_base_order(order_spec, frame, lease_kind=lkind)
                )

            # 5. Extract observable seat-local events
            extracted_events.extend(
                self._event_extractor.extract(
                    snapshot,
                    frame,
                    tracked_goals=tuple(self._machine.goals().values()),
                )
            )
            for ex_ev in extra_events:
                _require(isinstance(ex_ev, AnnotatedEvent), "expected AnnotatedEvent")
                _require(
                    ex_ev.seat == self.seat and ex_ev.event.seat == self.seat,
                    "cross-seat event rejected",
                )
                _require(
                    ex_ev.match_id == self.match_id
                    and ex_ev.event.match_id == self.match_id
                    and ex_ev.match_generation == self.match_generation,
                    "cross-match event rejected",
                )
                extracted_events.append(ex_ev)

            for ev in extracted_events:
                self._journal.add_event(ev)
            for corr in all_correlations:
                self._journal.add_correlation(corr)
        else:
            # Fail-closed audit trail for any readback received during a clock rollback fault
            for ev in extra_readbacks:
                _require(isinstance(ev, ReadbackEvidence), "expected ReadbackEvidence")
                _require(ev.seat == self._seat, "cross-seat readback rejected")
                corr = ReadbackCorrelationRecord(
                    correlation_id=f"corr-rb-{self._seat}-{obs.tick}-{ev.readback_id}",
                    match_id=ev.match_id,
                    match_generation=ev.match_generation,
                    seat=ev.seat,
                    tick=obs.tick,
                    command_id=ev.command_id,
                    command_origin=None,
                    readback_id=ev.readback_id,
                    source_kind=ev.source_kind,
                    unit_id=ev.unit_id,
                    unit_generation=ev.unit_generation,
                    group_slot=ev.group_slot,
                    group_generation=ev.group_generation,
                    lease_id=ev.lease_id,
                    lease_grant_seq=ev.lease_grant_seq,
                    command_seq=ev.command_seq or 0,
                    status=CorrelationStatus.UNKNOWN,
                    reason="clock_rollback",
                    emitted_host_receipt=False,
                )
                all_correlations.append(corr)
                self._journal.add_correlation(corr)

        # 6. Step unmodified reference TaskStateMachine with seat-local obs, events, and ONLY proven receipts!
        step_res = self._machine.step(
            obs,
            events=tuple(e.event for e in extracted_events),
            receipts=tuple(all_receipts),
            evaluator=evaluator,
        )

        # 7. Log all shadow directives, proposals, yields, and transitions (ALL executed_on_host=False!)
        for d in step_res.lease_directives:
            u_gens, g_slots, g_gens = self._unit_meta(d.unit_ids, frame)
            rec = ShadowCandidateRecord(
                record_id=self._next_cand_id(),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                tick=obs.tick,
                candidate_kind="lease_directive",
                task_id=d.task_id,
                goal_id=None,
                lease_id=d.lease_id,
                grant_seq=d.grant_seq,
                revoke_seq=d.revoke_seq,
                command_seq=0,
                unit_ids=d.unit_ids,
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
                reason=f"{d.directive_kind}:{d.reason}",
                detail={"directive_kind": d.directive_kind},
            )
            self._journal.add_shadow_candidate(rec)
            step_candidates.append(rec)

        for p in step_res.order_proposals:
            uids = tuple(o.unit_id for o in p.orders)
            u_gens, g_slots, g_gens = self._unit_meta(uids, frame)
            rec = ShadowCandidateRecord(
                record_id=self._next_cand_id(),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                tick=obs.tick,
                candidate_kind="order_proposal",
                task_id=p.task_id,
                goal_id=None,
                lease_id=p.lease_id,
                grant_seq=p.lease_grant_seq,
                revoke_seq=None,
                command_seq=p.command_seq,
                unit_ids=uids,
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
                reason=f"plan={p.plan_id}",
                detail={
                    "proposal_id": p.proposal_id,
                    "action_id": p.action_id,
                    "orders": [o.to_dict() for o in p.orders],
                },
            )
            self._journal.add_shadow_candidate(rec)
            step_candidates.append(rec)

            # Register EVERY step-emitted OrderProposal as an UNEXECUTED shadow candidate!
            lease = self._machine.get_lease(p.lease_id)
            for order in p.orders:
                tr = frame.unit_tracks.get(order.unit_id)
                u_gen = tr.unit_generation if tr is not None else 1
                g_slot = tr.group_slot if tr is not None else None
                g_gen = tr.group_generation if tr is not None else None
                u_obs = obs.own_unit(order.unit_id)
                cmd = TrackedCommand(
                    command_id=self._next_cmd_id("scmd"),
                    origin="shadow_candidate",
                    dispatched_to_host=False,
                    match_id=self.match_id,
                    match_generation=self.match_generation,
                    seat=self.seat,
                    sent_tick=obs.tick,
                    expires_tick=lease.expires_tick if lease is not None else None,
                    unit_id=order.unit_id,
                    unit_generation=u_gen,
                    lease_kind=lease.kind if lease is not None else LeaseKind.SQUAD,
                    expected_order=order,
                    group_slot=g_slot,
                    group_generation=g_gen,
                    lease_id=p.lease_id,
                    lease_grant_seq=p.lease_grant_seq,
                    command_seq=p.command_seq,
                    action_id=p.action_id,
                    pre_order_queue=u_obs.queue if u_obs is not None else (),
                )
                corr = self._correlator.register_command(cmd)
                if corr is not None:
                    self._journal.add_correlation(corr)
                    all_correlations.append(corr)

        for y in step_res.base_yields:
            all_u = tuple(sorted(set((
                *y.unit_ids,
                *y.pending_handover_unit_ids,
                *y.contended_unit_ids,
                *y.invalid_unit_ids,
            ))))
            u_gens, g_slots, g_gens = self._unit_meta(all_u, frame)
            rec = ShadowCandidateRecord(
                record_id=self._next_cand_id(),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                tick=obs.tick,
                candidate_kind="base_yield",
                task_id=y.task_id,
                goal_id=y.goal_id,
                lease_id=y.lease_id,
                grant_seq=None,
                revoke_seq=None,
                command_seq=0,
                unit_ids=y.unit_ids,
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
                reason=y.reason,
                detail={
                    "ownership_settled": y.ownership_settled,
                    "pending_handover_unit_ids": list(y.pending_handover_unit_ids),
                    "contended_unit_ids": list(y.contended_unit_ids),
                    "invalid_unit_ids": list(y.invalid_unit_ids),
                },
            )
            self._journal.add_shadow_candidate(rec)
            step_candidates.append(rec)

        for tr_rec in step_res.transitions:
            task = self._machine.get_task(tr_rec.task_id) if tr_rec.task_id else None
            uids = task.unit_ids if task is not None else ()
            u_gens, g_slots, g_gens = self._unit_meta(uids, frame)
            rec = ShadowCandidateRecord(
                record_id=self._next_cand_id(),
                match_id=self.match_id,
                match_generation=self.match_generation,
                seat=self.seat,
                tick=tr_rec.tick,
                candidate_kind="transition",
                task_id=tr_rec.task_id,
                goal_id=task.goal_id if task is not None else None,
                lease_id=tr_rec.lease_id,
                grant_seq=None,
                revoke_seq=None,
                command_seq=0,
                unit_ids=uids,
                unit_generations=u_gens,
                group_slots=g_slots,
                group_generations=g_gens,
                reason=f"{tr_rec.kind.value}:{tr_rec.reason}",
                detail={
                    "transition_kind": tr_rec.kind.value,
                    "from_state": tr_rec.from_state,
                    "to_state": tr_rec.to_state,
                    "event_ids": list(tr_rec.event_ids),
                },
            )
            self._journal.add_shadow_candidate(rec)
            step_candidates.append(rec)

        return ShadowStepReport(
            frame=frame,
            events=tuple(extracted_events),
            base_orders=tuple(recorded_base_orders),
            readback_correlations=tuple(all_correlations),
            shadow_candidates=tuple(step_candidates),
            machine_result=step_res,
            host_control_modified=False,
        )

    def to_dict(self) -> dict[str, Any]:
        body = {
            "host_profile": self._host_profile,
            "obs_adapter": self._obs_adapter.to_dict(),
            "event_extractor": self._event_extractor.to_dict(),
            "correlator": self._correlator.to_dict(),
            "machine": self._machine.to_dict(),
            "journal": self._journal.to_dict(),
            "last_frame": self._last_frame.to_dict() if self._last_frame is not None else None,
            "awaiting_post_recovery_frame": self._awaiting_post_recovery_frame,
            "cand_seq": self._cand_seq,
            "base_order_seq": self._base_order_seq,
            "cmd_seq": self._cmd_seq,
        }
        return {
            "schema": ADAPTER_SCHEMA_VERSION,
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
        evaluator: TaskEvaluator | None = None,
    ) -> ShadowBypassSession:
        try:
            _require(isinstance(data, dict) and set(data) == {"schema", "body", "sha256"},
                     "invalid shadow session snapshot envelope")
            _require(data["schema"] == ADAPTER_SCHEMA_VERSION,
                     f"unsupported shadow adapter schema: {data['schema']!r}")
            body = data["body"]
            _require(isinstance(body, dict) and set(body) == SHADOW_SNAPSHOT_BODY_KEYS,
                     "snapshot body keys invalid")
            _require(isinstance(data["sha256"], str) and canonical_digest(body) == data["sha256"],
                     "shadow session snapshot digest mismatch")

            host_profile = body["host_profile"]
            _require(isinstance(host_profile, str), "invalid host_profile")
            capability = build_host_capability_report(host_profile)
            expected_can_prove = bool(capability.live_verified and capability.can_prove_real_execution)

            obs_adapter = PerXsObservationAdapter.from_dict(body["obs_adapter"])
            event_extractor = HostEventExtractor.from_dict(body["event_extractor"])
            correlator = ReadbackCorrelator.from_dict(body["correlator"])
            machine = TaskStateMachine.from_dict(body["machine"], evaluator=evaluator)
            journal = ShadowJournal.from_dict(body["journal"])
            raw_last_frame = body["last_frame"]
            last_frame = (
                ObservedHostFrame.from_dict(raw_last_frame)
                if raw_last_frame is not None
                else None
            )
            awaiting_post_recovery = body["awaiting_post_recovery_frame"]
            _require(isinstance(awaiting_post_recovery, bool), "invalid awaiting_post_recovery_frame")

            tracker = obs_adapter.tracker

            # 1. Host profile & capability alignment
            _require(
                correlator.host_profile == host_profile,
                "correlator host_profile disagrees with session host_profile",
            )
            _require(
                correlator.host_can_prove_real_execution == expected_can_prove,
                "correlator execution-proof capability disagrees with host_profile capability",
            )

            # 2. Seat / match / match_generation / clock / time alignment across all components
            _require(
                tracker.seat == machine.seat == correlator.seat,
                "cross-seat inconsistency in shadow snapshot",
            )
            _require(
                tracker.match_id == machine.match_id == correlator.match_id,
                "cross-match inconsistency in shadow snapshot",
            )
            _require(
                tracker.match_generation == machine.match_generation == correlator.match_generation,
                "match_generation inconsistency in shadow snapshot",
            )
            _require(
                tracker.last_tick == machine.last_tick,
                "tracker and machine last_tick misalignment in shadow snapshot",
            )
            cur_match_obs = [
                row for row in journal.observations
                if row["match_id"] == machine.match_id
                and row["match_generation"] == machine.match_generation
            ]
            latest_cur_obs = cur_match_obs[-1] if cur_match_obs else None

            if machine.clock_fault:
                _require(tracker.clock_fault, "clock_fault inconsistency in shadow snapshot")
            elif tracker.clock_fault:
                _require(
                    last_frame is not None
                    and last_frame.clock_rollback
                    and tracker.last_time_ms is not None
                    and (
                        last_frame.time_ms < tracker.last_time_ms
                        or any(
                            row["clock_rollback"] and row["time_ms"] < tracker.last_time_ms
                            for row in cur_match_obs
                        )
                    ),
                    "clock_fault inconsistency in shadow snapshot",
                )

            # 3. Current observation (last_frame) and explicit post-recovery intermediate state
            if awaiting_post_recovery:
                _require(
                    last_frame is None,
                    "awaiting_post_recovery_frame requires last_frame=None",
                )
                _require(
                    not tracker.clock_fault and not machine.clock_fault,
                    "awaiting_post_recovery_frame requires cleared clock_fault",
                )
                _require(
                    tracker.last_tick is not None and tracker.last_time_ms is not None,
                    "awaiting_post_recovery_frame requires recovered tracker clock",
                )
                if latest_cur_obs is None:
                    _require(
                        not tracker.all_unit_tracks() and not tracker.all_group_tracks(),
                        "awaiting_post_recovery_frame without observations cannot hold tracked identities",
                    )
                elif latest_cur_obs["clock_rollback"]:
                    has_real_rollback = (
                        any(t.kind == TransitionKind.TIME_ROLLBACK for t in machine.transitions())
                        or any(
                            row["clock_rollback"] and row["time_ms"] < tracker.last_time_ms
                            for row in cur_match_obs
                        )
                    )
                    _require(
                        has_real_rollback,
                        "awaiting_post_recovery_frame requires verified prior clock_rollback evidence",
                    )
                else:
                    clock_strictly_advanced = (
                        tracker.last_tick > latest_cur_obs["tick"]
                        or (
                            tracker.last_tick == latest_cur_obs["tick"]
                            and tracker.last_time_ms > latest_cur_obs["time_ms"]
                        )
                    )
                    _require(
                        clock_strictly_advanced,
                        "missing last_frame for observed shadow session tick",
                    )
            else:
                if last_frame is None:
                    _require(
                        tracker.last_tick is None and latest_cur_obs is None,
                        "missing last_frame for observed shadow session tick",
                    )
                else:
                    _require(
                        last_frame.observation.seat == machine.seat
                        and last_frame.observation.match_id == machine.match_id
                        and last_frame.match_generation == machine.match_generation,
                        "last_frame seat/match/generation mismatch",
                    )
                    _require(
                        last_frame.clock_rollback == tracker.clock_fault,
                        "last_frame clock_rollback disagrees with tracker clock_fault",
                    )
                    _require(
                        last_frame.unit_tracks == tracker.all_unit_tracks()
                        and last_frame.group_tracks == tracker.all_group_tracks(),
                        "last_frame identity tracks disagree with tracker",
                    )
                    if not last_frame.clock_rollback:
                        _require(
                            tracker.last_tick == last_frame.observation.tick
                            and tracker.last_time_ms == last_frame.time_ms,
                            "last_frame tick/time_ms disagrees with tracker",
                        )
                    else:
                        _require(tracker.last_tick is not None, "rollback last_frame requires tracker last_tick")
                    if journal.observations:
                        _require(
                            journal.observations[-1] == last_frame.summary_dict(),
                            "last_frame summary disagrees with latest journal observation",
                        )

            if tracker.last_tick is not None:
                if correlator.last_obs_tick is not None:
                    _require(
                        correlator.last_obs_tick <= tracker.last_tick,
                        "correlator last_obs_tick exceeds session last_tick",
                    )

            # 4. Offline capability vs T0 task/action confirmation consistency
            if not expected_can_prove:
                confirmed_states = frozenset((
                    TaskState.EXECUTING,
                    TaskState.ADJUSTING,
                    TaskState.INTERRUPTED,
                    TaskState.PAUSED,
                    TaskState.RESUMING,
                    TaskState.COMPLETED,
                ))
                for task in machine.tasks().values():
                    _require(
                        task.state not in confirmed_states,
                        "offline unverified session snapshot cannot contain host-confirmed executing task",
                    )
                    if task.current_action is not None:
                        _require(
                            task.current_action.status != ActionStatus.CONFIRMED,
                            "offline unverified session snapshot cannot contain confirmed action",
                        )

            # 5. Correlator <-> Tracker <-> Machine (leases/tasks/actions/orders/groups) consistency
            all_cmds = correlator.commands()
            all_utr = tracker.all_unit_tracks()
            all_gtr = tracker.all_group_tracks()
            for cmd in all_cmds.values():
                if tracker.last_tick is not None:
                    _require(cmd.sent_tick <= tracker.last_tick,
                             "tracked command sent_tick exceeds session last_tick")
                    if cmd.proven_tick is not None:
                        _require(cmd.proven_tick <= tracker.last_tick,
                                 "tracked command proven_tick exceeds session last_tick")
                _require(cmd.unit_id in all_utr, "tracked command references unit absent from tracker")
                _require(
                    cmd.unit_generation <= all_utr[cmd.unit_id].unit_generation,
                    "tracked command unit_generation exceeds tracker generation",
                )
                if cmd.group_slot is not None:
                    _require(
                        cmd.group_slot in all_gtr,
                        "tracked command references group_slot absent from tracker",
                    )
                    _require(
                        cmd.group_generation is not None
                        and cmd.group_generation <= all_gtr[cmd.group_slot].group_generation,
                        "tracked command group_generation exceeds tracker generation",
                    )
                if (
                    tracker.last_tick is not None
                    and not tracker.clock_fault
                    and not awaiting_post_recovery
                    and cmd.sent_tick == tracker.last_tick
                ):
                    cur_utr = all_utr[cmd.unit_id]
                    _require(
                        cmd.unit_generation == cur_utr.unit_generation
                        and cmd.group_slot == cur_utr.group_slot
                        and cmd.group_generation == cur_utr.group_generation,
                        "current-tick tracked command identity disagrees with tracker",
                    )
                if not cmd.dispatched_to_host:
                    _require(
                        cmd.status == CorrelationStatus.UNKNOWN
                        and cmd.proven_tick is None
                        and cmd.proven_readback_id is None,
                        "undispatched command must remain UNKNOWN without proof",
                    )
                if cmd.lease_id is not None:
                    lease = machine.get_lease(cmd.lease_id)
                    _require(lease is not None, "tracked command references missing machine lease")
                    _require(
                        lease.seat == machine.seat
                        and lease.match_id == machine.match_id
                        and lease.grant_seq == cmd.lease_grant_seq
                        and lease.kind == cmd.lease_kind,
                        "tracked command lease identity/kind mismatch with machine lease",
                    )
                    _require(
                        cmd.unit_id in lease.unit_ids,
                        "tracked command unit_id not owned by machine lease",
                    )
                    _require(
                        cmd.sent_tick >= lease.granted_tick,
                        "tracked command sent_tick predates lease granted_tick",
                    )
                    if cmd.expires_tick is not None:
                        _require(
                            cmd.expires_tick == lease.expires_tick,
                            "tracked command expires_tick disagrees with machine lease",
                        )
                    if cmd.command_seq > 0:
                        _require(
                            cmd.command_seq <= lease.last_command_seq,
                            "tracked command_seq exceeds machine lease last_command_seq",
                        )
                    if (
                        lease.in_flight_seq is not None
                        and lease.in_flight_seq == cmd.command_seq
                        and lease.in_flight_action_id == cmd.action_id
                    ):
                        _require(
                            cmd.unit_id in lease.in_flight_orders
                            and lease.in_flight_orders[cmd.unit_id] == cmd.expected_order,
                            "tracked command expected_order disagrees with machine lease in_flight_orders",
                        )
                    bound_task = machine.get_task(lease.task_id) if lease.task_id is not None else None
                    if (
                        bound_task is not None
                        and bound_task.current_action is not None
                        and cmd.action_id is not None
                        and bound_task.current_action.action_id == cmd.action_id
                    ):
                        act_orders = {o.unit_id: o for o in bound_task.current_action.orders}
                        _require(
                            cmd.unit_id in act_orders
                            and act_orders[cmd.unit_id] == cmd.expected_order,
                            "tracked command expected_order disagrees with machine task current_action",
                        )
                        if not cmd.dispatched_to_host:
                            _require(
                                bound_task.current_action.status != ActionStatus.CONFIRMED,
                                "undispatched shadow candidate action cannot be CONFIRMED in machine",
                            )

            # 6. Sequence counters & Journal <-> Machine <-> Correlator <-> Tracker consistency
            for attr in ("cand_seq", "base_order_seq", "cmd_seq"):
                val = body[attr]
                _require(_is_int(val) and val >= 0, f"invalid {attr}")
            cand_seq = body["cand_seq"]
            base_order_seq = body["base_order_seq"]
            cmd_seq = body["cmd_seq"]
            _require(cmd_seq >= len(all_cmds),
                     "cmd_seq smaller than correlator command count")

            for stream_name in (
                "observations",
                "events",
                "base_actual_orders",
                "shadow_candidates",
                "readback_correlations",
            ):
                for row in getattr(journal, stream_name):
                    _require(
                        isinstance(row, dict) and row.get("seat") == machine.seat,
                        f"cross-seat journal entry in {stream_name}",
                    )
                    _require(
                        _is_int(row.get("match_generation"))
                        and 1 <= row["match_generation"] <= machine.match_generation,
                        f"out-of-range match_generation in journal.{stream_name}",
                    )
                    if row["match_generation"] == machine.match_generation:
                        _require(
                            row.get("match_id") == machine.match_id,
                            f"match_id mismatch for current match_generation in journal.{stream_name}",
                        )
                    if (
                        row.get("match_id") == machine.match_id
                        and row.get("match_generation") == machine.match_generation
                        and tracker.last_tick is not None
                        and not tracker.clock_fault
                    ):
                        _require(
                            _is_int(row.get("tick")) and row["tick"] <= tracker.last_tick,
                            f"future tick in journal.{stream_name}",
                        )

            cand_prefix = f"scand-{machine.seat}-"
            cand_seqs: list[int] = []
            matched_proposal_cmd_ids: set[str] = set()
            for row in journal.shadow_candidates:
                cseq = _parse_sequenced_id(row["record_id"], cand_prefix)
                _require(
                    cseq is not None,
                    "invalid or wrong-seat record_id in journal.shadow_candidates",
                )
                cand_seqs.append(cseq)
                if (
                    row["match_id"] == machine.match_id
                    and row["match_generation"] == machine.match_generation
                ):
                    for uid_str, ugen in row["unit_generations"].items():
                        uid = int(uid_str)
                        _require(uid in all_utr, "shadow candidate references unit absent from tracker")
                        _require(
                            _is_int(ugen) and 1 <= ugen <= all_utr[uid].unit_generation,
                            "shadow candidate unit_generation out of tracker bounds",
                        )
                    slot_set = set(row["group_slots"])
                    gen_slot_map = {int(k): v for k, v in row["group_generations"].items()}
                    _require(
                        slot_set == set(gen_slot_map.keys()),
                        "shadow candidate group_slots and group_generations keys mismatch",
                    )
                    for gslot, ggen in gen_slot_map.items():
                        _require(
                            PER_GROUP_SLOT_MIN <= gslot <= PER_GROUP_SLOT_MAX
                            and gslot in all_gtr
                            and _is_int(ggen)
                            and 1 <= ggen <= all_gtr[gslot].group_generation,
                            "shadow candidate group slot/generation disagrees with tracker",
                        )
                    lid = row.get("lease_id")
                    if lid is not None:
                        lease = machine.get_lease(lid)
                        _require(lease is not None, "shadow candidate references unknown lease")
                        if row.get("grant_seq") is not None:
                            _require(lease.grant_seq == row["grant_seq"],
                                     "shadow candidate lease grant_seq mismatch")
                    tid = row.get("task_id")
                    if tid is not None:
                        task_obj = machine.get_task(tid)
                        _require(task_obj is not None, "shadow candidate references unknown task")
                        if row.get("goal_id") is not None:
                            _require(
                                task_obj.goal_id == row["goal_id"],
                                "shadow candidate goal_id disagrees with machine task",
                            )
                    if row["candidate_kind"] == "order_proposal":
                        detail = row["detail"]
                        raw_orders = detail.get("orders")
                        act_id = detail.get("action_id")
                        _require(
                            isinstance(raw_orders, list) and bool(raw_orders)
                            and isinstance(act_id, str) and bool(act_id.strip()),
                            "order_proposal shadow candidate missing orders or action_id",
                        )
                        parsed_orders = [UnitOrderSpec.from_dict(od) for od in raw_orders]
                        _require(
                            [o.unit_id for o in parsed_orders] == row["unit_ids"],
                            "order_proposal unit_ids disagree with detail.orders",
                        )
                        expected_prop_groups: set[tuple[int, int]] = set()
                        prop_origin = detail.get("origin")
                        for o in parsed_orders:
                            matches = [
                                c for c in all_cmds.values()
                                if c.lease_id == row["lease_id"]
                                and c.lease_grant_seq == row["grant_seq"]
                                and c.command_seq == row["command_seq"]
                                and c.action_id == act_id
                                and c.unit_id == o.unit_id
                            ]
                            _require(
                                len(matches) == 1,
                                "order_proposal shadow candidate missing unique correlator command",
                            )
                            cmd = matches[0]
                            matched_proposal_cmd_ids.add(cmd.command_id)
                            _require(
                                cmd.expected_order == o,
                                "order_proposal order content disagrees with correlator command",
                            )
                            _require(
                                cmd.sent_tick == row["tick"],
                                "order_proposal tick disagrees with correlator command",
                            )
                            _require(
                                row["unit_generations"].get(str(cmd.unit_id)) == cmd.unit_generation,
                                "order_proposal unit_generation disagrees with correlator command",
                            )
                            if prop_origin == "shadow_candidate":
                                _require(
                                    not cmd.dispatched_to_host and cmd.origin == "shadow_candidate",
                                    "order_proposal origin disagrees with correlator command",
                                )
                            elif prop_origin == "observed_base_task_shadow":
                                _require(
                                    cmd.dispatched_to_host and cmd.origin == "base_controller",
                                    "order_proposal origin disagrees with correlator command",
                                )
                            if cmd.group_slot is not None:
                                assert cmd.group_generation is not None
                                expected_prop_groups.add((cmd.group_slot, cmd.group_generation))
                        actual_prop_groups = {(gs, gg) for gs, gg in gen_slot_map.items()}
                        _require(
                            expected_prop_groups == actual_prop_groups,
                            "order_proposal group slots/generations disagree with correlator commands",
                        )

            expected_cand_len = min(cand_seq, journal.max_entries)
            _require(
                len(cand_seqs) == expected_cand_len,
                "journal.shadow_candidates count disagrees with cand_seq and max_entries",
            )
            expected_cand_start = cand_seq - len(cand_seqs) + 1
            for offset, cseq in enumerate(cand_seqs):
                _require(
                    cseq == expected_cand_start + offset,
                    "journal.shadow_candidates sequence gap, duplicate, out-of-order, or cand_seq mismatch",
                )
            cand_stream_complete = (
                len(cand_seqs) == cand_seq
                or any(
                    row["match_generation"] < machine.match_generation
                    for row in journal.shadow_candidates
                )
            )
            if cand_stream_complete:
                for cmd in all_cmds.values():
                    if cmd.lease_id is not None and cmd.action_id is not None:
                        _require(
                            cmd.command_id in matched_proposal_cmd_ids,
                            "leased correlator command missing matching order_proposal in journal",
                        )

            base_order_prefix = f"border-{machine.seat}-"
            base_order_seqs: list[int] = []
            seen_base_order_ids: set[str] = set()
            seen_cur_base_cmd_ids: set[str] = set()
            for row in journal.base_actual_orders:
                bseq = _parse_sequenced_id(row["base_order_id"], base_order_prefix)
                _require(
                    bseq is not None,
                    "invalid or wrong-seat base_order_id in journal.base_actual_orders",
                )
                base_order_seqs.append(bseq)
                _require(
                    row["base_order_id"] not in seen_base_order_ids,
                    "duplicate base_order_id in journal.base_actual_orders",
                )
                seen_base_order_ids.add(row["base_order_id"])
                if (
                    row["match_id"] == machine.match_id
                    and row["match_generation"] == machine.match_generation
                ):
                    cid = row.get("command_id")
                    _require(
                        isinstance(cid, str) and bool(cid.strip()),
                        "journal base_actual_order missing command_id",
                    )
                    _require(
                        cid not in seen_cur_base_cmd_ids,
                        "duplicate command_id in journal.base_actual_orders",
                    )
                    seen_cur_base_cmd_ids.add(cid)
                    cmd = all_cmds.get(cid)
                    _require(cmd is not None, "journal base_actual_order missing from correlator")
                    _require(
                        cmd.dispatched_to_host
                        and cmd.origin != "shadow_candidate"
                        and cmd.match_id == row["match_id"]
                        and cmd.match_generation == row["match_generation"]
                        and cmd.seat == row["seat"]
                        and cmd.unit_id == row["unit_id"]
                        and cmd.unit_generation == row["unit_generation"]
                        and cmd.group_slot == row["group_slot"]
                        and cmd.group_generation == row["group_generation"]
                        and cmd.lease_kind.value == row["lease_kind"]
                        and cmd.sent_tick == row["tick"]
                        and cmd.expected_order.to_dict() == row["order"],
                        "journal base_actual_order disagrees with correlator command",
                    )

            expected_base_len = min(base_order_seq, journal.max_entries)
            _require(
                len(base_order_seqs) == expected_base_len,
                "journal.base_actual_orders count disagrees with base_order_seq and max_entries",
            )
            expected_base_start = base_order_seq - len(base_order_seqs) + 1
            for offset, bseq in enumerate(base_order_seqs):
                _require(
                    bseq == expected_base_start + offset,
                    "journal.base_actual_orders sequence gap, duplicate, out-of-order, or base_order_seq mismatch",
                )
            base_order_stream_complete = (
                len(base_order_seqs) == base_order_seq
                or any(
                    row["match_generation"] < machine.match_generation
                    for row in journal.base_actual_orders
                )
            )
            if base_order_stream_complete:
                for cmd in all_cmds.values():
                    if cmd.origin == "base_controller":
                        _require(
                            cmd.command_id in seen_cur_base_cmd_ids,
                            "correlator base_controller command missing from journal.base_actual_orders",
                        )

            # Strict classification & retention-window verification for readback_correlations:
            # - Normal records use canonical `corr-{seat}-{seq}` (`seq >= 1`), strictly sequential
            #   and contiguous up to `correlator.corr_seq` across matches (never reset).
            # - Clock-rollback special records use `corr-rb-{seat}-{tick}-{readback_id}` without
            #   advancing `correlator.corr_seq`, and may legally interleave or occupy slots inside
            #   the bounded FIFO retention window `journal.max_entries`.
            normal_corr_prefix = f"corr-{machine.seat}-"
            rollback_corr_prefix = f"corr-rb-{machine.seat}-"
            normal_corr_rows: list[dict[str, Any]] = []
            normal_corr_seqs: list[int] = []
            rollback_corr_rows: list[dict[str, Any]] = []
            normal_corr_rows_by_cmd: dict[str, list[dict[str, Any]]] = {}
            cur_match_normal_corr_rows: list[dict[str, Any]] = []
            revoked_links = correlator.revoked_readback_links
            strict_identity_corr_reasons = frozenset((
                "shadow_candidate_not_executed_on_host",
                "readback_timeout_missing",
                "readback_lease_expired",
                "ambiguous_multi_command_match",
            ))
            for row in journal.readback_correlations:
                raw_cid = row["correlation_id"]
                is_rollback_row = raw_cid.startswith(rollback_corr_prefix)
                if is_rollback_row:
                    row_rid = row.get("readback_id")
                    _require(
                        isinstance(row_rid, str) and bool(row_rid.strip()),
                        "clock_rollback correlation record requires non-empty readback_id",
                    )
                    expected_rb_cid = f"corr-rb-{machine.seat}-{row['tick']}-{row_rid}"
                    _require(
                        raw_cid == expected_rb_cid,
                        "malformed or mismatched clock_rollback correlation_id",
                    )
                    _require(
                        row["reason"] == "clock_rollback"
                        and row["status"] == CorrelationStatus.UNKNOWN.value
                        and row.get("command_origin") is None
                        and row["emitted_host_receipt"] is False
                        and row.get("host_receipt_status") is None
                        and row.get("readback_latency_ticks") is None,
                        "clock_rollback correlation_id requires clock_rollback UNKNOWN non-receipt semantics",
                    )
                    rollback_corr_rows.append(row)
                else:
                    cseq = _parse_sequenced_id(raw_cid, normal_corr_prefix)
                    _require(
                        cseq is not None,
                        "invalid, ambiguous, or wrong-seat correlation_id in journal.readback_correlations",
                    )
                    _require(
                        not (
                            row["status"] == CorrelationStatus.UNKNOWN.value
                            and row["reason"] == "clock_rollback"
                        ),
                        "normal correlation_id cannot carry clock_rollback UNKNOWN record",
                    )
                    normal_corr_rows.append(row)
                    normal_corr_seqs.append(cseq)

                if not expected_can_prove:
                    _require(
                        row["status"] not in (
                            CorrelationStatus.PROVEN_EFFECTIVE.value,
                            CorrelationStatus.PROVEN_REJECTED.value,
                            CorrelationStatus.PROVEN_RELEASED.value,
                        ),
                        "offline session journal cannot contain proven correlation status",
                    )
                    _require(
                        row.get("host_receipt_status") not in (
                            ReceiptStatus.ACCEPTED.value,
                            ReceiptStatus.REJECTED.value,
                            ReceiptStatus.RELEASED.value,
                        ),
                        "offline session journal cannot contain proven host receipt status",
                    )
                if (
                    not is_rollback_row
                    and row["match_id"] == machine.match_id
                    and row["match_generation"] == machine.match_generation
                ):
                    cur_match_normal_corr_rows.append(row)
                    cid = row.get("command_id")
                    if (
                        row["reason"] in _REVOCATION_REASONS
                        and row.get("readback_id") is not None
                    ):
                        row_rid = row["readback_id"]
                        _require(
                            row_rid in correlator.revoked_readback_ids,
                            "revoked correlation readback_id missing from correlator revoked_readback_ids",
                        )
                        _require(
                            row["reason"] in revoked_links[row_rid]["reasons"],
                            "revoked correlation reason missing from correlator revoked_readback_links",
                        )
                        if cid is not None and cid in all_cmds and all_cmds[cid].dispatched_to_host:
                            _require(
                                row_rid in all_cmds[cid].revoked_readback_ids,
                                "revoked correlation readback_id missing from command revoked_readback_ids",
                            )
                            _require(
                                cid in revoked_links[row_rid]["command_ids"],
                                "revoked correlation command_id missing from correlator revoked_readback_links",
                            )
                    if cid is not None and row.get("command_origin") is not None:
                        _require(
                            cid in all_cmds,
                            "journal correlation references command missing from correlator",
                        )
                    if cid is not None and cid in all_cmds:
                        cmd = all_cmds[cid]
                        normal_corr_rows_by_cmd.setdefault(cid, []).append(row)
                        if row.get("command_origin") is not None:
                            _require(row["command_origin"] == cmd.origin,
                                     "journal correlation command_origin disagrees with correlator")
                        if not cmd.dispatched_to_host:
                            _require(
                                row["status"] == CorrelationStatus.UNKNOWN.value
                                and row["emitted_host_receipt"] is False,
                                "journal correlation for undispatched command must be UNKNOWN",
                            )
                        if row["status"] in (
                            CorrelationStatus.PROVEN_EFFECTIVE.value,
                            CorrelationStatus.PROVEN_REJECTED.value,
                        ):
                            _require(
                                cmd.dispatched_to_host
                                and cmd.status in (
                                    CorrelationStatus.PROVEN_EFFECTIVE,
                                    CorrelationStatus.PROVEN_REJECTED,
                                    CorrelationStatus.UNKNOWN,
                                ),
                                "journal proven status disagrees with correlator command state",
                            )
                            row_rid = row.get("readback_id")
                            _require(
                                isinstance(row_rid, str) and bool(row_rid.strip()),
                                "journal proven correlation missing readback_id",
                            )
                            if cmd.status in (
                                CorrelationStatus.PROVEN_EFFECTIVE,
                                CorrelationStatus.PROVEN_REJECTED,
                            ):
                                _require(
                                    cmd.proven_readback_id == row_rid,
                                    "journal proven readback_id disagrees with correlator command",
                                )
                            else:
                                _require(
                                    cmd.status_reason in _REVOCATION_REASONS,
                                    "previously proven command in UNKNOWN state must carry revocation reason",
                                )
                                _require(
                                    row_rid in cmd.revoked_proven_readback_ids
                                    and row_rid in cmd.revoked_readback_ids,
                                    "revoked previously-proven readback_id missing from command history",
                                )
                                _require(
                                    row_rid in correlator.revoked_readback_ids
                                    and revoked_links[row_rid]["proven_command_id"] == cid,
                                    "revoked previously-proven readback_id missing from correlator links",
                                )
                        _require(
                            row.get("lease_id") == cmd.lease_id
                            and row.get("lease_grant_seq") == cmd.lease_grant_seq
                            and row.get("command_seq") == cmd.command_seq,
                            "journal correlation lease/command_seq mismatch with correlator command",
                        )
                        if (
                            row["reason"] in strict_identity_corr_reasons
                            or row["status"] in (
                                CorrelationStatus.PROVEN_EFFECTIVE.value,
                                CorrelationStatus.PROVEN_REJECTED.value,
                            )
                        ):
                            _require(
                                row.get("unit_id") == cmd.unit_id
                                and row.get("unit_generation") == cmd.unit_generation
                                and row.get("group_slot") == cmd.group_slot
                                and row.get("group_generation") == cmd.group_generation,
                                "journal correlation unit/group identity disagrees with correlator command",
                            )
                        if row["reason"] == "shadow_candidate_not_executed_on_host":
                            _require(
                                not cmd.dispatched_to_host and row["tick"] == cmd.sent_tick,
                                "shadow_candidate_not_executed_on_host correlation disagrees with command",
                            )

            if rollback_corr_rows:
                _require(
                    bool(journal.observations),
                    "clock_rollback correlation record requires observation history",
                )
                if len(journal.observations) < journal.max_entries:
                    rollback_obs_ticks = {
                        obs_row["tick"]
                        for obs_row in journal.observations
                        if obs_row["clock_rollback"] is True
                    }
                    for rb_row in rollback_corr_rows:
                        _require(
                            rb_row["tick"] in rollback_obs_ticks,
                            "clock_rollback correlation record lacks matching clock_rollback observation",
                        )

            corr_seq = correlator.corr_seq
            total_corr_retained = len(journal.readback_correlations)
            normal_corr_count = len(normal_corr_seqs)
            _require(
                normal_corr_count <= corr_seq,
                "journal.readback_correlations normal record count exceeds correlator corr_seq",
            )
            if total_corr_retained < journal.max_entries:
                _require(
                    normal_corr_count == corr_seq,
                    "non-full journal.readback_correlations missing normal correlation records relative to corr_seq",
                )
            expected_normal_start = corr_seq - normal_corr_count + 1
            for offset, seq in enumerate(normal_corr_seqs):
                _require(
                    seq == expected_normal_start + offset,
                    "journal.readback_correlations normal sequence gap, duplicate, out-of-order, or corr_seq mismatch",
                )

            prev_normal_mg = 0
            mg_to_match_id: dict[int, str] = {machine.match_generation: machine.match_id}
            for row in normal_corr_rows:
                if row["reason"] not in ("stale_match_readback", "obs_tick_clock_rollback"):
                    mg = row["match_generation"]
                    mid = row["match_id"]
                    _require(
                        mg >= prev_normal_mg,
                        "non-monotonic match_generation in journal.readback_correlations",
                    )
                    prev_normal_mg = mg
                    if mg in mg_to_match_id:
                        _require(
                            mg_to_match_id[mg] == mid,
                            "inconsistent match_id for same match_generation in journal.readback_correlations",
                        )
                    else:
                        mg_to_match_id[mg] = mid

            has_retained_prior_match_normal = any(
                row["match_generation"] < machine.match_generation
                and row["reason"] not in ("stale_match_readback", "obs_tick_clock_rollback")
                for row in normal_corr_rows
            )
            cur_match_corr_complete = (
                normal_corr_count == corr_seq
                or has_retained_prior_match_normal
            )
            if cur_match_corr_complete:
                for cmd in all_cmds.values():
                    rows_for_cmd = normal_corr_rows_by_cmd.get(cmd.command_id, [])
                    if not cmd.dispatched_to_host:
                        _require(
                            bool(rows_for_cmd)
                            and all(r["status"] == CorrelationStatus.UNKNOWN.value for r in rows_for_cmd)
                            and any(
                                r["reason"] == "shadow_candidate_not_executed_on_host"
                                for r in rows_for_cmd
                            ),
                            "undispatched command missing UNKNOWN journal correlation",
                        )
                    elif cmd.status == CorrelationStatus.PROVEN_EFFECTIVE:
                        _require(
                            any(
                                r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
                                and r["source_kind"] == ReadbackSourceKind.REAL_HOST_READBACK.value
                                and r["readback_id"] == cmd.proven_readback_id
                                for r in rows_for_cmd
                            ),
                            "correlator PROVEN_EFFECTIVE missing matching real_host_readback journal entry",
                        )
                    elif cmd.status == CorrelationStatus.PROVEN_REJECTED:
                        _require(
                            any(
                                r["status"] == CorrelationStatus.PROVEN_REJECTED.value
                                and r["source_kind"] == ReadbackSourceKind.REAL_HOST_READBACK.value
                                and r["readback_id"] == cmd.proven_readback_id
                                for r in rows_for_cmd
                            ),
                            "correlator PROVEN_REJECTED missing matching real_host_readback journal entry",
                        )
                    elif (
                        cmd.status == CorrelationStatus.UNKNOWN
                        and cmd.status_reason in (
                            "readback_timeout_missing",
                            "readback_lease_expired",
                            "ambiguous_multi_command_match",
                        )
                    ):
                        _require(
                            any(
                                r["status"] == CorrelationStatus.UNKNOWN.value
                                and r["reason"] == cmd.status_reason
                                for r in rows_for_cmd
                            ),
                            "correlator UNKNOWN command missing matching timeout/ambiguity journal entry",
                        )
                    for rev_prid in cmd.revoked_proven_readback_ids:
                        _require(
                            any(
                                r["status"] in (
                                    CorrelationStatus.PROVEN_EFFECTIVE.value,
                                    CorrelationStatus.PROVEN_REJECTED.value,
                                )
                                and r["readback_id"] == rev_prid
                                for r in rows_for_cmd
                            ),
                            "command revoked_proven_readback_id missing original proven journal entry",
                        )
                    for rev_rid in cmd.revoked_readback_ids:
                        if rev_rid in cmd.revoked_proven_readback_ids:
                            _require(
                                any(r["reason"] in _REVOCATION_REASONS for r in rows_for_cmd),
                                "revoked proven command missing conflict revocation journal entry",
                            )
                        else:
                            _require(
                                any(
                                    r["readback_id"] == rev_rid
                                    and r["reason"] in _REVOCATION_REASONS
                                    for r in rows_for_cmd
                                ),
                                "command revoked_readback_id missing matching conflict journal entry",
                            )
                for rev_rid, link in revoked_links.items():
                    pcid = link["proven_command_id"]
                    if pcid is None:
                        _require(
                            any(
                                r["readback_id"] == rev_rid
                                and r["reason"] in link["reasons"]
                                for r in cur_match_normal_corr_rows
                            ),
                            "correlator revoked_readback_id missing matching conflict journal entry",
                        )
                    else:
                        _require(
                            any(
                                r["command_id"] == pcid
                                and r["readback_id"] == rev_rid
                                and r["status"] in (
                                    CorrelationStatus.PROVEN_EFFECTIVE.value,
                                    CorrelationStatus.PROVEN_REJECTED.value,
                                )
                                for r in cur_match_normal_corr_rows
                            ),
                            "correlator revoked proven_command_id missing proven journal entry",
                        )
                cur_match_normal_rids = {
                    r["readback_id"]
                    for r in cur_match_normal_corr_rows
                    if r.get("readback_id") is not None
                }
                for seen_rid in correlator.seen_readback_ids:
                    _require(
                        seen_rid in cur_match_normal_rids,
                        "correlator seen_readback_id missing from complete journal.readback_correlations",
                    )

            session = cls(
                machine.match_id,
                machine.seat,
                task_config=machine.config,
                evaluator=evaluator,
                max_readback_delay_ticks=correlator.max_delay,
                max_seen_readback_ids=correlator.max_seen,
                max_journal_entries=journal.max_entries,
                host_profile=host_profile,
            )
            session._obs_adapter = obs_adapter
            session._event_extractor = event_extractor
            session._correlator = correlator
            session._machine = machine
            session._journal = journal
            session._last_frame = last_frame
            session._awaiting_post_recovery_frame = awaiting_post_recovery
            session._cand_seq = cand_seq
            session._base_order_seq = base_order_seq
            session._cmd_seq = cmd_seq
            return session
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed shadow session snapshot: {exc}") from exc

    @classmethod
    def from_json(
        cls,
        raw: str,
        *,
        evaluator: TaskEvaluator | None = None,
    ) -> ShadowBypassSession:
        _require(isinstance(raw, str), "expected JSON string")
        return cls.from_dict(json.loads(raw), evaluator=evaluator)
