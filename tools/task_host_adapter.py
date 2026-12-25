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
    TaskStateMachine,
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
    "cand_seq",
    "base_order_seq",
    "cmd_seq",
))
LIVE_HOST_VERIFIED = False
PER_GROUP_SLOT_MIN = 0
PER_GROUP_SLOT_MAX = 19
PER_RULE_LIMIT = 10_000

# Documented Goal banks already occupied by existing repository PER/XS packages.
OCCUPIED_GOAL_RANGES: dict[str, tuple[int, int]] = {
    "ab_core_xs_and_net_scores": (12000, 12173),
    "apprentice_xs_mlp_io": (12300, 12701),
    "net_fork_contact_and_route": (12800, 13081),
    "j2_k_production_caller": (15855, 15863),
}

# PER actions that mutate game commands, group slots, or strategic numbers and are
# forbidden in a read-only shadow observation fragment.
MUTATING_PER_ACTIONS: frozenset[str] = frozenset((
    "train",
    "up-train",
    "build",
    "up-build",
    "up-build-line",
    "research",
    "up-research",
    "up-target-objects",
    "up-target-point",
    "attack-now",
    "up-reset-attack-now",
    "delete-unit",
    "delete-building",
    "up-delete-objects",
    "up-delete-distant-farms",
    "resign",
    "up-ungarrison",
    "up-set-attack-stance",
    "up-reset-unit",
    "up-reset-building",
    "up-drop-resources",
    "up-gather-inside",
    "up-create-group",
    "up-reset-group",
    "up-modify-group-flag",
    "set-strategic-number",
    "up-modify-sn",
    "up-retreat-now",
    "up-assign-builders",
    "up-set-offense-priority",
    "up-set-defense-priority",
    "up-reset-target-priorities",
    "up-cc-add-resource",
    "fe-cc-effect-amount",
))

_PER_COMMENT_RE = re.compile(r";[^\r\n]*")
_PER_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_PER_OP_RE = re.compile(r"\(\s*([A-Za-z_][A-Za-z0-9_-]*)")
_PER_GOAL_CALL_RE = re.compile(
    r"\(\s*(?:set-goal|goal|up-compare-goal|up-modify-goal)\s+(-?\d+)\b",
    re.IGNORECASE,
)
_XS_COMMENT_OR_STRING_RE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)
_XS_GOAL_CALL_RE = re.compile(r"\bxs(?:Get|Set)Goal\s*\(\s*(-?\d+)\b")


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return (type(value) is int or type(value) is float) and math.isfinite(value)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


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


def inspect_readonly_per_xs_fragment(
    per_text: str,
    xs_text: str = "",
    *,
    base_rule_count: int = 0,
    occupied_goal_ranges: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Read-only static audit contract for a candidate shadow PER/XS fragment.

    Never executes PER/XS and never writes or patches any package. Checks:
    - Strict read-only invariant (zero mutating order/group/SN PER actions).
    - Rule-count headroom against the 10,000 PER rule ceiling.
    - Goal bank collisions against occupied production/research ranges.
    - Explicit declaration that real live execution receipt readback remains unverified.
    """
    _require(isinstance(per_text, str), "per_text must be str")
    _require(isinstance(xs_text, str), "xs_text must be str")
    _require(_is_int(base_rule_count) and 0 <= base_rule_count <= PER_RULE_LIMIT,
             "invalid base_rule_count")
    ranges = OCCUPIED_GOAL_RANGES if occupied_goal_ranges is None else occupied_goal_ranges

    cleaned_per = _PER_STRING_RE.sub('""', _PER_COMMENT_RE.sub("", per_text))
    ops = [m.group(1).lower() for m in _PER_OP_RE.finditer(cleaned_per)]
    fragment_rules = sum(1 for op in ops if op == "defrule")
    mutating_ops = sorted({op for op in ops if op in MUTATING_PER_ACTIONS})

    per_goals = {int(m.group(1)) for m in _PER_GOAL_CALL_RE.finditer(cleaned_per)}
    cleaned_xs = _XS_COMMENT_OR_STRING_RE.sub(" ", xs_text)
    xs_goals = {int(m.group(1)) for m in _XS_GOAL_CALL_RE.finditer(cleaned_xs)}
    referenced_goals = sorted(per_goals | xs_goals)

    collisions: list[dict[str, Any]] = []
    for g in referenced_goals:
        for bank_name, (lo, hi) in sorted(ranges.items()):
            if lo <= g <= hi:
                collisions.append({"goal": g, "bank": bank_name, "range": [lo, hi]})

    total_rules = base_rule_count + fragment_rules
    within_rule_budget = total_rules <= PER_RULE_LIMIT
    is_read_only = len(mutating_ops) == 0
    passes_readonly_contract = is_read_only and within_rule_budget and not collisions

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
        "referenced_goals": referenced_goals,
        "goal_collisions": collisions,
        "passes_readonly_contract": passes_readonly_contract,
        "has_real_execution_receipt_channel": False,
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
        tracker = cls(data["match_id"], data["seat"])
        _require(_is_int(data["match_generation"]) and data["match_generation"] >= 1,
                 "invalid match_generation")
        tracker._match_generation = data["match_generation"]
        lt = data["last_tick"]
        lm = data["last_time_ms"]
        _require(lt is None or (_is_int(lt) and lt >= 0), "invalid last_tick")
        _require(lm is None or (_is_int(lm) and lm >= 0), "invalid last_time_ms")
        _require(isinstance(data["clock_fault"], bool), "invalid clock_fault")
        tracker._last_tick = lt
        tracker._last_time_ms = lm
        tracker._clock_fault = data["clock_fault"]
        for item in data["units"]:
            tr = UnitIdentityTrack.from_dict(item)
            _require(tr.match_id == tracker._match_id and tr.seat == tracker._seat,
                     "unit track seat/match mismatch")
            _require(_is_int(tr.unit_generation) and tr.unit_generation >= 1,
                     "invalid unit_generation in tracker snapshot")
            _require(
                _is_int(tr.first_seen_tick) and _is_int(tr.last_seen_tick)
                and 0 <= tr.first_seen_tick <= tr.last_seen_tick,
                "invalid unit track tick bounds",
            )
            if tracker._last_tick is not None:
                _require(tr.last_seen_tick <= tracker._last_tick,
                         "unit track last_seen_tick exceeds tracker last_tick")
            if not tr.alive:
                _require(tr.retired_tick is not None and _is_int(tr.retired_tick),
                         "retired unit track requires retired_tick")
            tracker._units[tr.unit_id] = tr
        for item in data["groups"]:
            tr = GroupSlotTrack.from_dict(item)
            _require(tr.match_id == tracker._match_id and tr.seat == tracker._seat,
                     "group track seat/match mismatch")
            _require(_is_int(tr.group_generation) and tr.group_generation >= 1,
                     "invalid group_generation in tracker snapshot")
            _require(
                _is_int(tr.created_tick) and _is_int(tr.last_seen_tick)
                and 0 <= tr.created_tick <= tr.last_seen_tick,
                "invalid group track tick bounds",
            )
            if tracker._last_tick is not None:
                _require(tr.last_seen_tick <= tracker._last_tick,
                         "group track last_seen_tick exceeds tracker last_tick")
            tracker._groups[tr.group_slot] = tr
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
        tracker = IdentityTracker.from_dict(data["tracker"])
        adapter = cls(tracker.match_id, tracker.seat, hazard_margin=data["hazard_margin"])
        adapter._tracker = tracker
        adapter._prev_hazards = set(data.get("prev_hazards", ()))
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
        ex = cls(
            route_blocked_ticks=data["route_blocked_ticks"],
            progress_stall_ticks=data["progress_stall_ticks"],
            move_epsilon=data["move_epsilon"],
            combat_reach_margin=data["combat_reach_margin"],
        )
        ex._seq = int(data["seq"])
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
            _require(PER_GROUP_SLOT_MIN <= self.group_slot <= PER_GROUP_SLOT_MAX,
                     "invalid group_slot")
            _require(_is_int(self.group_generation) and self.group_generation >= 1,
                     "group_slot requires valid group_generation")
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
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackedCommand:
        _require(isinstance(data, dict), "TrackedCommand must be dict")
        return cls(
            command_id=data["command_id"],
            origin=data["origin"],
            dispatched_to_host=data["dispatched_to_host"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            sent_tick=data["sent_tick"],
            expires_tick=data.get("expires_tick"),
            unit_id=data["unit_id"],
            unit_generation=data["unit_generation"],
            lease_kind=LeaseKind(data["lease_kind"]),
            expected_order=UnitOrderSpec.from_dict(data["expected_order"]),
            group_slot=data.get("group_slot"),
            group_generation=data.get("group_generation"),
            lease_id=data.get("lease_id"),
            lease_grant_seq=data.get("lease_grant_seq"),
            command_seq=data.get("command_seq", 0),
            action_id=data.get("action_id"),
            pre_order_queue=tuple(data.get("pre_order_queue", ())),
            status=CorrelationStatus(data["status"]),
            status_reason=data["status_reason"],
            proven_tick=data.get("proven_tick"),
            proven_readback_id=data.get("proven_readback_id"),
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
        return cls(
            correlation_id=data["correlation_id"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            tick=data["tick"],
            command_id=data.get("command_id"),
            command_origin=data.get("command_origin"),
            readback_id=data.get("readback_id"),
            source_kind=ReadbackSourceKind(data["source_kind"]),
            unit_id=data.get("unit_id"),
            unit_generation=data.get("unit_generation"),
            group_slot=data.get("group_slot"),
            group_generation=data.get("group_generation"),
            lease_id=data.get("lease_id"),
            lease_grant_seq=data.get("lease_grant_seq"),
            command_seq=data.get("command_seq", 0),
            status=CorrelationStatus(data["status"]),
            reason=data["reason"],
            emitted_host_receipt=data["emitted_host_receipt"],
            host_receipt_status=data.get("host_receipt_status"),
            readback_latency_ticks=data.get("readback_latency_ticks"),
        )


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
    ``SYNC_SURROGATE_REPLY``, ``MISSING``, or unexecuted ``shadow_candidate`` commands to
    ``PROVEN_EFFECTIVE``. Anything lacking unambiguous proof resolves to ``UNKNOWN``.
    """

    def __init__(
        self,
        match_id: str,
        seat: int,
        *,
        max_readback_delay_ticks: int = 2,
        max_seen_readback_ids: int = 512,
    ) -> None:
        _require(isinstance(match_id, str) and bool(match_id.strip()), "invalid match_id")
        _require(_is_int(seat) and seat >= 0, "invalid seat")
        _require(_is_int(max_readback_delay_ticks) and max_readback_delay_ticks >= 0,
                 "invalid max_readback_delay_ticks")
        _require(_is_int(max_seen_readback_ids) and max_seen_readback_ids > 0,
                 "invalid max_seen_readback_ids")
        self._match_id = match_id
        self._seat = seat
        self._match_generation = 1
        self._max_delay = max_readback_delay_ticks
        self._max_seen = max_seen_readback_ids
        self._corr_seq = 0
        self._rcpt_seq = 0
        self._commands: dict[str, TrackedCommand] = {}
        self._seen_readback_ids: list[str] = []
        self._seen_readback_set: set[str] = set()

    @property
    def match_id(self) -> str:
        return self._match_id

    @property
    def seat(self) -> int:
        return self._seat

    @property
    def match_generation(self) -> int:
        return self._match_generation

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
        self._commands.clear()
        self._seen_readback_ids.clear()
        self._seen_readback_set.clear()

    def _next_corr_id(self) -> str:
        self._corr_seq += 1
        return f"corr-{self._seat}-{self._corr_seq}"

    def _next_rcpt_id(self) -> str:
        self._rcpt_seq += 1
        return f"hrcpt-{self._seat}-{self._rcpt_seq}"

    def _remember_readback_id(self, readback_id: str) -> None:
        self._seen_readback_ids.append(readback_id)
        self._seen_readback_set.add(readback_id)
        while len(self._seen_readback_ids) > self._max_seen:
            oldest = self._seen_readback_ids.pop(0)
            self._seen_readback_set.discard(oldest)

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
        self._commands[cmd.command_id] = cmd
        if not cmd.dispatched_to_host:
            cmd.status = CorrelationStatus.UNKNOWN
            cmd.status_reason = "shadow_candidate_not_executed_on_host"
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

        # Match by exact lease/command_seq if provided, otherwise by pending dispatched (unit, gen)
        candidates: list[TrackedCommand] = []
        for cmd in self._commands.values():
            if not cmd.dispatched_to_host:
                continue
            if not allow_already_decided and cmd.status != CorrelationStatus.PENDING:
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
            if cmd.status == CorrelationStatus.PENDING:
                candidates.append(cmd)
        if not candidates:
            return None, "no_matching_pending_command"
        if len(candidates) > 1:
            return None, "ambiguous_multi_command_match"
        return candidates[0], ""

    def ingest_evidence(
        self,
        evidence_list: Sequence[ReadbackEvidence],
        *,
        obs_tick: int,
        unit_tracks: dict[int, UnitIdentityTrack],
        group_tracks: dict[int, GroupSlotTrack],
    ) -> tuple[tuple[ReadbackCorrelationRecord, ...], tuple[HostReceipt, ...]]:
        """Evaluate explicit readback/non-readback evidence records at ``obs_tick``."""
        records: list[ReadbackCorrelationRecord] = []
        receipts: list[HostReceipt] = []

        # Pre-scan same-batch duplicate/conflicting REAL_HOST_READBACK targeting the same command
        # so that neither conflicting record is allowed to emit ACCEPTED before conflict detection.
        batch_real_counts: dict[str, int] = {}
        batch_unique_ids: set[str] = set()
        for ev in evidence_list:
            if (
                isinstance(ev, ReadbackEvidence)
                and ev.seat == self._seat
                and ev.match_id == self._match_id
                and ev.match_generation == self._match_generation
                and ev.source_kind == ReadbackSourceKind.REAL_HOST_READBACK
                and not ev.explicit_release_reason
                and ev.readback_id not in self._seen_readback_set
                and ev.readback_id not in batch_unique_ids
            ):
                batch_unique_ids.add(ev.readback_id)
                matched_cmd, _ = self._match_command(ev)
                if matched_cmd is not None and matched_cmd.dispatched_to_host:
                    batch_real_counts[matched_cmd.command_id] = (
                        batch_real_counts.get(matched_cmd.command_id, 0) + 1
                    )
        conflicting_cmd_ids = {cid for cid, cnt in batch_real_counts.items() if cnt > 1}
        conflict_receipt_emitted: set[str] = set()

        for ev in evidence_list:
            _require(isinstance(ev, ReadbackEvidence), "expected ReadbackEvidence")
            _require(ev.seat == self._seat, "cross-seat readback rejected")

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
            self._remember_readback_id(ev.readback_id)

            # Explicit host release proof (lifecycle receipt, command_seq == 0)
            if (
                ev.source_kind == ReadbackSourceKind.REAL_HOST_READBACK
                and ev.explicit_release_reason
                and ev.lease_id is not None
                and ev.lease_grant_seq is not None
            ):
                if ev.tick > obs_tick:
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
                        reason="future_tick_release_readback",
                        emitted_host_receipt=False,
                    ))
                    continue
                # Verify unit/group generation if supplied
                gen_ok = True
                if ev.unit_id is not None and ev.unit_generation is not None:
                    utr = unit_tracks.get(ev.unit_id)
                    if utr is not None and utr.unit_generation != ev.unit_generation:
                        gen_ok = False
                if ev.group_slot is not None and ev.group_generation is not None:
                    gtr = group_tracks.get(ev.group_slot)
                    if gtr is not None and gtr.group_generation != ev.group_generation:
                        gen_ok = False
                if not gen_ok:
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
                        reason="stale_generation_release_readback",
                        emitted_host_receipt=False,
                    ))
                    continue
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
            if cmd.command_id in conflicting_cmd_ids or cmd.status != CorrelationStatus.PENDING:
                was_already_proven = cmd.status == CorrelationStatus.PROVEN_EFFECTIVE
                cmd.status = CorrelationStatus.UNKNOWN
                cmd.status_reason = "duplicate_or_conflicting_readback"
                rc: HostReceipt | None = None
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

            # Rule 4: Exact unit/group/lease/action identity & generation check
            identity_err = ""
            if ev.unit_id != cmd.unit_id or ev.unit_generation != cmd.unit_generation:
                identity_err = "stale_or_mismatched_unit_generation"
            elif cmd.group_slot is not None and (
                ev.group_slot != cmd.group_slot or ev.group_generation != cmd.group_generation
            ):
                identity_err = "stale_or_mismatched_group_generation"
            elif ev.lease_id is not None and ev.lease_id != cmd.lease_id:
                identity_err = "mismatched_lease_id"
            elif ev.lease_grant_seq is not None and ev.lease_grant_seq != cmd.lease_grant_seq:
                identity_err = "mismatched_lease_grant_seq"
            elif ev.command_seq is not None and ev.command_seq != cmd.command_seq:
                identity_err = "mismatched_command_seq"
            elif ev.action_id is not None and cmd.action_id is not None and ev.action_id != cmd.action_id:
                identity_err = "mismatched_action_id"
            else:
                utr = unit_tracks.get(cmd.unit_id)
                if utr is None or not utr.alive or utr.unit_generation != cmd.unit_generation:
                    identity_err = "unit_retired_or_generation_rotated"
                elif cmd.group_slot is not None:
                    gtr = group_tracks.get(cmd.group_slot)
                    if gtr is None or not gtr.active or gtr.group_generation != cmd.group_generation:
                        identity_err = "group_slot_retired_or_reused"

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

            # Rule 5: Valid monotonic time window
            if (
                ev.tick < cmd.sent_tick
                or ev.tick > obs_tick
                or ev.tick - cmd.sent_tick > self._max_delay
                or (cmd.expires_tick is not None and ev.tick >= cmd.expires_tick)
            ):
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
                    reason="readback_out_of_time_window",
                    emitted_host_receipt=False,
                ))
                continue

            # Rule 6: Explicit host rejection readback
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

            # Rule 7: Required fields must NOT be unknown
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

            # Rule 8: Exact post-order state proof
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

            # All 8 proof gates passed -> PROVEN_EFFECTIVE!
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

    def correlate_from_frame(
        self,
        frame: ObservedHostFrame,
        *,
        skip_unit_ids: frozenset[int] = frozenset(),
    ) -> tuple[tuple[ReadbackCorrelationRecord, ...], tuple[HostReceipt, ...]]:
        """Attempt passive post-order readback correlation from seat-local ``frame``.

        Only considers pending dispatched commands whose ``sent_tick < frame.observation.tick``
        (strictly post-step readback, never same-tick command-issue echo!).
        """
        obs = frame.observation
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
        ambiguous_records: list[ReadbackCorrelationRecord] = []
        ambiguous_receipts: list[HostReceipt] = []

        for uid, cmds in sorted(pending_by_unit.items()):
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
                        ambiguous_receipts.append(rc)
                    ambiguous_records.append(ReadbackCorrelationRecord(
                        correlation_id=self._next_corr_id(),
                        match_id=self._match_id,
                        match_generation=self._match_generation,
                        seat=self._seat,
                        tick=obs.tick,
                        command_id=cmd.command_id,
                        command_origin=cmd.origin,
                        readback_id=None,
                        source_kind=ReadbackSourceKind.REAL_HOST_READBACK,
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
            unit_src = frame.unit_sources.get(uid, frame.source)
            if unit_src not in (
                ObservationSource.DIRECT_HOST_READBACK,
                ObservationSource.DERIVED_SEAT_LOCAL,
            ):
                continue
            unknown_f = frame.unit_unknown_fields.get(uid, ())
            ev_list.append(ReadbackEvidence(
                readback_id=f"frame-rb-{self._match_generation}-{obs.tick}-{uid}-{cmd.command_id}",
                source_kind=ReadbackSourceKind.REAL_HOST_READBACK,
                match_id=obs.match_id,
                match_generation=frame.match_generation,
                seat=obs.seat,
                tick=obs.tick,
                unit_id=uid,
                unit_generation=utr.unit_generation,
                group_slot=utr.group_slot,
                group_generation=utr.group_generation,
                command_id=cmd.command_id,
                lease_id=cmd.lease_id,
                lease_grant_seq=cmd.lease_grant_seq,
                command_seq=cmd.command_seq,
                action_id=cmd.action_id,
                observed_order=u.observed_order_spec(),
                observed_queue=u.queue,
                unknown_fields=unknown_f,
            ))

        recs, rcpts = self.ingest_evidence(
            ev_list,
            obs_tick=obs.tick,
            unit_tracks=frame.unit_tracks,
            group_tracks=frame.group_tracks,
        )
        return (tuple(ambiguous_records) + recs, tuple(ambiguous_receipts) + rcpts)

    def expire_timeouts(
        self,
        obs_tick: int,
    ) -> tuple[tuple[ReadbackCorrelationRecord, ...], tuple[HostReceipt, ...]]:
        """Fail-closed any pending dispatched command whose readback window has expired."""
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
            "corr_seq": self._corr_seq,
            "rcpt_seq": self._rcpt_seq,
            "commands": [c.to_dict() for _, c in sorted(self._commands.items())],
            "seen_readback_ids": list(self._seen_readback_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReadbackCorrelator:
        _require(isinstance(data, dict), "ReadbackCorrelator must be dict")
        corr = cls(
            data["match_id"],
            data["seat"],
            max_readback_delay_ticks=data["max_delay"],
            max_seen_readback_ids=data["max_seen"],
        )
        corr._match_generation = int(data["match_generation"])
        corr._corr_seq = int(data["corr_seq"])
        corr._rcpt_seq = int(data["rcpt_seq"])
        for item in data["commands"]:
            cmd = TrackedCommand.from_dict(item)
            _require(
                cmd.seat == corr._seat
                and cmd.match_id == corr._match_id
                and cmd.match_generation == corr._match_generation,
                "tracked command seat/match/generation mismatch",
            )
            corr._commands[cmd.command_id] = cmd
        seen = list(data["seen_readback_ids"])
        _require(
            all(isinstance(x, str) and bool(x.strip()) for x in seen)
            and len(seen) <= corr._max_seen
            and len(set(seen)) == len(seen),
            "invalid seen_readback_ids",
        )
        corr._seen_readback_ids = seen
        corr._seen_readback_set = set(seen)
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
        return cls(
            base_order_id=data["base_order_id"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            tick=data["tick"],
            unit_id=data["unit_id"],
            unit_generation=data["unit_generation"],
            group_slot=data.get("group_slot"),
            group_generation=data.get("group_generation"),
            order=UnitOrderSpec.from_dict(data["order"]),
            lease_kind=LeaseKind(data["lease_kind"]),
            source=data.get("source", "base_controller"),
            command_id=data.get("command_id", ""),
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
        return cls(
            record_id=data["record_id"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            tick=data["tick"],
            candidate_kind=data["candidate_kind"],
            task_id=data.get("task_id"),
            goal_id=data.get("goal_id"),
            lease_id=data.get("lease_id"),
            grant_seq=data.get("grant_seq"),
            revoke_seq=data.get("revoke_seq"),
            command_seq=data.get("command_seq", 0),
            unit_ids=tuple(data.get("unit_ids", ())),
            unit_generations={int(k): int(v) for k, v in data.get("unit_generations", {}).items()},
            group_slots=tuple(data.get("group_slots", ())),
            group_generations={int(k): int(v) for k, v in data.get("group_generations", {}).items()},
            reason=data.get("reason", ""),
            executed_on_host=data["executed_on_host"],
            execution_stage=data["execution_stage"],
            control_authority=data["control_authority"],
            detail=dict(data.get("detail", {})),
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
        j = cls(max_entries_per_stream=data["max_entries"])
        for key in ("observations", "events", "base_actual_orders",
                    "shadow_candidates", "readback_correlations"):
            rows = data[key]
            _require(isinstance(rows, list), f"journal.{key} must be list")
            setattr(j, key, list(rows))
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
        )
        self._machine = TaskStateMachine(
            match_id,
            seat,
            config=task_config,
            evaluator=evaluator,
        )
        self._journal = ShadowJournal()
        self._cand_seq = 0
        self._base_order_seq = 0
        self._cmd_seq = 0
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
        return self._machine.reset_for_new_match(new_match_id, reason=reason)

    def recover_clock(self, tick: int, *, time_ms: int | None = None) -> None:
        self._obs_adapter.recover_clock(tick, time_ms=time_ms)
        self._machine.recover_clock(tick)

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
                tr = frame.unit_tracks.get(order.unit_id)
                u_gen = tr.unit_generation if tr is not None else 1
                g_slot = tr.group_slot if tr is not None else None
                g_gen = tr.group_generation if tr is not None else None
                u_obs = frame.observation.own_unit(order.unit_id)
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
                    unit_generation=u_gen,
                    lease_kind=lease.kind,
                    expected_order=order,
                    group_slot=g_slot,
                    group_generation=g_gen,
                    lease_id=lease.lease_id,
                    lease_grant_seq=lease.grant_seq,
                    command_seq=prop.command_seq,
                    action_id=prop.action_id,
                    pre_order_queue=u_obs.queue if u_obs is not None else (),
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
        ``EXECUTING``. Any subsequent shadow ``ADJUST``/``RESUME`` proposals emitted by the
        state machine remain unexecuted shadow candidates (``executed_on_host=False``).
        """
        _require(request.candidate is not None, "observed base task requires candidate matching base_orders")
        base_map = {o.unit_id: o for o in base_orders}
        for o in request.candidate.orders:
            _require(
                o.unit_id in base_map and _orders_match(o, base_map[o.unit_id]),
                "observed base task orders must exactly match actually dispatched base_orders",
            )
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
                tr = frame.unit_tracks.get(order.unit_id)
                u_gen = tr.unit_generation if tr is not None else 1
                g_slot = tr.group_slot if tr is not None else None
                g_gen = tr.group_generation if tr is not None else None
                u_obs = frame.observation.own_unit(order.unit_id)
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
                    unit_generation=u_gen,
                    lease_kind=lease.kind,
                    expected_order=order,
                    group_slot=g_slot,
                    group_generation=g_gen,
                    lease_id=lease.lease_id,
                    lease_grant_seq=lease.grant_seq,
                    command_seq=prop.command_seq,
                    action_id=prop.action_id,
                    pre_order_queue=u_obs.queue if u_obs is not None else (),
                )
                self._correlator.register_command(cmd)
                self._journal.add_base_order(ObservedBaseOrder(
                    base_order_id=self._next_base_order_id(),
                    match_id=self.match_id,
                    match_generation=self.match_generation,
                    seat=self.seat,
                    tick=frame.observation.tick,
                    unit_id=order.unit_id,
                    unit_generation=u_gen,
                    group_slot=g_slot,
                    group_generation=g_gen,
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
        tr = frame.unit_tracks.get(order.unit_id)
        u_gen = tr.unit_generation if tr is not None else 1
        g_slot = tr.group_slot if tr is not None else None
        g_gen = tr.group_generation if tr is not None else None
        u_obs = frame.observation.own_unit(order.unit_id)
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
            unit_generation=u_gen,
            lease_kind=lease_kind,
            expected_order=order,
            group_slot=g_slot,
            group_generation=g_gen,
            pre_order_queue=u_obs.queue if u_obs is not None else (),
        )
        self._correlator.register_command(cmd)
        rec = ObservedBaseOrder(
            base_order_id=self._next_base_order_id(),
            match_id=self.match_id,
            match_generation=self.match_generation,
            seat=self.seat,
            tick=frame.observation.tick,
            unit_id=order.unit_id,
            unit_generation=u_gen,
            group_slot=g_slot,
            group_generation=g_gen,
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
            extracted_events.extend(extra_events)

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

            obs_adapter = PerXsObservationAdapter.from_dict(body["obs_adapter"])
            event_extractor = HostEventExtractor.from_dict(body["event_extractor"])
            correlator = ReadbackCorrelator.from_dict(body["correlator"])
            machine = TaskStateMachine.from_dict(body["machine"], evaluator=evaluator)
            journal = ShadowJournal.from_dict(body["journal"])

            # Cross-component & seat-isolation consistency checks (fail-closed!)
            _require(
                obs_adapter.tracker.seat == machine.seat == correlator.seat,
                "cross-seat inconsistency in shadow snapshot",
            )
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
                obs_adapter.tracker.match_id == machine.match_id == correlator.match_id,
                "cross-match inconsistency in shadow snapshot",
            )
            _require(
                obs_adapter.tracker.match_generation == machine.match_generation == correlator.match_generation,
                "match_generation inconsistency in shadow snapshot",
            )
            _require(
                obs_adapter.tracker.clock_fault == machine.clock_fault,
                "clock_fault inconsistency in shadow snapshot",
            )

            session = cls(
                machine.match_id,
                machine.seat,
                task_config=machine.config,
                evaluator=evaluator,
                host_profile=body["host_profile"],
            )
            session._obs_adapter = obs_adapter
            session._event_extractor = event_extractor
            session._correlator = correlator
            session._machine = machine
            session._journal = journal
            for attr in ("cand_seq", "base_order_seq", "cmd_seq"):
                val = body[attr]
                _require(_is_int(val) and val >= 0, f"invalid {attr}")
                setattr(session, f"_{attr}", val)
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
