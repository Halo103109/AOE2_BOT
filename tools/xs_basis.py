"""Independent basis and guard audit for XS PPO production scoring functions.

Reads the three tracked ``policy.json`` files directly from the repository,
quantizes every weight with integer rounding, and evaluates column-wise dot
products without importing ``tools.learned_actor``, ``tools.learned_scores``,
NumPy, or the code under test.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

__all__ = ["audit"]

ROOT = Path(__file__).resolve().parents[1]

MODE_GOAL = 12000
RECEIPT_GOAL = 12027
FEATURE_BASE = 12100
EXPECTED_SCALE = 1024
SCORE_LIMIT = 1 << 30
UNUSED_SCORE = -SCORE_LIMIT

RESET_ENTRY = "abPpoReset"
SCORE_ENTRY = "abPpoScore"

ACTION_SLOTS: tuple[tuple[str, int], ...] = (
    ("knight", 12010),
    ("pikeman", 12011),
    ("crossbowman", 12012),
    ("elite_skirmisher", 12013),
    ("spearman", 12014),
    ("archer", 12015),
    ("skirmisher", 12016),
    ("wait", 12017),
)
SLOT_GOALS: tuple[int, ...] = tuple(slot for _, slot in ACTION_SLOTS)
SLOT_SET: frozenset[int] = frozenset(SLOT_GOALS)
KNOWN_ACTIONS: frozenset[str] = frozenset(name for name, _ in ACTION_SLOTS)

POLICY_SPECS: tuple[tuple[str, int, str], ...] = (
    ("general", 1, "experiments/campaign-v3/policy.json"),
    ("crowd", 2, "experiments/crowd-v1/policy.json"),
    ("lines", 3, "experiments/lines-v1/policy.json"),
)

# Valid DE goal IDs outside the XS PPO range, kept untouched by every call.
EXTERNAL_CANARIES: dict[int, int] = {
    409: 38,
    11999: -17,
    12001: 42,
    12009: 9001,
    12018: 5,
    12026: 3,
    12028: -88,
    12030: 1,
    12099: 777,
    12174: -321,
    15900: 12345,
}

# Sentinel score values strictly outside any valid policy score and != UNUSED_SCORE.
SENTINEL_SCORES: dict[int, int] = {
    slot: 700001 + idx for idx, slot in enumerate(SLOT_GOALS)
}

INVALID_MODES: tuple[int, ...] = (0, -1, 4, -99, 999)
INVALID_RECEIPTS: tuple[int, ...] = (0, -1, 3)

RunCallback = Callable[[str, dict[int, int]], dict[int, int]]


@dataclass(frozen=True)
class _Policy:
    mode: str
    mode_id: int
    sha256: str
    actions: tuple[str, ...]
    action_cols: dict[str, int]
    feature_names: tuple[str, ...]
    bias: tuple[int, ...]
    # Pairs of (canonical_feature_index, quantized_row) for non-bias rows.
    rows: tuple[tuple[int, tuple[int, ...]], ...]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"non-finite JSON constant in policy: {token}")


def _read_policy_raw(mode: str, rel_path: str) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[tuple[int, ...], ...]]:
    raw = (ROOT / rel_path).read_bytes().replace(b"\r\n", b"\n")
    digest = sha256(raw).hexdigest()
    spec = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite)
    if not isinstance(spec, dict):
        raise ValueError(f"{mode}: policy JSON root must be an object")

    scale = spec.get("scale")
    if not _is_int(scale) or scale != EXPECTED_SCALE:
        raise ValueError(f"{mode}: unexpected policy scale {scale!r}")

    raw_features = spec.get("features")
    raw_actions = spec.get("actions")
    raw_weights = spec.get("weights")
    if not isinstance(raw_features, list) or not raw_features or not all(isinstance(f, str) for f in raw_features):
        raise ValueError(f"{mode}: invalid policy features")
    if raw_features[0] != "bias" or len(set(raw_features)) != len(raw_features):
        raise ValueError(f"{mode}: features must be unique and start with 'bias'")
    if not isinstance(raw_actions, list) or not raw_actions or not all(isinstance(a, str) for a in raw_actions):
        raise ValueError(f"{mode}: invalid policy actions")
    if "wait" not in raw_actions or len(set(raw_actions)) != len(raw_actions):
        raise ValueError(f"{mode}: actions must be unique and include 'wait'")
    unknown_actions = [a for a in raw_actions if a not in KNOWN_ACTIONS]
    if unknown_actions:
        raise ValueError(f"{mode}: unknown actions {unknown_actions!r}")
    if not isinstance(raw_weights, list) or len(raw_weights) != len(raw_features):
        raise ValueError(f"{mode}: weight row count mismatch")

    cols = len(raw_actions)
    q_rows: list[tuple[int, ...]] = []
    for row_idx, row in enumerate(raw_weights):
        if not isinstance(row, list) or len(row) != cols:
            raise ValueError(f"{mode}: weight row {row_idx} width mismatch")
        q_row: list[int] = []
        for val in row:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{mode}: weight must be numeric")
            scaled = float(val) * scale
            if not math.isfinite(scaled):
                raise ValueError(f"{mode}: weight must be finite")
            q_row.append(round(scaled))
        q_rows.append(tuple(q_row))

    for col in range(cols):
        if sum(abs(row[col]) for row in q_rows) >= SCORE_LIMIT:
            raise ValueError(f"{mode}: column {col} could overflow score limit")

    return digest, tuple(raw_features), tuple(raw_actions), tuple(q_rows)


def _load_policies() -> tuple[tuple[str, ...], dict[str, _Policy], tuple[int, ...], tuple[int, ...]]:
    raw_loaded = {
        mode: (mode_id, *_read_policy_raw(mode, rel_path))
        for mode, mode_id, rel_path in POLICY_SPECS
    }
    canonical_features = raw_loaded["lines"][2][1:]
    if len(canonical_features) != 74:
        raise ValueError(f"expected 74 canonical features, found {len(canonical_features)}")
    index_of = {name: idx for idx, name in enumerate(canonical_features)}

    policies: dict[str, _Policy] = {}
    for mode, mode_id, _ in POLICY_SPECS:
        _, digest, features, actions, weights = raw_loaded[mode]
        non_bias = features[1:]
        if non_bias != canonical_features[: len(non_bias)]:
            raise ValueError(f"{mode}: feature list is not a prefix of canonical 74-feature order")
        rows = tuple((index_of[name], row) for name, row in zip(non_bias, weights[1:]))
        policies[mode] = _Policy(
            mode=mode,
            mode_id=mode_id,
            sha256=digest,
            actions=actions,
            action_cols={name: col for col, name in enumerate(actions)},
            feature_names=non_bias,
            bias=weights[0],
            rows=rows,
        )

    active: list[int] = []
    zeros: list[int] = []
    for idx in range(len(canonical_features)):
        has_nonzero = False
        for policy in policies.values():
            if idx < len(policy.rows):
                _, row = policy.rows[idx]
                if any(w != 0 for w in row):
                    has_nonzero = True
                    break
        if has_nonzero:
            active.append(idx)
        else:
            zeros.append(idx)

    return canonical_features, policies, tuple(active), tuple(zeros)


def _expected_scores(policy: _Policy, bits: tuple[int, ...]) -> dict[int, int]:
    """Column-wise integer dot product directly from quantized policy.json weights."""
    result: dict[int, int] = {}
    for action, slot in ACTION_SLOTS:
        col = policy.action_cols.get(action)
        if col is None:
            result[slot] = UNUSED_SCORE
            continue
        total = policy.bias[col]
        for feat_idx, row in policy.rows:
            if bits[feat_idx]:
                total += row[col]
        result[slot] = total
    return result


def _validate_out(out: object, label: str) -> dict[int, int]:
    if not isinstance(out, dict):
        raise ValueError(f"{label}: run callback must return dict[int, int], got {type(out).__name__}")
    for key, val in out.items():
        if not _is_int(key) or not _is_int(val):
            raise ValueError(f"{label}: goal entry ({key!r}: {val!r}) must use plain ints")
    return out


def _check_unchanged(
    before: dict[int, int],
    out: dict[int, int],
    allowed: frozenset[int],
    label: str,
) -> None:
    missing = before.keys() - out.keys()
    if missing:
        raise ValueError(f"{label}: output dropped goal(s) {sorted(missing)}")
    extra = out.keys() - before.keys()
    if extra:
        raise ValueError(f"{label}: output wrote unexpected goal(s) {sorted(extra)}")
    for goal, expected in before.items():
        if goal in allowed:
            continue
        actual = out[goal]
        if actual != expected:
            raise ValueError(
                f"{label}: goal {goal} changed unexpectedly from {expected} to {actual}"
            )


def _make_state(
    mode_id: int,
    receipt: int,
    feature_values: dict[int, int],
    score_values: dict[int, int] | None = None,
) -> dict[int, int]:
    state = dict(EXTERNAL_CANARIES)
    state[MODE_GOAL] = mode_id
    state[RECEIPT_GOAL] = receipt
    state.update(SENTINEL_SCORES if score_values is None else score_values)
    state.update(feature_values)
    return state


def audit(run: RunCallback) -> dict:
    """Audit all PPO basis weights, reset/receipt handshakes, and invalid modes via ``run``."""
    if not callable(run):
        raise TypeError("run must be callable")

    features, policies, active_indices, zero_indices = _load_policies()
    n_features = len(features)
    all_feature_goals = tuple(FEATURE_BASE + i for i in range(n_features))
    active_goals = frozenset(FEATURE_BASE + i for i in active_indices)
    zero_goals = frozenset(FEATURE_BASE + i for i in zero_indices)
    reset_allowed = active_goals | zero_goals | frozenset((RECEIPT_GOAL,))
    score_allowed = SLOT_SET | frozenset((RECEIPT_GOAL,))

    reset_calls = 0
    score_calls = 0
    mode_case_counts = {mode: 0 for mode in policies}
    checks = {
        "zero_input": 0,
        "single_feature": 0,
        "all_features": 0,
        "complementary": 0,
        "dirty_switch": 0,
        "invalid_mode": 0,
        "missing_receipt": 0,
    }

    def call_reset(state: dict[int, int], label: str) -> dict[int, int]:
        nonlocal reset_calls
        before = dict(state)
        before[RECEIPT_GOAL] = 0
        out = _validate_out(run(RESET_ENTRY, dict(before)), f"{label}[reset]")
        reset_calls += 1
        _check_unchanged(before, out, reset_allowed, f"{label}[reset]")
        receipt = out[RECEIPT_GOAL]
        if receipt != 1:
            raise ValueError(f"{label}[reset]: expected receipt 1 in goal {RECEIPT_GOAL}, got {receipt}")
        for goal in sorted(active_goals):
            if out[goal] != 0:
                raise ValueError(
                    f"{label}[reset]: active feature goal {goal} not cleared to 0 (got {out[goal]})"
                )
        for goal in sorted(zero_goals):
            if out[goal] not in (0, before[goal]):
                raise ValueError(
                    f"{label}[reset]: all-zero feature goal {goal} set to unexpected value {out[goal]}"
                )
        return out

    def call_valid_score(
        state: dict[int, int],
        policy: _Policy,
        bits: tuple[int, ...],
        label: str,
    ) -> dict[int, int]:
        nonlocal score_calls
        before = dict(state)
        out = _validate_out(run(SCORE_ENTRY, dict(before)), f"{label}[score]")
        score_calls += 1
        _check_unchanged(before, out, score_allowed, f"{label}[score]")
        receipt = out[RECEIPT_GOAL]
        if receipt != 2:
            raise ValueError(f"{label}[score]: expected receipt 2 in goal {RECEIPT_GOAL}, got {receipt}")
        expected = _expected_scores(policy, bits)
        for action, slot in ACTION_SLOTS:
            actual = out[slot]
            want = expected[slot]
            if actual != want:
                raise ValueError(
                    f"{label}[score]: {policy.mode} action {action!r} (goal {slot}) "
                    f"expected {want}, got {actual}"
                )
        mode_case_counts[policy.mode] += 1
        return out

    def call_rejected_score(
        state: dict[int, int],
        label: str,
        *,
        allow_zero_receipt: bool,
    ) -> dict[int, int]:
        nonlocal score_calls
        before = dict(state)
        out = _validate_out(run(SCORE_ENTRY, dict(before)), f"{label}[reject]")
        score_calls += 1
        allowed = frozenset((RECEIPT_GOAL,)) if allow_zero_receipt else frozenset()
        _check_unchanged(before, out, allowed, f"{label}[reject]")
        receipt = out[RECEIPT_GOAL]
        if allow_zero_receipt:
            if receipt == 2 or receipt not in (before[RECEIPT_GOAL], 0):
                raise ValueError(
                    f"{label}[reject]: invalid mode corrupted receipt {RECEIPT_GOAL} "
                    f"from {before[RECEIPT_GOAL]} to {receipt}"
                )
        elif before[RECEIPT_GOAL] != 2 and receipt == 2:
            raise ValueError(
                f"{label}[reject]: score falsely set receipt {RECEIPT_GOAL} to 2"
            )
        return out

    zero_bits = (0,) * n_features
    all_ones_bits = (1,) * n_features
    even_bits = tuple(1 if i % 2 == 0 else 0 for i in range(n_features))
    odd_bits = tuple(1 - b for b in even_bits)

    zero_scores: dict[str, dict[int, int]] = {}
    all_scores: dict[str, dict[int, int]] = {}
    last_completed: dict[str, dict[int, int]] = {}

    # 1. Zero-input (bias-only) check for all 3 modes starting from dirty features & scores.
    dirty_features = {
        FEATURE_BASE + i: (1 if i % 3 == 0 else (-1 if i % 3 == 1 else 7))
        for i in range(n_features)
    }
    for mode, policy in policies.items():
        state = _make_state(policy.mode_id, 0, dirty_features)
        state = call_reset(state, f"zero_input:{mode}")
        out = call_valid_score(state, policy, zero_bits, f"zero_input:{mode}")
        zero_scores[mode] = {slot: out[slot] for slot in SLOT_GOALS}
        checks["zero_input"] += 1

    # 2. One-hot single-feature sweep across all 74 features for all 3 modes.
    for mode, policy in policies.items():
        state = _make_state(policy.mode_id, 0, {g: 0 for g in all_feature_goals})
        for idx in range(n_features):
            for g in zero_goals:
                state[g] = 0
            state.update(SENTINEL_SCORES)
            state = call_reset(state, f"single:{mode}:{idx}:{features[idx]}")
            state[FEATURE_BASE + idx] = 1
            bits = tuple(1 if j == idx else 0 for j in range(n_features))
            state = call_valid_score(state, policy, bits, f"single:{mode}:{idx}:{features[idx]}")
            checks["single_feature"] += 1

    # 3. All-features-lit check for all 3 modes.
    for mode, policy in policies.items():
        state = _make_state(policy.mode_id, 0, {g: -1 for g in all_feature_goals})
        state = call_reset(state, f"all_features:{mode}")
        for g in all_feature_goals:
            state[g] = 1
        out = call_valid_score(state, policy, all_ones_bits, f"all_features:{mode}")
        all_scores[mode] = {slot: out[slot] for slot in SLOT_GOALS}
        checks["all_features"] += 1

    # 4. Complementary inputs (even -> reset -> odd) for all 3 modes + linear additivity check.
    for mode, policy in policies.items():
        state = _make_state(
            policy.mode_id,
            0,
            {FEATURE_BASE + i: odd_bits[i] for i in range(n_features)},
        )
        state = call_reset(state, f"complementary:{mode}:even")
        for i, bit in enumerate(even_bits):
            if bit:
                state[FEATURE_BASE + i] = 1
        even_out = call_valid_score(state, policy, even_bits, f"complementary:{mode}:even")
        checks["complementary"] += 1

        state = call_reset(even_out, f"complementary:{mode}:odd")
        for i, bit in enumerate(odd_bits):
            if bit:
                state[FEATURE_BASE + i] = 1
        odd_out = call_valid_score(state, policy, odd_bits, f"complementary:{mode}:odd")
        last_completed[mode] = dict(odd_out)
        checks["complementary"] += 1

        for action, slot in ACTION_SLOTS:
            if action in policy.action_cols:
                lhs = even_out[slot] + odd_out[slot]
                rhs = zero_scores[mode][slot] + all_scores[mode][slot]
                if lhs != rhs:
                    raise ValueError(
                        f"complementary:{mode}: additivity mismatch on {action!r} (goal {slot}): "
                        f"{lhs} != {rhs}"
                    )

    # 5. Dirty state switching across all 6 directed mode transitions + all-zero pollution checks.
    switch_plan: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("lines", all_ones_bits),
        ("general", even_bits),
        ("crowd", odd_bits),
        ("lines", even_bits),
        ("crowd", zero_bits),
        ("general", odd_bits),
        ("lines", odd_bits),
    )
    state = _make_state(
        policies["lines"].mode_id,
        2,
        {FEATURE_BASE + i: 99 - i for i in range(n_features)},
        {slot: -500001 - idx for idx, slot in enumerate(SLOT_GOALS)},
    )
    for step_idx, (mode, bits) in enumerate(switch_plan):
        policy = policies[mode]
        state[MODE_GOAL] = policy.mode_id
        state = call_reset(state, f"dirty_switch:{step_idx}:{mode}")
        for i, bit in enumerate(bits):
            if bit:
                state[FEATURE_BASE + i] = 1
        state = call_valid_score(state, policy, bits, f"dirty_switch:{step_idx}:{mode}")
        checks["dirty_switch"] += 1

    # Explicitly leave all-zero feature goal(s) polluted with non-zero values during scoring.
    for mode, dirty_val in (("general", 1), ("crowd", 99), ("lines", -5)):
        policy = policies[mode]
        state = _make_state(policy.mode_id, 0, {g: 1 for g in all_feature_goals})
        state = call_reset(state, f"dirty_zero_bit:{mode}")
        for i, bit in enumerate(even_bits):
            if bit:
                state[FEATURE_BASE + i] = 1
        for g in zero_goals:
            state[g] = dirty_val
        call_valid_score(state, policy, even_bits, f"dirty_zero_bit:{mode}")
        checks["dirty_switch"] += 1

    # 6. Invalid mode IDs with valid receipt=1 must not compute or set receipt=2.
    for bad_mode in INVALID_MODES:
        state = _make_state(bad_mode, 1, {g: 1 for g in all_feature_goals})
        call_rejected_score(state, f"invalid_mode:{bad_mode}", allow_zero_receipt=True)
        checks["invalid_mode"] += 1

    # 7. Missing or stale reset receipt (!= 1) with valid modes must not compute.
    for mode, policy in policies.items():
        for bad_receipt in INVALID_RECEIPTS:
            state = _make_state(policy.mode_id, bad_receipt, {g: 1 for g in all_feature_goals})
            call_rejected_score(
                state,
                f"missing_receipt:{mode}:{bad_receipt}",
                allow_zero_receipt=False,
            )
            checks["missing_receipt"] += 1

        # Also verify a live second score call after a valid run (receipt == 2) does not re-score.
        state = dict(last_completed[mode])
        for g in all_feature_goals:
            state[g] = 1
        state.update(SENTINEL_SCORES)
        call_rejected_score(state, f"stale_receipt:{mode}:repeat", allow_zero_receipt=False)
        checks["missing_receipt"] += 1

    mode_summary = {}
    total_verified_weights = 0
    for mode, policy in policies.items():
        verified = (1 + len(policy.feature_names)) * len(policy.actions)
        total_verified_weights += verified
        mode_summary[mode] = {
            "mode_id": policy.mode_id,
            "sha256": policy.sha256,
            "features": len(policy.feature_names),
            "actions": len(policy.actions),
            "verified_weights": verified,
            "cases": mode_case_counts[mode],
        }

    return {
        "cases": sum(checks.values()),
        "resets": reset_calls,
        "scores": score_calls,
        "features": n_features,
        "active_features": len(active_indices),
        "skipped_features": [features[i] for i in zero_indices],
        "skipped_goals": [FEATURE_BASE + i for i in zero_indices],
        "verified_weights": total_verified_weights,
        "modes": mode_summary,
        "checks": checks,
        "external_goals_checked": len(EXTERNAL_CANARIES),
    }
