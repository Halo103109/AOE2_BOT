"""Render compressed PER feature collection and receipt-gated XS scoring calls.

Replaces ``tools.learned_scores.render()`` when static quantized scoring moves
to AoE2 DE XS. All three frozen production policies share one pass over
``tools.learned_facts.FEATURES``, assigning feature ``i`` (0-based) to goal
``12100 + i`` while skipping features whose quantized weights are all zero
across all three models without shifting other goal numbers.
"""
from __future__ import annotations

import re

from tools import learned_actor, learned_facts, learned_scores

MODE_GOAL = learned_scores.MODE_GOAL
RECEIPT_GOAL = 12027
FEATURE_BASE = 12100
GOAL_LIMIT = 16000
MAX_RULE_ELEMENTS = 32
MAX_LINE_BYTES = 255
INT32_LIMIT = 1 << 31

RESET_CALL = "abPpoReset"
SCORE_CALL = "abPpoScore"

MODES: dict[str, int] = dict(learned_scores.MODES)
SLOTS: dict[str, int] = dict(learned_scores.SLOTS)
UNUSED_SCORE = learned_scores.UNUSED_SCORE
TECH: dict[str, int] = {
    "pikeman": 197,
    "crossbowman": 100,
    "elite_skirmisher": 98,
}

_QUOTED_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_HEAD_RE = re.compile(r"\(\s*([^\s()]+)")


def _require_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {type(value).__name__}")
    if not -INT32_LIMIT < value < INT32_LIMIT:
        raise ValueError(f"{label} out of signed 32-bit range: {value}")
    return value


def _validate_actor(
    mode: str, actor: object, known_features: frozenset[str]
) -> dict[str, tuple[int, ...]]:
    if getattr(actor, "mode", None) != mode:
        raise ValueError(
            f"actor mode mismatch: expected {mode!r}, got {getattr(actor, 'mode', None)!r}"
        )

    features = tuple(actor.features)
    actions = tuple(actor.actions)
    weights = tuple(tuple(row) for row in actor.weights)

    if not features or features[0] != "bias":
        raise ValueError(f"{mode}: features must start with 'bias'")
    if len(set(features)) != len(features):
        raise ValueError(f"{mode}: duplicate feature names")
    for feat in features[1:]:
        if not isinstance(feat, str) or feat not in known_features:
            raise ValueError(f"{mode}: unknown feature {feat!r}")

    if not actions or "wait" not in actions or len(set(actions)) != len(actions):
        raise ValueError(f"{mode}: actions must be unique and include 'wait'")
    unknown_actions = [name for name in actions if name not in SLOTS]
    if unknown_actions:
        raise ValueError(f"{mode}: unknown actions: {unknown_actions!r}")

    if len(weights) != len(features):
        raise ValueError(
            f"{mode}: weight row count {len(weights)} != feature count {len(features)}"
        )

    checked_rows: list[tuple[int, ...]] = []
    col_abs_sums = [0] * len(actions)
    for row_idx, row in enumerate(weights):
        if len(row) != len(actions):
            raise ValueError(
                f"{mode}: weight row {row_idx} width {len(row)} != action count {len(actions)}"
            )
        checked_row: list[int] = []
        for col_idx, raw_weight in enumerate(row):
            weight = _require_int(raw_weight, f"{mode}: weight[{row_idx}][{col_idx}]")
            col_abs_sums[col_idx] += abs(weight)
            if col_abs_sums[col_idx] >= INT32_LIMIT:
                raise ValueError(
                    f"{mode}: cumulative weight overflow for action {actions[col_idx]!r}"
                )
            checked_row.append(weight)
        checked_rows.append(tuple(checked_row))

    return dict(zip(features[1:], checked_rows[1:]))


def active_features() -> tuple[tuple[int, str], ...]:
    """Return ``(goal_id, feature)`` pairs for features with any non-zero weight."""
    features = tuple(learned_facts.FEATURES)
    if not features or not all(isinstance(f, str) and f for f in features):
        raise ValueError("FEATURES must be a non-empty sequence of strings")
    if len(set(features)) != len(features):
        raise ValueError("FEATURES must not contain duplicates")
    if FEATURE_BASE + len(features) - 1 > GOAL_LIMIT:
        raise ValueError("feature goal range exceeds DE goal limit")

    known = frozenset(features)
    weight_maps = [
        _validate_actor(mode, learned_actor.load_actor(mode), known)
        for mode in MODES
    ]

    active: list[tuple[int, str]] = []
    for index, feature in enumerate(features):
        if any(
            any(weight != 0 for weight in weights[feature])
            for weights in weight_maps
            if feature in weights
        ):
            active.append((FEATURE_BASE + index, feature))
    return tuple(active)


def _validate_clause(raw: object) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"predicate condition must be str, got {type(raw).__name__}")
    if not raw.isascii() or "\r" in raw or "\n" in raw or ";" in raw or "#" in raw or '"' in raw:
        raise ValueError(f"invalid predicate condition: {raw!r}")
    clause = raw.strip()
    if not clause.startswith("(") or not clause.endswith(")"):
        raise ValueError(f"predicate condition must be a parenthesized form: {raw!r}")
    depth = 0
    for idx, ch in enumerate(clause):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0 or (depth == 0 and idx != len(clause) - 1):
                raise ValueError(f"malformed predicate condition: {raw!r}")
    if depth != 0 or not clause[1:-1].strip():
        raise ValueError(f"malformed predicate condition: {raw!r}")
    return clause


def _resolve_tech_ids(clause: str) -> str:
    resolved = clause
    for name, number in TECH.items():
        alias = learned_facts.TECHS[name]
        resolved = resolved.replace(f" {alias})", f" {number})")
    if "ri-" in resolved:
        raise ValueError(f"unresolved technology alias: {resolved!r}")
    return resolved


def _count_elements(clauses: list[str]) -> int:
    total = 0
    for clause in clauses:
        total += len(_HEAD_RE.findall(_QUOTED_RE.sub(" ", clause)))
    return total


def _format_rule(facts: list[str], actions: list[str]) -> str:
    if not facts or not actions:
        raise ValueError("defrule requires at least one fact and one action")
    elements = _count_elements(facts) + _count_elements(actions)
    if elements > MAX_RULE_ELEMENTS:
        raise ValueError(f"defrule exceeds {MAX_RULE_ELEMENTS} elements: {elements}")
    lines = [
        "(defrule",
        *(f"    {fact}" for fact in facts),
        "=>",
        *(f"    {action}" for action in actions),
        ")",
    ]
    for line in lines:
        if not line.isascii() or "\r" in line or "\n" in line:
            raise ValueError("PER output must be single-line ASCII")
        if len(line.encode("ascii")) >= MAX_LINE_BYTES:
            raise ValueError(f"PER line must be shorter than {MAX_LINE_BYTES} bytes")
    return "\n".join(lines)


def render() -> str:
    """Render compressed PER feature collection and receipt-gated XS calls."""
    rules = [
        _format_rule(
            ["(true)"],
            [
                f"(set-goal {RECEIPT_GOAL} 0)",
                f'(xs-script-call "{RESET_CALL}")',
            ],
        )
    ]

    receipt_ready = f"(goal {RECEIPT_GOAL} 1)"
    for goal_id, feature in active_features():
        raw_conds = learned_facts.predicate(feature)
        if not isinstance(raw_conds, tuple) or not raw_conds:
            raise ValueError(
                f"predicate({feature!r}) must return a non-empty tuple of conditions"
            )
        conds = [_resolve_tech_ids(_validate_clause(item)) for item in raw_conds]
        rules.append(_format_rule([receipt_ready, *conds], [f"(set-goal {goal_id} 1)"]))

    rules.append(
        _format_rule(
            [receipt_ready],
            [f'(xs-script-call "{SCORE_CALL}")'],
        )
    )
    rules.append(
        _format_rule(
            [f"(not (goal {RECEIPT_GOAL} 2))"],
            [f"(set-goal {MODE_GOAL} 0)"],
        )
    )
    return "\n\n".join(rules) + "\n"
