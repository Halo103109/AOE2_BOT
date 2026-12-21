"""Render pure-integer PER linear scoring rules for the three frozen policies."""
from __future__ import annotations

from tools.learned_actor import load_actor
from tools.learned_facts import predicate

MODE_GOAL = 12000
UNUSED_SCORE = -1073741824
MAX_RULE_OPS = 16
MAX_LINE_BYTES = 240
INT32_LIMIT = 1 << 31

MODES: dict[str, int] = {
    "general": 1,
    "crowd": 2,
    "lines": 3,
}

SLOTS: dict[str, int] = {
    "knight": 12010,
    "pikeman": 12011,
    "crossbowman": 12012,
    "elite_skirmisher": 12013,
    "spearman": 12014,
    "archer": 12015,
    "skirmisher": 12016,
    "wait": 12017,
}


def _require_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {type(value).__name__}")
    if not -INT32_LIMIT < value < INT32_LIMIT:
        raise ValueError(f"{label} out of signed 32-bit range: {value}")
    return value


def _validate_clause(raw: object) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"predicate condition must be str, got {type(raw).__name__}")
    if not raw.isascii() or "\r" in raw or "\n" in raw or ";" in raw or "#" in raw:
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


def _format_rule(facts: list[str], actions: list[str]) -> str:
    if not facts or not actions:
        raise ValueError("defrule requires at least one fact and one action")
    if len(facts) + len(actions) > MAX_RULE_OPS:
        raise ValueError(f"defrule exceeds {MAX_RULE_OPS} top-level operations")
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


def _validate_actor(mode: str, actor: object) -> tuple[tuple[str, ...], dict[str, int], tuple[tuple[int, ...], ...]]:
    if getattr(actor, "mode", None) != mode:
        raise ValueError(f"actor mode mismatch: expected {mode!r}, got {getattr(actor, 'mode', None)!r}")

    features = tuple(actor.features)
    actions = tuple(actor.actions)
    weights = tuple(tuple(row) for row in actor.weights)

    if not features or features[0] != "bias":
        raise ValueError(f"{mode}: features must start with 'bias'")
    if len(set(features)) != len(features):
        raise ValueError(f"{mode}: duplicate feature names")
    for feat in features[1:]:
        if not isinstance(feat, str) or ">=" not in feat:
            raise ValueError(f"{mode}: feature must contain '>=': {feat!r}")

    if not actions or "wait" not in actions or len(set(actions)) != len(actions):
        raise ValueError(f"{mode}: actions must be unique and include 'wait'")
    unknown = [name for name in actions if name not in SLOTS]
    if unknown:
        raise ValueError(f"{mode}: unknown actions: {unknown!r}")

    if len(weights) != len(features):
        raise ValueError(f"{mode}: weight row count {len(weights)} != feature count {len(features)}")

    checked_rows: list[tuple[int, ...]] = []
    col_abs_sums = [0] * len(actions)
    for row_idx, row in enumerate(weights):
        if len(row) != len(actions):
            raise ValueError(f"{mode}: weight row {row_idx} width {len(row)} != action count {len(actions)}")
        checked_row: list[int] = []
        for col_idx, raw_weight in enumerate(row):
            weight = _require_int(raw_weight, f"{mode}: weight[{row_idx}][{col_idx}]")
            col_abs_sums[col_idx] += abs(weight)
            if col_abs_sums[col_idx] >= INT32_LIMIT:
                raise ValueError(f"{mode}: cumulative weight overflow for action {actions[col_idx]!r}")
            checked_row.append(weight)
        checked_rows.append(tuple(checked_row))

    action_index = {name: idx for idx, name in enumerate(actions)}
    return features, action_index, tuple(checked_rows)


def _render_mode(mode: str, mode_id: int) -> list[str]:
    actor = load_actor(mode)
    features, action_index, weights = _validate_actor(mode, actor)
    gate = f"(goal {MODE_GOAL} {mode_id})"

    bias_row = weights[0]
    bias_actions = [
        f"(set-goal {slot} {bias_row[action_index[action]] if action in action_index else UNUSED_SCORE})"
        for action, slot in SLOTS.items()
    ]
    rules = [_format_rule([gate], bias_actions)]

    for feature, row in zip(features[1:], weights[1:]):
        updates: list[str] = []
        for action, slot in SLOTS.items():
            idx = action_index.get(action)
            if idx is None:
                continue
            weight = row[idx]
            if weight > 0:
                updates.append(f"(up-modify-goal {slot} c:+ {weight})")
            elif weight < 0:
                updates.append(f"(up-modify-goal {slot} c:- {abs(weight)})")
        if not updates:
            continue

        raw_conds = predicate(feature)
        if not isinstance(raw_conds, tuple) or not raw_conds:
            raise ValueError(f"{mode}: predicate({feature!r}) must return a non-empty tuple of conditions")
        conds = [_validate_clause(item) for item in raw_conds]
        rules.append(_format_rule([gate, *conds], updates))

    return rules


def render() -> str:
    """Render PER scoring rules for general (1), crowd (2), and lines (3)."""
    rules: list[str] = []
    for mode, mode_id in MODES.items():
        rules.extend(_render_mode(mode, mode_id))
    return "\n\n".join(rules) + "\n"
