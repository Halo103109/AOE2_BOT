"""Render static integer XS scoring code for the three frozen PPO policies."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from tools import learned_actor, learned_facts, learned_scores

MODE_GOAL = 12000
RECEIPT_GOAL = 12027
FEATURE_BASE = 12100
UNUSED_SCORE = -1073741824
SCORE_LIMIT = 1 << 30
MAX_LINE_LEN = 200
MAX_RESET_LINES = 99
MAX_DECISION_LINES = 900

RESET_FUNC = "abPpoReset"
SCORE_FUNC = "abPpoScore"

MODES: dict[str, int] = {
    "general": 1,
    "crowd": 2,
    "lines": 3,
}

MODE_FUNCS: dict[str, str] = {
    "general": "abGeneral",
    "crowd": "abCrowd",
    "lines": "abLines",
}


def _require_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {type(value).__name__}")
    return value


def _validate_features(raw_features: object) -> dict[str, int]:
    if not isinstance(raw_features, Sequence) or isinstance(raw_features, (str, bytes)):
        raise ValueError("FEATURES must be a sequence of feature names")
    features = tuple(raw_features)
    if not features:
        raise ValueError("FEATURES must be non-empty")
    index: dict[str, int] = {}
    for idx, feat in enumerate(features):
        if not isinstance(feat, str) or not feat or feat == "bias":
            raise ValueError(f"invalid feature name at index {idx}: {feat!r}")
        if feat in index:
            raise ValueError(f"duplicate feature name: {feat!r}")
        index[feat] = idx
    return index


def _validate_slots(raw_slots: object, feature_count: int) -> tuple[tuple[str, int], ...]:
    if not isinstance(raw_slots, Mapping) or not raw_slots:
        raise ValueError("SLOTS must be a non-empty mapping")
    reserved = {MODE_GOAL, RECEIPT_GOAL}
    feature_end = FEATURE_BASE + feature_count
    seen_goals: set[int] = set()
    items: list[tuple[str, int]] = []
    for action, raw_goal in raw_slots.items():
        if not isinstance(action, str) or not action:
            raise ValueError(f"invalid slot action name: {action!r}")
        goal = _require_int(raw_goal, f"slot goal for {action!r}")
        if goal < 0:
            raise ValueError(f"slot goal must be non-negative: {goal}")
        if goal in seen_goals:
            raise ValueError(f"duplicate slot goal: {goal}")
        if goal in reserved or FEATURE_BASE <= goal < feature_end:
            raise ValueError(f"slot goal collides with reserved goal range: {goal}")
        seen_goals.add(goal)
        items.append((action, goal))
    if "wait" not in raw_slots:
        raise ValueError("SLOTS must include 'wait'")
    return tuple(items)


def _validate_actor(
    mode: str,
    actor: object,
    feature_index: dict[str, int],
    slot_names: set[str],
) -> tuple[tuple[str, ...], dict[str, int], tuple[tuple[int, ...], ...]]:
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
        if not isinstance(feat, str) or feat not in feature_index:
            raise ValueError(f"{mode}: unknown feature {feat!r}")

    if not actions or "wait" not in actions or len(set(actions)) != len(actions):
        raise ValueError(f"{mode}: actions must be unique and include 'wait'")
    unknown_actions = [name for name in actions if name not in slot_names]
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
            if col_abs_sums[col_idx] >= SCORE_LIMIT:
                raise ValueError(
                    f"{mode}: conservative 32-bit bound exceeded for action {actions[col_idx]!r}"
                )
            checked_row.append(weight)
        checked_rows.append(tuple(checked_row))

    action_index = {name: idx for idx, name in enumerate(actions)}
    return features, action_index, tuple(checked_rows)


def _format_if_block(goal: int, updates: list[str]) -> list[str]:
    one_line = f"    if (xsGetGoal({goal}) == 1) {{ {' '.join(updates)} }}"
    if len(one_line) <= MAX_LINE_LEN:
        return [one_line]

    lines = [f"    if (xsGetGoal({goal}) == 1) {{"]
    current = "       "
    for stmt in updates:
        candidate = f"{current} {stmt}"
        if len(candidate) <= MAX_LINE_LEN:
            current = candidate
        else:
            if current.strip():
                lines.append(current)
            current = f"        {stmt}"
            if len(current) > MAX_LINE_LEN:
                raise ValueError(f"XS statement exceeds {MAX_LINE_LEN} chars: {stmt!r}")
    if current.strip():
        lines.append(current)
    lines.append("    }")
    return lines


def _render_reset(used_goals: tuple[int, ...]) -> list[list[str]]:
    if len(used_goals) + 3 <= MAX_RESET_LINES:
        lines = [f"void {RESET_FUNC}() {{"]
        for goal in used_goals:
            lines.append(f"    xsSetGoal({goal}, 0);")
        lines.append(f"    xsSetGoal({RECEIPT_GOAL}, 1);")
        lines.append("}")
        return [lines]

    chunk_size = MAX_RESET_LINES - 2
    funcs: list[list[str]] = []
    helper_names: list[str] = []
    for chunk_idx in range(0, len(used_goals), chunk_size):
        helper = f"abReset{len(helper_names)}"
        helper_names.append(helper)
        body = [f"void {helper}() {{"]
        for goal in used_goals[chunk_idx : chunk_idx + chunk_size]:
            body.append(f"    xsSetGoal({goal}, 0);")
        body.append("}")
        funcs.append(body)

    entry = [f"void {RESET_FUNC}() {{"]
    for helper in helper_names:
        entry.append(f"    {helper}();")
    entry.append(f"    xsSetGoal({RECEIPT_GOAL}, 1);")
    entry.append("}")
    if len(entry) > MAX_RESET_LINES:
        raise ValueError(f"{RESET_FUNC} exceeds {MAX_RESET_LINES} lines")
    funcs.append(entry)
    return funcs


def _render_mode(
    mode: str,
    features: tuple[str, ...],
    action_index: dict[str, int],
    weights: tuple[tuple[int, ...], ...],
    feature_index: dict[str, int],
    slot_items: tuple[tuple[str, int], ...],
) -> list[str]:
    func_name = MODE_FUNCS[mode]
    bias_row = weights[0]
    lines = [f"void {func_name}() {{"]

    for slot_idx, (action, _goal) in enumerate(slot_items):
        idx = action_index.get(action)
        init_val = bias_row[idx] if idx is not None else UNUSED_SCORE // 2
        lines.append(f"    int s{slot_idx} = {init_val};")
    # XS Check rejects ten-digit integer literals. Construct the exact
    # unused score -2**30 with two nine-digit operands instead.
    for slot_idx, (action, _) in enumerate(slot_items):
        if action not in action_index:
            lines.append(f"    s{slot_idx} = s{slot_idx} - {-(UNUSED_SCORE // 2)};")

    for feat, row in zip(features[1:], weights[1:]):
        updates: list[str] = []
        for slot_idx, (action, _goal) in enumerate(slot_items):
            idx = action_index.get(action)
            if idx is None:
                continue
            weight = row[idx]
            if weight > 0:
                updates.append(f"s{slot_idx} = s{slot_idx} + {weight};")
            elif weight < 0:
                updates.append(f"s{slot_idx} = s{slot_idx} - {-weight};")
        if not updates:
            continue
        goal = FEATURE_BASE + feature_index[feat]
        lines.extend(_format_if_block(goal, updates))

    for slot_idx, (_action, slot_goal) in enumerate(slot_items):
        lines.append(f"    xsSetGoal({slot_goal}, s{slot_idx});")
    lines.append("}")

    if len(lines) > MAX_DECISION_LINES:
        raise ValueError(f"{func_name} exceeds {MAX_DECISION_LINES} lines ({len(lines)})")
    return lines


def _render_dispatch() -> list[str]:
    lines = [
        f"void {SCORE_FUNC}() {{",
        f"    if (xsGetGoal({RECEIPT_GOAL}) == 1) {{",
    ]
    for mode, mode_id in MODES.items():
        func_name = MODE_FUNCS[mode]
        lines.extend(
            [
                f"        if (xsGetGoal({MODE_GOAL}) == {mode_id}) {{",
                f"            {func_name}();",
                f"            xsSetGoal({RECEIPT_GOAL}, 2);",
                "        }",
            ]
        )
    lines.extend(["    }", "}"])
    return lines


def _validate_output(text: str) -> str:
    if not text.isascii() or "\r" in text or not text.endswith("\n"):
        raise ValueError("XS output must be LF-only ASCII with a trailing newline")
    for line_no, line in enumerate(text.splitlines(), start=1):
        if len(line) > MAX_LINE_LEN:
            raise ValueError(
                f"XS line {line_no} exceeds {MAX_LINE_LEN} chars ({len(line)})"
            )
    return text


def render() -> str:
    """Render static integer XS scoring functions for general, crowd, and lines."""
    feature_index = _validate_features(learned_facts.FEATURES)
    slot_items = _validate_slots(learned_scores.SLOTS, len(feature_index))
    slot_names = {action for action, _goal in slot_items}

    validated: dict[str, tuple[tuple[str, ...], dict[str, int], tuple[tuple[int, ...], ...]]] = {}
    used_indices: set[int] = set()
    for mode in MODES:
        actor = learned_actor.load_actor(mode)
        features, action_index, weights = _validate_actor(mode, actor, feature_index, slot_names)
        validated[mode] = (features, action_index, weights)
        for feat, row in zip(features[1:], weights[1:]):
            if any(weight != 0 for weight in row):
                used_indices.add(feature_index[feat])

    used_goals = tuple(FEATURE_BASE + idx for idx in sorted(used_indices))
    functions = _render_reset(used_goals)
    for mode in MODES:
        features, action_index, weights = validated[mode]
        functions.append(
            _render_mode(mode, features, action_index, weights, feature_index, slot_items)
        )
    functions.append(_render_dispatch())

    text = "\n\n".join("\n".join(func) for func in functions) + "\n"
    return _validate_output(text)
