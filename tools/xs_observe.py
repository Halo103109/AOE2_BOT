"""Render XS observation reset and preprocessing suffix for one apprentice.mlp.v1 model.

Raw integer inputs live in Goals 12800+i (in ``xs_inputs.describe(model)["raw_inputs"]``
order), legal action bits in Goals 12600+j (model action order), preprocessed features in
Goals 12300+i, the predicted action index in Goal 12700, and the handshake state in Goal
12701 (0=idle/invalid, 1=armed by reset, 2=fresh prediction).

``render(model)`` emits only ``abObservationReset()`` and ``abObserve()`` as strict
ASCII+LF XS code with 4-space indentation, calling an externally defined ``abPredict()``.
Pure stdlib, no disk or network access.
"""
from __future__ import annotations

from tools import xs_inputs
from training.apprentice import batch_data

RAW_GOALS = 12800
STATE_GOAL = 12701
MIN_RAW = -xs_inputs.LIMIT
MAX_RAW = xs_inputs.LIMIT
UNSET_RAW = MIN_RAW - 1
SENTINELS = {
    "int": None,
    "flag_sentinel_-1": -1,
    f"distance_sentinel_{batch_data.SENTINEL}": batch_data.SENTINEL,
}


def _sentinel(kind: str) -> int | None:
    if kind not in SENTINELS:
        raise ValueError(f"unsupported raw input kind {kind!r}")
    return SENTINELS[kind]


def _bounds(lines: list[str], goal: int, low: int, high: int) -> None:
    lines.append(f"    if (xsGetGoal({goal}) < {low}) {{")
    lines.append("        ok = 0;")
    lines.append("    }")
    lines.append(f"    if (xsGetGoal({goal}) > {high}) {{")
    lines.append("        ok = 0;")
    lines.append("    }")


def render(model: dict) -> str:
    desc = xs_inputs.describe(model)
    result_goal = desc["result_goal"]
    raw_inputs = desc["raw_inputs"]
    actions = desc["actions"]

    raw_goal = {item["name"]: RAW_GOALS + i for i, item in enumerate(raw_inputs)}
    raw_sentinel = {item["name"]: _sentinel(item["kind"]) for item in raw_inputs}
    action_goal = {item["name"]: item["goal"] for item in actions}

    lines = [
        "void abObservationReset() {",
        f"    xsSetGoal({result_goal}, -1);",
    ]
    for i in range(len(raw_inputs)):
        lines.append(f"    xsSetGoal({RAW_GOALS + i}, {UNSET_RAW});")
    for action in actions:
        lines.append(f"    xsSetGoal({action['goal']}, -1);")
    lines.append(f"    xsSetGoal({STATE_GOAL}, 1);")
    lines.append("}")

    lines.extend([
        "void abObserve() {",
        "    int ok = 1;",
        f"    if (xsGetGoal({STATE_GOAL}) != 1) {{",
        "        ok = 0;",
        "    }",
        f"    xsSetGoal({STATE_GOAL}, 0);",
        f"    xsSetGoal({result_goal}, -1);",
    ])
    for i in range(len(raw_inputs)):
        _bounds(lines, RAW_GOALS + i, MIN_RAW, MAX_RAW)
    for action in actions:
        _bounds(lines, action["goal"], 0, 1)

    lines.append("    if (ok == 1) {")
    for feat in desc["features"]:
        fg = feat["goal"]
        kind = feat["kind"]
        source = feat["source"]
        if kind == "legal":
            lines.append(f"        xsSetGoal({fg}, xsGetGoal({action_goal[source]}));")
        elif kind == "missing":
            rg = raw_goal[source]
            sv = raw_sentinel[source]
            if sv is None:
                raise ValueError(f"missing feature {feat['name']!r} has no sentinel")
            lines.append(f"        xsSetGoal({fg}, 0);")
            lines.append(f"        if (xsGetGoal({rg}) == {sv}) {{")
            lines.append(f"            xsSetGoal({fg}, 1);")
            lines.append("        }")
        elif kind == "raw":
            rg = raw_goal[source]
            sv = raw_sentinel[source]
            lines.append(f"        xsSetGoal({fg}, xsGetGoal({rg}));")
            if sv is not None:
                lines.append(f"        if (xsGetGoal({rg}) == {sv}) {{")
                lines.append(f"            xsSetGoal({fg}, 0);")
                lines.append("        }")
        else:
            raise ValueError(f"unsupported feature kind {kind!r}")
    lines.append("        abPredict();")
    lines.append(f"        xsSetGoal({STATE_GOAL}, 2);")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"
