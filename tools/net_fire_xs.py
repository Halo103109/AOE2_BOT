"""Generate and strictly decode the standalone abFire XS neural network."""

from __future__ import annotations

import re

from tools import net_decode, net_emit

INPUTS = tuple(range(12200, 12212))
SCORES = tuple(range(12212, 12216))
ACK = 12216

_ABNET_HEADER = "void abNet() {"
_FIRE_HEADER = "void abFire() {"

_GET_RE = re.compile(r"\bxsGetGoal\((0|[1-9][0-9]*)\)", re.ASCII)
_SET_RE = re.compile(r"\bxsSetGoal\((0|[1-9][0-9]*), ", re.ASCII)

_FWD_GET = {
    str(net_emit.RECEIPT_GOAL): str(ACK),
    **{str(net_emit.INPUT_BASE + j): str(goal) for j, goal in enumerate(INPUTS)},
}
_FWD_SET = {
    str(net_emit.RECEIPT_GOAL): str(ACK),
    **{str(net_emit.OUTPUT_BASE + k): str(goal) for k, goal in enumerate(SCORES)},
}
_REV_GET = {
    str(ACK): str(net_decode.RECEIPT_GOAL),
    **{str(goal): str(net_decode.INPUT_GOAL_BASE + j) for j, goal in enumerate(INPUTS)},
}
_REV_SET = {
    str(ACK): str(net_decode.RECEIPT_GOAL),
    **{str(goal): str(net_decode.OUTPUT_GOAL_BASE + k) for k, goal in enumerate(SCORES)},
}


def _relocate(
    source: str,
    src_header: str,
    dst_header: str,
    get_map: dict[str, str],
    set_map: dict[str, str],
) -> str:
    if not isinstance(source, str):
        raise ValueError("XS source must be a str")
    if not source.isascii():
        raise ValueError("XS source must contain only ASCII characters")
    if "\r" in source:
        raise ValueError("XS source must use LF line endings only")
    if not source.endswith("\n"):
        raise ValueError("XS source must end with a single LF newline")

    lines = source[:-1].split("\n")
    if not lines or lines[0] != src_header:
        raise ValueError(f"line 1: expected '{src_header}'")

    def _map_get(match: re.Match[str]) -> str:
        goal = match.group(1)
        mapped = get_map.get(goal)
        if mapped is None:
            raise ValueError(f"unexpected xsGetGoal goal: {goal}")
        return f"xsGetGoal({mapped})"

    def _map_set(match: re.Match[str]) -> str:
        goal = match.group(1)
        mapped = set_map.get(goal)
        if mapped is None:
            raise ValueError(f"unexpected xsSetGoal goal: {goal}")
        return f"xsSetGoal({mapped}, "

    return "\n".join(
        [dst_header, *(_SET_RE.sub(_map_set, _GET_RE.sub(_map_get, line)) for line in lines[1:])]
    ) + "\n"


def render(model: object) -> str:
    """Render a validated 12-input integer MLP dict as a standalone abFire XS function."""
    d, _ = net_emit.validate(model)
    if d != len(INPUTS):
        raise ValueError(f"abFire requires {len(INPUTS)} inputs, got {d}")
    return _relocate(net_emit.render(model), _ABNET_HEADER, _FIRE_HEADER, _FWD_GET, _FWD_SET)


def decode(source: str) -> dict[str, list[int] | list[list[int]]]:
    """Strictly decode a standalone abFire XS function via tools.net_decode."""
    abnet = _relocate(source, _FIRE_HEADER, _ABNET_HEADER, _REV_GET, _REV_SET)
    model = net_decode.decode(abnet)
    d = len(model["w1"][0])
    if d != len(INPUTS):
        raise ValueError(f"abFire requires {len(INPUTS)} inputs, got {d}")
    return model
