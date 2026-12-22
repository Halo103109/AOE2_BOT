"""Standalone offline XS scorer for abFork with an isolated goal range."""

from __future__ import annotations

from tools import net_decode, net_emit
from tools.net_fire_xs import _relocate

INPUTS = tuple(range(13000, 13012))
SCORES = tuple(range(13012, 13016))
ACK = 13016
HIDDEN_SIZES = (8, 16, 32)
OUTPUTS = len(SCORES)

HEADER = "void abFork() {"
NATIVE = "void abNet() {"

READ = {
    str(net_emit.RECEIPT_GOAL): str(ACK),
    **{str(net_emit.INPUT_BASE + i): str(goal) for i, goal in enumerate(INPUTS)},
}
WRITE = {
    str(net_emit.RECEIPT_GOAL): str(ACK),
    **{str(net_emit.OUTPUT_BASE + i): str(goal) for i, goal in enumerate(SCORES)},
}
_REV_READ = {
    str(ACK): str(net_decode.RECEIPT_GOAL),
    **{str(goal): str(net_decode.INPUT_GOAL_BASE + i) for i, goal in enumerate(INPUTS)},
}
_REV_WRITE = {
    str(ACK): str(net_decode.RECEIPT_GOAL),
    **{str(goal): str(net_decode.OUTPUT_GOAL_BASE + i) for i, goal in enumerate(SCORES)},
}


def _validate_shape(model: object) -> tuple[int, int]:
    d, h = net_emit.validate(model)
    if d != len(INPUTS) or h not in HIDDEN_SIZES or len(model["w2"]) != OUTPUTS:
        raise ValueError(
            f"abFork requires {len(INPUTS)} inputs, hidden size in {HIDDEN_SIZES}, "
            f"and {OUTPUTS} outputs; got ({d}, {h}, {len(model['w2'])})"
        )
    return d, h


def render(model: object) -> str:
    """Render a validated abFork integer MLP as a standalone XS function."""
    _validate_shape(model)
    return _relocate(net_emit.render(model), NATIVE, HEADER, READ, WRITE)


def decode(source: str) -> dict[str, list[int] | list[list[int]]]:
    """Strictly decode a standalone abFork XS function into integer weights."""
    abnet = _relocate(source, HEADER, NATIVE, _REV_READ, _REV_WRITE)
    model = net_decode.decode(abnet)
    _validate_shape(model)
    return model
