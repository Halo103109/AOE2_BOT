"""Exhaustive missing-observation sensitivity envelope for abFork recommendations.

Pure offline, in-memory analysis for historical observations where the first 9
raw features (unit counts and resource stock) and elapsed ``seconds`` are known,
while ``raw[9]`` (housing headroom) and ``raw[10]`` (global queued count) were
not recorded.

``tools.net_fork.encode`` maps both missing raw features onto ``0..15`` (any
negative housing headroom folds into ``0`` and any value above ``15`` folds into
``15``), so enumerating all 16 x 16 = 256 discrete pairs covers every possible
encoded input consistent with the known fields.

The returned counts describe only the missing-observation sensitivity range of
``scores[3] - scores[2]`` across those 256 discrete cells. They are not
probabilities, do not infer true historical commands, and perform no training or
file I/O.
"""

from __future__ import annotations

from tools import net_decode, net_emit, net_fork

INPUT_DIM = 12
HIDDEN_DIM = 16
OUTPUT_DIM = 4
KNOWN_PREFIX = 9
GRID_VALUES = range(16)
CELLS = len(GRID_VALUES) * len(GRID_VALUES)


def _validate_model(model: object) -> None:
    d, h = net_emit.validate(model)
    if (
        d != INPUT_DIM
        or h != HIDDEN_DIM
        or len(model["w2"]) != OUTPUT_DIM
        or len(model["b2"]) != OUTPUT_DIM
    ):
        raise ValueError(
            f"model must have {INPUT_DIM} inputs, {HIDDEN_DIM} hidden units, and "
            f"{OUTPUT_DIM} outputs; got ({d}, {h}, {len(model['w2'])})"
        )


def _validate_known(roster_stock: object, seconds: object) -> list[int]:
    if type(roster_stock) is not list or len(roster_stock) != KNOWN_PREFIX:
        raise ValueError(
            f"roster_stock must be a list of {KNOWN_PREFIX} non-negative ints"
        )
    prefix: list[int] = []
    for idx, value in enumerate(roster_stock):
        if type(value) is not int or value < 0:
            raise ValueError(f"roster_stock[{idx}] must be a non-negative int")
        prefix.append(value)
    if type(seconds) is not int or seconds < 0:
        raise ValueError("seconds must be a non-negative int")
    return prefix


def summarize(
    model: object, roster_stock: list[int], seconds: int
) -> dict[str, int | str]:
    """Enumerate all 256 discrete (headroom, queue) cells and summarize margin range."""
    _validate_model(model)
    prefix = _validate_known(roster_stock, seconds)

    margins: list[int] = []
    for headroom in GRID_VALUES:
        for queue in GRID_VALUES:
            x = net_fork.encode([*prefix, headroom, queue, seconds])
            scores = net_decode.score(model, x)
            margins.append(scores[3] - scores[2])

    switch_cells = sum(margin > 0 for margin in margins)
    ties = sum(margin == 0 for margin in margins)
    if switch_cells == 0:
        decision = "keep"
    elif switch_cells == CELLS:
        decision = "switch"
    else:
        decision = "depends"

    return {
        "cells": CELLS,
        "switch_cells": switch_cells,
        "ties": ties,
        "min_margin": min(margins),
        "max_margin": max(margins),
        "decision": decision,
    }
