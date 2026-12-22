"""Undiscounted potential-difference returns for a margin trajectory.

Margins are asset advantages over the opponent, already normalized per seat by
the caller. Each step pays only the change in a bounded potential (gamma = 1),
so waiting, holding a lead, or swinging back and forth cannot accumulate
reward. A real ending replaces the last potential with the match outcome.
Nothing here depends on actions, unit types, elapsed time, or maps.
"""

from __future__ import annotations

import math
import sys

WEIGHT = 0.25
SCALE = 300.0
OUTCOMES = (-1, 0, 1)


def _number(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def potential(margin: int | float, *, scale: int | float = SCALE) -> float:
    """Return ``0.25 * tanh(margin / scale)``."""
    margin = _number(margin, "margin")
    scale = _number(scale, "scale")
    if scale <= 0:
        raise ValueError("scale must be positive")
    return WEIGHT * math.tanh(margin / scale)


def trajectory(
    margins: list[int | float],
    *,
    outcome: int | None = None,
    scale: int | float = SCALE,
) -> dict[str, object]:
    """Return per-step rewards for time-ordered margins.

    ``outcome=None`` marks a truncated trajectory, which only compares
    positions. An outcome of -1, 0, or 1 marks a real loss, draw, or win: the
    last step pays the outcome minus the previous potential, and the final
    margin is validated but otherwise unused.
    """
    if type(margins) is not list or len(margins) < 2:
        raise ValueError("margins must be a list of at least two numbers")
    if outcome is not None and (type(outcome) is not int or outcome not in OUTCOMES):
        raise ValueError("outcome must be None or a strict int in -1, 0, 1")

    values = [potential(margin, scale=scale) for margin in margins]
    terminal = outcome is not None
    # The value each step moves to; a real ending is worth exactly its outcome.
    targets = values[1:]
    if terminal:
        targets[-1] = float(outcome)
    steps = [after - before for before, after in zip(values, targets)]

    total = math.fsum(steps)
    # Each step rounds by less than one epsilon, so this bound is never tight.
    if abs(total - (targets[-1] - values[0])) > len(margins) * sys.float_info.epsilon:
        raise ArithmeticError("step rewards do not match the trajectory endpoints")
    return {
        "steps": steps,
        "total": total,
        "start": values[0],
        "end": 0.0 if terminal else values[-1],
        "terminal": terminal,
        "outcome": outcome,
    }
