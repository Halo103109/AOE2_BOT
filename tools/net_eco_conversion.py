"""Pure-stdlib audit of whether a 25-minute resource lead converts into a match win.

Counts each game once from the perspective of the side ahead in 25-minute
delivered resources, across swapped seats of a single two-player matchup.
Descriptive only: no seed pairing, significance intervals, or file I/O.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

_FIELDS = ("players", "status", "winners", "seconds", "delivered25")
_STATUSES = ("win", "draw", "timeout")


def _finite_number(value: object, label: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    if positive and number <= 0.0:
        raise ValueError(f"{label} must be positive")
    if not positive and number < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return 0.0 if number == 0.0 else number


def summarize(rows: object) -> dict[str, int]:
    """Summarize how often the 25-minute delivered-resource leader wins, loses, draws, or times out."""
    if isinstance(rows, (str, bytes, Mapping)):
        raise ValueError("rows must be a non-empty sequence of row mappings")
    try:
        items = list(rows)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("rows must be a non-empty sequence of row mappings") from exc
    if not items:
        raise ValueError("rows must be non-empty")

    pair: frozenset[str] | None = None
    early = tied = ahead_wins = ahead_losses = draws = timeouts = 0
    for idx, row in enumerate(items):
        label = f"rows[{idx}]"
        if not isinstance(row, Mapping) or any(k not in row for k in _FIELDS):
            raise ValueError(f"{label} missing required fields")

        players = row["players"]
        if not isinstance(players, (list, tuple)) or len(players) != 2:
            raise ValueError(f"{label}.players must be a 2-element list or tuple")
        p1, p2 = players
        if type(p1) is not str or not p1.strip() or type(p2) is not str or not p2.strip() or p1 == p2:
            raise ValueError(f"{label}.players must name two distinct non-empty sides")
        sides = frozenset((p1, p2))
        if pair is None:
            pair = sides
        elif sides != pair:
            raise ValueError(f"{label}.players does not match the single two-side matchup")

        status, winners = row["status"], row["winners"]
        if type(status) is not str or status not in _STATUSES:
            raise ValueError(f"{label}.status must be 'win', 'draw', or 'timeout'")
        if not isinstance(winners, (list, tuple)) or any(type(w) is not int for w in winners):
            raise ValueError(f"{label}.winners must be a list of seat ints")
        if status == "win":
            if len(winners) != 1 or winners[0] not in (1, 2):
                raise ValueError(f"{label}.winners must be [1] or [2] when status is 'win'")
        elif winners:
            raise ValueError(f"{label}.winners must be empty when status is {status!r}")

        seconds = _finite_number(row["seconds"], f"{label}.seconds", positive=True)
        delivered25 = row["delivered25"]
        if seconds < 1500.0:
            if delivered25 is not None:
                raise ValueError(f"{label}.delivered25 must be None when game ended before 1500 s")
            early += 1
            continue
        if not isinstance(delivered25, (list, tuple)) or len(delivered25) != 2:
            raise ValueError(f"{label}.delivered25 must be [p1, p2] when seconds >= 1500")
        d1 = _finite_number(delivered25[0], f"{label}.delivered25[0]")
        d2 = _finite_number(delivered25[1], f"{label}.delivered25[1]")

        if math.isclose(d1, d2, rel_tol=1e-12, abs_tol=1e-12):
            tied += 1
        elif status == "draw":
            draws += 1
        elif status == "timeout":
            timeouts += 1
        else:
            leader = 1 if d1 > d2 else 2
            if winners[0] == leader:
                ahead_wins += 1
            else:
                ahead_losses += 1

    return {
        "n": len(items),
        "early": early,
        "tied": tied,
        "ahead_wins": ahead_wins,
        "ahead_losses": ahead_losses,
        "draws": draws,
        "timeouts": timeouts,
    }
