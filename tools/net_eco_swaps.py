"""Descriptive side-swap flip summary for paired 1v1 match series.

Pure Python standard-library helper. Classifies each seed's swapped pair into
one mutually exclusive bucket (timeout takes priority over draw, then decisive
sweeps/splits) without ranking, bootstrapping, or statistical inference.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

STATUSES = frozenset(("win", "draw", "timeout"))


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _seq(value: object, label: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a sequence")
    return value


def summarize(rows: Sequence[Mapping[str, object]], left: str, right: str) -> dict[str, int]:
    """Classify each seed's swapped 1v1 pair into one mutually exclusive outcome bucket."""
    left, right = _text(left, "left"), _text(right, "right")
    if left == right:
        raise ValueError("left and right must differ")
    rows = _seq(rows, "rows")
    if not rows:
        raise ValueError("rows must be non-empty")

    by_seed: dict[int, dict[int, tuple[str, int | None]]] = {}
    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} must be a mapping")
        seed = row.get("seed")
        if type(seed) is not int:
            raise ValueError(f"{label}.seed must be an int")
        players = _seq(row.get("players"), f"{label}.players")
        if len(players) != 2 or any(type(p) is not str or not p.strip() for p in players):
            raise ValueError(f"{label}.players must have two non-empty arm names")
        pair = (players[0], players[1])
        if pair == (left, right):
            side = 1
        elif pair == (right, left):
            side = 2
        else:
            raise ValueError(f"{label}.players must match ({left!r}, {right!r}) or swapped")

        status = row.get("status")
        if type(status) is not str or status not in STATUSES:
            raise ValueError(f"{label}.status must be one of win, draw, timeout")
        winners = _seq(row.get("winners"), f"{label}.winners")
        if status == "win":
            if len(winners) != 1 or type(winners[0]) is not int or winners[0] not in (1, 2):
                raise ValueError(f"{label}.winners must be [1] or [2] when status is 'win'")
            winner: int | None = winners[0]
        else:
            if len(winners) != 0:
                raise ValueError(f"{label}.winners must be empty when status is {status!r}")
            winner = None

        bucket = by_seed.setdefault(seed, {})
        if side in bucket:
            raise ValueError(f"duplicate side {side} for seed {seed}")
        bucket[side] = (status, winner)

    counts = {
        "seeds": len(by_seed),
        "unresolved": 0,
        "with_draw": 0,
        "left_sweep": 0,
        "right_sweep": 0,
        "seat1_sweep": 0,
        "seat2_sweep": 0,
    }
    for seed, sides in by_seed.items():
        if set(sides) != {1, 2}:
            raise ValueError(f"seed {seed} must have both swapped sides")
        (s1, w1), (s2, w2) = sides[1], sides[2]
        if "timeout" in (s1, s2):
            counts["unresolved"] += 1
        elif "draw" in (s1, s2):
            counts["with_draw"] += 1
        elif w1 == 1 and w2 == 2:
            counts["left_sweep"] += 1
        elif w1 == 2 and w2 == 1:
            counts["right_sweep"] += 1
        elif w1 == 1 and w2 == 1:
            counts["seat1_sweep"] += 1
        else:
            counts["seat2_sweep"] += 1
    return counts
