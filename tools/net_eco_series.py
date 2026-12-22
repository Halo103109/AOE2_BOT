"""Descriptive score-bound summary for swapped-side 1v1 economy match series.

Pure Python standard-library helper. Keeps timeouts as an explicit [0, 1] score
range rather than dropping them or scoring them as draws; reports seed-cluster
bootstrap score-bound intervals only and makes no win-rate claim.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random

DRAWS = 2000
BOOT_SEED = 80
STATUSES = frozenset(("win", "draw", "timeout"))


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _seq(value: object, label: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a sequence")
    return value


def _pos_finite(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a positive finite number")
    try:
        num = float(value)
    except OverflowError:
        num = math.inf
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{label} must be positive and finite")
    return num


def _quantile(ordered: list[float], p: float) -> float:
    pos = (len(ordered) - 1) * p
    low = math.floor(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def summarize(rows: Sequence[Mapping[str, object]], left: str, right: str) -> dict[str, object]:
    """Summarize one complete swapped-side 1v1 series from ``left``'s perspective."""
    left, right = _text(left, "left"), _text(right, "right")
    if left == right:
        raise ValueError("left and right must differ")
    rows = _seq(rows, "rows")
    if not rows:
        raise ValueError("rows must be non-empty")

    by_seed: dict[int, dict[int, tuple[str, float]]] = {}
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
            outcome = "win" if winners[0] == side else "loss"
        else:
            if len(winners) != 0:
                raise ValueError(f"{label}.winners must be empty when status is {status!r}")
            outcome = status

        seconds = _pos_finite(row.get("seconds"), f"{label}.seconds")
        bucket = by_seed.setdefault(seed, {})
        if side in bucket:
            raise ValueError(f"duplicate side {side} for seed {seed}")
        bucket[side] = (outcome, seconds)

    ordered_seeds = sorted(by_seed)
    for seed in ordered_seeds:
        if set(by_seed[seed]) != {1, 2}:
            raise ValueError(f"seed {seed} must have both swapped sides")

    wins = losses = draws = timeouts = 0
    all_seconds: list[float] = []
    seed_low: list[float] = []
    seed_high: list[float] = []
    for seed in ordered_seeds:
        sw = sd = st = 0
        for side in (1, 2):
            outcome, sec = by_seed[seed][side]
            all_seconds.append(sec)
            if outcome == "win":
                wins += 1
                sw += 1
            elif outcome == "loss":
                losses += 1
            elif outcome == "draw":
                draws += 1
                sd += 1
            else:
                timeouts += 1
                st += 1
        seed_low.append((sw + 0.5 * sd) / 2.0)
        seed_high.append((sw + 0.5 * sd + st) / 2.0)

    n = len(all_seconds)
    n_seeds = len(ordered_seeds)
    try:
        mean_seconds = math.fsum(all_seconds) / n
    except OverflowError:
        raise ValueError("mean_seconds exceeds finite float range") from None
    if not math.isfinite(mean_seconds):
        raise ValueError("mean_seconds must be finite")

    lower = (wins + 0.5 * draws) / n
    upper = (wins + 0.5 * draws + timeouts) / n
    if n_seeds < 2:
        lower_lo = upper_hi = None
    else:
        rng = random.Random(BOOT_SEED)
        low_boot: list[float] = []
        high_boot: list[float] = []
        for _ in range(DRAWS):
            picked = rng.choices(range(n_seeds), k=n_seeds)
            low_boot.append(math.fsum(seed_low[i] for i in picked) / n_seeds)
            high_boot.append(math.fsum(seed_high[i] for i in picked) / n_seeds)
        lower_lo = _quantile(sorted(low_boot), 0.025)
        upper_hi = _quantile(sorted(high_boot), 0.975)

    return {
        "left": left,
        "right": right,
        "n": n,
        "seeds": n_seeds,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "timeouts": timeouts,
        "lower": lower,
        "upper": upper,
        "mean_seconds": mean_seconds,
        "lower_lo": lower_lo,
        "upper_hi": upper_hi,
    }
