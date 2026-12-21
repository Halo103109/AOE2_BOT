"""12-int observable vector encoder for three-way villager raid pursuit."""

from __future__ import annotations

UNITS = (448, 38, 4, 7)
FORTS = (109, 79, 82)
_FORT_CODE = {109: 1, 79: 2, 82: 3}


def _clamp(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else hi if val > hi else val


def encode(
    *,
    unit: int, fort: int, n: int, crew: int, reach: int,
    distance: int, worker_distance: int, worker_to_fort: int,
    army: int, workers: int,
) -> list[int]:
    """Encode a villager-raid pursuit observation into a 12-int vector."""
    for name, val in (
        ("unit", unit), ("fort", fort), ("n", n), ("crew", crew), ("reach", reach),
        ("distance", distance), ("worker_distance", worker_distance),
        ("worker_to_fort", worker_to_fort), ("army", army), ("workers", workers),
    ):
        if type(val) is not int:
            raise TypeError(f"{name} must be an int")

    if unit not in UNITS:
        raise ValueError("invalid unit")
    if fort not in _FORT_CODE:
        raise ValueError("invalid fort")
    if not 1 <= n <= 16:
        raise ValueError("n must be in 1..16")
    if crew not in (0, 1):
        raise ValueError("crew must be 0 or 1")
    if not 400 <= reach <= 1200:
        raise ValueError("reach must be in 400..1200")
    if not (0 <= distance <= 3000 and 0 <= worker_distance <= 3000 and 0 <= worker_to_fort <= 3000):
        raise ValueError("distances must be in 0..3000")
    if 2 * max(distance, worker_distance, worker_to_fort) > distance + worker_distance + worker_to_fort + 3:
        raise ValueError("distances violate triangle inequality")
    if not 0 <= army <= 8:
        raise ValueError("army must be in 0..8")
    if not 1 <= workers <= 8:
        raise ValueError("workers must be in 1..8")

    return [
        *(8 if unit == u else 0 for u in UNITS),
        _FORT_CODE[fort],
        min(n, 15),
        crew * 8,
        _clamp((distance - reach + 325) // 50, 0, 15),
        _clamp((worker_distance + 25) // 50, 0, 15),
        _clamp((worker_to_fort - reach + 325) // 50, 0, 15),
        army,
        workers,
    ]
