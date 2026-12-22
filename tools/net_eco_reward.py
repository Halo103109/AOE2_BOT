"""Fixed, interpretable auxiliary reward for simulated fixed-horizon economy runs.

Pure Python 3.11+ standard-library helper, in-memory only. All required inputs
are start-to-horizon summary statistics from the same fixed simulation duration.
Explicitly an auxiliary training signal: it does not model win rates, encode
match win/loss outcomes, or award extra points for unspent stockpiles.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

FIELDS = (
    "villagers",
    "military",
    "delivered",
    "age",
    "idle_tc_s",
    "blocked_s",
    "lost_villagers",
)
MILITARY_CAP = 12.0
WEIGHTS = {
    "villagers": 50.0,
    "military": 55.0,
    "delivered": 0.03,
    "age": 300.0,
    "idle_tc_s": -0.7,
    "blocked_s": -0.5,
    "lost_villagers": -25.0,
}


def _non_negative(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite non-negative int or float")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return 0.0 if number == 0.0 else number


def _age(value: object) -> float:
    number = _non_negative(value, "age")
    if not number.is_integer() or not 1.0 <= number <= 4.0:
        raise ValueError("age must be an integer in 1..4")
    return number


def _term(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} reward exceeds finite float range")
    return 0.0 if value == 0.0 else value


def components(metrics: Mapping[str, object]) -> dict[str, float]:
    """Return the fixed per-metric reward breakdown for a fixed-horizon run.

    Extra keys in ``metrics`` are ignored, inputs are not mutated, and missing,
    negative, non-finite, out-of-range, or overflowing values raise
    ``ValueError``.
    """
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be a mapping")
    missing = [field for field in FIELDS if field not in metrics]
    if missing:
        raise ValueError(f"metrics missing required fields: {', '.join(missing)}")

    villagers = _non_negative(metrics["villagers"], "villagers")
    military = _non_negative(metrics["military"], "military")
    delivered = _non_negative(metrics["delivered"], "delivered")
    age = _age(metrics["age"])
    idle_tc_s = _non_negative(metrics["idle_tc_s"], "idle_tc_s")
    blocked_s = _non_negative(metrics["blocked_s"], "blocked_s")
    lost_villagers = _non_negative(metrics["lost_villagers"], "lost_villagers")

    parts = {
        "villagers": _term(WEIGHTS["villagers"] * villagers, "villagers"),
        "military": _term(WEIGHTS["military"] * min(military, MILITARY_CAP), "military"),
        "delivered": _term(WEIGHTS["delivered"] * delivered, "delivered"),
        "age": _term(WEIGHTS["age"] * (age - 1.0), "age"),
        "idle_tc_s": _term(WEIGHTS["idle_tc_s"] * idle_tc_s, "idle_tc_s"),
        "blocked_s": _term(WEIGHTS["blocked_s"] * blocked_s, "blocked_s"),
        "lost_villagers": _term(
            WEIGHTS["lost_villagers"] * lost_villagers, "lost_villagers"
        ),
    }
    if not math.isfinite(sum(parts.values())):
        raise ValueError("reward total exceeds finite float range")
    return parts


def score(metrics: Mapping[str, object]) -> float:
    """Return the auxiliary training reward, equal to the sum of ``components``."""
    total = sum(components(metrics).values())
    return 0.0 if total == 0.0 else total
