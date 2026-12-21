"""Multi-seed retreat counterfactual label summary for combat danger estimation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
import numbers
import statistics

SEEDS = 3
EXPECTED_SAMPLES = 6
DIRECTION_THRESHOLD = 0.03

_ROW_KEYS = ("seed", "reverse", "stay", "leave")
_BRANCH_KEYS = ("loss", "dealt")


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float range") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return 0.0 if num == 0.0 else num


def _positive_finite_real(value: object, name: str) -> float:
    num = _finite_real(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be positive")
    return num


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _exact_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool")
    return value


def _branch(
    raw: object,
    name: str,
    cost_raw: numbers.Real,
    cost_val: float,
) -> tuple[float, float]:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{name} must be a mapping")
    missing = [key for key in _BRANCH_KEYS if key not in raw]
    if missing:
        raise ValueError(f"{name} missing required fields: {', '.join(missing)}")

    raw_loss = raw["loss"]
    loss = _finite_real(raw_loss, f"{name}.loss")
    if loss < 0.0:
        raise ValueError(f"{name}.loss must be non-negative")
    if raw_loss > cost_raw or loss > cost_val:
        raise ValueError(f"{name}.loss must not exceed cost")

    dealt = _finite_real(raw["dealt"], f"{name}.dealt")
    if dealt < 0.0:
        raise ValueError(f"{name}.dealt must be non-negative")
    return loss, dealt


def _ratio(terms: tuple[float, ...], cost: float) -> float:
    try:
        total = math.fsum(terms)
    except OverflowError:
        total = None
    if total is not None:
        val = total / cost
        if math.isfinite(val):
            return 0.0 if val == 0.0 else val

    scaled = [term / cost for term in terms]
    if not all(math.isfinite(part) for part in scaled):
        raise ValueError("normalized value exceeds finite float range")
    try:
        val = math.fsum(scaled)
    except OverflowError as exc:
        raise ValueError("normalized value exceeds finite float range") from exc
    if not math.isfinite(val):
        raise ValueError("normalized value exceeds finite float range")
    return 0.0 if val == 0.0 else val


def _mean(values: Sequence[float]) -> float:
    n = len(values)
    try:
        avg = math.fsum(values) / n
    except OverflowError:
        avg = math.fsum(v / n for v in values)
    if not math.isfinite(avg):
        raise ValueError("mean exceeds finite float range")
    return 0.0 if avg == 0.0 else avg


def _stdev(values: Sequence[float]) -> float:
    try:
        sd = statistics.stdev(values)
    except OverflowError as exc:
        raise ValueError("standard deviation exceeds finite float range") from exc
    if not math.isfinite(sd):
        raise ValueError("standard deviation exceeds finite float range")
    return 0.0 if sd == 0.0 else sd


def summarize(
    samples: Iterable[Mapping[str, object]],
    cost: numbers.Real,
) -> dict[str, float | bool | int]:
    """Summarize 3-seed x 2-direction retreat counterfactual samples normalized by cost."""
    cost_val = _positive_finite_real(cost, "cost")
    if (
        isinstance(samples, (str, bytes, bytearray, memoryview, Mapping))
        or not isinstance(samples, Iterable)
    ):
        raise TypeError("samples must be an iterable of sample dicts")

    by_seed: dict[int, dict[bool, tuple[float, float, float]]] = {}
    row_count = 0
    for idx, row in enumerate(samples):
        row_count += 1
        if not isinstance(row, Mapping):
            raise TypeError(f"samples[{idx}] must be a mapping")
        missing = [key for key in _ROW_KEYS if key not in row]
        if missing:
            raise ValueError(
                f"samples[{idx}] missing required fields: {', '.join(missing)}"
            )

        seed = _positive_int(row["seed"], f"samples[{idx}].seed")
        reverse = _exact_bool(row["reverse"], f"samples[{idx}].reverse")
        dirs = by_seed.setdefault(seed, {})
        if reverse in dirs:
            raise ValueError(
                f"duplicate sample for seed={seed}, reverse={reverse}"
            )

        stay_loss, stay_dealt = _branch(
            row["stay"], f"samples[{idx}].stay", cost, cost_val
        )
        leave_loss, leave_dealt = _branch(
            row["leave"], f"samples[{idx}].leave", cost, cost_val
        )

        delta = _ratio((stay_loss, -leave_loss, leave_dealt, -stay_dealt), cost_val)
        loss_saved = _ratio((stay_loss, -leave_loss), cost_val)
        damage_forgone = _ratio((stay_dealt, -leave_dealt), cost_val)
        dirs[reverse] = (delta, loss_saved, damage_forgone)

    for seed, dirs in by_seed.items():
        if len(dirs) != 2:
            missing_dir = not next(iter(dirs))
            raise ValueError(
                f"unpaired direction for seed={seed}: missing reverse={missing_dir}"
            )

    if len(by_seed) != SEEDS:
        raise ValueError(
            f"expected {SEEDS} seeds ({EXPECTED_SAMPLES} samples), "
            f"got {len(by_seed)} seeds ({row_count} samples)"
        )

    seed_deltas: list[float] = []
    seed_loss_saved: list[float] = []
    seed_damage_forgone: list[float] = []
    for seed in sorted(by_seed):
        fwd = by_seed[seed][False]
        rev = by_seed[seed][True]
        seed_deltas.append(_mean((fwd[0], rev[0])))
        seed_loss_saved.append(_mean((fwd[1], rev[1])))
        seed_damage_forgone.append(_mean((fwd[2], rev[2])))

    if all(v > DIRECTION_THRESHOLD for v in seed_deltas):
        direction = 1
    elif all(v < -DIRECTION_THRESHOLD for v in seed_deltas):
        direction = -1
    else:
        direction = 0

    stable = all(v > 0.0 for v in seed_deltas) or all(v < 0.0 for v in seed_deltas)

    return {
        "mean": _mean(seed_deltas),
        "sd": _stdev(seed_deltas),
        "minimum": min(seed_deltas),
        "maximum": max(seed_deltas),
        "loss_saved": _mean(seed_loss_saved),
        "damage_forgone": _mean(seed_damage_forgone),
        "stable": stable,
        "direction": direction,
    }
