"""Repeat-seed label stability design and summary for Feudal range drills."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import math
import numbers
import statistics

from tools import net_drill

SPLIT = "train"
PARTS = (0, 1)
EXTRA_SEEDS = 4
RUNS = 1 + EXTRA_SEEDS
SEED_BASE = 670_000_000
GROUPS = ("all", "pure", "spear", "scout", "noisy", "clean")


def _sequence(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(f"{name} must be an ordered sequence")
    return value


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


def _mean(values: Sequence[float]) -> float:
    n = len(values)
    try:
        avg = math.fsum(values) / n
    except OverflowError:
        avg = math.fsum(v / n for v in values)
    if not math.isfinite(avg):
        raise ValueError("mean exceeds finite float range")
    return 0.0 if avg == 0.0 else avg


def design() -> list[dict[str, object]]:
    """Return 128 train (part=0,1) repeat-seed cases with verified unique seeds."""
    batches = net_drill.design()
    expected_partitions = sum(net_drill.SPLITS.values())
    if len(batches) != expected_partitions:
        raise ValueError(
            f"expected {expected_partitions} registered partitions, got {len(batches)}"
        )

    registered_seeds: set[int] = set()
    for batch in batches.values():
        for entry in batch:
            registered_seeds.add(entry["seed"])

    entries: list[dict[str, object]] = []
    seen_new: set[int] = set()
    seen_all: set[int] = set()

    for part in PARTS:
        batch = batches[SPLIT, part]
        if len(batch) != net_drill.BATCH:
            raise ValueError(
                f"expected {net_drill.BATCH} cases in ({SPLIT!r}, {part}), got {len(batch)}"
            )
        for index, raw_case in enumerate(batch):
            case = copy.deepcopy(raw_case)
            orig_seed = case["seed"]
            extra = [
                SEED_BASE + (part * net_drill.BATCH + index) * EXTRA_SEEDS + j
                for j in range(EXTRA_SEEDS)
            ]
            for seed in extra:
                if seed in registered_seeds:
                    raise ValueError(
                        f"new seed {seed} collides with registered drill seeds"
                    )
                if seed in seen_new:
                    raise ValueError(f"duplicate new seed {seed}")
                seen_new.add(seed)
            seeds = [orig_seed, *extra]
            for seed in seeds:
                if seed in seen_all:
                    raise ValueError(f"duplicate seed {seed} in repeat design")
                seen_all.add(seed)
            entries.append(
                {
                    "part": part,
                    "index": index,
                    "case": case,
                    "seeds": seeds,
                }
            )
    return entries


def _group_summary(
    rows: Sequence[tuple[float, float, float, bool, bool, bool]],
) -> dict[str, int | float]:
    n = len(rows)
    if n == 0:
        raise ValueError("group must be non-empty")
    return {
        "n": n,
        "mean": _mean([r[0] for r in rows]),
        "within_sd": _mean([r[1] for r in rows]),
        "changed": sum(1 for r in rows if r[3]),
        "crosses": sum(1 for r in rows if r[4]),
        "ties": sum(1 for r in rows if r[5]),
        "mae": _mean([r[2] for r in rows]),
    }


def summarize(margins: object) -> dict[str, dict[str, int | float]]:
    """Summarize paired margin stability across the 128 repeat-seed train rosters."""
    entries = design()
    seq = _sequence(margins, "margins")
    if len(seq) != len(entries):
        raise ValueError(f"margins must have length {len(entries)}, got {len(seq)}")

    stats: list[tuple[float, float, float, bool, bool, bool]] = []
    for i, raw_row in enumerate(seq):
        row_seq = _sequence(raw_row, f"margins[{i}]")
        if len(row_seq) != RUNS:
            raise ValueError(
                f"margins[{i}] must have length {RUNS}, got {len(row_seq)}"
            )
        vals = [_finite_real(row_seq[j], f"margins[{i}][{j}]") for j in range(RUNS)]
        orig = vals[0]
        repeat_mean = _mean(vals[1:])
        row_mean = _mean(vals)
        sd = statistics.stdev(vals)
        if not math.isfinite(sd):
            raise ValueError(
                f"margins[{i}] standard deviation exceeds finite float range"
            )
        if sd == 0.0:
            sd = 0.0
        diff = abs(orig - repeat_mean)
        if not math.isfinite(diff):
            raise ValueError(f"margins[{i}] absolute error exceeds finite float range")
        if diff == 0.0:
            diff = 0.0
        changed = (orig > 0.0 and repeat_mean < 0.0) or (
            orig < 0.0 and repeat_mean > 0.0
        )
        crosses = any(v > 0.0 for v in vals) and any(v < 0.0 for v in vals)
        tie = orig == 0.0 or repeat_mean == 0.0
        stats.append((row_mean, sd, diff, changed, crosses, tie))

    buckets: dict[str, list[tuple[float, float, float, bool, bool, bool]]] = {
        name: [] for name in GROUPS
    }
    for entry, row_stat in zip(entries, stats, strict=True):
        case = entry["case"]
        known = case["known"]
        buckets["all"].append(row_stat)
        if known[2] == 0 and known[3] == 0:
            buckets["pure"].append(row_stat)
        if known[2] > 0:
            buckets["spear"].append(row_stat)
        if known[3] > 0:
            buckets["scout"].append(row_stat)
        if case["noisy"]:
            buckets["noisy"].append(row_stat)
        else:
            buckets["clean"].append(row_stat)

    return {name: _group_summary(buckets[name]) for name in GROUPS}
