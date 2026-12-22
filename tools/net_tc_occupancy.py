"""Observable Town Center occupancy breakdown for a single unexpanded seat.

Classifies consecutive sampled intervals by directly observable queue, food,
housing room, and villager-goal state. Assumes a 50-food, 1-room villager cost
for this experiment only, not as a universal rule. Pure descriptive statistics;
does not attribute causes.
"""

from __future__ import annotations

import math

VILLAGER_FOOD, VILLAGER_ROOM = 50, 1
BUCKETS = (
    "absent", "villager", "research", "idle_at_goal",
    "idle_both", "idle_food", "idle_room", "idle_other",
)
REQUIRED = ("seconds", "queue", "food", "room", "villagers", "goal", "present")


def _parse(sample: object, idx: int) -> tuple[float, str]:
    if not isinstance(sample, dict) or any(key not in sample for key in REQUIRED):
        raise ValueError(f"samples[{idx}] must be a dict with all required fields")
    raw_seconds = sample["seconds"]
    try:
        seconds = float(raw_seconds) if type(raw_seconds) in (int, float) else -1.0
    except OverflowError as exc:
        raise ValueError(f"samples[{idx}].seconds must be finite") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"samples[{idx}].seconds must be a positive finite number")
    present, queue = sample["present"], sample["queue"]
    if type(present) is not bool:
        raise ValueError(f"samples[{idx}].present must be a bool")
    if not isinstance(queue, list) or any(type(x) is not str or not x.strip() for x in queue):
        raise ValueError(f"samples[{idx}].queue must be a list of non-empty strings")
    if not present and queue:
        raise ValueError(f"samples[{idx}] has non-empty queue while town center is absent")
    for key in ("food", "room", "villagers", "goal"):
        val = sample[key]
        if type(val) is not int or (key != "room" and val < 0):
            raise ValueError(f"samples[{idx}].{key} must be a valid int")
    if not present:
        return seconds, "absent"
    if queue:
        return seconds, "villager" if queue[0] == "villager" else "research"
    if sample["villagers"] >= sample["goal"]:
        return seconds, "idle_at_goal"
    low_food, low_room = sample["food"] < VILLAGER_FOOD, sample["room"] < VILLAGER_ROOM
    if low_room and low_food:
        return seconds, "idle_both"
    if low_food:
        return seconds, "idle_food"
    return seconds, "idle_room" if low_room else "idle_other"


def summarize(samples: list[dict]) -> dict[str, float]:
    """Summarize observable Town Center occupancy seconds across sampled windows."""
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples must be a non-empty list of dicts")
    buckets: dict[str, list[float]] = {name: [] for name in BUCKETS}
    all_seconds: list[float] = []
    for idx, sample in enumerate(samples):
        seconds, bucket = _parse(sample, idx)
        buckets[bucket].append(seconds)
        all_seconds.append(seconds)
    return {**{name: math.fsum(buckets[name]) for name in BUCKETS}, "total": math.fsum(all_seconds)}
