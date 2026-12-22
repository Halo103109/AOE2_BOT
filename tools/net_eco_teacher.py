"""Convert archived worker-clone labels to F/W/G/S percentage targets.

Read only the local quota export described in docs/worker-clone.md.
A static Builder schedule is weak supervision, not an execution trace.
"""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path

GOODS = ("food", "wood", "gold", "stone")


def _plain_int(value: object, label: str, *, low: int = 0, high: int | None = None) -> int:
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError(f"{label} must be an int in [{low}, {high if high is not None else 'inf'}]")
    return value


def _nonempty_str(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def to_shares(counts: Sequence[int]) -> list[int]:
    """Convert four head counts ``[food, wood, gold, stone]`` to integer shares summing to 100.

    Uses exact-integer largest-remainder (Hamilton) apportionment; remainder ties
    break deterministically by ``(food, wood, gold, stone)`` order.
    """
    if isinstance(counts, (str, bytes)) or not isinstance(counts, Sequence) or len(counts) != 4:
        raise ValueError("counts must be a 4-element sequence in [food, wood, gold, stone] order")
    clean = [_plain_int(value, f"counts[{i}]", low=0) for i, value in enumerate(counts)]
    total = sum(clean)
    if total < 1:
        raise ValueError("counts must sum to at least 1 worker")
    parts = [divmod(value * 100, total) for value in clean]
    shares = [quotient for quotient, _ in parts]
    rem = 100 - sum(shares)
    for idx in sorted(range(4), key=lambda i: (-parts[i][1], i))[:rem]:
        shares[idx] += 1
    return shares


def _record(
    source: str, age: int, workers: int, counts: list[int]
) -> tuple[tuple[str, int, int, tuple[int, ...]], dict[str, object]]:
    _nonempty_str(source, "source")
    _plain_int(age, "age", low=1, high=4)
    _plain_int(workers, "workers", low=1)
    if len(counts) != 4 or any(type(c) is not int or c < 0 for c in counts) or sum(counts) != workers:
        raise ValueError("counts must be four non-negative ints summing to workers")
    row: dict[str, object] = {
        "source": source,
        "age": age,
        "workers": workers,
        "shares": to_shares(counts),
    }
    return (source, age, workers, tuple(counts)), row


def _ordered(
    items: list[tuple[tuple[str, int, int, tuple[int, ...]], dict[str, object]]],
) -> list[dict[str, object]]:
    if not items:
        raise ValueError("archive contains no fixed quota records")
    items.sort(key=lambda pair: pair[0])
    return [row for _, row in items]


def _from_labels(payload: dict[str, object]) -> list[dict[str, object]]:
    if not ({"goods", "rows"} <= set(payload) <= {"goods", "source", "rows"}):
        raise ValueError("unexpected worker-clone labels.json keys")
    if payload["goods"] != list(GOODS):
        raise ValueError(f"labels.json goods must be {list(GOODS)!r}")
    if "source" in payload:
        _nonempty_str(payload["source"], "source")
    rows = payload["rows"]
    if type(rows) is not list or not rows:
        raise ValueError("labels.json rows must be a non-empty list")

    seen: set[tuple[str, int, int]] = set()
    items: list[tuple[tuple[str, int, int, tuple[int, ...]], dict[str, object]]] = []
    for idx, row in enumerate(rows):
        if type(row) is not dict or set(row) != {"state", "counts"}:
            raise ValueError(f"rows[{idx}] must have exact keys 'state' and 'counts'")
        state = row["state"]
        if type(state) is not dict or set(state) != {"age", "villagers", "plan"}:
            raise ValueError(f"rows[{idx}].state must have exact keys 'age', 'villagers', 'plan'")
        age = _plain_int(state["age"], f"rows[{idx}].state.age", low=1, high=4)
        workers = _plain_int(state["villagers"], f"rows[{idx}].state.villagers", low=1)
        plan = _nonempty_str(state["plan"], f"rows[{idx}].state.plan")
        counts = row["counts"]
        if type(counts) is not list or len(counts) != 4:
            raise ValueError(f"rows[{idx}].counts must be a 4-element list")
        clean = [_plain_int(c, f"rows[{idx}].counts[{i}]", low=0) for i, c in enumerate(counts)]
        if sum(clean) != workers:
            raise ValueError(f"rows[{idx}].counts do not sum to villagers")
        key = (plan, age, workers)
        if key in seen:
            raise ValueError(f"duplicate (plan, age, villagers) entry: {key!r}")
        seen.add(key)
        items.append(_record(f"strategy-builder:{plan}", age, workers, clean))
    return _ordered(items)


def examples(path: str | Path) -> list[dict[str, object]]:
    """Read a labels.json file or its run directory."""
    target = Path(path)
    if target.is_dir():
        target = target / "labels.json"
    payload = json.loads(target.read_bytes())
    if type(payload) is not dict:
        raise ValueError("expected archived worker-clone labels")
    return _from_labels(payload)
