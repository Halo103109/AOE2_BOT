"""Offline simulator-only quota mentor proxies ('T' and 'H') for economy trials.

Pure Python 3.11+ standard-library helper. 'T' follows the argmax of the mixed
imitation soft target used to label C, and 'H' follows the archived static
'strategy-builder:ff-arabia-archer' quota table. Neither is the official game
AI or a full Immortal execution trace.
"""
from __future__ import annotations

from collections.abc import Iterable
import math
from pathlib import Path

from tools import net_eco_teacher
from training.economy import labels, policy

ARMS = ("T", "H")
ARCHER_SOURCE = "strategy-builder:ff-arabia-archer"
_REQUIRED_AGES = frozenset((1, 2))
Entry = tuple[int, int, tuple[int, int, int, int]]


def _validate(entries: object, label: str, *, unique_workers: bool = False) -> tuple[Entry, ...]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise ValueError(f"{label} must be a non-empty sequence of (age, workers, shares) triples")
    clean: list[Entry] = []
    seen_aw: set[tuple[int, int]] = set()
    for idx, item in enumerate(entries):
        if not isinstance(item, tuple) or len(item) != 3:
            raise ValueError(f"{label}[{idx}] must be a (age, workers, shares) triple")
        age, workers, shares = item
        if type(age) is not int or not 1 <= age <= 4:
            raise ValueError(f"{label}[{idx}].age must be an int in 1..4")
        if type(workers) is not int or workers < 1:
            raise ValueError(f"{label}[{idx}].workers must be a positive int")
        if (not isinstance(shares, tuple) or len(shares) != 4
                or any(type(v) is not int or v < 0 for v in shares) or sum(shares) != 100):
            raise ValueError(f"{label}[{idx}].shares must be four non-negative ints summing to 100")
        if unique_workers and (age, workers) in seen_aw:
            raise ValueError(f"{label} has duplicate (age, workers) entry {(age, workers)!r}")
        seen_aw.add((age, workers))
        clean.append((age, workers, shares))
    if not clean or not (_REQUIRED_AGES <= {age for age, _, _ in clean}):
        raise ValueError(f"{label} must include both Dark (1) and Feudal (2) age records")
    return tuple(sorted(clean))


def records(path: str | Path) -> tuple[list[Entry], list[Entry]]:
    """Load verified (history, archer) quota triples from archived worker-clone labels."""
    target = Path(path)
    if target.is_dir():
        target = target / "labels.json"
    history = labels.allocations(target)
    archer = sorted(
        (r["age"], r["workers"], tuple(r["shares"]))
        for r in net_eco_teacher.examples(target)
        if r.get("source") == ARCHER_SOURCE
    )
    return history, list(_validate(archer, "archer", unique_workers=True))


class Mentor(policy.Labor):
    """Offline quota-only mentor proxy ('T' mixed target, 'H' ff-arabia-archer template).

    Inherits ``policy.Labor.__call__`` unchanged (90 s period, phase transitions,
    and handoff to the base opening upon reaching Castle Age). Does not represent
    the official AI or full Immortal gameplay.
    """

    def __init__(self, governor, arm, history, archer):
        if type(arm) is not str or arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS!r}; official/Immortal proxies are not allowed")
        self.history = _validate(history, "history") if arm == "T" else (
            tuple(history) if history is not None else ()
        )
        self.archer = _validate(archer, "archer", unique_workers=True) if arm == "H" else (
            tuple(archer) if archer is not None else ()
        )
        super().__init__(governor, arm)

    def choose(self, phase, x):
        if type(phase) is not int or phase not in range(len(policy.MENU)):
            raise ValueError("phase must be an int in 0..4")
        if self.arm == "T":
            return max(range(5), key=labels.target(phase, x, self.history).__getitem__)
        if phase == 2:
            return 0
        raw_workers = x[5]
        if type(raw_workers) not in (int, float) or not math.isfinite(raw_workers):
            raise ValueError("x[5] must be a finite worker ratio")
        age = 1 if phase < 2 else 2
        workers = int(round(raw_workers * 40))
        _, shares = min(
            ((total, s) for a, total, s in self.archer if a == age),
            key=lambda item: (abs(item[0] - workers), item[0]),
        )
        menu = policy.MENU[phase]
        return min(
            range(len(menu)),
            key=lambda i: (sum(abs(a - b) for a, b in zip(menu[i], shares, strict=True)), i),
        )
