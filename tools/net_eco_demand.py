"""Independent land-military target meter for paired economy replay checks.

Measures observable roster, production queues, and accepted train orders
against the current age strategy's configured land-unit target. This records
adherence to that configured target only and does not claim the target reflects
true strategic demand. Python 3.11+ standard library only; no CLI.
"""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
import math


def _seconds(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError("seconds must be a positive finite int or float")
    try:
        dt = float(value)
    except OverflowError as exc:
        raise ValueError("seconds must be finite") from exc
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("seconds must be a positive finite number")
    return dt


def _names(unit_names: Iterable[str]) -> frozenset[str]:
    if isinstance(unit_names, (str, bytes)) or not isinstance(unit_names, Iterable):
        raise ValueError("unit_names must be an iterable of unit name strings")
    names = frozenset(unit_names)
    if any(type(name) is not str or not name for name in names):
        raise ValueError("unit_names entries must be non-empty strings")
    return names


class Demand:
    """Streaming recorder for one seat's configured land-military target."""

    def __init__(self) -> None:
        self._owner: object | None = None
        self._observed_s = self._target_s = self._met_s = self._unmet_idle_s = 0.0
        self._train_attempts = self._train_accepted = self._train_rejected = 0

    def sample(self, view: object, target: int, unit_names: Iterable[str],
               orders: Iterable[object], receipts: Iterable[tuple[object, object, object]],
               seconds: int | float = 3) -> None:
        """Record one control interval from public view, orders, and receipts."""
        if type(target) is not int or target < 0:
            raise ValueError("target must be a non-negative int")
        dt, names, owner = _seconds(seconds), _names(unit_names), view.owner
        if self._owner is None:
            self._owner = owner
        elif owner != self._owner:
            raise ValueError("Demand tracks a single seat per instance")

        live = sum(1 for u in view.own if u.finished and u.kind in names)
        queued = sum(1 for u in view.own if u.finished for item in u.queue if item in names)
        own_receipts: dict[object, deque[object]] = defaultdict(deque)
        for rec_owner, actor, reason in receipts:
            if rec_owner == owner:
                own_receipts[actor].append(reason)

        attempts = accepted = rejected = 0
        for order in orders:
            bucket = own_receipts.get(order.actor)
            has_receipt = bool(bucket)
            reason = bucket.popleft() if has_receipt else None
            if order.verb == "train" and order.item in names:
                attempts += 1
                if has_receipt:
                    accepted += int(not reason)
                    rejected += int(bool(reason))

        self._observed_s += dt
        self._train_attempts += attempts
        self._train_accepted += accepted
        self._train_rejected += rejected
        if target > 0:
            self._target_s += dt
            in_queue = queued + accepted
            if live + in_queue >= target:
                self._met_s += dt
            elif in_queue == 0:
                self._unmet_idle_s += dt

    def report(self) -> dict[str, float | int]:
        """Return a fresh dict of float/int durations and order counts."""
        return {
            "observed_s": self._observed_s, "target_s": self._target_s,
            "met_s": self._met_s, "unmet_idle_s": self._unmet_idle_s,
            "train_attempts": self._train_attempts,
            "train_accepted": self._train_accepted, "train_rejected": self._train_rejected,
        }
