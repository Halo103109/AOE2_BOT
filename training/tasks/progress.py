"""Seat-visible progress of a task's confirmed action.

Pure Python standard library ONLY. T0 (``TaskStateMachine``) owns the stall timer and only
restarts it when the reported metric grows, so the metric must grow only on observed effects:
the squad got closer to its order's destination than ever before, its visible target lost
hit points while being attacked, or a leased production queue shed finished heads.
Elapsed ticks, repeated CONTINUE decisions and back-and-forth motion never count.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from tools.task_model import (
    ActionStatus,
    LeaseKind,
    SeatObservation,
    TaskInstance,
    TaskState,
)
from .schema import is_finite_number, is_int, require, strict_restore

MIN_CLOSING_TILES = 0.1
DAMAGE_PER_UNIT = 10.0
PROGRESS_UNKNOWN_FIELD = "task_progress"


@dataclass(slots=True)
class TaskProgressTracker:
    """Best-so-far baseline of one action plus a cumulative, never-decreasing effect metric."""
    action_id: str | None = None
    best_remaining: float | None = None
    min_target_hp: float | None = None
    queue: tuple[str, ...] | None = None
    metric: float = 0.0
    last_effect_tick: int | None = None
    measurable: bool = False

    def __post_init__(self) -> None:
        require(self.action_id is None or (isinstance(self.action_id, str) and bool(self.action_id)),
                "invalid progress action_id")
        for name in ("best_remaining", "min_target_hp"):
            val = getattr(self, name)
            require(val is None or (is_finite_number(val) and val >= 0.0), f"invalid progress {name}")
        require(is_finite_number(self.metric) and self.metric >= 0.0, "invalid progress metric")
        require(self.last_effect_tick is None or (is_int(self.last_effect_tick) and self.last_effect_tick >= 0),
                "invalid progress last_effect_tick")
        require((self.last_effect_tick is None) == (self.metric == 0.0),
                "progress metric and last_effect_tick disagree")
        require(isinstance(self.measurable, bool), "progress measurable must be bool")

    def observe(self, task: TaskInstance, observation: SeatObservation) -> None:
        """Fold in one seat-visible observation; only a confirmed, executing action can progress."""
        action = task.current_action
        if action is None:
            self.measurable = False
            return
        if action.action_id != self.action_id:
            self.action_id = action.action_id
            self.best_remaining = None
            self.min_target_hp = None
            self.queue = None

        remaining, target_hp, queue = _measure(task, observation)
        self.measurable = remaining is not None or target_hp is not None
        confirmed = task.state == TaskState.EXECUTING and action.status == ActionStatus.CONFIRMED
        gain = 0.0
        if remaining is not None:
            if self.best_remaining is None:
                self.best_remaining = remaining
            elif confirmed and self.best_remaining - remaining >= MIN_CLOSING_TILES:
                gain += self.best_remaining - remaining
                self.best_remaining = remaining
        if target_hp is not None:
            if self.min_target_hp is None:
                self.min_target_hp = target_hp
            elif confirmed and target_hp < self.min_target_hp:
                gain += (self.min_target_hp - target_hp) / DAMAGE_PER_UNIT
                self.min_target_hp = target_hp
        if queue is not None:
            if confirmed and self.queue is not None:
                shed = len(self.queue) - len(queue)
                if shed > 0 and self.queue[shed:] == queue:
                    gain += float(shed)
            self.queue = queue
        gain = round(gain, 6)
        if gain > 0.0:
            self.metric = round(self.metric + gain, 6)
            self.last_effect_tick = observation.tick

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "best_remaining": self.best_remaining,
            "min_target_hp": self.min_target_hp,
            "queue": list(self.queue) if self.queue is not None else None,
            "metric": self.metric,
            "last_effect_tick": self.last_effect_tick,
            "measurable": self.measurable,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskProgressTracker:
        return strict_restore("TaskProgressTracker", data, lambda d: cls(
            action_id=d["action_id"],
            best_remaining=d["best_remaining"],
            min_target_hp=d["min_target_hp"],
            queue=tuple(d["queue"]) if d["queue"] is not None else None,
            metric=d["metric"],
            last_effect_tick=d["last_effect_tick"],
            measurable=d["measurable"],
        ))


def _measure(
    task: TaskInstance,
    observation: SeatObservation,
) -> tuple[float | None, float | None, tuple[str, ...] | None]:
    """``(mean remaining distance, attacked target hp, producer queue)``; ``None`` = not visible."""
    assert task.current_action is not None
    if task.lease_kind == LeaseKind.QUEUE:
        producer = observation.own_unit(task.unit_ids[0])
        return None, None, producer.queue if producer is not None else None

    distances: list[float] = []
    hit_points: dict[int, float] = {}
    for order in task.current_action.orders:
        unit = observation.own_unit(order.unit_id)
        if unit is None:
            return None, None, None
        if order.verb == "attack":
            target = observation.visible_contact(order.target_id)
            if target is None:
                return None, None, None
            destination = target.pos
            if target.hp is not None and unit.order_verb == "attack" and unit.order_target == order.target_id:
                hit_points[order.target_id] = max(0.0, target.hp)
        elif order.point is not None:
            destination = order.point
        else:
            # guard/idle: holding still is the plan, so there is no visible notion of progress
            return None, None, None
        distances.append(math.hypot(unit.pos[0] - destination[0], unit.pos[1] - destination[1]))
    remaining = round(sum(distances) / len(distances), 6)
    return remaining, (round(sum(hit_points.values()), 6) if len(hit_points) == 1 else None), None
