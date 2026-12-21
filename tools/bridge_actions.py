"""AB-Core 0.6.3: compile the five networks' action menus into auditable execution kinds.

Each model action maps to exactly one kind the native layer knows how to execute:
- ``defer``  keep, guard, none, delayed: issue nothing new, the current order stands
- ``site``   immediate: act at the decision site now
- ``home``   withdraw: return toward the home base
- ``point``  flank: move to a computed map point
- ``object`` attack_*: target one game object

``ACTIONS`` lists every action each model can output (its full menu, sized as in
experiments/teachers/ab-xs-networks-062.json), not only the labels that won a split.
Pure stdlib, no disk or network access.
"""
from __future__ import annotations

from tools.xs_inputs import LEGAL_GOALS

KINDS = ("defer", "site", "home", "point", "object")
ACTIONS = {
    "E03": ("delayed", "immediate", "none"),
    "E04": ("delayed", "immediate", "none"),
    "cavalry": ("attack_building", "attack_economy", "attack_infantry",
                "attack_second_worker", "attack_threat", "guard", "keep", "withdraw"),
    "siege": ("attack_building", "attack_cavalry", "attack_economy", "attack_infantry",
              "attack_production", "attack_threat", "guard", "keep", "withdraw"),
    "naval": ("attack_building", "attack_economy", "attack_ship", "attack_threat",
              "flank", "guard", "keep", "withdraw"),
}
_FIXED = {"keep": "defer", "guard": "defer", "none": "defer", "delayed": "defer",
          "immediate": "site", "withdraw": "home", "flank": "point"}


def classify(topic: str, action: str) -> str:
    """Kind of one model action; ValueError for any topic/action pair no model has."""
    if type(topic) is not str or type(action) is not str or action not in ACTIONS.get(topic, ()):
        raise ValueError(f"unknown action {action!r} for topic {topic!r}")
    return "object" if action.startswith("attack_") else _FIXED[action]


def plan(layout: dict) -> list[dict]:
    """Execution table for one tools.xs_bridge.describe layout, in the layout's action order.

    The layout must list every action of its topic exactly once, with action j on the
    legal-bit Goal LEGAL_GOALS + j; anything else is refused rather than repaired.
    """
    if type(layout) is not dict:
        raise TypeError(f"layout must be a dict, got {type(layout).__name__}")
    topic, actions = layout.get("topic"), layout.get("actions")
    if type(topic) is not str or topic not in ACTIONS:
        raise ValueError(f"unknown topic {topic!r}")
    if type(actions) is not list or not actions:
        raise ValueError("actions must be a non-empty list")
    rows, seen = [], set()
    for index, row in enumerate(actions):
        if type(row) is not dict:
            raise TypeError(f"action {index} must be a dict, got {type(row).__name__}")
        name, goal = row.get("name"), row.get("goal")
        if type(name) is not str or type(goal) is not int:
            raise TypeError(f"action {index} needs a str name and a plain int goal")
        if name in seen:
            raise ValueError(f"duplicate action {name!r}")
        if goal != LEGAL_GOALS + index:
            raise ValueError(f"action {index} {name!r} is on Goal {goal}, "
                             f"expected {LEGAL_GOALS + index}")
        seen.add(name)
        rows.append(dict(index=index, action=name, kind=classify(topic, name), mask=goal))
    missing = sorted(set(ACTIONS[topic]) - seen)
    if missing:
        raise ValueError(f"{topic} layout lacks actions {missing}")
    return rows
