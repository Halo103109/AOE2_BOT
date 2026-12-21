"""Pick one fixed-input XS probe per model output from held-out observations.

``layout`` is ``tools.xs_bridge.describe`` for one topic; ``rows`` are that topic's final
held-out observations and ``choices`` the controller's own zero-based model decisions, one
per row (never demonstration labels). Only ``topic``, ``x`` and ``legal`` of a row are read.
Rows are checked like ``tools.xs_inputs.Encoder.encode``: every raw input present, every
``x`` value a plain int in +-2**24, ``legal`` distinct non-empty str, unknown actions allowed
(they get no mask slot). A choice must be a legal model action; -1 (abstain) is accepted
only when no model action is legal and is never a probe. Pure stdlib, no disk or network.
"""
from __future__ import annotations

from collections.abc import Iterable

from tools import xs_inputs

ABSTAIN = -1


def _row(layout, names, actions, row, choice, where):
    if type(row) is not dict:
        raise TypeError(f"{where} must be a dict")
    for key in ("topic", "x", "legal"):
        if key not in row:
            raise ValueError(f"{where} lacks {key!r}")
    if row["topic"] != layout["topic"]:
        raise ValueError(f"{where} topic {row['topic']!r} is not {layout['topic']!r}")
    x, legal = row["x"], row["legal"]
    if type(x) is not dict:
        raise TypeError(f"{where} x must be a dict")
    for key, value in x.items():
        if type(key) is not str or not key or key.startswith((xs_inputs.LEGAL, xs_inputs.MISSING)):
            raise ValueError(f"{where} x key {key!r} must be a raw name without can_/missing_")
        xs_inputs._value(value, f"{where} x[{key!r}]")
    absent = [n for n in names if n not in x]
    if absent:
        raise ValueError(f"{where} lacks raw inputs {absent}; missing data is never zero")
    if type(legal) is not list or any(type(a) is not str or not a for a in legal):
        raise TypeError(f"{where} legal must be a list of non-empty str")
    if len(set(legal)) != len(legal):
        raise ValueError(f"{where} legal repeats an action")
    masks = [int(a in legal) for a in actions]
    if type(choice) is not int:
        raise TypeError(f"{where} choice must be a plain int")
    if choice == ABSTAIN and not any(masks):
        return None
    if not 0 <= choice < len(actions) or not masks[choice]:
        raise ValueError(f"{where} choice {choice} is not a legal model action")
    return dict(action=choice, raw=[x[n] for n in names], masks=masks)


def select(layout: dict, rows: Iterable[dict], choices: Iterable[int]) -> list[dict]:
    """Per chosen output keep the row with the most legal model actions; ties keep the first."""
    names = [r["name"] for r in layout["raw_inputs"]]
    actions = [a["name"] for a in layout["actions"]]
    if len(set(names)) != len(names) or len(set(actions)) != len(actions):
        raise ValueError("layout repeats a raw input or action")
    best = {}
    for i, (row, choice) in enumerate(zip(rows, choices, strict=True)):
        probe = _row(layout, names, actions, row, choice, f"row {i}")
        if probe is None:
            continue
        kept = best.get(probe["action"])
        if kept is None or sum(probe["masks"]) > sum(kept["masks"]):
            best[probe["action"]] = dict(index=i, **probe)
    return [best[a] for a in sorted(best)]
