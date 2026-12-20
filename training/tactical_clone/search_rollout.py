"""Reusable multi-step knight rollout on synthetic layouts, isolated from policies.

Reuses battle.setup/advance/outcome, tactics actors/orders, and frozen_policy
observations without mutating the caller's plan or leaking hidden state.
"""
from __future__ import annotations

from .archive import encoded, stamp
from .battle import Layout, advance, outcome, setup
from .frozen_policy import ACTIONS, view_features
from .tactics import actors

GUARDS = ("none", "light", "heavy")
FORTS = ("none", "empty", "crew")
_COORDS = ("pos", "point", "aim", "destination")
_REFS = ("actor", "target", "source")


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _runtime_plan(plan, horizon_s):
    if not isinstance(plan, dict) or not {"map", "timing", "roles", "features", "actions"} <= set(plan):
        raise ValueError("plan must be a dict with map, timing, roles, features and actions")
    if tuple(plan["actions"]) != ACTIONS:
        raise ValueError("unexpected action order in plan")
    timing = plan["timing"]
    if not isinstance(timing, dict):
        raise ValueError("plan timing must be a dict")
    step = _positive_int(timing.get("decision_s"), "decision_s")
    _positive_int(timing.get("hz"), "hz")
    horizon = _positive_int(timing.get("horizon_s") if horizon_s is None else horizon_s, "horizon_s")
    if horizon % step:
        raise ValueError("horizon_s must be a positive integer multiple of decision_s")
    return dict(plan, timing=dict(timing, horizon_s=horizon))


def _check_args(layout, riders, condition, reverse, choose):
    if not isinstance(layout, Layout):
        raise ValueError("layout must be a battle.Layout")
    _positive_int(riders, "riders")
    if (not isinstance(condition, (tuple, list)) or len(condition) != 2
            or condition[0] not in GUARDS or condition[1] not in FORTS):
        raise ValueError("condition must be a (guards, fort) pair")
    if type(reverse) is not bool:
        raise ValueError("reverse must be a bool")
    if not callable(choose):
        raise ValueError("choose must be callable")
    return tuple(condition)


def _event_summary(w, pair, width, reverse):
    """Deterministic, JSON-safe, mirror-invariant summary of world events."""
    refs = {e["actor"]: i for i, e in enumerate(
        (e for e in w.events if e["event"] == "spawn"), 1)}

    def norm(k, v):
        if k == "owner":
            return 0 if v == pair.player else 1
        if k == "winners":
            return sorted(0 if seat == pair.player else 1 for seat in v)
        if k in _REFS:
            return refs.get(v, v)
        if k in _COORDS and v is not None:
            return [width - v[0] if reverse else v[0], v[1]]
        return v

    # World.issue sorts receipts by seat id, which swaps under mirror reversal.
    ordered, batch = [], []
    for event in w.events:
        item = {k: norm(k, v) for k, v in event.items()}
        if item["event"] in ("accepted", "rejected"):
            batch.append(item)
            continue
        if batch:
            ordered.extend(sorted(batch, key=encoded))
            batch.clear()
        ordered.append(item)
    if batch:
        ordered.extend(sorted(batch, key=encoded))
    return dict(
        total=len(w.events),
        counts={k: int(w.counts[k]) for k in sorted(w.counts)},
        digest=stamp(encoded(ordered)),
    )


def play(plan, rules, layout, riders, condition, reverse, choose, *, horizon_s=None):
    """Run one multi-step knight rollout using only the 11 public features."""
    run_plan = _runtime_plan(plan, horizon_s)
    cond = _check_args(layout, riders, condition, reverse, choose)
    roles = run_plan["roles"]
    w, pair = setup(run_plan, rules, layout, riders, cond, reverse)
    steps, previous_hp, issued = [], None, 0
    while w.outcome is None:
        view = w.observe(pair.player)
        x = view_features(view, pair.player, run_plan, previous_hp)
        previous_hp = sum(u.hp for u in actors(view, roles))
        if not x["riders"]:
            break
        action = choose(dict(x))
        if type(action) is not str or action not in ACTIONS:
            raise ValueError(f"illegal action: {action!r}")
        moves, replies = advance(w, pair, run_plan, view, action)
        issued += len(moves) + len(replies)
        steps.append(dict(tick=view.tick, x=x, action=action, orders=len(moves)))
    if w.counts["rejected"] or w.counts["accepted"] != issued:
        raise ValueError("simulator rejected or omitted a command")
    metrics = dict(outcome(w, roles))
    withdrawals = sum(step["action"] == "withdraw" for step in steps)
    metrics.update(
        orders=sum(step["orders"] for step in steps),
        decisions=len(steps),
        withdrawals=withdrawals,
        all_withdraw=int(bool(steps) and withdrawals == len(steps)),
        final_tick=w.tick,
    )
    return dict(
        steps=steps,
        metrics=metrics,
        events=_event_summary(w, pair, run_plan["map"]["width"], reverse),
    )
