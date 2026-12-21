"""Visible-only one-step chase grace wrapper for cavalry raid controls.

Research control only: delays a cavalry model's first ``withdraw`` by one 3 s
cycle (returning ``keep``) when already attacking a worker under visible HP and
defensive-fire margins. Does NOT assume absence of spearman or anti-cavalry
threat; continuing pursuit carries real damage and unit-loss risk. Reads only
current visible features, legal actions, and its own prior decision within one
battle (never future state, outcomes, map ids, logs, or a teacher). Not wired
into base policies; create a fresh ``wrap`` per battle.
"""
from __future__ import annotations

__all__ = ("wrap",)
_MARGIN = {"attack_economy": "worker_path_margin", "attack_second_worker": "second_path_margin"}


def _int_field(x: dict[str, object], key: str) -> int:
    if key not in x or type(x[key]) is not int:
        raise ValueError(f"missing or non-int feature: {key!r}")
    return x[key]


def wrap(choose):
    """Wrap ``choose(topic, x, legal)`` with a per-battle one-shot grace rule."""
    if not callable(choose):
        raise TypeError("choose must be callable")
    prev, used = None, False

    def policy(topic, x, legal):
        nonlocal prev, used
        if type(topic) is not str or not topic:
            raise ValueError("topic must be a non-empty string")
        if type(x) is not dict or any(type(k) is not str for k in x):
            raise ValueError("x must be a dict with string keys")
        if (type(legal) is not list or not legal or len(set(legal)) != len(legal)
                or any(type(a) is not str or not a for a in legal)):
            raise ValueError("legal must be a non-empty list of unique strings")
        snap_x, snap_legal = dict(x), list(legal)
        allowed = frozenset(snap_legal)
        decision = choose(topic, snap_x.copy(), snap_legal.copy())
        if type(decision) is not str or decision not in allowed:
            raise ValueError(f"illegal policy output for {topic}: {decision!r}")
        out = decision
        if (not used and topic == "cavalry" and decision == "withdraw"
                and prev in _MARGIN and prev in allowed and "keep" in allowed):
            busy, hp, fire, path = (
                _int_field(snap_x, k) for k in
                ("busy_fighting", "self_hp_pct", "defense_fire_margin_ct", _MARGIN[prev]))
            if busy == 1 and hp > 50 and fire > 75 and path > 75:
                out, used = "keep", True
        prev = out
        return out

    return policy
