"""Offline reference arbiter for AB-Core 0.6.3 network orders, isolated per (owner, actor).

Pure stdlib and in-memory: it never issues a game command, only returns one lower-case
reason. ``"issue"`` is the sole permission to act and ``"shadow"`` the sole observe-only
pass. Everything else hands the unit back to the base AI (``"defer"``, ``"native"``) or
rejects the request. Player count and teams are never assumed: state is keyed by the
caller-asserted ``(owner, actor)`` pair, so any seat mix, allies included, is isolated.

Check order (first failure wins; state changes only where noted):
``invalid`` -> ``clock`` (time may not run backwards; a valid ``now`` advances the clock)
-> ``owner`` / ``actor`` (request must match the caller's binding) -> ``topic`` /
``action`` (action must belong to the topic) -> ``replay`` (seq must exceed the last one
seen for the pair; from here the seq is consumed whatever the outcome) -> ``expired``
(older than ``ttl`` ticks) -> ``native`` (an existing native order wins) -> ``defer``
(keep/none/guard/delayed are base-AI work) -> ``hidden`` / ``target`` / ``self`` /
``drift`` (action must be in the current legal map with the same target) -> ``cooldown``
(shared by all topics of one unit) -> ``shadow`` / ``issue``. Only ``issue`` starts a
cooldown.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ("Request", "Arbiter", "TOPICS", "DEFER", "POINT")

# training/apprentice/camp_score.ARMS; model order in docs/xs-neural-study.md is sorted.
_CAMP = frozenset(("delayed", "immediate", "none"))
# training/apprentice/intents.menu keys; extras come from training/apprentice/doctrine.observe.
_GROUPS = ("infantry", "cavalry", "archer", "skirmisher", "siege", "ship", "support")
_BATTLE = frozenset((
    "keep", "guard", "withdraw", "attack_threat", "attack_economy",
    *(f"attack_{g}" for g in _GROUPS),
    "attack_building", "attack_defense", "attack_production", "attack_eco_building",
))
TOPICS = {
    "E03": _CAMP,
    "E04": _CAMP,
    "cavalry": _BATTLE | {"attack_second_worker"},
    "siege": _BATTLE,
    "naval": _BATTLE | {"flank"},
}
DEFER = frozenset(("keep", "none", "guard", "delayed"))
# Moves to a point rather than an object: target -1 stands for that point.
POINT = frozenset(("withdraw", "guard", "flank"))


def _int(value: object) -> bool:
    return type(value) is int


@dataclass(frozen=True)
class Request:
    owner: int
    actor: int
    topic: str
    seq: int
    tick: int
    action: str
    target: int


class Arbiter:
    """Finite lease table: last seq and last issue tick per (owner, actor)."""

    def __init__(self, ttl: int = 3, cooldown: int = 15) -> None:
        if not (_int(ttl) and _int(cooldown) and ttl >= 0 and cooldown >= 0):
            raise ValueError("ttl and cooldown must be non-negative ints")
        self.ttl, self.cooldown = ttl, cooldown
        self._now: int | None = None
        self._seq: dict[tuple[int, int], int] = {}
        self._issued: dict[tuple[int, int], int] = {}

    def revoke(self, owner: int, actor: int, seq: int) -> None:
        """Cancel every pending request of the pair up to ``seq``; later ones still count."""
        if not (_int(owner) and _int(actor) and _int(seq)):
            raise TypeError("owner, actor and seq must be ints")
        key = (owner, actor)
        self._seq[key] = max(seq, self._seq.get(key, seq))

    def decide(self, request: Request, *, now: int, owner: int, actor: int,
               visible: dict[str, int], blocked: bool = False, shadow: bool = True) -> str:
        r = request
        if not (type(r) is Request and all(_int(v) for v in (r.owner, r.actor, r.seq, r.tick,
                r.target, now, owner, actor)) and type(r.topic) is str and type(r.action) is str
                and type(blocked) is bool and type(shadow) is bool and type(visible) is dict
                and all(type(k) is str and _int(v) for k, v in visible.items())):
            return "invalid"
        if (self._now is not None and now < self._now) or r.tick > now:
            return "clock"
        self._now = now
        if r.owner != owner:
            return "owner"
        if r.actor != actor:
            return "actor"
        if r.topic not in TOPICS:
            return "topic"
        if r.action not in TOPICS[r.topic]:
            return "action"
        key = (owner, actor)
        if key in self._seq and r.seq <= self._seq[key]:
            return "replay"
        self._seq[key] = r.seq
        if now - r.tick > self.ttl:
            return "expired"
        if blocked:
            return "native"
        if r.action in DEFER:
            return "defer"
        if r.action not in visible:
            return "hidden"
        point = r.action in POINT
        if r.target < -1 or (r.target == -1 and not point):
            return "target"
        if r.target == actor and not point:
            return "self"
        if visible[r.action] != r.target:
            return "drift"
        last = self._issued.get(key)
        if last is not None and now - last < self.cooldown:
            return "cooldown"
        if shadow:
            return "shadow"
        self._issued[key] = now
        return "issue"
