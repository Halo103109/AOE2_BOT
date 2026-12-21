"""Order-sequence behavior telemetry for apprentice unit decisions.

Counts issued-order patterns only (withdraw-then-attack re-engagement and rapid
attack/withdraw thrashing). Order counts are NOT evidence of effective combat
contact, damage dealt, or match strength: a unit may issue many attack orders
while blocked, kited, or out of range.
"""
from __future__ import annotations

import re

__all__ = ("summarize",)

_FIXED_NAMES = frozenset(("keep", "guard", "withdraw", "flank"))
_ATTACK_RE = re.compile(r"attack_[A-Za-z0-9][A-Za-z0-9_-]*")


def _parse_step(index: int, item: object, prev_tick: int) -> tuple[int, str, bool]:
    if not isinstance(item, (tuple, list)) or len(item) != 3:
        raise ValueError(f"decision {index}: expected 3-item tuple or list")
    tick, name, issued = item
    if type(tick) is not int or tick < 0 or tick <= prev_tick:
        raise ValueError(f"decision {index}: tick must be strictly increasing int >= 0")
    if type(name) is not str or (name not in _FIXED_NAMES and not _ATTACK_RE.fullmatch(name)):
        raise ValueError(f"decision {index}: unsupported intent {name!r}")
    if type(issued) is not bool or (name == "keep" and issued):
        raise ValueError(f"decision {index}: invalid issued flag {issued!r} for {name!r}")
    return tick, name, issued


def summarize(decisions: list[tuple[int, str, bool] | list[object]]) -> dict[str, int]:
    """Summarize issued-order behavior for a strictly increasing decision list.

    ``decisions`` is a non-empty list of ``(tick, name, issued)`` tuples or JSON
    3-item lists: strictly increasing ``tick: int >= 0``, ``name`` in ``keep``,
    ``guard``, ``withdraw``, ``flank``, or ``attack_<kind>``, and ``issued: bool``
    (never ``True`` for ``keep``). All ``attack_*`` kinds merge into one class.

    Behavior-only counts (never equate order counts with real hits or damage):
    - ``withdraw_to_attack_segments``: episodes where an issued ``withdraw`` is
      later followed by an issued ``attack_*``; ``keep``/``guard``/``flank`` or
      unissued steps preserve pending withdraw without double-counting repeats.
    - ``attack_withdraw_switches``: 3-consecutive-decision-point windows of
      issued tags forming ``A-B-A`` or ``B-A-B`` (``A``=issued ``attack_*``,
      ``B``=issued ``withdraw``). ``keep``, ``guard``, ``flank``, and any
      ``issued=False`` step are neutral and occupy their decision point, so
      they break any 3-point switch window rather than being skipped or merged.
    """
    if not isinstance(decisions, list) or not decisions:
        raise ValueError("decisions must be a non-empty list")
    prev_tick = -1
    issued_orders = withdraw_orders = attack_orders = 0
    reengage_segments = switches = trailing_unissued = 0
    pending_withdraw = False
    tag_prev2 = tag_prev1 = None
    for i, item in enumerate(decisions):
        prev_tick, name, issued = _parse_step(i, item, prev_tick)
        tag = None
        if issued:
            issued_orders += 1
            trailing_unissued = 0
            if name == "withdraw":
                withdraw_orders += 1
                pending_withdraw, tag = True, "withdraw"
            elif name.startswith("attack_"):
                attack_orders += 1
                if pending_withdraw:
                    reengage_segments += 1
                    pending_withdraw = False
                tag = "attack"
        else:
            trailing_unissued += 1
        if tag and tag_prev1 and tag == tag_prev2 and tag != tag_prev1:
            switches += 1
        tag_prev2, tag_prev1 = tag_prev1, tag
    return dict(
        decision_steps=len(decisions), issued_orders=issued_orders,
        withdraw_orders=withdraw_orders, attack_orders=attack_orders,
        withdraw_to_attack_segments=reengage_segments, attack_withdraw_switches=switches,
        trailing_unissued_steps=trailing_unissued,
        has_attack_order=1 if attack_orders else 0,
        has_withdraw_to_attack=1 if reengage_segments else 0,
    )
