"""Paired Feudal archery-range reinforcement panel for the independent simulator."""

from __future__ import annotations

from collections.abc import Mapping

OWN = ((4, 0), (7, 1), (10, 2))
ENEMY = ((6, 0, 0), (3, 4, 0), (0, 6, 0), (0, 0, 5))
DISTANCES = (5, 9)
TACTICS = ("focus", "kite")

_UNIT_INDEX = {4: 0, 7: 1}
_UNIT_NAMES = ("archer", "skirmisher")


def cases() -> list[dict[str, object]]:
    """Return the 48 paired field-reinforcement scenarios in canonical order."""
    panel: list[dict[str, object]] = []
    case_id = 0
    for own in OWN:
        for enemy in ENEMY:
            for distance in DISTANCES:
                for tactic in TACTICS:
                    panel.append(
                        {
                            "id": case_id,
                            "own": list(own),
                            "enemy": list(enemy),
                            "distance": distance,
                            "tactic": tactic,
                        }
                    )
                    case_id += 1
    return panel


def reinforce(case: Mapping[str, object], unit: int) -> dict[str, int]:
    """Return a new non-zero own-army mapping after adding one archer (4) or skirmisher (7)."""
    if type(unit) is not int or unit not in _UNIT_INDEX:
        raise ValueError(f"unit must be 4 or 7, got {unit!r}")
    if not isinstance(case, Mapping) or "own" not in case:
        raise ValueError("case must be a mapping containing 'own'")
    own = case["own"]
    if (
        not isinstance(own, (list, tuple))
        or len(own) != 2
        or any(type(count) is not int or count < 0 for count in own)
    ):
        raise ValueError("case['own'] must contain two non-negative ints")
    counts = [own[0], own[1]]
    counts[_UNIT_INDEX[unit]] += 1
    return {
        name: count
        for name, count in zip(_UNIT_NAMES, counts)
        if count > 0
    }
