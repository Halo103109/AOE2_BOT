"""Convert fixed Strategy Builder quotas into per-villager supervised economic choices.

Weak demonstrations only: Strategy Builder workbooks declare static target villager head counts
per ``(age_status, villagers)`` anchor and do not record real in-game villager dispatch order.
Each fixed quota is decomposed into ``villagers`` single-villager steps via exact-integer
deterministic balanced rotation over the already-assigned prefix.

Inference interfaces (``initial``, ``features``, ``legal_actions``, ``advance``, ``rollout``)
observe only age, total villagers, and current assigned counts. They never read target quotas,
plan names, groups, or labels. No files are read or written, and no models are trained here.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from tools.teacher_schedule import GOODS, Point

TOPIC = "quota"
ACTIONS: tuple[str, ...] = GOODS
ROW_KEYS: tuple[str, ...] = ("topic", "group", "x", "legal", "label")
FEATURE_KEYS: tuple[str, ...] = (
    "age",
    "villagers",
    "assigned",
    "remaining",
    "progress_pm",
    "food",
    "wood",
    "gold",
    "stone",
    "food_pm",
    "wood_pm",
    "gold_pm",
    "stone_pm",
)


def _plain_int(value: object, name: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"invalid {name}: expected plain int")
    return value


@dataclass(frozen=True, slots=True)
class State:
    """Observable economic assignment state for a single quota rollout.

    Attributes:
        age: Integer AoE2 age in ``1..4`` (``1 + point.age_status // 100``).
        villagers: Positive total villager head count to assign.
        food: Villagers already assigned to food.
        wood: Villagers already assigned to wood.
        gold: Villagers already assigned to gold.
        stone: Villagers already assigned to stone.
    """

    age: int
    villagers: int
    food: int = 0
    wood: int = 0
    gold: int = 0
    stone: int = 0

    def __post_init__(self) -> None:
        _plain_int(self.age, "age", minimum=1, maximum=4)
        _plain_int(self.villagers, "villagers", minimum=1)
        for name in GOODS:
            _plain_int(getattr(self, name), name, minimum=0)
        if self.assigned > self.villagers:
            raise ValueError("assigned villagers exceed total villagers")

    @property
    def assigned(self) -> int:
        return self.food + self.wood + self.gold + self.stone

    @property
    def remaining(self) -> int:
        return self.villagers - self.assigned

    @property
    def done(self) -> bool:
        return self.remaining == 0

    def counts(self) -> dict[str, int]:
        """Return a fresh resource-name to head-count dict in canonical ``GOODS`` order."""
        return {good: getattr(self, good) for good in GOODS}


def group_id(age: int, villagers: int) -> str:
    """Canonical group identifier formed strictly from ``(age, villagers)``.

    All plans sharing the same ``(age, villagers)`` decision problem share one group so callers
    can split datasets by whole group without leaking conflicting quotas across splits.
    """
    _plain_int(age, "age", minimum=1, maximum=4)
    _plain_int(villagers, "villagers", minimum=1)
    return f"age{age}-v{villagers}"


def initial(
    age: int,
    villagers: int,
    assigned: Mapping[str, int] | None = None,
) -> State:
    """Create an observable starting ``State`` from age, total villagers, and optional counts."""
    counts = {good: 0 for good in GOODS}
    if assigned is not None:
        if not isinstance(assigned, Mapping):
            raise ValueError("assigned must be a mapping of resource names to counts")
        for key, value in assigned.items():
            if type(key) is not str or key not in counts:
                raise ValueError(f"unknown resource: {key!r}")
            counts[key] = _plain_int(value, key, minimum=0)
    return State(
        age=age,
        villagers=villagers,
        food=counts["food"],
        wood=counts["wood"],
        gold=counts["gold"],
        stone=counts["stone"],
    )


def features(state: State) -> dict[str, int]:
    """Extract the fixed set of observable plain-int features for ``TOPIC == 'quota'``.

    Excludes group identifiers, map/seed/seat/object IDs, action labels, target quotas,
    and any fabricated villager dispatch order.
    """
    if not isinstance(state, State):
        raise ValueError("expected State")
    assigned = state.assigned
    villagers = state.villagers
    return {
        "age": state.age,
        "villagers": villagers,
        "assigned": assigned,
        "remaining": state.remaining,
        "progress_pm": (assigned * 1000) // villagers,
        "food": state.food,
        "wood": state.wood,
        "gold": state.gold,
        "stone": state.stone,
        "food_pm": (state.food * 1000) // assigned if assigned else 0,
        "wood_pm": (state.wood * 1000) // assigned if assigned else 0,
        "gold_pm": (state.gold * 1000) // assigned if assigned else 0,
        "stone_pm": (state.stone * 1000) // assigned if assigned else 0,
    }


def legal_actions(state: State) -> list[str]:
    """Return ordered, duplicate-free legal resource actions without label/target filtering."""
    if not isinstance(state, State):
        raise ValueError("expected State")
    return [] if state.done else list(ACTIONS)


def advance(state: State, action: str) -> State:
    """Assign one remaining villager to ``action`` and return the next observable ``State``.

    Never reads target quotas. Raises ``ValueError`` if ``state`` is complete or ``action``
    is not one of ``ACTIONS``.
    """
    if not isinstance(state, State):
        raise ValueError("expected State")
    if state.done:
        raise ValueError("all villagers are already assigned")
    if type(action) is not str or action not in ACTIONS:
        raise ValueError(f"illegal action: {action!r}")
    counts = state.counts()
    counts[action] += 1
    return State(
        age=state.age,
        villagers=state.villagers,
        food=counts["food"],
        wood=counts["wood"],
        gold=counts["gold"],
        stone=counts["stone"],
    )


def rollout(
    age: int,
    villagers: int,
    policy: Callable[[dict[str, int], list[str]], str],
    *,
    assigned: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Roll out a policy from observable state only and return final counts for all 4 goods.

    The ``policy`` callable receives ``(x, legal)`` matching the teaching row schema—fresh
    ``features(state)`` and ``legal_actions(state)`` on every step—and must return one action
    in ``ACTIONS``. Target quotas are never passed to or read by ``rollout``.
    """
    if not callable(policy):
        raise ValueError("policy must be callable")
    state = initial(age, villagers, assigned=assigned)
    while not state.done:
        x = features(state)
        legal = legal_actions(state)
        action = policy(x, legal)
        state = advance(state, action)
    return state.counts()


def _validate_point(point: object) -> Point:
    if not isinstance(point, Point):
        raise ValueError("expected tools.teacher_schedule.Point")
    target = point.fixed()
    _plain_int(point.villagers, "villagers", minimum=1)
    _plain_int(point.age_status, "age_status", minimum=0, maximum=300)
    if point.age_status % 100 != 0:
        raise ValueError("transition point is not fixed")
    _plain_int(point.unallocated, "unallocated", minimum=0, maximum=0)
    if tuple(target) != GOODS or sum(_plain_int(target[g], g, minimum=0) for g in GOODS) != point.villagers:
        raise ValueError("quota counts do not conserve villagers")
    return point


def _balanced_action(state: State, target: Mapping[str, int]) -> str:
    """Pick the next resource via exact-integer proportional deficit on the assigned prefix.

    At step ``k = state.assigned`` (placing the ``(k + 1)``-th villager out of ``V``), maximizes
    ``(k + 1) * target[r] - V * counts[r]``, breaking ties by larger remaining quota
    ``target[r] - counts[r]`` and then canonical ``ACTIONS`` order. Because the sum of scores
    over all four goods equals ``+V > 0`` while any saturated good (``counts[r] == target[r]``)
    has score ``<= 0``, only unsatisfied goods can win and exact conservation is guaranteed.
    """
    next_step = state.assigned + 1
    total = state.villagers
    counts = state.counts()
    best_index = max(
        range(len(ACTIONS)),
        key=lambda i: (
            next_step * target[ACTIONS[i]] - total * counts[ACTIONS[i]],
            target[ACTIONS[i]] - counts[ACTIONS[i]],
            -i,
        ),
    )
    chosen = ACTIONS[best_index]
    if counts[chosen] >= target[chosen]:
        raise ValueError("prefix counts exceed target quota")
    return chosen


def rows(points: Iterable[Point]) -> list[dict[str, object]]:
    """Convert fixed ``Point`` quotas into per-villager weak-demonstration teaching rows.

    Expected input shape (matching ``tools.teacher_schedule.unique_fixed(books)``):
        An iterable of frozen ``tools.teacher_schedule.Point`` instances, each with fields
        ``(villagers, age_status, food, wood, stone, gold, unallocated)`` where:
        - ``villagers`` is a positive plain ``int`` equal to ``food + wood + stone + gold``,
        - ``age_status`` is in ``{0, 100, 200, 300}`` (mapped to ``age = 1 + age_status // 100``),
        - ``unallocated == 0`` and ``point.state == "fixed"``,
        - ``point.fixed()`` yields ``{"food", "wood", "gold", "stone"}`` by resource name
          (note that ``Point`` stores ``stone`` before ``gold``).

    Handling duplicates and conflicts:
        - Exact duplicate ``Point`` instances are deduplicated in the same canonical order as
          ``unique_fixed`` so repeated identical anchors across workbooks are not double-counted.
        - Distinct conflicting ``Point`` instances sharing the same ``(age_status, villagers)``
          are all retained under the exact same ``group``, preserving multi-plan ambiguity inside
          one indivisible split unit.

    Weak demonstration caveat:
        Strategy Builder tables do not contain real villager dispatch sequences. Each row's
        ``label`` comes from deterministic balanced prefix rotation that reproduces the exact
        final counts without fabricating historical order.

    Returns:
        List of 5-key dicts ``{"topic", "group", "x", "legal", "label"}`` with ``topic == "quota"``.
    """
    if isinstance(points, (str, bytes, Mapping)):
        raise ValueError("points must be an iterable of fixed Point instances")
    unique = sorted(
        {_validate_point(point) for point in points},
        key=lambda p: (p.age_status, p.villagers, *(p.fixed()[g] for g in GOODS)),
    )
    result: list[dict[str, object]] = []
    for point in unique:
        age = 1 + point.age_status // 100
        target = point.fixed()
        group = group_id(age, point.villagers)
        state = initial(age, point.villagers)
        while not state.done:
            x = features(state)
            legal = legal_actions(state)
            label = _balanced_action(state, target)
            result.append(
                {
                    "topic": TOPIC,
                    "group": group,
                    "x": x,
                    "legal": legal,
                    "label": label,
                }
            )
            state = advance(state, label)
        if state.counts() != target:
            raise ValueError("generated choices did not conserve target quota")
    return result
