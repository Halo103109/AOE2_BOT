"""Pure-integer economy and archery-range production forecast for round-4 training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

UNITS = (4, 7)
SCALE = 60


def _int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    return value


def _nonneg_int(value: object, name: str) -> int:
    num = _int(value, name)
    if num < 0:
        raise ValueError(f"{name} must be non-negative")
    return num


def _pos_int(value: object, name: str) -> int:
    num = _int(value, name)
    if num <= 0:
        raise ValueError(f"{name} must be positive")
    return num


def _sequence(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(f"{name} must be a sequence")
    return value


def _triple(value: object, name: str) -> tuple[int, int, int]:
    seq = _sequence(value, name)
    if len(seq) != 3:
        raise ValueError(f"{name} must have length 3")
    return (
        _nonneg_int(seq[0], f"{name}[0]"),
        _nonneg_int(seq[1], f"{name}[1]"),
        _nonneg_int(seq[2], f"{name}[2]"),
    )


def _lookup_unit(mapping: Mapping[object, object], unit: int, name: str) -> object:
    for key, val in mapping.items():
        if key == unit:
            if type(key) is not int:
                raise TypeError(f"{name} key for unit {unit} must be an int")
            return val
    raise ValueError(f"{name} missing required unit {unit}")


def forecast(
    stock: object,
    income: object,
    plan: object,
    *,
    costs: object,
    times: object,
    duration: object = 90,
    villager_cost: object = 50,
    villager_seconds: object = 25,
) -> dict[str, int | list[int]]:
    """Simulate TC villager priority and single archery-range output in 1/60 units."""
    s_food, s_wood, s_gold = _triple(stock, "stock")
    i_food, i_wood, i_gold = _triple(income, "income")

    plan_seq = _sequence(plan, "plan")
    if len(plan_seq) == 0:
        raise ValueError("plan must be non-empty")
    plan_units: list[int] = []
    for idx, item in enumerate(plan_seq):
        unit = _int(item, f"plan[{idx}]")
        if unit not in UNITS:
            raise ValueError(f"plan[{idx}] must be 4 or 7, got {unit}")
        plan_units.append(unit)

    if not isinstance(costs, Mapping):
        raise TypeError("costs must be a mapping")
    if not isinstance(times, Mapping):
        raise TypeError("times must be a mapping")

    cost60: dict[int, tuple[int, int, int]] = {}
    unit_times: dict[int, int] = {}
    for unit in UNITS:
        cf, cw, cg = _triple(_lookup_unit(costs, unit, "costs"), f"costs[{unit}]")
        cost60[unit] = (cf * SCALE, cw * SCALE, cg * SCALE)
        unit_times[unit] = _pos_int(_lookup_unit(times, unit, "times"), f"times[{unit}]")

    dur = _nonneg_int(duration, "duration")
    vil_cost60 = _nonneg_int(villager_cost, "villager_cost") * SCALE
    vil_sec = _pos_int(villager_seconds, "villager_seconds")

    food60 = s_food * SCALE
    wood60 = s_wood * SCALE
    gold60 = s_gold * SCALE

    tc_rem = 0
    range_rem = 0
    range_unit = 0
    plan_idx = 0
    plan_len = len(plan_units)

    archers = 0
    skirms = 0
    villagers = 0
    tc_idle = 0
    range_idle = 0

    for _ in range(dur):
        if tc_rem == 0:
            if food60 >= vil_cost60:
                food60 -= vil_cost60
                tc_rem = vil_sec
            else:
                tc_idle += 1

        if range_rem == 0:
            unit = plan_units[plan_idx]
            cf, cw, cg = cost60[unit]
            if food60 >= cf and wood60 >= cw and gold60 >= cg:
                food60 -= cf
                wood60 -= cw
                gold60 -= cg
                range_rem = unit_times[unit]
                range_unit = unit
                plan_idx = (plan_idx + 1) % plan_len
            else:
                range_idle += 1

        food60 += i_food
        wood60 += i_wood
        gold60 += i_gold

        if tc_rem > 0:
            tc_rem -= 1
            if tc_rem == 0:
                villagers += 1

        if range_rem > 0:
            range_rem -= 1
            if range_rem == 0:
                if range_unit == 4:
                    archers += 1
                else:
                    skirms += 1
                range_unit = 0

    return {
        "army": [archers, skirms],
        "villagers": villagers,
        "tc_idle": tc_idle,
        "range_idle": range_idle,
        "stock60": [food60, wood60, gold60],
    }
