"""Audit the shared prefix up to the first item divergence of two runs.

Pure standard library, no file I/O, no imports from other project modules.
"""

from __future__ import annotations

import math

ITEMS = ("archer", "skirmisher")
PREFIX_FIELDS = ("tick", "actor", "target", "inputs", "scores", "budget", "blocked")
INPUT_LEN = 12
VECTOR_LEN = 4


def _nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _strict_int(value: object, label: str, low: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be an int")
    if low is not None and value < low:
        raise ValueError(f"{label} must be >= {low}")
    return value


def _int_list(value: object, length: int, label: str, low: int | None = None) -> list[int]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must be a list of length {length}")
    return [_strict_int(x, f"{label}[{i}]", low) for i, x in enumerate(value)]


def _budget(value: object, label: str) -> list[int | float]:
    if not isinstance(value, list) or len(value) != VECTOR_LEN:
        raise ValueError(f"{label} must be a list of length {VECTOR_LEN}")
    out: list[int | float] = []
    for i, x in enumerate(value):
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
            raise ValueError(f"{label}[{i}] must be a finite non-negative number")
        out.append(x)
    return out


def _blocked(value: object, label: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    out = [_nonempty_str(x, f"{label}[{i}]") for i, x in enumerate(value)]
    if len(set(out)) != len(out):
        raise ValueError(f"{label} must not contain duplicates")
    return out


def _validate_order(order: object, label: str, prev_tick: int | None) -> dict[str, object]:
    if not isinstance(order, dict):
        raise ValueError(f"{label} must be a dict")
    for key in (*PREFIX_FIELDS, "item"):
        if key not in order:
            raise ValueError(f"{label} missing required field {key!r}")
    tick = _strict_int(order["tick"], f"{label}.tick", 0)
    if prev_tick is not None and tick <= prev_tick:
        raise ValueError(f"{label}.tick must strictly increase")
    actor = _strict_int(order["actor"], f"{label}.actor", 1)
    raw_target = order["target"]
    target = None if raw_target is None else _strict_int(raw_target, f"{label}.target", 1)
    inputs = _int_list(order["inputs"], INPUT_LEN, f"{label}.inputs", 0)
    scores = _int_list(order["scores"], VECTOR_LEN, f"{label}.scores")
    budget = _budget(order["budget"], f"{label}.budget")
    blocked = _blocked(order["blocked"], f"{label}.blocked")
    item = order["item"]
    if not isinstance(item, str) or item not in ITEMS:
        raise ValueError(f"{label}.item must be one of {ITEMS}")
    return {
        "tick": tick,
        "actor": actor,
        "target": target,
        "inputs": inputs,
        "scores": scores,
        "budget": budget,
        "blocked": blocked,
        "item": item,
    }


def _validate_run(run: object, name: str) -> tuple[str, list[dict[str, object]]]:
    if not isinstance(run, dict):
        raise ValueError(f"{name} must be a dict")
    if "checksum" not in run or "orders" not in run:
        raise ValueError(f"{name} must contain 'checksum' and 'orders'")
    checksum = _nonempty_str(run["checksum"], f"{name}.checksum")
    raw_orders = run["orders"]
    if not isinstance(raw_orders, list):
        raise ValueError(f"{name}.orders must be a list")
    orders: list[dict[str, object]] = []
    prev_tick: int | None = None
    for i, raw in enumerate(raw_orders):
        order = _validate_order(raw, f"{name}.orders[{i}]", prev_tick)
        prev_tick = order["tick"]  # type: ignore[assignment]
        orders.append(order)
    return checksum, orders


def audit(a: dict[str, object], b: dict[str, object]) -> dict[str, object]:
    """Verify two runs match identically up to their first unblocked item split.

    Validates all fields of every order in both runs while ignoring extra keys.
    From index 0 through the first differing ``item``, every prefix field must
    match and the diverging order must have an empty ``blocked`` list. Without
    a divergence, order counts and ``checksum`` must match. After a valid split,
    all valid downstream differences and any final ``checksum`` are accepted.
    """
    checksum_a, orders_a = _validate_run(a, "a")
    checksum_b, orders_b = _validate_run(b, "b")
    same_world = checksum_a == checksum_b

    for idx, (oa, ob) in enumerate(zip(orders_a, orders_b)):
        for field in PREFIX_FIELDS:
            if oa[field] != ob[field]:
                raise ValueError(f"prefix mismatch at order {idx} field {field!r}")
        if oa["item"] != ob["item"]:
            if oa["blocked"]:
                raise ValueError(f"first divergence at order {idx} is blocked: {oa['blocked']!r}")
            return {"index": idx, "tick": oa["tick"], "same_world": same_world}

    if len(orders_a) != len(orders_b):
        raise ValueError("no item divergence but order lengths differ")
    if not same_world:
        raise ValueError("no item divergence but checksums differ")
    return {"index": None, "tick": None, "same_world": True}
