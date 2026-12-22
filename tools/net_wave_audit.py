"""Audit cooldown-window second-counter opportunities from AB-NetH telemetry.

Input streams are already verified upstream by tools.net_raid_wire.split and
tools.net_early_wire.split. Opportunities mark at most the first eligible
Feudal archer request inside each [t, t + 45) redirect cooldown window and must
never be counted as actual issued orders.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

QUEUE_RETURN = 6782
ARCHER = 4
SKIRM = 7
BYZANTINES = 7
TOP_ROW = 15
COOLDOWN = 45
MIN_DELAY = 10
MIN_FOOD = 125
MIN_WOOD = 52
MIN_GOLD = 45
MIN_OWN_ARCHER = 4
MIN_ENEMY_SKIRM = 2

STAGES = (
    "cooldown",
    "delay",
    "trainable",
    "stock",
    "own_army",
    "enemy_target",
    "civ",
    "row",
)

_ORDER_FLAGS = ("ready4", "ready7", "can4", "can7")
_EARLY_OPTIONAL_FLAGS = ("valid", "reserved", "advice")


def _iter_records(records: object, name: str) -> Iterable[object]:
    if isinstance(records, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
        records, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of mappings")
    return records


def _mapping(item: object, label: str) -> Mapping[str, object]:
    if not isinstance(item, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return item


def _int(rec: Mapping[str, object], key: str, label: str) -> int:
    if key not in rec:
        raise ValueError(f"{label}: missing field {key}")
    value = rec[key]
    if type(value) is not int:
        raise ValueError(f"{label}.{key} must be a strict int")
    return value


def _flag(rec: Mapping[str, object], key: str, label: str) -> int:
    value = _int(rec, key, label)
    if value not in (0, 1):
        raise ValueError(f"{label}.{key} must be 0 or 1")
    return value


def _seat(rec: Mapping[str, object], key: str, label: str) -> int:
    value = _int(rec, key, label)
    if not 1 <= value <= 8:
        raise ValueError(f"{label}.{key} must be in 1..8")
    return value


def _raw(rec: Mapping[str, object], label: str) -> list[int]:
    if "raw" not in rec:
        raise ValueError(f"{label}: missing field raw")
    value = rec["raw"]
    if not isinstance(value, (list, tuple)) or len(value) != 12:
        raise ValueError(f"{label}.raw must be a length-12 sequence of ints")
    out: list[int] = []
    for idx, elem in enumerate(value):
        if type(elem) is not int:
            raise ValueError(f"{label}.raw[{idx}] must be a strict int")
        out.append(elem)
    return out


def _collect_orders(
    orders: object,
) -> tuple[dict[int, list[dict[str, int]]], dict[int, dict[int, dict[str, int]]]]:
    by_seat: dict[int, list[dict[str, int]]] = {}
    lookup: dict[int, dict[int, dict[str, int]]] = {}
    last: dict[int, tuple[int, int]] = {}

    for idx, item in enumerate(_iter_records(orders, "orders")):
        label = f"orders[{idx}]"
        rec = _mapping(item, label)
        seat = _seat(rec, "seat", label)
        seconds = _int(rec, "seconds", label)
        serial = _int(rec, "order_serial", label)
        if seconds < 0 or serial < 1:
            raise ValueError(f"{label}: invalid seconds or order_serial")
        prev = last.get(seat)
        if prev is not None and (seconds < prev[0] or serial <= prev[1]):
            raise ValueError(f"{label}: duplicate or out-of-order order for seat {seat}")
        last[seat] = (seconds, serial)

        parsed = {
            "seat": seat,
            "seconds": seconds,
            "order_serial": serial,
            "return_to": _int(rec, "return_to", label),
            "original": _int(rec, "original", label),
            "unit": _int(rec, "unit", label),
            "row": _int(rec, "row", label),
            "food": _int(rec, "food", label),
            "wood": _int(rec, "wood", label),
            "gold": _int(rec, "gold", label),
        }
        for key in _ORDER_FLAGS:
            parsed[key] = _flag(rec, key, label)
        if "active" in rec:
            _flag(rec, "active", label)

        by_seat.setdefault(seat, []).append(parsed)
        lookup.setdefault(seat, {})[serial] = parsed

    return by_seat, lookup


def _collect_early(
    early: object,
) -> tuple[set[int], dict[int, dict[int, dict[str, object]]]]:
    seats: set[int] = set()
    by_seat: dict[int, dict[int, dict[str, object]]] = {}
    saw_probe: set[int] = set()
    last_sec: dict[int, int] = {}
    last_serial: dict[int, int] = {}

    for idx, item in enumerate(_iter_records(early, "early")):
        label = f"early[{idx}]"
        rec = _mapping(item, label)
        seat = _seat(rec, "seat", label)
        seconds = _int(rec, "seconds", label)
        kind = _int(rec, "kind", label)
        serial = _int(rec, "serial", label)
        if seconds < 0 or kind not in (0, 1):
            raise ValueError(f"{label}: invalid seconds or kind")
        seats.add(seat)

        if kind == 0:
            if serial != 0 or seat in saw_probe or seat in last_serial:
                raise ValueError(f"{label}: invalid, duplicate or late probe for seat {seat}")
            saw_probe.add(seat)
            last_sec[seat] = seconds
            continue

        if serial < 1:
            raise ValueError(f"{label}: kind=1 serial must be >= 1")
        if seat in last_sec and seconds < last_sec[seat]:
            raise ValueError(f"{label}: out-of-order early seconds for seat {seat}")
        if seat in last_serial and serial <= last_serial[seat]:
            raise ValueError(f"{label}: duplicate or out-of-order early serial for seat {seat}")
        last_sec[seat] = seconds
        last_serial[seat] = serial

        hostile = _flag(rec, "hostile", label)
        target = _int(rec, "target", label)
        civ = _int(rec, "civ", label)
        raw = _raw(rec, label)
        if hostile == 1 and (not 1 <= target <= 8 or target == seat):
            raise ValueError(f"{label}: invalid hostile target {target} for seat {seat}")
        for key in _EARLY_OPTIONAL_FLAGS:
            if key in rec:
                _flag(rec, key, label)
        if "resume" in rec and _int(rec, "resume", label) < 0:
            raise ValueError(f"{label}.resume must be >= 0")

        by_seat.setdefault(seat, {})[serial] = {
            "seconds": seconds,
            "serial": serial,
            "hostile": hostile,
            "target": target,
            "civ": civ,
            "raw": raw,
        }

    return seats, by_seat


def _verify_linkage(
    order_lookup: dict[int, dict[int, dict[str, int]]],
    early_by_seat: dict[int, dict[int, dict[str, object]]],
) -> None:
    for seat, rows in early_by_seat.items():
        orders = order_lookup.get(seat, {})
        for serial, row in rows.items():
            order = orders.get(serial)
            if order is None:
                raise ValueError(f"seat {seat} serial {serial}: early row has no matching order")
            if order["seconds"] != row["seconds"]:
                raise ValueError(f"seat {seat} serial {serial}: early/order timestamp mismatch")
            if order["return_to"] != QUEUE_RETURN or order["original"] != ARCHER:
                raise ValueError(f"seat {seat} serial {serial}: early row linked to non-archer queue order")
            raw = row["raw"]
            if raw[6:9] != [order["food"], order["wood"], order["gold"]]:
                raise ValueError(f"seat {seat} serial {serial}: early/order resource mismatch")


def summarize(
    orders: Iterable[Mapping[str, object]],
    early: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Audit per-seat cooldown-window opportunities after actual skirmisher redirects."""
    orders_by_seat, order_lookup = _collect_orders(orders)
    early_seats, early_by_seat = _collect_early(early)
    _verify_linkage(order_lookup, early_by_seat)

    results: list[dict[str, object]] = []
    for seat in sorted(set(orders_by_seat) | early_seats):
        seat_orders = orders_by_seat.get(seat, ())
        seat_early = early_by_seat.get(seat, {})
        windows = 0
        counts = dict.fromkeys(STAGES, 0)
        opportunities: list[dict[str, object]] = []

        anchor: int | None = None
        anchor_target: int | None = None
        window_marked = False

        for order in seat_orders:
            if order["return_to"] != QUEUE_RETURN or order["original"] != ARCHER:
                continue

            unit = order["unit"]
            if unit == SKIRM:
                windows += 1
                anchor = order["seconds"]
                anchor_early = seat_early.get(order["order_serial"])
                if anchor_early is not None and anchor_early["hostile"] == 1:
                    anchor_target = anchor_early["target"]  # type: ignore[assignment]
                else:
                    anchor_target = None
                window_marked = False
                continue

            if unit != ARCHER or anchor is None:
                continue

            delay = order["seconds"] - anchor
            if delay >= COOLDOWN:
                continue

            early_row = seat_early.get(order["order_serial"])
            if early_row is None:
                continue

            counts["cooldown"] += 1

            if delay < MIN_DELAY:
                continue
            counts["delay"] += 1

            if not (
                order["ready4"]
                == order["ready7"]
                == order["can4"]
                == order["can7"]
                == 1
            ):
                continue
            counts["trainable"] += 1

            if not (
                order["food"] >= MIN_FOOD
                and order["wood"] >= MIN_WOOD
                and order["gold"] >= MIN_GOLD
            ):
                continue
            counts["stock"] += 1

            raw: list[int] = early_row["raw"]  # type: ignore[assignment]
            if not (raw[1] >= 0 and raw[0] >= MIN_OWN_ARCHER and raw[0] > 2 * raw[1]):
                continue
            counts["own_army"] += 1

            if not (
                early_row["hostile"] == 1
                and anchor_target is not None
                and early_row["target"] == anchor_target
                and raw[3] >= MIN_ENEMY_SKIRM
            ):
                continue
            counts["enemy_target"] += 1

            if early_row["civ"] != BYZANTINES:
                continue
            counts["civ"] += 1

            if order["row"] != TOP_ROW:
                continue
            counts["row"] += 1

            if not window_marked:
                window_marked = True
                opportunities.append(
                    {
                        "seconds": order["seconds"],
                        "serial": order["order_serial"],
                        "anchor": anchor,
                        "delay": delay,
                        "raw": list(raw),
                        "target": early_row["target"],
                    }
                )

        results.append(
            {
                "seat": seat,
                "windows": windows,
                "counts": counts,
                "opportunities": opportunities,
            }
        )

    return results
