"""Audit first-redirect delay and Feudal substitution opportunities.

Input streams come from ``tools.net_wire.decode``, ``tools.net_raid_wire.split``,
and ``tools.net_early_wire.split`` (already verified and demultiplexed upstream).
For each seat, Feudal archer raw queue orders from ``net_response.response``'s
first-pressure sample through first redirect (inclusive, or through the last
Feudal sample when censored) are strictly paired with ``early`` ``kind=1`` rows
by ``(seat, order_serial)``.

This module is strictly diagnostic: it never modifies orders and never counts an
opportunity as an actual issued redirect.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tools import net_early_per as early_per, net_early_wire

QUEUE_RETURN = 6782
ARCHER = 4
SKIRM = 7
BYZANTINES = 7
TOP_ROW = 15

RESERVE_FOOD = 75
RESERVE_WOOD = 35
RESEARCH_FOOD = 100
RESEARCH_WOOD = 26
RESEARCH_GOLD = 45

MIN_OWN_ARCHER = 4
MAX_OWN_ARCHER = 25
MIN_ENEMY_SKIRM = 2

BLOCKERS = (
    "site",
    "default_permission",
    "alt_permission",
    "reserve",
    "research_stock",
    "unsampled",
    "redirected",
    "post_redirect",
    "row",
    "missing_early",
    "civ",
    "target",
    "own_army",
    "enemy_skirm",
    "cooldown",
)

_FRAME_COUNTERS = ("calls", "changes", "issued", "issued_all")
_ORDER_FLAGS = ("ready4", "ready7", "can4", "can7")
_ESCROW_FLAGS = (
    "food_gate",
    "wood_gate",
    "alt4",
    "alt7",
    "default_flag",
    "alternate_flag",
)
_EARLY_OPTIONAL_FLAGS = ("valid", "reserved", "advice")

_LOWERED_WOOD_DISQUALIFIERS = frozenset(
    {
        "site",
        "default_permission",
        "research_stock",
        "redirected",
        "post_redirect",
        "missing_early",
        "row",
        "civ",
        "target",
        "own_army",
        "enemy_skirm",
        "cooldown",
    }
)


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


def _int_seq(rec: Mapping[str, object], key: str, length: int, label: str) -> list[int]:
    if key not in rec:
        raise ValueError(f"{label}: missing field {key}")
    value = rec[key]
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label}.{key} must be a length-{length} sequence of ints")
    out: list[int] = []
    for idx, elem in enumerate(value):
        if type(elem) is not int:
            raise ValueError(f"{label}.{key}[{idx}] must be a strict int")
        out.append(elem)
    return out


def _collect_frames(frames: object) -> dict[int, list[dict[str, object]]]:
    by_seat: dict[int, list[dict[str, object]]] = {}
    counter_shape_by_seat: dict[int, tuple[str, ...]] = {}
    last_kind2_calls: dict[int, int] = {}
    seen_kind3_calls: dict[int, set[int]] = {}
    last_counters: dict[int, dict[str, int]] = {}

    for idx, item in enumerate(_iter_records(frames, "frames")):
        label = f"frames[{idx}]"
        rec = _mapping(item, label)
        seat = _seat(rec, "seat", label)
        seconds = _int(rec, "seconds", label)
        kind = _int(rec, "kind", label)
        if seconds < 0 or kind not in (1, 2, 3):
            raise ValueError(f"{label}: invalid seconds or kind")
        if "ack" in rec and _int(rec, "ack", label) != 2:
            raise ValueError(f"{label}.ack must be 2")

        track = by_seat.setdefault(seat, [])
        if track and (track[-1]["seconds"] > seconds or kind == 1):  # type: ignore[operator]
            raise ValueError(f"{label}: out-of-order frame or repeated session for seat {seat}")

        if kind == 1:
            track.append({"seat": seat, "seconds": seconds, "kind": 1})
            continue

        target = _seat(rec, "target", label)
        if target == seat:
            raise ValueError(f"{label}: target cannot equal seat {seat}")
        x = _int_seq(rec, "x", 12, label)
        if any(v < 0 or v > 15 for v in x[:8]) or any(v not in (0, 8) for v in x[8:]):
            raise ValueError(f"{label}.x out of valid network input domain")

        present_counters = tuple(k for k in _FRAME_COUNTERS if k in rec)
        if present_counters not in ((), ("calls",), _FRAME_COUNTERS):
            raise ValueError(f"{label}: partial frame counter fields")
        prev_shape = counter_shape_by_seat.get(seat)
        if prev_shape is not None and prev_shape != present_counters:
            raise ValueError(f"{label}: inconsistent counter fields for seat {seat}")
        counter_shape_by_seat[seat] = present_counters

        if present_counters:
            seat_prev = last_counters.setdefault(seat, {})
            cur_counters: dict[str, int] = {}
            for key in present_counters:
                val = _int(rec, key, label)
                if val < 0:
                    raise ValueError(f"{label}.{key} must be >= 0")
                if key in seat_prev and val < seat_prev[key]:
                    raise ValueError(f"{label}.{key} decreased for seat {seat}")
                cur_counters[key] = val
            if present_counters == _FRAME_COUNTERS:
                calls, changes, issued, issued_all = (
                    cur_counters["calls"],
                    cur_counters["changes"],
                    cur_counters["issued"],
                    cur_counters["issued_all"],
                )
                if not (calls >= changes >= issued >= 0 and calls >= issued_all >= issued):
                    raise ValueError(f"{label}: inconsistent frame counters")
            calls_val = cur_counters["calls"]
            if kind == 2:
                if calls_val < 1:
                    raise ValueError(f"{label}.calls must be >= 1 for kind=2")
                prev_k2 = last_kind2_calls.get(seat)
                if prev_k2 is not None and calls_val <= prev_k2:
                    raise ValueError(f"{label}: duplicate or out-of-order kind=2 calls for seat {seat}")
                last_kind2_calls[seat] = calls_val
            else:
                prev_k2 = last_kind2_calls.get(seat)
                if prev_k2 is None or calls_val != prev_k2:
                    raise ValueError(f"{label}: kind=3 calls mismatch for seat {seat}")
                k3_set = seen_kind3_calls.setdefault(seat, set())
                if calls_val in k3_set:
                    raise ValueError(f"{label}: duplicate kind=3 receipt for seat {seat} calls {calls_val}")
                k3_set.add(calls_val)
            seat_prev.update(cur_counters)

        parsed: dict[str, object] = {
            "seat": seat,
            "seconds": seconds,
            "kind": kind,
            "target": target,
            "x": x,
        }
        if kind == 2:
            if "changed" in rec:
                _flag(rec, "changed", label)
        else:
            parsed["old"] = _int(rec, "old", label)
            parsed["want"] = _int(rec, "want", label)
            parsed["changed"] = _flag(rec, "changed", label)
            parsed["count"] = _flag(rec, "count", label)

        track.append(parsed)

    return by_seat


def _collect_orders(
    orders: object,
) -> tuple[dict[int, list[dict[str, object]]], dict[int, dict[int, dict[str, object]]]]:
    by_seat: dict[int, list[dict[str, object]]] = {}
    lookup: dict[int, dict[int, dict[str, object]]] = {}
    last: dict[int, tuple[int, int]] = {}
    has_escrow_by_seat: dict[int, bool] = {}
    has_calls_by_seat: dict[int, bool] = {}
    last_calls_by_seat: dict[int, int] = {}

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

        food = _int(rec, "food", label)
        wood = _int(rec, "wood", label)
        gold = _int(rec, "gold", label)
        if food < 0 or wood < 0 or gold < 0:
            raise ValueError(f"{label}: negative stock amount")

        return_to = _int(rec, "return_to", label)
        original = _int(rec, "original", label)
        unit = _int(rec, "unit", label)
        row = _int(rec, "row", label)
        active = _flag(rec, "active", label)

        if return_to == QUEUE_RETURN and original == ARCHER:
            if unit not in (ARCHER, SKIRM):
                raise ValueError(f"{label}: invalid unit {unit} for archer queue order")
            if "argstate" in rec:
                argstate = _int(rec, "argstate", label)
                if (unit == SKIRM) != (argstate == 3):
                    raise ValueError(f"{label}: unit/argstate drift on archer queue order")
        elif "argstate" in rec:
            _int(rec, "argstate", label)

        has_calls = "calls" in rec
        prev_has_calls = has_calls_by_seat.get(seat)
        if prev_has_calls is not None and prev_has_calls != has_calls:
            raise ValueError(f"{label}: inconsistent calls field presence for seat {seat}")
        has_calls_by_seat[seat] = has_calls
        if has_calls:
            calls = _int(rec, "calls", label)
            if calls < 0 or (seat in last_calls_by_seat and calls < last_calls_by_seat[seat]):
                raise ValueError(f"{label}: invalid or decreasing calls for seat {seat}")
            last_calls_by_seat[seat] = calls

        present_escrow = [k for k in _ESCROW_FLAGS if k in rec]
        if present_escrow and len(present_escrow) != len(_ESCROW_FLAGS):
            raise ValueError(f"{label}: partial escrow flag fields")
        has_escrow = bool(present_escrow)
        prev_has_escrow = has_escrow_by_seat.get(seat)
        if prev_has_escrow is not None and prev_has_escrow != has_escrow:
            raise ValueError(f"{label}: mixed legacy and aligned orders for seat {seat}")
        has_escrow_by_seat[seat] = has_escrow

        parsed: dict[str, object] = {
            "seat": seat,
            "seconds": seconds,
            "order_serial": serial,
            "return_to": return_to,
            "original": original,
            "unit": unit,
            "row": row,
            "active": active,
            "food": food,
            "wood": wood,
            "gold": gold,
            "has_escrow": has_escrow,
        }
        for key in _ORDER_FLAGS:
            parsed[key] = _flag(rec, key, label)
        if has_escrow:
            for key in _ESCROW_FLAGS:
                parsed[key] = _flag(rec, key, label)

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
            if "ack" in rec and _int(rec, "ack", label) != 2:
                raise ValueError(f"{label}.ack must be 2 for probe")
            if "x" in rec and _int_seq(rec, "x", 12, label) != list(early_per.PROBE):
                raise ValueError(f"{label}.x probe input drift")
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
        resume = _int(rec, "resume", label)
        if resume < 0:
            raise ValueError(f"{label}.resume must be >= 0")
        raw = _int_seq(rec, "raw", 12, label)

        if hostile == 1:
            if not 1 <= target <= 8 or target == seat:
                raise ValueError(f"{label}: invalid hostile target {target} for seat {seat}")
            if "ack" in rec and _int(rec, "ack", label) != 2:
                raise ValueError(f"{label}.ack must be 2 when hostile=1")
        else:
            if raw[2:6] != [-1, -1, -1, -1]:
                raise ValueError(f"{label}.raw[2:6] must be [-1, -1, -1, -1] when hostile=0")
            if "ack" in rec and _int(rec, "ack", label) != 0:
                raise ValueError(f"{label}.ack must be 0 when hostile=0")

        if "x" in rec:
            x = _int_seq(rec, "x", 12, label)
            if x != net_early_wire.derive(raw):
                raise ValueError(f"{label}.x early input drift")

        opt_flags: dict[str, int] = {}
        for key in _EARLY_OPTIONAL_FLAGS:
            if key in rec:
                opt_flags[key] = _flag(rec, key, label)
        if "valid" in opt_flags and "reserved" in opt_flags and opt_flags["reserved"] > opt_flags["valid"]:
            raise ValueError(f"{label}: reserved=1 without valid=1")
        if "reserved" in opt_flags and "advice" in opt_flags and opt_flags["advice"] > opt_flags["reserved"]:
            raise ValueError(f"{label}: advice=1 without reserved=1")

        by_seat.setdefault(seat, {})[serial] = {
            "seconds": seconds,
            "serial": serial,
            "hostile": hostile,
            "target": target,
            "civ": civ,
            "resume": resume,
            "raw": raw,
        }

    return seats, by_seat


def _verify_linkage(
    order_lookup: dict[int, dict[int, dict[str, object]]],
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
            if raw[6:9] != [order["food"], order["wood"], order["gold"]]:  # type: ignore[index]
                raise ValueError(f"seat {seat} serial {serial}: early/order resource mismatch")


def _order_blockers(
    order: dict[str, object],
    early_row: dict[str, object] | None,
    pressure_target: int,
    redirected_seen: bool,
) -> list[str]:
    blockers: list[str] = []

    if order["ready4"] != 1 or order["ready7"] != 1:
        blockers.append("site")
    if order["can4"] != 1 or order["can7"] != 1:
        blockers.append("default_permission")
    if order["has_escrow"] and (order["alt4"] != 1 or order["alt7"] != 1):
        blockers.append("alt_permission")

    food: int = order["food"]  # type: ignore[assignment]
    wood: int = order["wood"]  # type: ignore[assignment]
    gold: int = order["gold"]  # type: ignore[assignment]
    if food < RESERVE_FOOD or wood < RESERVE_WOOD:
        blockers.append("reserve")
    if food < RESEARCH_FOOD or wood < RESEARCH_WOOD or gold < RESEARCH_GOLD:
        blockers.append("research_stock")

    if order["active"] != 1:
        blockers.append("unsampled")

    if order["unit"] == SKIRM:
        blockers.append("redirected")
    elif redirected_seen:
        blockers.append("post_redirect")

    if order["row"] != TOP_ROW:
        blockers.append("row")

    if early_row is None:
        blockers.append("missing_early")
        return blockers

    if early_row["civ"] != BYZANTINES:
        blockers.append("civ")
    if early_row["hostile"] != 1 or early_row["target"] != pressure_target:
        blockers.append("target")

    raw: list[int] = early_row["raw"]  # type: ignore[assignment]
    if not (
        MIN_OWN_ARCHER <= raw[0] <= MAX_OWN_ARCHER
        and raw[1] >= 0
        and raw[0] > 2 * raw[1]
    ):
        blockers.append("own_army")
    if raw[3] < MIN_ENEMY_SKIRM:
        blockers.append("enemy_skirm")
    if order["seconds"] < early_row["resume"]:  # type: ignore[operator]
        blockers.append("cooldown")

    return blockers


def _make_opportunity(
    order: dict[str, object],
    early_row: dict[str, object],
    first_pressure: int,
    first_redirect: int | None,
) -> dict[str, object]:
    seconds: int = order["seconds"]  # type: ignore[assignment]
    return {
        "seconds": seconds,
        "serial": order["order_serial"],
        "active": order["active"],
        "target": early_row["target"],
        "raw": list(early_row["raw"]),  # type: ignore[arg-type]
        "seconds_from_pressure": seconds - first_pressure,
        "seconds_earlier": None if first_redirect is None else first_redirect - seconds,
    }


def summarize(
    frames: Iterable[Mapping[str, object]],
    orders: Iterable[Mapping[str, object]],
    early: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Summarize first-pressure-to-first-redirect archer orders and substitution opportunities."""
    frames_by_seat = _collect_frames(frames)
    orders_by_seat, order_lookup = _collect_orders(orders)
    early_seats, early_by_seat = _collect_early(early)
    _verify_linkage(order_lookup, early_by_seat)

    results: list[dict[str, object]] = []
    for seat in sorted(set(frames_by_seat) | set(orders_by_seat) | early_seats):
        track = frames_by_seat.get(seat, [])
        seat_orders = orders_by_seat.get(seat, [])
        seat_early = early_by_seat.get(seat, {})

        samples = [f for f in track if f["kind"] == 2 and f["x"][11] == 0]  # type: ignore[index]
        first_press_frame = next(
            (f for f in samples if f["x"][7] >= MIN_ENEMY_SKIRM),  # type: ignore[index]
            None,
        )
        first_pressure: int | None = (
            None if first_press_frame is None else first_press_frame["seconds"]  # type: ignore[assignment]
        )
        pressure_target: int | None = (
            None if first_press_frame is None else first_press_frame["target"]  # type: ignore[assignment]
        )
        first_ratio: int | None = next(
            (
                f["seconds"]  # type: ignore[misc]
                for f in samples
                if f["x"][7] >= MIN_ENEMY_SKIRM  # type: ignore[index]
                and f["x"][2] >= MIN_OWN_ARCHER  # type: ignore[index]
                and 2 * f["x"][3] < f["x"][2]  # type: ignore[index]
            ),
            None,
        )
        redirect_events = [
            f
            for f in track
            if f["kind"] == 3
            and f["x"][11] == 0  # type: ignore[index]
            and f["count"] == 1
            and f["old"] == ARCHER
            and f["want"] == SKIRM
            and f["changed"] == 1
        ]
        first_redirect_frame = (
            None
            if first_pressure is None
            else next(
                (f for f in redirect_events if f["seconds"] >= first_pressure),  # type: ignore[operator]
                None,
            )
        )
        first_redirect: int | None = (
            None if first_redirect_frame is None else first_redirect_frame["seconds"]  # type: ignore[assignment]
        )
        redirect_target: int | None = (
            None if first_redirect_frame is None else first_redirect_frame["target"]  # type: ignore[assignment]
        )
        seconds_to_redirect = (
            None
            if first_pressure is None or first_redirect is None
            else first_redirect - first_pressure
        )

        blocker_counts = dict.fromkeys(BLOCKERS, 0)
        requests: list[dict[str, object]] = []
        original_opp: dict[str, object] | None = None
        lowered_wood_opp: dict[str, object] | None = None

        if first_pressure is None:
            end: int | None = None
            censored: bool | None = None
            window_order_count = 0
        else:
            end = first_redirect if first_redirect is not None else samples[-1]["seconds"]  # type: ignore[assignment]
            censored = first_redirect is None
            window_orders = [
                o
                for o in seat_orders
                if first_pressure <= o["seconds"] <= end  # type: ignore[operator]
            ]
            window_order_count = len(window_orders)
            redirected_seen = False

            for order in window_orders:
                if order["return_to"] != QUEUE_RETURN or order["original"] != ARCHER:
                    continue

                serial: int = order["order_serial"]  # type: ignore[assignment]
                early_row = seat_early.get(serial)
                blockers = _order_blockers(
                    order,
                    early_row,
                    pressure_target,  # type: ignore[arg-type]
                    redirected_seen,
                )
                for name in blockers:
                    blocker_counts[name] += 1

                requests.append(
                    {
                        "seconds": order["seconds"],
                        "serial": serial,
                        "active": order["active"],
                        "redirected": order["unit"] == SKIRM,
                        "target": None if early_row is None else early_row["target"],
                        "raw": None if early_row is None else list(early_row["raw"]),  # type: ignore[arg-type]
                        "blockers": blockers,
                    }
                )

                if order["unit"] == SKIRM:
                    redirected_seen = True
                    continue

                if early_row is not None and not _LOWERED_WOOD_DISQUALIFIERS.intersection(blockers):
                    if lowered_wood_opp is None:
                        lowered_wood_opp = _make_opportunity(
                            order, early_row, first_pressure, first_redirect
                        )
                    if original_opp is None and "reserve" not in blockers:
                        original_opp = _make_opportunity(
                            order, early_row, first_pressure, first_redirect
                        )

        results.append(
            {
                "seat": seat,
                "acted": False,
                "samples": len(samples),
                "first_pressure": first_pressure,
                "pressure_target": pressure_target,
                "first_ratio": first_ratio,
                "first_redirect": first_redirect,
                "redirect_target": redirect_target,
                "issued": len(redirect_events),
                "seconds_to_redirect": seconds_to_redirect,
                "end": end,
                "censored": censored,
                "orders": window_order_count,
                "archer_requests": len(requests),
                "blocker_counts": blocker_counts,
                "requests": requests,
                "opportunities": {
                    "original_reserve": original_opp,
                    "lowered_wood": lowered_wood_opp,
                },
            }
        )

    return results
