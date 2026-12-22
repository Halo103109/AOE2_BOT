"""Synthetic offline unit tests for tools.net_wave_audit."""

from __future__ import annotations

import copy
import unittest

from tools import net_early_per as early_per, net_early_wire, net_raid_wire
from tools.net_wave_audit import STAGES, summarize

BASE_RAW = [10, 2, 6, 4, 0, 0, 140, 60, 50, 12, 10, 6]


def _order(
    seconds: int,
    serial: int,
    *,
    seat: int = 1,
    return_to: int = 6782,
    original: int = 4,
    unit: int = 4,
    row: int = 15,
    ready4: int = 1,
    ready7: int = 1,
    can4: int = 1,
    can7: int = 1,
    food: int = 140,
    wood: int = 60,
    gold: int = 50,
    active: int = 0,
    argstate: int | None = None,
) -> dict[str, object]:
    return {
        "seat": seat,
        "seconds": seconds,
        "calls": 1,
        "active": active,
        "return_to": return_to,
        "unit": unit,
        "row": row,
        "original": original,
        "argstate": (3 if unit == 7 else 0) if argstate is None else argstate,
        "queue_length": 0,
        "ready4": ready4,
        "ready7": ready7,
        "can4": can4,
        "can7": can7,
        "food": food,
        "wood": wood,
        "gold": gold,
        "enemy4": 6,
        "enemy7": 4,
        "own4": 10,
        "own7": 2,
        "order_serial": serial,
    }


def _probe(seat: int = 1, seconds: int = 3) -> dict[str, object]:
    return {
        "seat": seat,
        "seconds": seconds,
        "kind": 0,
        "serial": 0,
        "target": -1,
        "hostile": -1,
        "civ": -1,
        "resume": -1,
        "valid": -1,
        "reserved": -1,
        "advice": -1,
        "raw": [-1] * 12,
        "ack": 2,
        "x": list(early_per.PROBE),
        "scores": [0, 0, 0, 1],
    }


def _early(
    seconds: int,
    serial: int,
    *,
    seat: int = 1,
    target: int = 2,
    hostile: int = 1,
    civ: int = 7,
    resume: int = 0,
    valid: int = 0,
    reserved: int = 0,
    advice: int = 0,
    raw: list[int] | None = None,
) -> dict[str, object]:
    vals = list(BASE_RAW if raw is None else raw)
    return {
        "seat": seat,
        "seconds": seconds,
        "kind": 1,
        "serial": serial,
        "target": target,
        "hostile": hostile,
        "civ": civ,
        "resume": resume,
        "valid": valid,
        "reserved": reserved,
        "advice": advice,
        "raw": vals,
        "ack": 2 if hostile == 1 else 0,
        "x": net_early_wire.derive(vals),
        "scores": [0, 0, 0, 1],
    }


def _pair(
    seconds: int,
    serial: int,
    *,
    seat: int = 1,
    unit: int = 4,
    row: int = 15,
    ready4: int = 1,
    ready7: int = 1,
    can4: int = 1,
    can7: int = 1,
    target: int = 2,
    hostile: int = 1,
    civ: int = 7,
    raw: list[int] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    vals = list(BASE_RAW if raw is None else raw)
    order = _order(
        seconds,
        serial,
        seat=seat,
        unit=unit,
        row=row,
        ready4=ready4,
        ready7=ready7,
        can4=can4,
        can7=can7,
        food=vals[6],
        wood=vals[7],
        gold=vals[8],
    )
    early = _early(
        seconds,
        serial,
        seat=seat,
        target=target,
        hostile=hostile,
        civ=civ,
        raw=vals,
    )
    return order, early


def _pack_early(row: dict[str, object]) -> bytes:
    return net_early_wire.SIZE.pack(
        early_per.HEAD,
        row["seat"],
        row["seconds"],
        row["kind"],
        row["serial"],
        row["target"],
        row["hostile"],
        row["civ"],
        row["resume"],
        row["valid"],
        row["reserved"],
        row["advice"],
        *row["raw"],
        row["ack"],
        *row["x"],
        *row["scores"],
        early_per.HEAD + 1,
    )


def _pack_aligned_order(order: dict[str, object]) -> bytes:
    return net_raid_wire.FORMAT[net_raid_wire.ALIGNED_ORDER].pack(
        net_raid_wire.ALIGNED_ORDER,
        order["seat"],
        order["seconds"],
        order["calls"],
        order["active"],
        order["return_to"],
        order["unit"],
        order["row"],
        order["original"],
        order["argstate"],
        order["queue_length"],
        order["ready4"],
        order["ready7"],
        order["can4"],
        order["can7"],
        order["food"],
        order["wood"],
        order["gold"],
        order["enemy4"],
        order["enemy7"],
        order["own4"],
        order["own7"],
        order["order_serial"],
        int(order["food"] >= 75),
        int(order["wood"] >= 35),
        1,
        1,
        1,
        0,
        net_raid_wire.ALIGNED_ORDER + 1,
    )


class TestNetWaveAudit(unittest.TestCase):
    def test_empty_and_probe_only(self) -> None:
        self.assertEqual(summarize([], []), [])
        self.assertEqual(
            summarize(iter(()), iter((_probe(seat=3),))),
            [{"seat": 3, "windows": 0, "counts": dict.fromkeys(STAGES, 0), "opportunities": []}],
        )

    def test_stage_hierarchy_and_first_opportunity_per_window(self) -> None:
        # One window [100, 145) with orders failing at each stage in order, plus two full passers.
        raw_low_stock = [10, 2, 6, 4, 0, 0, 124, 60, 50, 12, 10, 6]
        raw_bad_own = [4, 2, 6, 4, 0, 0, 125, 52, 45, 12, 10, 6]
        raw_low_enemy = [10, 2, 6, 1, 0, 0, 125, 52, 45, 12, 10, 6]
        raw_untruncated = [19, 9, 6, 18, 0, 0, 125, 52, 45, 12, 10, 6]
        raw_second_pass = [20, 8, 6, 2, 0, 0, 130, 55, 45, 12, 10, 6]

        pairs = [
            _pair(100, 1, unit=7, target=2),  # anchor
            _pair(109, 2),  # fail delay (9 < 10)
            _pair(110, 3, ready4=0),  # fail trainable (ready4)
            _pair(110, 4, ready7=0),  # fail trainable (ready7)
            _pair(110, 5, can4=0),  # fail trainable (can4)
            _pair(110, 6, can7=0),  # fail trainable (can7)
            _pair(111, 7, raw=raw_low_stock),  # fail stock (food 124 < 125)
            _pair(112, 8, raw=raw_bad_own),  # fail own_army (4 not > 2*2)
            _pair(113, 9, raw=raw_low_enemy),  # fail enemy_target (ss=1 < 2)
            _pair(114, 10, hostile=0),  # fail enemy_target (hostile=0)
            _pair(115, 11, target=3),  # fail enemy_target (different target)
            _pair(116, 12, civ=1),  # fail civ
            _pair(117, 13, row=14),  # fail row
            _pair(118, 14, raw=raw_untruncated),  # FIRST passer (untruncated 19 > 18)
            _pair(144, 15, raw=raw_second_pass),  # SECOND passer in same window (upper bound 144 < 145)
            _pair(145, 16, raw=raw_second_pass),  # outside [100, 145)
        ]
        orders = [o for o, _ in pairs]
        early = [_probe()] + [e for _, e in pairs]
        snap_orders = copy.deepcopy(orders)
        snap_early = copy.deepcopy(early)

        got = summarize(orders, early)
        self.assertEqual(orders, snap_orders)
        self.assertEqual(early, snap_early)

        self.assertEqual(len(got), 1)
        seat_res = got[0]
        self.assertEqual(seat_res["seat"], 1)
        self.assertEqual(seat_res["windows"], 1)
        self.assertEqual(tuple(seat_res["counts"].keys()), STAGES)
        self.assertEqual(
            seat_res["counts"],
            {
                "cooldown": 14,
                "delay": 13,
                "trainable": 9,
                "stock": 8,
                "own_army": 7,
                "enemy_target": 4,
                "civ": 3,
                "row": 2,
            },
        )
        self.assertEqual(
            seat_res["opportunities"],
            [
                {
                    "seconds": 118,
                    "serial": 14,
                    "anchor": 100,
                    "delay": 18,
                    "raw": raw_untruncated,
                    "target": 2,
                }
            ],
        )
        # Mutating returned raw must not mutate inputs.
        seat_res["opportunities"][0]["raw"][0] = 999
        self.assertEqual(early[14]["raw"][0], 19)

    def test_boundaries_stock_own_army_same_second_and_missing_records(self) -> None:
        # Same-second pre-anchor order (serial 2) must not be counted in anchor (serial 3);
        # same-second post-anchor order (serial 4) enters cooldown with delay=0 and fails delay.
        o1 = _order(50, 1, return_to=6020, original=83, unit=83)  # worker order ignored
        o2, e2 = _pair(200, 2, unit=4)  # same second BEFORE redirect
        o3, e3 = _pair(200, 3, unit=7, target=4)  # window 1 [200, 245)
        o4, e4 = _pair(200, 4, unit=4, target=4)  # same second AFTER redirect -> cooldown only
        o4b = _order(205, 5, return_to=6802, original=4, unit=7)  # non-6782 order must not alter window
        o4c = _order(206, 6, return_to=6782, original=7, unit=7)  # non-archer original must not alter window
        o5 = _order(210, 7, unit=4)  # missing early record -> skipped
        o6, e6 = _pair(210, 8, target=4, raw=[4, 1, 0, 2, 0, 0, 125, 51, 45, 5, 5, 2])  # wood=51 fails
        o7, e7 = _pair(210, 9, target=4, raw=[4, 1, 0, 2, 0, 0, 125, 52, 44, 5, 5, 2])  # gold=44 fails
        o8, e8 = _pair(210, 10, target=4, raw=[3, 0, 0, 2, 0, 0, 125, 52, 45, 5, 5, 2])  # own_arch=3 fails
        o9, e9 = _pair(210, 11, target=4, raw=[4, -1, 0, 2, 0, 0, 125, 52, 45, 5, 5, 2])  # own_skirm=-1 fails
        o10, e10 = _pair(210, 12, target=4, raw=[4, 1, 0, 2, 0, 0, 125, 52, 45, 5, 5, 2])  # exact min passes
        o11, e11 = _pair(210, 13, target=4, raw=[5, 1, 0, 3, 0, 0, 125, 52, 45, 5, 5, 2])  # same-second 2nd pass

        # Window 2 [300, 345): anchor has NO early -> target unknown -> reject window pass.
        o12 = _order(300, 14, unit=7)  # no early for anchor!
        o13, e13 = _pair(320, 15, target=4)  # passes up to own_army, fails enemy_target

        # Window 3 [400, 445): anchor has early with hostile=0 -> target unknown -> reject window pass.
        o14, e14 = _pair(400, 16, unit=7, hostile=0, target=-1)
        o15, e15 = _pair(420, 17, target=4)  # fails enemy_target

        # Window 4 [500, 545): upper bound exact pass at delay=44, next at delay=45 excluded.
        o16, e16 = _pair(500, 18, unit=7, target=4)
        o17, e17 = _pair(544, 19, target=4)
        o18, e18 = _pair(545, 20, target=4)

        orders = [o1, o2, o3, o4, o4b, o4c, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18]
        early = [_probe(), e2, e3, e4, e6, e7, e8, e9, e10, e11, e13, e14, e15, e16, e17, e18]

        (res,) = summarize(orders, early)
        self.assertEqual(res["windows"], 4)
        self.assertEqual(
            res["counts"],
            {
                "cooldown": 10,  # o4, o6, o7, o8, o9, o10, o11, o13, o15, o17
                "delay": 9,  # minus o4
                "trainable": 9,
                "stock": 7,  # minus o6 (wood), o7 (gold)
                "own_army": 5,  # minus o8 (own<4), o9 (own_skirm=-1)
                "enemy_target": 3,  # minus o13 (no anchor early), o15 (anchor hostile=0)
                "civ": 3,
                "row": 3,
            },
        )
        self.assertEqual(
            [(op["anchor"], op["seconds"], op["serial"], op["delay"], op["target"]) for op in res["opportunities"]],
            [(200, 210, 12, 10, 4), (500, 544, 19, 44, 4)],
        )

    def test_interleaved_seats_sorted_output_and_missing_seat_early(self) -> None:
        # Seat 6 has early+opportunity; seat 2 has orders only (no early); seat 4 has window with no pass.
        s6_a, s6_ea = _pair(100, 1, seat=6, unit=7, target=2)
        s4_a, s4_ea = _pair(90, 1, seat=4, unit=7, target=6)
        s2_a = _order(80, 1, seat=2, unit=7)
        s6_b, s6_eb = _pair(115, 2, seat=6, unit=4, target=2)
        s4_b, s4_eb = _pair(105, 2, seat=4, unit=4, target=2)  # wrong target vs seat 4's anchor target 6
        s2_b = _order(95, 2, seat=2, unit=4)

        orders = [s6_a, s4_a, s2_a, s6_b, s4_b, s2_b]
        early = [_probe(seat=6, seconds=2), _probe(seat=4, seconds=3), s4_ea, s6_ea, s6_eb, s4_eb]

        got = summarize(orders, early)
        self.assertEqual([r["seat"] for r in got], [2, 4, 6])
        self.assertEqual(got[0]["windows"], 1)
        self.assertEqual(got[0]["counts"], dict.fromkeys(STAGES, 0))
        self.assertEqual(got[0]["opportunities"], [])

        self.assertEqual(got[1]["windows"], 1)
        self.assertEqual(got[1]["counts"]["own_army"], 1)
        self.assertEqual(got[1]["counts"]["enemy_target"], 0)
        self.assertEqual(got[1]["opportunities"], [])

        self.assertEqual(got[2]["windows"], 1)
        self.assertEqual(got[2]["counts"]["row"], 1)
        self.assertEqual(len(got[2]["opportunities"]), 1)
        self.assertEqual(got[2]["opportunities"][0]["target"], 2)

    def test_wire_split_integration(self) -> None:
        p = _probe(seat=2, seconds=3)
        o1, e1 = _pair(1000, 1, seat=2, unit=7, target=1)
        o2, e2 = _pair(1012, 2, seat=2, unit=4, target=1, raw=[18, 8, 5, 16, 0, 0, 150, 70, 60, 14, 10, 7])
        blob = _pack_early(p) + _pack_early(e1) + _pack_aligned_order(o1) + _pack_early(e2) + _pack_aligned_order(o2)
        carry, early_rows = net_early_wire.split(blob)
        _, _, orders = net_raid_wire.split(carry)

        (res,) = summarize(orders, early_rows)
        self.assertEqual(res["seat"], 2)
        self.assertEqual(res["windows"], 1)
        self.assertEqual(res["counts"], dict.fromkeys(STAGES, 1))
        self.assertEqual(
            res["opportunities"],
            [
                {
                    "seconds": 1012,
                    "serial": 2,
                    "anchor": 1000,
                    "delay": 12,
                    "raw": [18, 8, 5, 16, 0, 0, 150, 70, 60, 14, 10, 7],
                    "target": 1,
                }
            ],
        )

    def test_rejections(self) -> None:
        o1, e1 = _pair(100, 1, unit=7, target=2)
        o2, e2 = _pair(115, 2, unit=4, target=2)

        # Wrong container / item types.
        for bad in ("bad", b"bad", {}, None, 42):
            with self.assertRaises(TypeError):
                summarize(bad, [])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                summarize([], bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            summarize(["not-a-dict"], [])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            summarize([], ["not-a-dict"])  # type: ignore[list-item]

        bad_cases: list[tuple[str, list[dict[str, object]], list[dict[str, object]]]] = [
            # Duplicate / out-of-order orders.
            ("dup_order_serial", [o1, _order(105, 1)], []),
            ("decreasing_order_serial", [o2, o1], []),
            ("decreasing_order_seconds", [_order(100, 1), _order(99, 2)], []),
            ("zero_order_serial", [_order(100, 0)], []),
            ("negative_order_seconds", [_order(-1, 1)], []),
            # Duplicate / out-of-order early rows.
            ("dup_probe", [o1], [_probe(), _probe()]),
            ("late_probe", [o1], [e1, _probe(seconds=100)]),
            ("bad_probe_serial", [], [{**_probe(), "serial": 1}]),
            ("dup_early_serial", [o1, o2], [_probe(), e1, copy.deepcopy(e1)]),
            ("decreasing_early_serial", [o1, o2], [_probe(), e2, e1]),
            ("decreasing_early_seconds", [o1, o2], [_probe(seconds=200), e1]),
            ("decreasing_early_kind1_seconds", [o1, o2], [_probe(), e1, {**e2, "seconds": 99}]),
            ("negative_probe_seconds", [], [_probe(seconds=-1)]),
            ("bad_early_kind", [o1], [{**e1, "kind": 2}]),
            ("zero_early_kind1_serial", [o1], [{**e1, "serial": 0}]),
            ("bool_seconds_order", [{**o1, "seconds": True}], []),
            ("bool_serial_order", [{**o1, "order_serial": True}], []),
            ("bool_food_order", [{**o1, "food": True}], []),
            ("bool_civ_early", [o1], [_probe(), {**e1, "civ": True}]),
            # Early linkage mismatches.
            ("orphan_early", [], [_probe(), e1]),
            ("wrong_seat_early", [_order(100, 1, seat=2)], [_probe(seat=1), e1]),
            ("timestamp_mismatch", [o1], [_probe(), {**e1, "seconds": 101}]),
            ("non_queue_return_to", [_order(100, 1, return_to=6802)], [_probe(), e1]),
            ("non_archer_original", [_order(100, 1, original=7)], [_probe(), e1]),
            ("resource_mismatch", [o1], [_probe(), {**e1, "raw": [10, 2, 6, 4, 0, 0, 141, 60, 50, 12, 10, 6]}]),
            # Invalid booleans (Python bool or out-of-range int).
            ("bool_ready4", [{**o1, "ready4": True}], []),
            ("bool_can7", [{**o1, "can7": False}], []),
            ("int2_ready7", [{**o1, "ready7": 2}], []),
            ("neg_can4", [{**o1, "can4": -1}], []),
            ("bool_active", [{**o1, "active": True}], []),
            ("bool_hostile", [o1], [_probe(), {**e1, "hostile": True}]),
            ("int2_hostile", [o1], [_probe(), {**e1, "hostile": 2}]),
            ("bool_valid", [o1], [_probe(), {**e1, "valid": False}]),
            ("int2_advice", [o1], [_probe(), {**e1, "advice": 2}]),
            # Invalid seats & targets.
            ("seat_0_order", [{**o1, "seat": 0}], []),
            ("seat_9_order", [{**o1, "seat": 9}], []),
            ("seat_bool_order", [{**o1, "seat": True}], []),
            ("seat_0_early", [], [{**_probe(), "seat": 0}]),
            ("seat_9_early", [], [{**_probe(), "seat": 9}]),
            ("hostile_target_self", [o1], [_probe(), {**e1, "target": 1}]),
            ("hostile_target_0", [o1], [_probe(), {**e1, "target": 0}]),
            ("hostile_target_9", [o1], [_probe(), {**e1, "target": 9}]),
            ("hostile_target_bool", [o1], [_probe(), {**e1, "target": True}]),
            # Malformed raw or missing fields.
            ("short_raw", [o1], [_probe(), {**e1, "raw": BASE_RAW[:-1]}]),
            ("bool_in_raw", [o1], [_probe(), {**e1, "raw": [True, *BASE_RAW[1:]]}]),
            ("negative_resume", [o1], [_probe(), {**e1, "resume": -1}]),
            ("missing_order_field", [{k: v for k, v in o1.items() if k != "row"}], []),
            ("missing_early_field", [o1], [_probe(), {k: v for k, v in e1.items() if k != "civ"}]),
        ]

        for label, bad_orders, bad_early in bad_cases:
            with self.subTest(case=label), self.assertRaises(ValueError):
                summarize(bad_orders, bad_early)


if __name__ == "__main__":
    unittest.main()
