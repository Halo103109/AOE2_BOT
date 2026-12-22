"""Synthetic offline unit tests for tools.net_first_audit."""

from __future__ import annotations

import copy
import struct
import unittest

from tools import (
    net_dual_wire,
    net_early_per as early_per,
    net_early_wire,
    net_fire_wire,
    net_raid_wire,
    net_response,
    net_wire,
)
from tools.net_first_audit import BLOCKERS, summarize

BASE_RAW = [10, 2, 6, 4, 0, 0, 140, 60, 50, 12, 10, 6]
HOSTILE0_RAW = [10, 2, -1, -1, -1, -1, 140, 60, 50, 12, 10, 6]


def _frame_start(seat: int = 1, seconds: int = 3) -> dict[str, object]:
    return {
        "kind": 1,
        "seat": seat,
        "seconds": seconds,
        "target": -1,
        "ack": 2,
        "x": [-1] * 12,
        "scores": [-1] * 4,
        "first": -1,
        "win": -1,
        "old": -1,
        "want": -1,
        "changed": -1,
        "count": -1,
        "calls": -1,
        "changes": -1,
        "issued": -1,
        "issued_all": -1,
    }


def _frame_sample(
    seconds: int,
    calls: int,
    *,
    seat: int = 1,
    target: int = 2,
    own_archer: int = 10,
    own_skirm: int = 2,
    enemy_archer: int = 6,
    enemy_skirm: int = 4,
    age_flag: int = 0,
    changed: int = 0,
    changes: int = 0,
    issued: int = 0,
    issued_all: int = 0,
) -> dict[str, object]:
    return {
        "kind": 2,
        "seat": seat,
        "seconds": seconds,
        "target": target,
        "ack": 2,
        "x": [0, 0, own_archer, own_skirm, 0, 0, enemy_archer, enemy_skirm, 0, 0, 0, age_flag],
        "scores": [0, 0, 10, 20],
        "first": 15,
        "win": 15,
        "old": 4,
        "want": 7 if changed else 4,
        "changed": changed,
        "count": -1,
        "calls": calls,
        "changes": changes,
        "issued": issued,
        "issued_all": issued_all,
    }


def _frame_receipt(
    seconds: int,
    calls: int,
    *,
    seat: int = 1,
    target: int = 2,
    old: int = 4,
    want: int = 7,
    changed: int = 1,
    count: int = 1,
    age_flag: int = 0,
    changes: int = 1,
    issued: int = 1,
    issued_all: int = 1,
) -> dict[str, object]:
    return {
        "kind": 3,
        "seat": seat,
        "seconds": seconds,
        "target": target,
        "ack": 2,
        "x": [0, 0, 10, 2, 0, 0, 6, 4, 0, 0, 0, age_flag],
        "scores": [0, 0, 10, 20],
        "first": 15,
        "win": 15,
        "old": old,
        "want": want,
        "changed": changed,
        "count": count,
        "calls": calls,
        "changes": changes,
        "issued": issued,
        "issued_all": issued_all,
    }


def _order(
    seconds: int,
    serial: int,
    *,
    seat: int = 1,
    calls: int = 1,
    active: int = 0,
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
    argstate: int | None = None,
    with_escrow: bool = True,
    alt4: int = 1,
    alt7: int = 1,
    food_gate: int | None = None,
    wood_gate: int | None = None,
    default_flag: int = 1,
    alternate_flag: int = 0,
) -> dict[str, object]:
    row_dict: dict[str, object] = {
        "seat": seat,
        "seconds": seconds,
        "calls": calls,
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
    if with_escrow:
        row_dict.update(
            {
                "food_gate": int(food >= 75) if food_gate is None else food_gate,
                "wood_gate": int(wood >= 35) if wood_gate is None else wood_gate,
                "alt4": alt4,
                "alt7": alt7,
                "default_flag": default_flag,
                "alternate_flag": alternate_flag,
            }
        )
    return row_dict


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
    if raw is None:
        vals = list(BASE_RAW if hostile == 1 else HOSTILE0_RAW)
    else:
        vals = list(raw)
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
    calls: int = 1,
    active: int = 0,
    unit: int = 4,
    row: int = 15,
    ready4: int = 1,
    ready7: int = 1,
    can4: int = 1,
    can7: int = 1,
    alt4: int = 1,
    alt7: int = 1,
    with_escrow: bool = True,
    target: int = 2,
    hostile: int = 1,
    civ: int = 7,
    resume: int = 0,
    raw: list[int] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    if raw is None:
        vals = list(BASE_RAW if hostile == 1 else HOSTILE0_RAW)
    else:
        vals = list(raw)
    order = _order(
        seconds,
        serial,
        seat=seat,
        calls=calls,
        active=active,
        unit=unit,
        row=row,
        ready4=ready4,
        ready7=ready7,
        can4=can4,
        can7=can7,
        food=vals[6],
        wood=vals[7],
        gold=vals[8],
        with_escrow=with_escrow,
        alt4=alt4,
        alt7=alt7,
    )
    early = _early(
        seconds,
        serial,
        seat=seat,
        target=target,
        hostile=hostile,
        civ=civ,
        resume=resume,
        raw=vals,
    )
    return order, early


def _pack_dual_frame(f: dict[str, object]) -> bytes:
    base = struct.pack(
        "<33i",
        net_wire.HEAD,
        f["kind"],
        f["seat"],
        f["seconds"],
        f["target"],
        f["ack"],
        *f["x"],
        *f["scores"],
        f["first"],
        f["win"],
        f["old"],
        f["want"],
        f["changed"],
        f["count"],
        f["calls"],
        f["changes"],
        f["issued"],
        f["issued_all"],
        net_wire.TAIL,
    )
    extra = struct.pack("<34i", net_dual_wire.HEAD, *([0] * 32), net_dual_wire.TAIL)
    return base + extra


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
        order["food_gate"],
        order["wood_gate"],
        order["alt4"],
        order["alt7"],
        order["default_flag"],
        order["alternate_flag"],
        net_raid_wire.ALIGNED_ORDER + 1,
    )


class TestNetFirstAudit(unittest.TestCase):
    def test_empty_probe_only_and_untriggered(self) -> None:
        self.assertEqual(summarize([], [], []), [])

        # Probe-only / untriggered streams, including Castle-age pressure (x[11]=8) ignored.
        frames = [
            _frame_start(seat=3),
            _frame_sample(400, 1, seat=3, target=1, enemy_skirm=1, age_flag=0),
            _frame_sample(600, 2, seat=3, target=1, enemy_skirm=5, age_flag=8),
            _frame_receipt(600, 2, seat=3, target=1, age_flag=8),
            _frame_start(seat=1),
            _frame_sample(450, 1, seat=1, target=3, enemy_skirm=0, age_flag=0),
            # Redirect before any pressure does not trigger first_pressure.
            _frame_receipt(450, 1, seat=1, target=3, age_flag=0),
        ]
        o1, e1 = _pair(450, 1, seat=1, target=3)
        got = summarize(iter(frames), iter([o1]), iter([_probe(seat=1), e1, _probe(seat=5)]))
        self.assertEqual([r["seat"] for r in got], [1, 3, 5])

        for row in got:
            self.assertIs(row["acted"], False)
            self.assertIsNone(row["first_pressure"])
            self.assertIsNone(row["pressure_target"])
            self.assertIsNone(row["first_redirect"])
            self.assertIsNone(row["redirect_target"])
            self.assertIsNone(row["seconds_to_redirect"])
            self.assertIsNone(row["end"])
            self.assertIsNone(row["censored"])
            self.assertEqual(row["orders"], 0)
            self.assertEqual(row["archer_requests"], 0)
            self.assertEqual(row["requests"], [])
            self.assertEqual(row["blocker_counts"], dict.fromkeys(BLOCKERS, 0))
            self.assertEqual(row["opportunities"], {"original_reserve": None, "lowered_wood": None})

        self.assertEqual(got[0]["samples"], 1)
        self.assertEqual(got[0]["issued"], 1)
        self.assertEqual(got[1]["samples"], 1)
        self.assertEqual(got[1]["issued"], 0)
        self.assertEqual(got[2]["samples"], 0)
        self.assertEqual(got[2]["issued"], 0)

    def test_independent_blockers_and_controls_comparison(self) -> None:
        # First pressure at 941s (target=2), first redirect at 1098s (delay 157s).
        frames = [
            _frame_start(seat=1),
            _frame_sample(930, 1, enemy_skirm=1),  # before pressure
            _frame_sample(941, 2, enemy_skirm=2),  # first pressure!
            _frame_sample(1098, 3, enemy_skirm=6, changed=1, changes=1),
            _frame_receipt(1098, 3, changes=1, issued=1, issued_all=1),
        ]

        # Pre-window order (excluded from window, still validated).
        o0, e0 = _pair(940, 1, calls=1)
        # Worker order inside window (counted in orders, not archer_requests).
        o_worker = _order(945, 2, calls=2, return_to=6020, original=83, unit=83)
        # 950s: AB-NetH style escrow block: can7=0, alt7=1, plus unsampled -> independent blockers!
        o1, e1 = _pair(
            950,
            3,
            calls=2,
            can7=0,
            alt7=1,
            active=0,
            raw=[10, 0, 5, 4, 0, 0, 146, 94, 50, 12, 10, 6],
        )
        # 960s: multiple simultaneous blockers: site, default_permission, alt_permission,
        # reserve (food<75, wood<35), research_stock, unsampled, row, civ, target, own_army, enemy_skirm, cooldown.
        o2, e2 = _pair(
            960,
            4,
            calls=2,
            ready7=0,
            can4=0,
            alt4=0,
            active=0,
            row=14,
            civ=1,
            target=3,
            resume=970,
            raw=[3, 0, 5, 1, 0, 0, 70, 25, 40, 10, 8, 4],
        )
        # 980s: food=100, wood=26, gold=45 -> fails reserve (wood<35) & unsampled, passes lowered_wood!
        raw_low_wood = [12, 3, 6, 4, 0, 0, 100, 26, 45, 12, 10, 6]
        o3, e3 = _pair(980, 5, calls=2, active=0, raw=raw_low_wood)
        # 990s: second lowered_wood-only candidate (must NOT overwrite 980s).
        o4, e4 = _pair(990, 6, calls=2, active=1, raw=[12, 3, 6, 4, 0, 0, 105, 34, 45, 12, 10, 6])
        # 1010s: food=100, wood=35, gold=45 -> FIRST original_reserve candidate!
        raw_orig = [14, 3, 6, 5, 0, 0, 100, 35, 45, 12, 10, 6]
        o5, e5 = _pair(1010, 7, calls=2, active=0, raw=raw_orig)
        # 1040s: second original_reserve candidate (must NOT overwrite 1010s).
        o6, e6 = _pair(1040, 8, calls=2, active=1, raw=[15, 3, 6, 5, 0, 0, 150, 80, 70, 12, 10, 6])
        # 1098s: actual redirect order (unit=7).
        o7, e7 = _pair(1098, 9, calls=3, active=1, unit=7, raw=[16, 3, 6, 6, 0, 0, 160, 90, 80, 12, 10, 6])
        # Post-window order (excluded).
        o8, e8 = _pair(1099, 10, calls=3)

        orders = [o0, o_worker, o1, o2, o3, o4, o5, o6, o7, o8]
        early = [_probe(), e0, e1, e2, e3, e4, e5, e6, e7, e8]

        snap_frames = copy.deepcopy(frames)
        snap_orders = copy.deepcopy(orders)
        snap_early = copy.deepcopy(early)

        (res,) = summarize(frames, orders, early)
        self.assertEqual(frames, snap_frames)
        self.assertEqual(orders, snap_orders)
        self.assertEqual(early, snap_early)

        # Matches net_response.response counts and timing exactly.
        (ref,) = net_response.response(frames, orders)
        for key in (
            "seat",
            "samples",
            "first_pressure",
            "first_ratio",
            "first_redirect",
            "issued",
            "seconds_to_redirect",
            "end",
            "censored",
            "orders",
            "archer_requests",
        ):
            self.assertEqual(res[key], ref[key], msg=f"mismatch on {key}")

        self.assertIs(res["acted"], False)
        self.assertEqual(res["pressure_target"], 2)
        self.assertEqual(res["redirect_target"], 2)
        self.assertEqual(res["archer_requests"], 7)

        # Check independent blockers on each request.
        reqs = res["requests"]
        self.assertEqual(reqs[0]["blockers"], ["default_permission", "unsampled"])
        self.assertFalse(reqs[0]["redirected"])
        self.assertEqual(
            reqs[1]["blockers"],
            [
                "site",
                "default_permission",
                "alt_permission",
                "reserve",
                "research_stock",
                "unsampled",
                "row",
                "civ",
                "target",
                "own_army",
                "enemy_skirm",
                "cooldown",
            ],
        )
        self.assertEqual(reqs[2]["blockers"], ["reserve", "unsampled"])
        self.assertEqual(reqs[3]["blockers"], ["reserve"])
        self.assertEqual(reqs[4]["blockers"], ["unsampled"])
        self.assertEqual(reqs[5]["blockers"], [])
        self.assertEqual(reqs[6]["blockers"], ["redirected"])
        self.assertTrue(reqs[6]["redirected"])

        # Check diagnostic opportunity controls.
        self.assertEqual(
            res["opportunities"]["lowered_wood"],
            {
                "seconds": 980,
                "serial": 5,
                "active": 0,
                "target": 2,
                "raw": raw_low_wood,
                "seconds_from_pressure": 39,
                "seconds_earlier": 118,
            },
        )
        self.assertEqual(
            res["opportunities"]["original_reserve"],
            {
                "seconds": 1010,
                "serial": 7,
                "active": 0,
                "target": 2,
                "raw": raw_orig,
                "seconds_from_pressure": 69,
                "seconds_earlier": 88,
            },
        )
        # Mutating returned raw must not mutate inputs.
        res["requests"][2]["raw"][0] = 999
        res["opportunities"]["lowered_wood"]["raw"][0] = 888
        self.assertEqual(early[4]["raw"][0], 12)

    def test_censored_same_second_and_missing_records(self) -> None:
        # Seat 1: censored (no redirect), ends at last Feudal sample (600s);
        # includes order at exact first_pressure=500, missing early record, and lowered_wood-only opp.
        s1_frames = [
            _frame_start(seat=1),
            _frame_sample(500, 1, seat=1, target=2, enemy_skirm=2),
            _frame_sample(600, 2, seat=1, target=2, enemy_skirm=3),
            # Castle sample after 600s must not extend Feudal window end.
            _frame_sample(700, 3, seat=1, target=2, enemy_skirm=5, age_flag=8),
        ]
        s1_o_miss = _order(500, 1, seat=1, calls=1, food=60, wood=20, gold=30, with_escrow=False)
        s1_o_low, s1_e_low = _pair(
            520,
            2,
            seat=1,
            calls=1,
            with_escrow=False,
            raw=[25, 12, 4, 2, 0, 0, 100, 30, 45, 10, 8, 5],
        )
        s1_o_after, s1_e_after = _pair(601, 3, seat=1, calls=2, with_escrow=False)

        # Seat 2: same-second pressure, pre-redirect archer, redirect, and post-redirect archer at 500s!
        s2_frames = [
            _frame_start(seat=2),
            _frame_sample(500, 1, seat=2, target=1, enemy_skirm=2, changed=1, changes=1),
            _frame_receipt(500, 1, seat=2, target=1, changes=1, issued=1, issued_all=1),
        ]
        s2_o1, s2_e1 = _pair(500, 1, seat=2, calls=1, target=1, raw=[4, 1, 0, 2, 0, 0, 100, 35, 45, 5, 5, 2])
        s2_o2, s2_e2 = _pair(500, 2, seat=2, calls=1, target=1, unit=7, active=1)
        s2_o3, s2_e3 = _pair(500, 3, seat=2, calls=1, target=1, unit=4, active=0)

        # Seat 4: frames + redirect receipt, but NO orders at all (missing orders).
        s4_frames = [
            _frame_start(seat=4),
            _frame_sample(400, 1, seat=4, target=1, enemy_skirm=2, changed=1, changes=1),
            _frame_receipt(420, 1, seat=4, target=1, changes=1, issued=1, issued_all=1),
        ]

        # Seat 6: orders only, no frames or early.
        s6_o1 = _order(300, 1, seat=6, calls=0)

        # Interleave seats in arbitrary order.
        frames = [
            s4_frames[0], s2_frames[0], s1_frames[0],
            s1_frames[1], s4_frames[1], s2_frames[1],
            s2_frames[2], s4_frames[2], s1_frames[2], s1_frames[3],
        ]
        orders = [s6_o1, s2_o1, s1_o_miss, s2_o2, s1_o_low, s2_o3, s1_o_after]
        early = [_probe(seat=2), _probe(seat=1), s2_e1, s1_e_low, s2_e2, s2_e3, s1_e_after]

        got = summarize(frames, orders, early)
        self.assertEqual([r["seat"] for r in got], [1, 2, 4, 6])

        r1, r2, r4, r6 = got
        # Seat 1: censored with missing early on serial 1 and lowered_wood opportunity on serial 2.
        self.assertTrue(r1["censored"])
        self.assertEqual(r1["end"], 600)
        self.assertIsNone(r1["seconds_to_redirect"])
        self.assertEqual(r1["archer_requests"], 2)
        self.assertIsNone(r1["requests"][0]["target"])
        self.assertIsNone(r1["requests"][0]["raw"])
        self.assertEqual(r1["requests"][0]["blockers"], ["reserve", "research_stock", "unsampled", "missing_early"])
        self.assertIsNone(r1["opportunities"]["original_reserve"])
        self.assertEqual(
            r1["opportunities"]["lowered_wood"],
            {
                "seconds": 520,
                "serial": 2,
                "active": 0,
                "target": 2,
                "raw": [25, 12, 4, 2, 0, 0, 100, 30, 45, 10, 8, 5],
                "seconds_from_pressure": 20,
                "seconds_earlier": None,
            },
        )

        # Seat 2: same-second pre-redirect order wins with seconds_earlier=0; post-redirect blocked!
        self.assertFalse(r2["censored"])
        self.assertEqual(r2["seconds_to_redirect"], 0)
        self.assertEqual(r2["archer_requests"], 3)
        self.assertEqual(r2["requests"][1]["blockers"], ["redirected"])
        self.assertEqual(r2["requests"][2]["blockers"], ["unsampled", "post_redirect"])
        self.assertEqual(r2["opportunities"]["original_reserve"]["serial"], 1)
        self.assertEqual(r2["opportunities"]["original_reserve"]["seconds_earlier"], 0)
        self.assertEqual(r2["opportunities"]["lowered_wood"]["serial"], 1)
        self.assertEqual(r2["opportunities"]["lowered_wood"]["seconds_earlier"], 0)

        # Seat 4: missing orders.
        self.assertEqual(r4["seconds_to_redirect"], 20)
        self.assertEqual(r4["archer_requests"], 0)
        self.assertEqual(r4["requests"], [])
        self.assertEqual(r4["opportunities"], {"original_reserve": None, "lowered_wood": None})

        # Seat 6: orders only, untriggered.
        self.assertIsNone(r6["first_pressure"])
        self.assertEqual(r6["archer_requests"], 0)

    def test_target_changes_and_exact_boundaries(self) -> None:
        # Pressure starts on target=2 at 500s; later redirect happens on target=3 at 600s.
        frames = [
            _frame_start(seat=1),
            _frame_sample(500, 1, seat=1, target=2, enemy_skirm=2),
            _frame_sample(550, 2, seat=1, target=3, enemy_skirm=4),
            _frame_sample(600, 3, seat=1, target=3, enemy_skirm=4, changed=1, changes=1),
            _frame_receipt(600, 3, seat=1, target=3, changes=1, issued=1, issued_all=1),
        ]

        # Test every boundary failure before the first exact passer:
        pairs = [
            # Target changed to 3 (not pressure_target=2).
            _pair(510, 1, target=3),
            # Same target slot 2, but hostile=0 (ally/resigned).
            _pair(512, 2, target=2, hostile=0),
            # Own archer = 3 (< 4).
            _pair(514, 3, raw=[3, 0, 5, 2, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Own archer = 26 (> 25).
            _pair(516, 4, raw=[26, 0, 5, 2, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Own archer == 2 * own skirm (4 == 2*2, not strictly greater).
            _pair(518, 5, raw=[4, 2, 5, 2, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Own skirm = -1 (< 0).
            _pair(520, 6, raw=[4, -1, 5, 2, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Enemy skirm = 1 (< 2).
            _pair(522, 7, raw=[4, 1, 5, 1, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Food = 99 (< 100, even though >= 75).
            _pair(524, 8, raw=[4, 1, 5, 2, 0, 0, 99, 35, 45, 5, 5, 2]),
            # Wood = 25 (< 26).
            _pair(526, 9, raw=[4, 1, 5, 2, 0, 0, 100, 25, 45, 5, 5, 2]),
            # Gold = 44 (< 45).
            _pair(528, 10, raw=[4, 1, 5, 2, 0, 0, 100, 35, 44, 5, 5, 2]),
            # Cooldown: seconds=530 < resume=531.
            _pair(530, 11, resume=531, raw=[4, 1, 5, 2, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Non-Byzantines civ=8.
            _pair(532, 12, civ=8, raw=[4, 1, 5, 2, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Row != 15.
            _pair(534, 13, row=14, raw=[4, 1, 5, 2, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Exact boundary pass for lowered_wood: seconds==resume, own=(4,1), enemy=2, (100,26,45).
            _pair(540, 14, resume=540, raw=[4, 1, 0, 2, 0, 0, 100, 26, 45, 5, 5, 2]),
            # Exact upper-bound own archer pass for original_reserve: own=(25,12), (100,35,45).
            _pair(560, 15, resume=560, raw=[25, 12, 0, 2, 0, 0, 100, 35, 45, 5, 5, 2]),
            # Actual redirect at 600s on target 3.
            _pair(600, 16, calls=3, active=1, unit=7, target=3),
        ]
        orders = [o for o, _ in pairs]
        early = [_probe()] + [e for _, e in pairs]

        (res,) = summarize(frames, orders, early)
        self.assertEqual(res["pressure_target"], 2)
        self.assertEqual(res["redirect_target"], 3)
        self.assertEqual(res["seconds_to_redirect"], 100)
        self.assertEqual(res["requests"][0]["target"], 3)
        self.assertIn("target", res["requests"][0]["blockers"])
        self.assertIn("target", res["requests"][1]["blockers"])
        self.assertEqual(res["requests"][7]["blockers"], ["research_stock", "unsampled"])
        self.assertEqual(res["opportunities"]["lowered_wood"]["serial"], 14)
        self.assertEqual(res["opportunities"]["lowered_wood"]["seconds_earlier"], 60)
        self.assertEqual(res["opportunities"]["original_reserve"]["serial"], 15)
        self.assertEqual(res["opportunities"]["original_reserve"]["seconds_earlier"], 40)

    def test_wire_decode_and_split_integration(self) -> None:
        # Build real binary packets for two interleaved seats and run through wire decoders.
        f1_0 = _frame_start(seat=1)
        f2_0 = _frame_start(seat=2)
        f1_1 = _frame_sample(800, 1, seat=1, target=2, enemy_skirm=2)
        f2_1 = _frame_sample(810, 1, seat=2, target=1, enemy_skirm=3)
        f1_2 = _frame_sample(860, 2, seat=1, target=2, enemy_skirm=4, changed=1, changes=1)
        f1_3 = _frame_receipt(860, 2, seat=1, target=2, changes=1, issued=1, issued_all=1)

        o1_1, e1_1 = _pair(820, 1, seat=1, calls=1, target=2, raw=[12, 2, 4, 3, 0, 0, 110, 30, 50, 10, 8, 5])
        o2_1, e2_1 = _pair(825, 1, seat=2, calls=1, target=1, raw=[10, 1, 5, 3, 0, 0, 120, 40, 55, 10, 8, 5])
        o1_2, e1_2 = _pair(860, 2, seat=1, calls=2, target=2, unit=7, active=1)

        blob = b"".join(
            [
                _pack_dual_frame(f1_0),
                _pack_dual_frame(f2_0),
                _pack_early(_probe(seat=1)),
                _pack_early(_probe(seat=2)),
                _pack_dual_frame(f1_1),
                _pack_dual_frame(f2_1),
                _pack_early(e1_1),
                _pack_aligned_order(o1_1),
                _pack_early(e2_1),
                _pack_aligned_order(o2_1),
                _pack_dual_frame(f1_2),
                _pack_early(e1_2),
                _pack_aligned_order(o1_2),
                _pack_dual_frame(f1_3),
            ]
        )

        carry, early_rows = net_early_wire.split(blob)
        earlier, _, orders = net_raid_wire.split(carry)
        dual, _ = net_fire_wire.split(earlier)
        old, _ = net_dual_wire.split(dual)
        frames = net_wire.decode(old)

        got = summarize(frames, orders, early_rows)
        self.assertEqual([r["seat"] for r in got], [1, 2])
        self.assertEqual(got[0]["seconds_to_redirect"], 60)
        self.assertEqual(got[0]["opportunities"]["lowered_wood"]["seconds_earlier"], 40)
        self.assertIsNone(got[0]["opportunities"]["original_reserve"])

        self.assertTrue(got[1]["censored"])
        self.assertEqual(got[1]["end"], 810)
        # o2_1 is at 825s > end (810s), so outside seat 2's censored window!
        self.assertEqual(got[1]["archer_requests"], 0)
        self.assertIsNone(got[1]["opportunities"]["original_reserve"])

    def test_rejections(self) -> None:
        f0 = _frame_start()
        f1 = _frame_sample(500, 1, enemy_skirm=2)
        f2 = _frame_sample(560, 2, enemy_skirm=3, changed=1, changes=1)
        f3 = _frame_receipt(560, 2, changes=1, issued=1, issued_all=1)
        o1, e1 = _pair(520, 1, calls=1)
        o2, e2 = _pair(560, 2, calls=2, unit=7, active=1)

        # Container & item TypeErrors.
        for bad in ("bad", b"bad", {}, None, 42):
            with self.assertRaises(TypeError):
                summarize(bad, [], [])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                summarize([], bad, [])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                summarize([], [], bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            summarize(["x"], [], [])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            summarize([], ["x"], [])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            summarize([], [], ["x"])  # type: ignore[list-item]

        bad_cases: list[tuple[str, list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]] = [
            # Frame ordering, session, and field drift.
            ("dup_frame_start", [f0, f0], [], []),
            ("late_frame_start", [f1, f0], [], []),
            ("decreasing_frame_seconds", [f0, f2, f1], [], []),
            ("bad_frame_seat_0", [{**f0, "seat": 0}], [], []),
            ("bad_frame_seat_bool", [{**f0, "seat": True}], [], []),
            ("bad_frame_kind", [{**f0, "kind": 4}], [], []),
            ("bad_frame_ack", [{**f1, "ack": 1}], [], []),
            ("frame_target_self", [{**f1, "target": 1}], [], []),
            ("frame_x_len", [{**f1, "x": [0] * 11}], [], []),
            ("frame_x_high", [{**f1, "x": [0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0]}], [], []),
            ("frame_x_flag", [{**f1, "x": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]}], [], []),
            ("frame_x_bool", [{**f1, "x": [False] + [0] * 11}], [], []),
            ("frame_dup_k2_calls", [f0, f1, {**f2, "calls": 1}], [], []),
            ("frame_orphan_k3", [f0, f3], [], []),
            ("frame_mismatched_k3_calls", [f0, f1, f3], [], []),
            ("frame_dup_k3_receipt", [f0, f1, f2, f3, copy.deepcopy(f3)], [], []),
            ("frame_bad_counters", [f0, {**f1, "changes": 2}], [], []),
            ("frame_partial_counters", [f0, {k: v for k, v in f1.items() if k != "issued_all"}], [], []),
            ("frame_inconsistent_counters", [f0, {k: v for k, v in f1.items() if k not in ("calls", "changes", "issued", "issued_all")}, f2], [], []),
            ("frame_k3_bad_count", [f0, f1, f2, {**f3, "count": 2}], [], []),
            ("frame_k3_bool_changed", [f0, f1, f2, {**f3, "changed": True}], [], []),
            ("frame_k3_missing_want", [f0, f1, f2, {k: v for k, v in f3.items() if k != "want"}], [], []),
            # Order ordering, duplicates, and field drift.
            ("dup_order_serial", [], [o1, _order(525, 1)], []),
            ("decreasing_order_serial", [], [o2, o1], []),
            ("decreasing_order_seconds", [], [_order(520, 1), _order(519, 2)], []),
            ("zero_order_serial", [], [_order(520, 0)], []),
            ("negative_order_food", [], [_order(520, 1, food=-1)], []),
            ("bool_order_active", [], [{**o1, "active": True}], []),
            ("bad_order_unit_for_archer", [], [_order(520, 1, unit=93)], []),
            ("order_argstate_drift_archer", [], [_order(520, 1, unit=4, argstate=3)], []),
            ("order_argstate_drift_skirm", [], [_order(520, 1, unit=7, argstate=0)], []),
            ("order_decreasing_calls", [], [_order(520, 1, calls=2), _order(525, 2, calls=1)], []),
            ("order_partial_escrow", [], [{k: v for k, v in o1.items() if k != "alt7"}], []),
            ("order_mixed_aligned_legacy", [], [o1, _order(525, 2, with_escrow=False)], []),
            ("order_bad_alt7", [], [{**o1, "alt7": 2}], []),
            # Early ordering, duplicates, and field drift.
            ("dup_early_probe", [], [], [_probe(), _probe()]),
            ("late_early_probe", [], [o1], [e1, _probe(seconds=520)]),
            ("bad_early_probe_x", [], [], [{**_probe(), "x": [0] * 12}]),
            ("bad_early_probe_ack", [], [], [{**_probe(), "ack": 0}]),
            ("dup_early_serial", [], [o1, o2], [_probe(), e1, copy.deepcopy(e1)]),
            ("decreasing_early_serial", [], [o1, o2], [_probe(), e2, e1]),
            ("decreasing_early_seconds", [], [o1, o2], [_probe(seconds=600), e1]),
            ("early_missing_resume", [], [o1], [_probe(), {k: v for k, v in e1.items() if k != "resume"}]),
            ("early_negative_resume", [], [o1], [_probe(), {**e1, "resume": -1}]),
            ("early_x_drift", [], [o1], [_probe(), {**e1, "x": [0] * 12}]),
            ("early_hostile1_ack0", [], [o1], [_probe(), {**e1, "ack": 0}]),
            ("early_hostile0_ack2", [], [o1], [_probe(), {**_early(520, 1, hostile=0), "ack": 2}]),
            ("early_hostile0_enemy_nonzero", [], [o1], [_probe(), _early(520, 1, hostile=0, raw=BASE_RAW)]),
            ("early_hostile1_target_self", [], [o1], [_probe(), {**e1, "target": 1}]),
            ("early_reserved_without_valid", [], [o1], [_probe(), {**e1, "valid": 0, "reserved": 1}]),
            ("early_advice_without_reserved", [], [o1], [_probe(), {**e1, "valid": 1, "reserved": 0, "advice": 1}]),
            # Cross-stream early <-> order linkage mismatches.
            ("orphan_early", [], [], [_probe(), e1]),
            ("wrong_seat_early", [], [_order(520, 1, seat=2)], [_probe(seat=1), e1]),
            ("timestamp_mismatch", [], [o1], [_probe(), {**e1, "seconds": 521}]),
            ("non_queue_order_linked", [], [_order(520, 1, return_to=6802)], [_probe(), e1]),
            ("non_archer_original_linked", [], [_order(520, 1, original=7)], [_probe(), e1]),
            ("resource_mismatch", [], [o1], [_probe(), _early(520, 1, raw=[10, 2, 6, 4, 0, 0, 141, 60, 50, 12, 10, 6])]),
        ]

        for label, bad_frames, bad_orders, bad_early in bad_cases:
            with self.subTest(case=label), self.assertRaises(ValueError):
                summarize(bad_frames, bad_orders, bad_early)


if __name__ == "__main__":
    unittest.main()
