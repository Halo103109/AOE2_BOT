"""Offline unit tests for tools/net_expansion.py."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

from tools.net_expansion import summarize

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_067 = ROOT / "experiments" / "teachers" / "ab-net-067-arabia-01.json"
SAMPLE_066 = ROOT / "experiments" / "teachers" / "ab-net-066-arabia-01.json"

EXPECTED_KEYS = (
    "start_ms",
    "end_ms",
    "slot",
    "created",
    "civilian_change",
    "start_tc",
    "end_tc",
    "proxy_capacity",
    "created_ratio",
)


def _player(
    slot: int,
    *,
    villagers_created: object = 20,
    civilian_population: object = 20,
    town_center: object = 1,
    include_buildings: bool = True,
    buildings_override: object = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "slot": slot,
        "villagers_created": villagers_created,
        "civilian_population": civilian_population,
    }
    if buildings_override is not None:
        row["buildings"] = buildings_override
    elif include_buildings:
        row["buildings"] = {"town_center": town_center}
    return row


def _cp(world_ms: int, players: list[dict[str, object]], **extra: object) -> dict[str, object]:
    cp: dict[str, object] = {"world_ms": world_ms, "players": players}
    cp.update(extra)
    return cp


class NetExpansionTests(unittest.TestCase):
    def test_published_swapped_side_archive_067(self) -> None:
        doc = json.loads(SAMPLE_067.read_text(encoding="utf-8"))
        checkpoints = doc["checkpoints"]
        snapshot = deepcopy(checkpoints)

        rows = summarize(checkpoints)
        self.assertEqual(checkpoints, snapshot)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        self.assertEqual(len(rows), (len(checkpoints) - 1) * 2)

        idx = 0
        for cp0, cp1 in zip(checkpoints, checkpoints[1:]):
            dt_s = (cp1["world_ms"] - cp0["world_ms"]) / 1000.0
            p0_by_slot = {p["slot"]: p for p in cp0["players"]}
            p1_by_slot = {p["slot"]: p for p in cp1["players"]}
            for slot in sorted(p0_by_slot):
                row = rows[idx]
                idx += 1
                p0, p1 = p0_by_slot[slot], p1_by_slot[slot]
                tc0 = p0["buildings"]["town_center"]
                tc1 = p1["buildings"]["town_center"]
                created = p1["villagers_created"] - p0["villagers_created"]
                civ_change = p1["civilian_population"] - p0["civilian_population"]
                cap = dt_s * (tc0 + tc1) / 50.0

                self.assertEqual(tuple(row.keys()), EXPECTED_KEYS)
                self.assertEqual(row["start_ms"], cp0["world_ms"])
                self.assertEqual(row["end_ms"], cp1["world_ms"])
                self.assertEqual(row["slot"], slot)
                self.assertEqual(row["created"], created)
                self.assertEqual(row["civilian_change"], civ_change)
                self.assertEqual(row["start_tc"], tc0)
                self.assertEqual(row["end_tc"], tc1)
                self.assertAlmostEqual(row["proxy_capacity"], cap, places=9)
                self.assertAlmostEqual(row["created_ratio"], created / cap, places=9)

        # Spot-check Castle expansion segment [1466604, 1956270] on swapped seats.
        slot1_expand, slot2_expand = rows[4], rows[5]
        self.assertEqual((slot1_expand["slot"], slot1_expand["start_tc"], slot1_expand["end_tc"]), (1, 1, 3))
        self.assertEqual((slot2_expand["slot"], slot2_expand["start_tc"], slot2_expand["end_tc"]), (2, 1, 4))
        self.assertEqual((slot1_expand["created"], slot2_expand["created"]), (34, 37))

    def test_published_archive_066_preserves_ratio_above_one(self) -> None:
        checkpoints = json.loads(SAMPLE_066.read_text(encoding="utf-8"))["checkpoints"]
        rows = summarize(checkpoints)

        # Interval [1467680, 1957931] slot 1: 1->3 TC, 42 created vs ~39.22 proxy capacity.
        slot1_boom = rows[-2]
        self.assertEqual(slot1_boom["slot"], 1)
        self.assertEqual((slot1_boom["start_tc"], slot1_boom["end_tc"]), (1, 3))
        self.assertEqual(slot1_boom["created"], 42)
        expected_cap = (1957931 - 1467680) / 1000.0 * (1 + 3) / 50.0
        self.assertAlmostEqual(slot1_boom["proxy_capacity"], expected_cap, places=9)
        self.assertGreater(slot1_boom["created_ratio"], 1.0)
        self.assertAlmostEqual(slot1_boom["created_ratio"], 42 / expected_cap, places=9)

    def test_synthetic_multiplayer_alignment_zero_tc_and_unclamped_ratio(self) -> None:
        # Three non-contiguous seats in shuffled order across checkpoints.
        cps = [
            _cp(
                100_000,
                [
                    _player(8, villagers_created=10, civilian_population=10, town_center=0),
                    _player(2, villagers_created=20, civilian_population=20, town_center=1),
                    _player(5, villagers_created=30.0, civilian_population=28.0, town_center=2.0),
                ],
            ),
            _cp(
                200_000,
                [
                    _player(5, villagers_created=30.0, civilian_population=25.0, town_center=1.0),
                    _player(8, villagers_created=10, civilian_population=8, town_center=0),
                    _player(2, villagers_created=30, civilian_population=29, town_center=3),
                ],
            ),
        ]

        rows = summarize(cps)
        self.assertEqual([r["slot"] for r in rows], [2, 5, 8])

        # Slot 2: 100s * (1 + 3) / 50 = 8.0 capacity, 10 created -> ratio 1.25 (not clamped).
        self.assertEqual(rows[0]["start_tc"], 1)
        self.assertEqual(rows[0]["end_tc"], 3)
        self.assertEqual(rows[0]["created"], 10)
        self.assertEqual(rows[0]["civilian_change"], 9)
        self.assertAlmostEqual(rows[0]["proxy_capacity"], 8.0, places=9)
        self.assertAlmostEqual(rows[0]["created_ratio"], 1.25, places=9)

        # Slot 5: TC count decreases 2 -> 1 (allowed), 0 created -> ratio 0.0.
        self.assertEqual((rows[1]["start_tc"], rows[1]["end_tc"]), (2, 1))
        self.assertEqual(rows[1]["created"], 0)
        self.assertEqual(rows[1]["civilian_change"], -3)
        self.assertAlmostEqual(rows[1]["proxy_capacity"], 6.0, places=9)
        self.assertEqual(rows[1]["created_ratio"], 0.0)

        # Slot 8: 0 -> 0 TC -> proxy_capacity 0.0, created_ratio None (invalid denominator).
        self.assertEqual((rows[2]["start_tc"], rows[2]["end_tc"]), (0, 0))
        self.assertEqual(rows[2]["created"], 0)
        self.assertEqual(rows[2]["civilian_change"], -2)
        self.assertEqual(rows[2]["proxy_capacity"], 0.0)
        self.assertIsNone(rows[2]["created_ratio"])

    def test_missing_inputs_return_none_without_imputation(self) -> None:
        cps = [
            _cp(
                0,
                [
                    _player(1, villagers_created=20, civilian_population=20, town_center=1),
                    _player(2, villagers_created=None, civilian_population=20, town_center=1),
                ],
            ),
            _cp(
                50_000,
                [
                    _player(1, villagers_created=22, civilian_population=22, include_buildings=False),
                    _player(2, villagers_created=24, civilian_population=None, town_center=3),
                ],
            ),
            _cp(
                100_000,
                [
                    _player(1, villagers_created=25, civilian_population=25, buildings_override={}),
                    _player(2, villagers_created=28, civilian_population=28, town_center=None),
                ],
            ),
        ]

        rows = summarize(cps)
        # Interval 0, slot 1: missing end buildings -> end_tc/capacity/ratio None.
        self.assertEqual(rows[0]["created"], 2)
        self.assertEqual(rows[0]["start_tc"], 1)
        self.assertIsNone(rows[0]["end_tc"])
        self.assertIsNone(rows[0]["proxy_capacity"])
        self.assertIsNone(rows[0]["created_ratio"])

        # Interval 0, slot 2: TCs present (cap = 50 * 4 / 50 = 4.0), created missing -> ratio None.
        self.assertIsNone(rows[1]["created"])
        self.assertIsNone(rows[1]["civilian_change"])
        self.assertAlmostEqual(rows[1]["proxy_capacity"], 4.0, places=9)
        self.assertIsNone(rows[1]["created_ratio"])

        # Interval 1, slot 1: both endpoints missing town_center (no cross-checkpoint fill).
        self.assertIsNone(rows[2]["start_tc"])
        self.assertIsNone(rows[2]["end_tc"])
        self.assertIsNone(rows[2]["proxy_capacity"])
        self.assertIsNone(rows[2]["created_ratio"])

        # Interval 1, slot 2: created present, end_tc explicitly None -> capacity/ratio None.
        self.assertEqual(rows[3]["created"], 4)
        self.assertEqual(rows[3]["start_tc"], 3)
        self.assertIsNone(rows[3]["end_tc"])
        self.assertIsNone(rows[3]["proxy_capacity"])
        self.assertIsNone(rows[3]["created_ratio"])

    def test_validation_rejects_negative_booleans_and_bad_structures(self) -> None:
        for bad_tc in (-1, -0.5, 1.5, float("nan"), float("inf")):
            with self.subTest(bad_tc=bad_tc):
                cps = [_cp(0, [_player(1, town_center=bad_tc)]), _cp(50_000, [_player(1)])]
                with self.assertRaises(ValueError):
                    summarize(cps)

        for bad_tc in (True, False, "1", [1]):
            with self.subTest(bad_tc_type=bad_tc):
                cps = [_cp(0, [_player(1, town_center=bad_tc)]), _cp(50_000, [_player(1)])]
                with self.assertRaises(TypeError):
                    summarize(cps)

        for bad_buildings in ([], "tc", True, 1):
            with self.subTest(bad_buildings=bad_buildings):
                cps = [
                    _cp(0, [_player(1, buildings_override=bad_buildings)]),
                    _cp(50_000, [_player(1)]),
                ]
                with self.assertRaises(TypeError):
                    summarize(cps)

        # Reject negative/boolean villager counters and upstream tempo/pressure violations.
        with self.assertRaises(ValueError):
            summarize([_cp(0, [_player(1, villagers_created=-1)]), _cp(50_000, [_player(1)])])
        with self.assertRaises(TypeError):
            summarize([_cp(0, [_player(1, villagers_created=True)]), _cp(50_000, [_player(1)])])
        with self.assertRaises(ValueError):
            summarize([_cp(0, [_player(1, civilian_population=-2)]), _cp(50_000, [_player(1)])])
        with self.assertRaises(TypeError):
            summarize([_cp(0, [_player(1, civilian_population=False)]), _cp(50_000, [_player(1)])])
        with self.assertRaises(ValueError):
            summarize([_cp(0, [_player(1, villagers_created=25)]), _cp(50_000, [_player(1, villagers_created=24)])])
        with self.assertRaises(ValueError):
            summarize([_cp(50_000, [_player(1)]), _cp(50_000, [_player(1)])])
        with self.assertRaises(ValueError):
            summarize([_cp(0, [_player(1)], replay_used=True), _cp(50_000, [_player(1)], replay_used=True)])


if __name__ == "__main__":
    unittest.main()
