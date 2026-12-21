"""Offline unit tests for tools/net_pressure.py."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

from tools.net_pressure import summarize

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "experiments" / "teachers" / "ab-net-066-arabia-01.json"

EXPECTED_KEYS = (
    "start_ms",
    "end_ms",
    "slot",
    "civilian_change",
    "created",
    "unexplained",
    "lost",
    "killed",
    "idle_s",
)


def _player(
    slot: int,
    *,
    civilian_population: int | float | None = 20,
    villagers_created: int | float | None = 20,
    lost_to_players: int | None = 0,
    kills_vs_players: int | None = 0,
    villager_idle_seconds: int | float | None = 0.0,
) -> dict[str, object]:
    return {
        "slot": slot,
        "civilian_population": civilian_population,
        "villagers_created": villagers_created,
        "lost_to_players": lost_to_players,
        "kills_vs_players": kills_vs_players,
        "villager_idle_seconds": villager_idle_seconds,
    }


def _cp(world_ms: int, players: list[dict[str, object]], **extra: object) -> dict[str, object]:
    cp: dict[str, object] = {"world_ms": world_ms, "players": players}
    cp.update(extra)
    return cp


class NetPressureTests(unittest.TestCase):
    def test_published_ab_net_066_segments_and_first_last_reconciliation(self) -> None:
        doc = json.loads(SAMPLE.read_text(encoding="utf-8"))
        checkpoints = doc["checkpoints"]
        snapshot = deepcopy(checkpoints)

        rows = summarize(checkpoints)
        self.assertEqual(checkpoints, snapshot)
        encoded = json.dumps(rows, allow_nan=False)
        self.assertEqual(json.loads(encoded), rows)

        self.assertEqual(len(rows), (len(checkpoints) - 1) * 2)
        for row in rows:
            self.assertEqual(tuple(row.keys()), EXPECTED_KEYS)

        # Spot-check the heaviest pressure segment (slot 2 in [1467680, 1957931]).
        slot2_last = rows[-1]
        self.assertEqual(slot2_last["start_ms"], 1467680)
        self.assertEqual(slot2_last["end_ms"], 1957931)
        self.assertEqual(slot2_last["slot"], 2)
        self.assertEqual(slot2_last["civilian_change"], -3)
        self.assertEqual(slot2_last["created"], 18)
        self.assertEqual(slot2_last["unexplained"], 21)
        self.assertEqual(slot2_last["lost"], 47)
        self.assertEqual(slot2_last["killed"], 5)
        self.assertAlmostEqual(slot2_last["idle_s"], 103.396, places=6)

        # First-to-last reconciliation: sum of segments matches [first, last] and archive delta.
        span_rows = summarize([checkpoints[0], checkpoints[-1]])
        first_by_slot = {p["slot"]: p for p in checkpoints[0]["players"]}
        last_by_slot = {p["slot"]: p for p in checkpoints[-1]["players"]}

        for span in span_rows:
            slot = span["slot"]
            slot_rows = [r for r in rows if r["slot"] == slot]
            p0, p1 = first_by_slot[slot], last_by_slot[slot]

            civ_total = p1["civilian_population"] - p0["civilian_population"]
            created_total = p1["villagers_created"] - p0["villagers_created"]
            unexplained_total = created_total - civ_total
            lost_total = p1["lost_to_players"] - p0["lost_to_players"]
            killed_total = p1["kills_vs_players"] - p0["kills_vs_players"]
            idle_total = p1["villager_idle_seconds"] - p0["villager_idle_seconds"]

            self.assertEqual(sum(r["civilian_change"] for r in slot_rows), civ_total)
            self.assertEqual(span["civilian_change"], civ_total)
            self.assertEqual(sum(r["created"] for r in slot_rows), created_total)
            self.assertEqual(span["created"], created_total)
            self.assertEqual(sum(r["unexplained"] for r in slot_rows), unexplained_total)
            self.assertEqual(span["unexplained"], unexplained_total)
            self.assertEqual(sum(r["lost"] for r in slot_rows), lost_total)
            self.assertEqual(span["lost"], lost_total)
            self.assertEqual(sum(r["killed"] for r in slot_rows), killed_total)
            self.assertEqual(span["killed"], killed_total)
            self.assertAlmostEqual(sum(r["idle_s"] for r in slot_rows), idle_total, places=9)
            self.assertAlmostEqual(span["idle_s"], idle_total, places=9)

    def test_synthetic_multiplayer_shuffled_rows_and_signed_unexplained(self) -> None:
        # Three non-contiguous seats in different shuffled orders across checkpoints.
        cps = [
            _cp(
                60_000,
                [
                    _player(8, civilian_population=15.0, villagers_created=15.0, lost_to_players=1, kills_vs_players=0, villager_idle_seconds=2.5),
                    _player(2, civilian_population=20, villagers_created=20, lost_to_players=0, kills_vs_players=2, villager_idle_seconds=0),
                    _player(5, civilian_population=18, villagers_created=19, lost_to_players=2, kills_vs_players=1, villager_idle_seconds=5.0),
                ],
            ),
            _cp(
                120_000,
                [
                    _player(5, civilian_population=24, villagers_created=22, lost_to_players=2, kills_vs_players=4, villager_idle_seconds=5.0),
                    _player(8, civilian_population=12.0, villagers_created=18.0, lost_to_players=5, kills_vs_players=1, villager_idle_seconds=14.25),
                    _player(2, civilian_population=25, villagers_created=25, lost_to_players=1, kills_vs_players=5, villager_idle_seconds=1.5),
                ],
            ),
        ]

        rows = summarize(cps)
        self.assertEqual([r["slot"] for r in rows], [2, 5, 8])

        # Slot 2: balanced growth.
        self.assertEqual(
            rows[0],
            {
                "start_ms": 60_000,
                "end_ms": 120_000,
                "slot": 2,
                "civilian_change": 5,
                "created": 5,
                "unexplained": 0,
                "lost": 1,
                "killed": 3,
                "idle_s": 1.5,
            },
        )
        # Slot 5: civilian_population grew faster than villagers_created -> negative unexplained.
        self.assertEqual(
            rows[1],
            {
                "start_ms": 60_000,
                "end_ms": 120_000,
                "slot": 5,
                "civilian_change": 6,
                "created": 3,
                "unexplained": -3,
                "lost": 0,
                "killed": 3,
                "idle_s": 0.0,
            },
        )
        # Slot 8: civilian_population dropped while creating villagers -> positive unexplained.
        self.assertEqual(
            rows[2],
            {
                "start_ms": 60_000,
                "end_ms": 120_000,
                "slot": 8,
                "civilian_change": -3,
                "created": 3,
                "unexplained": 6,
                "lost": 4,
                "killed": 1,
                "idle_s": 11.75,
            },
        )

    def test_missing_optional_metrics_return_none_without_imputation(self) -> None:
        cps = [
            _cp(
                0,
                [
                    _player(1, civilian_population=20, villagers_created=20, lost_to_players=0, kills_vs_players=1, villager_idle_seconds=10.0),
                    _player(2, civilian_population=20, villagers_created=20, lost_to_players=0, kills_vs_players=1, villager_idle_seconds=5.0),
                ],
            ),
            _cp(
                60_000,
                [
                    {"slot": 1, "civilian_population": 24, "villagers_created": None},
                    _player(2, civilian_population=None, villagers_created=26, lost_to_players=2, kills_vs_players=3, villager_idle_seconds=8.5),
                ],
            ),
            _cp(
                120_000,
                [
                    _player(1, civilian_population=30, villagers_created=30, lost_to_players=3, kills_vs_players=4, villager_idle_seconds=25.0),
                    _player(2, civilian_population=28, villagers_created=30, lost_to_players=2, kills_vs_players=5, villager_idle_seconds=10.0),
                ],
            ),
        ]

        rows = summarize(cps)
        # Interval 0, slot 1: civilian_change present, created/combat/idle missing.
        self.assertEqual(
            rows[0],
            {
                "start_ms": 0,
                "end_ms": 60_000,
                "slot": 1,
                "civilian_change": 4,
                "created": None,
                "unexplained": None,
                "lost": None,
                "killed": None,
                "idle_s": None,
            },
        )
        # Interval 0, slot 2: created/combat/idle present, civilian_population missing -> unexplained is None.
        self.assertEqual(
            rows[1],
            {
                "start_ms": 0,
                "end_ms": 60_000,
                "slot": 2,
                "civilian_change": None,
                "created": 6,
                "unexplained": None,
                "lost": 2,
                "killed": 2,
                "idle_s": 3.5,
            },
        )
        # Interval 1, slot 1: middle missing values are not interpolated across checkpoints.
        self.assertEqual(
            rows[2],
            {
                "start_ms": 60_000,
                "end_ms": 120_000,
                "slot": 1,
                "civilian_change": 6,
                "created": None,
                "unexplained": None,
                "lost": None,
                "killed": None,
                "idle_s": None,
            },
        )
        self.assertIn('"unexplained": null', json.dumps(rows, allow_nan=False))

    def test_cumulative_decrease_and_strict_validation_errors(self) -> None:
        # Cumulative counters decreasing must raise ValueError (adjacent and across None gap).
        decrease_cases = [
            ("villagers_created", 20, 19),
            ("lost_to_players", 5, 4),
            ("kills_vs_players", 7, 6),
            ("villager_idle_seconds", 12.5, 12.0),
        ]
        for field, v0, v1 in decrease_cases:
            with self.subTest(field=field, mode="adjacent"):
                cps = [_cp(0, [_player(1, **{field: v0})]), _cp(60_000, [_player(1, **{field: v1})])]
                with self.assertRaises(ValueError):
                    summarize(cps)
            with self.subTest(field=field, mode="across_none_gap"):
                cps = [
                    _cp(0, [_player(1, **{field: v0})]),
                    _cp(60_000, [_player(1, **{field: None})]),
                    _cp(120_000, [_player(1, **{field: v1})]),
                ]
                with self.assertRaises(ValueError):
                    summarize(cps)

        # Invalid field values and tempo validation passthrough.
        with self.assertRaises(ValueError):
            summarize([_cp(0, [_player(1, civilian_population=-1)]), _cp(60_000, [_player(1)])])
        with self.assertRaises(ValueError):
            summarize([_cp(0, [_player(1, civilian_population=1.5)]), _cp(60_000, [_player(1)])])
        with self.assertRaises(TypeError):
            summarize([_cp(0, [_player(1, villager_idle_seconds=True)]), _cp(60_000, [_player(1)])])
        with self.assertRaises(ValueError):
            summarize([_cp(0, [_player(1, villager_idle_seconds=float("nan"))]), _cp(60_000, [_player(1)])])
        with self.assertRaises(ValueError):
            summarize([_cp(0, [_player(1)], replay_used=True), _cp(60_000, [_player(1)], replay_used=True)])
        with self.assertRaises(ValueError):
            summarize([_cp(60_000, [_player(1)]), _cp(60_000, [_player(1)])])


if __name__ == "__main__":
    unittest.main()
