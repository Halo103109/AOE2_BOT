"""Minimal synthetic unit tests for tools.net_eco_mentor (no real archives)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import net_eco_mentor as mentor, net_eco_teacher
from training.economy import labels, policy


def _x(phase: int, villagers: int, food: int = 300, wood: int = 200, gold: int = 150) -> list[float]:
    return [int(i == phase) for i in range(5)] + [villagers / 40, food / 600, wood / 600, gold / 600, 1.0, 1, 0.5, 0.5]


def _view(age: int, tick: int, villagers: int, *, advancing: bool = False, hz: int = 2) -> SimpleNamespace:
    tc = SimpleNamespace(kind="town_center", finished=True, queue=("feudal",) if advancing else ())
    vils = [SimpleNamespace(kind="villager", finished=True, queue=()) for _ in range(villagers)]
    return SimpleNamespace(age=age, tick=tick, hz=hz, own=[tc, *vils], stock=(300, 200, 150, 0), limit=50, pop=villagers)


class NetEcoMentorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.history = [(1, 10, (81, 19, 0, 0)), (2, 24, (48, 33, 19, 0))]
        self.archer = [
            (1, 8, (81, 19, 0, 0)),    # DARK[1]
            (1, 12, (63, 37, 0, 0)),   # DARK[2]
            (2, 20, (43, 35, 22, 0)),  # exact L1=10 tie between FEUDAL[1] and FEUDAL[4]
            (2, 30, (48, 33, 19, 0)),  # FEUDAL[4]
        ]

    def test_records_reuses_allocations_and_filters_archer_source(self) -> None:
        raw = [
            {"source": "strategy-builder:other-plan", "age": 1, "workers": 6, "shares": [100, 0, 0, 0]},
            {"source": mentor.ARCHER_SOURCE, "age": 2, "workers": 24, "shares": [30, 49, 21, 0]},
            {"source": mentor.ARCHER_SOURCE, "age": 1, "workers": 10, "shares": [72, 28, 0, 0]},
        ]
        with (patch.object(labels, "allocations", return_value=self.history) as alloc,
              patch.object(net_eco_teacher, "examples", return_value=raw) as ex):
            got_hist, got_archer = mentor.records(Path("fake/labels.json"))
        alloc.assert_called_once_with(Path("fake/labels.json"))
        ex.assert_called_once_with(Path("fake/labels.json"))
        self.assertEqual(got_hist, self.history)
        self.assertEqual(got_archer, [(1, 10, (72, 28, 0, 0)), (2, 24, (30, 49, 21, 0))])

        for bad_raw in (
            [],
            [{"source": "strategy-builder:other", "age": 1, "workers": 10, "shares": [72, 28, 0, 0]}],
            [{"source": mentor.ARCHER_SOURCE, "age": 1, "workers": 10, "shares": [72, 28, 0, 0]}],
            [{"source": mentor.ARCHER_SOURCE, "age": 2, "workers": 20, "shares": [30, 49, 21, 0]}],
        ):
            with (patch.object(labels, "allocations", return_value=self.history),
                  patch.object(net_eco_teacher, "examples", return_value=bad_raw),
                  self.assertRaises(ValueError)):
                mentor.records("fake/labels.json")

    def test_t_and_h_choices_tiebreaks_and_inherited_call_cadence(self) -> None:
        self.assertNotIn("__call__", mentor.Mentor.__dict__)
        gov = SimpleNamespace(book={"labor": [[0, 0, 0, 0], [0, 0, 0, 0]]})

        # T matches exact argmax of labels.target(phase, x, history)
        t_bot = mentor.Mentor(gov, "T", self.history, self.archer)
        for phase, x in ((0, _x(0, 10, wood=20)), (1, _x(1, 14, food=100, wood=150)),
                         (2, _x(2, 18, wood=40)), (3, _x(3, 24, wood=200, gold=150, food=300)),
                         (4, _x(4, 34, wood=400, gold=200, food=300))):
            expected = max(range(5), key=labels.target(phase, x, self.history).__getitem__)
            self.assertEqual(t_bot.choose(phase, x), expected)

        # H: phase==2 uses 0; worker tie (10 vs 8/12) prefers fewer workers (8 -> DARK[1]);
        # L1 tie at (43,35,22,0) between FEUDAL[1] and FEUDAL[4] picks smaller index 1.
        h_bot = mentor.Mentor(gov, "H", self.history, self.archer)
        self.assertEqual(h_bot.choose(2, _x(2, 18)), 0)
        self.assertEqual(h_bot.choose(0, _x(0, 10)), 1)
        self.assertEqual(h_bot.choose(1, _x(1, 11)), 2)
        self.assertEqual(h_bot.choose(3, _x(3, 20)), 1)
        self.assertEqual(h_bot.choose(4, _x(4, 30)), 4)

        # Inherited Labor.__call__: 90s cadence, immediate phase-change switch, Castle handoff
        seen: list[list[list[int]]] = []
        h_bot.opening = lambda v: seen.append([list(r) for r in gov.book["labor"]]) or ("ok", v.age)
        orig_book = gov.book
        self.assertEqual(h_bot(_view(1, 0, 10)), ("ok", 1))          # t=0s, phase 0 -> DARK[1]
        self.assertEqual(h_bot(_view(1, 60, 11)), ("ok", 1))         # t=30s, same phase -> cached
        self.assertEqual(h_bot(_view(1, 180, 11)), ("ok", 1))        # t=90s -> re-evaluates (11 -> DARK[2])
        self.assertEqual(h_bot(_view(1, 200, 12, advancing=True)), ("ok", 1))  # phase 2 -> PROMOTION[0]
        self.assertEqual(h_bot(_view(2, 220, 20)), ("ok", 2))        # phase 3 -> FEUDAL[1]
        self.assertEqual(h_bot(_view(3, 240, 30)), ("ok", 3))        # Castle Age -> hands back control
        self.assertIs(gov.book, orig_book)
        self.assertEqual([entry["action"] for entry in h_bot.log], [1, 2, 0, 1])
        self.assertEqual(seen[0][0], list(policy.DARK[1]))
        self.assertEqual(seen[1][0], list(policy.DARK[1]))
        self.assertEqual(seen[2][0], list(policy.DARK[2]))
        self.assertEqual(seen[3][0], list(policy.PROMOTION[0]))
        self.assertEqual(seen[4][1], list(policy.FEUDAL[1]))
        self.assertEqual(seen[5], [[0, 0, 0, 0], [0, 0, 0, 0]])

    def test_rejects_invalid_arms_and_incomplete_tables(self) -> None:
        gov = SimpleNamespace(book={"labor": [[0, 0, 0, 0], [0, 0, 0, 0]]})
        for bad_arm in ("A", "B", "C", "D", "Immortal", "official", "", None):
            with self.subTest(arm=bad_arm), self.assertRaises(ValueError):
                mentor.Mentor(gov, bad_arm, self.history, self.archer)
        for bad_table in ([], [(1, 10, (72, 28, 0, 0))], [(1, 10, (50, 50, 0, 1)), (2, 20, (30, 50, 20, 0))]):
            with self.assertRaises(ValueError):
                mentor.Mentor(gov, "T", bad_table, self.archer)
            with self.assertRaises(ValueError):
                mentor.Mentor(gov, "H", self.history, bad_table)
        with self.assertRaises(ValueError):
            mentor.Mentor(gov, "H", self.history, [(1, 10, (72, 28, 0, 0)), (1, 10, (81, 19, 0, 0)),
                                                   (2, 20, (30, 49, 21, 0))])


if __name__ == "__main__":
    unittest.main()
