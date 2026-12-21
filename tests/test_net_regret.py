"""Unit tests for tools.net_regret.breakdown."""

from __future__ import annotations

import copy
import json
import unittest

from tools.net_regret import breakdown


def _x(castle: int = 8, count: int = 0, up: int = 0) -> list[int]:
    return [count] * 8 + [up, up, up, castle]


class NetRegretTests(unittest.TestCase):
    def test_empty_and_json_safe(self) -> None:
        out = breakdown([], (), [])
        zero = {"n": 0, "exact": 0, "optimal": 0, "regret_sum": 0, "regret_max": 0}
        self.assertEqual(
            out,
            {**zero, "confusion": [[0] * 4 for _ in range(4)], "per_class": [dict(zero) for _ in range(4)]},
        )
        self.assertEqual(len({id(r) for r in out["confusion"]}), 4)
        self.assertEqual(json.loads(json.dumps(out)), out)

    def test_castle_feudal_ties_regret_and_immutability(self) -> None:
        xs = [_x(8, 15, 8), tuple(_x(8, 0, 0)), _x(0, 5, 0), _x(0, 1, 8), _x(8, 7, 0)]
        teacher = [
            [100, 90, 80, 70],   # castle: t=0, m=0 -> exact, r=0
            (50, 10, 50, 0),     # castle: t tie (0,2)->0, m=2 -> optimal only, r=0
            [999, 40, 20, 10],   # feudal: col0 masked; t=1, m tie (1,3)->1 -> exact
            [999, 10, 50, 20],   # feudal: col0 masked; t=2, m=3 -> r=30
            [8, 5, 20, 1],       # castle: t=2, m=0 -> r=12
        ]
        scores = ([9, 1, 2, 3], [1, 0, 9, 0], [999, 5, 4, 5], [999, 1, 2, 9], [9, 0, 1, 0])
        snap = copy.deepcopy((xs, teacher, scores))
        out = breakdown(xs, teacher, scores)
        self.assertEqual((xs, teacher, scores), snap)
        self.assertEqual(out, {
            "n": 5, "exact": 2, "optimal": 3, "regret_sum": 42, "regret_max": 30,
            "confusion": [[1, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]],
            "per_class": [
                {"n": 2, "exact": 1, "optimal": 2, "regret_sum": 0, "regret_max": 0},
                {"n": 1, "exact": 1, "optimal": 1, "regret_sum": 0, "regret_max": 0},
                {"n": 2, "exact": 0, "optimal": 0, "regret_sum": 42, "regret_max": 30},
                {"n": 0, "exact": 0, "optimal": 0, "regret_sum": 0, "regret_max": 0},
            ],
        })
        self.assertEqual(json.loads(json.dumps(out)), out)

    def test_negative_and_large_integers(self) -> None:
        big = 10**30
        out = breakdown(
            [_x(8), _x(0)],
            [[-big, -big - 5, -big - 9, -big - 1], [big, -big, big, -big]],
            [[-big - 9, -big - 9, -big, -big - 9], [big, -big, -big - 1, -big]],
        )
        self.assertEqual(out["regret_sum"], 2 * big + 9)
        self.assertEqual(out["regret_max"], 2 * big)
        self.assertEqual(out["confusion"][0][2], 1)
        self.assertEqual(out["confusion"][2][1], 1)
        self.assertEqual(json.loads(json.dumps(out)), out)

    def test_rejects_bad_types_bools_lengths_and_ranges(self) -> None:
        x1, s1 = [_x(8)], [[1, 2, 3, 4]]
        bad_types = (
            ("bad", s1, s1), (x1, {0: s1[0]}, s1), (x1, s1, (r for r in s1)),
            (["0" * 12], s1, s1), (x1, [None], s1), (x1, s1, [{0: 1}]),
            ([[True] + [0] * 11], s1, s1), ([[0] * 8 + [False, 0, 0, 8]], s1, s1),
            ([[0.0] + [0] * 11], s1, s1), ([_x(0)], [[False, 1, 2, 3]], s1),
            ([_x(0)], s1, [[True, 1, 2, 3]]), (x1, [[1, 2.0, 3, 4]], s1),
            (x1, s1, [[1, 2, "3", 4]]),
        )
        for args in bad_types:
            with self.subTest(args=args), self.assertRaises(TypeError):
                breakdown(*args)
        bad_vals = (
            (x1, [], s1), (x1, s1, s1 + s1), ([[0] * 11], s1, s1), ([[0] * 13], s1, s1),
            (x1, [[1, 2, 3]], s1), (x1, s1, [[1, 2, 3, 4, 5]]),
            ([[-1] + [0] * 11], s1, s1), ([[16] + [0] * 11], s1, s1),
            ([[0] * 8 + [1, 0, 0, 8]], s1, s1), ([[0] * 8 + [0, 0, 0, 4]], s1, s1),
        )
        for args in bad_vals:
            with self.subTest(args=args), self.assertRaises(ValueError):
                breakdown(*args)


if __name__ == "__main__":
    unittest.main()
