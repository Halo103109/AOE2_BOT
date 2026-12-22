"""Unit tests for tools.net_risk_frontier (synthetic values only)."""

from fractions import Fraction
import math
import random
import unittest

from tools.net_risk_frontier import segments


def seg(low, high, *best):
    return {"low": low, "high": high, "best": list(best)}


class NetRiskFrontierTests(unittest.TestCase):
    def test_unequal_segments_and_dominated_plan(self):
        # boom 10-10p, mixed 8-2p, guard 5+2p cross at 1/4 and 3/4; idle never leads.
        quiet = {"guard": 5, "idle": 1, "mixed": 8.0, "boom": 10}
        raid = {"guard": 7, "idle": 2, "mixed": 6.0, "boom": 0}
        before = dict(quiet), dict(raid)
        expected = [seg(0.0, 0.25, "boom"), seg(0.25, 0.75, "mixed"), seg(0.75, 1.0, "guard")]
        self.assertEqual(segments(quiet, raid), expected)
        self.assertEqual(segments(quiet, dict(reversed(raid.items()))), expected)
        self.assertEqual((quiet, raid), before)
        # An off-grid crossing: 1-p against 2p.
        self.assertEqual(segments({"a": 1, "b": 0}, {"a": 0, "b": 2}),
                         [seg(0.0, 1 / 3, "a"), seg(1 / 3, 1.0, "b")])

    def test_ties(self):
        # Coincident lines stay together, sorted, on either side of a crossing.
        self.assertEqual(segments({"b": 2, "a": 2.0, "d": 0, "c": 0}, {"b": 0, "a": 0, "d": 2, "c": 2}),
                         [seg(0.0, 0.5, "a", "b"), seg(0.5, 1.0, "c", "d")])
        # Ties only at p=0, only at p=1, or touching the peak at one interior point.
        self.assertEqual(segments({"a": 1, "b": 1}, {"a": 0, "b": 2}), [seg(0.0, 1.0, "b")])
        self.assertEqual(segments({"a": 1, "b": 0}, {"a": 2, "b": 2}), [seg(0.0, 1.0, "a")])
        self.assertEqual(segments({"a": 2, "b": 0, "touch": 1}, {"a": 0, "b": 2, "touch": 1}),
                         [seg(0.0, 0.5, "a"), seg(0.5, 1.0, "b")])
        self.assertEqual(segments({"only": -3}, {"only": -0.0}), [seg(0.0, 1.0, "only")])

    def test_exact_arithmetic(self):
        # Equal once rounded to float, yet different as integers.
        self.assertEqual(segments({"a": 10**18, "b": 10**18 + 1}, {"a": 0, "b": 0}), [seg(0.0, 1.0, "b")])
        self.assertEqual(segments({"a": 1e308, "b": -1e308}, {"a": -1e308, "b": 1e308}),
                         [seg(0.0, 0.5, "a"), seg(0.5, 1.0, "b")])
        # The crossing at 1/(1+10**400) rounds to 0.0, leaving no visible width.
        self.assertEqual(segments({"a": 1, "b": 0}, {"a": 0, "b": 10**400}), [seg(0.0, 1.0, "b")])

    def test_matches_direct_evaluation(self):
        rng = random.Random(54)
        for _ in range(300):
            names = "abcdef"[:rng.randint(1, 6)]
            quiet, raid = ({n: rng.randint(-6, 6) for n in names} for _ in range(2))
            rows = segments(quiet, raid)
            self.assertEqual([0.0] + [r["high"] for r in rows], [r["low"] for r in rows] + [1.0])
            self.assertTrue(all(x["best"] != y["best"] for x, y in zip(rows, rows[1:])))
            for row in rows:
                low, high = Fraction(row["low"]), Fraction(row["high"])
                self.assertLess(low, high)
                for part in (Fraction(1, 97), Fraction(1, 2), Fraction(96, 97)):
                    p = low + (high - low) * part
                    means = {n: (1 - p) * quiet[n] + p * raid[n] for n in names}
                    self.assertEqual(row["best"], [n for n in names if means[n] == max(means.values())])

    def test_rejects_invalid_input(self):
        good = {"a": 1}
        bad = [None, {}, [], [("a", 1)], {"": 1}, {" ": 1}, {1: 1}, {None: 1}, {"b": 1}, {"a": 1, "b": 1}]
        bad += [{"a": v} for v in (True, False, None, "1", 1j, Fraction(1), math.nan, math.inf, -math.inf)]
        for value in bad:
            for args in ((value, good), (good, value)):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    segments(*args)


if __name__ == "__main__":
    unittest.main()
