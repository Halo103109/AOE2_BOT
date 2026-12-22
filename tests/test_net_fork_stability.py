"""Unit tests for tools.net_fork_stability."""

from __future__ import annotations

import copy
import unittest

from tools.net_fork_stability import summarize


class NetForkStabilityTest(unittest.TestCase):
    def test_equal_group_weight_counts_and_invariance(self):
        votes = [
            [False, False, False], [True, True, True], [True, False, False],
            [True, False, True], [False, False, False], [True, True, True],
        ]
        groups = ["s1", "s1", "s1", "s2", "s3", "s3"]
        snap_v, snap_g = copy.deepcopy(votes), list(groups)
        got = summarize(votes, groups)
        self.assertEqual(got, {"orders": 6, "groups": 3, "unanimous_bow": 2, "unanimous_skirm": 2,
                               "split_orders": 2, "split_groups": 2, "mean_disagreement": 8 / 27})
        self.assertTrue(all(type(got[k]) is int for k in got if k != "mean_disagreement"))
        self.assertIs(type(got["mean_disagreement"]), float)
        self.assertEqual((votes, groups), (snap_v, snap_g))
        self.assertEqual(summarize([list(reversed(r)) for r in reversed(votes)], list(reversed(groups))), got)

    def test_unanimous_and_all_six_split_patterns(self):
        self.assertEqual(summarize([[False, False, False], [True, True, True]], ["s1", "s2"]),
                         {"orders": 2, "groups": 2, "unanimous_bow": 1, "unanimous_skirm": 1,
                          "split_orders": 0, "split_groups": 0, "mean_disagreement": 0.0})
        splits = [[True, False, False], [False, True, False], [False, False, True],
                  [False, True, True], [True, False, True], [True, True, False]]
        self.assertEqual(summarize(splits, ["s1"] * 6),
                         {"orders": 6, "groups": 1, "unanimous_bow": 0, "unanimous_skirm": 0,
                          "split_orders": 6, "split_groups": 1, "mean_disagreement": 2 / 3})

    def test_rejects_empty_invalid_and_mismatched_inputs(self):
        ok = [False, False, False]
        cases = [
            ([], []), ([ok], ["s1", "s2"]), ([ok, ok], ["s1"]),
            (None, ["s1"]), ((ok,), ["s1"]), ([ok], ("s1",)), ([ok], "s1"),
            ([[]], ["s1"]), ([[True, False]], ["s1"]), ([[True, False, True, False]], ["s1"]),
            ([(True, False, True)], ["s1"]), ([None], ["s1"]), ([ok, [1, 1, 1]], ["s1", "s2"]),
            ([[0, 0, 0]], ["s1"]), ([[True, False, None]], ["s1"]), ([[True, False, "True"]], ["s1"]),
            ([ok], [""]), ([ok], ["   "]), ([ok], [None]), ([ok], [751000]), ([ok], [True]),
        ]
        for bad_votes, bad_groups in cases:
            with self.subTest(votes=bad_votes, groups=bad_groups), self.assertRaises(ValueError):
                summarize(bad_votes, bad_groups)


if __name__ == "__main__":
    unittest.main()
