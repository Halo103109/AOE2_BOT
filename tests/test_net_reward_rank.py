"""Unit tests for tools.net_reward_rank (synthetic rows only)."""

from __future__ import annotations

import copy
import json
import unittest

from tools.net_reward_rank import summarize


def _row(score, reference, group="g1", **extra):
    return {"group": group, "score": score, "reference": reference, **extra}


class NetRewardRankTests(unittest.TestCase):
    def test_multi_action_ties(self):
        # 3-way top-score tie, all suboptimal (miss + ambiguous).
        three_way = _row(
            {"a": 5, "b": 5, "c": 5, "d": 1},
            {"a": 10, "b": 4, "c": 1, "d": 12},
            group="g1",
        )
        self.assertEqual(
            summarize([three_way]),
            {
                "rows": 1,
                "groups": 1,
                "ties": 1,
                "misses": 1,
                "ambiguous": 1,
                "regret": 7.0,
                "optimistic": 2.0,
                "pessimistic": 11.0,
            },
        )
        # 2-way tie includes a reference-optimal action (not a miss, still ambiguous).
        partial_hit = _row({"a": 2, "b": 2}, {"a": 10, "b": 4}, group="g2")
        # 2-way tie with equal suboptimal reference (miss, not ambiguous).
        flat_tie = _row(
            {"a": 2, "b": 2, "c": 0}, {"a": 4, "b": 4, "c": 10}, group="g3"
        )
        # Tie only among non-top actions is neither tie nor ambiguous.
        lower_tie = _row(
            {"a": 9, "b": 1, "c": 1}, {"a": 10, "b": 0, "c": 5}, group="g4"
        )
        self.assertEqual(
            summarize([partial_hit, flat_tie, lower_tie]),
            {
                "rows": 3,
                "groups": 3,
                "ties": 2,
                "misses": 1,
                "ambiguous": 1,
                "regret": 3.0,
                "optimistic": 2.0,
                "pessimistic": 4.0,
            },
        )

    def test_different_legal_action_sets(self):
        rows = [
            _row({"bow": 1, "skirm": 2}, {"bow": 5, "skirm": 3}, group="arabia"),
            _row(
                {"scout": -1, "spear": -5, "wall": -3},
                {"scout": -10, "spear": -2, "wall": -4},
                group="arabia",
            ),
            _row(
                {"boom": 4, "push": 4, "raid": 1, "castle": 0},
                {"boom": 8, "push": 2, "raid": 8, "castle": 1},
                group="arena",
            ),
        ]
        # arabia: row1=(2,2,2), row2=(8,8,8) -> mean=(5,5,5)
        # arena:  row3=(3,0,6) -> equal-weight group mean=(4,2.5,5.5)
        self.assertEqual(
            summarize(rows),
            {
                "rows": 3,
                "groups": 2,
                "ties": 1,
                "misses": 2,
                "ambiguous": 1,
                "regret": 4.0,
                "optimistic": 2.5,
                "pessimistic": 5.5,
            },
        )

    def test_group_equal_weighting(self):
        rows = [
            _row({"a": 2, "b": 1}, {"a": 10, "b": 0}, group="heavy"),
            _row({"a": 2, "b": 1}, {"a": 10, "b": 0}, group="heavy"),
            _row({"a": 2, "b": 1}, {"a": 10, "b": 0}, group="heavy"),
            _row({"a": 1, "b": 2}, {"a": 10, "b": 2}, group="light"),
        ]
        # Row-weighted regret would be 2.0; group-equal-weighted is (0 + 8) / 2 = 4.0.
        self.assertEqual(
            summarize(rows),
            {
                "rows": 4,
                "groups": 2,
                "ties": 0,
                "misses": 1,
                "ambiguous": 0,
                "regret": 4.0,
                "optimistic": 4.0,
                "pessimistic": 4.0,
            },
        )

    def test_zeros_and_exact_cancellation(self):
        rows = [
            _row({"a": 0, "b": -0.0}, {"a": 0.0, "b": 0}, group="z1"),
            _row({"a": 1, "b": 1.0, "c": 1.0}, {"a": 0.1, "b": 0.1, "c": 0.1}, group="z2"),
        ]
        res = summarize(rows)
        self.assertEqual(
            res,
            {
                "rows": 2,
                "groups": 2,
                "ties": 2,
                "misses": 0,
                "ambiguous": 0,
                "regret": 0.0,
                "optimistic": 0.0,
                "pessimistic": 0.0,
            },
        )
        self.assertEqual(json.loads(json.dumps(res, allow_nan=False)), res)

    def test_order_invariance_and_extra_keys(self):
        rows = [
            _row({"a": 1, "b": 1, "c": 0}, {"a": 1e16, "b": 1.0, "c": 1e16 + 2}, group="g1", tick=10),
            _row({"x": 2, "y": 2, "z": 2}, {"x": 0.1, "y": 0.2, "z": 0.3}, group="g2", seed=7),
            _row({"a": 1, "b": 1, "c": 0}, {"a": -1e16, "b": 0.0, "c": 2.0}, group="g1", note=None),
        ]
        before = copy.deepcopy(rows)
        baseline = summarize(rows)
        self.assertEqual(rows, before)

        reordered = [
            {
                "group": r["group"],
                "score": dict(reversed(list(r["score"].items()))),
                "reference": dict(reversed(list(r["reference"].items()))),
            }
            for r in reversed(rows)
        ]
        self.assertEqual(summarize(reordered), baseline)

    def test_rejects_invalid_inputs(self):
        valid = _row({"a": 1, "b": 2}, {"a": 3, "b": 4})
        bad_containers = (None, [], (), {}, "x", (valid,), iter([valid]), [None], [[]])
        for bad in bad_containers:
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                summarize(bad)

        bad_rows = [
            {"score": {"a": 1, "b": 2}, "reference": {"a": 1, "b": 2}},
            {"group": "g", "reference": {"a": 1, "b": 2}},
            {"group": "g", "score": {"a": 1, "b": 2}},
            _row({"a": 1, "b": 2}, {"a": 1, "b": 2}, group=""),
            _row({"a": 1, "b": 2}, {"a": 1, "b": 2}, group="  "),
            _row({"a": 1, "b": 2}, {"a": 1, "b": 2}, group=1),
            _row([], {"a": 1, "b": 2}),
            _row({"a": 1, "b": 2}, []),
            _row({"a": 1}, {"a": 1}),
            _row({}, {}),
            _row({"a": 1, "b": 2}, {"a": 1, "c": 2}),
            _row({"": 1, "b": 2}, {"": 1, "b": 2}),
            _row({" ": 1, "b": 2}, {" ": 1, "b": 2}),
            _row({1: 1, "b": 2}, {1: 1, "b": 2}),
            _row({"a": True, "b": 2}, {"a": 1, "b": 2}),
            _row({"a": 1, "b": 2}, {"a": False, "b": 2}),
            _row({"a": "1", "b": 2}, {"a": 1, "b": 2}),
            _row({"a": None, "b": 2}, {"a": 1, "b": 2}),
            _row({"a": 1 + 0j, "b": 2}, {"a": 1, "b": 2}),
            _row({"a": float("nan"), "b": 2}, {"a": 1, "b": 2}),
            _row({"a": float("inf"), "b": 2}, {"a": 1, "b": 2}),
            _row({"a": 1, "b": 2}, {"a": float("-inf"), "b": 2}),
        ]
        for idx, bad_row in enumerate(bad_rows):
            with self.subTest(bad_row=idx), self.assertRaises(ValueError):
                summarize([valid, bad_row])
        with self.assertRaises(ValueError):
            summarize([_row({"a": 2, "b": 1}, {"a": -1e308, "b": 1e308})])


if __name__ == "__main__":
    unittest.main()
