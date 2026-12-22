"""Unit tests for tools.net_fork_overlap (synthetic rows only)."""

from __future__ import annotations

import copy
import json
import unittest

from tools.net_fork_overlap import summarize


def _train(fill: int = 4, **at: int) -> list[int]:
    """A full training row; ``i3=7`` sets index 3 to 7."""
    row = [fill] * 12
    for key, value in at.items():
        row[int(key[1:])] = value
    return row


def _query(fill: int = 4, **at: int) -> list[int | None]:
    row: list[int | None] = list(_train(fill, **at))
    row[9] = row[10] = None
    return row


class NetForkOverlapTests(unittest.TestCase):
    def test_exact_matches_count_duplicates_and_ignore_missing_dimensions(self):
        train = [_train(i9=0, i10=0), _train(i9=15, i10=8), _train(i9=15, i10=8), _train(i0=5)]
        self.assertEqual(summarize(train, [_query()]), [{
            "outside": [], "unseen": [], "matches": 3, "nearest_l1": 0, "nearest_mismatches": 0,
        }])

    def test_missing_dimensions_never_affect_any_field(self):
        queries = [_query(), _query(i0=9, i11=0), _query(fill=0)]
        base = summarize([_train(), _train(i1=6)], queries)
        for a in (0, 7, 15):
            for b in (0, 7, 15):
                train = [_train(i9=a, i10=b), _train(i1=6, i9=b, i10=a)]
                self.assertEqual(summarize(train, queries), base)

    def test_neighbours_of_missing_dimensions_are_compared(self):
        self.assertEqual(summarize([_train()], [_query(i8=5, i11=2)]), [{
            "outside": [8, 11], "unseen": [8, 11], "matches": 0,
            "nearest_l1": 3, "nearest_mismatches": 2,
        }])

    def test_interior_hole_is_unseen_but_not_outside(self):
        train = [_train(i2=0, i7=3), _train(i2=8, i7=5)]
        res = summarize(train, [_query(i2=4, i7=6), _query(i2=8, i7=3)])
        self.assertEqual(res[0], {
            "outside": [7], "unseen": [2, 7], "matches": 0,
            "nearest_l1": 5, "nearest_mismatches": 2,
        })
        # Every column value was seen, yet the combination was not.
        self.assertEqual(res[1], {
            "outside": [], "unseen": [], "matches": 0,
            "nearest_l1": 2, "nearest_mismatches": 1,
        })

    def test_range_ends_are_inside_and_both_sides_can_be_outside(self):
        train = [_train(i0=3, i11=3), _train(i0=6, i11=6)]
        res = summarize(train, [_query(i0=3, i11=6), _query(i0=2, i11=7)])
        self.assertEqual([r["outside"] for r in res], [[], [0, 11]])

    def test_two_nearest_criteria_are_minimized_independently(self):
        one_big_gap = _train(i0=15)
        three_small_gaps = _train(i0=5, i1=5, i2=5)
        for train in ([one_big_gap, three_small_gaps], [three_small_gaps, one_big_gap]):
            res = summarize(train, [_query()])[0]
            self.assertEqual((res["nearest_l1"], res["nearest_mismatches"]), (3, 1))
            self.assertEqual(res["matches"], 0)

    def test_extreme_distance(self):
        self.assertEqual(summarize([_train(0)], [_query(15)]), [{
            "outside": [0, 1, 2, 3, 4, 5, 6, 7, 8, 11],
            "unseen": [0, 1, 2, 3, 4, 5, 6, 7, 8, 11],
            "matches": 0, "nearest_l1": 150, "nearest_mismatches": 10,
        }])

    def test_order_duplicates_purity_and_json(self):
        train = [_train(), _train(i3=9)]
        queries = [_query(i3=9), _query(i3=12), _query(i3=9)]
        before = copy.deepcopy((train, queries))
        res = summarize(train, queries)
        self.assertEqual((train, queries), before)
        self.assertEqual([r["nearest_l1"] for r in res], [0, 3, 0])
        self.assertEqual(res[0], res[2])
        self.assertIsNot(res[0]["outside"], res[2]["outside"])
        self.assertEqual(json.loads(json.dumps(res, allow_nan=False)), res)
        self.assertEqual(summarize(train[::-1], queries), res)

    def test_rejects_bad_containers_and_row_shapes(self):
        for bad in (None, [], (), "x", {}, tuple([_train()]), iter([_train()]),
                    [None], [[]], [tuple(_train())], [_train()[:11]], [_train() + [4]]):
            with self.subTest(train=bad), self.assertRaises(ValueError):
                summarize(bad, [_query()])
        for bad in (None, [], (), "x", {}, tuple([_query()]), iter([_query()]),
                    [None], [[]], [tuple(_query())], [_query()[:11]], [_query() + [4]]):
            with self.subTest(query=bad), self.assertRaises(ValueError):
                summarize([_train()], bad)

    def test_rejects_bad_values_at_every_index(self):
        for i in range(12):
            for bad in (-1, 16, True, False, 4.0, "4", None):
                row = _train()
                row[i] = bad
                with self.subTest(train=i, value=bad), self.assertRaises(ValueError):
                    summarize([_train(), row], [_query()])
            # Unobserved indices accept only None; the others accept only codes.
            for bad in (-1, 16, True, False, 4.0, "4", 0 if i in (9, 10) else None):
                row = _query()
                row[i] = bad
                with self.subTest(query=i, value=bad), self.assertRaises(ValueError):
                    summarize([_train()], [_query(), row])


if __name__ == "__main__":
    unittest.main()
