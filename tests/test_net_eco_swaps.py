"""Synthetic offline unit tests for tools.net_eco_swaps."""
from __future__ import annotations

import copy
import unittest

from tools.net_eco_swaps import summarize

KEYS = ("seeds", "unresolved", "with_draw", "left_sweep", "right_sweep", "seat1_sweep", "seat2_sweep")


def _row(seed: int, players: list[str], status: str, winners: list[int], **extra: object) -> dict[str, object]:
    return {"seed": seed, "players": players, "status": status, "winners": winners, **extra}


class NetEcoSwapsTests(unittest.TestCase):
    def test_decisive_sweeps_splits_draws_timeouts_and_symmetry(self) -> None:
        rows = [
            # Seed 1: both decisive, left wins both (seat 1 then seat 2) -> left_sweep
            _row(1, ["D", "C"], "win", [1], seconds=1200.0, note="extra"),
            _row(1, ["C", "D"], "win", [2], seconds=1300.0),
            # Seed 2: both decisive, right wins both (seat 2 then seat 1) -> right_sweep
            _row(2, ["D", "C"], "win", [2], seconds=1100.0),
            _row(2, ["C", "D"], "win", [1], seconds=1150.0),
            # Seed 3: 1-1 split, seat 1 wins both -> seat1_sweep
            _row(3, ["D", "C"], "win", [1]),
            _row(3, ["C", "D"], "win", [1]),
            # Seed 4: 1-1 split, seat 2 wins both -> seat2_sweep
            _row(4, ["C", "D"], "win", [2]),
            _row(4, ["D", "C"], "win", [2]),
            # Seed 5: natural draw + win -> with_draw
            _row(5, ["D", "C"], "draw", []),
            _row(5, ["C", "D"], "win", [1]),
            # Seed 6: natural draw + draw -> with_draw
            _row(6, ["D", "C"], "draw", []),
            _row(6, ["C", "D"], "draw", []),
            # Seed 7: draw + timeout -> unresolved (timeout takes priority over draw)
            _row(7, ["D", "C"], "draw", []),
            _row(7, ["C", "D"], "timeout", []),
            # Seed 8: win + timeout -> unresolved
            _row(8, ["D", "C"], "timeout", []),
            _row(8, ["C", "D"], "win", [2]),
            # Seed 9: timeout + timeout -> unresolved
            _row(9, ["D", "C"], "timeout", []),
            _row(9, ["C", "D"], "timeout", []),
        ]
        snap = copy.deepcopy(rows)
        got = summarize(rows, "D", "C")
        self.assertEqual(rows, snap)
        self.assertEqual(tuple(got), KEYS)
        self.assertEqual(got, {
            "seeds": 9,
            "unresolved": 3,
            "with_draw": 2,
            "left_sweep": 1,
            "right_sweep": 1,
            "seat1_sweep": 1,
            "seat2_sweep": 1,
        })
        self.assertEqual(got["seeds"], sum(got[k] for k in KEYS[1:]))
        self.assertEqual(summarize(list(reversed(rows)), "D", "C"), got)

        # Swapping left/right swaps left_sweep and right_sweep while preserving all other counts.
        rev = summarize(rows, "C", "D")
        self.assertEqual(rev, {**got, "left_sweep": got["right_sweep"], "right_sweep": got["left_sweep"]})

    def test_pure_natural_decisive_series(self) -> None:
        rows = [
            _row(10, ["D", "B"], "win", [1]), _row(10, ["B", "D"], "win", [2]),
            _row(11, ["D", "B"], "win", [1]), _row(11, ["B", "D"], "win", [1]),
        ]
        self.assertEqual(summarize(rows, "D", "B"), {
            "seeds": 2, "unresolved": 0, "with_draw": 0,
            "left_sweep": 1, "right_sweep": 0, "seat1_sweep": 1, "seat2_sweep": 0,
        })

    def test_rejects_empty_missing_reverse_duplicate_and_malformed(self) -> None:
        good = [
            _row(1, ["D", "C"], "win", [1]),
            _row(1, ["C", "D"], "win", [2]),
        ]
        bad_cases = [
            [],                                                                  # empty / zero data
            "not-a-list",                                                        # non-sequence
            [None],                                                              # non-mapping row
            [good[0]],                                                           # missing reverse side
            good + [good[0]],                                                    # duplicate side
            [good[0], _row(1, ["D", "C"], "win", [2])],                          # same side twice, missing reverse
            good + [_row(2, ["A", "B"], "win", [1]), _row(2, ["B", "A"], "win", [1])],  # unrelated pair
            [_row(True, ["D", "C"], "win", [1]), good[1]],                       # bool seed
            [_row(1, ["D"], "win", [1]), good[1]],                               # wrong players length
            [_row(1, ["D", "C"], "other", []), good[1]],                         # invalid status
            [_row(1, ["D", "C"], "win", []), good[1]],                           # win missing winner
            [_row(1, ["D", "C"], "win", [1, 2]), good[1]],                       # win two winners
            [_row(1, ["D", "C"], "win", [True]), good[1]],                       # bool winner
            [_row(1, ["D", "C"], "win", [3]), good[1]],                          # invalid seat
            [_row(1, ["D", "C"], "draw", [1]), good[1]],                         # draw with winner
            [_row(1, ["D", "C"], "timeout", [2]), good[1]],                      # timeout with winner
            [{"seed": 1, "players": ["D", "C"], "status": "win"}, good[1]],      # missing winners field
        ]
        for idx, case in enumerate(bad_cases):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                summarize(case, "D", "C")  # type: ignore[arg-type]
        for left, right in (("", "C"), ("D", " "), ("D", "D"), (1, "C")):
            with self.subTest(pair=(left, right)), self.assertRaises(ValueError):
                summarize(good, left, right)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
