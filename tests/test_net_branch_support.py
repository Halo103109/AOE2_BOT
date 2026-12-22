"""Unit tests for tools.net_branch_support."""

from __future__ import annotations

import copy
import json
import unittest

from tools.net_branch_support import summarize


def _row(split: str, group: str, mode: str, x: list[int], **extra: object) -> dict[str, object]:
    return {"split": split, "group": group, "mode": mode, "x": x, **extra}


class NetBranchSupportTests(unittest.TestCase):
    def test_support_bounds_mode_isolation_and_extra_fields_ignored(self):
        x0 = [2, 8, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8]
        x1 = [8, 2, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8]
        x2v2 = [10, 10, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
        rows = [
            _row("train", "g1", "1v1", list(x0), future_payoff=1.5),
            _row("train", "g1", "1v1", list(x0), future_payoff=-9.0),
            _row("train", "g2", "1v1", list(x1), reward=999),
            _row("train", "g2", "2v2", list(x2v2)),  # same group reused across modes in same split
            _row("valid", "g3", "1v1", list(x0)),
            _row("valid", "g3", "1v1", list(x0)),
            _row("valid", "g4", "1v1", [2, 2, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8]),  # in box, unseen
            _row("valid", "g4", "1v1", [1, 9, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8]),  # out on 2 dims
            _row("valid", "g4", "1v1", [1, 9, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8]),
            _row("valid", "g5", "2v2", list(x0)),  # seen in 1v1 train, but out of 2v2 train range
            _row("test", "g6", "1v1", [2, 8, 4, 4, 0, 1, 2, 15, 0, 8, 0, 8]),
        ]
        snap = copy.deepcopy(rows)
        res = summarize(rows)
        self.assertEqual(rows, snap)
        self.assertEqual(json.loads(json.dumps(res, allow_nan=False)), res)
        self.assertEqual(res, summarize([{k: r[k] for k in ("split", "group", "mode", "x")} for r in rows]))
        self.assertEqual(list(res.keys()), ["train", "valid", "test"])

        self.assertEqual(res["train"]["1v1"], {
            "rows": 3, "groups": 2, "unique_x": 2, "seen_in_train_rows": 3,
            "outside_train_range_rows": 0, "min_x": [2, 2, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8],
            "max_x": [8, 8, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8],
        })
        self.assertEqual(res["valid"]["1v1"], {
            "rows": 5, "groups": 2, "unique_x": 3, "seen_in_train_rows": 2,
            "outside_train_range_rows": 2, "min_x": [1, 2, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8],
            "max_x": [2, 9, 4, 4, 0, 1, 2, 3, 0, 8, 0, 8],
        })
        self.assertEqual(res["valid"]["2v2"]["seen_in_train_rows"], 0)
        self.assertEqual(res["valid"]["2v2"]["outside_train_range_rows"], 1)
        self.assertEqual(res["test"]["1v1"]["seen_in_train_rows"], 0)
        self.assertEqual(res["test"]["1v1"]["outside_train_range_rows"], 1)

    def test_optional_splits_and_missing_mode_in_train(self):
        v = [0] * 12
        only_train = summarize(r for r in [_row("train", "s1", "1v1", list(v))])
        self.assertEqual(list(only_train.keys()), ["train"])
        self.assertEqual(list(only_train["train"].keys()), ["1v1"])

        res = summarize([
            _row("train", "s1", "1v1", list(v)),
            _row("test", "s2", "2v2", list(v)),
            _row("test", "s3", "2v2", [15] * 12),
        ])
        self.assertEqual(list(res.keys()), ["train", "test"])
        self.assertEqual(res["test"]["2v2"], {
            "rows": 2, "groups": 2, "unique_x": 2, "seen_in_train_rows": 0,
            "outside_train_range_rows": None, "min_x": [0] * 12, "max_x": [15] * 12,
        })

    def test_rejects_cross_split_group_leak_missing_train_and_bad_rows(self):
        v = [1] * 12
        good = _row("train", "g0", "1v1", list(v))
        for leak in (
            [_row("train", "g1", "1v1", list(v)), _row("valid", "g1", "1v1", list(v))],
            [_row("train", "g1", "1v1", list(v)), _row("test", "g1", "2v2", list(v))],
            [good, _row("valid", "g1", "1v1", list(v)), _row("test", "g1", "1v1", list(v))],
        ):
            with self.assertRaises(ValueError):
                summarize(leak)
        for bad_rows in ([], [_row("valid", "g1", "1v1", list(v))], "bad", {0: good}, [123]):
            with self.assertRaises(ValueError):
                summarize(bad_rows)
        for bad in (
            {"split": "train", "group": "g1", "mode": "1v1"},
            _row("val", "g1", "1v1", list(v)), _row("train", "", "1v1", list(v)),
            _row("train", "   ", "1v1", list(v)), _row("train", 7, "1v1", list(v)),
            _row("train", "g1", "3v3", list(v)), _row("train", "g1", "1v1", tuple(v)),
            _row("train", "g1", "1v1", [0] * 11), _row("train", "g1", "1v1", [0] * 13),
            _row("train", "g1", "1v1", [-1] + [0] * 11), _row("train", "g1", "1v1", [16] + [0] * 11),
            _row("train", "g1", "1v1", [True] + [0] * 11), _row("train", "g1", "1v1", [1.0] + [0] * 11),
        ):
            with self.assertRaises(ValueError):
                summarize([good, bad] if bad.get("split") != "train" else [bad])


if __name__ == "__main__":
    unittest.main()
