"""Synthetic unit tests for tools.net_eco_teacher. No external files or network."""

from __future__ import annotations

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from tools import net_eco_teacher as teacher


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf8")
    return path


class NetEcoTeacherTests(unittest.TestCase):
    def test_to_shares_largest_remainder_exact_and_deterministic_tiebreak(self) -> None:
        # 200/7=(28,4), 100/7=(14,2), 100/7=(14,2), 300/7=(42,6) -> +1 stone, +1 food.
        self.assertEqual(teacher.to_shares([2, 1, 1, 3]), [29, 14, 14, 43])
        # Three-way remainder tie breaks in canonical [food, wood, gold, stone] order.
        self.assertEqual(teacher.to_shares([1, 1, 1, 0]), [34, 33, 33, 0])
        self.assertEqual(teacher.to_shares([0, 1, 1, 1]), [0, 34, 33, 33])
        self.assertEqual(teacher.to_shares([1, 0, 1, 1]), [34, 0, 33, 33])
        # Exact divisions and single-resource edge cases.
        self.assertEqual(teacher.to_shares([1, 0, 0, 0]), [100, 0, 0, 0])
        self.assertEqual(teacher.to_shares([0, 0, 0, 5]), [0, 0, 0, 100])
        self.assertEqual(teacher.to_shares([1, 1, 1, 1]), [25, 25, 25, 25])
        # Exact integer arithmetic even for large worker counts where floats lose precision.
        self.assertEqual(teacher.to_shares([10**18, 10**18, 10**18, 0]), [34, 33, 33, 0])

        rng = random.Random(60)
        for _ in range(200):
            counts = [rng.randint(0, 120) for _ in range(4)]
            if sum(counts) == 0:
                counts[rng.randrange(4)] = 1
            shares = teacher.to_shares(counts)
            self.assertEqual(len(shares), 4)
            self.assertTrue(all(type(v) is int and 0 <= v <= 100 for v in shares))
            self.assertEqual(sum(shares), 100)
            # Zero-count resources never receive a positive rounded share.
            for count, share in zip(counts, shares, strict=True):
                if count == 0:
                    self.assertEqual(share, 0)

        for bad in ([], [1, 2, 3], [1, 2, 3, 4, 5], [0, 0, 0, 0], [-1, 2, 0, 0],
                    [True, 1, 0, 0], [1.0, 1, 0, 0], "1234", b"1234", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                teacher.to_shares(bad)  # type: ignore[arg-type]

    def test_reads_worker_clone_labels_file_and_run_dir(self) -> None:
        payload = {
            "goods": ["food", "wood", "gold", "stone"],
            "source": "public Builder plan anchors",
            "rows": [
                {"state": {"age": 3, "villagers": 10, "plan": "plan-b"}, "counts": [4, 3, 2, 1]},
                {"state": {"age": 1, "villagers": 7, "plan": "plan-a"}, "counts": [2, 1, 1, 3]},
                {"state": {"age": 4, "villagers": 3, "plan": "plan-a"}, "counts": [1, 1, 1, 0]},
            ],
        }
        expected = [
            {"source": "strategy-builder:plan-a", "age": 1, "workers": 7, "shares": [29, 14, 14, 43]},
            {"source": "strategy-builder:plan-a", "age": 4, "workers": 3, "shares": [34, 33, 33, 0]},
            {"source": "strategy-builder:plan-b", "age": 3, "workers": 10, "shares": [40, 30, 20, 10]},
        ]
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "worker-clone-01"
            run_dir.mkdir()
            labels_file = _write_json(run_dir / "labels.json", payload)
            self.assertEqual(teacher.examples(labels_file), expected)
            self.assertEqual(teacher.examples(str(labels_file)), expected)
            self.assertEqual(teacher.examples(run_dir), expected)

    def test_invalid_worker_labels(self):
        row = dict(state=dict(age=1, villagers=3, plan="x"), counts=[2, 1, 0, 0])
        with TemporaryDirectory() as folder:
            for goods, rows in ((teacher.GOODS, []), (teacher.GOODS, [row, row]),
                                (teacher.GOODS, [dict(row, counts=[0, 1, 1, 0])]),
                                (list(reversed(teacher.GOODS)), [row])):
                file = _write_json(Path(folder) / "labels.json", dict(goods=goods, rows=rows))
                with self.assertRaises(ValueError):
                    teacher.examples(file)
