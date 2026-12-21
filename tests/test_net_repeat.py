"""Unit tests for tools.net_repeat (pure stdlib, no simulator execution)."""

from __future__ import annotations

import ast
import copy
from fractions import Fraction
import json
import math
from pathlib import Path
import statistics
import sys
import unittest
from unittest import mock

from tools import net_drill, net_repeat


class TestNetRepeatDesign(unittest.TestCase):
    def test_design_structure_and_split_isolation(self) -> None:
        batches = net_drill.design()
        entries = net_repeat.design()
        self.assertIsInstance(entries, list)
        self.assertEqual(len(entries), 128)

        other_visible: set[tuple[int, ...]] = set()
        other_actual: set[tuple[int, ...]] = set()
        other_seeds: set[int] = set()
        for (split, part), batch in batches.items():
            if split == "train" and part in (0, 1):
                continue
            for case in batch:
                other_visible.add(tuple(case["own"] + case["known"]))
                other_actual.add(tuple(case["own"] + case["actual"]))
                other_seeds.add(case["seed"])

        for pos, entry in enumerate(entries):
            part, index = divmod(pos, 64)
            self.assertEqual(set(entry.keys()), {"part", "index", "case", "seeds"})
            self.assertEqual(entry["part"], part)
            self.assertEqual(entry["index"], index)
            expected_case = batches["train", part][index]
            self.assertEqual(entry["case"], expected_case)
            self.assertNotIn(
                tuple(entry["case"]["own"] + entry["case"]["known"]), other_visible
            )
            self.assertNotIn(
                tuple(entry["case"]["own"] + entry["case"]["actual"]), other_actual
            )
            self.assertNotIn(entry["case"]["seed"], other_seeds)

        # Must serialize cleanly as plain JSON.
        raw = json.dumps(entries, allow_nan=False)
        self.assertEqual(json.loads(raw), entries)

    def test_design_returns_independent_copies(self) -> None:
        first = net_repeat.design()
        original = copy.deepcopy(net_drill.design()["train", 0][0])

        first[0]["case"]["own"][0] = -999
        first[0]["case"]["known"][2] = 999
        first[0]["case"]["actual"][0] = 999
        first[0]["case"]["noisy"] = not first[0]["case"]["noisy"]
        first[0]["case"]["seed"] = -1
        first[0]["seeds"][0] = -1
        first[0]["seeds"].append(12345)
        first.pop()

        self.assertEqual(net_drill.design()["train", 0][0], original)
        second = net_repeat.design()
        self.assertEqual(len(second), 128)
        self.assertEqual(second[0]["case"], original)
        self.assertEqual(len(second[0]["seeds"]), 5)
        self.assertEqual(second[0]["seeds"][0], original["seed"])

    def test_seeds_formula_unique_and_non_colliding(self) -> None:
        batches = net_drill.design()
        self.assertEqual(len(batches), 38)
        registered = {case["seed"] for batch in batches.values() for case in batch}
        self.assertEqual(len(registered), 38 * 64)

        entries = net_repeat.design()
        new_seeds: list[int] = []
        all_seeds: list[int] = []
        for entry in entries:
            part = entry["part"]
            index = entry["index"]
            seeds = entry["seeds"]
            self.assertIsInstance(seeds, list)
            self.assertEqual(len(seeds), 5)
            self.assertTrue(all(type(s) is int for s in seeds))
            expected_extra = [
                670000000 + (part * 64 + index) * 4 + j for j in range(4)
            ]
            self.assertEqual(seeds, [entry["case"]["seed"], *expected_extra])
            for s in expected_extra:
                self.assertGreaterEqual(s, 1)
                self.assertLess(s, 2**31)
            new_seeds.extend(expected_extra)
            all_seeds.extend(seeds)

        self.assertEqual(len(new_seeds), 512)
        self.assertEqual(len(set(new_seeds)), 512)
        self.assertTrue(set(new_seeds).isdisjoint(registered))
        self.assertEqual(len(set(all_seeds)), 128 * 5)

    def test_design_rejects_seed_collision_with_any_registered_partition(self) -> None:
        patched = copy.deepcopy(net_drill.design())
        patched["test", 7][63]["seed"] = 670000000
        with mock.patch.object(net_drill, "design", return_value=patched):
            with self.assertRaises(ValueError):
                net_repeat.design()

        patched_valid = copy.deepcopy(net_drill.design())
        patched_valid["valid", 0][0]["seed"] = 670000511
        with mock.patch.object(net_drill, "design", return_value=patched_valid):
            with self.assertRaises(ValueError):
                net_repeat.design()


class TestNetRepeatSummarize(unittest.TestCase):
    EXPECTED_GROUPS = ("all", "pure", "spear", "scout", "noisy", "clean")
    EXPECTED_FIELDS = ("n", "mean", "within_sd", "changed", "crosses", "ties", "mae")

    def test_group_splits_and_constant_margins(self) -> None:
        summary = net_repeat.summarize([[3.5] * 5 for _ in range(128)])
        self.assertEqual(tuple(summary.keys()), self.EXPECTED_GROUPS)
        expected_n = {
            "all": 128,
            "pure": 64,
            "spear": 32,
            "scout": 32,
            "noisy": 64,
            "clean": 64,
        }
        for group, n in expected_n.items():
            row = summary[group]
            self.assertEqual(tuple(row.keys()), self.EXPECTED_FIELDS)
            self.assertEqual(row["n"], n)
            self.assertEqual(row["mean"], 3.5)
            self.assertEqual(row["within_sd"], 0.0)
            self.assertEqual(row["changed"], 0)
            self.assertEqual(row["crosses"], 0)
            self.assertEqual(row["ties"], 0)
            self.assertEqual(row["mae"], 0.0)
            self.assertIs(type(row["n"]), int)
            self.assertIs(type(row["changed"]), int)
            self.assertIs(type(row["crosses"]), int)
            self.assertIs(type(row["ties"]), int)
            self.assertIs(type(row["mean"]), float)
            self.assertIs(type(row["within_sd"]), float)
            self.assertIs(type(row["mae"]), float)

        # Verify pure/spear/scout split uses known enemy roster (not hidden actual).
        entries = net_repeat.design()
        noisy_actual_dropped_melee = [
            e
            for e in entries
            if (e["case"]["known"][2] > 0 or e["case"]["known"][3] > 0)
            and e["case"]["actual"][2] == 0
            and e["case"]["actual"][3] == 0
        ]
        self.assertGreater(len(noisy_actual_dropped_melee), 0)
        self.assertEqual(
            summary["pure"]["n"] + summary["spear"]["n"] + summary["scout"]["n"], 128
        )
        self.assertEqual(summary["noisy"]["n"] + summary["clean"]["n"], 128)

        # Plain JSON serialization round-trip.
        encoded = json.dumps(summary, allow_nan=False)
        self.assertEqual(json.loads(encoded), summary)

    def test_exact_math_across_all_subgroups(self) -> None:
        # Distinct 5-tuples per (composition, noisy) cell to test all 6 groups accurately.
        patterns = {
            # (composition, noisy): 5-tuple
            ("pure", False): [10.0, 2.0, 4.0, 6.0, 8.0],
            ("pure", True): [10.0, -2.0, -4.0, -6.0, 4.0],
            ("spear", False): [-6.0, 2.0, 2.0, 2.0, 2.0],
            ("spear", True): [0.0, 1.0, 2.0, 3.0, 4.0],
            ("scout", False): [-4.0, 1.0, -1.0, 2.0, -2.0],
            ("scout", True): [6.0, 2.0, 2.0, 2.0, -2.0],
        }
        entries = net_repeat.design()
        margins = []
        cell_counts: dict[tuple[str, bool], int] = {k: 0 for k in patterns}
        for entry in entries:
            known = entry["case"]["known"]
            if known[2] > 0:
                comp = "spear"
            elif known[3] > 0:
                comp = "scout"
            else:
                comp = "pure"
            cell = (comp, bool(entry["case"]["noisy"]))
            cell_counts[cell] += 1
            margins.append(patterns[cell])

        # Verify balanced 2x3 cell counts in train parts 0 and 1.
        self.assertEqual(cell_counts[("pure", False)], 32)
        self.assertEqual(cell_counts[("pure", True)], 32)
        self.assertEqual(cell_counts[("spear", False)], 16)
        self.assertEqual(cell_counts[("spear", True)], 16)
        self.assertEqual(cell_counts[("scout", False)], 16)
        self.assertEqual(cell_counts[("scout", True)], 16)

        summary = net_repeat.summarize(margins)

        # Reference values per pattern:
        # pure/clean:  mean=6.0,  sd=sqrt(10),         changed=0, cross=0, tie=0, mae=|10 - 5|=5.0
        # pure/noisy:  mean=0.4,  sd=stdev(...),       changed=1, cross=1, tie=0, mae=|10 - (-2)|=12.0
        # spear/clean: mean=0.4,  sd=stdev(...),       changed=1, cross=1, tie=0, mae=|-6 - 2|=8.0
        # spear/noisy: mean=2.0,  sd=sqrt(2.5),        changed=0, cross=0, tie=1, mae=|0 - 2.5|=2.5
        # scout/clean: mean=-0.8, sd=stdev(...),       changed=0, cross=1, tie=1, mae=|-4 - 0|=4.0
        # scout/noisy: mean=2.0,  sd=stdev(...),       changed=0, cross=1, tie=0, mae=|6 - 1|=5.0
        sd_pc = statistics.stdev(patterns[("pure", False)])
        sd_pn = statistics.stdev(patterns[("pure", True)])
        sd_sc = statistics.stdev(patterns[("spear", False)])
        sd_sn = statistics.stdev(patterns[("spear", True)])
        sd_kc = statistics.stdev(patterns[("scout", False)])
        sd_kn = statistics.stdev(patterns[("scout", True)])

        # Explicitly verify sample stdev (ddof=1), not population stdev (ddof=0).
        self.assertAlmostEqual(sd_pc, math.sqrt(10.0), places=12)
        self.assertNotAlmostEqual(sd_pc, math.sqrt(8.0), places=6)

        self.assertAlmostEqual(summary["pure"]["mean"], (6.0 + 0.4) / 2, places=12)
        self.assertAlmostEqual(
            summary["pure"]["within_sd"], (sd_pc + sd_pn) / 2, places=12
        )
        self.assertEqual(summary["pure"]["changed"], 32)
        self.assertEqual(summary["pure"]["crosses"], 32)
        self.assertEqual(summary["pure"]["ties"], 0)
        self.assertAlmostEqual(summary["pure"]["mae"], (5.0 + 12.0) / 2, places=12)

        self.assertAlmostEqual(summary["spear"]["mean"], (0.4 + 2.0) / 2, places=12)
        self.assertAlmostEqual(
            summary["spear"]["within_sd"], (sd_sc + sd_sn) / 2, places=12
        )
        self.assertEqual(summary["spear"]["changed"], 16)
        self.assertEqual(summary["spear"]["crosses"], 16)
        self.assertEqual(summary["spear"]["ties"], 16)
        self.assertAlmostEqual(summary["spear"]["mae"], (8.0 + 2.5) / 2, places=12)

        self.assertAlmostEqual(summary["scout"]["mean"], (-0.8 + 2.0) / 2, places=12)
        self.assertAlmostEqual(
            summary["scout"]["within_sd"], (sd_kc + sd_kn) / 2, places=12
        )
        self.assertEqual(summary["scout"]["changed"], 0)
        self.assertEqual(summary["scout"]["crosses"], 32)
        self.assertEqual(summary["scout"]["ties"], 16)
        self.assertAlmostEqual(summary["scout"]["mae"], (4.0 + 5.0) / 2, places=12)

        self.assertAlmostEqual(
            summary["clean"]["mean"], (32 * 6.0 + 16 * 0.4 + 16 * (-0.8)) / 64, places=12
        )
        self.assertAlmostEqual(
            summary["clean"]["within_sd"],
            (32 * sd_pc + 16 * sd_sc + 16 * sd_kc) / 64,
            places=12,
        )
        self.assertEqual(summary["clean"]["changed"], 16)
        self.assertEqual(summary["clean"]["crosses"], 32)
        self.assertEqual(summary["clean"]["ties"], 16)
        self.assertAlmostEqual(
            summary["clean"]["mae"], (32 * 5.0 + 16 * 8.0 + 16 * 4.0) / 64, places=12
        )

        self.assertAlmostEqual(
            summary["noisy"]["mean"], (32 * 0.4 + 16 * 2.0 + 16 * 2.0) / 64, places=12
        )
        self.assertAlmostEqual(
            summary["noisy"]["within_sd"],
            (32 * sd_pn + 16 * sd_sn + 16 * sd_kn) / 64,
            places=12,
        )
        self.assertEqual(summary["noisy"]["changed"], 32)
        self.assertEqual(summary["noisy"]["crosses"], 48)
        self.assertEqual(summary["noisy"]["ties"], 16)
        self.assertAlmostEqual(
            summary["noisy"]["mae"], (32 * 12.0 + 16 * 2.5 + 16 * 5.0) / 64, places=12
        )

        # Partition additivity for counts and weighted means.
        for metric in ("n", "changed", "crosses", "ties"):
            self.assertEqual(
                summary["pure"][metric]
                + summary["spear"][metric]
                + summary["scout"][metric],
                summary["all"][metric],
            )
            self.assertEqual(
                summary["noisy"][metric] + summary["clean"][metric],
                summary["all"][metric],
            )
        for metric in ("mean", "within_sd", "mae"):
            weighted_comp = (
                64 * summary["pure"][metric]
                + 32 * summary["spear"][metric]
                + 32 * summary["scout"][metric]
            ) / 128
            weighted_noise = (
                64 * summary["noisy"][metric] + 64 * summary["clean"][metric]
            ) / 128
            self.assertAlmostEqual(summary["all"][metric], weighted_comp, places=12)
            self.assertAlmostEqual(summary["all"][metric], weighted_noise, places=12)

    def test_sign_change_cross_tie_and_numeric_edge_cases(self) -> None:
        # Base rows: strictly positive, no change/cross/tie.
        rows: list[tuple[object, ...]] = [(1.0, 1.0, 1.0, 1.0, 1.0) for _ in range(128)]
        # 0: both orig and repeat_mean are zero -> tie counted once, no change, no cross.
        rows[0] = (0.0, 0.0, 0.0, 0.0, 0.0)
        # 1: orig == 0, repeats cancel to 0 with opposite signs -> tie=1, cross=1, changed=0.
        rows[1] = (-0.0, 2.0, -2.0, 1.0, -1.0)
        # 2: orig < 0, repeats all 0 -> tie=1, cross=0, changed=0.
        rows[2] = (-3.0, 0.0, -0.0, 0.0, 0.0)
        # 3: tiny opposite signs that would underflow orig * repeat_mean to -0.0 -> changed=1, cross=1, tie=0.
        rows[3] = (1e-200, -1e-200, -1e-200, -1e-200, -1e-200)
        # 4: Fractions and ints accepted as finite real numbers.
        rows[4] = (Fraction(3, 2), -1, -2, -1, 0)

        summary = net_repeat.summarize(tuple(rows))
        self.assertEqual(summary["all"]["changed"], 2)  # rows 3 and 4
        self.assertEqual(summary["all"]["crosses"], 3)  # rows 1, 3, and 4
        self.assertEqual(summary["all"]["ties"], 3)  # rows 0, 1, and 2
        for group_row in summary.values():
            self.assertLessEqual(group_row["changed"], group_row["crosses"])
            self.assertLessEqual(
                group_row["changed"] + group_row["ties"], group_row["n"]
            )
            for key in ("mean", "within_sd", "mae"):
                val = group_row[key]
                self.assertTrue(math.isfinite(val))
                if val == 0.0:
                    self.assertFalse(math.copysign(1.0, val) < 0)

        # All-zero input normalizes -0.0 to +0.0 across all metrics.
        zero_summary = net_repeat.summarize([[-0.0] * 5 for _ in range(128)])
        for group_row in zero_summary.values():
            self.assertEqual(group_row["ties"], group_row["n"])
            self.assertEqual(group_row["changed"], 0)
            self.assertEqual(group_row["crosses"], 0)
            for key in ("mean", "within_sd", "mae"):
                self.assertEqual(group_row[key], 0.0)
                self.assertEqual(math.copysign(1.0, group_row[key]), 1.0)

    def test_input_validation_boundaries(self) -> None:
        valid = [[1.0] * 5 for _ in range(128)]

        for bad_outer in (None, "x" * 128, b"x" * 128, {}, set(), (r for r in valid)):
            with self.assertRaises(TypeError):
                net_repeat.summarize(bad_outer)

        for bad_len in (0, 64, 127, 129):
            with self.assertRaises(ValueError):
                net_repeat.summarize([[1.0] * 5 for _ in range(bad_len)])

        for bad_row in (None, "12345", b"12345", {}, {1, 2, 3, 4, 5}, 42):
            rows = copy.deepcopy(valid)
            rows[10] = bad_row
            with self.assertRaises(TypeError):
                net_repeat.summarize(rows)

        for bad_row_len in (0, 1, 4, 6):
            rows = copy.deepcopy(valid)
            rows[127] = [1.0] * bad_row_len
            with self.assertRaises(ValueError):
                net_repeat.summarize(rows)

        for bad_type_val in (True, False, None, "1.0", 1 + 0j):
            rows = copy.deepcopy(valid)
            rows[0][2] = bad_type_val
            with self.assertRaises(TypeError):
                net_repeat.summarize(rows)

        for bad_num in (float("nan"), float("inf"), float("-inf"), 10**400):
            rows = copy.deepcopy(valid)
            rows[63][4] = bad_num
            with self.assertRaises(ValueError):
                net_repeat.summarize(rows)

        # Extreme opposite values whose absolute difference overflows float64.
        overflow_rows = copy.deepcopy(valid)
        overflow_rows[0] = [1e308, -1e308, -1e308, -1e308, -1e308]
        with self.assertRaises(ValueError):
            net_repeat.summarize(overflow_rows)

        # Large constant values whose sum overflows float64 but mean is finite.
        large_rows = [[1e308] * 5 for _ in range(128)]
        large_summary = net_repeat.summarize(large_rows)
        self.assertEqual(large_summary["all"]["mean"], 1e308)
        self.assertEqual(large_summary["all"]["within_sd"], 0.0)
        self.assertEqual(large_summary["all"]["mae"], 0.0)

    def test_pure_stdlib_and_no_simulator_imports(self) -> None:
        source_path = Path(net_repeat.__file__).resolve()
        tree = ast.parse(source_path.read_text(encoding="utf8"))
        allowed_roots = set(sys.stdlib_module_names) | {"tools"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertIn(root, allowed_roots)
                    self.assertNotEqual(root, "subprocess")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                root = module.split(".")[0]
                self.assertIn(root, allowed_roots)
                self.assertNotEqual(root, "subprocess")
                if root == "tools":
                    names = {a.name for a in node.names}
                    self.assertEqual(names, {"net_drill"})


if __name__ == "__main__":
    unittest.main()
