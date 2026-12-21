"""Unit tests for training.net_field_panel."""

from __future__ import annotations

import copy
import json
import unittest

from training.net_field_panel import cases, reinforce


class NetFieldPanelTests(unittest.TestCase):
    def test_cases_schema_order_and_json(self) -> None:
        rows = cases()
        self.assertEqual(len(rows), 48)
        self.assertEqual(json.loads(json.dumps(rows)), rows)

        expected = [
            {
                "id": idx,
                "own": list(own),
                "enemy": list(enemy),
                "distance": distance,
                "tactic": tactic,
            }
            for idx, (own, enemy, distance, tactic) in enumerate(
                (own, enemy, distance, tactic)
                for own in ((4, 0), (7, 1), (10, 2))
                for enemy in ((6, 0, 0), (3, 4, 0), (0, 6, 0), (0, 0, 5))
                for distance in (5, 9)
                for tactic in ("focus", "kite")
            )
        ]
        self.assertEqual(rows, expected)

        for row in rows:
            self.assertEqual(tuple(row), ("id", "own", "enemy", "distance", "tactic"))
            self.assertIs(type(row["id"]), int)
            self.assertIs(type(row["own"]), list)
            self.assertIs(type(row["enemy"]), list)
            self.assertTrue(all(type(v) is int for v in row["own"]))
            self.assertTrue(all(type(v) is int for v in row["enemy"]))
            self.assertIs(type(row["distance"]), int)
            self.assertIs(type(row["tactic"]), str)

        rows[0]["own"].append(99)
        rows[0]["tactic"] = "mutated"
        self.assertEqual(cases()[0], expected[0])

    def test_reinforce_paired_non_zero_and_immutable(self) -> None:
        for row in cases():
            snapshot = copy.deepcopy(row)
            arch = reinforce(row, 4)
            skirm = reinforce(row, 7)

            self.assertEqual(row, snapshot)
            self.assertIsNot(arch, reinforce(row, 4))
            self.assertTrue(all(type(v) is int and v > 0 for v in arch.values()))
            self.assertTrue(all(type(v) is int and v > 0 for v in skirm.values()))

            base_arch, base_skirm = row["own"]
            self.assertEqual(
                arch,
                {k: v for k, v in (("archer", base_arch + 1), ("skirmisher", base_skirm)) if v > 0},
            )
            self.assertEqual(
                skirm,
                {k: v for k, v in (("archer", base_arch), ("skirmisher", base_skirm + 1)) if v > 0},
            )
            self.assertEqual(sum(arch.values()), base_arch + base_skirm + 1)
            self.assertEqual(sum(skirm.values()), base_arch + base_skirm + 1)

        self.assertEqual(reinforce({"own": [4, 0]}, 4), {"archer": 5})
        self.assertEqual(reinforce({"own": [4, 0]}, 7), {"archer": 4, "skirmisher": 1})
        self.assertEqual(reinforce({"own": (0, 3)}, 7), {"skirmisher": 4})

    def test_reinforce_validation(self) -> None:
        sample = cases()[0]
        for bad_unit in (0, 38, 93, True, False, 4.0, "4", None):
            with self.subTest(bad_unit=bad_unit), self.assertRaises(ValueError):
                reinforce(sample, bad_unit)  # type: ignore[arg-type]

        for bad_case in (
            None,
            {},
            {"own": [4]},
            {"own": [4, 0, 0]},
            {"own": [-1, 0]},
            {"own": [True, 0]},
            {"own": "40"},
        ):
            with self.subTest(bad_case=bad_case), self.assertRaises(ValueError):
                reinforce(bad_case, 4)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
