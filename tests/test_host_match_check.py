"""Multi-seat receipt validation only. No private packages needed."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_match_check as multi


class MultiTests(TestCase):
    def setUp(self):
        self.receipt = json.loads(multi.RECEIPT.read_bytes())
        self.rows = self.receipt["samples"]

    def test_openings_are_neither_wins_nor_training_data(self):
        multi.verify(self.receipt, self.rows)
        for key, case in multi.CASES.items():
            with self.subTest(key=key):
                row = self.rows[key]
                self.assertTrue(row["ok"])
                self.assertIsNone(row["failure"])
                self.assertEqual((row["tick"], row["status"]), (120, "running"))
                self.assertNotIn("winner", row)
                self.assertEqual(len(row["starting_centers"]), len(case.teams))
                self.assertEqual(len(set(map(tuple, row["starting_centers"].values()))), len(case.teams))
                scripted = {str(i) for i, name in enumerate(case.scripts, 1) if name}
                self.assertEqual(set(row["seats"]), scripted)
                manual = [i for i, name in enumerate(case.scripts, 1) if name is None]
                self.assertEqual(row["manual_empty_seats"], manual)
                for seat, item in row["seats"].items():
                    self.assertEqual((item["scans"], item["manager_passes"]), (60, 60))
                    self.assertGreater(item["steps"], 0)
                    self.assertEqual(len(item["machine_digest"]), 64)
                    self.assertEqual(len(item["trace_digest"]), 64)
                    self.assertTrue(item["approximation_tags"])
                    self.assertGreater(item["completed"].get("trained/villager", 0), 0)
                    if case.scripts[int(seat)-1] in ("net075", "official"):
                        self.assertGreater(item["calls"], 0)

    def test_roles_move_across_the_same_map(self):
        for first, second in (("k-official", "official-k"), ("core-immortal", "immortal-core")):
            a, b = self.rows[first], self.rows[second]
            self.assertEqual(multi.CASES[first].scripts, multi.CASES[second].scripts[::-1])
            self.assertEqual(a["starting_centers"], b["starting_centers"])
            self.assertNotEqual(a["starting_centers"]["1"], b["starting_centers"]["2"])
            self.assertNotEqual(a["input_digest"], b["input_digest"])
            self.assertNotEqual(a["seats"]["1"]["script"], b["seats"]["2"]["script"])
        self.assertEqual(self.rows["manual"]["manual_empty_seats"], [1, 2])
        self.assertEqual(set(self.rows["manual"]["seats"]), {"3"})
        self.assertEqual(len(self.rows["four"]["seats"]), 4)

    def test_spectating_does_not_add_an_empty_human_or_extra_team(self):
        for key, field, value in (("k-official", "manual_empty_seats", [3]),
                                  ("official-k", "seats", {"1": {}}),
                                  ("k-official", "starting_centers", {"1": [], "2": [], "3": []}),
                                  ("manual", "manual_empty_seats", []),
                                  ("manual", "manual_empty_seats", [True, 2])):
            changed = deepcopy(self.receipt)
            rows = changed["samples"]
            rows[key][field] = value
            changed["samples_sha256"] = multi.startup.digest(rows)
            with self.subTest(key=key, field=field), self.assertRaisesRegex(ValueError, "roster"):
                multi.verify(changed, rows)

    def test_missing_case_changed_digest_invalid_duration(self):
        selected = {"four": self.rows["four"]}
        multi.verify(self.receipt, selected)
        broken = deepcopy(self.receipt)
        broken["samples"]["manual"]["report_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            multi.verify(broken, selected)
        with self.assertRaises(ValueError):
            multi.verify(self.receipt, {})
        self.rows["four"]["requested_seconds"] = 61
        self.receipt["samples_sha256"] = multi.startup.digest(self.rows)
        with self.assertRaises(ValueError):
            multi.verify(self.receipt, selected)
