"""Check the factorial design and preserve observations, including negative cases."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_labor_check as labor


class LaborTests(TestCase):
    def setUp(self):
        self.receipt = json.loads(labor.RECEIPT.read_bytes())
        self.rows = self.receipt["samples"]

    def test_switches_change_only_the_intended_setting(self):
        source = {"systems": {"harvest": {}}, "site_sources": ["herd", "berry"], "sites": [[41, 52]]}
        before = deepcopy(source)
        for name in labor.CASES:
            book, between = labor.scenario(source, name)
            self.assertEqual(between, name in ("interval", "both"))
            if name in ("herd", "both"):
                self.assertEqual(book["systems"].pop("livestock"), labor.LIVESTOCK)
            self.assertEqual(book, before)
        self.assertEqual(source, before)
        source["systems"]["livestock"] = {}
        with self.assertRaises(ValueError):
            labor.scenario(source, "baseline")

    def test_same_scripts_and_controlled_inputs(self):
        labor.verify(self.receipt, self.rows)
        for name in ("engine_rules", "digest", "seconds", "scans", "end_tick"):
            self.assertEqual(len({row[name] for row in self.rows.values()}), 1)
        self.assertEqual(len({r["opening_digest"] for r in self.rows.values()}), 2)
        for seed in labor.SEEDS:
            group = {k: self.rows[f"{seed}/{k}"] for k in labor.CASES}
            for key, (animal, manager) in labor.CASES.items():
                row = group[key]
                self.assertTrue(row["ok"] and row["strict_first_stop"])
                self.assertEqual(row["scans"], 181)
                self.assertEqual(row["seed"], seed)
                self.assertEqual(row["between_scans"], manager)
                self.assertEqual(row["initial_stock"], [200, 200, 100, 150])
                self.assertFalse(row["rejected"])
                self.assertNotIn("gather", row["accepted"])
                self.assertNotIn("helper/gather", row["accepted"])
                self.assertEqual("manager/gather" in row["accepted"], manager)
                self.assertEqual("livestock_orders" in row, animal)
                self.assertEqual(sum(row["harvest_drawn_by_source"].values()), row["collected_food"])
                self.assertLessEqual(row["delivered_food"], row["collected_food"])
            self.assertEqual(group["baseline"]["opening_digest"], group["interval"]["opening_digest"])
            self.assertEqual(group["herd"]["opening_digest"], group["both"]["opening_digest"])
            self.assertEqual(group["baseline"]["delivered_food"], 0)
            self.assertEqual(group["herd"]["livestock_orders"], {"move": 2})
            self.assertEqual(group["herd"]["delivered_food"], 0)
            self.assertEqual(group["both"]["livestock_prepared"], 1)
            self.assertEqual(group["both"]["finished_villagers"], 6)
            self.assertEqual(group["both"]["delivered_food"], {11: 133, 29: 143}[seed])

    def test_rejects_changed_or_incomplete_comparison(self):
        pick = {"11/both": self.rows["11/both"]}
        labor.verify(self.receipt, pick)
        with self.assertRaises(ValueError):
            labor.verify(self.receipt, {})
        self.rows.pop("29/baseline")
        self.receipt["samples_sha256"] = labor.startup.digest(self.rows)
        with self.assertRaises(ValueError):
            labor.verify(self.receipt, pick)
