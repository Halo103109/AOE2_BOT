"""Check saved development evidence without requiring native data or executing new controllers."""
import json
from pathlib import Path
import unittest

from tools.sim_campaign import protocol
from tools.sim_campaign_report import paired


class PanelTests(unittest.TestCase):
    def test_frozen_panels(self):
        folder = Path(__file__).resolve().parents[1] / "experiments/campaign"
        for profile, expected in (("imperial", 52), ("reference", 64)):
            data = json.loads((folder / f"{profile}-v1.json").read_text(encoding="utf8"))
            self.assertFalse(data["training_eligible"])
            self.assertEqual(data["native_trials"], 0)
            rows = data["rows"]
            self.assertEqual(paired(rows, protocol(), "panel"), data["summary"])
            self.assertEqual(data["summary"]["same_metrics"], 48)
            self.assertEqual(len(rows), 96)
            self.assertEqual(sum(r["result"] == "attack" for r in rows), expected)
            self.assertEqual(sum(r["rejected"] for r in rows), 0)
            for row in rows:
                self.assertEqual(len(row["trial_sha256"]), 64)
                self.assertEqual(row["timeout_reason"] is not None, row["result"] == "timeout")
                if row["case"] in ("equal_ledger", "equal_screen"):
                    self.assertEqual(row["attack"]["opening_total"], row["defend"]["opening_total"])
                if row["case"] == "pursue":
                    self.assertGreater(row["castle_sinks"], 0)
                    self.assertGreater(row["intercepted"], 0)
                    self.assertLess(row["pressure"]["first_window"] + 12, row["port_down_s"])
                    self.assertLess(row["castle_hit_s"], row["first_reinforcement_s"])
                    self.assertLess(row["bombard_s"], row["vanguard_s"])
                    self.assertLess(row["vanguard_s"], row["main_s"])
                    self.assertGreater(row["sea_kills_before_main"], 0)
                    self.assertEqual(row["result"], "attack")
                if row["case"] in ("reserve", "combined"):
                    self.assertEqual(row["main_count"], 5)
                    self.assertEqual(row["timeout_reason"], "capital_standing")
                    self.assertTrue(row["quiet_end"])
                if row["case"] == "shortage":
                    self.assertIsNone(row["main_s"])
                    self.assertEqual(row["timeout_reason"], "no_crossing")
            self.assertRaises(ValueError, paired, rows + [rows[0]], protocol(), "panel")
