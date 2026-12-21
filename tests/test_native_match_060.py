"""Reconcile the published single-game observations without accessing the game."""
from datetime import datetime
import json
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "teachers"


def seconds(label):
    value = datetime.strptime(label, "%H:%M:%S")
    return (value.hour * 60 + value.minute) * 60 + value.second


class Match060Tests(TestCase):
    def setUp(self):
        self.record = json.loads((ROOT / "ab-core-060-arabia-01.json").read_bytes())
        self.result = self.record["result"]

    def test_identity_is_unpaired_and_not_a_training_result(self):
        source = json.loads((ROOT / "ab-core-060-checks.json").read_bytes())
        setup = self.record["setup"]
        self.assertEqual(setup["per_sha256"], source["per_sha256"])
        self.assertEqual(setup["players"][0]["ai"], f'{source["name"]} {source["version"]}')
        self.assertFalse(setup["trained_policy"])
        self.assertFalse(setup["paired"])
        self.assertIsNone(setup["seed"])
        self.assertFalse(self.record["source"]["replay_used"])

    def test_screen_and_checkpoint_consistency(self):
        slots = [p["slot"] for p in self.record["setup"]["players"]]
        self.assertIn(self.result["winner"], slots)
        tabs = {}
        for tab in ("score", "military", "economy", "technology", "society"):
            page = self.result[tab]
            tabs[tab] = [dict(zip(page["fields"], row, strict=True)) for row in page["rows"]]
            self.assertEqual(len(tabs[tab]), len(slots))
        for row in tabs["score"]:
            self.assertEqual(sum(row.values()) - row["total"], row["total"])
        last = 0
        for sample in self.record["checkpoints"]:
            now = sample["world_ms"]
            self.assertLess(last, now)
            self.assertLess(now, seconds(self.result["time"]) * 1000)
            self.assertEqual([p["slot"] for p in sample["players"]], slots)
            for field, opposite in (("kills_vs_players", "lost_to_players"),
                                    ("razings", "razed_by_others")):
                self.assertEqual(sum(p[field] for p in sample["players"]),
                                 sum(p[opposite] for p in sample["players"]))
            for i, p in enumerate(sample["players"]):
                ages = tabs["technology"][i]
                reached = sum(1 for name in ("feudal", "castle", "imperial")
                              if ages[name] and seconds(ages[name]) * 1000 <= now)
                self.assertEqual(p["age"], reached)
                self.assertEqual(p["villagers_created"] - p["villagers_killed_by_ai"],
                                 p["civilian_population"])
                self.assertLessEqual(p["civilian_population"], tabs["society"][i]["peak_villagers"])
                self.assertLessEqual(p["kills_vs_players"], tabs["military"][i]["units_killed"])
                self.assertLessEqual(p["lost_to_players"], tabs["military"][i]["units_lost"])
                for resource in ("wood", "food", "gold", "stone"):
                    self.assertLessEqual(p[resource + "_total"], tabs["economy"][i][resource] + 1)
            last = now
