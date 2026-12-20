"""Check the paired public inland evidence without private files or native data."""
import json
from pathlib import Path
import unittest

from tools.sim_inland import design
from tools.sim_inland_report import summary


class InlandEvidenceTests(unittest.TestCase):
    def test_evidence_and_continuity(self):
        root = Path(__file__).resolve().parents[1] / "experiments"
        plan = design()
        for name, wins, swaps in (
            ("reference", [24, 32, 30, 36], 8),
            ("imperial", [12, 12, 30, 30], 66),
        ):
            result = json.loads((root / "inland" / f"{name}-v1.json").read_bytes())
            prior = json.loads((root / "campaign" / f"{name}-v1.json").read_bytes())
            self.assertEqual(result["rules"], prior["rules"])
            self.assertFalse(result["training_eligible"])
            self.assertFalse(result["calibrated"])
            self.assertEqual(result["native_trials"], 0)
            rows = result["rows"]
            counts = summary(rows, plan, "panel")
            self.assertEqual(counts, result["summary"])
            self.assertEqual(counts["unreached"], 0)
            self.assertEqual(counts["starts"], 48)
            self.assertEqual(counts["mirrored_same"], 96)
            self.assertEqual(counts["swapped_same"], swaps)
            self.assertEqual(len(rows), 192)
            self.assertEqual(
                [
                    sum(r["result"] == "attack" for r in rows if r["arm"] == mode)
                    for mode in plan["arms"]
                ],
                wins,
            )

            def key(row):
                return row["case"], row["seed"], row["mirror"], row["swap"]

            original = {key(r): r for r in prior["rows"]}
            for r in rows:
                self.assertEqual(r["rejected"], 0)
                self.assertEqual(r["launches"], r["hits"] + r["missed"] + r["pending"])
                self.assertLessEqual(r["damaging_hits"], r["hits"])
                self.assertEqual(r["result"] == "timeout", r["end_s"] == plan["budget"]["limit_s"])
                for before, after in (("range_complete_s", "landed_s"), ("landed_s", "first_damage_s")):
                    if r[after] is not None:
                        self.assertLessEqual(r[before], r[after])
                self.assertLessEqual(r["arrived"], r["trained"])
                self.assertLessEqual(r["trained"], r["queued"].get("archer", 0))
                self.assertLessEqual(r["queued"].get("archer", 0), plan["budget"]["count"])
                for seat, opening, closing in (
                    (r, "at_fork", "cash"),
                    (r["defend"], "opening", "stock"),
                ):
                    self.assertEqual(
                        seat[closing],
                        [
                            a + b - c + d
                            for a, b, c, d in zip(
                                seat[opening], seat["delivered"], seat["spent"], seat["refunds"]
                            )
                        ],
                    )
                if r["arm"] in ("keep", "sweep"):
                    self.assertIsNone(r["range_complete_s"])
                    self.assertEqual(r["arrived"], 0)
                if r["arm"] == "keep":
                    other = original[key(r)]
                    for field in (
                        "result",
                        "end_s",
                        "capital_down_s",
                        "quiet_end",
                        "last_damage_s",
                        "rejected",
                        "blocked",
                    ):
                        self.assertEqual(r[field], other[field])
                    self.assertEqual(r["cash"], other["attack"]["stock"])
                    self.assertEqual(r["defend"]["stock"], other["defend"]["stock"])
