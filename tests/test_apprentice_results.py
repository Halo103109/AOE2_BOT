import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.apprentice import results as res


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads(res.PUBLIC.read_bytes())

    def test_protocol_is_frozen_and_unqualified(self):
        r = self.result
        self.assertEqual(r["plan"], res.bd.digest(res.PLAN))
        self.assertFalse(r["deployment"])
        self.assertEqual(r["environment"], "uncalibrated_sim")
        self.assertEqual(r["models"], res.ex.GPU["selected"])
        self.assertEqual(r["simulator"], res.PLAN["simulator"])
        self.assertEqual(r["decision"]["split"], "validation")
        self.assertEqual(r["decision"]["research_only"], ["B02", "L04"])
        self.assertCountEqual(r["decision"]["frozen"] + r["decision"]["research_only"], res.PLAN["skills"])

    def test_all_arms_and_independent_case_counts(self):
        for split, data in self.result["split"].items():
            choices = data["choices"]["topics"]
            self.assertEqual(choices.keys(), res.ex.GPU["selected"].keys())
            self.assertEqual(sum(r["rows"] for r in choices.values()),
                             sum(s["splits"][split]["rows"] for s in (res.ex.BATTLE, res.ex.CAMP)))
            for t in ("E03", "E04"):
                item = choices[t]
                self.assertEqual(set(item["vs"]), set(res.PLAN["camps"])-{"student"})
                self.assertEqual(item["ore"]["1"], item["vs"]["rule"])
                self.assertEqual("retain_for_comparison" in item, split == "validation")
            b = data["battles"]
            self.assertEqual(b["episodes"], b["replays"]*len(res.PLAN["comparison"]))
            for t, topic in b["topics"].items():
                self.assertFalse(topic["mismatches"])
                self.assertEqual(b["groups"]*8, topic["episodes"])
                self.assertEqual(set(topic["vs"]), set(res.PLAN["comparison"])-{"student"})
                for control in topic["vs"].values():
                    for k in res.PLAN["guards"][t]:
                        student, other, diff, lo, hi = control[k]
                        self.assertAlmostEqual(student-other, diff, places=5)
                        self.assertLessEqual(lo, hi)
                        self.assertEqual(student, topic["vs"]["rule"][k][0])
            families = b["topics"]["naval"]["families_vs_rule"]
            self.assertEqual([r["groups"] for r in families.values()], [20]*3)

    def test_final_cannot_choose_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            res.ex.write(root / "report.json", {"gate": {}})
            with self.assertRaisesRegex(ValueError, "final cannot select"):
                res._targets(None, root)

    def test_swapped_commitment_rejected_before_scoring(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reports = {name: {} for name in res.ex.GPU["selected"]}
            res.ex.write(root / "report.json", reports)
            res.ex.write(root / "commitments.json", {k: "0"*64 for k in reports})
            for t in reports:
                res.ex.write(root / (t+".json"), {"split": "validation"})
            with self.assertRaisesRegex(ValueError, "choices changed"):
                res._choices(root, "0"*64, "final")
