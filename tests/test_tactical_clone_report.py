"""Offline consistency checks for the public aggregate report. No release gate bypass."""
import unittest
from training.tactical_clone.archive import ROOT, PLANS, PACKAGE, encoded, load, stamp
from training.tactical_clone.checks import criteria


class TacticalReport(unittest.TestCase):
    def setUp(self):
        self.directory = ROOT / PLANS
        self.plan = load(self.directory / "study-plan-v1.json")
        self.results = load(self.directory / "study-v1.json")
        self.proof = load(self.directory / "verification-v1.json")

    def test_lock_and_notebook_match_aggregate(self):
        proof, data = self.proof, self.results
        self.assertEqual(stamp(encoded(self.plan)), data["plan_sha256"])
        self.assertEqual(proof["preregistration"], data["plan_sha256"])
        self.assertEqual(proof["public_summary_logical_sha256"], stamp(encoded(data)))
        lock = proof["cli"]["before_holdout"]
        self.assertFalse(lock["diagnostics_present"])
        self.assertEqual(lock["model_sha256"], data["model_sha256"])
        self.assertEqual(lock["control_sha256"], data["training"]["shuffled_weights"])
        self.assertEqual(lock["train_examples_sha256"], data["examples_sha256"])
        for p in self.plan["pilots"]:
            self.assertEqual(stamp((self.directory / p["results"]).read_text("utf8").encode()), p["sha256"])
        note = ROOT / PACKAGE / "clone_training.ipynb"
        self.assertEqual(proof["notebook"]["source_sha256"], stamp(note.read_text("utf8").encode()))
        cells = [c for c in load(note)["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), proof["notebook"]["executed_cells"])
        self.assertFalse(any(c["outputs"] for c in cells))

    def test_preserve_failed_criteria_and_group_denominators(self):
        data, plan = self.results, self.plan
        self.assertFalse(data["calibrated"] or data["native_trials"] or data["release"])
        test = data["evaluation"]
        self.assertEqual(criteria(plan, test), test["criteria"])
        self.assertFalse(test["criteria"]["passed"])
        cases = len(plan["diagnostics"]["layouts"]) * len(plan["diagnostics"]["riders"])
        conditions = len(plan["variants"]) + len(plan["challenge_only"])
        self.assertEqual(cases * conditions, test["overall"]["cases"])
        self.assertEqual(test["runs"], 2 * cases * conditions * len(plan["policies"]))
        self.assertEqual(test["mirror_mismatch"], [])
        for row in test["by_condition"].values():
            self.assertEqual(row["cases"], cases)
            for item in row["paired_utility"].values():
                self.assertEqual(cases, sum(item[k] for k in ("improved", "tied", "worse")))
        for stage in (data["training"], test["holdout_teacher"]):
            tally = stage["agreement"]
            self.assertEqual(tally["rows"], sum(sum(x.values()) for x in tally["by_label"].values()))
            self.assertEqual(tally["correct"], sum(v.get(k, 0) for k, v in tally["by_label"].items()))


if __name__ == "__main__":
    unittest.main()
