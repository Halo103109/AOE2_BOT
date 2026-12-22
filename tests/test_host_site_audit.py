"""Verify matched layouts, script identity, and the positive and negative cut cases."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_site_audit as review


class ResourceWindows(TestCase):
    def setUp(self):
        self.result = json.loads(review.RECEIPT.read_bytes())

    def test_same_budget_and_controls(self):
        data = self.result
        self.assertEqual(data["schema"], review.SCHEMA)
        self.assertIs(data["training_eligible"], False)
        self.assertEqual(data["scripts"], review.source.programs())
        review.audit_layouts(data["layouts"])
        review.audit_probes(data["thresholds"])
        observed = data["windows"]
        self.assertEqual(set(observed), set(review.source.CONDITIONS))
        self.assertEqual(len({row["input_digest"] for row in observed.values()}), len(observed))
        for label in ("coarse", "trees", "berries", "both", "blocking"):
            row = observed[label]
            self.assertEqual(set(row["seats"]), {"1", "2"})
            if label != "blocking":
                trees = label in ("trees", "both")
                seat = row["seats"]["1"]
                self.assertEqual(row["hits"]["3869"] > 0, trees)
                self.assertEqual(seat["built"]["lumber_camp"], 2 if trees else 0)
                self.assertEqual(seat["first"]["observed/lumber_camp"] is not None, trees)
                self.assertGreater(seat["helper"], 0)

    def test_reject_confounding_and_lost_negative_examples(self):
        for field in ("nodes", "obstacles"):
            layouts = deepcopy(self.result["layouts"])
            layouts[-1][field]["both"] += 1
            with self.assertRaises(ValueError):
                review.audit_layouts(layouts)
        for key, n, field in (("forest", 4, "visible"), ("forest", 1, "wood"),
                              ("forest", 2, "supply"), ("berry", 2, "food"), ("herd", 2, "food")):
            cuts = deepcopy(self.result["thresholds"])
            cuts["rows"][key][n][field] += 1
            with self.assertRaisesRegex(ValueError, "boundary"):
                review.audit_probes(cuts)

    def test_exclude_incomplete_scenarios(self):
        base = dict(status="running", failure=None, manual_empty=[], seed=11,
                    training_eligible=False, finished_window=True, tick=2400, hz=2, seconds=1200,
                    seats={"1": {}, "2": {}})
        for field, bad in (("training_eligible", True), ("seed", 12), ("failure", "early"),
                           ("tick", 2399), ("finished_window", False), ("manual_empty", [1])):
            v = dict(kind="both", hits=self.result["windows"]["both"]["hits"], run=dict(base, **{field: bad}))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                review.window(v, "both")
