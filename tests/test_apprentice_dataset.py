"""Checks for disjoint grouped collections, immutable evidence, and independent restart."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.apprentice import camp_set as camps, dataset


def fixture(spec):
    row = dict(topic="test", group=spec["group"], x={"health": spec["hp"]},
               legal=["keep", "stop"], label="keep")
    return [dict(row=row, evidence={"score": 4}), dict(row=None, evidence={"failure": "rejected"})]


class CampSetTests(unittest.TestCase):
    def test_disjoint_plan_across_all_parameters_and_stages(self):
        seen = {camps.geometry(camps.teacher.params(i)) for i in (*range(128), 160)}
        for stage, expected in (("pilot", (8, 2, 2)), ("study", (336, 72, 72))):
            plan = camps.design(stage)
            self.assertEqual(plan, camps.design(stage))
            self.assertEqual(Counter(g["split"] for g in plan), dict(zip(dataset.SPLITS, expected)))
            for spec in plan:
                shapes = [camps.teacher.params(i) for i in spec["indices"]]
                geometry = {camps.geometry(p) for p in shapes}
                self.assertEqual(len(geometry), 1)
                self.assertTrue(seen.isdisjoint(geometry))
                seen.update(geometry)
                self.assertEqual(len({p["amount"] for p in shapes}), 1 if stage == "pilot" else 3)
        self.assertEqual(dataset.digest(plan), "df4eae203da423cefe4e2e47a5d7e25264700b74e50526e7c488bf2106f1bc1f")

    def test_mirror_disagreement_is_excluded_and_preserved(self):
        def fake(resource, i, *, mirror=False):
            return dict(group="camp:7", label=str(mirror)), {"failure": None, "visible": mirror}

        with patch.object(camps.teacher, "sample", fake):
            rows = camps.generate(dict(group="camp:test", indices=[7], mirror=True))
        self.assertEqual(len(rows), 3)
        for item in rows:
            self.assertIsNone(item["row"])
            self.assertTrue(item["evidence"]["mirrored"]["visible"])
            self.assertEqual(item["evidence"]["failure"], "mirror disagreement")


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.specs = [dict(split=s, group=f"role:{i}", hp=i) for i, s in enumerate(dataset.SPLITS)]

    def run_local(self, fn=fixture, **kwargs):
        if "resume" not in kwargs:
            kwargs["directory"] = self.folder
        with patch("builtins.print"):
            return dataset.collect("unit", self.specs, fn, protocol="test-v1", sources=(), **kwargs)

    def test_restart_after_partial_output_checks_existing_groups(self):
        def fail(spec):
            if spec["hp"] == 1:
                raise RuntimeError("interrupt")
            return fixture(spec)

        with self.assertRaises(RuntimeError):
            self.run_local(fail)
        root, = (self.folder / "training").iterdir()
        self.assertFalse((root / "manifest.json").exists())
        seen = []

        def resume(spec):
            seen.append(spec["hp"])
            return fixture(spec)

        self.run_local(resume, resume=root)
        self.run_local(resume, resume=root)
        self.assertEqual(seen, [1, 2])
        manifest = json.loads((root / "manifest.json").read_bytes())
        self.assertEqual(manifest["excluded"], {"rejected": 3})
        self.assertEqual(manifest["totals"]["valid_rows"], 3)
        for s in dataset.SPLITS:
            rows = json.loads((root / (s + ".json")).read_bytes())
            self.assertEqual(dataset.digest(rows), manifest["splits"][s]["sha256"])
            self.assertNotIn("evidence", rows[0])
        self.specs[0]["hp"] = 10
        self.assertRaises(ValueError, self.run_local, resume=root)

    def test_corruption_or_mixed_groups_is_not_silently_overwritten(self):
        root = self.run_local()
        item = root / "groups/00000.json"
        item.write_bytes(item.read_bytes().replace(b'"score":4', b'"score":5'))
        self.assertRaises(ValueError, self.run_local, resume=root)
        self.assertIn(b'"score":5', item.read_bytes())
        self.specs[0]["group"] = self.specs[1]["group"]
        self.assertRaises(ValueError, self.run_local)

    def test_parallel_equal_to_serial(self):
        seq = self.run_local()
        parallel = self.run_local(workers=2)
        self.assertEqual((seq / "manifest.json").read_bytes(), (parallel / "manifest.json").read_bytes())

    def test_invalid_worker_count_and_labels(self):
        for workers in (0, -1, True, 33):
            self.assertRaises(ValueError, self.run_local, workers=workers)
        def invalid(spec):
            items = fixture(spec)
            items[0]["row"]["x"] = {"seed": 42}
            return items
        self.assertRaises(ValueError, self.run_local, invalid)
        self.assertFalse(any(self.folder.rglob("manifest.json")))
