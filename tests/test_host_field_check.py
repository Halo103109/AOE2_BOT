"""Validate aggregate field probes without the game, packages or simulation host."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase

from tools import host_field_check as check, host_world_check as world


class FieldTests(TestCase):
    def setUp(self):
        self.ref = json.loads(check.RECEIPT.read_bytes())
        self.data = self.ref["evidence"]

    def test_probe_coverage_and_disclosures(self):
        check.verify(self.ref, self.data)
        self.assertTrue(self.ref["isolated"])
        self.assertFalse(self.ref["training_eligible"])
        self.assertEqual(set(self.data["probes"]),
                         {k+"/"+n for k in ("own", "visible", "type") for n in check.TARGETS})
        for mode, count in (("object", 73), ("type", 10)):
            fields = self.data["fields"][mode]
            self.assertEqual(len(fields), count)
            self.assertEqual(sum(fields.values()),
                             sum(r["references"][mode] for r in self.data["source"].values()))
        total, approximations = 0, 0
        for name, row in self.data["probes"].items():
            scope = "type" if name.startswith("type/") else "object"
            self.assertEqual(row["total"], len(self.data["fields"][scope]))
            self.assertLessEqual(set(row["tagged"]), set(self.data["fields"][scope]))
            self.assertFalse(row["failed"])
            total += row["total"]
            approximations += len(row["tagged"])
        self.assertEqual((total, approximations), (780, 266))
        self.assertNotIn("78", self.data["probes"]["own/archer"]["tagged"])
        self.assertIn("70", self.data["probes"]["visible/archer"]["tagged"])

    def test_original_instruction_returns(self):
        cuts = self.data["cuts"]
        self.assertEqual(cuts["rehoboam180k"], dict(rule=1152, field=70, before=1, after=0))
        for name, pc in (("core060", 1813), ("net075", 1813), ("mirror010f", 1499)):
            self.assertEqual(cuts[name], dict(rule=pc, field=79,
                                              attempts={"spearman": [0, 1], "scout": [0, 1]}))

    def test_do_not_approve_failed_probes(self):
        self.data["probes"]["own/scout"]["failed"] = [79]
        with self.assertRaises(ValueError):
            check.verify(check.packet(self.data), self.data)
        with self.assertRaises(ValueError):
            check.verify(self.ref, self.data)

    def test_partial_metadata_is_not_bound_after_a_mismatch(self):
        index = {"types": {"one": {"id": 1}, "two": {"id": 2}}}
        before = deepcopy(index)
        units = {"1": dict(id=1, class_id=0, frame_delay=15), "2": dict(id=2, class_id=4)}
        raw = json.dumps(dict(units=units)).encode()
        with self.assertRaisesRegex(ValueError, "frame delay"):
            world.bind_classes(index, raw, sha256(raw).hexdigest(), frames=True)
        self.assertEqual(index, before)
        units["2"]["frame_delay"] = 0
        raw = json.dumps(dict(units=units)).encode()
        world.bind_classes(index, raw, sha256(raw).hexdigest(), frames=True)
        self.assertEqual(index["types"]["one"]["frame_delay"], 15)
        self.assertEqual(index["types"]["two"]["frame_delay"], 0)
