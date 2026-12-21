import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.apprentice import battle_audit, battle_set, dataset


class PublishedArchive(unittest.TestCase):
    def test_source_and_split_receipt(self):
        path = dataset.PROJECT / "experiments" / "apprentice-battle-v2.json"
        stored = json.loads(path.read_bytes())
        self.assertEqual(stored["protocol"], battle_set.PROTOCOL)
        self.assertEqual(stored["sources"], dataset.fingerprint(battle_set.SOURCES))
        self.assertFalse(stored["excluded"])
        for key in ("errors", "warnings"):
            self.assertEqual(stored["totals"][key], 0)
        for key in ("train", "validation", "final"):
            count = sum(a[key] for a in stored["rows"].values())
            self.assertEqual(count, stored["splits"][key]["rows"])
        self.assertEqual(stored["mirrors"], 5040)
        self.assertEqual(set(stored["training"]), set(battle_audit.battle.TOPICS))
        for t, r in stored["training"].items():
            self.assertEqual(r["groups"], 300)
            self.assertEqual(r["conflicting_states"], 0)
            self.assertEqual(sum(r["labels"].values()), stored["rows"][t]["train"])
            stats = stored["development"]["topics"][t]
            self.assertEqual((stats["groups"], stats["rows"]), (60, 240))
            self.assertIn("never_fired", stats["metrics"])

    def test_cannot_use_study_as_pilot(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = dict(protocol=battle_set.PROTOCOL, groups=battle_set.design("study"))
            for name, obj in (("plan", plan), ("manifest", {}), ("audit", {})):
                (root / (name + ".json")).write_text(dataset.encode(obj), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "protocol"):
                battle_audit.pilot_contrast(root)
