"""Check the local-only transfer without requiring an installation or a network."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import export_studio as studio


class ControllerExport(unittest.TestCase):
    def test_only_pinned_inputs_and_no_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            releases = root / "zips"
            releases.mkdir()
            data = {}
            for key in ("core060", "net075"):
                raw = key.encode()
                (releases / f"AOE2_BOT-{key}.zip").write_bytes(raw)
                data[key] = (key, key, sha256(raw).hexdigest())
            with patch.object(studio.opening, "ARCHIVES", data):
                for _ in range(2):
                    self.assertEqual(studio.write_controllers(releases, root), ["core060", "net075"])
                registry = root / "local-ai" / "registry.json"
                config = json.loads(registry.read_bytes())
                self.assertTrue(all(v["approximate"] and v["gather"] for v in config.values()))
                self.assertTrue(all(v["require_civ"] for v in config.values()))
                self.assertNotIn(tmp, registry.read_text())
                registry.write_text("changed")
                with self.assertRaisesRegex(ValueError, "keep existing"):
                    studio.write_controllers(releases, root)
                self.assertEqual(registry.read_text(), "changed")
                (releases / "AOE2_BOT-core060.zip").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "release changed"):
                    studio.write_controllers(releases, root / "second")
                self.assertFalse((root / "second").exists())


@unittest.skipUnless(os.environ.get("AOE2_SIM_ROOT") and os.environ.get("AOE2_SOURCE_PROFILES"),
                     "requires explicit local source profiles and simulator")
class ProfileExport(unittest.TestCase):
    def test_export_matches_host_and_is_idempotent(self):
        studio.opening.use_sim(Path(os.environ["AOE2_SIM_ROOT"]))
        from sim import converted
        from sim.per.host_catalog import Catalog
        home = Path(os.environ["AOE2_SOURCE_PROFILES"])
        catalog, book = studio.battle.profile(home, reference=True)
        with TemporaryDirectory() as tmp:
            target = Path(tmp)
            receipt = studio.write(home, target)
            self.assertEqual(receipt, studio.write(home, target))
            self.assertEqual(receipt["build"], 188329)
            self.assertFalse(receipt["training_eligible"])
            battle = converted.load("arena", target)
            match = converted.load("match", target)
            self.assertEqual(catalog.rules.fingerprint, match.rules.fingerprint)
            self.assertEqual(battle.rules.fingerprint, match.rules.fingerprint)
            self.assertEqual(match.options, json.loads(studio.encode(book)))
            self.assertEqual(battle.options["projectiles"], book["systems"]["projectiles"])
            self.assertEqual(Catalog(match.rules, converted.load_index(match)).digest, catalog.digest)
            match.options_path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "differs"):
                studio.write(home, target)
            self.assertEqual(match.options_path.read_text(), "{}")
