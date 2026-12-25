"""Release binding, write-once folders and the age-bonus extension. Synthetic data only."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from sim import Rules
from sim.civilizations import derive
from tests import conversion_stub as stub
from tools import conversion_release as release
from tools import sim_data as data


def files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class RegistryTests(Folder):
    def test_latest_official_release_is_pinned(self):
        doc = release.registry()
        self.assertEqual(doc["latest"], 188329)
        pin, baseline = release.binding(188329, doc)
        self.assertEqual((pin["build"], baseline["build"]), (188329, 188329))
        self.assertIsNone(release.binding(185872, doc))
        self.assertIsNone(release.binding(stub.BUILD, doc))
        self.assertTrue(doc["previews_not_used"])

    def test_invalid_registries_are_refused(self):
        good = release.registry()

        def refuse(message, change):
            doc = deepcopy(good)
            change(doc)
            path = self.root / "registry.json"
            path.write_text(json.dumps(doc))
            self.assertRaisesRegex(ValueError, message, release.registry, path)
        rows = good["releases"]["188329"]["changes"]
        refuse("official page", lambda d: d["releases"]["188329"].update(url="https://example.org/188329/"))
        refuse("newest", lambda d: d.update(latest=185872))
        refuse("repeated", lambda d: d["releases"]["188329"]["changes"].append(rows[0]))
        refuse("neither", lambda d: d["releases"]["188329"]["changes"].append(dict(id="x", checks=[])))
        path = self.root / "twice.json"
        path.write_text('{"schema": 1, "schema": 2}')
        self.assertRaisesRegex(ValueError, "duplicate key", release.registry, path)


class FolderTests(Folder):
    meta = dict(schema="demo", build=5)

    def test_write_once_and_bound_to_a_build(self):
        folder = release.install(self.root / "5", {"a.json": {"x": 1}}, self.meta)
        before = files(self.root)
        release.install(folder, {"a.json": {"x": 1}}, self.meta)
        self.assertRaisesRegex(ValueError, "different conversion", release.install, folder, {"a.json": {"x": 2}},
                               self.meta)
        self.assertEqual(files(self.root), before)
        self.assertEqual(release.load(folder, 5, "demo")[0], {"a.json": {"x": 1}})
        self.assertRaisesRegex(ValueError, "requested Build 6", release.load, folder, 6, "demo")
        self.assertRaisesRegex(ValueError, "not a other", release.load, folder, 5, "other")
        (folder / "b.json").write_text("{}")
        self.assertRaisesRegex(ValueError, "unlisted", release.load, folder, 5, "demo")
        (folder / "b.json").unlink()
        (folder / "a.json").write_text('{"x": 3}')
        self.assertRaisesRegex(ValueError, "changed after", release.load, folder, 5, "demo")

    def test_versions_never_share_or_touch_the_pinned_folders(self):
        old, new = release.home(188329), release.home(stub.BUILD)
        self.assertNotEqual(old, new)
        for folder in (old, new):
            self.assertEqual(folder.parent, data.WORK / "releases")
        for bad in (0, -1, "188329", True):
            self.assertRaises(ValueError, release.home, bad)


class IngestTests(Folder):
    """The parser and the installation are replaced, every check around them is real."""

    def ingest(self, build, inventory, *, later=None):
        cache, _ = stub.cache(build)
        raw = Obj(version="demo")
        views = iter([inventory, later or inventory])
        with (patch.object(data, "inventory", lambda game: next(views)), patch.object(data, "read_dat", lambda *a: raw),
              patch.object(data, "extract", lambda *a: cache), patch.object(data, "audit", lambda *a: {"build": build}),
              patch.object(data, "labels", lambda path: {}),
              patch.object(release, "census", lambda *a: stub.census(cache))):
            return release.ingest(Path("game"), build, wheel=Path("wheel"), root=self.root)

    def test_new_build_gets_its_own_folder(self):
        folder = self.ingest(stub.BUILD, {"tree_count": 3})
        source, meta = release.load(folder, stub.BUILD, release.SOURCE)
        self.assertEqual((meta["pinned"], meta["official"]), (False, False))
        self.assertEqual(source["pin.json"]["inventory"], {"tree_count": 3})
        before = files(self.root)
        self.ingest(stub.BUILD, {"tree_count": 3})
        self.assertRaisesRegex(ValueError, "different conversion", self.ingest, stub.BUILD, {"tree_count": 4})
        self.assertEqual(files(self.root), before)
        release.compile_release(stub.BUILD, root=self.root, reference=stub.cache()[1])
        other = self.ingest(stub.BUILD + 1, {"tree_count": 9})
        self.assertNotEqual(folder, other)
        self.assertEqual({k: v for k, v in files(self.root).items() if k in before}, before)

    def test_wrong_or_unstable_installation(self):
        pinned = release.binding(188329)[0]["inventory"]
        self.assertRaisesRegex(ValueError, "source changed", self.ingest, 188329, {"tree_count": 3})
        self.assertRaisesRegex(ValueError, "pinned Build 188329", self.ingest, stub.BUILD, pinned)
        self.assertRaisesRegex(ValueError, "while reading", self.ingest, stub.BUILD, {"a": 1}, later={"a": 2})
        self.assertEqual(files(self.root), {})

    def test_refused_conversion_is_recorded(self):
        folder = self.ingest(stub.BUILD, {"tree_count": 3})
        with patch.object(release.combat, "convert", side_effect=ValueError("unreviewed area weapon")):
            done = release.compile_release(stub.BUILD, root=self.root, reference=stub.cache()[1])
        kept, meta = release.load(done, stub.BUILD, release.CONVERTED)
        self.assertEqual(meta["stages"]["catalog"], "ok")
        self.assertIn("unreviewed area weapon", meta["stages"]["combat"])
        self.assertEqual(set(kept), {"match.rules.json", "lookup.json"})
        self.assertTrue(folder.exists())


class CensusTests(unittest.TestCase):
    def unit(self, uid, **changes):
        fields = dict(id=uid, name=f"U{uid}", language_dll_name=uid, type=70, class_=6, hit_points=5, hide_in_editor=0,
                      enabled=0, dead_unit_id=-1, blood_unit_id=-1, type_50=None, creatable=None, building=None)
        return Obj(**{**fields, **changes})

    def test_every_slot_and_start_flag(self):
        make = Obj(train_locations=[Obj(unit_id=12), Obj(unit_id=-1)], secondary_projectile_unit=-1,
                   charge_projectile_unit=7)
        fight = Obj(projectile_unit_id=9, displayed_attack=3, reload_time=2.0)
        site = Obj(head_unit=-1, stack_unit_id=4, transform_unit=-1, pile_unit=-1,
                   annexes=[Obj(unit_id=-1), Obj(unit_id=8)])
        gaia = [self.unit(0), None, self.unit(2)]
        first = [self.unit(0, enabled=1), self.unit(1, creatable=make, type_50=fight, building=site), self.unit(2)]
        other = [self.unit(0, enabled=1), None, None]
        raw = Obj(civs=[Obj(units=gaia), Obj(units=first), Obj(units=other)])
        rows = release.census(raw, 5, [2, 1], {1: "Shown"})["objects"]
        self.assertEqual(set(rows), {"0", "1", "2"})
        self.assertEqual(rows["0"]["start_civs"], [1, 2])
        self.assertEqual((rows["1"]["name"], rows["2"]["name"]), ("Shown", "U2"))
        self.assertEqual(rows["1"]["sites"], [12])
        self.assertEqual(rows["1"]["links"], dict(charge_projectile=7, projectile=9, stack=4, annex1=8))
        other[0].id = 3
        self.assertRaisesRegex(ValueError, "misaligned", release.census, raw, 5, [1, 2])


class BonusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache, reference = stub.cache()
        cls.files, cls.stages = release.convert(cls.cache, reference)

    def test_tiered_bonus_applies_with_each_age(self):
        self.assertEqual(set(self.stages.values()), {"ok"})
        self.assertEqual(self.files["bonuses.json"][str(stub.FEUDAL)], "added_on_age")
        rules = Rules.from_dict(self.files["extended.rules.json"])
        plain = Rules.from_dict(self.files["combat.rules.json"])

        def gain(civ, *techs):
            return derive(rules, civ, techs)[0]["militia"].hp - derive(plain, civ, techs)[0]["militia"].hp
        self.assertEqual([gain("alpha"), gain("alpha", "feudal"), gain("alpha", "feudal", "castle_age")], [0, 5, 10])
        self.assertEqual(gain("beta", "feudal", "castle_age"), 0)

    def test_trade_off_is_all_or_nothing(self):
        self.assertEqual(self.files["bonuses.json"][str(stub.TRADE_OFF)], "command_not_translated")
        rows = self.files["extended.rules.json"]["civilizations"]["alpha"]["on_research"]["feudal"]
        self.assertFalse(any(e["multiply"] for e in rows))

    def test_original_conversion_is_kept_and_not_extended_twice(self):
        self.assertFalse(any("on_research" in c for c in self.files["combat.rules.json"]["civilizations"].values()))
        doc, index = self.files["extended.rules.json"], self.files["lookup.json"]
        self.assertRaisesRegex(ValueError, "already present", release.staged_bonuses, self.cache, doc, index)


class NotesTests(unittest.TestCase):
    def setUp(self):
        self.cache, _ = stub.cache()

    def check(self, objects=None, **fields):
        return release._verify(fields, self.cache, objects)

    def test_values_names_and_access(self):
        rider = dict(type="unit", names=["New Rider"])
        self.assertEqual(self.check(**rider, fields={"range": 0.0, "displayed_attack": 6}), "matches")
        self.assertEqual(self.check(**rider, fields={"displayed_attack": 7}), "differs")
        self.cache["units"][str(stub.TWIN)]["displayed_attack"] = 5   # a shared name must agree everywhere
        self.assertEqual(self.check(**rider, fields={"displayed_attack": 6}), "differs")
        self.assertEqual(self.check(type="unit", names=["Nobody"], fields={}), "name_not_found")
        # A record outside every tree is no proof that players have it.
        self.assertEqual(self.check(type="tech", names=["Leftover research"], fields={}), "name_not_found")
        self.assertEqual(self.check(type="removed", names=["Leftover research"]), "matches")
        self.assertEqual(self.check(type="removed", names=["New Drill"]), "differs")
        for civ, present, result in (("alpha", True, "matches"), ("beta", True, "differs"), ("beta", False, "matches"),
                                     ("omega", True, "name_not_found")):
            self.assertEqual(self.check(type="access", civ=civ, present=present, names=["New Drill"]), result)

    def test_objects_need_the_census(self):
        snake = dict(type="object", names=["Snake"], fields={"displayed_attack": 2})
        self.assertEqual(self.check(**snake), "input_missing")
        self.assertEqual(self.check(stub.census(self.cache), **snake), "matches")

    def test_newer_release_replaces_an_older_statement(self):
        def change(value):
            check = dict(type="unit", names=["New Rider"], fields={"displayed_attack": value})
            return dict(changes=[dict(id="rider", kind="adjusted", checks=[check])])
        doc = dict(releases={"10": change(5), "20": change(6), "2000000": change(9)})
        rows = release.compare_notes(self.cache, None, doc)
        self.assertEqual([(r["build"], r["results"]) for r in rows], [(20, ["matches"]), (10, ["superseded"])])


class DiffTests(unittest.TestCase):
    def test_added_removed_and_changed_records(self):
        old, _ = stub.cache(1)
        new = deepcopy(old)
        new["build"] = 2
        del new["units"][str(stub.TWIN)]
        new["units"]["9000"] = dict(old["units"]["74"], id=9000)
        new["units"]["74"]["hp"] += 1
        rows = release.compare_builds(old, new)["sections"]["units"]
        self.assertEqual(rows, dict(added=["9000"], removed=[str(stub.TWIN)], changed={"74": ["hp"]}))
        self.assertRaises(ValueError, release.compare_builds, old, old)


if __name__ == "__main__":
    unittest.main()
