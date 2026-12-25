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
from tests import intake_stub
from tools import conversion_intake as intake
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

    def setUp(self):
        super().setUp()
        self.place = self.root
        self.root = self.place / "releases"
        self.inventory = intake_stub.inventory(intake_stub.cache()[0])

    def ingest(self, build, inventory, *, later=None):
        return intake_stub.ingest(self.place, build, observed=inventory, later=later)

    def test_new_build_gets_its_own_folder(self):
        folder = self.ingest(stub.BUILD, self.inventory)
        source, meta = release.load(folder, stub.BUILD, release.SOURCE)
        self.assertEqual((meta["pinned"], meta["official"]), (False, False))
        self.assertEqual(source["pin.json"]["inventory"], self.inventory)
        before = files(self.root)
        self.ingest(stub.BUILD, self.inventory)
        self.assertRaisesRegex(ValueError, "different conversion", self.ingest, stub.BUILD,
                               dict(self.inventory, steam_build=4))
        self.assertEqual(files(self.root), before)
        release.compile_release(stub.BUILD, root=self.root, reference=stub.cache()[1])
        other = self.ingest(stub.BUILD + 1, dict(self.inventory, steam_build=9))
        self.assertNotEqual(folder, other)
        self.assertEqual({k: v for k, v in files(self.root).items() if k in before}, before)

    def test_wrong_or_unstable_installation(self):
        pinned = release.binding(188329)[0]["inventory"]
        self.assertRaisesRegex(ValueError, "source changed", self.ingest, 188329, {"tree_count": 3})
        self.assertRaisesRegex(ValueError, "pinned Build 188329", self.ingest, stub.BUILD, pinned)
        self.assertRaisesRegex(ValueError, "while reading", self.ingest, stub.BUILD, {"a": 1}, later={"a": 2})
        self.assertEqual(files(self.root), {})

    def test_missing_installation_is_explained(self):
        self.assertRaisesRegex(ValueError, "missing authorised input.*empires2_x2_p1.dat.*wheels/", release.ingest,
                               self.root / "nowhere", stub.BUILD, wheel=self.root / "w.whl", root=self.root)
        self.assertEqual(files(self.root), {})

    def test_refused_conversion_is_recorded(self):
        folder = self.ingest(stub.BUILD, self.inventory)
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
        self.assertEqual(rows["1"]["resources"], {})      # not stated is not zero
        other[0].id = 3
        self.assertRaisesRegex(ValueError, "misaligned", release.census, raw, 5, [1, 2])


    def test_gaia_never_hides_the_site_of_a_civilization(self):
        def make(*sites):
            return Obj(train_locations=[Obj(unit_id=s) for s in sites], secondary_projectile_unit=-1,
                       charge_projectile_unit=-1)
        gaia = [self.unit(0), self.unit(1, creatable=make(99), hit_points=9), self.unit(2, creatable=make(50)), None]
        first = [self.unit(0), self.unit(1, creatable=make(12), enabled=1), self.unit(2), None]
        other = [self.unit(0), self.unit(1, creatable=make(87)), self.unit(2), None]
        raw = Obj(civs=[Obj(units=v) for v in (gaia, first, other, [])])
        doc = release.census(raw, 5, [1, 2])
        rows = doc["objects"]
        self.assertEqual((rows["1"]["sites"], rows["1"]["gaia_sites"]), ([12, 87], [99]))
        self.assertEqual((rows["1"]["civ_sites"], rows["1"]["start_civs"]), ({"1": [12], "2": [87]}, [1]))
        self.assertEqual((rows["1"]["hp"], rows["1"]["variants"]["hp"]), (5, [[5, [1, 2]], [9, [0]]]))
        self.assertEqual((rows["2"]["sites"], rows["2"]["gaia_sites"]), ([], [50]))
        self.assertEqual(rows["0"]["variants"], {})
        self.assertEqual(doc["scope"], dict(slots={"0": 4, "1": 4, "2": 4}, empty=[3], populated=3, other_civs=[3]))
        self.assertEqual(release.census_problems(doc, {0, 1, 3}), [])
        # A shorter civilization is what the installation holds. It opens the denominator, without a contradiction.
        rules = dict(units={"1": {}, "2": {}}, civs={"1": {}, "2": {}})
        raw.civs[2].units = other[:2]
        short = release.census(raw, 5, [1, 2])
        for census, problems in ((doc, []), (short, ["civilization_slots_differ"])):
            self.assertEqual(intake.census_conflicts(5, rules, census), [])
            self.assertEqual(release.census_problems(census), problems)

    def test_gaia_only_has_what_its_own_slots_hold(self):
        units = [self.unit(uid) for uid in range(3)]
        rules = dict(units={"0": {}, "1": {}}, civs={"1": {}})
        for gaia, conflicts in ((units[:2], ["census_object_outside_its_slots"]), (units, [])):
            doc = release.census(Obj(civs=[Obj(units=gaia), Obj(units=units)]), 5, [1])
            row = doc["objects"]["2"]
            self.assertEqual((row["civs"], row["gaia_sites"], row["variants"]), ([1], [], {}))
            self.assertEqual(intake.census_conflicts(5, rules, doc), [])
            for fields in (dict(gaia_sites=[0]), dict(variants={"hp": [[5, [1]], [6, [0]]]})):
                with self.subTest(slots=len(gaia), fields=fields):
                    changed = dict(doc, objects={**doc["objects"], "2": dict(row, **fields)})
                    self.assertEqual(intake.census_conflicts(5, rules, changed), conflicts)

    def test_an_incomplete_census_is_recognized(self):
        good = stub.census(stub.cache()[0])
        self.assertEqual(release.census_problems(good), [])
        self.assertEqual(release.census_problems(None), ["object_census_missing"])

        def problems(change, *referenced):
            doc = deepcopy(good)
            change(doc)
            return release.census_problems(doc, referenced)
        self.assertEqual(problems(lambda d: d.pop("scope")), ["object_census_without_scope"])
        for uid in ("4003", max(good["objects"], key=int)):       # a gap in the middle and a cut tail
            self.assertEqual(problems(lambda d: d["objects"].pop(uid)), ["object_census_truncated"])
        self.assertEqual(problems(lambda d: d["scope"]["slots"].update({"1": 5})), ["civilization_slots_differ"])
        self.assertEqual(problems(lambda d: d["scope"]["slots"].pop("2")), ["civilization_slots_differ"])
        self.assertEqual(problems(lambda d: None, 70000), ["referenced_object_not_in_census"])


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


class EligibilityTests(unittest.TestCase):
    """An age is one condition of a record, not a permission."""
    A, B = 8201, 8202

    def convert(self, *changes):
        cache, reference = stub.cache()
        for change in changes:
            change(cache)
        files, stages = release.convert(cache, reference)
        self.assertEqual(set(stages.values()), {"ok"}, stages)
        self.rules, self.plain = (Rules.from_dict(files[k]) for k in ("extended.rules.json", "combat.rules.json"))
        self.decisions = files["bonuses.json"]
        return files

    def gain(self, name="militia", *techs, field="hp", civ="alpha"):
        new, old = (getattr(derive(r, civ, techs or ("feudal",))[0][name], field) for r in (self.rules, self.plain))
        return new - old

    def test_the_tree_or_team_effect_disables_a_record(self):
        for team in (False, True):
            with self.subTest(team=team):
                self.convert(lambda c: stub.tree(c, 1, [102, -1, -1, -1, stub.FEUDAL], team=team))
                self.assertEqual(self.decisions[str(stub.FEUDAL)], "disabled_by_tech_tree")
                self.assertEqual(self.gain(), 0)
                self.assertEqual(self.gain("militia", "feudal", "castle_age"), 5)     # the other step stays

    def test_the_tree_of_another_civilization_does_not_matter(self):
        self.convert(lambda c: stub.tree(c, 2, [102, -1, -1, -1, stub.FEUDAL]))
        self.assertEqual(self.gain(), 5)

    def test_exclusive_choices_are_left_out(self):
        def choice(cache):
            stub.bonus(cache, self.A, [[4, 74, -1, 0, 7]])
            stub.bonus(cache, self.B, [[102, -1, -1, -1, self.A]], name="Choice", civ_id=-1)
        self.convert(choice)
        self.assertEqual((self.decisions[str(self.A)], self.gain()), ("exclusive_choice_not_supported", 5))
        # A research that this civilization never reaches takes nothing away.
        self.convert(choice, lambda c: c["techs"][str(self.B)].update(civ_id=2))
        self.assertEqual((self.decisions[str(self.A)], self.gain()), ("added_on_age", 12))
        # Rewriting a record is not modelled either.
        self.convert(choice, lambda c: c["effects"].update({str(5000 + self.B): [[8, self.A, 0, -1, 1]]}))
        self.assertEqual((self.decisions[str(self.A)], self.gain()), ("exclusive_choice_not_supported", 5))

    def test_further_prerequisites(self):
        for fields in (dict(required=[101, 22]), dict(required=[101, 22], required_count=1), dict(required=[22]),
                       dict(required=[101], required_count=2)):
            with self.subTest(fields):
                self.convert(lambda c: stub.bonus(c, self.A, [[4, 74, -1, 0, 7]], **fields))
                self.assertEqual((self.decisions[str(self.A)], self.gain()), ("prerequisite_is_not_one_age", 5))

    def test_records_outside_the_review_are_named(self):
        self.convert(lambda c: stub.bonus(c, self.A, [[4, 74, -1, 0, 7]], name="Something"),
                     lambda c: stub.bonus(c, self.B, [[4, 74, -1, 0, 7]], required=[]),
                     lambda c: stub.tree(c, 1, [102, -1, -1, -1, 284]))
        self.assertEqual([self.decisions[str(k)] for k in (self.A, self.B, 284)],
                         ["unreviewed_record", "unreviewed_start_bonus", "in_catalog_but_disabled_by_tech_tree"])
        self.assertEqual(self.gain(), 5)

    def test_a_target_that_combat_adds_receives_its_effect(self):
        self.convert(lambda c: stub.bonus(c, self.A, [[4, 74, -1, 0, 5], [4, 279, -1, 0, 5]]))
        self.assertEqual(self.decisions[str(self.A)], "added_on_age")
        self.assertEqual((self.gain(), self.gain("scorpion")), (10, 5))
        self.convert(lambda c: stub.bonus(c, self.A, [[4, -1, 13, 0, 5]]),
                     lambda c: c["units"]["1234"].update(class_id=99))     # the only unconverted one
        self.assertEqual(self.decisions[str(self.A)], "added_on_age")
        for name in ("ram", *release.combat.SIEGE.values()):
            self.assertEqual(self.gain(name), 5, name)

    def test_a_record_applies_as_a_whole_or_not_at_all(self):
        cases = {
            "command_not_translated": [[4, 74, -1, 0, 5], [4, 279, -1, 9, 21 * 256 + 3]],
            "target_not_converted": [[4, 74, -1, 0, 5], [4, stub.NEW_UNIT, -1, 0, 5]],
            "form_without_its_type": [[4, 74, -1, 0, 5], [4, 1258, -1, 0, 5]]}
        for reason, commands in cases.items():
            with self.subTest(reason):
                self.convert(lambda c: stub.bonus(c, self.A, commands))
                self.assertEqual((self.decisions[str(self.A)], self.gain()), (reason, 5))
        outside = [[4, 74, -1, 0, 5], [4, 60001, -1, 0, 5]]     # an object that the cache does not hold
        self.convert(lambda c: stub.bonus(c, self.A, outside))
        self.assertEqual((self.decisions[str(self.A)], self.gain()), ("target_not_converted", 5))
        # The same command on an object that this civilization can never have changes nothing in play.
        self.convert(lambda c: stub.bonus(c, self.A, [[4, 74, -1, 0, 5], [4, 9999, -1, 0, 5]]))
        self.assertEqual((self.decisions[str(self.A)], self.gain()), ("added_on_age", 10))
        both = [[4, 74, -1, 0, 5], [4, 1258, -1, 0, 5], [4, 35, -1, 0, 5]]
        self.convert(lambda c: stub.bonus(c, self.A, both))
        self.assertEqual((self.decisions[str(self.A)], self.gain("ram")), ("added_on_age", 5))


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

    def test_every_stated_field_is_compared(self):
        change = next(c for c in release.registry()["releases"]["188329"]["changes"] if c["id"] == "gaia-walrus")
        doc = dict(releases={"188329": dict(changes=[change])})

        def walrus(**fields):
            objects = stub.census(self.cache)
            objects["objects"]["4007"].update(dict(name="Walrus", displayed_attack=7, reload_s=2.3), **fields)
            objects["objects"]["4001"]["name"] = "Walrus"      # its corpse holds other values
            found = release.compare_notes(self.cache, objects, doc)[0]
            return found["results"], {f["field"]: f["result"] for f in found["fields"]}
        fine = {"displayed_attack": "matches", "reload_s": "matches"}
        self.assertEqual(walrus(resources={"food": 400}), (["matches"], {**fine, "resources.food": "matches"}))
        self.assertEqual(walrus(resources={"food": 0}), (["differs"], {**fine, "resources.food": "differs"}))
        self.assertEqual(walrus(resources={}), (["unverified"], {**fine, "resources.food": "unverified"}))
        split = {"resources": [[{"food": 400}, [0]], [{"food": 0}, [1, 2]]]}
        self.assertEqual(walrus(resources={"food": 400}, variants=split)[0], ["differs"])
        rows = release.compare_notes(self.cache, None, doc)
        self.assertEqual(release.note_counts(rows), dict(results={"input_missing": 1}, fields={"input_missing": 3},
                                                         unchecked_numbers=0))

    def test_a_stated_number_needs_a_check_or_a_reason(self):
        change = dict(id="x", summary="食物 400，攻击 7", checks=[dict(type="object", names=["X"], fields={"a": 7})])
        self.assertEqual(release.unchecked(change), [400.0])
        doc = release.registry()
        doc["releases"]["188329"]["changes"].append(change)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            path.write_text(json.dumps(doc))
            self.assertRaisesRegex(ValueError, "without a check", release.registry, path)
            change["needs"] = "somebody"
            path.write_text(json.dumps(doc))
            release.registry(path)

    def test_only_the_restated_field_is_out_of_date(self):
        def change(**fields):
            return dict(changes=[dict(id="rider", kind="adjusted", checks=[dict(type="unit", names=["New Rider"],
                                                                                fields=fields)])])
        doc = dict(releases={"10": change(displayed_attack=5, range=3.0), "20": change(displayed_attack=6)})
        old = release.compare_notes(self.cache, None, doc)[1]
        self.assertEqual(old["results"], ["differs"])
        self.assertEqual({f["field"]: f["result"] for f in old["fields"]},
                         {"displayed_attack": "superseded", "range": "differs"})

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
