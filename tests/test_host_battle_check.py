"""Public evidence only. Integration with the two private profiles is a separate check."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools import host_battle_check as check
from tools import host_battle_profile as battle
from tools import host_world_check as world


class BattleTests(TestCase):
    def test_unassisted_opening_stops_remain_explicit(self):
        row = json.loads(check.RECEIPT.with_name("host-strict.json").read_bytes())
        overlay = json.loads(check.RECEIPT.read_bytes())
        self.assertEqual((row["rules"], row["index"]), (overlay["rules"], overlay["index"]))
        self.assertIs(row["training_eligible"], False)
        self.assertEqual(row["fixture"], "single-active-seat")
        stops = {"net075": (3701, "node:field:59"), "core060": (3701, "node:field:59"),
                 "mirror010f": (3630, "unavailable:object:1252"),
                 "official": (12, "manager:set-difficulty-parameter"),
                 "rehoboam180k": (623, "threat:observed-damage-only")}
        self.assertEqual(set(row["samples"]), set(stops))
        for key, value in row["samples"].items():
            self.assertFalse(value["ok"])
            self.assertEqual((value["scans"], value["end_tick"]), (0, 0))
            self.assertEqual((value["rule"], value["reason"]), stops[key])
            self.assertEqual(len(value["digest"]), 64)

    def test_both_clocks_and_the_simultaneous_orders(self):
        row = json.loads(check.RECEIPT.read_bytes())
        check.check(row)
        for key, value in (("lead", 0), ("fork", False), ("impact", 1),
                           ("radius", 1), ("moving", False), ("splash", 1)):
            changed = deepcopy(row)
            changed["shots"]["4/leading"][key] = value
            with self.assertRaises(ValueError, msg=key):
                check.check(changed)
        for key in ("2", "4"):
            self.assertEqual([row["shots"][key+"/"+c]["result"] for c in
                              ("standing", "crossing", "leading")], ["hit", "miss", "hit"])
            self.assertEqual(row["shots"][key+"/near"]["hp_loss"], [38, 14])
            self.assertEqual(row["shots"][key+"/far"]["hp_loss"], [38, 0])
        row["production"]["finished"] -= 1
        with self.assertRaises(ValueError):
            check.check(row)

    def test_extra_observations_cannot_change_program_identity_or_rules(self):
        from tools import host_reference

        root = check.RECEIPT
        ref = json.loads(root.with_name("host-strict-ref.json").read_bytes())
        first = json.loads(root.with_name("host-strict.json").read_bytes())
        self.assertEqual(ref["rules"], first["rules"])
        self.assertNotEqual(ref["index"], first["index"])
        self.assertEqual(ref["samples"].keys(), first["samples"].keys())
        self.assertIs(ref["training_eligible"], False)
        for key, row in ref["samples"].items():
            self.assertEqual(row["digest"], first["samples"][key]["digest"])
            self.assertFalse(row["ok"])
            self.assertEqual((row["end_tick"], row["scans"]), (0, 0))
        self.assertEqual(ref["samples"]["mirror010f"]["reason"], "point:unchecked-search-center")
        self.assertEqual(ref["samples"]["rehoboam180k"]["reason"], "manager:up-set-offense-priority")
        summary = json.loads(host_reference.SUMMARY.read_bytes())
        self.assertEqual([summary[k] for k in ("flags", "resources", "children")], [327, 9, 2])
        with TemporaryDirectory() as d:
            root = Path(d)
            (root/host_reference.LOCAL).write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "changed"):
                host_reference.load(root)

    def test_overlay_keeps_labor_changes_and_refuses_ambiguous_edits(self):
        base = {"types": {"base": 1}, "techs": {"a": 1}, "label": "base", "rates": {"wood": .1},
                "civilizations": {"one": {"disabled": ["old"], "effects": ["base"]}}}
        work = deepcopy(base)
        work["civilizations"]["one"]["effects"].append("gather")
        work["types"]["fish_trap"] = 2
        work["techs"]["a"] = 7
        combat = deepcopy(base)
        combat["types"]["rock"] = 3
        combat["techs"]["lead"] = 2
        combat["civilizations"]["one"]["disabled"].append("lead")

        def merge(other):
            return battle.compose(base, work, other, ["rock"], ["lead"])

        merged = merge(combat)
        self.assertEqual(merged["types"], {"base": 1, "fish_trap": 2, "rock": 3})
        self.assertEqual(merged["techs"], {"a": 7, "lead": 2})
        self.assertEqual(merged["civilizations"]["one"],
                         {"disabled": ["lead", "old"], "effects": ["base", "gather"]})
        self.assertNotIn("rock", work["types"])
        self.assertEqual(combat["civilizations"]["one"]["effects"], ["base"])
        for operation in (lambda x: x["types"].update(base=5), lambda x: x["techs"].pop("lead"),
                          lambda x: x["rates"].clear(), lambda x: x["civilizations"].clear(),
                          lambda x: x["civilizations"]["one"]["disabled"].remove("old")):
            edited = deepcopy(combat)
            operation(edited)
            with self.assertRaises(ValueError):
                merge(edited)

    def test_systems_and_inputs_are_not_overwritten(self):
        before = {"systems": {"battlefield": {"elevation": 1}, "harvest": {}}}
        settings = {"battlefield": {"weapons": {"rock": {}}}, "projectiles": {}, "timing": {}}
        joined = battle.combine(before, settings)
        self.assertEqual(joined["systems"]["battlefield"], {"elevation": 1, "weapons": {"rock": {}}})
        self.assertNotIn("weapons", before["systems"]["battlefield"])
        with self.assertRaises(ValueError):
            battle.combine(joined, settings)
        with TemporaryDirectory() as d:
            file = Path(d)/"input.json"
            raw = b'{"single":1}'
            file.write_bytes(raw)
            self.assertEqual(battle.checked(file, sha256(raw).hexdigest()), {"single": 1})
            with self.assertRaises(ValueError):
                battle.checked(file, "a"*64)

    def test_inventory_and_blast_metadata_have_independent_guards(self):
        index = {"units": {"4": {"age": 2}, "42": {"age": 4}}}
        valid = {"4": {"id": 4, "age": 2, "class_id": 0}, "42": {"id": 42, "age": 4, "class_id": 54}}

        def bind(units):
            raw = json.dumps({"units": units}).encode()
            world.bind_inventory(index, raw, sha256(raw).hexdigest())

        for edit in ({"age": 1}, {"age": 4.0}, {"class_id": True}, {"class_id": 70}, {"id": 41}):
            changed = deepcopy(valid)
            changed["42"].update(edit)
            with self.assertRaises(ValueError):
                bind(changed)
            self.assertNotIn("inventory_classes", index)
        with self.assertRaises(ValueError):
            bind({"4": valid["4"]})
        bind(valid)
        self.assertEqual(index["inventory_classes"], {"4": 0, "42": 54})
        with self.assertRaises(ValueError):
            bind(valid)
        self.assertEqual(battle.blast_fields({"blast_radius": .3000000119, "blast_level": 2}),
                         {"blast_radius100": 30, "blast_level": 2})
        for value in (True, -1, .345, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                battle.blast_fields({"blast_radius": value, "blast_level": 2})
