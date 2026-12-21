"""Synthetic conversion checks, plus a read-only replay if a local catalog is available."""
from copy import deepcopy
import unittest

from sim import Rules
from tools import sim_combat_profile as profile, sim_catalog, sim_data, sim_profile


def selectors():
    return {"techs": {"93": {"effect_id": 9}, "437": {"effect_id": 4}},
            "effects": {"9": [[0, 10, -1, 19, 1], [0, 10, -1, 19, 1], [0, 12, -1, 19, 3]],
                        "4": [[0, -1, 7, 11, 100], [5, -1, 7, 10, .9]]}}


class CombatConversionTests(unittest.TestCase):
    def test_separate_projectile_and_shooter_class(self):
        cache = selectors()
        lead, accuracy = profile._selectors(cache)
        self.assertEqual((lead, accuracy), ({10: 1, 12: 3}, {7}))
        for pid, cid in ((10, 7), (11, 7), (10, 6), (12, 6)):
            with self.subTest(pid=pid, cid=cid):
                notes = []
                shot = profile._weapon(dict(id=1, projectile_id=pid, class_id=cid), lead, accuracy, notes, .75)
                self.assertEqual("lead_tech" in shot, pid == 10)
                self.assertEqual("accuracy_tech" in shot, cid == 7)
                self.assertEqual(bool(notes), pid == 12)
        cache["effects"]["9"][1][4] = 3
        with self.assertRaisesRegex(ValueError, "Ballistics"):
            profile._selectors(cache)
        cache = selectors()
        cache["effects"]["4"][0][4] = 98
        with self.assertRaisesRegex(ValueError, "Thumb Ring"):
            profile._selectors(cache)

    def test_explicit_incidental_shot_and_area_policies(self):
        notes = []
        bolt = profile._weapon(dict(id=279, projectile_id=11, class_id=44), {}, set(), notes, .4)
        self.assertEqual((bolt["mode"], bolt["spread"]), ("pierce", .4))
        self.assertTrue(notes)
        hollow = {"id": 36, "blast_radius": .5, "projectile_id": 23, "class_id": 44}
        self.assertEqual(profile._weapon(hollow, {}, set(), [], .4)["mode"], "ground")
        self.assertEqual(profile._blast(hollow)["friendly_fire"], "all")
        self.assertEqual(profile._blast(dict(id=422, blast_radius=1))["target_groups"], ["structures"])
        for bad in (dict(id=422, blast_radius=0), dict(id=99, blast_radius=2)):
            self.assertRaises(ValueError, profile._blast, bad)

    def test_no_wrong_build_or_untracked_outputs(self):
        info = dict(schema="sim.catalog.index.v1", build=1, source_sha256="wrong")
        for build in (1, 2):
            self.assertRaisesRegex(ValueError, "mixed source", profile.convert, dict(build=build), {}, info)
        for spread in (0, True, float("nan"), -1):
            self.assertRaises(ValueError, profile.convert, {}, {}, {}, spread=spread)
        self.assertRaises(ValueError, profile.publish, sim_data.ROOT, {}, {}, {})

    def test_available_techs_and_types_are_separate(self):
        cfg = dict(civilizations={"a": {}, "b": {}})
        lookup = {"civilizations": {
            "a": dict(visible_units=[279, 542], visible_techs=[93]),
            "b": dict(visible_units=[280, 550], visible_techs=[437])}}
        from unittest.mock import patch
        with patch.object(sim_catalog, "reachable", return_value=(4, [])):
            profile._availability(dict(cfg, types={}, techs={}), lookup)
        a, b = [cfg["civilizations"][k]["disabled"] for k in "ab"]
        self.assertIn("thumb_ring", a)
        self.assertNotIn("upgrade_heavy_scorpion", a)
        self.assertIn("ballistics", b)
        self.assertIn("upgrade_heavy_scorpion", b)
        self.assertNotIn("upgrade_onager", b)

    @unittest.skipUnless(sim_data.LOCAL_RULES.is_file() and (sim_catalog.DEFAULT / "lookup.json").is_file(),
                         "optional local catalog")
    def test_pinned_real_conversion(self):
        cache = sim_data.load(sim_data.LOCAL_RULES)
        source = sim_data.load(sim_catalog.DEFAULT / "match.rules.json")
        index = sim_data.load(sim_catalog.DEFAULT / "lookup.json")
        prior = deepcopy(index)
        doc, config, meta = profile.convert(cache, source, index)
        self.assertEqual(index, prior)
        self.assertEqual(sim_profile.checksum(source), prior["rules_sha256"])
        self.assertEqual(sim_profile.checksum(cache), prior["source_sha256"])
        self.assertFalse(meta["calibrated"])
        self.assertEqual(doc["types"]["mangonel"]["shots"], 1)
        self.assertIn("primary_rock_only_no_satellites", meta["types"]["mangonel"]["notes"])
        self.assertEqual(meta["types"]["town_center"]["attack_delay"], "unknown")
        self.assertEqual(meta["types"]["mangonel"]["attack_delay"], "explicit_zero")
        self.assertTrue(all(str(i) not in meta["excluded"] for i in profile.SIEGE))
        weapons = config["projectiles"]["weapons"]
        self.assertEqual(weapons["archer"]["accuracy_tech"], "thumb_ring")
        self.assertEqual(weapons["skirmisher"]["lead_tech"], "ballistics")
        self.assertNotIn("lead_tech", weapons["hand_cannoneer"])
        self.assertNotIn("accuracy_tech", weapons["hand_cannoneer"])
        rules = Rules.from_dict(doc)
        types = rules.profile("", ("thumb_ring",))[0]
        self.assertAlmostEqual(types["archer"].reload, 1.7)
        self.assertAlmostEqual(types["skirmisher"].reload, 3, places=5)
        self.assertNotIn("thumb_ring", rules.civilizations["byzantines"].disabled)
        self.assertIn("thumb_ring", rules.civilizations["britons"].disabled)
        self.assertEqual(len(config["battlefield"]["weapons"]), 8)
        for key, civ in rules.civilizations.items():
            self.assertEqual(sim_catalog.reachable(doc["types"], doc["techs"], civ.disabled,
                                                   dict(civ.replacements)), (4, []), key)
