"""Synthetic checks for the per-mechanism audit. No local cache, game or external engine needed."""
import ast
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sim import Rules
from sim.civilizations import derive
from tests.test_catalog_effect_roundtrip import build_synthetic_catalog_cache, make_tech, make_unit
from tools import sim_catalog as catalog
from tools import sim_combat_profile as combat
from tools import sim_data as data
from tools import sim_mechanism_audit as audit
from tools import sim_profile as base

GAPPED, DENIED, STRAY, NEVER = 1234, 759, 9999, 5


def shooter(uid, **changes):
    fields = dict(kind="unit", class_id=13, age=3, producer_id=49, attacks={"3": 5}, displayed_attack=5,
                  attack_range=6.0, projectile_id=600, projectile_speed=5.0, attack_delay_s=0.2)
    raw = {k: changes.pop(k) for k in ("blast_radius", "max_projectiles", "secondary_projectile_id") if k in changes}
    return dict(make_unit(uid, **{**fields, **changes}), **raw)


def fixture():
    """Extend the public synthetic catalog with one example of each gap, plus the siege line."""
    cache, reference = build_synthetic_catalog_cache()
    units, techs, effects, civs = (cache[k] for k in ("units", "techs", "effects", "civs"))
    new = [
        shooter(36, blast_radius=.5, age=4), shooter(279), shooter(542, age=4),
        *(shooter(uid, blast_radius=1.0, projectiles=5, secondary_projectile_id=601) for uid in (280, 550, 588)),
        *(shooter(uid, blast_radius=.5, projectile_id=-1, projectile_speed=None, attack_range=0.0)
          for uid in (422, 548)),
        shooter(691, kind="ship", class_id=22, producer_id=45, blast_radius=.5, projectiles=3),
        shooter(NEVER, producer_id=87, class_id=44),
        # Four independent findings on one unit, of which selection records only the first.
        shooter(GAPPED, blast_radius=.5, projectiles=3, attack_delay_s=None, garrison=2),
        make_unit(DENIED, age=3, attacks={"4": 5}, displayed_attack=5),
        make_unit(STRAY, attacks={"4": 5}, displayed_attack=5),
    ]
    units.update({str(u["id"]): u for u in new})
    units["420"]["blast_radius"] = .5
    units["4"]["attack_delay_s"] = None
    units["24"]["attack_delay_s"] = 0.0
    units["6"]["attack_delay_s"] = 0.35
    units["7"]["max_projectiles"] = 2
    units["141"]["reload_s"] += .5

    def tech(tid, commands, **fields):
        effects[str(5000 + tid)] = commands
        techs[str(tid)] = make_tech(tid, effect_id=5000 + tid, **{"age": 3, "producer_id": 209, **fields})

    tech(93, [[0, 500, -1, 19, 1], [0, 600, -1, 19, 3]])
    tech(437, [[0, -1, 0, 11, 100], [5, -1, 0, 10, .85]], producer_id=87)
    tech(239, [[3, 279, 542, -1, 0]], age=4)
    tech(257, [[3, 280, 550, -1, 0]], age=4)
    tech(320, [[3, 550, 588, -1, 0]], age=4, required=[257])
    # A conditional bonus outside the reviewed list, and a unit bonus shared with allies.
    tech(8001, [[5, 24, -1, 10, .8]], civ_id=1, producer_id=-1, name="C-Bonus conditional")
    effects["9101"] = [[4, -1, 12, 0, 10]]
    civs["1"]["team_effect_id"] = 9101
    for uid, tid in combat.UPGRADES.items():
        cache["triggers"][str(uid)] = dict(trigger=tid, via=[tid], relation="upgrade")

    def entry(uid, kind, building):
        return dict(id=uid, kind=kind, age=3, building_id=building, trigger_tech_id=None, status="ResearchRequired")

    for civ in civs.values():
        civ["entries"] += [entry(u["id"], "unit", u["producer_id"]) for u in new if u["id"] not in (STRAY, NEVER)]
        civ["entries"] += [entry(tid, "tech", techs[str(tid)]["producer_id"]) for tid in combat.TECHS]
    # Visible in one civilization only, which lacks the required chemistry.
    civs["3"]["entries"] = [e for e in civs["3"]["entries"] if (e["kind"], e["id"]) != ("tech", 47)]
    civs["3"]["entries"].append(entry(NEVER, "unit", 87))
    return cache, reference


class AuditCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache, cls.reference = fixture()
        cls.rules, index = catalog.convert(cls.cache, cls.reference)
        cls.lookup = json.loads(data.encode(index))
        cls.profile = tuple(json.loads(data.encode(x)) for x in combat.convert(cls.cache, cls.rules, cls.lookup))
        cls.plain = audit.build(cls.cache, cls.rules, cls.lookup, cls.reference)
        cls.full = audit.build(cls.cache, cls.rules, cls.lookup, cls.reference, cls.profile)

    def item(self, uid, mechanism, report=None):
        return (report or self.plain)["forms"][str(uid)]["mechanisms"][mechanism]

    def expect(self, uid, mechanism, status, *reasons, report=None):
        found = self.item(uid, mechanism, report)
        self.assertEqual(found["status"], status, (uid, mechanism, found))
        self.assertLessEqual(set(reasons), set(found["reasons"]), (uid, mechanism))


class MechanismTests(AuditCase):
    def test_zero_missing_and_positive_delay_are_three_results(self):
        self.expect(24, "attack_delay", "mapped", "explicit_zero")
        self.expect(4, "attack_delay", "missing_value", "no_animation_delay_assumed_zero")
        self.expect(6, "attack_delay", "mapped")
        self.assertEqual(self.item(6, "attack_delay")["reasons"], [])
        # An unconverted unit is not reported as if the simulator had assumed zero for it.
        self.expect(GAPPED, "attack_delay", "missing_value")
        self.assertEqual(self.item(GAPPED, "attack_delay")["reasons"], ["source_value_missing"])

    def test_every_independent_exclusion_is_listed(self):
        self.assertEqual(self.lookup["excluded_units"][str(GAPPED)], "armor bypass or armor modification")
        self.expect(GAPPED, "availability", "unmapped", "armor bypass or armor modification", "area damage",
                    "multiple or unresolved projectiles", "special mechanics or unreviewed form")
        for name in ("area_damage", "multi_projectile", "special_form", "garrison_capacity", "reload"):
            self.expect(GAPPED, name, "unmapped", "type_not_converted")
        self.expect(GAPPED, "burst_timing", "unknown", "no_source_field")

    def test_first_screening_reason_is_unchanged(self):
        for unit in self.cache["units"].values():
            found = list(base.exclusions(unit))
            self.assertEqual(base.exclusion(unit), found[0] if found else None)
        for uid, reason in self.lookup["excluded_units"].items():
            # Canonical forms are resolved to a rules entry instead of being left out.
            expected = "represented_by_canonical_form" if reason == "canonical_form" else reason
            self.assertIn(expected, self.item(uid, "availability")["reasons"])

    def test_disabled_unindexed_and_unarmed(self):
        self.expect(DENIED, "availability", "disabled", "conditional_unlock_or_alternate_site")
        self.expect(NEVER, "availability", "disabled", "disabled_in_every_civilization")
        self.assertEqual(self.plain["forms"][str(STRAY)]["link"], "unindexed")
        self.expect(STRAY, "availability", "unknown", "not_a_catalog_candidate")
        self.assertIsNone(self.plain["forms"][str(STRAY)]["key"])
        for name in ("reload", "attack_delay", "area_damage", "projectile_flight", "garrison_fire", "burst_timing"):
            self.expect(70, name, "not_applicable", "no_attack")

    def test_usable_proxies_stay_approximate(self):
        self.expect(1103, "continuous_fire", "approximate", "continuous_stream_as_one_aimed_projectile")
        self.expect(1103, "accuracy", "approximate", "accuracy_replaced_by_stream_proxy")
        self.expect(4, "continuous_fire", "unknown", "no_source_field")
        self.expect(79, "garrison_fire", "approximate", "garrison_shot_count_proxy")
        self.expect(1806, "garrison_fire", "approximate", "fortified_church_crew_proxy", "crew_requirement_proxy")
        self.expect(4, "projectile_flight", "approximate", "speed_and_accuracy_roll_only")
        self.expect(691, "multi_projectile", "approximate", "one_cannonball_assumed")
        self.expect(545, "garrison_capacity", "approximate", "base_capacity_only")
        for uid in (420, 422, 691):
            self.expect(uid, "area_damage", "unmapped", "splash_omitted")

    def test_hidden_maximum_is_reported_without_a_note(self):
        self.assertEqual(self.lookup["types"]["skirmisher"]["notes"], [])
        self.expect(7, "multi_projectile", "approximate", "max_projectiles_not_converted")

    def test_forms_are_not_merged(self):
        self.expect(109, "reload", "mapped")
        self.expect(141, "reload", "approximate", "differs_from_canonical_form")
        self.expect(109, "age_forms", "approximate", "reload_s_change_not_translated", "armors_change_not_translated")
        self.expect(12, "age_forms", "mapped")
        self.expect(621, "special_form", "approximate", "construction head or stacked object")
        links = {k: self.plain["forms"][k]["link"] for k in ("109", "141", "621", "35", "1258")}
        self.assertEqual(links, {"109": "own", "141": "alias", "621": "alias", "35": "own", "1258": "alias"})

    def test_rows_point_to_source_and_configuration(self):
        for uid, row in self.full["forms"].items():
            self.assertEqual(row["entry_form_id"] is None, row["key"] is None)
            if row["link"] == "own":
                self.assertEqual(row["entry_form_id"], int(uid))
            known = self.cache["units"][uid].keys() | {"age_variants"}
            self.assertEqual(set(row["source_fields"]), set(audit.MECHANISMS) - {
                "aura", "civilization_bonuses", "team_effects", "research_effects"})
            for name, fields in row["source_fields"].items():
                self.assertTrue(fields and set(fields) <= known, (uid, name))
        self.assertEqual(self.full["forms"]["141"]["entry_form_id"], 109)
        self.assertLessEqual({"projectile_id", "secondary_projectile_id", "projectiles", "class_id"},
                             set(self.full["forms"]["280"]["source_fields"]["projectile_technology"]))

    def test_direct_effects(self):
        self.expect(38, "team_effects", "unmapped", "team_effect_not_translated")
        self.expect(12, "team_effects", "unknown", "no_direct_command_found")
        self.expect(38, "civilization_bonuses", "mapped")
        self.expect(24, "civilization_bonuses", "unknown", "bonus_not_reviewed")
        self.expect(38, "research_effects", "approximate", "unsupported_effect")
        self.expect(4, "research_effects", "approximate", "research_not_in_rules")

    def test_nothing_claims_an_aura(self):
        self.assertEqual({r["mechanisms"]["aura"]["status"] for r in self.full["forms"].values()}, {"unknown"})

    def test_absent_source_field_is_unknown(self):
        source = deepcopy(self.cache["units"]["4"])
        del source["attack_delay_s"]
        form = audit.Form(source, "unindexed")
        self.assertEqual(audit.guarded(audit.attack_delay, form),
                         dict(status="unknown", reasons=["source_field_absent"], layer=None))

    def test_all_converter_notes_have_a_mechanism(self):
        found = set()
        for module in (base, catalog, combat):
            for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                        and node.func.attr in ("append", "extend") and "notes" in ast.unparse(node.func.value):
                    found |= {n.value for n in ast.walk(node) if isinstance(n, ast.Constant)
                              and isinstance(n.value, str) and n.value != "notes"}
        self.assertEqual(found, set(audit.NOTES))
        self.assertLessEqual(set(audit.NOTES.values()), set(audit.MECHANISMS))

    def test_fields_listed_as_ignored_do_not_change_the_conversion(self):
        changed = deepcopy(self.cache)
        for unit in changed["units"].values():
            unit.update(blast_level=99, built_tech_id=77, clearance=[9, 9], frame_delay=55,
                        garrison_firepower=44, terrain_restriction=33)
        # 143 is an age form only. Its own weapon timing never reaches the rules.
        changed["units"]["143"].update(reload_s=9.5, attack_delay_s=.7, max_projectiles=8, garrison=3,
                                       accuracy=50, min_range=1, blast_radius=2.0)
        self.assertEqual(catalog.convert(changed, self.reference)[0], self.rules)


class CombatTests(AuditCase):
    def test_systems_change_only_what_they_carry(self):
        self.expect(4, "projectile_technology", "unmapped", "projectile_system_not_connected")
        self.expect(4, "projectile_technology", "approximate", "uncalibrated_lead_and_scatter", report=self.full)
        self.expect(NEVER, "projectile_technology", "unmapped", "tracking_mode_3_not_applied", report=self.full)
        self.expect(420, "area_damage", "approximate", report=self.full)
        self.assertEqual(self.item(420, "area_damage", self.full)["layer"], "systems")
        self.assertNotIn("splash_omitted", self.item(420, "area_damage", self.full)["reasons"])
        self.expect(4, "attack_delay", "missing_value", report=self.full)
        self.expect(GAPPED, "area_damage", "unmapped", report=self.full)

    def test_added_siege_is_partial(self):
        self.assertEqual(self.plain["forms"]["280"]["link"], "excluded")
        self.assertEqual(self.full["forms"]["280"]["link"], "own")
        self.expect(280, "multi_projectile", "approximate", "primary_rock_only_no_satellites", report=self.full)
        self.expect(280, "burst_timing", "unknown", report=self.full)
        self.expect(279, "special_form", "approximate", "uncalibrated_pierce_extension_and_damage", report=self.full)

    def test_reload_research_is_credited_only_with_the_profile(self):
        self.assertIn("research_not_in_rules", self.item(492, "research_effects")["reasons"])
        self.assertNotIn("research_not_in_rules", self.item(492, "research_effects", self.full)["reasons"])

    def test_pinned_engine_support_is_separate(self):
        self.assertEqual(self.full["combat"]["accepted_by_pinned_engine"],
                         dict(battlefield=True, projectiles=False, timing=False))
        self.assertIsNone(self.plain["combat"])

    def test_mixed_profile_is_refused(self):
        doc, systems, meta = deepcopy(self.profile)
        systems["projectiles"]["weapons"]["archer"]["incidental"] = .9
        with self.assertRaisesRegex(ValueError, "mixed combat"):
            audit.build(self.cache, self.rules, self.lookup, self.reference, (doc, systems, meta))
        meta["systems_sha256"] = base.checksum(systems)
        with self.assertRaisesRegex(ValueError, "systems section 'projectiles'"):
            audit.build(self.cache, self.rules, self.lookup, self.reference, (doc, systems, meta))


class SourceCase(unittest.TestCase):
    """Change the public source, convert it with the unchanged converters, then audit the result."""

    def convert(self, change):
        cache, reference = fixture()
        change(cache["units"], cache)
        rules, index = catalog.convert(cache, reference)
        return cache, reference, rules, json.loads(data.encode(index))

    def reports(self, change):
        cache, reference, rules, lookup = self.convert(change)
        self.profile = tuple(json.loads(data.encode(x)) for x in combat.convert(cache, rules, lookup))
        self.lookup = lookup
        return (audit.build(cache, rules, lookup, reference),
                audit.build(cache, rules, lookup, reference, self.profile))

    def check(self, report, uid, mechanism, status, *reasons):
        found = report["forms"][str(uid)]["mechanisms"][mechanism]
        self.assertEqual((found["status"], found["reasons"]), (status, sorted(reasons)), (uid, mechanism))


def lead(cache, **modes):
    cache["effects"]["5093"] = [[0, int(k[1:]), -1, 19, mode] for k, mode in modes.items()]


class ProjectileRoleTests(SourceCase):
    """Primary 600, secondary 601. Mangonels keep one rock, tower shots are copies of the primary."""

    def volley(self, extra=lambda units: None, **modes):
        def change(units, cache):
            for uid in (280, 550, 588):
                units[str(uid)].update(projectiles=5, max_projectiles=5)
            units["79"].update(projectile_id=600, projectile_speed=7.0, secondary_projectile_id=601,
                               secondary_projectile_speed=7.0, max_projectiles=5)
            lead(cache, **modes)
            extra(units)
        return self.reports(change)

    def test_secondary_only(self):
        plain, full = self.volley(p601=1)
        self.assertNotIn("lead_tech", self.profile[1]["projectiles"]["weapons"]["mangonel"])
        self.assertIn("primary_rock_only_no_satellites", self.profile[2]["types"]["mangonel"]["notes"])
        name, gap = "projectile_technology", "secondary_projectile_lead_not_applied"
        self.check(plain, 280, name, "unmapped", "type_not_converted", gap)
        self.check(full, 280, name, "unmapped", gap, "primary_rock_only_no_satellites")
        self.check(plain, 79, name, "unmapped", "projectile_system_not_connected", gap)
        self.check(full, 79, name, "unmapped", gap)

    def test_both_projectiles(self):
        plain, full = self.volley(p600=1, p601=1)
        name, gap = "projectile_technology", "secondary_projectile_lead_not_applied"
        self.check(plain, 280, name, "unmapped", "type_not_converted", "projectile_lead_not_applied", gap)
        self.check(full, 280, name, "approximate", "uncalibrated_lead_and_scatter", gap,
                   "primary_rock_only_no_satellites")
        self.check(full, 79, name, "approximate", "uncalibrated_lead_and_scatter",
                   "secondary_projectile_represented_by_primary")

    def test_primary_only(self):
        _, full = self.volley(p600=1)
        self.check(full, 280, "projectile_technology", "approximate", "uncalibrated_lead_and_scatter")
        self.check(full, 79, "projectile_technology", "approximate", "uncalibrated_lead_and_scatter",
                   "primary_lead_also_on_secondary_projectile")

    def test_secondary_mode_3(self):
        _, full = self.volley(p600=1, p601=3)
        self.check(full, 79, "projectile_technology", "approximate", "uncalibrated_lead_and_scatter",
                   "secondary_projectile_lead_not_applied", "tracking_mode_3_not_applied")

    def test_no_command(self):
        for report in self.volley(p777=1):
            for uid in (79, 280):
                self.check(report, uid, "projectile_technology", "not_applicable", "no_technology_command")

    def test_field_alone_does_not_prove_use(self):
        def single(units):
            units["79"].update(max_projectiles=1)
            units[str(STRAY)].update(projectile_id=600, secondary_projectile_id=None)
        for report in self.volley(single, p601=1):
            self.check(report, 79, "projectile_technology", "unknown", "secondary_projectile_use_unconfirmed")
            self.check(report, STRAY, "projectile_technology", "unknown", "secondary_projectile_missing")

    def test_copies_of_the_primary_are_not_a_mapped_volley(self):
        def pair(units):
            units["492"].update(projectile_id=600, secondary_projectile_id=601, projectiles=2, max_projectiles=2,
                                secondary_projectile_speed=3.0)
            units["21"].update(projectile_id=600, secondary_projectile_id=600, projectiles=2, max_projectiles=2,
                               secondary_projectile_speed=7.0)
        for report in self.volley(pair, p600=1):
            self.check(report, 492, "multi_projectile", "approximate", "secondary_projectile_not_converted")
            self.check(report, 21, "multi_projectile", "mapped")
            self.assertIn("secondary_projectile_speed_not_converted",
                          report["forms"]["492"]["mechanisms"]["projectile_flight"]["reasons"])


class AgeFormTests(SourceCase):
    def test_each_form_uses_its_own_command(self):
        def change(units, cache):
            for uid, projectile in ((109, 600), (141, 602), (142, 600), (143, 603)):
                units[str(uid)].update(projectile_id=projectile, projectile_speed=7.0)
            lead(cache, p600=1, p602=3)
        plain, full = self.reports(change)
        name = "projectile_technology"
        self.check(plain, 109, name, "unmapped", "projectile_system_not_connected", "projectile_lead_not_applied")
        self.check(plain, 141, name, "unmapped", "projectile_system_not_connected", "tracking_mode_3_not_applied")
        self.check(plain, 143, name, "not_applicable", "no_technology_command")
        for uid in (109, 142):
            self.check(full, uid, name, "approximate", "uncalibrated_lead_and_scatter")
        self.check(full, 141, name, "unmapped", "differs_from_canonical_form", "tracking_mode_3_not_applied")
        # The entry leads this form's shots too, although the source has no command for them.
        self.check(full, 143, name, "approximate", "differs_from_canonical_form")

    def test_entry_without_the_command(self):
        def change(units, cache):
            units["109"].update(projectile_id=602, projectile_speed=7.0)
            for uid in (141, 142, 143):
                units[str(uid)].update(projectile_id=600, projectile_speed=7.0)
            lead(cache, p600=1, p602=3)
        _, full = self.reports(change)
        self.check(full, 109, "projectile_technology", "unmapped", "tracking_mode_3_not_applied")
        self.check(full, 141, "projectile_technology", "unmapped", "differs_from_canonical_form",
                   "projectile_lead_not_applied")

    def test_form_that_gains_or_loses_its_attack(self):
        def change(units, _):
            # Barracks 12 is unarmed, its later form is not. The town center loses its attack once.
            units["3012"].update(attacks={"3": 5}, displayed_attack=5, projectile_id=600, projectile_speed=7.0,
                                 projectiles=3, max_projectiles=3, blast_radius=.5)
            units["141"].update(attacks={}, displayed_attack=0, garrison=0)
            units["142"].update(attack_delay_s=None)
        for report in self.reports(change):
            for name in ("attack_delay", "reload", "accuracy", "projectile_flight", "multi_projectile"):
                self.check(report, 12, name, "not_applicable", "no_attack")
                self.assertEqual(report["forms"]["3012"]["mechanisms"][name]["status"], "unmapped", name)
            self.check(report, 3012, "area_damage", "unmapped", "blast_radius_not_converted")
            self.check(report, 141, "reload", "approximate", "differs_from_canonical_form", "no_attack")
            self.check(report, 141, "garrison_capacity", "approximate", "differs_from_canonical_form",
                       "explicit_zero")
            self.check(report, 142, "attack_delay", "missing_value", "source_value_missing",
                       "represented_by_canonical_form")

    def test_area_of_another_form(self):
        source, spec = self.convert(lambda *_: None)[0]["units"]["109"], {"attack": 5}
        for radius, status, reason in ((.5, "approximate", None), (.7, "approximate", "differs_from_canonical_form"),
                                       (0, "approximate", "differs_from_canonical_form")):
            systems = {"battlefield": {"weapons": {"x": {"radius": .5}}}}
            form = audit.Form(dict(source, blast_radius=radius), "alias", "x", {}, spec, systems=systems)
            found = audit.area_damage(form)
            self.assertEqual(found["status"], status)
            self.assertEqual("differs_from_canonical_form" in found["reasons"], reason is not None)


class PrimaryAttackClassTests(SourceCase):
    """Town center 109 and its age forms, equal in everything except their attack classes."""
    GAP = "primary_attack_class_not_converted"
    OTHER = "attacks_change_not_translated"

    def ages(self, *attacks):
        def change(units, _):
            for uid, values in zip((109, 141, 142, 143), attacks):
                units[str(uid)] = dict(deepcopy(units["109"]), id=uid, age=units[str(uid)]["age"], attacks=values,
                                       attack_entries=[[int(k), v] for k, v in values.items()],
                                       displayed_attack=next(v for k, v in values.items() if k in "34" and v > 0))
                if uid != 109:
                    units[str(uid)].pop("age_variants")
        cache, reference, rules, lookup = self.convert(change)
        self.built = [dict(derive(Rules.from_dict(rules), "", ages)[0]["town_center"].attacks)
                      for ages in ([], ["feudal"], ["feudal", "castle_age"])]
        return audit.build(cache, rules, lookup, reference)

    def test_change_between_the_base_classes(self):
        for old, new in (("3", "4"), ("4", "3")):
            report = self.ages({old: 5}, {new: 5}, {new: 5}, {new: 5})
            self.assertEqual(self.built, [{int(old): 5}] * 3)  # what the engine really uses
            self.check(report, 109, "age_forms", "approximate", self.GAP)

    def test_temporary_change_and_changed_value(self):
        self.check(self.ages({"3": 5}, {"4": 5}, {"3": 5}, {"3": 5}), 109, "age_forms", "approximate", self.GAP)
        self.check(self.ages({"3": 5}, {"3": 5}, {"3": 6}, {"4": 9}), 109, "age_forms", "approximate", self.GAP)

    def test_same_class_is_mapped(self):
        report = self.ages({"3": 5, "11": 2}, {"3": 6, "11": 2}, {"3": 8, "11": 2}, {"3": 8, "11": 2})
        self.assertEqual(self.built, [{3: 5, 11: 2}, {3: 6, 11: 2}, {3: 8, 11: 2}])
        self.check(report, 109, "age_forms", "mapped")

    def test_other_classes_are_not_netted(self):
        same = {"3": 5, "11": 7}
        self.check(self.ages({"3": 5, "11": 4}, {"3": 8, "11": 1}, same, same), 109, "age_forms", "approximate",
                   self.OTHER)
        self.check(self.ages({"3": 5, "4": -2}, {"3": 5, "4": 0}, {"3": 5, "4": 0}, {"3": 5, "4": 0}), 109,
                   "age_forms", "approximate", self.OTHER)
        moved = {"4": 5, "11": 7}
        self.check(self.ages({"3": 5, "11": 5}, moved, moved, moved), 109, "age_forms", "approximate",
                   self.GAP, self.OTHER)

    def test_paired_armor_class_that_appears(self):
        def change(units, _):
            units["1012"]["armors"] = {"3": 9, "11": 0}
        self.check(self.reports(change)[0], 12, "age_forms", "approximate", "armors_change_not_translated")

    def test_missing_attacks_are_unknown(self):
        units = self.convert(lambda *_: None)[0]["units"]
        for value in (None, {"3": None}):
            changed = dict(units, **{"141": dict(units["141"], attacks=value)})
            form = audit.Form(units["109"], "own", "town_center", {"id": 109}, {"attack": 5})
            self.assertEqual(audit.guarded(audit.age_forms, form, changed),
                             audit.state("unknown", "source_value_missing"))

    def test_fields_read(self):
        fields = {uid: row["source_fields"]["age_forms"] for uid, row in self.ages(*[{"3": 5}] * 4)["forms"].items()}
        self.assertLessEqual({"age_variants", "attacks", "armors", "kind", "id", "age", *audit.AGE_FIXED},
                             set(fields["109"]))
        self.assertEqual(fields["70"], ["age_variants", "kind"])
        self.assertEqual(fields["621"], ["age_variants", "id", "kind"])


class SpecialActionTests(SourceCase):
    def special(self, **changes):
        def change(units, cache):
            units["440"] = dict(make_unit(440, age=3, producer_id=49), blast_radius=1.5) | changes
            for civ in cache["civs"].values():
                civ["entries"].append(dict(id=440, kind="unit", age=3, building_id=49, trigger_tech_id=None,
                                           status="ResearchRequired"))
        return self.reports(change)

    def test_self_destruct_without_an_ordinary_attack(self):
        for report in self.special():
            self.check(report, 440, "area_damage", "unmapped", "type_not_converted", "self-destruct",
                       "blast_radius_not_converted", "no_attack")
            self.check(report, 440, "special_form", "unmapped", "type_not_converted", "self-destruct")
            self.check(report, 440, "availability", "unmapped", "self-destruct", "area damage",
                       "special mechanics or unreviewed form")
            self.check(report, 440, "reload", "unknown", "no_attack", "self-destruct")
            self.check(report, 440, "projectile_flight", "not_applicable", "no_attack")

    def test_missing_and_zero_radius(self):
        self.check(self.special(blast_radius=None)[0], 440, "area_damage", "missing_value",
                   "source_value_missing", "self-destruct", "no_attack")
        self.check(self.special(blast_radius=0)[0], 440, "area_damage", "not_applicable", "explicit_zero",
                   "self-destruct", "no_attack")

    def test_plain_unarmed_and_unexplained_sources(self):
        def change(units, _):
            units[str(STRAY)].update(attacks={}, displayed_attack=0, blast_radius=1.5, projectile_id=600)
        for report in self.reports(change):
            self.check(report, 70, "area_damage", "not_applicable", "explicit_zero", "no_attack")
            for name in ("reload", "continuous_fire", "projectile_flight", "special_form"):
                self.assertEqual(report["forms"]["70"]["mechanisms"][name]["status"],
                                 "unknown" if name == "special_form" else "not_applicable")
            # A leftover radius or projectile proves neither an action nor its absence.
            self.check(report, STRAY, "area_damage", "unknown", "blast_radius_without_ordinary_attack", "no_attack")
            self.check(report, STRAY, "accuracy", "unknown", "projectile_without_ordinary_attack", "no_attack")

    def test_unknown_applicability(self):
        source = make_unit(STRAY, attacks={})
        for changes, status, reason in (
                (dict(blast_radius=None), "unknown", "source_value_missing"),
                (dict(blast_radius=1, attacks=None), "unknown", "attacks_missing"),
                (dict(blast_radius=-1), "unknown", "negative_source_value"),
                (dict(blast_radius=1, attacks={"4": 0}), "unknown", "no_positive_attack"),
                (dict(blast_radius=1, attacks={"4": 5}), "unmapped", "blast_radius_not_converted")):
            found = audit.guarded(audit.area_damage, audit.Form(dict(source, **changes), "unindexed"))
            self.assertEqual(found["status"], status, changes)
            self.assertIn(reason, found["reasons"])

    def test_armed_unit_keeps_its_timing_without_a_projectile_id(self):
        form = audit.Form(dict(make_unit(STRAY, attacks={"4": 5}), projectile_id=None), "unindexed")
        self.assertEqual(audit.guarded(audit.reload, form)["status"], "unmapped")
        self.assertEqual(audit.guarded(audit.accuracy, form)["reasons"], ["source_value_missing"])


class MissingSourceTests(SourceCase):
    def test_radius_that_the_converter_never_reads(self):
        before = self.convert(lambda *_: None)
        for uid in (GAPPED, STRAY):
            after = self.convert(lambda units, _: units[str(uid)].update(blast_radius=None))
            self.assertEqual(after[2], before[2])
            self.assertEqual(after[3]["excluded_units"], before[3]["excluded_units"])
        for report in self.reports(lambda units, _: [units[str(u)].update(blast_radius=None)
                                                     for u in (GAPPED, STRAY)]):
            for uid in (GAPPED, STRAY):
                self.check(report, uid, "area_damage", "missing_value", "source_value_missing")
            self.check(report, GAPPED, "availability", "unmapped", "armor bypass or armor modification",
                       "blast_radius_missing", "multiple or unresolved projectiles",
                       "special mechanics or unreviewed form")
            self.check(report, STRAY, "availability", "unknown", "not_a_catalog_candidate",
                       "blast_radius_missing", "special mechanics or unreviewed form")

    def test_every_other_empty_field_of_an_unread_record(self):
        fields = ("cost_entries", "range", "min_range", "collision", "stack_id", "attacks", "blast_radius",
                  "projectiles", "max_projectiles", "projectile_id", "secondary_projectile_id", "class_id",
                  "garrison", "reload_s", "accuracy")
        cache, reference, *_ = self.convert(lambda *_: None)
        for absent in (False, True):
            for uid in (STRAY, DENIED):
                for name in fields:
                    cache["units"][str(uid)].pop(name) if absent else cache["units"][str(uid)].update({name: None})
            rules, index = catalog.convert(cache, reference)
            report = audit.build(cache, rules, json.loads(data.encode(index)), reference)
            audit.summarize(report)
            found = report["forms"][str(DENIED)]["mechanisms"]["availability"]
            self.assertEqual(found["status"], "disabled")
            self.assertLessEqual({"conditional_unlock_or_alternate_site", "range_missing", "attacks_missing",
                                  "blast_radius_missing"}, set(found["reasons"]))
            statuses = {row["status"] for row in report["forms"][str(STRAY)]["mechanisms"].values()}
            self.assertFalse(statuses & {"mapped", "approximate"})

    def test_recorded_reason_still_stops_at_the_first_match(self):
        unit = shooter(GAPPED, blast_radius=None, projectiles=3)
        self.assertEqual(base.exclusion(unit), "armor bypass or armor modification")
        self.assertEqual(base.exclusion(dict(unit, cost_entries=[[5, 1, 1]], range=None)), "nonstandard resource cost")
        self.assertEqual(list(base.exclusions(dict(unit, cost_entries=[[5, 1, 1]], range=None))),
                         ["nonstandard resource cost", "armor bypass or armor modification",
                          "multiple or unresolved projectiles", "special mechanics or unreviewed form"])
        self.assertEqual(base.undecided(dict(unit, range=None)), ["blast_radius", "range"])
        # A missing value ahead of the first reason was refused before and still is.
        self.assertRaises(TypeError, base.exclusion, shooter(4, blast_radius=None))
        self.assertRaises(TypeError, base.exclusion, dict(unit, range=None))
        self.assertRaises(KeyError, base.exclusion, {k: v for k, v in shooter(4).items() if k != "projectiles"})

    def test_invalid_structure_is_refused(self):
        for changes in (dict(blast_radius="0"), dict(blast_radius=[]), dict(blast_radius=True),
                        dict(collision=[]), dict(range="1"), dict(attacks=[1])):
            cache, reference, rules, lookup = self.convert(lambda units, _: units[str(STRAY)].update(changes))
            with self.assertRaisesRegex(ValueError, "invalid", msg=str(changes)):
                audit.build(cache, rules, lookup, reference)


class VerificationTests(AuditCase):
    def refuse(self, message, change, resign=True):
        cache, rules, lookup = deepcopy((self.cache, self.rules, self.lookup))
        change(cache, rules, lookup)
        if resign:  # a consistent forgery must fail on content, not only on a digest
            lookup.update(source_sha256=base.checksum(cache), rules_sha256=base.checksum(rules))
        with self.assertRaisesRegex(ValueError, message):
            audit.build(cache, rules, lookup, self.reference)

    def test_digests_and_builds(self):
        self.refuse("mixed builds", lambda c, r, i: i.update(build=1))
        self.refuse("another source", lambda c, r, i: c["units"]["4"].update(hp=1), False)
        self.refuse("other rules", lambda c, r, i: r["types"]["archer"].update(hp=1), False)
        self.refuse("input format", lambda c, r, i: i.update(schema="sim.catalog.index.v2"))

    def test_links(self):
        self.refuse("section 'types'", lambda c, r, i: i["types"]["archer"].update(form_id=STRAY))
        self.refuse("linked twice", lambda c, r, i: i["types"]["archer"].update(form_id=24))
        self.refuse("linked source form is missing", lambda c, r, i: i["types"]["archer"].update(form_id=123456))
        self.refuse("different types", lambda c, r, i: i["types"].pop("archer"))
        self.refuse("section 'unit_keys'", lambda c, r, i: i["unit_keys"].update(id4="knight"))
        self.refuse("misaligned", lambda c, r, i: c["units"]["4"].update(id=24))
        self.refuse("incomplete conversion input", lambda c, r, i: c["units"].pop("621"))
        self.refuse("incomplete conversion input", lambda c, r, i: i.pop("types"))

    def test_hidden_edits(self):
        self.refuse("section 'types'", lambda c, r, i: i["types"]["fire_galley"].update(notes=[]))
        self.refuse("section 'types'", lambda c, r, i: r["types"]["archer"].update(windup=.4))
        self.refuse("section 'excluded_units'", lambda c, r, i: i["excluded_units"].pop(str(GAPPED)))

    def test_unknown_note_is_not_dropped(self):
        with patch.dict(audit.NOTES), self.assertRaisesRegex(ValueError, "without a mechanism"):
            del audit.NOTES["splash_omitted"]
            audit.build(self.cache, self.rules, self.lookup, self.reference)


class SummaryTests(AuditCase):
    def test_counts_follow_from_rows(self):
        report = audit.summarize(self.full)
        rows = self.full["forms"].values()
        self.assertEqual(sum(report["forms"].values()), len(self.cache["units"]))
        for link in audit.LINKS:
            for name in audit.MECHANISMS:
                found = [r["mechanisms"][name]["status"] for r in rows if r["link"] == link]
                self.assertEqual(report["mechanisms"][link].get(name, {}), {s: found.count(s) for s in set(found)})
        before = report["own_totals"]
        changed = deepcopy(self.full)
        changed["forms"]["24"]["mechanisms"]["attack_delay"] = audit.state("unknown", "example")
        after = audit.summarize(changed)["own_totals"]
        self.assertEqual((after["mapped"], after["unknown"]), (before["mapped"] - 1, before["unknown"] + 1))

    def test_deterministic_and_inputs_untouched(self):
        inputs = (self.cache, self.rules, self.lookup, self.reference, self.profile)
        before = data.encode(inputs)
        cache = dict(self.cache, units=dict(reversed(self.cache["units"].items())))
        again = audit.build(cache, *inputs[1:])
        self.assertEqual(data.encode(again), data.encode(self.full))
        self.assertEqual(data.encode(audit.summarize(again)), data.encode(audit.summarize(self.full)))
        self.assertEqual(data.encode(inputs), before)

    def test_no_unit_reaches_the_summary(self):
        report = audit.summarize(self.full)
        self.assertIs(report["calibrated"], False)
        self.assertEqual(report["native_trials"], 0)
        words = set()

        def walk(value):
            if isinstance(value, dict):
                words.update(value)
                for v in value.values():
                    walk(v)
            elif isinstance(value, list):
                for v in value:
                    walk(v)
            elif isinstance(value, str):
                words.add(value)

        walk(report)
        private = set(self.profile[0]["types"]) | set(self.profile[0]["techs"]) | set(self.cache["units"])
        private |= {u["name"] for u in self.cache["units"].values()} | set(self.rules["civilizations"])
        self.assertFalse(words & private)
        self.assertNotIn(str(data.ROOT), json.dumps(report))

    def test_malformed_rows(self):
        def refuse(change):
            broken = deepcopy(self.plain)
            change(broken["forms"]["24"])
            self.assertRaises(ValueError, audit.summarize, broken)

        refuse(lambda row: row["mechanisms"].pop("aura"))
        refuse(lambda row: row.update(link="similar"))
        refuse(lambda row: row.update(key=None))
        refuse(lambda row: row["mechanisms"]["reload"].update(status="verified"))
        refuse(lambda row: row["mechanisms"]["reload"].update(status="unknown"))


class CommandTests(AuditCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.work = self.folder / "sim-data"
        payloads = {"rules.json": self.cache, "reference.json": self.reference,
                    "catalog/match.rules.json": self.rules, "catalog/lookup.json": self.lookup,
                    "combat/combat.rules.json": self.profile[0], "combat/systems.json": self.profile[1],
                    "combat/audit.json": self.profile[2]}
        for name, payload in payloads.items():
            path = self.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data.encode(payload))
        self.args = ["--source", str(self.work / "rules.json"), "--catalog", str(self.work / "catalog"),
                     "--reference", str(self.work / "reference.json")]
        for item in (patch.object(data, "WORK", self.work), patch.object(data, "checked")):
            item.start()
            self.addCleanup(item.stop)

    def files(self):
        return {str(p.relative_to(self.folder)): p.read_bytes() for p in self.folder.rglob("*") if p.is_file()}

    def run_cli(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            audit.main([*self.args, *extra])
        return json.loads(out.getvalue())

    def refuse(self, message, *extra):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            audit.main([*self.args, *extra])
        self.assertIn(message, err.getvalue())

    def test_default_is_read_only(self):
        before = self.files()
        self.assertEqual(self.run_cli(), json.loads(data.encode(audit.summarize(self.plain))))
        self.assertEqual(self.run_cli("--combat", str(self.work / "combat"))["audit_sha256"],
                         base.checksum(self.full))
        self.assertEqual(self.files(), before)

    def test_explicit_output(self):
        target = self.work / "audit-v1"
        before = self.files()
        self.refuse("--check needs --output", "--check")
        self.refuse("output must be below", "--output", str(self.folder / "public"))
        self.refuse("No such file", "--output", str(target), "--check")
        self.assertEqual(self.files(), before)
        self.run_cli("--output", str(target))
        path = target / audit.FILENAME
        self.assertEqual(path.read_bytes(), data.encode(self.plain))
        self.run_cli("--output", str(target), "--check")
        path.write_bytes(b"{}\n")
        self.refuse("differs from fresh conversion", "--output", str(target))
        self.assertEqual(path.read_bytes(), b"{}\n")

    def test_output_cannot_leave_through_a_link(self):
        outside = self.folder / "public"
        outside.mkdir()
        (self.work / "link").symlink_to(outside, target_is_directory=True)
        self.refuse("output must be below", "--output", str(self.work / "link"))
        self.refuse("output must be below", "--output", str(self.work / "link/deeper"))
        self.assertEqual(list(outside.iterdir()), [])

    def test_duplicate_keys_in_a_file(self):
        path = self.work / "catalog/lookup.json"
        path.write_bytes(b'{"schema":"sim.catalog.index.v1",' + path.read_bytes()[1:])
        self.refuse("duplicate key")

    def test_source_must_match_the_pinned_snapshot(self):
        data.checked.side_effect = ValueError("wrong rule format or patch")
        self.refuse("wrong rule format or patch")


if __name__ == "__main__":
    unittest.main()
