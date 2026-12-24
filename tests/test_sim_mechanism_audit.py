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

    def test_duplicate_keys_in_a_file(self):
        path = self.work / "catalog/lookup.json"
        path.write_bytes(b'{"schema":"sim.catalog.index.v1",' + path.read_bytes()[1:])
        self.refuse("duplicate key")

    def test_source_must_match_the_pinned_snapshot(self):
        data.checked.side_effect = ValueError("wrong rule format or patch")
        self.refuse("wrong rule format or patch")


if __name__ == "__main__":
    unittest.main()
