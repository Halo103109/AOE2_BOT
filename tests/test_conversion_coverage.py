"""Every source record has one row, and a row can only be as good as the exported rules."""
from collections import Counter
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim import Rules
from tests import conversion_stub as stub
from tests import intake_stub
from tools import conversion_coverage as coverage
from tools import conversion_release as release
from tools import sim_data as data
from tools import sim_profile as base


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache, cls.reference = stub.cache()
        cls.files, _ = release.convert(cls.cache, cls.reference)
        cls.audit = coverage.audited(cls.cache, cls.files, cls.reference)
        cls.census = stub.census(cls.cache)
        cls.report = cls.run_report()

    @classmethod
    def run_report(cls, rules=None, lookup=None, **changes):
        rules, lookup = rules or cls.files["extended.rules.json"], deepcopy(lookup or cls.files["extended.lookup.json"])
        lookup["rules_sha256"] = Rules.from_dict(rules).fingerprint
        fields = dict(options=cls.files["systems.json"], audit=cls.audit, objects=cls.census, profile="extended")
        return coverage.build(cls.cache, rules, lookup, **{**fields, **changes})

    def rows(self, kind, uid=None, report=None):
        found = [r for r in (report or self.report)["rows"] if r["kind"] == kind and uid in (None, r["id"])]
        return found if uid is None else found[0]

    def expect(self, kind, uid, status, *reasons, scope="regular", report=None):
        item = self.rows(kind, uid, report)
        self.assertEqual((item["scope"], item["status"]), (scope, status), item)
        self.assertLessEqual(set(reasons), set(item["reasons"]), item)
        return item


class AccountingTests(Case):
    def test_every_record_once(self):
        rows = self.report["rows"]
        ids = Counter((r["kind"], r["id"]) for r in rows)
        self.assertEqual(max(ids.values()), 1)
        objects = {r["id"] for r in rows if r["kind"] in ("unit", "ship", "building")}
        self.assertEqual(objects, {int(k) for k in self.cache["units"]})
        techs = {r["id"] for r in rows if r["kind"] in ("technology", "hidden_technology", "civilization_bonus")}
        self.assertEqual(techs, {int(k) for k in self.cache["techs"]})
        self.assertEqual(len(self.rows("civilization")), len(self.cache["civs"]))
        self.assertTrue(all(r["reasons"] or r["status"] == "fields_exact" for r in rows))

    def test_summary_counts_match_the_rows_and_name_nothing(self):
        summary = coverage.summarize(self.report)
        self.assertEqual(sum(k["records"] for k in summary["kinds"].values()), len(self.report["rows"]))
        for kind in summary["kinds"].values():
            self.assertEqual(kind["regular"], sum(kind[s] for s in coverage.STATUSES))
            self.assertEqual(kind["converted"], kind["fields_exact"] + kind["approximate"])
        self.assertEqual(summary["native_verified"], 0)
        self.assertTrue(summary["denominator_complete"])
        self.assertEqual(summary["missing_inputs"], ["official_notes"])   # an unregistered build
        text = json.dumps(summary)
        for name in ("New Rider", "Militia", "New Drill", str(stub.NEW_UNIT), "alpha"):
            self.assertNotIn(name, text)

    def test_missing_inputs_stay_visible(self):
        report = self.run_report(objects=None, audit=None, options=None)
        summary = coverage.summarize(report)
        self.assertFalse(summary["denominator_complete"])
        self.assertEqual(summary["missing_inputs"], ["harvest_and_projectile_settings", "mechanism_audit",
                                                     "object_census", "official_notes"])
        self.assertFalse(self.rows("unlisted_object", report=report))
        # Without the mechanism audit no object may be called exact.
        self.assertFalse([r for r in report["rows"] if r["kind"] == "unit" and r["status"] == "fields_exact"])

    def test_verification_needs_an_exact_record(self):
        exact = next(r for r in self.rows("technology") if r["status"] == "fields_exact")
        report = self.run_report(verified=[f"technology:{exact['id']}"])
        self.assertEqual(coverage.summarize(report)["native_verified"], 1)
        self.assertRaisesRegex(ValueError, "not exact", self.run_report, verified=[f"technology:{stub.NEW_TECH}"])

    def test_unknown_reason_is_refused(self):
        self.assertRaisesRegex(ValueError, "without an owner", coverage.owner, "something new")
        self.assertRaisesRegex(ValueError, "without a reason", coverage.row, "unit", 1, "x", "regular", "unconverted")
        self.assertEqual(coverage.owner("mechanism_team_effects_unmapped"), "simulator")


class ObjectTests(Case):
    def test_new_records_are_not_converted_by_name(self):
        self.expect("unit", stub.NEW_UNIT, "unconverted", "special mechanics or unreviewed form")
        self.expect("building", stub.NEW_BUILDING, "unconverted")
        self.expect("technology", stub.NEW_TECH, "unconverted", "research_not_exported", "target_unconverted")
        self.assertIn([stub.NEW_UNIT, stub.TWIN], self.report["integrity"]["notices"]["same_name_different_objects"])

    def test_objects_outside_the_trees(self):
        self.expect("unlisted_object", 4005, "unconverted", "unlisted_regular_object")
        self.expect("unlisted_object", 4002, "unconverted", "form_of_a_regular_object")
        for uid, reason in ((4001, "decoration_or_terrain_object"), (4003, "decoration_or_terrain_object"),
                            (4004, "projectile_or_effect_object"), (4006, "no_regular_path_found"),
                            (4007, "no_regular_path_found")):
            self.expect("unlisted_object", uid, "not_applicable", reason, scope="outside")

    def test_exported_value_is_compared_with_the_source(self):
        rules = deepcopy(self.files["extended.rules.json"])
        rules["types"]["militia"]["hp"] += 1
        self.assertEqual(self.expect("unit", 74, "approximate", "field_hp",
                                     report=self.run_report(rules))["differs"], ["hp"])
        self.assertNotIn("field_hp", self.rows("unit", 74)["reasons"])

    def test_economy_records(self):
        self.expect("resource_node", 285, "unconverted", "no_harvest_source")
        harvest = {"systems": {"harvest": {"sources": {"gold_vein": {}, "forest": {}}}}}
        report = self.run_report(options=harvest)
        self.expect("resource_node", 66, "approximate", report=report)
        self.expect("worker_role", 123, "approximate", report=report)
        self.expect("drop_site", 562, "approximate")
        self.expect("drop_site", stub.NEW_BUILDING, "unconverted", "site_unconverted")


class EffectTests(Case):
    def test_age_bonuses_are_credited_only_where_exported(self):
        for tid in (stub.FEUDAL, stub.CASTLE):
            self.expect("civilization_bonus", tid, "fields_exact")
        self.expect("civilization_bonus", stub.TRADE_OFF, "unconverted", "damage_class_change", "effect_not_exported")
        plain = coverage.build(self.cache, self.files["match.rules.json"], self.files["lookup.json"])
        self.expect("civilization_bonus", stub.FEUDAL, "unconverted", "effect_not_exported", report=plain)

    def test_changed_effect_is_detected(self):
        rules = deepcopy(self.files["extended.rules.json"])
        rules["civilizations"]["alpha"]["on_research"]["feudal"][0]["add"] = [["hp", 4]]
        self.expect("civilization_bonus", stub.FEUDAL, "unconverted", "effect_value_differs",
                    report=self.run_report(rules))
        rules = deepcopy(self.files["extended.rules.json"])
        self.expect("technology", 435, "fields_exact")
        rules["techs"]["bloodlines"]["effects"] = []
        self.expect("technology", 435, "approximate", "effect_not_exported", report=self.run_report(rules))

    def test_missing_prerequisite_is_not_exact(self):
        rules = deepcopy(self.files["extended.rules.json"])
        self.assertTrue(rules["techs"]["upgrade_siege_onager"]["requires"])
        self.expect("technology", 320, "fields_exact")
        rules["techs"]["upgrade_siege_onager"]["requires"] = []
        self.expect("technology", 320, "approximate", "prerequisite_not_exported", report=self.run_report(rules))

    def test_unknown_operation_and_unreachable_records(self):
        self.expect("technology", stub.UNKNOWN, "unconverted", "unsupported_operation_57")
        self.expect("hidden_technology", stub.OTHER_ERA, "not_applicable", "other_era_or_reserved_civilization",
                    scope="outside")
        self.expect("hidden_technology", stub.EMPTY, "not_applicable", "empty_slot", scope="outside")
        self.expect("hidden_technology", stub.LOCKED, "input_missing", "prerequisite_count_unresolved",
                    scope="undetermined")
        self.expect("technology", stub.UNLISTED, "input_missing", "researchable_but_not_in_tree", scope="undetermined")

    def test_team_bonus_is_never_credited(self):
        self.expect("team_bonus", 1, "unconverted", "team_scope_not_supported")
        self.expect("team_bonus", 2, "not_applicable", "no_effect_on_converted_types")

    def test_availability_is_compared_with_the_tree(self):
        rules = deepcopy(self.files["extended.rules.json"])
        self.expect("civilization", 2, "fields_exact")
        rules["civilizations"]["beta"]["disabled"] = [*rules["civilizations"]["beta"]["disabled"], "militia"]
        item = self.expect("civilization", 2, "approximate", "visible_but_disabled", report=self.run_report(rules))
        self.assertEqual(item["hidden"], ["militia"])

    def test_malformed_command_is_refused(self):
        cache = deepcopy(self.cache)
        cache["effects"][str(5000 + stub.UNKNOWN)] = [[4, 74, -1, 0]]
        lookup = dict(self.files["lookup.json"], source_sha256=base.checksum(cache))
        self.assertRaisesRegex(ValueError, "malformed|unpack", coverage.build, cache, self.files["match.rules.json"],
                               lookup)


class IdentityTests(unittest.TestCase):
    """A source is credited only with its own entry, and one entry is credited once."""
    A, B = 8201, 8202

    @classmethod
    def setUpClass(cls):
        cls.pristine = cls.convert()

    @staticmethod
    def convert(*changes):
        cache, reference = stub.cache()
        for change in changes:
            change(cache)
        files, stages = release.convert(cache, reference)
        assert set(stages.values()) == {"ok"}, stages
        return cache, files

    def report(self, *changes, edit=None, options=None, decisions=True):
        cache, files = deepcopy(self.pristine) if not changes else self.convert(*changes)
        rules, lookup = files["extended.rules.json"], files["extended.lookup.json"]
        if edit:
            edit(rules)
        if not decisions:
            del lookup["bonus_decisions"]
        lookup["rules_sha256"] = Rules.from_dict(rules).fingerprint
        return coverage.build(cache, rules, lookup, options=options or files["systems.json"],
                              objects=stub.census(cache))

    def find(self, report, kind, uid):
        return next((r["status"], r["reasons"]) for r in report["rows"] if (r["kind"], r["id"]) == (kind, uid))

    def test_an_upgrade_belongs_to_its_own_research(self):
        exact = "fields_exact", []
        report = self.report()
        for tid in (320, 435, 100):
            self.assertEqual(self.find(report, "technology", tid), exact)
        self.assertEqual(self.find(report, "hidden_technology", 9237), exact)    # an automatic step of 237

        def move(source, target):
            def edit(rules):
                old = rules["techs"][source]
                moved = [p for p in (old.pop("convert", None), *old.pop("conversions", ())) if p]
                rules["techs"][target]["conversions"] = [*rules["techs"][target].get("conversions", ()), *moved]
            return edit
        for source, target, kind, tid in (("upgrade_siege_onager", "bloodlines", "technology", 320),
                                          ("upgrade_arbalester", "bloodlines", "hidden_technology", 9237)):
            with self.subTest(source):
                report = self.report(edit=move(source, target))
                status, reasons = self.find(report, kind, tid)
                self.assertNotEqual(status, "fields_exact")
                self.assertIn("upgrade_not_exported", reasons)
                self.assertEqual(self.find(report, "technology", 435), ("approximate", ["exported_without_source"]))

    def test_an_effect_belongs_to_its_own_research_target_and_stage(self):
        def swap(rules):
            techs = rules["techs"]
            techs["bloodlines"]["effects"], techs["loom"]["effects"] = (techs["loom"]["effects"],
                                                                         techs["bloodlines"]["effects"])
        report = self.report(edit=swap)
        for tid in (435, 22):
            status, reasons = self.find(report, "technology", tid)
            self.assertEqual(status, "approximate")
            self.assertLessEqual({"effect_not_exported", "exported_without_source"}, set(reasons))

        def later(rules):
            stages = rules["civilizations"]["alpha"]["on_research"]
            stages["imperial"] = stages.pop("castle_age")
        report = self.report(edit=later)
        self.assertEqual(self.find(report, "civilization_bonus", stub.CASTLE), ("unconverted", ["effect_not_exported"]))
        self.assertIn("exported_without_source", self.find(report, "civilization", 1)[1])

    def test_one_entry_is_not_credited_to_two_sources(self):
        def twin(cache):
            stub.bonus(cache, self.A, [[4, 74, -1, 0, 5]])
        both = [("civilization_bonus", t) for t in (stub.FEUDAL, self.A)]
        self.assertEqual({self.find(self.report(twin), *k)[0] for k in both}, {"fields_exact"})
        for decisions in (True, False):
            report = self.report(twin, decisions=decisions,
                                 edit=lambda r: r["civilizations"]["alpha"]["on_research"]["feudal"].pop())
            for key in both:
                self.assertEqual(self.find(report, *key), ("unconverted", ["effect_count_differs"]))

        def again(rules):
            rows = rules["civilizations"]["alpha"]["on_research"]["feudal"]
            rows.append(deepcopy(rows[0]))
        self.assertEqual(self.find(self.report(edit=again), *both[0]), ("unconverted", ["effect_value_differs"]))

    def test_the_remaining_source_is_named_only_if_the_value_proves_it(self):
        def other(cache):
            stub.bonus(cache, self.A, [[4, 74, -1, 0, 3]])

        def drop(rules):
            rows = rules["civilizations"]["alpha"]["on_research"]["feudal"]
            rows[:] = [r for r in rows if dict(r["add"]) != {"hp": 3}]
        report = self.report(other, edit=drop)
        self.assertEqual(self.find(report, "civilization_bonus", stub.FEUDAL)[0], "fields_exact")
        self.assertEqual(self.find(report, "civilization_bonus", self.A), ("unconverted", ["effect_not_exported"]))

        # The exporter refuses this record because of its second command, so the +5 is the other one.
        def refused(cache):
            stub.bonus(cache, self.A, [[4, 74, -1, 0, 5], [4, 74, -1, 9, 21 * 256 + 3]])
        report = self.report(refused)
        self.assertEqual(self.find(report, "civilization_bonus", stub.FEUDAL)[0], "fields_exact")
        self.assertIn("effect_not_exported", self.find(report, "civilization_bonus", self.A)[1])

    def test_worker_roles_are_counted_apart(self):
        """The shared rate reaches every form of a resource, so every form needs its own command."""
        self.assertEqual(self.find(self.report(), "civilization_bonus", 385), ("fields_exact", []))
        wood = [[5, uid, -1, 13, 1.15] for uid in (1001, 1002)]
        report = self.report(lambda c: c["effects"].update({"5385": wood}),
                             edit=lambda r: r["civilizations"]["beta"].update(rates={"wood": 1.15 ** 2}))
        self.assertEqual(self.find(report, "civilization_bonus", 385), ("unconverted", ["effect_value_differs"]))
        # Two identical additions to one role, of which the harvest settings hold a single one.
        rows = {"villager": {"civilizations": {"alpha": {"add_capacity": 5}}}}
        options = {"harvest": {"sources": {"forest": {"worker_effects": rows}}}}
        add = [[4, 1001, -1, 14, 5], [4, 1002, -1, 14, 5]]

        def start(*tids):
            return lambda c: [stub.bonus(c, t, add, required=[], name="Role") for t in tids]
        lone = self.report(start(self.A), options=options, decisions=False)
        self.assertEqual(self.find(lone, "civilization_bonus", self.A), ("fields_exact", []))
        two = self.report(start(self.A, self.B), options=options, decisions=False)
        for tid in (self.A, self.B):
            self.assertEqual(self.find(two, "civilization_bonus", tid), ("unconverted", ["effect_count_differs"]))

    def test_a_class_command_reaches_roles_with_their_own_capacity(self):
        def start(cache):
            stub.bonus(cache, self.A, [[4, -1, 4, 14, 5]], required=[], name="Carry")

        def export(rules):
            rules["civilizations"]["alpha"]["effects"] = [
                *rules["civilizations"]["alpha"]["effects"], dict(targets=["fishing_ship", "villager"],
                                                                               add=[["capacity", 5]])]
        rows = {"villager": {"civilizations": {"alpha": {"add_capacity": 5}}}}
        for settings, expected in (
                ({}, ("fields_exact", [])),                                           # follows the villager
                (dict(gatherer_capacities={"villager": 10}, worker_effects=rows), ("fields_exact", [])),
                (dict(gatherer_capacities={"villager": 10}), ("approximate", ["worker_role_change"]))):
            with self.subTest(settings):
                report = self.report(start, edit=export, decisions=False,
                                     options={"harvest": {"sources": {"forest": settings}}})
                self.assertEqual(self.find(report, "civilization_bonus", self.A), expected)
                self.assertNotIn("exported_without_source", self.find(report, "civilization", 1)[1])

    def test_disabled_and_exclusive_records(self):
        def disable(cache):
            stub.tree(cache, 1, [102, -1, -1, -1, stub.FEUDAL])
        report = self.report(disable)
        self.assertEqual(self.find(report, "hidden_technology", stub.FEUDAL),
                         ("not_applicable", ["disabled_for_its_civilization"]))
        self.assertNotIn("exported_without_source", self.find(report, "civilization", 1)[1])

        def leak(rules):
            rows = [dict(targets=["militia"], add=[["hp", 5]])]
            rules["civilizations"]["alpha"]["on_research"]["feudal"] = rows
        self.assertIn("exported_without_source", self.find(self.report(disable, edit=leak), "civilization", 1)[1])

        def choice(cache):
            stub.bonus(cache, self.B, [[102, -1, -1, -1, stub.FEUDAL]], name="Choice", civ_id=-1)
        for edit in (None, leak):
            status, reasons = self.find(self.report(choice, edit=edit), "civilization_bonus", stub.FEUDAL)
            self.assertEqual((status, "exclusive_choice_not_supported" in reasons), ("unconverted", True))

    def test_siege_targets_are_part_of_the_result(self):
        def mixed(cache):
            stub.bonus(cache, self.A, [[4, 74, -1, 0, 5], [4, 279, -1, 0, 5]])
        self.assertEqual(self.find(self.report(mixed), "civilization_bonus", self.A), ("fields_exact", []))

        def half(rules):
            for effect in rules["civilizations"]["alpha"]["on_research"]["feudal"]:
                effect["targets"] = [t for t in effect["targets"] if t != "scorpion"]
        self.assertEqual(self.find(self.report(mixed, edit=half), "civilization_bonus", self.A),
                         ("approximate", ["effect_not_exported"]))


class DenominatorTests(Case):
    def altered(self, change):
        objects = deepcopy(self.census)
        change(objects)
        report = self.run_report(objects=objects)
        return report, coverage.summarize(report)

    def test_a_truncated_census_is_never_complete(self):
        whole = coverage.summarize(self.report)["denominator"]
        self.assertEqual((whole["problems"], whole["objects"]), ([], len(self.census["objects"])))
        listed = set(self.cache["units"])

        def cut(objects):
            objects["objects"] = {k: v for k, v in objects["objects"].items() if k in listed}
        report, summary = self.altered(cut)
        self.assertFalse(summary["denominator_complete"])
        self.assertIn("object_census", summary["missing_inputs"])
        self.assertIn("object_census_truncated", summary["denominator"]["problems"])
        self.expect("unlisted_object", 4002, "input_missing", "referenced_object_not_in_census", scope="undetermined",
                    report=report)

        def dangling(uid):
            links = {"dead": 4001, "transform": 4002, "blood": uid}
            return self.altered(lambda o: o["objects"]["74"].update(links=links))
        beyond = max(self.census["scope"]["slots"].values()) + 5
        self.assertEqual(dangling(beyond)[1]["denominator"]["problems"], ["referenced_object_not_in_census"])
        empty = self.census["scope"]["empty"][-1]      # the source itself says that nothing is there
        report, summary = dangling(empty)
        self.assertTrue(summary["denominator_complete"])
        self.expect("unlisted_object", empty, "not_applicable", "reference_to_empty_slot", scope="outside",
                    report=report)
        self.assertEqual(self.altered(lambda o: o.pop("scope"))[1]["denominator"]["problems"],
                         ["object_census_without_scope"])

    def test_the_site_of_the_civilization_decides(self):
        gaia_only = self.altered(lambda o: o["objects"]["4005"].update(sites=[], civ_sites={}, gaia_sites=[12]))[0]
        self.expect("unlisted_object", 4005, "not_applicable", "no_regular_path_found", scope="outside",
                    report=gaia_only)
        elsewhere = self.altered(lambda o: o["objects"]["4005"].update(civ_sites={"2": [12]}))[0]   # starts in 1
        self.expect("unlisted_object", 4005, "not_applicable", scope="outside", report=elsewhere)
        hidden = self.altered(lambda o: o["objects"]["4006"].update(sites=[12], civ_sites={"1": [12]}))[0]
        self.expect("unlisted_object", 4006, "unconverted", "unlisted_regular_object", report=hidden)

    def test_a_listed_object_with_another_site_or_value(self):
        def change(objects):
            item = objects["objects"]["74"]
            item["civ_sites"]["2"] = [87]
            item["variants"]["hp"] = [[40, [0, 1]], [45, [2]]]
        item = self.expect("unit", 74, "approximate", "civilization_site_differs", "civilization_values_differ",
                           report=self.altered(change)[0])
        self.assertEqual((item["other_sites"], item["varied"]), ({"2": [87]}, ["hp"]))
        self.assertNotIn("civilization_site_differs", self.rows("unit", 74)["reasons"])


class IntegrityTests(Case):
    def check(self, change):
        cache = deepcopy(self.cache)
        lookup = deepcopy(self.files["extended.lookup.json"])
        change(cache, lookup)
        return coverage.integrity(cache, Rules.from_dict(self.files["extended.rules.json"]), lookup)

    def test_ram_ranks_in_one_type(self):
        """35 and 1258 resolve to one type. An upgrade between them proves that this is wrong."""
        self.assertEqual(self.report["integrity"]["notices"]["merged_ranks"], [])
        found = self.check(lambda c, _: c["effects"].update({"1": [[3, 1258, 35, -1, 0]]}))
        self.assertEqual(found["notices"]["merged_ranks"], [1258])
        found = self.check(lambda c, _: c["lines"].update({"1": [1258, 35, 422]}))
        self.assertEqual(found["notices"]["merged_ranks"], [1258])
        found = self.check(lambda c, _: c["units"]["1258"].update(hp=1))
        self.assertIn(1258, found["notices"]["alias_with_other_values"])

    def test_duplicates_and_orphans_stop_the_report(self):
        cases = dict(
            one_form_in_several_types=lambda c, k: k["types"].update(copy=dict(id=74)),
            type_without_source=lambda c, k: k["types"].pop("militia"),
            alias_to_missing_type=lambda c, k: k["unit_keys"].update(id74="nothing"),
            alias_of_missing_object=lambda c, k: k["unit_keys"].update(id9998="militia"),
            technology_bound_twice=lambda c, k: k["techs"].update(copy=dict(id=22)),
            missing_effect_record=lambda c, k: c["techs"]["22"].update(effect_id=99999),
            missing_prerequisite=lambda c, k: c["techs"]["22"].update(required=[99999]))
        for name, change in cases.items():
            with self.subTest(name):
                found = self.check(change)
                self.assertFalse(found["ok"])
                self.assertTrue(found["errors"][name])
        lookup = deepcopy(self.files["extended.lookup.json"])
        lookup["unit_keys"]["id9998"] = "militia"
        self.assertRaisesRegex(ValueError, "broken mapping", self.run_report, lookup=lookup)

    def test_references_outside_the_cache_are_listed(self):
        found = self.check(lambda c, _: c["lines"].update({"9": [74, 1906]}))
        self.assertEqual(found["notices"]["line_reference_outside_cache"], [1906])

    def test_mixed_builds_are_refused(self):
        lookup = self.files["extended.lookup.json"]
        for change in (dict(build=188329), dict(source_sha256="0" * 64)):
            self.assertRaisesRegex(ValueError, "another build", self.run_report, lookup=dict(lookup, **change))
        self.assertRaisesRegex(ValueError, "census", self.run_report, objects=dict(self.census, build=188329))
        self.assertRaisesRegex(ValueError, "audit", self.run_report, audit=dict(self.audit, build=188329))


class PublicTests(unittest.TestCase):
    def test_denominators_reconcile_with_the_studio_profile(self):
        doc = coverage.public()
        self.assertEqual((doc["build"], doc["latest_official"]), (188329, 188329))
        self.assertEqual((doc["objects"]["types"], doc["technologies"]["converted"], doc["civilizations"]["total"]),
                         (143, 113, 56))
        self.assertEqual((doc["objects"]["tree_resolved"], doc["objects"]["tree_unconverted"]), (144, 143))
        self.assertEqual(doc["native_verified"], 0)
        self.assertEqual(doc["objects"]["unlisted_objects"], "input_missing")

    def test_altered_counts_are_refused(self):
        original = data.load

        def altered(path):
            doc = original(path)
            if path.name == "combat-v1.json":
                doc["excluded"] -= 1
            return doc
        with patch.object(data, "load", altered):
            self.assertRaisesRegex(ValueError, "reconcile", coverage.public)


class CommandTests(Case):
    def run_main(self, *argv, note="diagnosis only, the source is legacy"):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as notes:
            coverage.main(argv)
        self.assertRegex(notes.getvalue(), f"^note: {note}" if note else "^$")
        return json.loads(out.getvalue())

    def test_the_report_names_the_standing_of_its_source(self):
        with TemporaryDirectory() as tmp:
            root = intake_stub.ingest(tmp).parents[1]
            args = "report", "--build", str(stub.BUILD), "--root", str(root)
            release.compile_release(stub.BUILD, root=root, reference=self.reference)
            strict = self.run_main(*args, note=None)
            self.assertEqual((strict["intake"], strict["training_eligible"], strict["calibrated"]),
                             (dict(status="strict", admitted=True), False, False))
            source = root / str(stub.BUILD) / "source"
            files, meta = release.load(source, stub.BUILD, release.SOURCE)
            shutil.rmtree(source)
            changed = dict(files, **{"census.json": dict(files["census.json"], note="edited")})
            release.install(source, changed, {k: v for k, v in meta.items() if k != "files"})
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertRaises(SystemExit, coverage.main, args)
            self.assertIn("is invalid: ['content_changed']", error.getvalue())
            release.compile_release(stub.BUILD, root=root, reference=self.reference, diagnostic=True)
            marked = self.run_main(*args, "--diagnostic", note="diagnosis only, the source is invalid")
            self.assertEqual(marked["intake"], dict(status="invalid", admitted=False))
            self.assertTrue((root / str(stub.BUILD) / "coverage-extended-diagnostic").is_dir())

    def test_report_from_folders(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            release.install(release.home(stub.BUILD, root) / "source",
                            {"rules.json": self.cache, "census.json": self.census},
                            dict(schema=release.SOURCE, build=stub.BUILD))
            # As the older tool left it: no receipt, and a conversion that names none.
            release.install(release.home(stub.BUILD, root) / "converted", self.files,
                            dict(schema=release.CONVERTED, build=stub.BUILD, calibrated=False, training_eligible=False,
                                 source_sha256=base.checksum(self.cache), stages={}))
            args = "report", "--build", str(stub.BUILD), "--root", tmp
            summary = self.run_main(*args)
            self.assertEqual(summary, self.run_main(*args))
            self.assertEqual(summary, coverage.summarize(self.report))
            plain = self.run_main(*args, "--profile", "catalog")
            self.assertGreater(summary["kinds"]["civilization_bonus"]["converted"],
                               plain["kinds"]["civilization_bonus"]["converted"])
            folder = root / "live-v1"
            folder.mkdir()
            for name, value in {"rules.json": self.files["extended.rules.json"],
                                "lookup.json": self.files["extended.lookup.json"],
                                "openings.json": {"systems": self.files["systems.json"]}}.items():
                (folder / name).write_bytes(data.encode(value))
            studio = self.run_main(*args, "--studio", str(folder))
            self.assertEqual(studio["kinds"], summary["kinds"])
            lookup = dict(self.files["extended.lookup.json"], calibrated=True)
            (folder / "lookup.json").write_bytes(data.encode(lookup))
            self.assertRaisesRegex(ValueError, "lookup.json must state calibrated=false", coverage.joint, folder)
            self.assertEqual({p.name for p in (root / str(stub.BUILD)).iterdir()},
                             {"source", "converted", "coverage-extended", "coverage-catalog", "coverage-studio"})
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertRaises(SystemExit, coverage.main, ["report", "--build", "188329", "--root", tmp])


if __name__ == "__main__":
    unittest.main()
