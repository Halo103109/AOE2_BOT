"""Identity in both directions, reachability closure and per-civilization rights. Synthetic data only."""
from copy import deepcopy
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from sim import Rules
from sim.civilizations import derive
from tests import conversion_stub as stub
from tests.test_catalog_effect_roundtrip import make_unit
from tools import conversion_coverage as coverage
from tools import conversion_identity as identity
from tools import conversion_release as release

OPENER, BONUS, NEXT, HALL, STRAY = 8300, 8201, 8301, 8302, 9999     # 9999 is cached, but in no tree
OUTSIDE = 60001                                                     # in neither the cache nor the census


def research(cache, tid, commands, civ=1, **fields):
    """A research that the tree of one civilization lists, or an unlisted one with civ=None."""
    stub.bonus(cache, tid, commands, **{"name": f"Research {tid}", "civ_id": -1, "producer_id": 12, "required": [],
                                        **fields})
    if civ:
        cache["civs"][str(civ)]["entries"].append(stub.entry(tid, "tech", 12))


def convert(*changes):
    cache, reference = stub.cache()
    for change in changes:
        change(cache)
    files, stages = release.convert(cache, reference)
    assert set(stages.values()) == {"ok"}, stages
    return cache, files


def report(cache, files, *, edit=None, objects=None, **options):
    rules, lookup = deepcopy(files["extended.rules.json"]), deepcopy(files["extended.lookup.json"])
    if edit:
        edit(rules)
    lookup["rules_sha256"] = Rules.from_dict(rules).fingerprint
    found = coverage.build(cache, rules, lookup, **{"options": files["systems.json"],
                                                    "objects": objects or stub.census(cache), **options})
    return {(r["kind"], r["id"]): r for r in found["rows"]}


class IdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache, cls.files = convert()

    def check(self, change=lambda lookup, cache, rules: None):
        cache, lookup, rules = (deepcopy(v) for v in (self.cache, self.files["extended.lookup.json"],
                                                      self.files["extended.rules.json"]))
        change(lookup, cache, rules)
        return coverage.integrity(cache, Rules.from_dict(rules), lookup)

    def test_the_reviewed_tables_are_one_to_one(self):
        for table in (identity.UNITS, identity.TECHS):
            self.assertEqual(len(set(table.values())), len(table))
        self.assertEqual([identity.source_id(n, identity.UNITS, "id") for n in ("militia", "id7777", "id74", "id074", "x")],
                         [74, 7777, None, None, None])      # 74 has a reviewed name and no second one

    def test_legitimate_other_forms_are_explicit(self):
        found = self.check()
        self.assertTrue(found["ok"], found["errors"])
        self.assertEqual(found["aliases"]["shared_form"], [293, 621, 1258])
        self.assertLessEqual({141, 142, 143, 622, 623, 624, 1012, 3012}, set(found["aliases"]["age_form"]))
        keys = {int(k[2:]) for k in self.files["extended.lookup.json"]["unit_keys"]}
        self.assertEqual(sorted(uid for ids in found["aliases"].values() for uid in ids), sorted(keys))

    def test_wrong_missing_and_additional_bindings(self):
        def both(k, c, r):      # rules and lookup agree with each other, but not with the source
            k["types"]["militia"], k["types"]["scorpion"] = k["types"]["scorpion"], k["types"]["militia"]
            k["unit_keys"].update(id74="scorpion", id279="militia")
        cases = {
            "object_key_differs": [
                lambda k, c, r: k["unit_keys"].update(id74="scorpion"), lambda k, c, r: k["unit_keys"].pop("id74"),
                lambda k, c, r: k["unit_keys"].pop("id293"), lambda k, c, r: k["unit_keys"].update(id142="barracks"),
                lambda k, c, r: k["unit_keys"].update({f"id{stub.NEW_UNIT}": "militia"}), both],
            "type_bound_to_another_object": [
                lambda k, c, r: k["types"]["militia"].update(id=279), both,
                lambda k, c, r: k["types"]["militia"].update(form_id=4),
                lambda k, c, r: k["types"]["town_center"].update(production_id=12)],
            "technology_key_differs": [
                lambda k, c, r: k["tech_keys"].update(tech435="loom"), lambda k, c, r: k["tech_keys"].pop("tech435"),
                lambda k, c, r: k["tech_keys"].update({f"tech{stub.NEW_TECH}": "loom"})],
            "technology_bound_to_another_research": [lambda k, c, r: k["techs"]["bloodlines"].update(id=39)],
            "malformed_key": [lambda k, c, r: k["unit_keys"].update(id074="militia")],
            "name_without_reviewed_id": [lambda k, c, r: (r["types"].update(id74=r["types"]["militia"]),
                                                          k["types"].update(id74=dict(id=74)))],
            "object_view_differs": [lambda k, c, r: k["units"]["74"].update(key="scorpion"),
                                    lambda k, c, r: k["units"]["279"].update(key=None),
                                    lambda k, c, r: k["units"].pop("74")],
            "technology_view_differs": [lambda k, c, r: k["research"]["435"].update(key="loom")],
            "line_view_differs": [lambda k, c, r: k["lines"]["1"][0].update(key="militia"),
                                  lambda k, c, r: k["lines"].pop("1")],
            "legacy_name_differs": [lambda k, c, r: k["legacy_types"].update(archer="militia")],
            "civilization_bound_to_another_slot": [lambda k, c, r: k["civilizations"]["alpha"].update(id=2),
                                                   lambda k, c, r: k["civilizations"].pop("beta")],
            "mapped_and_excluded": [lambda k, c, r: k["excluded_units"].update({"74": "area damage"})],
            "source_record_with_another_id": [lambda k, c, r: c["units"]["74"].update(id=75)],
            "shared_form_without_source": [lambda k, c, r: c["units"]["293"].pop("other_form_of")]}
        for error, changes in cases.items():
            for number, change in enumerate(changes):
                with self.subTest(error, number=number):
                    found = self.check(change)
                    self.assertFalse(found["ok"])
                    self.assertTrue(found["errors"][error], found["errors"])

    def test_a_wrong_binding_never_reaches_a_report(self):
        for change in (dict(unit_keys={"id74": "scorpion"}), dict(tech_keys={"tech435": "loom"})):
            files = deepcopy(self.files)
            for section, row in change.items():
                files["extended.lookup.json"][section].update(row)
            self.assertRaisesRegex(ValueError, "broken mapping", report, self.cache, files)
        original = release.joint_index

        def wrong(*args):
            lookup = original(*args)
            lookup["unit_keys"]["id74"] = "scorpion"
            return lookup
        with patch.object(release, "joint_index", wrong):
            files, stages = release.convert(*stub.cache())
        self.assertRegex(stages["extended"], "refused.*broken mapping.*object_key_differs")
        self.assertNotIn("extended.rules.json", files)

    def test_an_unreviewed_other_form_is_listed(self):
        found = self.check(lambda k, c, r: c["units"][str(STRAY)].update(other_form_of=74))
        self.assertTrue(found["ok"])
        self.assertEqual(found["notices"]["form_without_reviewed_alias"], [STRAY])

    def test_the_fish_trap_of_the_work_profile_is_accepted(self):
        """The Studio export binds 199 without touching the descriptive views."""
        def trap(k, c, r):
            c["units"]["199"] = make_unit(199, kind="building", class_id=3)
            k["units"]["199"], k["excluded_units"]["199"] = dict(key=None), "special mechanics or unreviewed form"
            r["types"]["fish_trap"] = dict(r["types"]["farm"])
            k["types"]["fish_trap"], k["unit_keys"]["id199"] = dict(id=199, form_id=199, production_id=199), "fish_trap"
        found = self.check(trap)
        self.assertTrue(found["ok"], found["errors"])


class LineTests(unittest.TestCase):
    """Each unit line on its own. The same objects in another line or order are another lookup."""
    RAMS, ARCHERS = "-291", "-1901"
    SOURCE = {RAMS: [1258, 35], ARCHERS: [4, 24, 492]}

    @classmethod
    def setUpClass(cls):
        cls.cache, cls.files = convert(lambda cache: cache.update(lines=deepcopy(cls.SOURCE)))

    def edited(self, change=lambda lines: None):
        lookup = deepcopy(self.files["extended.lookup.json"])
        change(lookup["lines"])
        return lookup

    def refused(self, change, *lines):
        lookup = self.edited(change)
        found = coverage.integrity(self.cache, Rules.from_dict(self.files["extended.rules.json"]), lookup)
        self.assertEqual({k: v for k, v in found["errors"].items() if v}, {"line_view_differs": sorted(lines)})
        self.assertRaisesRegex(ValueError, "broken mapping", report, self.cache,
                               dict(self.files, **{"extended.lookup.json": lookup}))
        return lookup

    def host(self, lookup):
        """(rams, archers, base of 4) as the simulator host reads them. The older pinned engine has no host."""
        try:
            from sim.per.host_catalog import Catalog
        except ModuleNotFoundError:
            return None
        found = Catalog(Rules.from_dict(self.files["extended.rules.json"]), lookup)
        return found.object_ids(int(self.RAMS)), found.object_ids(int(self.ARCHERS)), found.base[4]

    def test_the_source_lines_pass_with_the_known_ram_notice(self):
        for name in ("lookup.json", "extended.lookup.json"):
            lines = self.files[name]["lines"]
            self.assertEqual({k: [m["id"] for m in row] for k, row in lines.items()}, self.SOURCE)
            self.assertEqual([m["key"] for m in lines[self.RAMS]], ["ram", "ram"])     # the reviewed shared form
        for rules, lookup in (("match.rules.json", "lookup.json"), ("extended.rules.json", "extended.lookup.json")):
            found = coverage.integrity(self.cache, Rules.from_dict(self.files[rules]), self.files[lookup])
            self.assertTrue(found["ok"], found["errors"])
            self.assertEqual(found["notices"]["merged_ranks"], [1258])
        self.assertTrue(report(self.cache, self.files))
        self.assertIn(self.host(self.edited()), (None, ((35,), (4, 24, 492), 4)))

    def test_two_exchanged_lines(self):
        def swap(lines):
            lines[self.RAMS], lines[self.ARCHERS] = lines[self.ARCHERS], lines[self.RAMS]
        self.assertIn(self.host(self.refused(swap, self.RAMS, self.ARCHERS)), (None, ((4, 24, 492), (35,), 4)))

    def test_a_repeated_member(self):
        lookup = self.refused(lambda lines: lines[self.ARCHERS].append(dict(lines[self.ARCHERS][0])), self.ARCHERS)
        self.assertIn(self.host(lookup), (None, ((35,), (4, 24, 492, 4), 4)))
        self.refused(lambda lines: lines[self.RAMS].append(dict(lines[self.RAMS][0])), self.RAMS)

    def test_a_reversed_line(self):
        lookup = self.refused(lambda lines: lines[self.ARCHERS].reverse(), self.ARCHERS)
        self.assertIn(self.host(lookup), (None, ((35,), (492, 24, 4), 492)))
        self.refused(lambda lines: lines[self.RAMS].reverse(), self.RAMS)

    def test_moved_missing_and_renamed_lines(self):
        rams, archers = self.RAMS, self.ARCHERS
        for change, lines in (
                (lambda k: k[rams].append(k[archers].pop()), (rams, archers)),
                (lambda k: k[archers].pop(1), (archers,)),
                (lambda k: k[rams][0].update(key=None), (rams,)),        # the shared form lost its reviewed name
                (lambda k: k.update({"-290": k.pop(rams)}), ("-290", rams)),
                (lambda k: k.update({"-290": deepcopy(k[rams])}), ("-290",))):
            with self.subTest(lines=lines):
                self.refused(change, *lines)


class ReachTests(unittest.TestCase):
    """The age bonus names militia and a second object. Either both receive it or none."""

    @classmethod
    def setUpClass(cls):
        _, cls.files = convert()
        plain = derive(Rules.from_dict(cls.files["combat.rules.json"]), "alpha", ("feudal",))[0]
        cls.before = {name: spec.hp for name, spec in plain.items()}

    def outcome(self, *changes, commands=None, target=STRAY, objects=None, name="militia"):
        commands = commands or [[4, 74, -1, 0, 5], [4, target, -1, 0, 5]]
        cache, _ = stub.cache()
        for change in (lambda c: stub.bonus(c, BONUS, commands), *changes):
            change(cache)
        # None of these changes touches the catalog itself, so one conversion serves all of them.
        doc, decisions = release.staged_bonuses(cache, self.files["combat.rules.json"], self.files["lookup.json"],
                                                objects(cache) if objects else None)
        new = derive(Rules.from_dict(doc), "alpha", ("feudal",))[0][name].hp
        # The stub has a bonus of +5 for militia of its own.
        return decisions[str(BONUS)], new - self.before[name] - 5 * (name == "militia")
    WHOLE, REFUSED, OPEN = ("added_on_age", 5), ("target_not_converted", 0), ("target_reachability_unknown", 0)

    def test_objects_that_a_reachable_research_hands_out(self):
        def opener(*commands, **fields):
            return lambda c: research(c, OPENER, [list(row) for row in commands], **fields)
        enable = (2, STRAY, 1, -1, 0)
        self.assertEqual(self.outcome(), self.WHOLE)                                    # nobody can own it
        for name, change in dict(
                enable=opener(enable), upgrade=opener((3, 74, STRAY, -1, 0)), spawn=opener((7, STRAY, 12, 3, 0)),
                hidden=opener(enable, civ=None, producer_id=-1, required=[101]),
                tree=lambda c: stub.tree(c, 1, list(enable))).items():
            with self.subTest(name):
                self.assertEqual(self.outcome(change), self.REFUSED)
        for name, changes in dict(
                switched_off=[opener((2, STRAY, 0, -1, 0))],
                other_civilization=[opener(enable, civ=2, civ_id=2)],
                disabled=[opener(enable), lambda c: stub.tree(c, 1, [102, -1, -1, -1, OPENER])],
                no_earlier_form=[opener((3, 1806, STRAY, -1, 0))]).items():             # alpha has no church
            with self.subTest(name):
                self.assertEqual(self.outcome(*changes), self.WHOLE)

    def test_the_closure_follows_further_steps(self):
        """Research -> building -> record of the finished building -> earlier form -> better form."""
        def chain(cache):
            cache["units"][str(HALL)] = dict(make_unit(HALL, kind="building", class_id=3), built_tech_id=NEXT)
            research(cache, OPENER, [[2, HALL, 1, -1, 0]])
            research(cache, NEXT, [[2, stub.TWIN, 1, -1, 0]], civ=None, producer_id=-1, required=[NEXT + 90],
                     required_count=1)
            research(cache, NEXT + 90, [], civ=None, producer_id=-1, required=[101])
            research(cache, NEXT + 91, [[3, stub.TWIN, STRAY, -1, 0]], civ=None, producer_id=-1, required=[NEXT])
        self.assertEqual(self.outcome(chain), self.REFUSED)
        self.assertEqual(self.outcome(chain, lambda c: stub.tree(c, 1, [102, -1, -1, -1, NEXT + 91])), self.WHOLE)

    def test_a_converted_target_receives_the_whole_bonus(self):
        both = [[4, 74, -1, 0, 5], [4, 279, -1, 0, 5]]
        for name in ("militia", "scorpion"):
            self.assertEqual(self.outcome(commands=both, name=name), self.WHOLE)

    def test_an_open_question_counts_against_the_record(self):
        enable = [[2, STRAY, 1, -1, 0]]
        for name, change in dict(
                count=lambda c: research(c, OPENER, enable, civ=None, producer_id=-1, required=[101], required_count=2),
                unlisted=lambda c: research(c, OPENER, enable, civ=None),
                no_condition=lambda c: research(c, OPENER, enable, civ=None, producer_id=-1),
                ally=lambda c: (c["civs"]["2"].update(team_effect_id=9202), stub.tree(c, 2, *enable, team=True))).items():
            with self.subTest(name):
                self.assertEqual(self.outcome(change), self.OPEN)

    def test_class_commands_reach_members_outside_the_cache(self):
        whole = [[4, -1, 12, 0, 5], [4, 74, -1, 0, 5]]       # the cavalry of the stub is converted completely

        def opener(cache):
            research(cache, OPENER, [[2, 4007, 1, -1, 0]])

        def census(**fields):
            def make(cache):
                objects = stub.census(cache)
                objects["objects"]["4007"].update(fields)
                return objects
            return make
        self.assertEqual(self.outcome(commands=whole), self.WHOLE)
        self.assertEqual(self.outcome(opener, commands=whole), self.OPEN)                # nothing states its class
        self.assertEqual(self.outcome(opener, commands=whole, objects=census(class_id=12)), self.REFUSED)
        self.assertEqual(self.outcome(opener, commands=whole, objects=census(class_id=99)), self.WHOLE)
        # Available from the start at a site that this civilization has, and as another form of a knight.
        start = dict(class_id=12, start_civs=[1], sites=[12], civ_sites={"1": [12]})
        self.assertEqual(self.outcome(commands=whole, objects=census(**start)), self.REFUSED)
        self.assertEqual(self.outcome(commands=whole, objects=census(**{**start, "start_civs": [2]})), self.WHOLE)

        def dismounted(cache):
            objects = census(class_id=12)(cache)
            objects["objects"]["38"]["links"] = {"dead": 4007}
            return objects
        self.assertEqual(self.outcome(commands=whole, objects=dismounted), self.REFUSED)

    def test_coverage_names_the_member_that_misses_the_effect(self):
        cache, files = convert()
        self.assertEqual(report(cache, files)["technology", 435]["status"], "fields_exact")
        cache, files = convert(lambda c: research(c, OPENER, [[2, 4007, 1, -1, 0]]))
        objects = stub.census(cache)
        self.assertEqual(report(cache, files, objects=objects)["technology", 435]["status"], "fields_exact")
        objects["objects"]["4007"]["class_id"] = 12
        rows = report(cache, files, objects=objects)
        self.assertEqual((rows["technology", 435]["status"], rows["technology", 435]["reasons"]),
                         ("approximate", ["target_outside_cache"]))
        self.assertEqual(rows["unlisted_object", 4007]["status"], "unconverted")


class RightsTests(unittest.TestCase):
    """Beta may research the arbalester, gamma has no war galley."""

    @classmethod
    def setUpClass(cls):
        cls.pristine = convert()

    def civ(self, cid, *changes, edit=None):
        cache, files = convert(*changes) if changes else self.pristine
        return report(cache, files, edit=edit)["civilization", cid]

    def test_a_wrongly_disabled_upgrade(self):
        self.assertEqual(self.civ(2)["status"], "fields_exact")

        def off(rules):
            rules["civilizations"]["beta"]["disabled"] = [*rules["civilizations"]["beta"]["disabled"],
                                                          "upgrade_arbalester"]
        item = self.civ(2, edit=off)
        self.assertEqual((item["status"], item["reasons"], item["hidden"]),
                         ("approximate", ["visible_but_disabled"], ["upgrade_arbalester"]))
        self.assertNotIn("upgrade_arbalester", self.civ(1, edit=off)["hidden"])

    def test_an_additional_upgrade(self):
        def on(rules):
            row = rules["civilizations"]["gamma"]
            row["disabled"] = [n for n in row["disabled"] if n != "medium_warships"]
        self.assertEqual(self.civ(3)["extra"], [])
        item = self.civ(3, edit=on)
        self.assertEqual(item["extra"], ["medium_warships"])
        self.assertIn("enabled_but_not_visible", item["reasons"])

    def test_a_missing_upgrade_affects_only_its_owners(self):
        def drop(rules):
            row = rules["techs"]["medium_warships"]
            row["conversions"] = [p for p in row["conversions"] if list(p) != ["galley", "war_galley"]]
        for cid, expected in ((1, True), (2, True), (3, False)):
            item = self.civ(cid, edit=drop)
            self.assertEqual("upgrade_not_exported" in item["reasons"], expected, cid)
            self.assertEqual(item["missing_upgrades"], [["medium_warships", "galley", "war_galley"]] * expected)

    def test_a_contradictory_or_unknown_path_is_unverified(self):
        item = self.civ(2, lambda c: stub.tree(c, 2, [102, -1, -1, -1, 237]))      # disabled, but the tree shows 492
        self.assertEqual(item["reasons"], ["disable_not_exported", "enabled_but_disabled_by_tree",
                                           "unverified_research_eligibility"])
        self.assertEqual((item["barred"], item["unverified"]), (["upgrade_arbalester"], ["upgrade_arbalester"]))

        def unlisted(cache):
            rows = cache["civs"]["2"]["entries"]
            rows[:] = [e for e in rows if (e["kind"], e["id"]) != ("tech", 237)]
        item = self.civ(2, unlisted)
        self.assertEqual((item["reasons"], item["unverified"]),
                         (["unverified_research_eligibility"], ["upgrade_arbalester"]))

    def test_a_known_upgrade_does_not_hide_an_open_one(self):
        def second(cache):      # a further step of the same research, which the tree of alpha switches off
            research(cache, NEXT, [[3, 79, 234, -1, 0]], civ=None, producer_id=-1, required=[34])
            stub.tree(cache, 1, [102, -1, -1, -1, NEXT])
        item = self.civ(1, second)
        self.assertEqual((item["hidden"], item["unverified"]), ([], ["medium_warships"]))
        self.assertIn("unverified_research_eligibility", item["reasons"])

    def test_an_object_that_a_research_unlocks(self):
        item = self.civ(2, lambda c: research(c, OPENER, [[2, 529, 1, -1, 0]], civ=2))
        self.assertEqual((item["reasons"], item["locked"]), (["unlock_not_exported"], ["fire_ship"]))

    def test_an_age_keeps_its_place_when_it_also_upgrades(self):
        """A hidden step behind an age must not turn the age itself into an unlisted research."""
        def step(cache):
            research(cache, NEXT, [[3, 1103, 529, -1, 0]], civ=None, producer_id=-1, required=[103])
        item = self.civ(3, step)            # gamma has no fire ship, so nothing changes
        self.assertEqual((item["extra"], item["hidden"]), ([], self.civ(3)["hidden"]))
        self.assertEqual(self.civ(1, step)["missing_upgrades"], [["imperial", "fire_galley", "fire_ship"]])


class SlotTests(unittest.TestCase):
    """A difference between civilizations, or a value that nobody states, is never exact."""

    @classmethod
    def setUpClass(cls):
        cls.cache, cls.files = convert()
        cls.audit = coverage.audited(cls.cache, cls.files, stub.cache()[1])

    def unit(self, uid, change=None, **options):
        objects = stub.census(self.cache)
        if change:
            change(objects["objects"][str(uid)])
        rows = report(self.cache, self.files, objects=objects, audit=self.audit, **options)
        return next(rows[k, uid] for k in ("unit", "building") if (k, uid) in rows)

    def test_differences_between_civilizations(self):
        other = dict(speed=1.1, cost=[[0, 60, 1]], build_times=[[87, 20]], attacks=[[4, 9]], range=3.0)
        for uid in (358, 293, 12):      # a listed unit, an unlisted form of the villager, a building
            self.assertEqual(self.unit(uid)["status"], "fields_exact")
            for field, value in other.items():
                with self.subTest(uid=uid, field=field):
                    item = self.unit(uid, lambda o: o["variants"].update({field: [[o[field], [0, 1, 3]], [value, [2]]]}))
                    self.assertEqual((item["status"], item["varied"]), ("approximate", [field]))
                    self.assertEqual(item["reasons"], ["civilization_values_differ"])

    def test_a_civilization_without_the_object_does_not_matter(self):
        item = self.unit(70, lambda o: o["variants"].update(speed=[[0.0, [0, 1, 3]], [1.0, [2]]]))      # no house
        self.assertEqual(item["status"], "fields_exact")

    def test_unstated_values_and_slots(self):
        for change, fields, absent in (
                (lambda o: o.pop("speed"), ["speed"], []), (lambda o: o.update(cost=None), ["cost"], []),
                (lambda o: o["variants"].update(build_times=[[[[12, 5]], [0, 1, 2]], [None, [3]]]), ["build_times"], []),
                (lambda o: o.update(civs=[1, 2]), [], [3])):
            item = self.unit(358, change)
            self.assertIn("unverified_civilization_values", item["reasons"])
            self.assertEqual((item["status"], item["unverified"], item["absent_civs"]), ("approximate", fields, absent))
        cache = self.cache
        lookup = self.files["extended.lookup.json"]
        plain = coverage.build(cache, self.files["extended.rules.json"], lookup, audit=self.audit)
        item = next(r for r in plain["rows"] if (r["kind"], r["id"]) == ("unit", 358))
        self.assertEqual(item["reasons"], ["unverified_civilization_values"])       # no census at all

    def test_the_census_reads_every_slot(self):
        def unit(speed=1.0, time=25, food=60, **extra):
            make = Obj(train_locations=[Obj(unit_id=12, train_time=time)], secondary_projectile_unit=-1,
                       charge_projectile_unit=-1, resource_costs=[Obj(type=0, amount=food, flag=1)],
                       total_projectiles=1, max_total_projectiles=1)
            fight = Obj(projectile_unit_id=-1, displayed_attack=4, reload_time=2.0, max_range=0.0, min_range=0.0,
                        accuracy_percent=100, blast_width=0.0, blast_attack_level=3,
                        attacks=[Obj(class_=4, amount=4)], armours=[Obj(class_=3, amount=1)])
            return Obj(**{**dict(id=0, name="U", language_dll_name=0, type=70, class_=6, hit_points=5, hide_in_editor=0,
                                 enabled=0, dead_unit_id=-1, blood_unit_id=-1, building=None, speed=speed,
                                 line_of_sight=4.0, resource_capacity=0, garrison_capacity=0, collision_size_x=.2,
                                 collision_size_y=.2, type_50=fight, creatable=make), **extra})

        def read(*units):
            raw = Obj(civs=[Obj(units=[u]) for u in units])
            return release.census(raw, 5, range(1, len(units)))["objects"]["0"]
        same = read(unit(), unit(), unit())
        self.assertEqual(same["variants"], {})
        self.assertFalse([k for k in release.SLOT_VALUES if same[k] is None])
        self.assertEqual((same["cost"], same["build_times"], same["attacks"]), ([[0, 60, 1]], [[12, 25]], [[4, 4]]))
        for field, changed in dict(speed=dict(speed=1.2), build_times=dict(time=20), cost=dict(food=50)).items():
            row = read(unit(), unit(), unit(**changed))
            self.assertEqual(set(row["variants"]), {field})
            self.assertEqual([civs for _, civs in row["variants"][field]], [[0, 1], [2]])
        self.assertIsNone(read(unit(), unit(speed=None))["speed"])


if __name__ == "__main__":
    unittest.main()
