"""Synthetic checks for the seat context audit. No local cache, game or external engine needed."""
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
from sim.combat import damage
from sim.rules import producers
from tests.test_catalog_effect_roundtrip import make_unit
from tests.test_sim_mechanism_audit import GAPPED, STRAY, fixture
from tools import sim_catalog as catalog
from tools import sim_context_audit as context
from tools import sim_data as data
from tools import sim_profile as base

FORGING, BLOODLINES, GOLD_BONUS, KNIGHT_BONUS, TOWER_BONUS, WOOD_BONUS = 67, 435, 300, 284, 301, 385
EARLY = "forging,bloodlines,crossbows,double_bit_axe,bow_saw"
SEATS = ("1:1:alpha:1:forging,bloodlines", f"2:1:beta:3:{EARLY}", f"5:2:gamma:3:{EARLY},chemistry", "7:-:-:4")


def world():
    """Add an alternate site, a replaced site, repeated, cancelling and ineffective commands."""
    cache, reference = fixture()
    units, techs, effects, civs = (cache[k] for k in ("units", "techs", "effects", "civs"))
    # Bloodlines moves to the monastery, which the second civilization replaces.
    techs["435"].update(producer_id=104, research_locations=[[104, 30]], age=3)
    for civ in civs.values():
        for entry in civ["entries"]:
            if (entry["kind"], entry["id"]) == ("tech", BLOODLINES):
                entry["building_id"] = 104
    # Only the second civilization has this site, and it lists one research there without evidence.
    for cid in ("1", "3"):
        civs[cid]["entries"] = [e for e in civs[cid]["entries"] if (e["kind"], e["id"]) != ("building", 1734)]
    for entry in civs["2"]["entries"]:
        if entry["kind"] == "tech" and entry["id"] == 202:
            entry["building_id"] = 1734
        if entry["kind"] == "tech" and entry["id"] == 203:
            entry["building_id"] = 209
    # The female villager form, next to the canonical one, in the same source effect.
    units["293"] = dict(deepcopy(units["83"]), id=293)
    effects[str(5000 + FORGING)] += [
        [4, 83, -1, 0, 5], [4, 293, -1, 0, 5],                   # one effect on two forms
        [4, 93, -1, 1, 1], [4, 93, -1, 1, 1],                    # twice in the source, twice in the game
        [5, 74, -1, 5, 1.25], [5, 74, -1, 5, .8],                # cancel each other
        [5, 93, -1, 0, 1.0001],                                  # lost in rounding
        [4, 4, -1, 1, 1],                                        # on a unit that is upgraded away
        [4, 5, -1, 1, 1],                                        # on a unit that is disabled
        [4, 141, -1, 0, 9],                                      # on an age form only
        [4, STRAY, -1, 0, 9], [4, 777777, -1, 0, 9],             # outside every tree, outside the source
        [1, 4, 1, -1, 5],                                        # a resource, no unit
    ]
    effects["9101"] += [[101, 47, 0, 2, .5], [1, 4, 1, -1, 5]]
    return cache, reference


class ContextCase(unittest.TestCase):
    """All cases read one shared setup. A test that changes an input changes its own copy."""
    @classmethod
    def setUpClass(cls):
        if "report" not in vars(ContextCase):
            ContextCase.cache, ContextCase.reference = world()
            ContextCase.rules, ContextCase.lookup = cls.convert(cls.cache, cls.reference)
            ContextCase.report = cls.run_on(SEATS)

    @staticmethod
    def convert(cache, reference):
        rules, index = catalog.convert(cache, reference)
        return rules, json.loads(data.encode(index))

    @classmethod
    def run_on(cls, seats):
        return context.build(cls.cache, cls.rules, cls.lookup, cls.reference, seats)

    def seat(self, number, report=None):
        return next(s for s in (report or self.report)["seats"] if s["seat"] == number)

    def find(self, number, kind, report=None, **match):
        return [r for r in self.seat(number, report)["rows"] if r["kind"] == kind
                and all(v in r[k] if isinstance(r[k], list) else r[k] == v for k, v in match.items())]

    def expect(self, number, kind, status, *reasons, report=None, **match):
        found = self.find(number, kind, report, **match)
        self.assertEqual([(r["status"], r["reasons"]) for r in found], [(status, sorted(reasons))],
                         (number, kind, match))
        return found[0]


class AvailabilityTests(ContextCase):
    def test_civilizations_differ(self):
        self.expect(1, "availability", "not_applicable", "age_not_reached", "disabled_for_civilization",
                    "not_in_civilization_tree", target="fortified_church")
        self.expect(2, "availability", "effective", target="fortified_church")
        self.expect(2, "availability", "not_applicable", "disabled_for_civilization", "not_in_civilization_tree",
                    "replaced_by_other_entry", target="monastery")
        self.expect(5, "availability", "effective", target="monastery")

    def test_age_and_upgrades(self):
        self.expect(1, "availability", "inactive", "age_not_reached", target="stable")
        self.expect(2, "availability", "effective", target="stable")
        self.expect(2, "availability", "inactive", "replaced_by_other_entry", target="archer")
        self.expect(2, "availability", "effective", target="crossbowman")
        self.expect(7, "availability", "inactive", "prerequisite_missing", target="crossbowman")

    def test_starting_objects_are_an_assumption(self):
        for number in (1, 2, 5, 7):
            self.expect(number, "availability", "effective", "assumed_at_start", target="town_center")

    def test_unsupported_entries_of_the_tree(self):
        self.expect(1, "availability", "unmapped", "type_not_converted", "armor bypass or armor modification",
                    forms=GAPPED)
        self.expect(1, "availability", "unmapped", "research_not_in_rules", source=93)

    def test_alternate_sites(self):
        row = self.expect(2, "production_site", "effective", target="double_bit_axe")
        self.assertEqual(row["forms"], [1734])
        self.expect(2, "production_site", "unmapped", "unverified_location", target="bow_saw")
        self.assertEqual(self.find(5, "production_site", target="double_bit_axe"), [])
        # The tree names the monastery. This seat researches the same item in its replacement.
        self.expect(2, "availability", "effective", "researched", target="bloodlines")
        self.assertIn("other_producer_only", self.expect(
            2, "availability", "effective", "other_producer_only", target="bloodlines",
            report=self.run_on(["2:1:beta:3"]))["reasons"])

    def test_disabled_research_is_not_passed_to_the_engine(self):
        seat = self.seat(5)
        self.assertNotIn("chemistry", seat["researched"])
        self.assertIn("disabled_for_civilization", seat["refused"]["chemistry"])
        with self.assertRaises(ValueError):
            derive(Rules.from_dict(self.rules), "gamma", ["chemistry"])
        row = self.find(5, "research_effect", source=47)[0]
        self.assertEqual(row["status"], "inactive")
        self.assertIn("disabled_for_civilization", row["reasons"])

    def test_early_research_is_refused_not_credited(self):
        seat = self.seat(1)
        self.assertEqual((seat["researched"], sorted(seat["refused"])), ([], ["bloodlines", "forging"]))
        for row in self.find(1, "research_effect", source=FORGING, configured=True):
            self.assertEqual(row["status"], "inactive")
            self.assertIn("age_not_reached", row["reasons"])


class EffectTests(ContextCase):
    def test_before_and_after_an_age(self):
        early, late = (self.run_on([f"1:1:alpha:{age}"]) for age in (1, 2))
        for report, status, reasons in ((early, "inactive", ["age_not_reached"]), (late, "effective", [])):
            rows = self.find(1, "age_form", report, target="barracks", source=101)
            self.assertTrue(rows)
            self.assertEqual({(r["status"], *r["reasons"]) for r in rows}, {(status, *reasons)})
        self.expect(1, "research_effect", "inactive", "not_researched", report=early, source=101,
                    target="scout", commands=0)
        self.expect(1, "research_effect", "effective", report=late, source=101, target="scout", commands=0)
        self.expect(1, "age_form", "unmapped", "reload_s_change_not_translated", report=late, source=101,
                    fields="reload_s")

    def test_civilization_bonuses(self):
        self.assertEqual(self.expect(1, "civilization_bonus", "effective", source=GOLD_BONUS)["fields"], ["rates"])
        for number, fields in ((0, ["cost"]), (2, ["hp"]), (3, ["reload"])):
            row = self.expect(1, "civilization_bonus", "effective", source=KNIGHT_BONUS, target="knight",
                              commands=number)
            self.assertEqual(row["fields"], fields)
        self.expect(1, "civilization_bonus", "unknown", "bonus_not_reviewed", source=8001)
        self.assertEqual(self.find(5, "civilization_bonus"), [])
        self.assertEqual(self.find(7, "civilization_bonus"), [])

    def test_prices_of_research(self):
        self.assertEqual(self.expect(1, "technology_tree", "effective", target="imperial", commands=2)["fields"],
                         ["seconds"])
        self.expect(1, "technology_tree", "unmapped", "unsupported_effect", target="imperial", commands=4)
        self.expect(2, "technology_tree", "unknown", "indirect_effect_not_assessed", commands=0)

    def test_repeated_commands(self):
        start = len(fixture()[0]["effects"][str(5000 + FORGING)])
        # Both villager forms carry the same effect. The seat has one villager entry and one change.
        row = self.expect(2, "research_effect", "effective", source=FORGING, target="villager")
        self.assertEqual((row["forms"], row["commands"]), ([83, 293], [start, start + 1]))
        actual = self.derived(self.rules, 2)[0]["villager"].hp
        self.assertEqual(actual, self.rules["types"]["villager"]["hp"] + 5)
        row = self.expect(2, "research_effect", "effective", source=FORGING, commands=start + 2)
        self.assertEqual(row["commands"], [start + 2, start + 3])

    def test_no_change_is_not_effective(self):
        start = len(fixture()[0]["effects"][str(5000 + FORGING)])
        for offset, reason in ((4, "cancelled_within_source"), (5, "cancelled_within_source"),
                               (6, "no_change_in_seat_rules"), (7, "target_replaced"), (8, "target_disabled")):
            self.expect(5, "research_effect", "inactive", reason, source=FORGING, commands=start + offset)
        # The same command does reach a seat that still has the unit.
        seat = self.run_on(["1:1:alpha:2:forging"])
        self.expect(1, "research_effect", "effective", report=seat, source=FORGING, commands=start + 7)

    def test_unsupported_and_unknown_targets(self):
        start = len(fixture()[0]["effects"][str(5000 + FORGING)])
        for offset, status, reason in ((9, "unmapped", "command_for_other_form_only"),
                                       (10, "unknown", "target_not_indexed"), (11, "unknown", "target_not_in_source"),
                                       (12, "unknown", "indirect_effect_not_assessed")):
            self.expect(2, "research_effect", status, reason, source=FORGING, commands=start + offset)
        self.expect(2, "research_effect", "unmapped", "unsupported_effect", source=FORGING, target="knight",
                    commands=2)

    def test_conversions(self):
        self.assertEqual(self.expect(2, "research_conversion", "effective", source=100)["fields"], ["aliases"])
        self.expect(1, "research_conversion", "inactive", "not_researched", source=100)
        self.expect(5, "research_conversion", "inactive", "disabled_for_civilization", source=34, target="war_galley")

    def test_source_only_research(self):
        report = self.run_on(["1:1:alpha:4:tech93,tech437,tech239,tech8001"])
        self.assertEqual(self.seat(1, report)["researched"], ["feudal", "castle_age", "imperial"])
        for source, kind, found in ((93, "research_effect", ("unknown", "research_not_in_rules",
                                                             "target_not_in_source")),
                                    (437, "research_effect", ("unmapped", "research_not_in_rules")),
                                    (239, "research_conversion", ("unmapped", "conversion_not_in_rules",
                                                                  "research_not_in_rules"))):
            self.assertEqual({(r["status"], *r["reasons"]) for r in self.find(1, kind, report, source=source)}, {found})
        self.expect(1, "research_effect", "unknown", "hidden_technology_not_reviewed", "research_not_in_rules",
                    report=report, source=8001)

    def test_hidden_technologies_stay_visible_in_the_report(self):
        cache = deepcopy(self.cache)
        cache["techs"]["9500"] = dict(cache["techs"]["9237"], id=9500, effect_id=9500, required=[], required_count=0)
        cache["effects"]["9500"] = [[4, 38, -1, 0, 50]]
        cache["effects"]["14237"].append([4, 492, -1, 0, 50])  # beside the conversion that is used
        report = context.build(cache, *self.convert(cache, self.reference), self.reference,
                               ["1:1:alpha:4:crossbows,upgrade_arbalester"])
        self.expect(1, "research_effect", "unknown", "hidden_technology_not_reviewed", report=report, source=9500)
        self.expect(1, "research_effect", "unknown", "hidden_technology_not_reviewed", report=report, source=9237)
        self.expect(1, "research_conversion", "effective", report=report, source=237)

    @staticmethod
    def order(seat):
        return [name for name in ("feudal", "castle_age", "imperial")[:seat["age"] - 1]] + [
            t for t in seat["researched"] if t not in ("feudal", "castle_age", "imperial")]

    def derived(self, rules, number, report=None):
        seat = self.seat(number, report)
        rules = rules if isinstance(rules, Rules) else Rules.from_dict(rules)
        return derive(rules, seat["civ"].replace("-", ""), self.order(seat))

    def test_a_fresh_conversion_without_the_command_agrees(self):
        """Independent of the audit: delete commands in the source, convert everything again."""
        checked = {"effective": 0, "inactive": 0}
        actual, seen = {}, {}
        for number in (1, 2, 5, 7):
            actual[number] = self.derived(self.rules, number)
            for row in self.seat(number)["rows"]:
                if (row["kind"] not in ("research_effect", "civilization_bonus") or not row["configured"]
                        or not row["active"] or not row["forms"]):
                    continue
                token = row["source"], *row["commands"]
                if token not in seen:
                    cache = deepcopy(self.cache)
                    effect = str(cache["techs"][str(row["source"])]["effect_id"])
                    cache["effects"][effect] = [c for i, c in enumerate(cache["effects"][effect])
                                                if i not in row["commands"]]
                    try:
                        seen[token] = Rules.from_dict(catalog.convert(cache, self.reference)[0])
                    except ValueError:  # the converter refuses a research without any effect
                        seen[token] = None
                if seen[token] is None:
                    continue
                other = self.derived(seen[token], number)
                old, new = (types[0][row["target"]] for types in (actual[number], other))
                if row["status"] == "effective":
                    for field in row["fields"]:
                        self.assertNotEqual(getattr(old, field), getattr(new, field), row)
                elif row["reasons"] == ["no_change_in_seat_rules"]:
                    self.assertEqual(old, new, row)
                checked[row["status"]] += 1
        self.assertGreater(checked["effective"], 20)
        self.assertGreater(checked["inactive"], 5)


class AgeClassTests(ContextCase):
    def build(self, age=2, **attacks):
        cache, reference = world()
        for uid, values in ((109, attacks["base"]), (141, attacks["feudal"]), (142, attacks["castle"]),
                            (143, attacks["castle"])):
            cache["units"][str(uid)].update(attacks=values, attack_entries=[[int(k), v] for k, v in values.items()],
                                            displayed_attack=next(iter(values.values())))
        rules, lookup = self.convert(cache, reference)
        spec = derive(Rules.from_dict(rules), "", ["feudal", "castle_age"][:age - 1])[0]["town_center"]
        return context.build(cache, rules, lookup, reference, [f"1:1:-:{age}"]), dict(spec.attacks)

    def gaps(self, report, **match):
        return {(r["status"], tuple(r["reasons"]), *r["fields"])
                for r in self.find(1, "age_form", report, target="town_center", **match)
                if {"attack", "attacks", "primary_attack_class"} & set(r["fields"])}

    def test_other_class_is_never_effective(self):
        report, built = self.build(base={"3": 5}, feudal={"4": 7}, castle={"4": 7})
        self.assertEqual(built, {3: 7})  # the engine raises the old class instead
        self.assertEqual(self.gaps(report, source=101), {
            ("unmapped", ("primary_attack_class_not_converted",), "primary_attack_class"),
            ("unmapped", ("applied_to_another_attack_class",), "attack")})

    def test_equal_value_in_another_class(self):
        report, built = self.build(base={"3": 5}, feudal={"4": 5}, castle={"3": 6}, age=3)
        self.assertEqual(built, {3: 6})
        self.assertEqual(self.gaps(report, source=101),
                         {("unmapped", ("primary_attack_class_not_converted",), "primary_attack_class")})
        # The next form is back at the first class, where the patch is right.
        self.assertEqual(self.gaps(report, source=102), {("effective", (), "attack", "attacks")})

    def test_same_class(self):
        report, built = self.build(base={"3": 5}, feudal={"3": 8}, castle={"3": 8})
        self.assertEqual(built, {3: 8})
        self.assertEqual(self.gaps(report, source=101), {("effective", (), "attack", "attacks")})


def entries(cache, civ, kind, uid):
    return [e for e in cache["civs"][civ]["entries"] if (e["kind"], e["id"]) == (kind, uid)]


class PlaceTests(ContextCase):
    """Alternate places under the civilization's own replacement. The engine answers every order itself."""
    MONASTERY, CHURCH, UNIVERSITY, KNIGHT = 104, 1806, 209, 38

    def setUp(self):
        self.source, _ = world()
        # The reviewed counterexample: the stable first, the monastery as the other place.
        self.source["techs"]["435"].update(producer_id=101, research_locations=[[101, 30], [104, 30]], age=2)

    def build(self, *seats):
        rules, lookup = self.convert(self.source, self.reference)
        self.book = context.Book(self.source, rules, lookup, self.reference)
        return context.build(self.source, rules, lookup, self.reference, seats)

    def player(self, text):
        return context.admit(self.book, context.parse_seat(text))

    def site(self, report, number, status, *reasons, target="bloodlines", **match):
        return self.expect(number, "production_site", status, *reasons, report=report, target=target, **match)

    def check(self, row, actual, *, waiting=(), blocked=(), refused="", built=True):
        done = not refused
        self.assertEqual((row["place"]["actual_key"], row["place"]["blocked"], row["waiting"]),
                         (actual, list(blocked), list(waiting)))
        self.assertEqual(row["trial"], dict(built=built, refused=refused, completed=done, paid_in_full=done))

    def test_original_and_replaced_place(self):
        report = self.build("1:1:alpha:3", "2:1:beta:3")
        for number, actual_id, actual in ((1, self.MONASTERY, "monastery"), (2, self.CHURCH, "fortified_church")):
            row = self.site(report, number, "effective")
            self.check(row, actual)
            self.assertEqual((row["place"]["source"], row["place"]["source_key"], row["place"]["actual"], row["forms"]),
                             (self.MONASTERY, "monastery", actual_id, [self.MONASTERY]))
            self.assertEqual(row["place"]["inherited_time"], number == 2)
        beta = self.player("2:1:beta:3")
        self.assertEqual(producers(beta.state.definitions["bloodlines"], beta.state.aliases),
                         ("stable", "fortified_church"))
        # Both the first place and the replacement charge the real price and finish in the stated time.
        for site in ("stable", "fortified_church"):
            used = beta.trial("bloodlines", site)["use"]
            self.assertEqual(used, dict(refused="", paid=(150, 0, 100, 0), ticks=30, completed=True), site)
        # The source building itself cannot be built by this seat, nor used without the replacement.
        self.assertEqual(beta.trial("bloodlines", "monastery"),
                         dict(build=dict(refused="locked", paid=(0, 0, 0, 0), ticks=0, completed=False), use=None))

    def test_place_and_research_wait_for_their_own_age(self):
        report = self.build("1:1:alpha:2", "2:1:beta:2", "3:1:beta:1")
        for number, actual in ((1, "monastery"), (2, "fortified_church")):
            # The research itself is open at the stable. Only this place is not.
            self.check(self.site(report, number, "inactive", "producer_unavailable"), actual,
                       blocked=["age_not_reached"], refused="locked", built=False)
        self.assertTrue(self.player("2:1:beta:2").trial("bloodlines", "stable")["use"]["completed"])
        self.check(self.site(report, 3, "inactive", "producer_unavailable"), "fortified_church",
                   blocked=["age_not_reached"], waiting=["age_not_reached", "producer_unavailable"],
                   refused="locked", built=False)
        # The other way round: the place stands, the research is one age later.
        self.source["techs"]["435"]["age"] = 4
        row = self.site(self.build("2:1:beta:3"), 2, "effective")
        self.check(row, "fortified_church", waiting=["age_not_reached"], refused="locked")

    def test_missing_prerequisite(self):
        self.source["techs"]["435"]["required"] = [FORGING]
        report = self.build("1:1:beta:3", "2:1:beta:3:forging")
        self.check(self.site(report, 1, "effective"), "fortified_church", waiting=["prerequisite_missing"],
                   refused="locked")
        self.check(self.site(report, 2, "effective"), "fortified_church")

    def test_research_is_not_repeated(self):
        row = self.site(self.build("2:1:beta:3:bloodlines"), 2, "effective")
        self.check(row, "fortified_church", waiting=["already_researched"], refused="duplicate_tech")

    def test_place_missing_from_the_civilization(self):
        civ = self.source["civs"]["3"]
        civ["entries"] = [e for e in civ["entries"] if (e["kind"], e["id"]) != ("building", self.MONASTERY)]
        report = self.build("5:2:gamma:3")
        self.check(self.site(report, 5, "inactive", "producer_unavailable"), "monastery",
                   blocked=["disabled_for_civilization"], refused="locked", built=False)

    def test_disabled_research_at_a_usable_place(self):
        self.source["techs"]["34"]["research_locations"].append([self.UNIVERSITY, 50])
        for cid in self.source["civs"]:
            entries(self.source, cid, "tech", 34)[0]["building_id"] = self.UNIVERSITY
        report = self.build("1:1:alpha:3", "5:2:gamma:3")
        research = self.lookup["tech_keys"]["tech34"]
        self.check(self.site(report, 1, "effective", target=research), "university")
        row = self.site(report, 5, "inactive", "target_disabled", target=research)
        self.check(row, "university", waiting=["disabled_for_civilization"], refused="locked")

    def test_tree_names_the_replacement_itself(self):
        self.source["techs"]["435"].update(producer_id=104, research_locations=[[104, 30]], age=3)
        for uid, reason in ((self.CHURCH, "reached_through_replacement"), (self.UNIVERSITY, None)):
            entries(self.source, "2", "tech", BLOODLINES)[0]["building_id"] = uid
            report = self.build("1:1:alpha:3", "2:1:beta:3")
            self.assertEqual(self.find(1, "production_site", report, target="bloodlines"), [])
            if reason:
                row = self.site(report, 2, "effective", reason)
                self.check(row, "fortified_church")
                self.assertEqual((row["place"]["source"], row["place"]["actual"]), (uid, uid))
            else:  # a place that no replacement leads to stays a gap, and the engine refuses it
                self.assertNotIn("trial", self.site(report, 2, "unmapped", "unverified_location"))
                used = self.player("2:1:beta:3").trial("bloodlines", "university")
                self.assertEqual((used["build"]["completed"], used["use"]["refused"], used["use"]["paid"]),
                                 (True, "locked", (0, 0, 0, 0)))

    def test_other_time_at_the_replacement_stays_open(self):
        self.source["techs"]["435"]["research_locations"].append([self.CHURCH, 45])
        report = self.build("1:1:alpha:3", "2:1:beta:3")
        self.check(self.site(report, 1, "effective"), "monastery")
        self.assertCountEqual([(r["status"], r["reasons"], r["fields"])
                               for r in self.find(2, "production_site", report, target="bloodlines")],
                              [("effective", [], ["producers"]),
                               ("unmapped", ["location_specific_duration"], ["seconds"])])

    def test_training_place(self):
        knight = self.source["units"][str(self.KNIGHT)]
        knight.update(producer_id=104, train_locations=[[104, knight["time_s"]], [1806, knight["time_s"]]])
        report = self.build("1:1:alpha:3", "2:1:beta:3", "3:1:beta:2")
        # Without the replacement the second place is a gap. With it, it is the place the engine uses.
        self.assertNotIn("trial", self.site(report, 1, "unmapped", "first_producer_only", target="knight"))
        self.check(self.site(report, 2, "effective", "reached_through_replacement", target="knight"),
                   "fortified_church")
        self.check(self.site(report, 3, "inactive", "producer_unavailable", target="knight"), "fortified_church",
                   blocked=["age_not_reached"], waiting=["age_not_reached", "producer_unavailable"],
                   refused="locked", built=False)
        for text, site in (("1:1:alpha:3", "monastery"), ("2:1:beta:3", "fortified_church")):
            seat = self.player(text)
            spec, used = seat.state.types["knight"], seat.trial("knight", site)["use"]
            self.assertTrue(any(spec.cost))
            self.assertEqual((used["refused"], used["paid"], used["completed"]), ("", spec.cost, True))
        # An upgraded unit is no longer trained under its old name.
        seat = self.player("2:1:beta:3:crossbows")
        self.assertEqual(seat.trial("archer", "range")["use"]["refused"], "unknown_or_outdated_unit")
        self.assertTrue(seat.trial("crossbowman", "range")["use"]["completed"])

    def test_stock_is_charged_or_refused(self):
        self.build("2:1:beta:3")
        seat = self.player("2:1:beta:3")
        place, item = seat.state.types["fortified_church"].cost, seat.state.definitions["bloodlines"].cost
        exact = [a + b for a, b in zip(place, item)]
        short = seat.trial("bloodlines", "fortified_church", stock=(exact[0] - 1, *exact[1:]))
        self.assertEqual((short["build"]["paid"], short["use"]["refused"], short["use"]["paid"]),
                         (place, "resources", (0, 0, 0, 0)))
        poor = seat.trial("bloodlines", "fortified_church", stock=(150, 0, 100, 0))
        self.assertEqual((poor["build"]["refused"], poor["use"]), ("resources", None))

    def test_every_reachable_item_can_be_made(self):
        """The trial map itself must not decide anything, on land, at the shore or in the town center."""
        self.build("2:1:beta:3")
        seats = self.player("1:1:alpha:4"), self.player("2:1:beta:3")
        checked = set()
        for seat in seats:
            for name in sorted(seat.state.types.keys() | seat.state.definitions.keys()):
                item = seat.state.types.get(name) or seat.state.definitions[name]
                if not item.producer:
                    continue
                for site in producers(item, seat.state.aliases):
                    if site not in seat.complete:
                        continue
                    used = seat.trial(name, site)["use"]
                    self.assertEqual(used["completed"], not seat.waiting(name), (name, site, used))
                    self.assertEqual(any(used["paid"]), used["completed"] and any(item.cost), (name, site))
                    checked.add((site, used["completed"]))
        self.assertLessEqual({("dock", True), ("town_center", True), ("fortified_church", True)}, checked)

    def test_a_different_engine_answer_stops_the_audit(self):
        def refuse(player, name, site, stock=None):
            return dict(original(player, name, site), use=dict(refused="locked", paid=(0,) * 4, ticks=0,
                                                               completed=False))
        original = context.Player.trial
        with patch.object(context.Player, "trial", refuse), self.assertRaisesRegex(ValueError, "trial disagrees"):
            self.build("2:1:beta:3")

    def test_summary_keeps_the_three_facts_apart(self):
        report = self.build("1:1:alpha:3", "2:1:beta:2", "3:1:beta:3:bloodlines", "4:1:beta:3")
        rows = [r for s in report["seats"] for r in s["rows"] if r["kind"] == "production_site" and r["configured"]]
        summary = context.summarize(report)
        found = summary["production_places"]
        self.assertEqual({k: found[k] for k in ("listed", "usable", "ready", "completed")}, dict(
            listed=len(rows), usable=sum(not r["place"]["blocked"] for r in rows),
            ready=sum(not r["place"]["blocked"] and not r["waiting"] for r in rows),
            completed=sum(r["trial"]["completed"] for r in rows)))
        self.assertEqual(found["replaced"], 3)  # each beta seat, never alpha
        self.assertTrue(found["listed"] > found["usable"] > found["completed"] > 0)
        self.assertEqual(sum(found["refused"].values()), found["listed"] - found["ready"])
        self.assertNotIn("fortified_church", json.dumps(summary))
        for part, change in (("trial", dict(completed=False, refused="locked")), ("trial", dict(paid_in_full=False)),
                             ("place", dict(blocked=["age_not_reached"]))):
            broken = deepcopy(report)
            next(r for r in broken["seats"][3]["rows"] if r["target"] == "bloodlines"
                 and r["kind"] == "production_site")[part].update(change)
            with self.assertRaises(ValueError, msg=str(change)):
                context.summarize(broken)


class PairedArmorTests(ContextCase):
    def test_scalar_change_is_not_the_paired_class(self):
        """The rules field changes, and the damage does not. The report must show both."""
        cache, reference = world()
        for uid, armors in ((109, {"4": 1}), (141, {"3": 9, "4": 1})):
            cache["units"][str(uid)].update(armors=armors, armor_entries=[[int(k), v] for k, v in armors.items()])
        rules, lookup = self.convert(cache, reference)
        report = context.build(cache, rules, lookup, reference, ["1:1:-:2"])
        rows = [(r["status"], r["reasons"], r["fields"]) for r in
                self.find(1, "age_form", report, target="town_center", source=101)]
        self.assertIn(("effective", [], ["shield"]), rows)
        self.assertIn(("unmapped", ["armors_change_not_translated"], ["armors"]), rows)
        types = derive(Rules.from_dict(rules), "", ["feudal"])[0]
        target = types["town_center"]
        self.assertEqual((target.shield, dict(target.armors)), (9, {4: 1}))
        shooter = types["archer"]
        self.assertEqual(damage(shooter, target), 1)
        self.assertNotIn(3, dict(target.armors))


class TeamTests(ContextCase):
    def test_ally_opponent_and_provider(self):
        self.expect(2, "team_effect", "unmapped", "team_effect_not_translated", target="knight", provider=1)
        self.expect(2, "team_effect", "unmapped", "team_effect_not_translated", target="chemistry", provider=1)
        self.expect(1, "team_effect", "unmapped", "team_effect_not_translated", "effect_on_provider_unconfirmed",
                    target="knight", provider=1)
        for number in (5, 7):
            self.expect(number, "team_effect", "not_applicable", "provider_on_other_side", provider=1)

    def test_team_decides_not_the_seat(self):
        moved = self.run_on(["1:2:alpha:1", "2:1:beta:3", "5:2:gamma:3"])
        self.expect(2, "team_effect", "not_applicable", "provider_on_other_side", report=moved, provider=1)
        self.expect(5, "team_effect", "unmapped", "team_effect_not_translated", report=moved, target="knight",
                    provider=1)

    def test_own_bonus_does_not_reach_the_ally(self):
        self.expect(2, "civilization_bonus", "not_applicable", "belongs_to_other_civilization",
                    source=KNIGHT_BONUS, provider=1)
        self.expect(2, "civilization_bonus", "unknown", "bonus_not_reviewed", source=8001, provider=1)
        self.assertEqual(self.find(5, "civilization_bonus", provider=1), [])

    def test_two_against_one_keeps_each_seat(self):
        """The rows about a seat itself are the same with any allies and opponents."""
        def own(report):
            return [r for r in self.seat(2, report)["rows"] if r["provider"] == 2]
        self.assertEqual(own(self.report), own(self.run_on([SEATS[1]])))

    def test_cross_seat_rules_are_noticed(self):
        def shared(player, players):
            found = original(player, players)
            if len(found) > 1:
                found[2].types = dict(found[2].types, knight=found[2].types["villager"])
            return found
        original = context.Player.world
        with patch.object(context.Player, "world", shared), self.assertRaisesRegex(ValueError, "another seat"):
            self.run_on(SEATS)

    def test_unknown_civilization_never_passes(self):
        report = self.run_on(["1:1:alpha:2", "2:1:?:2", "3:2:atlantis:2", "4:2:beta:2"])
        self.expect(2, "seat", "unknown", "civilization_not_provided", report=report)
        self.expect(3, "seat", "unknown", "civilization_unknown", report=report)
        self.expect(1, "team_effect", "unknown", "provider_civilization_not_provided", report=report, provider=2)
        self.expect(1, "team_effect", "not_applicable", "provider_civilization_unknown", "provider_on_other_side",
                    report=report, provider=3)
        summary = context.summarize(self.run_on(["2:1:?:2"]))
        self.assertEqual((summary["totals"]["effective"], summary["open_items"], summary["all_settled"]),
                         (0, 1, False))


class InputTests(ContextCase):
    def test_seats(self):
        for text, message in (("1:1:alpha", "must be"), ("1:1:alpha:5", "invalid age"), ("0:1:alpha:1", "seat id"),
                              ("1:x:alpha:1", "invalid team"), ("1:1:alpha:2:forging,", "empty technology")):
            with self.assertRaisesRegex(ValueError, message):
                context.parse_seat(text)
        for seats, message in ((["1:1:alpha:2", "1:2:beta:2"], "duplicate seat"), ([], "at least one"),
                               (["1:1:alpha:2:forging,forging"], "duplicate technology"),
                               (["1:1:alpha:2:forging,tech67"], "duplicate technology"),
                               (["1:1:alpha:2:feudal"], "set the age"), (["1:1:alpha:2:nothing"], "unknown technology"),
                               (["1:1:?:2:nothing"], "unknown technology")):
            with self.assertRaisesRegex(ValueError, message):
                self.run_on(seats)

    def test_mixed_inputs(self):
        for change, message in ((lambda c, r, i: i.update(build=1), "mixed builds"),
                                (lambda c, r, i: c["units"]["4"].update(hp=1), "another source"),
                                (lambda c, r, i: r["civilizations"]["alpha"]["effects"].pop(), "other rules"),
                                (lambda c, r, i: i.pop("civilizations"), "differs from a fresh conversion|incomplete")):
            inputs = deepcopy((self.cache, self.rules, self.lookup))
            change(*inputs)
            with self.assertRaisesRegex(ValueError, message):
                context.build(*inputs, self.reference, SEATS)

    def test_effects_must_add_up_to_the_rules(self):
        with patch.object(context.Book, "prices", lambda *_: []), \
                self.assertRaisesRegex(ValueError, "cannot be split"):
            self.run_on(SEATS)


class SummaryTests(ContextCase):
    def test_counts_follow_from_rows(self):
        summary = context.summarize(self.report)
        rows = [r for s in self.report["seats"] for r in s["rows"]]
        self.assertEqual(summary["totals"], {s: sum(r["status"] == s for r in rows) for s in context.STATUSES})
        self.assertEqual(sum(summary["totals"].values()), len(rows))
        for kind, counts in summary["kinds"].items():
            for status, number in counts.items():
                self.assertEqual(number, sum((r["kind"], r["status"]) == (kind, status) for r in rows))
        for kind, counts in summary["reasons"].items():
            for reason, number in counts.items():
                self.assertEqual(number, sum(r["kind"] == kind and reason in r["reasons"] for r in rows))
        self.assertEqual(summary["open_items"], summary["totals"]["unmapped"] + summary["totals"]["unknown"])
        self.assertFalse(summary["all_settled"])
        self.assertEqual({r["status"] for r in rows}, set(context.STATUSES))

    def test_no_names_in_the_summary(self):
        text = json.dumps(context.summarize(self.report))
        for name in ("alpha", "beta", "gamma", "knight", "forging", "Alpha", str(data.ROOT)):
            self.assertNotIn(name, text)

    def test_deterministic_and_inputs_untouched(self):
        inputs = (self.cache, self.rules, self.lookup, self.reference)
        before = data.encode(inputs)
        cache = dict(self.cache, units=dict(reversed(self.cache["units"].items())),
                     techs=dict(reversed(self.cache["techs"].items())))
        again = context.build(cache, *inputs[1:], tuple(reversed(SEATS)))
        self.assertEqual(data.encode(again), data.encode(self.report))
        self.assertEqual(data.encode(inputs), before)
        self.assertEqual((again["calibrated"], again["native_trials"]), (False, 0))

    def test_malformed_rows(self):
        for change in (dict(status="verified"), dict(kind="aura"), dict(status="effective", reasons=[], fields=[]),
                       dict(status="unmapped", reasons=[]), dict(status="unknown", configured=True, reasons=["x"]),
                       dict(status="inactive", configured=False, reasons=["x"]), dict(active=None)):
            broken = deepcopy(self.report)
            next(r for r in broken["seats"][1]["rows"] if r["kind"] == "research_effect"
                 and r["status"] == "effective").update(change)
            with self.assertRaises(ValueError, msg=str(change)):
                context.summarize(broken)


class CommandTests(ContextCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.work = self.folder / "sim-data"
        for name, payload in (("rules.json", self.cache), ("reference.json", self.reference),
                              ("catalog/match.rules.json", self.rules), ("catalog/lookup.json", self.lookup)):
            path = self.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data.encode(payload))
        self.args = ["--source", str(self.work / "rules.json"), "--catalog", str(self.work / "catalog"),
                     "--reference", str(self.work / "reference.json"), *(a for s in SEATS for a in ("--seat", s))]
        for item in (patch.object(data, "WORK", self.work), patch.object(data, "checked")):
            item.start()
            self.addCleanup(item.stop)

    def files(self):
        return {str(p.relative_to(self.folder)): p.read_bytes() for p in self.folder.rglob("*") if p.is_file()}

    def run_cli(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            context.main([*self.args, *extra])
        return json.loads(out.getvalue())

    def refuse(self, message, *extra):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            context.main([*self.args, *extra])
        self.assertIn(message, err.getvalue())

    def test_read_only_unless_asked(self):
        before = self.files()
        self.assertEqual(self.run_cli(), json.loads(data.encode(context.summarize(self.report))))
        self.refuse("--check needs --output", "--check")
        self.refuse("output must be below", "--output", str(self.folder / "public"))
        self.refuse("duplicate seat", "--seat", SEATS[0])
        self.assertEqual(self.files(), before)

    def test_explicit_output(self):
        target = self.work / "contexts-v1"
        self.run_cli("--output", str(target))
        path = target / context.FILENAME
        self.assertEqual(path.read_bytes(), data.encode(self.report))
        self.run_cli("--output", str(target), "--check")
        path.write_bytes(b"{}\n")
        self.refuse("differs from fresh conversion", "--output", str(target))
        self.assertEqual(path.read_bytes(), b"{}\n")

    def test_output_cannot_leave_through_a_link(self):
        outside = self.folder / "public"
        outside.mkdir()
        (self.work / "link").symlink_to(outside, target_is_directory=True)
        self.refuse("output must be below", "--output", str(self.work / "link/deeper"))
        self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
