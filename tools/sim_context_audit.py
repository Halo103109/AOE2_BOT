"""Check which source effects really enter the rules of one seat in a stated match context.

A context is a list of seats, each with a team, civilization, starting age and researched
technologies. Seat rules come from the engine's own World and derive. An effect is "effective"
only if leaving it out and deriving again changes this seat's rules. Prints counts only.
Rows are written only with --output, inside the ignored build/sim-data/ tree. Nothing here
changes the conversion or the simulator, and nothing here was measured in the running game.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy, deepcopy
from dataclasses import fields as members, replace
import json
from math import isclose
from pathlib import Path
from types import SimpleNamespace

import sim
from sim import Rules
from sim.civilizations import Effect, derive, pairs
from sim.economy import unlocked
from sim.map import Grid
from sim.model import Order, Slot
from sim.rules import prerequisites, producers
from sim.world import World
from tools import sim_catalog as catalog
from tools import sim_catalog_effects as fx
from tools import sim_data as data
from tools import sim_input_scope as scope
from tools import sim_mechanism_audit as audit
from tools import sim_profile as base
from tools import sim_source
from tools.sim_catalog import require

SCHEMA, SUMMARY = "sim.context.audit.v1", "sim.context.summary.v1"
FILENAME = "contexts.json"
# effective: it changes this seat's rules. inactive: configured, but without effect in this seat.
# unmapped: the source has it, the configuration does not. unknown: not settled by the source.
STATUSES = ("effective", "inactive", "unmapped", "unknown", "not_applicable")
KINDS = ("seat", "availability", "production_site", "age_form", "research_effect", "research_conversion",
         "civilization_bonus", "technology_tree", "team_effect")
MECHANISM = dict(research_effect="research_effects", civilization_bonus="civilization_bonuses",
                 technology_tree="civilization_bonuses", team_effect="team_effects")
START = {"town_center", "villager"}  # the same assumption as catalog.reachable
FARMS = (12, 13, 14)
UNIT_OPS, PRICE_OPS = (0, 4, 5), (101, 103)
AGE_FIELDS = {"population_space": "housing"}
PITCH, SHORE = 8, 12  # trial map: one column per building, water below row 12


def parse_seat(text):
    """ID:TEAM:CIV:AGE[:TECH,TECH]. The first three parts follow tools.sim_input_scope."""
    parts = text.split(":")
    require(len(parts) in (4, 5), f"seat {text!r} must be ID:TEAM:CIV:AGE[:TECH,TECH]")
    seat = scope.parse_seat(":".join(parts[:3]))
    require(parts[3].strip() in ("1", "2", "3", "4"), f"invalid age in {text!r}")
    techs = [t.strip() for t in parts[4].split(",")] if len(parts) == 5 and parts[4].strip() else []
    require(all(techs), f"empty technology name in {text!r}")
    return dict(seat, age=int(parts[3]), techs=techs)


def changed(before, after):
    """Names of the values that differ between two derived definitions of one entry."""
    return [m.name for m in members(before) if getattr(before, m.name) != getattr(after, m.name)]


class Player:
    """One seat in the engine, plus counterfactual derivations of the same seat."""

    def __init__(self, book, seat, refused):
        self.book, self.seat, self.refused = book, seat, refused
        self.civ = "" if seat["civ"] == scope.GENERIC else seat["civ"]
        self.info = book.lookup["civilizations"].get(self.civ)
        self.cid = self.info and str(self.info["id"])
        self.state = self.world([self])[seat["seat"]]
        self.actual = self.profile(self.state)
        self.complete = self.buildable(self.state)
        self.memo = {}

    @staticmethod
    def profile(p):
        return p.types, p.definitions, p.rates, p.supplies, p.aliases, p.disabled

    def slot(self, **options):
        s = self.seat
        return Slot(s["seat"], s["team"], age=s["age"], techs=tuple(s["admitted"]), civ=self.civ, **options)

    def world(self, players):
        return World(Grid(["."]), [p.slot() for p in players], rules=self.book.rules).players

    def blocked(self, p, name, complete):
        """Independent reasons why this seat cannot use an entry now, checked against the engine."""
        item = p.types.get(name) or p.definitions[name]
        held = complete | set(p.techs)
        reasons = []
        if name in p.disabled:
            reasons.append("disabled_for_civilization")
        if name in p.aliases:
            reasons.append("replaced_by_other_entry")
        if item.age > p.age:
            reasons.append("age_not_reached")
        if not prerequisites(item, held, p.aliases):
            reasons.append("prerequisite_missing")
        units = {i: SimpleNamespace(owner=p.slot.id, builders_needed=0, kind=k) for i, k in enumerate(complete)}
        require(unlocked(SimpleNamespace(units=units), p, item) == (not reasons), "engine gate disagrees")
        sites = producers(item, p.aliases)
        if sites and not complete & set(sites):
            reasons.append("producer_unavailable")
        return reasons

    def buildable(self, p):
        """Everything this seat could own with its researched technologies, without any economy."""
        complete, before = set(START), None
        while before != len(complete):
            before = len(complete)
            complete |= {n for n in p.types if n not in complete and not self.blocked(p, n, complete)}
        return complete

    def researched(self, name):
        new_age = self.book.rules.techs[name].new_age
        return name in self.state.techs or 0 < new_age <= self.seat["age"]

    def waiting(self, name):
        """Why the engine would not start this research or unit now. Empty if it would, at some place."""
        done = ["already_researched"] if name in self.book.rules.techs and self.researched(name) else []
        return done + self.blocked(self.state, name, self.complete)

    def trial(self, name, site, stock=None):
        """Let a villager build this place in the engine, then use it once.

        Other required buildings stand finished from the start. The stock is exactly what both
        orders cost unless another one is given. Nothing is assumed: a refusal is the engine's own.
        """
        p = self.state
        unit = name in p.types
        item, place = p.types[name] if unit else p.definitions[name], p.types[site]
        named = {p.aliases.get(n, n) for i in (item, place) for n in (*i.requires, *i.requires_any, *i.bypass_any)}
        ready = ["town_center", *sorted((named & self.complete & p.types.keys()) - START - {site})]
        grid = Grid.plain(PITCH * (len(ready) + 1), 2 * SHORE, water_y=SHORE)
        price = [0 if site in START else n for n in place.cost]
        world = World(grid, [self.slot(stock=stock or tuple(map(sum, zip(price, item.cost))))], rules=self.book.rules,
                      hz=1, limit_s=place.seconds + item.seconds + 200, trace=False)
        uid, seat = next(iter(world.players.items()))

        def point(column, spec):
            half = spec.footprint % 2 / 2
            y = SHORE + spec.footprint / 2 if spec.medium == "water" else PITCH / 2 + half
            return PITCH * column + PITCH / 2 + half, y

        def attempt(actor, verb, seconds, finished, **order):
            before, start = tuple(seat.stock), world.tick
            reason = world.issue({uid: [Order(actor, verb, **order)]})[0][2]
            paid = tuple(a - b for a, b in zip(before, seat.stock))
            while not reason and not finished() and world.tick - start < seconds + 60:
                world.step()
            return dict(refused=reason, paid=paid, ticks=world.tick - start,
                        completed=not reason and bool(finished()))

        for column, kind in enumerate(ready):
            host = world.spawn(uid, kind, point(column, p.types[kind]))
            if kind == site:
                producer = host
        built = None
        if site not in START:
            x, y = point(len(ready), place)
            edge = SHORE - .5 if place.medium == "water" else y + place.footprint / 2 + .5
            worker = world.spawn(uid, "villager", (x, edge))
            built = attempt(worker, "build", place.seconds, lambda: world.constructed[uid, site], point=(x, y), item=site)
            if not built["completed"]:
                return dict(build=built, use=None)
            producer = next(u.id for u in world.units.values() if u.kind == site)
        made = p.aliases.get(name, name)
        used = attempt(producer, "train" if unit else "research", item.seconds,
                       lambda: world.produced[uid, made] if unit else name in seat.techs, item=name)
        return dict(build=built, use=used)

    def without(self, token, change):
        """Derive again with one effect left out. Return what differs from the actual rules."""
        if token not in self.memo:
            other = derive(change(copy(self.book.rules)), self.civ, self.state.techs)
            result = {}
            for old, new in zip(self.actual[:2], other[:2]):
                result.update({k: found for k in old if old[k] is not new[k] and (found := changed(old[k], new[k]))})
            for label, old, new in zip(("rates", "supplies"), self.actual[2:4], other[2:4]):
                result.update({f"{label}.{k}": [label] for k in old if old[k] != new[k]})
            old, new = self.actual[4], other[4]
            result.update({f"aliases.{k}": ["aliases"] for k in old.keys() | new.keys() if old.get(k) != new.get(k)})
            self.memo[token] = result
        return self.memo[token]


class Book:
    """The verified conversion, split again into the part that each source effect contributes."""

    def __init__(self, cache, rules, lookup, reference):
        audit.verify(cache, rules, lookup, reference)
        self.cache, self.doc, self.lookup = cache, rules, lookup
        self.rules = Rules.from_dict(rules)
        self.types, self.techs = lookup["types"], lookup["techs"]
        self.names = {row["id"]: key for key, row in self.types.items()}
        self.keys = {row["id"]: key for key, row in self.techs.items()}
        self.forms = {f.uid: f for f in audit.forms(cache, rules, lookup)}
        self.entries = {f.key: f for f in self.forms.values() if f.link == "own"}
        self.effects = audit.Effects(cache, rules, lookup, set(self.names))
        self.candidates = catalog.candidates(cache)
        self.civs = {str(row["id"]): key for key, row in lookup["civilizations"].items()}
        self.civ_techs = defaultdict(list)
        for key, tech in cache["techs"].items():
            if str(tech["civ_id"]) in self.civs and tech["producer_id"] == -1:
                self.civ_techs[str(tech["civ_id"])].append(int(key))
        shown = {e["id"] for c in cache["civs"].values() for e in c["entries"] if e["kind"] == "tech"}
        linked = {tid for link in lookup["linked_upgrades"].values() for tid in link["via"]}
        self.hidden = {int(k) for k, t in cache["techs"].items() if str(t["civ_id"]) not in self.civs
                       and int(k) not in shown | linked | self.keys.keys() and self.commands(int(k))}
        self.age_patches = catalog.age_forms(cache, self.names, rules["types"], deepcopy(self.types))
        self.recompose()

    def commands(self, tid):
        return [tuple(c) for c in fx.commands(self.cache, tid)]

    def tree(self, civ):
        effect = self.lookup["civilizations"][civ]["tech_tree_effect"]
        return [tuple(c) for c in self.cache["effects"].get(str(effect), ())]

    def team(self, civ):
        effect = self.lookup["civilizations"][civ]["team_effect"]
        return [tuple(c) for c in self.cache["effects"].get(str(effect), ())]

    def patches(self, tid, commands):
        cache = dict(self.cache, techs={str(tid): {"effect_id": 0}}, effects={"0": commands})
        return fx.translate(cache, self.names, self.doc["types"], tid)[0]

    def prices(self, commands):
        return fx.civ_research({"effects": {"0": commands}}, {"tree_effect_id": 0}, self.keys, self.doc["techs"])

    def bonus_effects(self, civ, drop=None, kept=()):
        """All direct effects of a civilization, in the converter's order. One source may be cut."""
        rows, cid = [], self.lookup["civilizations"][civ]["id"]
        for tid in sorted(fx.BASE_BONUSES):
            if base.get(self.cache["techs"], tid)["civ_id"] == cid and tid not in fx.WORK:
                rows += self.patches(tid, kept if drop == tid else self.commands(tid))
        return rows + self.prices(kept if drop == "tree" else self.tree(civ))

    def bonus_rates(self, civ, drop=None):
        rates, cid = {}, self.lookup["civilizations"][civ]["id"]
        for tid in sorted(fx.BASE_BONUSES & fx.WORK.keys()):
            if base.get(self.cache["techs"], tid)["civ_id"] == cid and tid != drop:
                for resource, factor in fx.worker_rate(self.cache, tid).items():
                    rates[resource] = fx.value(rates.get(resource, 1) * factor)
        return rates

    def age_effects(self, tid, forms=None, commands=None):
        patches = self.age_patches.get(catalog.AGE_TECHS[tid], []) if forms is None else forms
        return patches + self.patches(tid, self.commands(tid) if commands is None else commands)

    def recompose(self):
        """The split must rebuild the exact rules. Otherwise leaving out a part proves nothing."""
        def same(actual, expected):
            require(data.encode(actual) == data.encode(expected), "rules cannot be split by source effect")

        for civ, row in self.doc["civilizations"].items():
            same(row["effects"], self.bonus_effects(civ))
            same(row["rates"], self.bonus_rates(civ))
        for tid, key in self.keys.items():
            if tid in catalog.AGE_TECHS:
                same(self.doc["techs"][key]["effects"], self.age_effects(tid))
            elif not self.techs[key].get("conversion_only") and tid not in fx.WORK and tid not in FARMS:
                same(self.doc["techs"][key]["effects"], self.patches(tid, self.commands(tid)))

    # Each cut returns the engine rules with exactly one contribution left out.
    def cut_tech(self, key, **parts):
        def change(rules):
            rules.techs = dict(rules.techs, **{key: replace(rules.techs[key], **parts)})
            return rules
        return change

    def cut_civ(self, civ, **parts):
        def change(rules):
            rules.civilizations = dict(rules.civilizations, **{civ: replace(rules.civilizations[civ], **parts)})
            return rules
        return change

    @staticmethod
    def parsed(rows):
        return tuple(Effect.parse(row) for row in rows)

    def cut_commands(self, kind, tid, civ, indexes):
        commands = self.tree(civ) if kind == "technology_tree" else self.commands(tid)
        kept = [] if indexes is None else [c for i, c in enumerate(commands) if i not in indexes]
        if kind == "research_effect":
            rows = (self.age_effects(tid, commands=kept) if tid in catalog.AGE_TECHS else self.patches(tid, kept))
            return self.cut_tech(self.keys[tid], effects=self.parsed(rows))
        rows = self.bonus_effects(civ, "tree" if kind == "technology_tree" else tid, kept)
        return self.cut_civ(civ, effects=self.parsed(rows))

    def cut_age(self, age, key, field):
        rows = []
        for row in deepcopy(self.age_patches[age]):
            if key in row["targets"]:
                rows.append(dict(row, targets=[key], add={k: v for k, v in row["add"].items() if k != field}))
                row["targets"].remove(key)
            rows.append(row)
        tid = next(t for t, a in catalog.AGE_TECHS.items() if a == age)
        rows = [row for row in rows if row["targets"] and row["add"]]
        return self.cut_tech(self.keys[tid], effects=self.parsed(self.age_effects(tid, rows)))

    def plain_ages(self, age):
        """Buildings at one age with the age patches alone, without other effects of the age research."""
        rules, order = copy(self.rules), []
        for tid, new_age in sorted(catalog.AGE_TECHS.items()):
            if new_age <= age:
                rules = self.cut_tech(self.keys[tid], effects=self.parsed(self.age_effects(tid, commands=[])))(rules)
                order.append(self.keys[tid])
        return derive(rules, "", order)[0]


class Rows:
    """All rows of one derived seat."""

    def __init__(self, book, player, others, ages):
        self.book, self.player, self.others, self.ages = book, player, others, ages
        self.rows = []

    def add(self, kind, status, *reasons, source=None, provider=None, commands=(), target=None, forms=(),
            fields=(), active=True, configured=False, **evidence):
        self.rows.append(dict(kind=kind, status=status, reasons=sorted(set(reasons)), source=source,
                              provider=provider or self.player.seat["seat"], commands=sorted(commands),
                              target=target, forms=sorted(forms), fields=sorted(set(fields)),
                              active=active, configured=configured, **evidence))

    def settle(self, kind, active, why, token, cut, targets, whole=None, **row):
        """A configured effect. Only a difference in the engine's own result makes it effective.

        whole leaves out every command of the same source, so that commands which cancel each
        other do not count as a change.
        """
        if not active:
            return self.add(kind, "inactive", *why, active=False, configured=True, **row)
        p = self.player
        found = p.without(token, cut)
        hit = [t for t in targets if t in found]
        if not hit:
            return self.add(kind, "inactive", "no_change_in_seat_rules", configured=True, **row)
        name = {t: t.split(".", 1)[-1] for t in hit}
        dead = {t: [reason for off, reason in ((p.state.disabled, "target_disabled"),
                                               (() if "." in t else p.state.aliases, "target_replaced"))
                    if name[t] in off] for t in hit}
        if all(dead.values()):
            return self.add(kind, "inactive", *(r for v in dead.values() for r in v), configured=True, **row)
        total = p.without(*whole) if whole else found
        fields = [f for t in hit if not dead[t] for f in found[t] if f in total.get(t, ())]
        if not fields:
            return self.add(kind, "inactive", "cancelled_within_source", configured=True, **row)
        return self.add(kind, "effective", configured=True, fields=fields, **row)

    def listed(self, uid):
        return self.player.info is None or catalog.FORM_IDS.get(uid, uid) in self.player.info["visible_units"]

    # -- entries -------------------------------------------------------------------------------
    def availability(self):
        book, p = self.book, self.player
        info, state = p.info, p.state
        for key in sorted(book.rules.types.keys() | book.rules.techs.keys()):
            unit = key in book.rules.types
            uid = (book.types if unit else book.techs)[key]["id"]
            listed = self.listed(uid) if unit else info is None or uid in info["visible_techs"]
            row = dict(target=key, forms=[uid] if unit else [], source=None if unit else uid, configured=True)
            if key in START:
                self.add("availability", "effective", "assumed_at_start", **row)
                continue
            if not unit and p.researched(key):
                self.add("availability", "effective", "researched", **row)
                continue
            reasons = p.blocked(state, key, p.complete)
            if not reasons:
                item = state.types[key] if unit else state.definitions[key]
                extra = [] if listed else ["not_listed_in_civilization_tree"]
                if item.producer and item.producer not in p.complete:
                    extra.append("other_producer_only")
                self.add("availability", "effective", *extra, **row)
            elif "disabled_for_civilization" in reasons and not listed:
                self.add("availability", "not_applicable", "not_in_civilization_tree", *reasons, **row)
            else:
                if info and key in info["pruned_unreachable"]:
                    reasons.append("pruned_unreachable")
                self.add("availability", "inactive", *reasons, **row)
        if info is None:
            return
        for uid in info["visible_units"]:
            form = book.forms.get(uid)
            if form is None:
                self.add("availability", "unknown", "target_not_in_source", forms=[uid])
            elif form.key is None:
                self.add("availability", "unmapped", "type_not_converted",
                         book.lookup["excluded_units"].get(str(uid), "not_a_catalog_candidate"), forms=[uid])
        for tid in info["visible_techs"]:
            if tid not in book.keys:
                self.add("availability", "unmapped", "research_not_in_rules", source=tid)

    def sites(self):
        """Other places of research and training, as this civilization really has them."""
        book, p = self.book, self.player
        if p.info is None:
            return
        for note in book.lookup["alternate_producers"]:
            if p.info["id"] in note["civs"]:
                record = book.cache["techs"][str(note["tech"])]
                self.site(book.keys[note["tech"]], note["site"], record["time_s"], record["research_locations"],
                          note["reason"], source=note["tech"], forms=[note["site"]])
        for key, form in book.entries.items():
            places = form.source["train_locations"]
            if form.source["kind"] == "building" or len(places) < 2 or not self.listed(form.uid):
                continue
            # The rules keep the first place only. Another one counts if this seat's replacement leads there.
            bound = [uid for uid, _ in places[1:] if self.resolved(key, uid)[1]]
            for uid in bound:
                self.site(key, uid, form.source["time_s"], places, "first_producer_only", forms=[form.uid])
            if len(bound) < len(places) - 1:
                self.add("production_site", "unmapped", "first_producer_only", target=key, forms=[form.uid])

    def resolved(self, key, uid):
        """The building that stands for a source place in this seat, and whether the engine uses it."""
        state, name = self.player.state, self.book.names.get(uid)
        item = state.types.get(key) or state.definitions[key]
        actual = state.aliases.get(name, name)
        return actual, actual in producers(item, state.aliases)

    def site(self, key, uid, seconds, times, reason, **row):
        """One source place. Usable place, order possible now and engine trial are three separate facts."""
        book, p = self.book, self.player
        row["target"] = key
        actual, bound = self.resolved(key, uid)
        if not bound:
            return self.add("production_site", "unmapped", reason or "producer_unavailable", **row)
        actual_id, times = book.types[actual]["id"], dict(times)
        if {times.get(i, seconds) for i in (uid, actual_id)} != {seconds}:
            self.add("production_site", "unmapped", "location_specific_duration", fields=["seconds"], **row)
        closed = [] if actual in START else p.blocked(p.state, actual, p.complete)
        waiting, trial = p.waiting(key), p.trial(key, actual)
        built, used = trial["build"], trial["use"]
        require((built is None or built["completed"]) == (not closed), f"engine trial disagrees on place {uid}")
        require(closed or (not used["refused"]) == (not waiting), f"engine trial disagrees on use of place {uid}")
        spec = p.state.types.get(key) or p.state.definitions[key]
        price = p.state.types[actual].cost
        row.update(place=dict(source=uid, source_key=book.names[uid], actual=actual_id, actual_key=actual,
                              blocked=closed, inherited_time=actual_id not in times),
                   waiting=waiting,
                   trial=dict(built=None if built is None else built["completed"],
                              refused=(used or built)["refused"], completed=bool(used and used["completed"]),
                              paid_in_full=bool(used and used["paid"] == spec.cost
                                                and (built is None or built["paid"] == price))))
        if key in p.state.disabled:
            self.add("production_site", "inactive", "target_disabled", configured=True, **row)
        elif closed:
            self.add("production_site", "inactive", "producer_unavailable", configured=True, **row)
        else:
            self.add("production_site", "effective", *(["reached_through_replacement"] if reason else []),
                     fields=["producers"], configured=True, **row)

    def age_forms(self):
        book, p = self.book, self.player
        for key, detail in sorted(book.types.items()):
            if not detail.get("age_forms"):
                continue
            off = ["target_disabled"] if key in p.state.disabled else []
            for age, entry, prior, fresh in audit.age_steps(book.cache["units"], detail["id"]):
                active = age <= p.seat["age"]
                why = [] if active else ["age_not_reached"]
                row = dict(source=next(t for t, a in catalog.AGE_TECHS.items() if a == age), target=key,
                           forms=[fresh["id"]])
                gaps = audit.age_gaps(entry, fresh)
                if fresh["id"] != prior["id"]:
                    for name, reason in gaps.items():
                        self.add("age_form", "unmapped", reason, *why, *off, active=active,
                                 **dict(row, fields=[AGE_FIELDS.get(name, name)]))
                patch = next((r["add"] for r in book.age_patches.get(age, ()) if key in r["targets"]), {})
                for field in patch:
                    if field == "attack" and "primary_attack_class" in gaps:
                        self.add("age_form", "unmapped", "applied_to_another_attack_class", *why, *off,
                                 active=active, **dict(row, fields=[field]))
                    elif not self.agrees(age, key, fresh["id"], field):
                        self.add("age_form", "unmapped", "value_differs_from_source_form", *why, *off,
                                 active=active, **dict(row, fields=[field]))
                    else:
                        self.settle("age_form", active, why, ("age", age, key, field),
                                    book.cut_age(age, key, field) if active else None, [key], **row)

    def agrees(self, age, key, form, field):
        """Compare the engine's building with the source form itself, not with the patch."""
        spec = base.spec(self.book.cache["units"], self.book.types[key]["id"], age=age,
                         template={"group": "building"})
        require(spec[1]["form_id"] == form, "age form changed while auditing")
        if age not in self.ages:
            self.ages[age] = self.book.plain_ages(age)
        built = self.ages[age][key]
        # An attack counts for its damage class. The scalar alone cannot show where it went.
        if field == "attack" and spec[0]["attacks"] and built.attacks:
            main = "3" if spec[0]["pierce"] else "4"
            return isclose(dict(built.attacks).get(int(main), 0), spec[0]["attacks"][main], abs_tol=1e-5)
        return isclose(getattr(built, field), spec[0][field], abs_tol=1e-5)

    # -- effects -------------------------------------------------------------------------------
    def targets(self, uid, group):
        """The rules entries and unconverted forms that one unit command points to."""
        book = self.book
        if uid >= 0:
            return [(uid, book.forms.get(uid))]
        return [(f.uid, f) for f in book.forms.values() if f.source.get("class_id") == group
                and (f.link == "own" or f.key is None and f.uid in book.candidates and self.listed(f.uid))]

    def command_rows(self, kind, tid, commands, *, civ="", active=True, why=(), unreviewed=None,
                     provider=None, skip=()):
        """Commands on one entry that differ only in the form they name are one effect, not two."""
        book, groups = self.book, defaultdict(lambda: (set(), set()))
        for index, command in enumerate(commands):
            op, uid, group, attr, value = command
            if index in skip:
                continue
            if op in UNIT_OPS and (uid >= 0 or group >= 0):
                for form_id, form in self.targets(uid, group):
                    key = form.key if form and form.key else form_id
                    merged = groups["unit", key, (op, uid if uid < 0 else 0, group, attr, value)]
                    merged[0].add(index)
                    merged[1].add(form_id)
            elif op in PRICE_OPS:
                groups["tech", uid, command][0].add(index)
            elif op == 102:
                groups["tree", None, command][0].add(index)
            elif op != 3 or kind != "research_effect":
                groups["other", None, command][0].add(index)
        for (scope_name, target, command), (indexes, forms) in groups.items():
            row = dict(source=tid, provider=provider, commands=indexes)
            if unreviewed:
                name = target if isinstance(target, str) else book.keys.get(target) if scope_name == "tech" else None
                self.add(kind, "unknown", unreviewed, *why, target=name, forms=forms, active=active, **row)
            elif scope_name == "tree":
                self.add(kind, "unknown", "availability_follows_tree_entries", *why, active=active, **row)
            elif scope_name == "other":
                self.add(kind, "unknown", "indirect_effect_not_assessed", *why, active=active, **row)
            elif scope_name == "tech":
                self.price(kind, target, command, civ, active, why, row)
            else:
                self.direct(kind, tid, target, command, forms, civ, active, why, row)

    def price(self, kind, target, command, civ, active, why, row):
        book, key = self.book, self.book.keys.get(target)
        row["target"] = key
        if kind == "team_effect":
            self.add(kind, "unmapped", "team_effect_not_translated", *why, active=active, **row)
        elif str(target) not in book.cache["techs"]:
            self.add(kind, "unknown", "target_not_in_source", *why, active=active, **row)
        elif key is None:
            self.add(kind, "unmapped", "research_not_in_rules", *why, active=active, **row)
        elif kind != "technology_tree" or not book.prices([command]):
            self.add(kind, "unmapped", "unsupported_effect", *why, active=active, **row)
        else:
            self.settle(kind, active, why, *self.cuts(kind, None, civ, row["commands"]), [key],
                        whole=self.cuts(kind, None, civ), **row)

    def direct(self, kind, tid, target, command, forms, civ, active, why, row):
        book = self.book
        row["forms"] = forms
        if isinstance(target, int):
            if target not in book.forms:
                status, reason = "unknown", "target_not_in_source"
            elif target not in book.candidates:
                status, reason = "unknown", "target_not_indexed"
            elif not self.listed(target):
                status, reason = "not_applicable", "target_not_in_civilization"
            else:
                status, reason = "unmapped", "type_not_converted"
            return self.add(kind, status, reason, *why, active=active, **row)
        row["target"], form = target, book.entries[target]
        own = book.types[target]["id"]
        op, uid, *rest = command
        full = (op, uid if uid < 0 else own, *rest)
        reason = book.effects.refusal(form, MECHANISM[kind], tid, full)
        if reason is None and own not in forms and form.uid not in forms:
            reason = "command_for_other_form_only"
        if reason:
            return self.add(kind, "unmapped", reason, *why, active=active, **row)
        hits = {t for patch in book.effects.replay(form, tid, full) for t in patch["targets"]}
        if not active:
            return self.settle(kind, False, why, None, None, (), **row)
        return self.settle(kind, True, why, *self.cuts(kind, tid, civ, row["commands"]), sorted(hits),
                           whole=self.cuts(kind, tid, civ), **row)

    def cuts(self, kind, tid, civ, indexes=None):
        """A memo key and the rules without these commands, or without all commands of the source."""
        token = (kind, tid, "all" if indexes is None else tuple(sorted(indexes)))
        return token, lambda rules: self.book.cut_commands(kind, tid, civ, indexes)(rules)

    def economy(self, kind, tid, commands, active, why, civ=""):
        """Both worker forms carry one shared factor. Return the commands this settles."""
        book = self.book
        if tid in fx.WORK:
            used = {i for i, c in enumerate(commands) if (c[0], c[2], c[3]) == (5, -1, 13)}
            target = "rates." + fx.WORK[tid]
            if kind == "civilization_bonus":
                cut = book.cut_civ(civ, rates=pairs(book.bonus_rates(civ, tid), data.RESOURCES))
            else:
                cut = book.cut_tech(book.keys[tid], rates=())
        elif tid in FARMS and tid in book.keys:
            used = {i for i, c in enumerate(commands) if c[:3] == (1, 36, 1)}
            target, cut = "supplies.farm", book.cut_tech(book.keys[tid], supplies=())
        else:
            return ()
        self.settle(kind, active, why, (kind, tid, "economy"), cut, [target], source=tid, commands=used,
                    target=target)
        return used

    def research(self):
        book, p = self.book, self.player
        requested = {t for t in p.seat["source_only"]}
        for tid in sorted(book.keys.keys() | requested):
            key, commands = book.keys.get(tid), book.commands(tid)
            active = key is not None and p.researched(key)
            why = []
            if not active:
                off = "disabled_for_civilization" if key in p.state.disabled else "not_researched"
                why = p.refused.get(key) or [off if key else "research_not_in_rules"]
            if key is None:
                hidden = book.cache["techs"][str(tid)]["producer_id"] == -1
                self.command_rows("research_effect", tid, commands, active=False, why=why,
                                  unreviewed="hidden_technology_not_reviewed" if hidden else None)
                self.conversions(tid, None, active, why)
                continue
            used = self.economy("research_effect", tid, commands, active, why)
            self.command_rows("research_effect", tid, commands, active=active, why=why, skip=used)
            self.conversions(tid, key, active, why)
        # Technologies that no tree shows may still act on this seat. Name them instead of skipping them.
        for tid in book.hidden - requested:
            self.add("research_effect", "unknown", "hidden_technology_not_reviewed", source=tid,
                     commands=range(len(book.commands(tid))), active=False)

    def conversions(self, tid, key, active, why):
        book, done, chain = self.book, set(), {tid}
        for uid, link in sorted(book.lookup["linked_upgrades"].items(), key=lambda row: int(row[0])):
            if link["tech"] != tid:
                continue
            chain.update(link["via"])
            for source in link["sources"]:
                old, new = book.names[source], book.names[int(uid)]
                done.add((source, int(uid)))
                rest = tuple(pair for pair in book.rules.techs[key].upgrades if pair != (old, new))
                row = dict(source=tid, target=new, forms=[source, int(uid)])
                if active and new in self.player.state.disabled:
                    self.add("research_conversion", "inactive", "target_disabled", configured=True, **row)
                    continue
                self.settle("research_conversion", active, why, ("convert", tid, old, new),
                            book.cut_tech(key, convert=(), conversions=rest), [f"aliases.{old}"], **row)
        for link in sorted(chain):
            if link != tid:
                self.command_rows("research_effect", link, book.commands(link), active=active, why=why,
                                  unreviewed="hidden_technology_not_reviewed")
            for index, (op, old, new, *_) in enumerate(book.commands(link)):
                if op == 3 and (old, new) not in done:
                    known = [u for u in (old, new) if u in book.forms]
                    self.add("research_conversion", "unmapped" if len(known) == 2 else "unknown",
                             "conversion_not_in_rules", *why, source=link, commands=[index], forms=[old, new],
                             active=active)

    def bonuses(self):
        book, p = self.book, self.player
        if p.info is None:
            return
        for tid in sorted(book.civ_techs[p.cid]):
            commands = book.commands(tid)
            if tid not in fx.BASE_BONUSES:
                self.command_rows("civilization_bonus", tid, commands, unreviewed="bonus_not_reviewed")
                continue
            used = self.economy("civilization_bonus", tid, commands, True, (), p.civ)
            self.command_rows("civilization_bonus", tid, commands, civ=p.civ, skip=used)
        self.command_rows("technology_tree", None, book.tree(p.civ), civ=p.civ)

    def shared(self):
        """Team effects go to one side only. The engine derives each seat without the others."""
        book, me = self.book, self.player.seat
        for seat, status in [(me, "known" if self.player.info else "generic"), *self.others]:
            same, own = seat["side"] == me["side"], seat is me
            if status == "generic":
                continue
            if status != "known":
                self.add("team_effect", "unknown" if same else "not_applicable",
                         f"provider_civilization_{status}", *([] if same else ["provider_on_other_side"]),
                         provider=seat["seat"], active=same)
                continue
            commands = book.team(seat["civ"])
            if not same:
                if commands:
                    self.add("team_effect", "not_applicable", "provider_on_other_side", provider=seat["seat"],
                             commands=range(len(commands)), active=False)
                continue
            self.command_rows("team_effect", None, commands, provider=seat["seat"],
                              why=["effect_on_provider_unconfirmed"] if own else [])
            if own or seat["civ"] == me["civ"]:
                continue
            for tid in sorted(book.civ_techs[str(book.lookup["civilizations"][seat["civ"]]["id"])]):
                known, commands = tid in fx.BASE_BONUSES, book.commands(tid)
                if commands:
                    self.add("civilization_bonus", "not_applicable" if known else "unknown",
                             "belongs_to_other_civilization" if known else "bonus_not_reviewed",
                             source=tid, provider=seat["seat"], commands=range(len(commands)), active=False)

    def collect(self):
        self.availability()
        self.sites()
        self.age_forms()
        self.research()
        self.bonuses()
        self.shared()
        return sorted(self.rows, key=data.encode)


def resolve(book, seat):
    """Accept rules names and the lookup's techNNN names. Refuse two names for one technology."""
    names, source_only = [], []
    for text in seat["techs"]:
        key = text if text in book.rules.techs else book.lookup["tech_keys"].get(text)
        if key is not None:
            require(not book.rules.techs[key].new_age, f"set the age of seat {seat['seat']} instead of {text!r}")
            names.append(key)
        else:
            require(text.startswith("tech") and text[4:] in book.cache["techs"], f"unknown technology {text!r}")
            source_only.append(int(text[4:]))
    require(len(set(names)) == len(names) and len(set(source_only)) == len(source_only),
            f"duplicate technology in seat {seat['seat']}")
    return names, source_only


def admit(book, seat):
    """Research in the given order. One that this seat cannot reach is left out and reported."""
    names, source_only = resolve(book, seat)
    refused = {}
    seat = dict(seat, admitted=[], source_only=source_only)
    for name in names:
        player = Player(book, seat, {})
        if reasons := player.blocked(player.state, name, player.complete):
            refused[name] = reasons
        else:
            seat["admitted"] = [*seat["admitted"], name]
    return Player(book, seat, refused)


def build(cache, rules, lookup, reference, seats):
    """Return the local context document for one stated match setup."""
    try:
        book = Book(cache, rules, lookup, reference)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"incomplete conversion input: {type(exc).__name__}") from exc
    seats = [parse_seat(s) if isinstance(s, str) else dict(s) for s in seats]
    require(seats, "name at least one seat")
    ids = [s["seat"] for s in seats]
    require(len(ids) == len(set(ids)), "duplicate seat id")
    seats.sort(key=lambda s: s["seat"])
    status = [scope.classify(s, {}, {"civilizations": rules["civilizations"]}) for s in seats]
    players, report, ages = {}, [], {}
    try:
        for seat, known in zip(seats, status):
            if known in ("known", "generic"):
                players[seat["seat"]] = admit(book, seat)
            else:
                resolve(book, seat)
        if players:
            # The same seats together in one match. A cross-seat effect would show up here.
            first = next(iter(players.values()))
            for uid, state in first.world(players.values()).items():
                require(Player.profile(state) == players[uid].actual, "seat rules depend on another seat")
        for seat, known in zip(seats, status):
            player = players.get(seat["seat"])
            row = {k: seat[k] for k in ("seat", "team", "side", "civ", "age")} | dict(civ_status=known)
            if player is None:
                row.update(researched=[], refused={}, rows=[dict(
                    kind="seat", status="unknown", reasons=[f"civilization_{known}"], source=None,
                    provider=seat["seat"], commands=[], target=None, forms=[], fields=[], active=True,
                    configured=False)])
            else:
                others = [(s, k) for s, k in zip(seats, status) if s is not seat]
                row.update(researched=list(player.state.techs), refused=player.refused,
                           rows=Rows(book, player, others, ages).collect())
            report.append(row)
    except (KeyError, TypeError, AttributeError, IndexError, audit.Absent, audit.Empty) as exc:
        raise ValueError(f"invalid source structure: {type(exc).__name__}") from exc
    result = dict(schema=SCHEMA, build=cache["build"], calibrated=False, native_trials=0,
                  source_sha256=base.checksum(cache), rules_sha256=base.checksum(rules),
                  index_sha256=base.checksum(lookup), reference_sha256=lookup["reference_sha256"],
                  rules_fingerprint=book.rules.fingerprint,
                  engine=sim_source.inventory(Path(sim.__file__).resolve().parents[1]), seats=report)
    return json.loads(data.encode(result))


def summarize(report):
    """Counts recomputed from the rows alone. No civilization, unit or technology names."""
    require(report.get("schema") == SCHEMA and report["calibrated"] is False, "unexpected audit format")
    kinds, active, reasons = (defaultdict(Counter) for _ in range(3))
    total, civs, refusals = Counter(), Counter(), Counter()
    places = Counter(listed=0, usable=0, replaced=0, ready=0, completed=0)
    for seat in report["seats"]:
        civs[seat["civ_status"]] += 1
        derived = seat["civ_status"] in ("known", "generic")
        require(seat["rows"] and derived == all(r["kind"] != "seat" for r in seat["rows"]), "malformed seat")
        for row in seat["rows"]:
            status, kind = row["status"], row["kind"]
            require(kind in KINDS and status in STATUSES and type(row["active"]) is bool, "malformed context row")
            require(row["reasons"] or status == "effective", "unexplained status")
            require(status not in ("effective", "inactive") or row["configured"], "status without configuration")
            require(status not in ("unmapped", "unknown") or not row["configured"], "configured gap")
            require(status != "effective" or row["active"] and (row["fields"] or kind == "availability"),
                    "effective without an observed change")
            if kind == "production_site" and row["configured"]:
                place, trial = row["place"], row["trial"]
                usable, ready = not place["blocked"], not place["blocked"] and not row["waiting"]
                require(status != "effective" or usable, "effective without a usable place")
                require(ready == (not trial["refused"]) and (ready or not trial["completed"]), "malformed trial")
                require(not trial["completed"] or trial["paid_in_full"], "completed without payment")
                places.update(listed=1, usable=usable, replaced=place["source"] != place["actual"], ready=ready,
                              completed=trial["completed"])
                refusals.update([trial["refused"]] * (not ready))
            total[status] += 1
            kinds[kind][status] += 1
            reasons[kind].update(row["reasons"])
            if row["active"]:
                active[kind][status] += 1
    open_items = total["unmapped"] + total["unknown"]
    return dict(schema=SUMMARY, build=report["build"], calibrated=False, native_trials=0,
                audit_sha256=base.checksum(report),
                **{k: report[k] for k in ("source_sha256", "rules_sha256", "index_sha256", "reference_sha256",
                                          "rules_fingerprint", "engine")},
                seats=len(report["seats"]), sides=len({s["side"] for s in report["seats"]}),
                civilizations=dict(civs), totals={s: total[s] for s in STATUSES},
                open_items=open_items, all_settled=not open_items,
                production_places=dict(places, refused=dict(refusals)),
                kinds={k: dict(c) for k, c in kinds.items()}, active_sources={k: dict(c) for k, c in active.items()},
                reasons={k: dict(c) for k, c in reasons.items()})


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seat", action="append", required=True,
                     help="ID:TEAM:CIV:AGE[:TECH,TECH], repeat per seat. TEAM - is solo, CIV - has no civilization")
    cli.add_argument("--source", type=Path, default=data.LOCAL_RULES, help="verified local cache")
    cli.add_argument("--catalog", type=Path, default=catalog.DEFAULT, help="folder of tools.sim_catalog")
    cli.add_argument("--reference", type=Path, default=base.REFERENCE)
    cli.add_argument("--output", type=Path, help="write per-seat rows below build/sim-data/")
    cli.add_argument("--check", action="store_true", help="compare --output without writing")
    args = cli.parse_args(argv)
    try:
        require(args.output or not args.check, "--check needs --output")
        folder = catalog.destination(args.output) if args.output else None
        cache = audit.read(args.source)
        data.checked(cache, data.load(data.PIN), data.load(data.BASELINE))
        report = build(cache, audit.read(args.catalog / "match.rules.json"),
                       audit.read(args.catalog / "lookup.json"), audit.read(args.reference), args.seat)
        summary = summarize(report)
        if folder:
            if not args.check:
                folder.mkdir(parents=True, exist_ok=True)
            catalog.check_or_create(folder / FILENAME, data.encode(report), args.check)
    except (KeyError, ValueError, OSError, TypeError, AttributeError) as exc:
        cli.error(str(exc))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
