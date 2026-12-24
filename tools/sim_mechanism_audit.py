"""Report, per unit form, which mechanisms the local conversion carries and which it does not.

Read-only: reproduces the existing conversion, then classifies it from source fields and
the converted configuration. Prints counts only. Per-form rows are written only with
--output, inside the ignored build/sim-data/ tree. "mapped" means that the configuration
agrees with the source. It never means that the running game was measured.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from sim.systems import SYSTEMS
from tools import sim_catalog as catalog
from tools import sim_catalog_effects as fx
from tools import sim_combat_profile as combat
from tools import sim_data as data
from tools import sim_profile as base
from tools.sim_catalog import require

SCHEMA, SUMMARY = "sim.mechanism.audit.v1", "sim.mechanism.summary.v1"
FILENAME = "mechanisms.json"
STATUSES = ("mapped", "approximate", "missing_value", "unmapped", "disabled", "not_applicable", "unknown")
GAPS = {"approximate", "missing_value", "unmapped", "disabled"}  # unknown is counted separately
# own: the exact form behind a rules entry. alias: another form resolved to that entry.
# excluded: a catalog candidate left out. unindexed: present in the cache only.
LINKS = ("own", "alias", "excluded", "unindexed")
SPECIAL = {"healing, conversion or relic interaction", "packing or alternate attack mode",
           "projectile hitting multiple targets", "armor bypass or armor modification",
           "self-destruct", "construction head or stacked object", "rectangular footprint"}
# Every conversion note belongs to exactly one mechanism. An unlisted note is refused, not dropped.
NOTES = {
    "no_animation_delay_assumed_zero": "attack_delay",
    "secondary_projectile_speed": "projectile_flight",
    "secondary_projectile_proxy": "projectile_flight",
    "tracking_mode_3_not_applied": "projectile_technology",
    "splash_omitted": "area_damage",
    "uncalibrated_blast_filter_falloff_and_friendly_fire": "area_damage",
    "one_cannonball_assumed": "multi_projectile",
    "primary_rock_only_no_satellites": "multi_projectile",
    "fire_stream_as_one_aimed_projectile": "continuous_fire",
    "continuous_stream_as_one_aimed_projectile": "continuous_fire",
    "garrison_shot_count_proxy": "garrison_fire",
    "fortified_church_crew_proxy": "garrison_fire",
    "base_capacity_only": "garrison_capacity",
    "mobile_garrison_omitted": "garrison_capacity",
    "production_garrison_omitted": "garrison_capacity",
    "uncalibrated_pierce_extension_and_damage": "special_form",
    "stationary_dropoff_only": "special_form",
    "building_only_no_victory_rule": "special_form",
    "first_producer_only": "production_sites",
}
# Extracted, but never consumed by the conversion. No meaning is inferred from them here.
UNREAD = ("blast_level", "built_tech_id", "clearance", "frame_delay", "garrison_firepower",
          "terrain_restriction")
# Source fields that the age patch of a building ignores.
AGE_FIXED = ("reload_s", "attack_delay_s", "min_range", "accuracy", "projectile_id", "projectile_speed",
             "secondary_projectile_id", "secondary_projectile_speed", "projectiles", "max_projectiles",
             "blast_radius", "garrison")
PROJECTILE_TECHS = {93: 19, 437: 11}  # commands reported by projectile_technology instead


class Absent(Exception):
    """The source record does not have the field at all."""


def state(status, *reasons, layer=None):
    return dict(status=status, reasons=sorted(set(reasons)), layer=layer)


class Form:
    """One source record next to whatever the conversion made of it."""

    def __init__(self, source, link, key=None, detail=None, spec=None, notes=(), systems=None):
        self.source, self.link, self.key = source, link, key
        self.detail, self.spec = detail, spec
        self.uid = source["id"]
        self.notes = set(notes)
        self.screen = list(base.exclusions(source))
        systems = systems or {}
        self.shot = systems.get("projectiles", {}).get("weapons", {}).get(key)
        self.area = systems.get("battlefield", {}).get("weapons", {}).get(key)

    def get(self, name):
        if name not in self.source:
            raise Absent(name)
        return self.source[name]

    def noted(self, mechanism):
        return [n for n in self.notes if NOTES[n] == mechanism]

    def unarmed(self):
        attacks = self.get("attacks")
        if not attacks:
            return state("not_applicable", "no_attack")
        if max(attacks.values()) <= 0:
            return state("not_applicable", "no_positive_attack")
        return None

    def ballistic(self):
        return (self.get("projectile_id") >= 0 or self.get("secondary_projectile_id") >= 0
                or bool(self.spec and self.spec.get("projectile", 0) > 0))

    def unlaunched(self):
        return self.unarmed() or (None if self.ballistic() else state("not_applicable", "no_projectile"))

    def absent(self, *reasons):
        return state("unmapped", "type_not_converted", *reasons)

    def differs(self, *reasons):
        """Only another form may differ from the entry. The entry's own form never can."""
        require(self.link == "alias", "converted configuration contradicts its source form")
        return state("approximate", "differs_from_canonical_form", *reasons, layer="rules")

    def exact(self, field, value, *reasons):
        if value is None:
            return state("missing_value", "source_value_missing", *reasons)
        if self.spec is None:
            return self.absent(*reasons)
        if self.spec.get(field) != fx.value(value):
            return self.differs(*reasons)
        return state("mapped", *reasons, layer="rules")


def attack_delay(f):
    if skip := f.unarmed():
        return skip
    delay = f.get("attack_delay_s")
    if delay is None and f.spec is not None:
        return f.exact("windup", None, "no_animation_delay_assumed_zero")
    return f.exact("windup", delay, *(["explicit_zero"] if delay == 0 else []))


def reload(f):
    return f.unarmed() or f.exact("reload", f.get("reload_s"))


def accuracy(f):
    if skip := f.unlaunched():
        return skip
    percent = f.get("accuracy")
    if (f.spec is not None and percent is not None and f.noted("continuous_fire")
            and f.spec["accuracy"] != percent / 100):
        return state("approximate", "accuracy_replaced_by_stream_proxy", layer="rules")
    return f.exact("accuracy", None if percent is None else percent / 100,
                   *(["explicit_zero"] if percent == 0 else []))


def projectile_flight(f):
    if skip := f.unlaunched():
        return skip
    primary = f.get("projectile_id") >= 0
    speed = f.get("projectile_speed" if primary else "secondary_projectile_speed")
    notes = f.noted("projectile_flight")
    if f.spec is not None and not primary and not f.spec.get("projectile"):
        return state("unmapped", "secondary_projectile_not_converted", *notes)
    found = f.exact("projectile", speed, *notes)
    if found["status"] != "mapped":
        return found
    # Speed agrees, the trajectory and the hit test do not come from the source.
    if f.shot:
        return state("approximate", "uncalibrated_scatter_and_incidental_damage", *notes, layer="systems")
    return state("approximate", "speed_and_accuracy_roll_only", *notes, layer="rules")


def projectile_technology(f, selectors):
    if skip := f.unlaunched():
        return skip
    if selectors is None:
        return state("unknown", "technology_commands_unavailable")
    lead, shooters = selectors
    projectile = f.get("projectile_id")
    if projectile < 0:
        projectile = f.get("secondary_projectile_id")
    wanted = {}
    if projectile in lead:
        wanted["lead_tech"] = "tracking_mode_3_not_applied" if lead[projectile] == 3 else "projectile_lead_not_applied"
    if f.get("class_id") in shooters:
        wanted["accuracy_tech"] = "accuracy_research_not_applied"
    if not wanted:
        return state("not_applicable", "no_technology_command")
    if f.spec is None:
        return f.absent()
    if not f.shot:
        return state("unmapped", "projectile_system_not_connected")
    gaps = [reason for field, reason in wanted.items() if field not in f.shot]
    if len(gaps) == len(wanted):
        return state("unmapped", *gaps)
    if gaps or "lead_tech" in wanted:
        return state("approximate", "uncalibrated_lead_and_scatter", *gaps, layer="systems")
    return state("mapped", layer="systems")


def area_damage(f):
    if skip := f.unarmed():
        return skip
    radius, notes = f.get("blast_radius"), f.noted("area_damage")
    if radius is None:
        return state("missing_value", "source_value_missing", *notes)
    if radius == 0:
        if notes:
            return state("unknown", "note_contradicts_zero_source_value", *notes)
        return state("not_applicable", "explicit_zero")
    if f.spec is None:
        return f.absent()
    if f.area:
        return state("approximate", "uncalibrated_blast_filter_falloff_and_friendly_fire", *notes, layer="systems")
    return state("unmapped", "blast_radius_not_converted", *notes)


def _single(f):
    """A legal one-shot attack. None if either count is missing."""
    counts = f.get("projectiles"), f.get("max_projectiles")
    return None if None in counts else counts == (1, 1)


def multi_projectile(f):
    if skip := f.unlaunched():
        return skip
    notes, single = f.noted("multi_projectile"), _single(f)
    if single is None:
        return state("missing_value", "source_value_missing", *notes)
    if single:
        return state("not_applicable", "single_projectile", *notes)
    if f.spec is None:
        return f.absent()
    extra = ["max_projectiles_not_converted"] if f.get("max_projectiles") != f.get("projectiles") else []
    if f.spec["shots"] != f.get("projectiles"):
        if notes:
            return state("approximate", *notes, *extra, layer="rules")
        return f.differs(*extra)
    return state("approximate" if extra else "mapped", *extra, layer="rules")


def burst_timing(f):
    if skip := f.unlaunched():
        return skip
    if _single(f):
        return state("not_applicable", "single_projectile")
    return state("unknown", "no_source_field")


def continuous_fire(f):
    if skip := f.unarmed():
        return skip
    if "continuous fire" in f.screen:
        if f.spec is None:
            return f.absent("continuous fire")
        return state("approximate", "stream_as_single_projectile", *f.noted("continuous_fire"), layer="rules")
    if not f.ballistic():
        return state("not_applicable", "no_projectile")
    # The reviewed list is positive only. Absence from it proves nothing.
    return state("unknown", "no_source_field")


def garrison_fire(f):
    if skip := f.unarmed():
        return skip
    seats = f.get("garrison")
    if seats is None:
        return state("missing_value", "source_value_missing")
    if seats == 0:
        return state("not_applicable", "explicit_zero")
    if f.get("kind") != "building":
        return state("unknown", "mobile_garrison_effect_not_in_source")
    if f.spec is None:
        return f.absent()
    if not f.spec.get("garrison"):
        return state("unmapped", "garrison_not_converted")
    crew = ["crew_requirement_proxy"] if f.spec.get("needs_crew") else []
    return state("approximate", "garrison_shot_count_proxy", *crew, *f.noted("garrison_fire"), layer="rules")


def garrison_capacity(f):
    seats, notes = f.get("garrison"), f.noted("garrison_capacity")
    if seats is None:
        return state("missing_value", "source_value_missing", *notes)
    if seats == 0:
        return state("not_applicable", "explicit_zero", *notes)
    if f.spec is None:
        return f.absent()
    if f.spec.get("transport"):
        if f.spec["transport"] != seats:
            return f.differs(*notes)
        return state("approximate", "base_capacity_only", *notes, layer="rules")
    if not f.spec.get("garrison"):
        return state("unmapped", "garrison_not_converted", *notes)
    return f.exact("garrison", seats, *notes)


def special_form(f):
    found = [r for r in f.screen if r in SPECIAL]
    notes = f.noted("special_form")
    if found and f.spec is None:
        return f.absent(*found)
    if f.shot and f.shot["mode"] == "pierce":
        return state("approximate", *found, *notes, layer="systems")
    if found:
        if f.link == "alias":
            return state("approximate", "represented_by_canonical_form", *found, layer="rules")
        return state("unmapped", *found, *notes)
    if notes:
        return state("approximate", *notes, layer="rules")
    unreviewed = [r for r in f.screen if r == "special mechanics or unreviewed form"]
    return state("unknown", "no_source_field", *unreviewed)


def age_forms(f, units):
    variants = f.source.get("age_variants")
    if f.get("kind") != "building" or not variants:
        return state("not_applicable", "no_age_variants")
    if f.spec is None:
        return f.absent()
    if f.uid != f.detail["id"]:
        return state("approximate", "represented_by_canonical_form", layer="rules")
    gaps, prior = set(), f.source
    for age in range(2, 5):
        fresh = base.form(units, f.uid, age)
        gaps.update(k for k in AGE_FIXED if prior[k] != fresh[k])
        # The age patch keeps only the two paired base classes in step.
        for field in ("attacks", "armors"):
            old, new = ({k: v for k, v in u[field].items() if k not in ("3", "4")} for u in (prior, fresh))
            if old != new or bool(prior[field]) != bool(fresh[field]):
                gaps.add(field)
        prior = fresh
    if gaps:
        return state("approximate", *(f"{k}_change_not_translated" for k in gaps), layer="rules")
    return state("mapped", layer="rules")


def production_sites(f, keys):
    if f.get("kind") == "building":
        return state("not_applicable", "placed_by_builder")
    if f.spec is None:
        return f.absent()
    if keys.get(f"id{f.get('producer_id')}") != f.spec.get("producer"):
        return f.differs()
    several = ["first_producer_only"] if len(f.get("train_locations")) > 1 else []
    return state("approximate" if several else "mapped", *several, *f.noted("production_sites"), layer="rules")


def availability(f, excluded, names, civs):
    if f.spec is not None:
        off = sum(f.key in c["disabled"] for c in civs.values())
        if civs and off == len(civs):
            return state("disabled", "disabled_in_every_civilization", layer="rules")
        reasons = ["filtered_by_civilization"] if off else []
        if f.link == "alias":
            reasons.append("represented_by_canonical_form")
        return state("mapped", *reasons, layer="rules")
    if f.link == "unindexed":
        return state("unknown", "not_a_catalog_candidate", *f.screen)
    reasons = [excluded[str(f.uid)], *f.screen]
    if f.get("kind") != "building" and f.get("producer_id") not in names:
        reasons.append("unsupported_producer")
    if f.uid in catalog.UNSUPPORTED:
        return state("disabled", "conditional_unlock_or_alternate_site", *reasons)
    return state("unmapped", *reasons)


class Effects:
    """Direct unit commands of civilization, team and research effects, and their translation."""

    def __init__(self, cache, rules, lookup, names, profile=None):
        self.cache, self.specs = cache, rules["types"]
        self.names, self.profile = names, profile
        self.index = {row["id"]: row for row in lookup["techs"].values()}
        self.by_unit, self.by_class = defaultdict(list), defaultdict(list)
        self.commands, self.memo = defaultdict(set), {}
        visible = {e["id"] for c in cache["civs"].values() for e in c["entries"] if e["kind"] == "tech"}
        for key, tech in cache["techs"].items():
            tid = int(key)
            if tech["producer_id"] == -1 and str(tech["civ_id"]) in cache["civs"]:
                self.add("civilization_bonuses", tid, fx.commands(cache, tid),
                         None if tid in fx.BASE_BONUSES else "bonus_not_reviewed")
            elif tech["producer_id"] == -1 or tid not in visible | self.index.keys():
                self.add("research_effects", tid, fx.commands(cache, tid), "hidden_technology_not_reviewed")
            else:
                self.add("research_effects", tid, fx.commands(cache, tid), None)
        for civ in cache["civs"].values():
            for mechanism, field in (("civilization_bonuses", "tree_effect_id"), ("team_effects", "team_effect_id")):
                self.add(mechanism, None, cache["effects"].get(str(civ[field]), ()), None)

    def add(self, mechanism, tid, commands, unreviewed):
        for command in commands:
            op, uid, group, attr, _ = command
            if op not in (0, 4, 5) or op == 0 and PROJECTILE_TECHS.get(tid) == attr:
                continue
            command = tuple(command)
            self.commands[tid].add(command)
            row = (mechanism, tid, command, unreviewed)
            if uid >= 0:
                self.by_unit[uid].append(row)
            elif group >= 0:
                self.by_class[group].append(row)

    def applied(self, f, tid, command):
        """Replay one command through the existing translator for the entry's own ID."""
        own = f.detail["id"]
        op, uid, *rest = command
        if uid not in (-1, own):
            command = (op, own, *rest)
            if command not in self.commands[tid]:
                return False
        if (f.key, tid, command) not in self.memo:
            specs = self.specs if tid != 437 else self.profile["types"]
            cache = dict(self.cache, techs={str(tid): {"effect_id": 0}}, effects={"0": [command]})
            patches, _ = fx.translate(cache, {own: f.key}, specs, tid)
            self.memo[f.key, tid, command] = bool(patches)
        return self.memo[f.key, tid, command]

    def refusal(self, f, mechanism, tid, command):
        """Why this command has no effect in the converted rules. None if it is translated."""
        if f.spec is None:
            return "type_not_converted"
        if mechanism == "team_effects":
            return "team_effect_not_translated"
        if tid is None:
            return "technology_tree_effect_not_translated"
        if tid == 437 and self.profile:
            return None if self.applied(f, tid, command) else "unsupported_effect"
        if mechanism == "research_effects":
            if self.profile and tid in combat.UPGRADES.values():
                return "conversion_only"
            if tid not in self.index:
                return "research_not_in_rules"
            if self.index[tid].get("conversion_only"):
                return "conversion_only"
        if f.detail["id"] not in self.names:
            return "type_added_without_effects"
        if tid in fx.WORK or tid in (12, 13, 14):
            return "unsupported_effect"
        return None if self.applied(f, tid, command) else "unsupported_effect"

    def classify(self, f):
        rows = self.by_unit[f.uid] + self.by_class[f.get("class_id")]
        result = {}
        for mechanism in ("civilization_bonuses", "team_effects", "research_effects"):
            done, gaps, open_questions = 0, set(), set()
            for name, tid, command, unreviewed in rows:
                if name != mechanism:
                    continue
                if unreviewed:
                    open_questions.add(unreviewed)
                elif reason := self.refusal(f, mechanism, tid, command):
                    gaps.add(reason)
                else:
                    done += 1
            reasons = gaps | open_questions
            if done:
                result[mechanism] = state("approximate" if reasons else "mapped", *reasons, layer="rules")
            elif gaps:
                result[mechanism] = state("unmapped", *reasons)
            else:
                # Resource, enabling and scripted effects may still matter indirectly.
                result[mechanism] = state("unknown", *(reasons or {"no_direct_command_found"}))
        return result


FIELD_CHECKS = dict(attack_delay=attack_delay, reload=reload, accuracy=accuracy,
                    projectile_flight=projectile_flight, area_damage=area_damage,
                    multi_projectile=multi_projectile, burst_timing=burst_timing,
                    continuous_fire=continuous_fire, garrison_fire=garrison_fire,
                    garrison_capacity=garrison_capacity, special_form=special_form)
MECHANISMS = tuple(sorted((*FIELD_CHECKS, "projectile_technology", "age_forms", "production_sites",
                           "availability", "civilization_bonuses", "team_effects", "research_effects",
                           "aura")))


def guarded(check, *args):
    try:
        return check(*args)
    except Absent:
        return state("unknown", "source_field_absent")


def _same(actual, expected, label):
    for section in sorted(actual.keys() | expected.keys()):
        require(section in actual and section in expected
                and data.encode(actual[section]) == data.encode(expected[section]),
                f"{label} section {section!r} differs from a fresh conversion")


def verify(cache, rules, lookup, reference, profile=None):
    """Accept only the exact output of the existing converters for this very source."""
    require(cache.get("schema") == 1 and rules.get("schema") == "sim.rules.v1"
            and lookup.get("schema") == "sim.catalog.index.v1", "unexpected input format")
    require(lookup["build"] == cache["build"], "mixed builds")
    require(lookup["source_sha256"] == base.checksum(cache), "lookup belongs to another source")
    require(lookup["rules_sha256"] == base.checksum(rules), "lookup belongs to other rules")
    require(set(lookup["types"]) == set(rules["types"]), "lookup and rules list different types")
    for key, unit in cache["units"].items():
        require(key == str(unit["id"]), "misaligned source ID")
    forms = [row["form_id"] for row in lookup["types"].values()]
    require(len(set(forms)) == len(forms), "one source form is linked twice")
    require(all(str(uid) in cache["units"] for uid in forms), "linked source form is missing")
    fresh, index = catalog.convert(cache, reference)
    _same(rules, fresh, "rules")
    _same(lookup, index, "lookup")
    if profile is None:
        return
    doc, systems, meta = profile
    require(meta.get("schema") == "sim.combat.local.v1" and meta["build"] == cache["build"],
            "unexpected combat audit or mixed builds")
    require(meta["rules_sha256"] == base.checksum(doc) and meta["systems_sha256"] == base.checksum(systems)
            and meta["index_sha256"] == base.checksum(lookup) and meta["catalog_sha256"] == base.checksum(rules)
            and meta["source_sha256"] == base.checksum(cache), "mixed combat profile and catalog")
    spreads = {row["spread"] for row in systems["projectiles"]["weapons"].values()}
    require(len(spreads) == 1, "combat profile has no single scatter radius")
    for label, actual, expected in zip(("combat rules", "systems", "combat audit"), profile,
                                       combat.convert(cache, rules, lookup, spread=spreads.pop())):
        _same(actual, expected, label)


def forms(cache, rules, lookup, profile=None):
    """Link every cached form once. Similar units never stand in for an unlinked one."""
    doc, systems, meta = profile or (rules, {}, {"types": {}})
    details = dict(lookup["types"])
    if profile:
        for uid, name in combat.SIEGE.items():
            details[name] = dict(id=uid, form_id=uid, notes=meta["types"][name]["notes"])
    own = {row["form_id"]: name for name, row in details.items()}
    keys = lookup["unit_keys"] | {f"id{uid}": name for name, uid in
                                  ((n, r["id"]) for n, r in details.items())}
    for uid_text, source in sorted(cache["units"].items(), key=lambda item: int(item[0])):
        uid = int(uid_text)
        key = own.get(uid) or keys.get(f"id{uid}")
        if key is None:
            yield Form(source, "excluded" if uid_text in lookup["excluded_units"] else "unindexed")
            continue
        notes = meta["types"].get(key, details[key])["notes"] if uid in own else ()
        require(set(notes) <= NOTES.keys(), "conversion note without a mechanism")
        yield Form(source, "own" if uid in own else "alias", key, details[key],
                   doc["types"][key], notes, systems)


def build(cache, rules, lookup, reference, profile=None):
    """Return the local audit document. Pass the combat (rules, systems, audit) to include it."""
    try:
        verify(cache, rules, lookup, reference, profile)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"incomplete conversion input: {type(exc).__name__}") from exc
    try:
        selectors = combat._selectors(cache)
    except (KeyError, ValueError):
        selectors = None
    doc = profile[0] if profile else rules
    names = {row["id"] for row in lookup["types"].values()}
    effects = Effects(cache, rules, lookup, names, doc if profile else None)
    rows = {}
    for f in forms(cache, rules, lookup, profile):
        found = {name: guarded(check, f) for name, check in FIELD_CHECKS.items()}
        found["projectile_technology"] = guarded(projectile_technology, f, selectors)
        found["age_forms"] = guarded(age_forms, f, cache["units"])
        found["production_sites"] = guarded(production_sites, f, lookup["unit_keys"])
        found["availability"] = guarded(availability, f, lookup["excluded_units"], names,
                                        doc["civilizations"])
        found.update(effects.classify(f))
        found["aura"] = state("unknown", "no_source_field")
        rows[str(f.uid)] = dict(key=f.key, link=f.link, mechanisms=found)
    audit = dict(schema=SCHEMA, build=cache["build"], calibrated=False, native_trials=0,
                 source_sha256=base.checksum(cache), rules_sha256=base.checksum(rules),
                 index_sha256=base.checksum(lookup), reference_sha256=lookup["reference_sha256"],
                 combat=None, unread_source_fields=list(UNREAD), forms=rows)
    if profile:
        audit["combat"] = dict(
            rules_sha256=base.checksum(doc), systems_sha256=base.checksum(profile[1]),
            audit_sha256=base.checksum(profile[2]),
            accepted_by_pinned_engine={name: name in SYSTEMS for name in sorted(profile[1])})
    return json.loads(data.encode(audit))


def summarize(audit):
    """Counts recomputed from the rows alone. No IDs, names, statistics or paths."""
    require(audit.get("schema") == SCHEMA and audit["calibrated"] is False, "unexpected audit format")
    counts = {link: defaultdict(Counter) for link in LINKS}
    reasons, links, gaps = defaultdict(Counter), Counter(), Counter()
    for row in audit["forms"].values():
        require(row["link"] in LINKS and (row["key"] is not None) == (row["link"] in ("own", "alias"))
                and set(row["mechanisms"]) == set(MECHANISMS), "malformed audit row")
        links[row["link"]] += 1
        open_items = 0
        for name, item in row["mechanisms"].items():
            require(item["status"] in STATUSES and (item["reasons"] or item["status"] == "mapped"),
                    "invalid or unexplained mechanism status")
            require((item["layer"] is not None) <= (row["key"] is not None), "layer without a rules entry")
            counts[row["link"]][name][item["status"]] += 1
            reasons[name].update(item["reasons"])
            open_items += item["status"] in GAPS
        gaps[row["link"]] += open_items > 1
    own = [Counter(v) for v in counts["own"].values()]
    return dict(schema=SUMMARY, build=audit["build"], calibrated=False, native_trials=0,
                audit_sha256=base.checksum(audit),
                **{k: audit[k] for k in ("source_sha256", "rules_sha256", "index_sha256", "reference_sha256",
                                         "combat", "unread_source_fields")},
                forms={link: links[link] for link in LINKS},
                forms_with_several_gaps={link: gaps[link] for link in LINKS},
                own_totals={s: sum(c[s] for c in own) for s in STATUSES},
                mechanisms={link: {m: dict(c) for m, c in rows.items()} for link, rows in counts.items()},
                reasons={m: dict(c) for m, c in reasons.items()})


def unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate key in input file")
    return row


def read(path):
    """The usual loader keeps the last of two equal keys. An audit must notice them."""
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=data.LOCAL_RULES, help="verified local cache")
    cli.add_argument("--catalog", type=Path, default=catalog.DEFAULT, help="folder of tools.sim_catalog")
    cli.add_argument("--reference", type=Path, default=base.REFERENCE)
    cli.add_argument("--combat", type=Path, help="also audit this folder of tools.sim_combat_profile")
    cli.add_argument("--output", type=Path, help="write per-form rows below build/sim-data/")
    cli.add_argument("--check", action="store_true", help="compare --output without writing")
    args = cli.parse_args(argv)
    try:
        require(args.output or not args.check, "--check needs --output")
        folder = catalog.destination(args.output) if args.output else None
        cache = read(args.source)
        data.checked(cache, data.load(data.PIN), data.load(data.BASELINE))
        profile = tuple(read(args.combat / name) for name in
                        ("combat.rules.json", "systems.json", "audit.json")) if args.combat else None
        audit = build(cache, read(args.catalog / "match.rules.json"), read(args.catalog / "lookup.json"),
                      read(args.reference), profile)
        report = summarize(audit)
        if folder:
            if not args.check:
                folder.mkdir(parents=True, exist_ok=True)
            catalog.check_or_create(folder / FILENAME, data.encode(audit), args.check)
    except (KeyError, ValueError, OSError, TypeError, AttributeError) as exc:
        cli.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
