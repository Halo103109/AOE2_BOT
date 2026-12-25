"""Account for every object, technology, civilization and effect of one build, row by row.

``public`` derives the known denominators from the published counts, without game data.
``report`` audits local files, ``local`` runs the whole chain on an authorised installation.
A converted name never counts as correct behaviour: ``native_verified`` needs a measurement.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from sim import Rules
from tools import conversion_identity as identity
from tools import conversion_release as release
from tools import sim_catalog as catalog
from tools import sim_catalog_effects as fx
from tools import sim_data as data
from tools import sim_mechanism_audit as mechanisms
from tools import sim_profile as base
from tools.conversion_ledger import Ledger
from tools.conversion_reach import DECORATION, PROJECTILE, automatic, disabled, values
from tools.sim_catalog import require
from tools.sim_work import SOURCES

SCHEMA, SUMMARY = "ab.conversion.coverage.v1", "ab.conversion.summary.v1"
RECORDS = data.ROOT / "experiments/catalog"
# fields_exact: every compared value equals the source and no gap is known. Never "verified".
STATUSES = ("fields_exact", "approximate", "unconverted", "input_missing", "not_applicable")
SCOPES = ("regular", "undetermined", "outside")
KINDS = ("unit", "ship", "building", "unlisted_object", "technology", "civilization_bonus", "hidden_technology",
         "civilization", "team_bonus", "resource_node", "worker_role", "drop_site")
# Mechanisms that no source field settles, and the one that the rules format cannot hold.
MECHANISM_OWNERS = {"team_effects": "simulator", **dict.fromkeys(
    ("attack_delay", "projectile_flight", "burst_timing", "continuous_fire", "garrison_fire"), "measurement")}
# Who has to act before a reason can disappear. An unlisted reason is refused, not dropped.
OWNERS = {
    "converter": {
        "area damage", "projectile hitting multiple targets", "continuous fire", "rectangular footprint",
        "conditional_unlock_or_alternate_site", "construction head or stacked object", "unresolved base range",
        "unsupported_producer", "special mechanics or unreviewed form", "canonical_form", "not_in_index",
        "effect_not_exported", "effect_value_differs", "upgrade_not_exported", "unlock_not_exported",
        "disable_not_exported", "prerequisite_not_exported", "age_gate_from_reviewed_list",
        "farm_supply_not_exported", "ranks_merged_into_one_type", "alias_form_only",
        "projectile_technology_not_exported", "worker_role_change", "worker_role_unmapped", "work_rate",
        "research_not_exported", "civilization_not_exported", "visible_but_disabled", "enabled_but_not_visible",
        "alias_differs", "age_form_as_differences", "research_cost_set", "research_time_set",
        "target_unconverted", "research_unconverted", "negative_or_large_change", "no_harvest_source",
        "site_unconverted", "other_production_sites", "unlisted_regular_object", "form_of_a_regular_object",
        "effect_count_differs", "exported_without_source", "condition_not_supported",
        "exclusive_choice_not_supported", "civilization_site_differs", "civilization_values_differ",
        "enabled_but_disabled_by_tree"},
    "simulator": {
        "healing, conversion or relic interaction", "packing or alternate attack mode", "self-destruct",
        "armor bypass or armor modification", "nonstandard resource cost", "team_scope_not_supported",
        "damage_class_change", "negative_or_scaled_damage_class", "flat_cost_change", "starting_resource",
        "spawned_unit", "modified_technology"},
    "measurement": {"multiple or unresolved projectiles", "supply_set_by_map_profile",
                    "rate_needs_player_multiplier"},
    "input": {"mechanisms_not_audited", "target_outside_cache", "prerequisite_count_unresolved",
              "hidden_without_prerequisite", "prerequisite_path_unresolved", "researchable_but_not_in_tree",
              "referenced_object_not_in_census", "unverified_civilization_values",
              "unverified_research_eligibility"},
}
PREFIXES = {"field_": "converter", "note_": "converter", "attribute_": "simulator",
            "set_attribute_": "simulator", "player_resource_": "simulator", "worker_attribute_": "simulator",
            "unsupported_operation_": "simulator", "unverified_": "measurement"}
INFORMATIVE = {"no_effect_on_converted_types", "no_effect_commands", "other_era_or_reserved_civilization", "empty_slot",
               "disabled_in_every_tree", "projectile_or_effect_object", "decoration_or_terrain_object",
               "no_regular_path_found", "disabled_for_its_civilization", "reference_to_empty_slot"}


def owner(reason):
    for who, reasons in OWNERS.items():
        if reason in reasons:
            return who
    if reason.startswith("mechanism_"):
        return next((who for name, who in MECHANISM_OWNERS.items() if name in reason), "converter")
    found = [who for prefix, who in PREFIXES.items() if reason.startswith(prefix)]
    require(found or reason in INFORMATIVE, f"reason without an owner: {reason}")
    return found[0] if found else None


def row(kind, uid, name, scope, status, reasons=(), **extra):
    reasons = sorted(set(reasons))
    require(kind in KINDS and scope in SCOPES and status in STATUSES, "invalid coverage row")
    require(reasons or status == "fields_exact", f"{kind} {uid} is {status} without a reason")
    for reason in reasons:
        owner(reason)
    return dict(kind=kind, id=uid, name=name, scope=scope, status=status, reasons=reasons, **extra)


# Objects

def compare_type(spec, unit, units, forms):
    """Names of the exported fields that differ from this source record."""
    paid = units[str(unit["head_id"])] if unit["head_id"] >= 0 else unit
    price = tuple(paid["cost"][k] for k in ("food", "wood", "gold", "stone"))
    building = unit["kind"] == "building"
    expected = dict(hp=unit["hp"], speed=unit["speed"], sight=unit["los"], age=unit["age"], cost=price,
                    seconds=paid["time_s"], pop=unit["population"],
                    attacks={int(k): v for k, v in unit["attacks"].items()},
                    armors={int(k): v for k, v in unit["armors"].items()},
                    armor=unit["armors"].get("4", 0), shield=unit["armors"].get("3", 0),
                    # 199 is the fish trap, which the work profile places on water.
                    medium="water" if unit["kind"] == "ship" or unit["id"] in base.WATER_BUILDINGS | {199} else "land")
    main = next((k for k in ("3", "4") if unit["attacks"].get(k, 0) > 0), None)
    if main:
        expected.update(attack=unit["attacks"][main], pierce=main == "3")
    if building:
        expected.update(footprint=2 * unit["collision"][0], housing=unit["population_space"])
        if unit["attacks"]:
            expected["garrison"] = unit["garrison"]
    else:
        expected.update(radius=unit["collision"][0], producer=forms.get(unit["producer_id"], ""))
    if spec.gathers:
        expected["capacity"] = unit["capacity"]
    if unit["attacks"]:
        expected.update(reach=unit["range"], minimum=unit["min_range"], reload=unit["reload_s"],
                        accuracy=unit["accuracy"] / 100, shots=unit["projectiles"])
        if unit["attack_delay_s"] is not None:
            expected["windup"] = unit["attack_delay_s"]
        if unit["projectile_id"] >= 0:
            expected["projectile"] = unit["projectile_speed"]

    def same(a, b):
        if type(a) in (int, float) and type(b) in (int, float):
            return abs(a - b) < 1e-5
        return a == b

    actual = {k: dict(v) if k in ("attacks", "armors") else tuple(v) if k == "cost" else v
              for k, v in ((k, getattr(spec, k)) for k in expected)}
    return sorted(k for k in expected if not same(actual[k], expected[k]))


def _mechanism_reasons(audit, uid):
    if audit is None:
        return ["mechanisms_not_audited"], []
    found = audit["forms"][str(uid)]["mechanisms"]
    gaps = [f"mechanism_{name}_{item['status']}" for name, item in found.items() if item["status"] in mechanisms.GAPS]
    return gaps, sorted(name for name, item in found.items() if item["status"] == "unknown")


def _civilization_gaps(item, unit, civs):
    """What the DAT slots of the civilizations that list this object say against the shared template."""
    if item is None or "civ_sites" not in item:
        return ["unverified_civilization_values"], dict(unverified=list(release.SLOT_VALUES))
    site = unit["producer_id"]
    other = {str(c): item["civ_sites"].get(str(c), []) for c in civs
             if unit["kind"] != "building" and site not in item["civ_sites"].get(str(c), [])}
    used = {0, *civs}   # Gaia is the template that the rules were read from
    varied = sorted(k for k, rows in item["variants"].items()
                    if k not in ("sites", "hidden", "name") and sum(bool(used & set(c)) for _, c in rows) > 1)
    # A value that a slot does not state may differ, and so may a slot that is missing altogether.
    unknown = [k for k in release.SLOT_VALUES if None in [
        value for value, slots in item["variants"].get(k, [[item.get(k), sorted(used)]]) if used & set(slots)]]
    absent = sorted(set(civs) - set(item["civs"]))
    gaps = dict(civilization_site_differs=other, civilization_values_differ=varied,
                unverified_civilization_values=unknown or absent)
    return [k for k, found in gaps.items() if found], dict(other_sites=other, varied=varied, unverified=unknown,
                                                           absent_civs=absent)


def object_rows(cache, ledger, lookup, audit, visible, objects):
    rules, units, forms = ledger.rules, cache["units"], ledger.forms
    own = {r["id"]: n for n, r in lookup["types"].items()}
    aged = {v: int(k) for k, u in units.items() for v in u.get("age_variants", {}).values()}
    for key, unit in units.items():
        uid, reasons, extra = int(key), [], {}
        name = forms.get(uid)
        civs = sorted(visible["units"].get(uid, ()))
        # Age forms and other forms are not listed themselves, but their owners still have them.
        users = sorted({*civs, *(cid for cid, found in ledger.reach.items() if uid in found.objects)})
        apart, detail = _civilization_gaps(objects["objects"].get(key) if objects else None, unit, users)
        if name is None:
            known = lookup["excluded_units"].get(key)
            reasons = [*base.exclusions(unit), *([known] if known else ["not_in_index"]), *apart]
            yield row(unit["kind"], uid, unit["name"], "regular", "unconverted", reasons, key=None,
                      link=None, civs=civs, form_of=aged.get(uid, unit.get("other_form_of")), **detail)
            continue
        spec = rules.types[name]
        link = "own" if uid in own else "age_form" if uid in aged else "alias"
        if link == "age_form":
            reasons.append("age_form_as_differences")
        else:
            differs = compare_type(spec, unit, units, forms)
            reasons += [f"field_{f}" for f in differs] if link == "own" else ["alias_differs"] if differs else []
            extra["differs"] = differs
            if unit["attacks"] and unit["attack_delay_s"] is None:
                reasons.append("unverified_windup")
        gaps, unknown = _mechanism_reasons(audit if audit and key in audit["forms"] else None, uid)
        if audit and audit["forms"].get(key, {}).get("key") != name:
            gaps, unknown = ["mechanisms_not_audited"], []  # added after the audited profile
        reasons += [*gaps, *apart]
        reasons += [f"note_{n}" for n in lookup["types"][name].get("notes", ())] if link == "own" else []
        if len(unit["train_locations"]) > 1 and unit["kind"] != "building":
            reasons.append("other_production_sites")
        yield row(unit["kind"], uid, unit["name"], "regular", "approximate" if reasons else "fields_exact", reasons,
                  key=name, link=link, civs=civs, open_questions=unknown,
                  form_of=aged.get(uid, unit.get("other_form_of")), **extra, **detail)


def _made(cache, live):
    """Objects that a reachable research or a civilization effect enables, upgrades to or spawns."""
    civs = cache["civs"].values()
    rows = [c for tid in live["all"] for c in fx.commands(cache, tid)]
    rows += [c for civ in civs for f in ("tree_effect_id", "team_effect_id")
             for c in cache["effects"].get(str(civ[f]), ())]
    return {int(b if op == 3 else a) for op, a, b, *_ in rows if op in (3, 7) or op == 2 and b == 1}


def referenced(cache, objects, live):
    """IDs that a complete census must know: named by effects, sites and forms of listed objects."""
    units, found = cache["units"], _made(cache, live)
    found |= {int(k) for k in (*units, *cache["economy"]["nodes"], *cache["economy"]["workers"])}
    found |= {site for u in units.values() for site, _ in u["train_locations"]}
    found |= {uid for key in units for row in values(objects["objects"][key], "links") for uid in row.values()}
    return {uid for uid in found if uid >= 0}


def unlisted_rows(cache, objects, live):
    """Objects outside the tech trees. Regular only with a start flag plus site, or an effect.

    The flag and the site must belong to the same civilization. A site that only the Gaia
    template names does not make an object available to a player.
    """
    units, economy = cache["units"], cache["economy"]
    made, listed = _made(cache, live), {int(k) for k in units}

    def starts(item):
        sites = item.get("civ_sites")
        return any(listed & set(item["sites"] if sites is None else sites.get(str(c), ())) for c in item["start_civs"])

    regular = {int(k) for k, o in objects["objects"].items() if int(k) in made or starts(o)}
    linked = {v for k, o in objects["objects"].items() if int(k) in listed | regular
              for row in values(o, "links") for v in row.values()}
    empty = set((objects.get("scope") or {}).get("empty", ()))
    for uid in sorted((made | linked) - {int(k) for k in objects["objects"]}):
        if uid in empty:
            yield row("unlisted_object", uid, f"id{uid}", "outside", "not_applicable", ["reference_to_empty_slot"])
        elif uid >= 0:
            yield row("unlisted_object", uid, f"id{uid}", "undetermined", "input_missing",
                      ["referenced_object_not_in_census"])
    for key, item in objects["objects"].items():
        uid = int(key)
        if key in units or key in economy["nodes"] or key in economy["workers"]:
            continue
        extra = dict(key=None, dat_type=item["type"], hidden=item["hidden"], start_civs=item["start_civs"],
                     sites=item.get("civ_sites"), gaia_sites=item.get("gaia_sites"))
        if item["type"] in PROJECTILE:
            scope, status, reason = "outside", "not_applicable", "projectile_or_effect_object"
        elif item["type"] in DECORATION:
            scope, status, reason = "outside", "not_applicable", "decoration_or_terrain_object"
        elif uid in regular:
            scope, status, reason = "regular", "unconverted", "unlisted_regular_object"
        elif uid in linked:
            scope, status, reason = "regular", "unconverted", "form_of_a_regular_object"
        else:  # campaign, editor, hero and leftover records
            scope, status, reason = "outside", "not_applicable", "no_regular_path_found"
        yield row("unlisted_object", uid, item["name"], scope, status, [reason], **extra)


# Technologies and bonuses

def _verdict(judged):
    """Fold command verdicts into a status. Nothing applicable is reported as such."""
    flags = Counter(flag for flag, _ in judged)
    reasons = {r for _, found in judged for r in found}
    if not flags["carried"] + flags["partial"] + flags["gap"]:
        return "moot", reasons, dict(flags)
    if not flags["gap"] + flags["partial"]:
        return "carried", reasons, dict(flags)
    return ("partial" if flags["carried"] + flags["partial"] else "gap"), reasons, dict(flags)


def compare_research(tech, record, lookup, techs):
    """Differences of an exported research, with prerequisites. Age gates come from a reviewed list."""
    price = tuple(record["cost"][k] for k in ("food", "wood", "gold", "stone"))
    pairs = dict(cost=(tuple(tech.cost), price), seconds=(tech.seconds, record["time_s"]),
                 age=(tech.age, record["age"]),
                 producer=(tech.producer, lookup["unit_keys"].get(f"id{record['producer_id']}")))
    found = [f"field_{k}" for k, (a, b) in pairs.items() if a != b]
    if tech.new_age:
        return [*found, "age_gate_from_reviewed_list"]
    needed = [r for r in record["required"] if r not in catalog.AGE_TECHS and r != 104]
    if ({techs.get(r) for r in needed} != set(tech.requires) or record["required_count"] != len(record["required"])
            or any(catalog.AGE_TECHS[r] > tech.age for r in record["required"] if r in catalog.AGE_TECHS)):
        found.append("prerequisite_not_exported")
    return found


def _outside_tree(tech, civs, off, commands):
    """(scope, status, reason) of a record that no civilization reaches."""
    if tech["civ_id"] != -1 and tech["civ_id"] not in civs:
        return "outside", "not_applicable", "other_era_or_reserved_civilization"
    placed = tech["producer_id"] not in (None, -1)
    if not commands and not placed and not tech["required"]:
        return "outside", "not_applicable", "empty_slot"
    if tech["id"] in off["all"]:
        return "outside", "not_applicable", "disabled_in_every_tree"
    if tech["id"] in off.get(tech["civ_id"], ()):
        return "outside", "not_applicable", "disabled_for_its_civilization"
    if tech["required_count"] > len(tech["required"]):
        reason = "prerequisite_count_unresolved"
    elif placed:
        reason = "researchable_but_not_in_tree"
    else:
        reason = "prerequisite_path_unresolved" if tech["required"] else "hidden_without_prerequisite"
    return "undetermined", "input_missing", reason


def technology_rows(cache, ledger, lookup, visible, live):
    civs = ledger.civs
    off = {c["id"]: disabled(cache, c) for c in cache["civs"].values()}
    off["all"] = set.intersection(*off.values())
    for key, tech in cache["techs"].items():
        tid, commands = int(key), fx.commands(cache, int(key))
        name, users = ledger.techs.get(tid), sorted(live["by_tech"].get(tid, ()))
        common = dict(key=name, civs=users, commands=len(commands))
        placed = not automatic(tech)
        if not users and name is None:
            scope, status, reason = _outside_tree(tech, civs, off, commands)
            yield row("technology" if placed else "hidden_technology", tid, tech["name"], scope, status, [reason],
                      **common)
            continue
        bonus = tech["civ_id"] in civs and not placed
        kind = ("civilization_bonus" if bonus else
                "technology" if placed or tid in visible["techs"] else "hidden_technology")
        folded, reasons, flags = _verdict(ledger.judge(("tech", tid)))
        common["verdicts"] = flags
        if name is not None:
            reasons |= set(compare_research(ledger.rules.techs[name], tech, lookup, ledger.techs))
            if extra := ledger.unexplained(("tech", name)):
                reasons.add("exported_without_source")
                common["unexplained"] = extra
            status = "approximate" if reasons else "fields_exact"
        elif placed:
            status, reasons = "unconverted", reasons | {"research_not_exported"}
        elif folded == "moot":
            status = "not_applicable"
            reasons = {"no_effect_on_converted_types" if commands else "no_effect_commands"}
        else:
            status = {"carried": "fields_exact", "partial": "approximate", "gap": "unconverted"}[folded]
            if bonus and (refusal := ledger.refusals.get(tid)):
                # The record may apply in play, but the rules cannot hold its condition.
                reasons.add(refusal if refusal in OWNERS["converter"] else "condition_not_supported")
                status = "approximate" if status == "fields_exact" else status
        yield row(kind, tid, tech["name"], "regular", status, reasons, **common)


def civilization_rows(cache, ledger, lookup):
    rules, aliases = ledger.rules, defaultdict(set)
    aged = {v for u in cache["units"].values() for v in u.get("age_variants", {}).values()}
    for uid, name in ledger.forms.items():
        if uid not in aged:
            aliases[name].add(uid)
    for key, civ in cache["civs"].items():
        name = ledger.civs[civ["id"]]
        faction = rules.civilizations.get(name)
        tree = cache["effects"].get(str(civ["tree_effect_id"]), ())
        team = cache["effects"].get(str(civ["team_effect_id"]), ())
        if faction is None:
            yield row("civilization", civ["id"], civ["name"], "regular", "unconverted",
                      ["civilization_not_exported"], key=None)
        else:
            entries = {k: {e["id"] for e in civ["entries"] if (e["kind"] == "tech") == (k == "tech")}
                       for k in ("tech", "unit")}
            shown = {n for n, ids in aliases.items() if ids & entries["unit"]}
            shown |= {ledger.techs[t] for t in entries["tech"] if t in ledger.techs}
            present = (rules.types.keys() | rules.techs.keys()) - set(faction.disabled)
            # A record that hands out an object makes it available, whether the tree shows it or not.
            given = {ledger.forms[uid] for uid in ledger.world.unlocked(civ, ledger.live[civ["id"]])
                     if uid in ledger.forms} - shown
            # The tree shows improved forms, not the researches behind them.
            shown -= {n for n, t in rules.techs.items() if t.upgrades}
            allowed, unverified, missing = ledger.upgrade_rights(civ, shown)
            off = {ledger.techs[tid] for tid in disabled(cache, civ) if tid in ledger.techs}
            unverified |= {ledger.techs[t] for t in entries["tech"] if t in ledger.techs} & off
            shown = shown - off - unverified | allowed
            hidden, locked = sorted(shown - present), sorted(given - present)
            barred, extra = sorted(present & off), sorted(present - shown - given - off - unverified)
            _, reasons, flags = _verdict(ledger.judge(("tree", civ["id"])))
            stray = ledger.unexplained_civilization(name)
            reasons |= {"exported_without_source"} if stray else set()
            reasons |= {reason for reason, names in dict(
                visible_but_disabled=hidden, enabled_but_not_visible=extra, enabled_but_disabled_by_tree=barred,
                unlock_not_exported=locked, upgrade_not_exported=missing,
                unverified_research_eligibility=unverified).items() if names}
            yield row("civilization", civ["id"], civ["name"], "regular", "approximate" if reasons else "fields_exact",
                      reasons, key=name, commands=len(tree), verdicts=flags, hidden=hidden, extra=extra,
                      unexplained=stray, locked=locked, barred=barred, missing_upgrades=missing,
                      unverified=sorted(unverified))
        flags = Counter(flag for flag, _ in ledger.judge(("team", civ["id"])))
        if team and (faction is None or flags["moot"] < len(team)):
            # The rules document has no team container, so nothing can be carried.
            yield row("team_bonus", civ["id"], civ["name"], "regular", "unconverted", ["team_scope_not_supported"],
                      key=None, commands=len(team))
        else:
            yield row("team_bonus", civ["id"], civ["name"], "regular", "not_applicable",
                      ["no_effect_on_converted_types"], key=None, commands=len(team))


def economy_rows(cache, ledger, objects):
    economy, forms = cache["economy"], ledger.forms
    for key, node in economy["nodes"].items():
        found = sorted(s for s, kinds in SOURCES.items() for _, cls, uid, _ in kinds.values()
                       if uid == node["id"] or uid == -1 and cls == node["class_id"])
        held = [s for s in found if s in ledger.harvest]
        yield row("resource_node", node["id"], node["name"], "regular", "approximate" if held else "unconverted",
                  ["supply_set_by_map_profile" if held else "no_harvest_source"], key=held[0] if held else None)
    for key, worker in economy["workers"].items():
        held = [s for s, _ in ledger.roles.get(int(key), ()) if s in ledger.harvest]
        yield row("worker_role", worker["id"], worker["role"], "regular", "approximate" if held else "unconverted",
                  ["rate_needs_player_multiplier" if held else "worker_role_unmapped"], key=held[0] if held else None)
    for key, drops in economy["drops"].items():
        name = forms.get(int(key))
        held = name is not None and bool(ledger.rules.types[name].accepts)
        yield row("drop_site", int(key), name or f"id{key}", "regular", "approximate" if held else "unconverted",
                  ["supply_set_by_map_profile" if held else "site_unconverted"], key=name, rules=len(drops))


# Mapping integrity

def integrity(cache, rules, lookup):
    """Wrong bindings in either direction, duplicates and dangling references. ``errors`` must be empty."""
    units, techs = cache["units"], cache["techs"]
    forms = {int(k[2:]): n for k, n in lookup["unit_keys"].items()}
    own = defaultdict(list)
    for name, entry in lookup["types"].items():
        own[entry["id"]].append(name)
    owners = {names[0]: uid for uid, names in own.items()}
    aged = {v: int(k) for k, u in units.items() for v in u.get("age_variants", {}).values()}
    errors = dict(
        one_form_in_several_types=sorted(uid for uid, names in own.items() if len(names) > 1),
        type_without_source=sorted(rules.types.keys() ^ lookup["types"].keys()),
        technology_without_source=sorted(rules.techs.keys() ^ lookup["techs"].keys()),
        alias_to_missing_type=sorted(k for k, n in forms.items() if n not in rules.types),
        alias_of_missing_object=sorted(k for k in forms if str(k) not in units),
        source_missing_in_cache=sorted([n for n, e in lookup["types"].items() if str(e["id"]) not in units]
                                       + [n for n, e in lookup["techs"].items() if str(e["id"]) not in techs]),
        technology_bound_twice=sorted(i for i, n in Counter(e["id"] for e in lookup["techs"].values()).items() if n > 1),
        age_form_in_another_type=sorted(k for k, b in aged.items()
                                        if k in forms and forms.get(b) not in (None, forms[k])),
        missing_effect_record=sorted(int(k) for k, t in techs.items()
                                     if t["effect_id"] != -1 and str(t["effect_id"]) not in cache["effects"]),
        missing_prerequisite=sorted(int(k) for k, t in techs.items() if any(str(r) not in techs for r in t["required"])))
    bound, open_forms, linked = identity.check(cache, rules, lookup)
    errors.update(bound)
    aliases = {k: n for k, n in forms.items() if n in owners and owners[n] != k and k not in aged and str(k) in units}
    edges = {(a, b) for rows in cache["effects"].values() for op, a, b, *_ in rows if op == 3}
    chains = [set(v) for v in cache["lines"].values()]
    names = defaultdict(list)
    for key, unit in units.items():
        if int(key) not in aged:
            names[unit["name"]].append(int(key))
    notices = dict(
        open_forms,
        # An upgrade edge or a shared line between two IDs of one type means different ranks were merged.
        merged_ranks=sorted(k for k, n in aliases.items() if (k, owners[n]) in edges or (owners[n], k) in edges
                            or any({k, owners[n]} <= chain for chain in chains)),
        alias_with_other_values=sorted(
            k for k, n in aliases.items()
            if compare_type(rules.types[n], units[str(k)], units, forms)
            != compare_type(rules.types[n], units[str(owners[n])], units, forms)),
        line_reference_outside_cache=sorted({i for c in chains for i in c if str(i) not in units}),
        unresolved_unit_triggers=sorted(int(k) for k, v in cache["triggers"].items() if v["relation"] == "unresolved"),
        upgrade_to_unlisted_object=sorted({v for e in edges for v in e if str(v) not in units}),
        same_name_different_objects=sorted(sorted(ids) for ids in names.values() if len(ids) > 1))
    return dict(ok=not any(errors.values()), errors=errors, notices=notices, aliases=linked)


# Report

def build(cache, rules_doc, lookup, *, options=None, audit=None, objects=None, profile="unnamed", verified=()):
    """Return the local row-by-row report. No input is modified."""
    require(lookup["build"] == cache["build"] and lookup["source_sha256"] == base.checksum(cache),
            "profile belongs to another build or source")
    rules = Rules.from_dict(rules_doc)
    require(lookup["rules_sha256"] in (rules.fingerprint, base.checksum(rules_doc)), "lookup belongs to other rules")
    require(audit is None or audit["build"] == cache["build"] and audit["source_sha256"] == base.checksum(cache),
            "mechanism audit belongs to another source")
    require(objects is None or objects["schema"] == release.intake.CENSUS and objects["build"] == cache["build"]
            and objects["civs"] == sorted(int(k) for k in cache["civs"])
            and cache["units"].keys() <= objects["objects"].keys(), "census belongs to another source")
    check = integrity(cache, rules, lookup)
    require(check["ok"], f"broken mapping: {sorted(k for k, v in check['errors'].items() if v)}")
    visible = dict(units=defaultdict(set), techs=defaultdict(set))
    live = dict(by_tech=defaultdict(set))
    for civ in cache["civs"].values():
        for entry in civ["entries"]:
            visible["techs" if entry["kind"] == "tech" else "units"][entry["id"]].add(civ["id"])
    ledger = Ledger(cache, rules, lookup, options, objects)
    for cid, found in ledger.live.items():
        for tid in found:
            live["by_tech"][tid].add(cid)
    live["all"] = set(live["by_tech"]) & {int(k) for k in cache["techs"]}
    problems = release.census_problems(objects, referenced(cache, objects, live) if objects else ())
    rows = [*object_rows(cache, ledger, lookup, audit, visible, objects),
            *(unlisted_rows(cache, objects, live) if objects else ()),
            *technology_rows(cache, ledger, lookup, visible, live),
            *civilization_rows(cache, ledger, lookup), *economy_rows(cache, ledger, objects)]
    # The digest must not depend on the key order of the input files.
    rows.sort(key=lambda r: (KINDS.index(r["kind"]), r["id"]))
    found = Counter((r["kind"] in ("unit", "ship", "building"), r["kind"], r["id"]) for r in rows)
    require(max(found.values()) == 1, "one source record has two rows")
    count = Counter(r["kind"] for r in rows)
    require(sum(count[k] for k in ("unit", "ship", "building")) == len(cache["units"])
            and sum(count[k] for k in ("technology", "civilization_bonus", "hidden_technology")) == len(cache["techs"])
            and count["civilization"] == count["team_bonus"] == len(cache["civs"]), "a source record has no row")
    known = {f"{r['kind']}:{r['id']}" for r in rows if r["status"] == "fields_exact"}
    require(set(verified) <= known, "native evidence for a record that is not exact")
    for item in rows:
        item["native_verified"] = f"{item['kind']}:{item['id']}" in verified
    return json.loads(data.encode(dict(
        schema=SCHEMA, build=cache["build"], profile=profile, calibrated=False, training_eligible=False,
        source_sha256=base.checksum(cache), rules_sha256=lookup["rules_sha256"],
        census_sha256=base.checksum(objects) if objects else None,
        # An unregistered build may already replace the values that older notes state.
        missing_inputs=sorted([*(["official_notes"] if str(cache["build"]) not in release.registry()["releases"] else []),
                               *(["object_census"] if problems else []),
                               *(["mechanism_audit"] if not audit else []),
                               *(["harvest_and_projectile_settings"] if not options else [])]),
        denominator=dict(problems=problems, civilizations=len(cache["civs"]), **_census_scope(objects)),
        integrity=check, notes=release.compare_notes(cache, objects), rows=rows)))


def _census_scope(objects):
    """What the object census covers. Unknown stays None instead of zero."""
    scope = (objects or {}).get("scope")
    if not scope:
        return dict(object_slots=None, objects=len(objects["objects"]) if objects else None, empty_slots=None,
                    civilizations_not_counted=None)
    return dict(object_slots=max(scope["slots"].values(), default=0), objects=len(objects["objects"]),
                empty_slots=len(scope["empty"]), civilizations_not_counted=len(scope["other_civs"]))


def summarize(report):
    """Counts only, recomputed from the rows. No IDs, names, values or paths."""
    require(report["schema"] == SCHEMA, "unexpected report")
    table, reasons, work = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for item in report["rows"]:
        table[item["kind"]][item["scope"], item["status"]] += 1
        for reason in item["reasons"]:
            reasons[item["kind"]][reason] += 1
            if item["scope"] != "outside" and (who := owner(reason)):
                work[who][reason] += 1
    kinds = {}
    for kind, cells in sorted(table.items()):
        regular = {s: cells["regular", s] for s in STATUSES}
        kinds[kind] = dict(
            records=sum(cells.values()), regular=sum(regular.values()),
            undetermined=sum(v for (scope, _), v in cells.items() if scope == "undetermined"),
            outside=sum(v for (scope, _), v in cells.items() if scope == "outside"),
            converted=regular["fields_exact"] + regular["approximate"], **regular)
        require(kinds[kind]["records"] == sum(kinds[kind][k] for k in ("regular", "undetermined", "outside")),
                "lost coverage row")
    return dict(
        schema=SUMMARY, **{k: report[k] for k in ("build", "profile", "calibrated", "training_eligible", "source_sha256",
                                                  "rules_sha256", "census_sha256", "missing_inputs")},
        report_sha256=base.checksum(report), denominator_complete=not report["denominator"]["problems"],
        denominator=report["denominator"], meaning="exported_values_compared_with_source_not_engine_behaviour",
        native_verified=sum(r["native_verified"] for r in report["rows"]), kinds=kinds,
        reasons={k: dict(v) for k, v in sorted(reasons.items())}, remaining={k: dict(v) for k, v in sorted(work.items())},
        integrity=dict(ok=report["integrity"]["ok"],
                       **{part: {k: len(v) for k, v in report["integrity"][part].items()}
                          for part in ("notices", "aliases")}),
        official_notes=dict(changes=len(report["notes"]), **release.note_counts(report["notes"]),
                            needs_mechanism=sum(bool(c["needs"]) for c in report["notes"])),
        **({"intake": {k: report["intake"][k] for k in ("status", "admitted")}} if "intake" in report else {}))


def public():
    """What the published 188329 counts already prove. Every total is reconciled, none is assumed."""
    source, plain, fight, labor = (data.load(p) for p in (
        data.BASELINE, RECORDS / "coverage-v1.json", RECORDS / "combat-v1.json", RECORDS / "work-v1.json"))
    build = source["build"]
    require(plain["source_build"] == fight["build"] == labor["build"] == build, "published counts mix builds")
    require(plain["source_sha256"] == fight["source_sha256"] == source["rules_sha256"], "published counts mix sources")
    objects, research = plain["objects"], plain["research"]
    skipped = dict(objects["indexed_exclusions"])
    merged = skipped.pop("canonical_form")           # the two IDs that resolve to another entry
    siege, trap = fight["types"] - objects["runtime"], labor["included_types"] - objects["runtime"]
    types = objects["runtime"] + siege + trap
    require(fight["excluded"] == sum(skipped.values()) + merged - siege, "excluded objects do not reconcile")
    listed, forms = source["tree_units"], objects["source_forms"]
    unconverted = sum(skipped.values()) - siege - trap
    resolved = objects["id_aliases"] + siege + trap
    require(forms == sum(source["catalog_by_kind"].values()) and listed == (types - 1) + merged + unconverted,
            "tree objects do not reconcile")  # one type (ID 35) has no tree node of its own
    require(research["source_including_hidden"] == source["tech_slots"], "technology slots do not reconcile")
    techs, civs = fight["techs"], plain["civilizations"]
    return dict(
        schema="ab.conversion.public.v1", build=build, latest_official=release.registry()["latest"],
        calibrated=False, native_verified=0, meaning="old_public_inputs_object_mapping_only",
        objects=dict(source_forms=forms, resolved=resolved, unresolved=forms - resolved, tree_objects=listed,
                     tree_resolved=listed - unconverted, tree_unconverted=unconverted, types=types,
                     unlisted_objects="input_missing"),
        unconverted_reasons_before_combat_and_work=skipped,
        added_later=dict(combat=siege, work=trap),
        technologies=dict(slots=source["tech_slots"], converted=techs, visible_in_trees="input_missing",
                          hidden_and_empty="input_missing"),
        civilizations=dict(total=source["civs"], with_availability=civs["indexed"],
                           with_some_bonus_in_catalog=civs["with_partial_modifiers"], complete_bonuses=0,
                           team_bonuses=0),
        economy=dict(resource_nodes=source["resource_nodes"], worker_roles=source["worker_roles"],
                     drop_rules=source["drop_rules"], harvest_sources=labor["sources"],
                     worker_commands={k: labor["worker_commands"][k]
                                      for k in ("total", "selected", "neutral", "deferred")}))


def _json(path):
    return release.parse(Path(path).read_bytes())


def joint(folder):
    """Read a Studio profile (live-v1). Its receipt values stay with the exporter."""
    return {part: release.unqualified(_json(folder / name), name)
            for part, name in dict(rules="rules.json", lookup="lookup.json", options="openings.json").items()}


def audited(cache, files, reference, combat=True):
    """The mechanism audit of the same source. It never credits the later age bonuses."""
    names = ("combat.rules.json", "systems.json", "combat.audit.json")
    if "lookup.json" not in files or combat and not set(names) <= files.keys():
        return None
    return mechanisms.build(cache, files["match.rules.json"], files["lookup.json"], reference,
                            tuple(files[k] for k in names) if combat else None)


def assess(build_number, *, root=None, profile="extended", studio=None, reference=None, diagnostic=False):
    """Audit an ingested build. 188329 may be checked against its existing Studio profile.

    A report on a source that is not admitted stays a diagnosis, and says so on the error stream.
    """
    source, files, meta, record = release.converted(build_number, root=root, diagnostic=diagnostic)
    if not record["admitted"]:
        print(f"note: diagnosis only, the source is {record['status']}: {record['reasons']}", file=sys.stderr)
    cache = source["rules.json"]
    audit = audited(cache, files, reference or data.load(base.REFERENCE), profile != "catalog" or studio is not None)
    if studio is not None:
        profile, chosen = "studio", joint(Path(studio))
    else:
        names = dict(catalog=("match.rules.json", "lookup.json"),
                     extended=("extended.rules.json", "extended.lookup.json"))[profile]
        require(set(names) <= files.keys(), f"the {profile} conversion was refused: {meta['stages']}")
        chosen = dict(rules=files[names[0]], lookup=files[names[1]],
                      options=files["systems.json"] if profile == "extended" else None)
    report = build(cache, chosen["rules"], chosen["lookup"], options=chosen["options"], audit=audit,
                   objects=source["census.json"], profile=profile)
    return dict(report, intake=meta["intake"]) if "intake" in meta else report      # older reports stay as they are


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("public", help="denominators from the published counts, no game data needed")
    for name, text in (("report", "audit an ingested and converted build"),
                       ("local", "ingest, convert and audit an authorised installation in one step")):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument("--build", type=int, required=True, help="Build number shown on the title screen")
        cmd.add_argument("--root", type=Path, help="defaults to build/sim-data/releases")
        cmd.add_argument("--profile", choices=("catalog", "extended"), default="extended")
        cmd.add_argument("--studio", type=Path, help="audit this existing live-v1 folder instead")
        if name == "report":
            cmd.add_argument("--diagnostic", action="store_true", help="audit the folder of convert --diagnostic")
        if name == "local":
            cmd.add_argument("--game", type=Path, required=True)
            cmd.add_argument("--wheel", type=Path)
    args = cli.parse_args(argv)
    try:
        if args.action == "public":
            print(json.dumps(public(), indent=2, sort_keys=True))
            return
        diagnostic = args.action == "report" and args.diagnostic
        if args.action == "local":
            release.ingest(args.game, args.build, wheel=args.wheel, root=args.root)
            release.compile_release(args.build, root=args.root)
        report = assess(args.build, root=args.root, profile=args.profile, studio=args.studio,
                        diagnostic=diagnostic)
        summary = summarize(report)
        folder = f"coverage-{report['profile']}" + ("-diagnostic" if diagnostic else "")
        release.install(release.home(args.build, args.root) / folder,
                        {"coverage.json": report, "summary.json": summary},
                        dict(schema="ab.release.coverage.v1", build=args.build))
        print(json.dumps(summary, indent=2, sort_keys=True))
    except (KeyError, OSError, ValueError, IndexError, ImportError, AttributeError, TypeError) as exc:
        cli.error(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
