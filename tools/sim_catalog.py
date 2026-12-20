"""Compile one standalone match rules file and a separate local provenance and lookup index."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

from sim import Rules
from sim.civilizations import derive
from tools import sim_catalog_effects as fx
from tools import sim_data as data
from tools import sim_profile as base

DEFAULT = data.WORK / "catalog-v1"
PUBLIC = data.ROOT / "experiments/catalog/coverage-v1.json"
AGE_TECHS = {101: 2, 102: 3, 103: 4}
AGE_GATES = {
    101: (["mill", "folwark", "lumber_camp", "mining_camp", "barracks", "dock"], ["settlement"]),
    102: (["range", "smith", "stable", "market"], []),
    103: (["workshop", "monastery", "fortified_church", "university"], ["castle", "krepost"]),
}
BUILDING_UPGRADES = {234: 140, 235: 63, 155: 194}
EXTRA_TYPES = {
    5: "hand_cannoneer", 21: "war_galley", 39: "cavalry_archer", 72: "palisade", 75: "man_at_arms",
    77: "long_swordsman", 104: "monastery", 155: "fortified_wall", 209: "university", 234: "guard_tower",
    235: "keep", 276: "wonder", 283: "cavalier", 329: "camel", 330: "heavy_camel", 359: "halberdier",
    422: "capped_ram", 441: "hussar", 442: "galleon", 473: "two_handed_swordsman",
    474: "heavy_cavalry_archer", 492: "arbalester", 532: "fast_fire_ship", 546: "light_cavalry",
    548: "siege_ram", 567: "champion", 569: "paladin", 598: "outpost", 691: "elite_cannon_galleon",
    751: "eagle_scout", 752: "elite_eagle_warrior", 753: "eagle_warrior", 1103: "fire_galley",
    1251: "krepost", 1370: "steppe_lancer", 1372: "elite_steppe_lancer", 1734: "folwark",
    1806: "fortified_church", 2556: "settlement",
}
UNIT_KEYS = {v: k for k, v in base.ALIASES.items()} | EXTRA_TYPES
RESEARCH = {
    8: "town_watch", 12: "crop_rotation", 13: "heavy_plow", 14: "horse_collar", 22: "loom",
    39: "husbandry", 47: "chemistry", 50: "masonry", 51: "architecture", 55: "gold_mining",
    65: "gillnets", 68: "iron_casting", 74: "scale_mail", 75: "blast_furnace", 76: "chain_mail",
    77: "plate_mail", 80: "plate_barding", 82: "chain_barding", 182: "gold_shaft_mining",
    200: "bodkin_arrow", 201: "bracer", 202: "double_bit_axe", 203: "bow_saw",
    211: "padded_archer_armor", 212: "leather_archer_armor", 213: "wheelbarrow", 215: "squires",
    219: "ring_archer_armor", 221: "two_man_saw", 249: "hand_cart", 278: "stone_mining",
    279: "stone_shaft_mining", 280: "town_patrol", 315: "conscription", 373: "shipwright",
    374: "careening", 375: "dry_dock", 379: "hoardings", 435: "bloodlines",
    906: "fishing_lines", 907: "carvel_hull", 908: "clinker_construction",
}
TECH_KEYS = {v: k for k, v in base.TECHS.items()} | RESEARCH | {
    34: "medium_warships", 35: "heavy_warships", 63: "upgrade_keep", 140: "upgrade_guard_tower",
    194: "upgrade_wall", 209: "upgrade_cavalier", 222: "upgrade_men_at_arms",
    237: "upgrade_arbalester", 254: "upgrade_light_cavalry", 265: "upgrade_paladin",
    428: "upgrade_hussar", 429: "upgrade_halberdier",
}
ACTIVE_RESEARCH = set(RESEARCH) | set(base.TECHS.values()) - {98, 100, 197}
SPECIAL = {422: "siege", 548: "siege", 532: "ship", 1103: "ship", 691: "ship",
           1734: "building", 1806: "building", 2556: "building"}
DROP_ROLES = {1734: ["food"], 2556: ["food", "wood", "gold", "stone"]}
UNSUPPORTED = {759, 761, 886, 887, 1699, 1755, 1660, 1661, 1786, 1787, 1788}
FORM_IDS = {35: 1258, 293: 83}
RESERVED = {
    17: "trade_ship", 125: "monk", 128: "trade_cart", 279: "scorpion", 280: "mangonel",
    331: "trebuchet", 487: "gate", 792: "palisade_gate", 1808: "mule_cart", 1889: "pasture",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def candidates(cache):
    return {entry["id"] for civ in cache["civs"].values() for entry in civ["entries"]
            if entry["kind"] != "tech"}


def select(cache):
    selected, skipped = {}, {}
    for uid in sorted(candidates(cache)):
        u = base.get(cache["units"], uid)
        if uid in UNSUPPORTED:
            skipped[uid] = "conditional_unlock_or_alternate_site"
        elif uid in (1258, 621):
            skipped[uid] = "canonical_form"
        elif uid not in SPECIAL and uid not in UNIT_KEYS and (reason := base.exclusion(u)):
            skipped[uid] = reason
        else:
            selected[uid] = UNIT_KEYS.get(uid, f"id{uid}")
    selected[35] = "ram"
    require(len(selected) == len(set(selected.values())), "duplicate unit key")
    for uid, name in list(selected.items()):
        u = base.get(cache["units"], uid)
        if u["kind"] != "building" and u["producer_id"] not in selected:
            del selected[uid]
            skipped[uid] = "unsupported_producer"
    require(set(base.ALIASES.values()) <= selected.keys(), "missing reference types")
    return selected, skipped


def unit_spec(cache, uid, names, reference):
    units, key = cache["units"], names[uid]
    u = base.get(units, uid)
    template = reference["types"].get(key, {})
    fields = {k: template[k] for k in ("accepts", "gathers", "group") if k in template}
    fields.setdefault("group", SPECIAL.get(uid, base.GROUP.get(uid)))
    require(fields["group"], f"unreviewed type {uid}")
    fields["age"] = 3 if uid == 109 else u["age"]
    notes = []
    if uid in (532, 1103):
        units = dict(units, **{str(uid): dict(u, accuracy=100)})
        notes.append("continuous_stream_as_one_aimed_projectile")
    if uid == 691:
        units = dict(units, **{str(uid): dict(u, projectiles=1)})
        notes.append("one_cannonball_assumed")
    if uid in (422, 548, 691):
        notes.append("splash_omitted")
    if uid in DROP_ROLES:
        fields["accepts"] = DROP_ROLES[uid]
        notes.append("stationary_dropoff_only")
    row, detail = base.spec(units, uid, age=1 if uid == 109 else u["age"], template=fields)
    if uid == 1806:
        speed = u["secondary_projectile_speed"]
        require(u["projectile_id"] == -1 and speed and speed > 0 and row["garrison"] > 0,
                "unexpected fortified church weapon")
        row.update(needs_crew=True, projectile=fx.value(speed))
        notes.append("fortified_church_crew_proxy")
    if uid == 276:
        notes.append("building_only_no_victory_rule")
    if u["kind"] != "building":
        row["producer"] = names[u["producer_id"]]
        if len(u["train_locations"]) > 1:
            notes.append("first_producer_only")
    elif uid in (50, 84):
        row["requires_any"] = ["mill", "folwark", "settlement"]
    elif uid in (87, 101):
        row["requires"] = ["barracks"]
    if uid in (5, 420, 691):
        row["requires"] = ["chemistry"]
    detail["notes"].extend(notes)
    return row, detail


def age_forms(cache, names, specs, details):
    patches = defaultdict(dict)
    for uid, key in names.items():
        u = base.get(cache["units"], uid)
        if not u.get("age_variants"):
            continue
        first = 1 if uid == 109 else u["age"]
        prior = specs[key]
        for age in range(first + 1, 5):
            fresh, form = base.spec(cache["units"], uid, age=age, template={"group": "building"})
            require((fresh["footprint"], fresh["medium"]) == (prior["footprint"], prior["medium"]),
                    "incompatible age variant")
            delta = {k: fx.value(fresh[k] - prior[k]) for k in
                     ("hp", "armor", "shield", "attack", "reach", "sight", "seconds", "housing")
                     if k in fresh and k in prior and fresh[k] != prior[k]}
            if delta:
                patches[age][key] = dict(add=delta)
            details[key].setdefault("age_forms", {})[str(age)] = form["form_id"]
            prior = fresh
    return {age: fx.compact(rows) for age, rows in patches.items()}


def upgrade(cache, names, uid):
    """Require a visible target and a matching upgrade command. Never infer by English name."""
    if uid in BUILDING_UPGRADES:
        tid = BUILDING_UPGRADES[uid]
        via = [tid]
    else:
        link = cache["triggers"].get(str(uid))
        if link is None:
            return None
        require(link["relation"] == "upgrade" and link["via"], f"unsupported trigger {uid}")
        tid, via = link["trigger"], list(link["via"])
        trigger = base.get(cache["techs"], tid)
        if trigger["producer_id"] == -1:
            require(trigger["required_count"] == len(trigger["required"]) == 1, "ambiguous shadow research")
            tid = trigger["required"][0]
            via.insert(0, tid)
    sources = {a for op, a, b, _, _ in fx.commands(cache, via[-1]) if op == 3 and b == uid and a in names}
    require(sources and uid not in sources, f"no supported source for {uid}")
    return tid, via, sorted(sources)


def upgrades(cache, names, specs):
    grouped, links = defaultdict(dict), {}
    for uid, key in names.items():
        found = upgrade(cache, names, uid)
        if found is None:
            continue
        tid, via, sources = found
        for src in sources:
            require(src not in grouped[tid], f"ambiguous conversion in {tid}")
            grouped[tid][src] = uid
        links[uid] = dict(tech=tid, via=via, sources=sources)
        specs[key].setdefault("requires", []).append(TECH_KEYS.get(tid, f"tech{tid}"))
    return dict(grouped), links


def research(cache, names, specs, changes, forms):
    techs, index = {}, {}
    ids = sorted(ACTIVE_RESEARCH | changes.keys())
    keys = {i: TECH_KEYS.get(i, f"tech{i}") for i in ids}
    require(len(set(keys.values())) == len(ids), "duplicate research key")
    for tid in ids:
        t = base.get(cache["techs"], tid)
        require(t["time_s"] and t["time_s"] > 0 and t["producer_id"] in names and t["age"] in range(1, 5),
                f"invalid research location or age on {tid}")
        row = dict(producer=names[t["producer_id"]], age=t["age"])
        base.production(row, t)
        deps = [keys[k] for k in t["required"] if k in keys and k not in AGE_TECHS]
        if deps:
            row["requires"] = deps
        notes = dict(id=tid, required_ids=t["required"], required_count=t["required_count"])
        if tid in AGE_TECHS:
            age = AGE_TECHS[tid]
            choices, exceptions = AGE_GATES[tid]
            row.update(new_age=age, requires_any=choices, min_required=2)
            if exceptions:
                row["bypass_any"] = exceptions
            extras, notes["skipped"] = fx.research(cache, names, specs, tid)
            row["effects"] = forms.get(age, []) + extras.get("effects", [])
        elif tid in changes:
            pairs = [[names[a], names[b]] for a, b in sorted(changes[tid].items())]
            if len(pairs) == 1:
                row["convert"] = pairs[0]
            else:
                row["conversions"] = pairs
            notes["conversion_only"] = True
        else:
            extra, notes["skipped"] = fx.research(cache, names, specs, tid)
            require(extra, f"technology has no supported effects {tid}")
            row.update(extra)
        techs[keys[tid]], index[keys[tid]] = row, notes
    return techs, keys, index


def local_keys(names, cache):
    """Keep old Arena idNNN lookups, including age-specific structure and stack forms."""
    aliases = dict(names)
    for uid in names:
        for variant in cache["units"][str(uid)].get("age_variants", {}).values():
            aliases[variant] = names[uid]
    aliases.update({293: names[83], 1258: names[35], 621: names[109]})
    for variant in cache["units"]["621"].get("age_variants", {}).values():
        aliases[variant] = names[109]
    return aliases


def extra_producers(cache, names, techs, keys):
    """Add an alternate site only if its introduction cannot leak a civilization-specific option."""
    locations = defaultdict(set)
    for c in cache["civs"].values():
        for e in c["entries"]:
            if e["kind"] == "tech" and e["id"] in keys:
                locations[e["id"], e["building_id"]].add(c["id"])
    notes = []
    for (tid, building), observed in sorted(locations.items()):
        row = techs[keys[tid]]
        if names.get(building) == row["producer"]:
            continue
        reason = None
        for c in cache["civs"].values():
            if c["id"] in observed:
                continue
            items = {(e["kind"], e["id"]) for e in c["entries"]}
            if ("building", building) in items and ("tech", tid) in items:
                reason = "civilization_specific_only"
        raw = base.get(cache["techs"], tid)
        times = dict(raw["research_locations"])
        if building not in names:
            reason = "unsupported_site"
        elif building in times and times[building] != row["seconds"]:
            reason = "location_specific_duration"
        elif building not in times and building != 1734:
            reason = "unverified_location"
        if reason is None:
            row.setdefault("producers", []).append(names[building])
        notes.append(dict(tech=tid, site=building, civs=sorted(observed), reason=reason,
                          inherited_time=building not in times))
    return notes


def reachable(specs, techs, disabled=(), replacements=None):
    """Monotone static reachability. Starts with a completed TC and a worker. No economy or AI."""
    available = {"town_center", "villager"}
    age = 1
    rows = specs | techs
    disabled = set(disabled)
    replacements = replacements or {}
    require(available <= rows.keys() - disabled, "unavailable standard starting objects")
    while True:
        before = len(available)
        for name, row in rows.items():
            if name in disabled or name in available or row.get("age", 1) > age:
                continue
            if row.get("producer"):
                sites = [row["producer"], *row.get("producers", [])]
                if not any(replacements.get(k, k) in available for k in sites):
                    continue
            if set(row.get("requires", ())) - available:
                continue
            options = row.get("requires_any", ())
            if (options and not set(row.get("bypass_any", ())) & available
                    and len(set(options) & available) < row.get("min_required", 1)):
                continue
            available.add(name)
            age = max(age, row.get("new_age", 0))
        if before == len(available):
            return age, sorted(rows.keys() - disabled - available)


def civilizations(cache, names, specs, techs, keys, changes):
    runtime, diagnostics = {}, {}
    patches, rates, bonus_index = fx.passive(cache, names, specs)
    for c in cache["civs"].values():
        cid, key = c["id"], c["tree"].lower()
        require(key not in runtime and key.isascii() and key.isalpha(), "duplicate or invalid civilization")
        visible = {e["id"] for e in c["entries"] if e["kind"] != "tech"}
        researches = {e["id"] for e in c["entries"] if e["kind"] == "tech"}
        available = {k for i, k in names.items() if FORM_IDS.get(i, i) in visible}
        for tid, pairs in changes.items():
            if any(names[target] in available and names[src] in available for src, target in pairs.items()):
                researches.add(tid)
            else:
                researches.discard(tid)
        available.update(keys[t] for t in researches if t in keys)
        require({keys[t] for t in AGE_TECHS} <= available, "civilization missing standard age research")
        replacements = {}
        if 104 not in visible and 1806 in visible:
            replacements["monastery"] = "fortified_church"
        disabled = (specs.keys() | techs.keys()) - available
        age, unreachable = reachable(specs, techs, disabled, replacements)
        require(age == 4, f"unreachable age research for {key}")
        effects = patches[cid] + fx.civ_research(cache, c, keys, techs)
        entry = dict(label=c["name"], disabled=sorted(disabled | set(unreachable)),
                     effects=effects, rates=rates[cid])
        if replacements:
            entry["replacements"] = replacements
        if 70 not in visible:
            commands = cache["effects"][str(c["tree_effect_id"])]
            require(any(o == 1 and a == 4 and b == 1 and v >= 200 for o, a, b, _, v in commands),
                    "missing housing mechanic")
            entry["free_housing"] = True
        runtime[key] = entry
        diagnostics[key] = dict(id=cid, tree=c["tree"], team_effect=c["team_effect_id"],
                                pruned_unreachable=unreachable, age_reachable=age, entries=c["entries"],
                                tech_tree_effect=c["tree_effect_id"], visible_units=sorted(visible),
                                visible_techs=sorted({e["id"] for e in c["entries"] if e["kind"] == "tech"}),
                                unhandled_buildings=sorted(i for i in visible if i not in names
                                                           and i != 621 and cache["units"][str(i)]["kind"] == "building"))
    return runtime, diagnostics, bonus_index


def convert(cache, reference):
    names, excluded = select(cache)
    reference = {
        "types": {k: {f: row[f] for f in ("accepts", "gathers", "group") if f in row}
                  for k, row in reference["types"].items() if k in base.ALIASES},
        "rates": reference["rates"], "supplies": {"farm": reference["supplies"]["farm"]},
    }
    require(set(reference["types"]) == set(base.ALIASES), "incomplete reference alias set")
    result = dict(schema="sim.rules.v1", label=f"Build {cache['build']} / catalog-v1 / partial, uncalibrated",
                  types={})
    specs, details = result["types"], {}
    for uid, key in names.items():
        specs[key], details[key] = unit_spec(cache, uid, names, reference)
    forms = age_forms(cache, names, specs, details)
    changes, links = upgrades(cache, names, specs)
    techs, keys, tech_index = research(cache, names, specs, changes, forms)
    locations = extra_producers(cache, names, techs, keys)
    require(reachable(specs, techs) == (4, []), "unreachable generic catalog entry")
    civs, civ_index, bonus_index = civilizations(cache, names, specs, techs, keys, changes)
    result.update(techs=techs, civilizations=civs, rates=deepcopy(reference["rates"]),
                  supplies=deepcopy(reference["supplies"]))
    aliases = local_keys(names, cache)
    line_index = {line: [dict(id=i, key=aliases.get(i)) for i in chain] for line, chain in cache["lines"].items()}
    index = dict(schema="sim.catalog.index.v1", build=cache["build"], calibrated=False,
                 source_sha256=base.checksum(cache), reference_sha256=base.checksum(reference),
                 rules_sha256=base.checksum(result), types=details, techs=tech_index,
                 unit_keys={f"id{i}": key for i, key in aliases.items()},
                 legacy_types={k: names[i] for k, i in base.ALIASES.items()},
                 legacy_techs={k: keys[i] for k, i in base.TECHS.items()},
                 tech_keys={f"tech{i}": key for i, key in keys.items()},
                 lines=line_index, linked_upgrades={str(i): link for i, link in links.items()},
                 triggers=cache["triggers"], alternate_producers=locations,
                 excluded_units={str(k): v for k, v in excluded.items()}, civilizations=civ_index,
                 passive_bonus_index=bonus_index)
    index["units"] = {
        k: dict(key=aliases.get(u["id"]), reserved_key=RESERVED.get(u["id"]), name=u["name"],
                name_zh=u["name_zh"], kind=u["kind"], age=u["age"], other_form_of=u.get("other_form_of"),
                producer_id=u["producer_id"], train_locations=u["train_locations"],
                source_of_build_gate=u["built_tech_id"], available_in_rules=u["id"] in names)
        for k, u in cache["units"].items()
    }
    index["research"] = {
        k: dict(key=keys.get(t["id"]), name=t["name"], name_zh=t["name_zh"], age=t["age"],
                civ_id=t["civ_id"], producer_id=t["producer_id"], locations=t["research_locations"],
                required=t["required"], required_count=t["required_count"], effect_id=t["effect_id"],
                seconds=t["time_s"], cost=t["cost"])
        for k, t in cache["techs"].items()
    }
    return json.loads(data.encode(result)), index


def validate(doc, index):
    """Functional checks only. No matches, AI controller, training or installed game required."""
    require(base.checksum(doc) == index["rules_sha256"], "catalog checksum mismatch")
    rules = Rules.from_dict(doc)
    restored = Rules.from_dict(json.loads(data.encode(rules.export())))
    require(restored.fingerprint == rules.fingerprint, "lossy simulation round-trip")
    require(set(index["unit_keys"].values()) == set(rules.types), "incomplete unit lookup")
    require(set(index["tech_keys"].values()) == set(rules.techs), "incomplete research lookup")
    for scope, entries in (("types", rules.types), ("techs", rules.techs)):
        for key in entries:
            item = entries[key]
            for site in ((item.producer,) if item.producer else ()) + item.producers:
                require(rules.types[site].footprint, f"non-building production site for {key}")
            require(key not in item.requires, f"self-requiring {scope} entry")
    names = [k for _, k in sorted((t.new_age, k) for k, t in rules.techs.items() if t.new_age)]
    require([rules.techs[k].new_age for k in names] == [2, 3, 4], "incomplete age chain")
    for key, civ in rules.civilizations.items():
        require(reachable(doc["types"], doc["techs"], civ.disabled, dict(civ.replacements)) == (4, []),
                f"unreachable active nodes for {key}")
        # Compose all three age modifiers over the same civilization, including cost rounding.
        derive(rules, key, names)
    return rules


def coverage(doc, index):
    """No original names, civilization rosters, price tables or DAT commands in this public file."""
    types, techs, civs = doc["types"], doc["techs"], doc["civilizations"]
    lines = list(index["lines"].values())
    unresolved = index["excluded_units"]
    return dict(
        schema="sim.catalog.coverage.v1", source_build=index["build"],
        rules_sha256=index["rules_sha256"], index_sha256=base.checksum(index),
        source_sha256=index["source_sha256"], calibrated=False, native_trials=0, training_updates=0,
        objects=dict(source_forms=len(index["units"]), runtime=len(types),
                     buildings=sum(bool(s.get("footprint")) for s in types.values()),
                     mobile_water=sum(not s.get("footprint") and s["medium"] == "water" for s in types.values()),
                     id_aliases=len(index["unit_keys"]), retained_names=len(index["legacy_types"]),
                     notes=dict(Counter(n for row in index["types"].values() for n in row["notes"])),
                     indexed_exclusions=dict(Counter(unresolved.values()))),
        research=dict(source_including_hidden=len(index["research"]), runtime=len(techs),
                      retained_names=len(index["legacy_techs"]), source_triggers=len(index["triggers"]),
                      conversions=sum(bool(t.get("convert") or t.get("conversions")) for t in techs.values()),
                      converted_targets=len(index["linked_upgrades"]),
                      multi_conversion=sum(len(t.get("conversions", ())) > 1 for t in techs.values()),
                      rates=sum(bool(t.get("rates")) for t in techs.values()),
                      supply_bonuses=sum(bool(t.get("supplies")) for t in techs.values()),
                      additional_sites=sum(bool(t.get("producers")) for t in techs.values())),
        lines=dict(indexed=len(lines), all_forms_named=sum(all(e["key"] for e in line) for line in lines),
                   some_form_named=sum(any(e["key"] for e in line) for line in lines)),
        civilizations=dict(indexed=len(civs), derived_through_age_four=len(civs),
                           with_partial_modifiers=sum(bool(c["effects"] or c["rates"]) for c in civs.values()),
                           with_housing_override=sum(bool(c.get("free_housing")) for c in civs.values()),
                           with_replacements=sum(bool(c.get("replacements")) for c in civs.values()),
                           alternate_sites=sum(len(e["civs"]) for e in index["alternate_producers"] if not e["reason"]),
                           unreachable_pruned=sum(len(c["pruned_unreachable"]) for c in index["civilizations"].values()),
                           complete_bonuses=False, team_effects=False),
    )


def destination(folder):
    """Keep generated game-derived files in the ignored sim-data tree."""
    out = folder.resolve()
    root = data.WORK.resolve()
    require(root == data.WORK and out != root and out.is_relative_to(root), "output must be below build/sim-data/")
    return out


def check_or_create(path, raw, check):
    if not check and not path.exists():
        with path.open("xb") as target:
            target.write(raw)
    require(path.resolve() == path and path.read_bytes() == raw,
            f"{path.name} differs from fresh conversion, choose a new output folder")


def publish(folder, doc, index, *, check=False, summary=False):
    folder = destination(folder)
    rules = validate(doc, index)
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, payload in (("match.rules.json", doc), ("lookup.json", index)):
        check_or_create(folder / name, data.encode(payload), check)
    loaded = Rules.load(folder / "match.rules.json")
    require(loaded.fingerprint == rules.fingerprint, "file load changes fingerprint")
    report = coverage(doc, index)
    if summary:
        require(folder == DEFAULT and PUBLIC.resolve() == PUBLIC, "summary only supports the default catalog")
        if not check:
            PUBLIC.parent.mkdir(parents=True, exist_ok=True)
        if PUBLIC.exists():
            require(data.load(PUBLIC) == report, "published coverage changed")
        else:
            check_or_create(PUBLIC, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(), check)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=data.LOCAL_RULES)
    parser.add_argument("--reference", type=Path, default=base.REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="compare existing files without writing")
    parser.add_argument("--summary", action="store_true", help="also verify or create the public count summary")
    args = parser.parse_args(argv)
    try:
        output = destination(args.output)
        cache = data.load(args.source)
        data.checked(cache, data.load(data.PIN), data.load(data.BASELINE))
        doc, index = convert(cache, data.load(args.reference))
        report = publish(output, doc, index, check=args.check, summary=args.summary)
        print(json.dumps(dict(objects=report["objects"]["runtime"], research=report["research"]["runtime"],
                              civilizations=report["civilizations"]["indexed"], sha256=report["rules_sha256"])))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
