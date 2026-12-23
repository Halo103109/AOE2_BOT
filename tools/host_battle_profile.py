"""Compose the pinned labor and projectile profiles for actual PER/XS diagnostics.

No script edits, fitted weights, rebuilt data cache or modification of either input.
Call host_opening_check.use_sim() before loading a local profile.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math

from tools import host_progress_check as progress
from tools import host_world_check as work


def checked(path, signature):
    data = path.read_bytes()
    if sha256(data).hexdigest() != signature:
        raise ValueError(f"battle input changed: {path.name}")
    return json.loads(data)


def compose(base, labor, combat, siege, technologies):
    """Only the additions and newly disabled entries from combat can override labor."""
    overlay = deepcopy(labor)
    for key, expected in (("types", siege), ("techs", technologies)):
        before = base[key]
        additions = set(combat[key]) - set(before)
        if (not set(before) <= set(labor[key]) or additions != set(expected)
                or additions & set(labor[key])
                or any(combat[key].get(k) != v for k, v in before.items())):
            raise ValueError(f"ambiguous {key} overlay")
        for name in sorted(additions):
            overlay[key][name] = deepcopy(combat[key][name])
    if not (base["civilizations"].keys() == labor["civilizations"].keys() == combat["civilizations"].keys()):
        raise ValueError("civilization sets differ")
    for name, original in base["civilizations"].items():
        before, after = dict(original), dict(combat["civilizations"][name])
        old = set(before.pop("disabled", ()))
        off = set(after.pop("disabled", ()))
        if before != after or not old <= off:
            raise ValueError("combat changed existing civilization rules")
        faction = overlay["civilizations"][name]
        faction["disabled"] = sorted(set(faction.get("disabled", ())) | off)
    for key in (base.keys() | combat.keys()) - {"label", "types", "techs", "civilizations"}:
        if combat.get(key) != base.get(key):
            raise ValueError(f"unexpected combat difference in {key}")
    overlay["label"] += " + projectile combat (uncalibrated)"
    return overlay


def combine(book, settings):
    """Keep elevations, sites and the economy, attach only disjoint modules."""
    result = deepcopy(book)
    systems = result["systems"]
    if set(settings) != {"timing", "projectiles", "battlefield"} or set(settings["battlefield"]) != {"weapons"}:
        raise ValueError("unexpected combat settings")
    field = systems.setdefault("battlefield", {})
    if "weapons" in field or systems.keys() & {"timing", "projectiles"}:
        raise ValueError("combat systems already present")
    field.update(deepcopy(settings["battlefield"]))
    for key in ("timing", "projectiles"):
        systems[key] = deepcopy(settings[key])
    return result


def blast_fields(row):
    radius, level = row["blast_radius"], row["blast_level"]
    if (type(radius) not in (int, float) or not math.isfinite(radius) or radius < 0
            or type(level) is not int or level not in range(256)):
        raise ValueError("invalid blast metadata")
    # Native widths are binary32. All audited widths are multiples of .01.
    scaled = round(radius * 100)
    if abs(radius*100 - scaled) > .001:
        raise ValueError("unknown blast precision")
    return dict(blast_radius100=scaled, blast_level=level)


def bind(index, raw, digest, siege, technologies, settings):
    """Add actual object and research ids, including numeric upgrade lines."""
    source = json.loads(raw)["units"]
    index = deepcopy(index)
    for uid, name in {**siege, 199: "fish_trap"}.items():
        if name in index["types"] or f"id{uid}" in index["unit_keys"]:
            raise ValueError("duplicate object mapping")
        index["types"][name] = dict(id=uid, form_id=uid, production_id=uid, notes=[])
        index["unit_keys"][f"id{uid}"] = name
        if uid != 199:
            del index["excluded_units"][str(uid)]
            index["units"][str(uid)].update(available_in_rules=True, key=name)
    for row in index["lines"].values():
        for unit in row:
            if unit["id"] in siege:
                unit["key"] = siege[unit["id"]]
    for uid, name in technologies.items():
        if name in index["techs"] or f"tech{uid}" in index["tech_keys"]:
            raise ValueError("duplicate technology mapping")
        index["techs"][name] = {"id": uid}
        index["tech_keys"][f"tech{uid}"] = name
        index["research"][str(uid)]["key"] = name
    work.bind_classes(index, raw, digest, frames=True)
    work.bind_inventory(index, raw, digest)
    area = settings["battlefield"]["weapons"]
    for name, spec in index["types"].items():
        entry = source[str(spec["form_id"])]
        if entry["id"] != spec["form_id"]:
            raise ValueError(f"wrong firing form for {name}")
        spec.update(blast_fields(entry))
        radius = area.get(name, {}).get("radius", 0)
        if not math.isclose(radius*100, spec["blast_radius100"], abs_tol=.001):
            raise ValueError(f"wrong combat radius for {name}")
    return index


def extra_fields(index, home):
    """Opt-in observations and conservative prerequisite checks for normal starts."""
    from tools import host_reference

    meta = host_reference.load(home)
    if (meta["rules_sha256"] != index["source_sha256"] or meta["build"] != index["build"]
            or meta["flags"].keys() != index["units"].keys()):
        raise ValueError("reference and world disagree")
    for record in index["types"].values():
        record["hero_flags"] = meta["flags"][str(record["form_id"])]
    index["inventory_resources"] = meta["resources"]
    # 204 is the loaded form of 128 in the pinned build. A cart carrying
    # gold cannot precede the unlocked empty form. No route is created.
    cart = index["units"]["128"]
    if (cart["age"] != 2 or cart["producer_id"] != 84 or "204" in index["units"]
            or "204" in meta["children"]):
        raise ValueError("unreviewed trade cart profile")
    index["inventory_children"] = {**meta["children"], "204": [128]}
    ages = {}
    for key, item in index["research"].items():
        if (not item.get("key") and item["producer_id"] > 0 and item["seconds"] > 0
                and item["required"] and len(item["required"]) == item["required_count"]):
            gate = set(item["required"]) & {101, 102, 103}
            if gate:
                ages[key] = max(gate)-99
    index["inventory_research"] = ages


def components(home, *, reference=False):
    """Verify both original inputs and return data for an in-memory or local export."""
    from sim.rules import Rules
    from tools.sim_combat_profile import SIEGE, TECHS

    source = json.loads((work.RECORDS / "combat-v1.json").read_bytes())
    labor, book = progress.profile(home)
    raw = (home / "rules.json").read_bytes()
    base = checked(home / "catalog-v1/match.rules.json", source["catalog_sha256"])
    index = checked(home / "catalog-v1/lookup.json", source["index_sha256"])
    combat = checked(home / "combat-v1/combat.rules.json", source["rules_sha256"])
    settings = checked(home / "combat-v1/systems.json", source["systems_sha256"])
    if (index["build"] != source["build"] or index["source_sha256"] != source["source_sha256"]
            or source["calibrated"] is not False or Rules.from_dict(combat).fingerprint != source["fingerprint"]):
        raise ValueError("unrecognized combat source")
    overlay = compose(base, labor.rules.export(), combat, SIEGE.values(), TECHS.values())
    rules = Rules.from_dict(overlay)
    index = bind(index, raw, source["source_sha256"], SIEGE, TECHS, settings)
    index["rules_sha256"] = rules.fingerprint
    if reference:
        extra_fields(index, home)
    return rules, index, combine(book, settings)


def profile(home, *, civilizations=None, labels=(), reference=False):
    """Assemble the same data for the headless PER/XS host."""
    from sim.per.host_catalog import Catalog

    rules, index, book = components(home, reference=reference)
    return Catalog(rules, index, civilizations=civilizations, labels=labels), book
