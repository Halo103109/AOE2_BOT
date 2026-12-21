"""Opt-in combat profile from a local catalog. The old training inputs stay read-only."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

from sim import Rules
from tools import sim_catalog as catalog
from tools import sim_catalog_effects as fx
from tools import sim_data as data
from tools import sim_profile as base
from tools.sim_catalog import require

OUTPUT = data.WORK / "combat-v1"
SIEGE = {36: "bombard_cannon", 279: "scorpion", 542: "heavy_scorpion",
         280: "mangonel", 550: "onager", 588: "siege_onager"}
UPGRADES = {542: 239, 550: 257, 588: 320}
TECHS = {93: "ballistics", 437: "thumb_ring", 239: "upgrade_heavy_scorpion",
         257: "upgrade_onager", 320: "upgrade_siege_onager"}
STONES = {280, 550, 588}
BOLTS = {279, 542}
RAMS = {422, 548}
CANNONS = {36, 420, 691}


def _add_siege(cache, doc, details, names):
    """Keep a single primary rock. Satellite fragments are not full-damage copies."""
    require(not (SIEGE.keys() & names.keys() or doc["types"].keys() & set(SIEGE.values())),
            "siege already present")
    names.update(SIEGE)
    for uid, name in SIEGE.items():
        u = base.get(cache["units"], uid)
        require(u["producer_id"] == 49 and u["kind"] == "unit", f"unexpected siege producer {uid}")
        row, detail = base.spec(cache["units"], uid, template={"age": u["age"], "group": "siege"})
        row["producer"] = names[49]
        if uid in STONES:
            require(row["shots"] > 1 and u["secondary_projectile_id"] >= 0,
                    "unrecognized stone volley")
            row["shots"] = 1
            detail["notes"].append("primary_rock_only_no_satellites")
        require(row["shots"] == 1 and row["projectile"] > 0, "expected single projectile")
        if uid in UPGRADES:
            row["requires"] = [TECHS[UPGRADES[uid]]]
        elif uid == 36:
            row["requires"] = ["chemistry"]
        doc["types"][name] = row
        details[name] = detail


def _research(cache, doc, names):
    """Only translate reviewed upgrades, plus projectile lead and Thumb Ring."""
    require(not (doc["techs"].keys() & set(TECHS.values())), "tech already present")
    for tid, name in TECHS.items():
        t = base.get(cache["techs"], tid)
        require(t["producer_id"] in names and t["age"] in (3, 4) and t["time_s"] > 0
                and len(t["required"]) == t["required_count"], "unexpected technology gate")
        row = dict(producer=names[t["producer_id"]], age=t["age"])
        base.production(row, t)
        # Age is a separate gate. The hidden 94 enables the base scorpion line.
        hidden = {94} if tid == 239 else set()
        other = set(t["required"]) - set(catalog.AGE_TECHS) - hidden
        require(other == ({257} if tid == 320 else set()), f"unhandled research gate {tid}")
        if other:
            row["requires"] = [TECHS[i] for i in sorted(other)]
        if tid == 437:
            # Including per-unit corrections. The net reload change for a skirmisher is ~0.
            effects, _ = fx.research(cache, names, doc["types"], tid)
            require(effects.get("effects"), "no Thumb Ring cadence effects")
            row.update(effects)
        doc["techs"][name] = row
    for uid, tid in UPGRADES.items():
        found, _, sources = catalog.upgrade(cache, names, uid)
        require(found == tid, f"unexpected upgrade of {uid}")
        doc["techs"][TECHS[tid]]["conversions"] = [[names[s], names[uid]] for s in sources]


def _availability(doc, lookup):
    for civ, cfg in doc["civilizations"].items():
        info = lookup["civilizations"][civ]
        units, techs = set(info["visible_units"]), set(info["visible_techs"])
        off = set(cfg.get("disabled", []))
        off.update(name for uid, name in SIEGE.items() if uid not in units)
        off.update(TECHS[tid] for tid in (93, 437) if tid not in techs)
        for uid, tid in UPGRADES.items():
            if uid not in units:
                off.add(TECHS[tid])
        age, blocked = catalog.reachable(doc["types"], doc["techs"], off, cfg.get("replacements"))
        require(age == 4, f"unreachable age for {civ}")
        cfg["disabled"] = sorted(off | set(blocked))


def _selectors(cache):
    lead = {}
    for op, target, group, attr, value in fx.commands(cache, 93):
        require((op, group, attr) == (0, -1, 19) and value in (1, 3)
                and lead.get(target, value) == value,
                "unexpected Ballistics command")
        lead[target] = int(value)
    accuracy = set()
    for op, target, group, attr, value in fx.commands(cache, 437):
        if (op, attr) == (5, 10):
            continue  # already applied to reload
        require((op, target, attr, value) == (0, -1, 11, 100), "unexpected Thumb Ring command")
        accuracy.add(group)
    require(lead and accuracy, "missing projectile technology commands")
    return lead, accuracy


def _weapon(u, lead, accuracy, notes, spread):
    """Names and translated radii are local. Geometry choices are explicit approximations."""
    uid = u["id"]
    cfg = dict(mode="line", spread=spread, incidental=0.5)
    projectile = u["projectile_id"]
    if projectile < 0:
        projectile = u["secondary_projectile_id"]
        notes.append("secondary_projectile_proxy")
    if lead.get(projectile) == 1:
        cfg["lead_tech"] = TECHS[93]
    elif projectile in lead:
        notes.append("tracking_mode_3_not_applied")
    if u["class_id"] in accuracy:
        cfg["accuracy_tech"] = TECHS[437]
    if uid in BOLTS:
        cfg.update(mode="pierce", extension=1.0)
        notes.append("uncalibrated_pierce_extension_and_damage")
    if uid in CANNONS or uid in STONES:
        cfg.update(mode="ground", incidental=1.0)
    return cfg


def _blast(u):
    uid, radius = u["id"], fx.value(u["blast_radius"])
    require(uid in RAMS | STONES | CANNONS and radius > 0, "unreviewed area weapon")
    if uid in RAMS:
        return dict(radius=radius, distance="edge", target_groups=["structures"], falloff="linear")
    row = dict(radius=radius, distance="edge", on_miss="splash", falloff="linear")
    if uid in STONES or uid == 36:
        row.update(friendly_fire="all", friendly_scale=1.0)
    return row

def convert(cache, source, index, *, spread=.75):
    """New documents only. Refuse mismatched builds, source statistics or aliases."""
    require(type(spread) in (float, int) and 0 < spread <= 10, "invalid experimental scatter radius")
    require(index["schema"] == "sim.catalog.index.v1" and index["build"] == cache["build"]
            and base.checksum(cache) == index["source_sha256"]
            and base.checksum(source) == index["rules_sha256"], "mixed source and catalog")
    doc, details = deepcopy(source), deepcopy(index["types"])
    require(set(doc["types"]) == set(details), "incomplete catalog metadata")
    names = {item["id"]: name for name, item in details.items()}
    require(len(names) == len(details) and all(index["unit_keys"][f"id{uid}"] == name
                                               for uid, name in names.items()), "inconsistent unit keys")
    _add_siege(cache, doc, details, names)
    _research(cache, doc, names)
    _availability(doc, index)
    doc["label"] = f"Build {cache['build']} / combat-v1 / partial, uncalibrated"
    lead, accuracy = _selectors(cache)
    projectiles, area, audit = {}, {}, {}
    for name, unit in sorted(doc["types"].items()):
        if not unit.get("attack"):
            continue
        detail = details[name]
        u = base.get(cache["units"], detail["form_id"])
        require(unit["reload"] == fx.value(u["reload_s"]), f"unexpected reload for {name}")
        delay = u["attack_delay_s"]
        require(unit["windup"] == fx.value(delay or 0), f"unexpected delay for {name}")
        status = "unknown" if delay is None else "explicit_zero" if delay == 0 else "nonzero"
        notes = list(detail["notes"])
        if unit["projectile"] > 0:
            projectiles[name] = _weapon(u, lead, accuracy, notes, spread)
        if u["blast_radius"] > 0:
            area[name] = _blast(u)
            if "splash_omitted" in notes:
                notes.remove("splash_omitted")
            notes.append("uncalibrated_blast_filter_falloff_and_friendly_fire")
        audit[name] = dict(form_id=detail["form_id"], attack_delay=status, notes=sorted(set(notes)))
    require(set(area) == {names[i] for i in STONES | CANNONS | RAMS}, "missing area coverage")
    systems = {"timing": {}, "projectiles": {"default": None, "weapons": projectiles},
               "battlefield": {"weapons": area}}
    rules = Rules.from_dict(doc)
    require(Rules.from_dict(rules.export()).fingerprint == rules.fingerprint, "lossy rules")
    meta = dict(schema="sim.combat.local.v1", build=cache["build"], calibrated=False,
                source_sha256=base.checksum(cache), catalog_sha256=base.checksum(source),
                index_sha256=base.checksum(index), systems_sha256=base.checksum(systems),
                rules_sha256=base.checksum(doc), fingerprint=rules.fingerprint,
                assumptions=["scatter_and_incidental_damage_unmeasured", "zero_for_unknown_windup",
                             "no_siege_civ_or_blacksmith_effects_on_added_types",
                             "no_special_projectile_effects_or_secondary_fragments",
                             "continuous_fire_and_crew_are_proxies", "no_automatic_aura_inference"],
                types=audit, excluded={k: reason for k, reason in index["excluded_units"].items()
                                       if int(k) not in SIEGE})
    return doc, systems, meta


def coverage(doc, systems, meta):
    weapons = systems["projectiles"]["weapons"]
    return dict(build=meta["build"], calibrated=meta["calibrated"], types=len(doc["types"]),
                attacking_types=len(meta["types"]), techs=len(doc["techs"]),
                civilizations=len(doc["civilizations"]),
                delay={key: sum(v["attack_delay"] == key for v in meta["types"].values())
                       for key in ("nonzero", "explicit_zero", "unknown")},
                projectiles={m: sum(v["mode"] == m for v in weapons.values())
                             for m in ("line", "pierce", "ground")},
                splash=len(systems["battlefield"]["weapons"]),
                ballistics=sum("lead_tech" in v for v in weapons.values()),
                thumb_ring=sum("accuracy_tech" in v for v in weapons.values()),
                excluded=len(meta["excluded"]),
                **{k: v for k, v in meta.items() if k.endswith("_sha256") or k == "fingerprint"})


def publish(folder, doc, systems, meta, *, check=False):
    out = catalog.destination(folder)
    if not check:
        out.mkdir(parents=True, exist_ok=True)
    for filename, record in (("combat.rules.json", doc), ("systems.json", systems), ("audit.json", meta)):
        catalog.check_or_create(out / filename, data.encode(record), check)
    require(Rules.load(out / "combat.rules.json").fingerprint == meta["fingerprint"], "load mismatch")
    return coverage(doc, systems, meta)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=data.LOCAL_RULES)
    p.add_argument("--catalog", type=Path, default=catalog.DEFAULT)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--spread", type=float, default=.75, help="experimental scatter radius in tiles")
    p.add_argument("--check", action="store_true", help="compare without writing")
    args = p.parse_args(argv)
    try:
        files = convert(data.load(args.cache), data.load(args.catalog / "match.rules.json"),
                        data.load(args.catalog / "lookup.json"), spread=args.spread)
        report = publish(args.output, *files, check=args.check)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
