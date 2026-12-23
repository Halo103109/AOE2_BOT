"""Read the few extra script-facing fields absent from the pinned local unit catalog.

Keep the derived table on this computer. Do not package it with a game mod.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from tools import sim_data
from tools import host_world_check as work
from tools.host_battle_profile import blast_fields, checked

SCHEMA = "ab.host.reference.v1"
SUMMARY = work.RECORDS / "host-reference-v1.json"
LOCAL = "host-objects-v1.json"
# The simulation exposes these resource object ids. Class and type must
# agree before a resource is treated as a combat-capable animal.
ANIMALS = {48: 10, 65: 9, 594: 58, 833: 58}
RESOURCES = {53: 5, 59: 7, 66: 32, 102: 8, 349: 15}
# These mounted units spawn a separate dismounted form. Do not interpret
# cosmetic replacements or unrelated blood graphics as playable actors.
DISMOUNT = {1225: 1252, 1254: 1252, 1227: 1253, 1255: 1253}


def extract(game, home):
    pin = sim_data.load(sim_data.PIN)
    coverage = sim_data.load(work.RECORDS / "coverage-v1.json")
    raw = checked(home/"rules.json", coverage["source_sha256"])
    path = game / sim_data.RULES
    digest = pin["inventory"]["files"][sim_data.RULES]
    if pin["build"] != raw["build"] or sim_data.digest(path) != digest:
        raise ValueError("local data file differs from source")
    data = sim_data.read_dat(path, home/"wheels"/sim_data.WHEEL)
    units = data.civs[0].units
    if sim_data.digest(path) != digest:
        raise ValueError("source changed while reading")
    flags = {}
    for k, item in raw["units"].items():
        actor = units[int(k)]
        if (actor is None or actor.id != int(k) or actor.class_ != item["class_id"]
                or actor.creatable is None or type(actor.creatable.hero_mode) is not int
                or actor.creatable.hero_mode not in range(256)):
            raise ValueError(f"missing unit flags for {k}")
        flags[k] = actor.creatable.hero_mode
    resources = {}
    for k, cls in {**ANIMALS, **RESOURCES}.items():
        obj = units[k]
        if (obj.id != k or obj.class_ != cls or bool(obj.type_50) != (k in ANIMALS)
                or obj.type not in ((70,) if k in ANIMALS else (10, 30))):
            raise ValueError(f"unexpected resource type for {k}")
        row = dict(class_id=cls, category=obj.type, speed100=round(100*(obj.speed or 0)))
        if obj.type_50:
            row.update(blast_fields(dict(blast_radius=obj.type_50.blast_width,
                                         blast_level=obj.type_50.blast_attack_level)))
            row["reach100"] = round(100*obj.type_50.max_range)
        resources[str(k)] = row
    children = {}
    for key, child in sorted(DISMOUNT.items()):
        actor, dismounted = units[key], units[child]
        if (actor.class_ != 12 or actor.blood_unit_id != child or dismounted.id != child
                or dismounted.class_ != 6 or dismounted.type != 70 or dismounted.hit_points <= 0):
            raise ValueError(f"unrecognized variant for {key}")
        children.setdefault(str(child), []).append(key)
    return dict(schema=SCHEMA, build=raw["build"], source_sha256=digest,
                rules_sha256=coverage["source_sha256"], flags=flags, resources=resources, children=children)


def summary(doc):
    return dict(schema=SCHEMA, build=doc["build"], source_sha256=doc["source_sha256"],
                rules_sha256=doc["rules_sha256"], flags=len(doc["flags"]), resources=len(doc["resources"]),
                children=len(doc["children"]), digest=sha256(sim_data.encode(doc)).hexdigest())


def load(home):
    record = sim_data.load(SUMMARY)
    doc = checked(home/LOCAL, record["digest"])
    if summary(doc) != record:
        raise ValueError("unexpected local field coverage")
    return doc


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--profiles", type=Path, default=sim_data.WORK)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    doc = extract(args.game, args.profiles)
    totals = summary(doc)
    if SUMMARY.exists() and sim_data.load(SUMMARY) != totals:
        raise ValueError("reference pin changed")
    if args.check:
        if load(args.profiles) != doc:
            raise ValueError("unrepeatable local extraction")
    else:
        with (args.profiles/LOCAL).open("xb") as output:
            output.write(sim_data.encode(doc))
    print(json.dumps(totals, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
