"""Independently reconcile normalized match parameters with the pinned local DAT extract.

Only counts, limitations and fingerprints may leave the local data directory.
Run from the project root with python -m tools.sim_numeric_audit.
"""
from __future__ import annotations

import argparse
from collections import Counter

from sim import Rules
from sim.civilizations import derive
from sim.rules import RESOURCES
from tools import sim_catalog, sim_data, sim_profile

SUMMARY = sim_catalog.PUBLIC.with_name("numeric-audit-v1.json")
DAT_IDS = {"food": 0, "wood": 1, "stone": 2, "gold": 3}
SAMPLE_FIELDS = ("hp", "attack", "armor", "shield", "cost", "seconds", "sight", "speed")


def vector(entries):
    """Combine repeated entries and retain explicit zero classes."""
    result = Counter()
    for key, amount in entries:
        result[key] += amount
    return dict(result)


def price(source):
    by_id = vector((code, amount) for code, amount, _ in source["cost_entries"] if code < 4)
    if any((code not in range(5) or (code < 4 and flag != 1)) and amount
           for code, amount, flag in source["cost_entries"]):
        raise ValueError("unsupported cost entry or flag")
    return tuple(by_id.get(DAT_IDS[k], 0) for k in RESOURCES)


class Comparison:
    def __init__(self):
        self.checked = Counter()
        self.exceptions = Counter()

    def equal(self, name, key, actual, expected):
        if actual != expected:
            raise ValueError(f"{name}: mismatch in {key}")
        self.checked[key] += 1

    def proxy(self, key):
        self.exceptions[key] += 1

    def production(self, name, spec, source, producer=None):
        self.equal(name, "cost", spec.cost, price(source))
        self.equal(name, "seconds", spec.seconds, source["time_s"])
        if producer is not None:
            self.equal(name, "producer", spec.producer, producer)

    def weapon(self, name, spec, source, notes):
        classes = vector(source["attack_entries"])
        self.equal(name, "attacks", dict(spec.attacks), classes)
        self.equal(name, "attack", spec.attack, source["displayed_attack"] if classes else 0)
        if not classes:
            return
        self.equal(name, "reach", spec.reach, round(source["range"], 6))
        self.equal(name, "minimum", spec.minimum, round(source["min_range"], 6))
        self.equal(name, "reload", spec.reload, round(source["reload_s"], 6))
        if source["attack_delay_s"] is None:
            if "no_animation_delay_assumed_zero" not in notes or spec.windup != 0:
                raise ValueError("unexplained windup")
            self.proxy("absent_delay")
        else:
            self.equal(name, "windup", spec.windup, round(source["attack_delay_s"], 6))
        if source["projectile_id"] >= 0:
            self.equal(name, "projectile", spec.projectile, round(source["projectile_speed"], 6))
        elif spec.needs_crew:
            self.equal(name, "secondary_speed", spec.projectile, round(source["secondary_projectile_speed"], 6))
            self.proxy("crew_fire")
        else:
            self.equal(name, "melee", spec.projectile, 0)
        if {"fire_stream_as_one_aimed_projectile", "continuous_stream_as_one_aimed_projectile"} & notes:
            if spec.accuracy != 1:
                raise ValueError("invalid stream proxy")
            self.proxy("continuous_fire")
        else:
            self.equal(name, "accuracy", spec.accuracy, source["accuracy"] / 100)
        if "one_cannonball_assumed" in notes:
            if spec.shots != 1:
                raise ValueError("invalid salvo proxy")
            self.proxy("single_projectile")
        else:
            self.equal(name, "shots", spec.shots, source["projectiles"])

    def form(self, name, spec, source):
        armor = vector(source["armor_entries"])
        self.equal(name, "hp", spec.hp, source["hp"])
        self.equal(name, "sight", spec.sight, round(source["los"], 6))
        self.equal(name, "armor", spec.armor, armor.get(4, 0))
        self.equal(name, "shield", spec.shield, armor.get(3, 0))
        self.equal(name, "housing", spec.housing, source["population_space"])
        self.equal(name, "footprint", (spec.footprint,) * 2, tuple(2*x for x in source["collision"]))

    def object(self, name, spec, source, notes):
        self.equal(name, "speed", spec.speed, round(source["speed"], 6))
        self.equal(name, "pop", spec.pop, sum(v for k, v, _ in source["cost_entries"] if k == 4))
        armor = vector(source["armor_entries"])
        self.equal(name, "armors", dict(spec.armors), armor)
        if source["kind"] == "building":
            self.form(name, spec, source)
        else:
            self.equal(name, "hp", spec.hp, source["hp"])
            self.equal(name, "sight", spec.sight, round(source["los"], 6))
            self.equal(name, "armor", spec.armor, armor.get(4, 0))
            self.equal(name, "shield", spec.shield, armor.get(3, 0))
            radii = tuple(round(x, 6) for x in source["collision"])
            self.equal(name, "radius", (spec.radius,) * 2, radii)
            self.equal(name, "water", spec.medium == "water", source["kind"] == "ship")
        if spec.gathers:
            self.equal(name, "carry", spec.capacity, source["capacity"])
        if source["garrison"]:
            if {"mobile_garrison_omitted", "production_garrison_omitted"} & notes:
                self.proxy("unmodelled_garrison")
            else:
                self.equal(name, "seats", spec.garrison or spec.transport, source["garrison"])
        self.weapon(name, spec, source, notes)


def reconcile(cache, index, rules):
    """Read raw entry vectors, not precomputed prices or combat class dictionaries."""
    if set(rules.types) != set(index["types"]) or set(rules.techs) != set(index["techs"]):
        raise ValueError("incomplete coverage of the runtime catalog")
    units = cache["units"]
    objects, research, forms = Comparison(), Comparison(), Comparison()
    for name, row in index["types"].items():
        key = row["form_id"]
        source = units[str(key)]
        spec = rules.types[name]
        if source["id"] != key or index["unit_keys"][f"id{key}"] != name:
            raise ValueError("inconsistent source form")
        producer = None if source["kind"] == "building" else index["unit_keys"]["id"+str(source["producer_id"])]
        objects.production(name, spec, units[str(row["production_id"])], producer)
        objects.object(name, spec, source, set(row["notes"]))
    for name, row in index["techs"].items():
        source = cache["techs"][str(row["id"])]
        if source["id"] != row["id"] or index["tech_keys"]["tech"+str(row["id"])] != name:
            raise ValueError("inconsistent research key")
        research.production(name, rules.techs[name], source, index["unit_keys"]["id"+str(source["producer_id"])])
    age_research = {t.new_age: k for k, t in rules.techs.items() if t.new_age}
    acquired = []
    for age in range(2, 5):
        acquired.append(age_research[age])
        current = derive(rules, "", acquired)[0]
        for name, row in index["types"].items():
            key = row.get("age_forms", {}).get(str(age))
            if key is None:
                continue
            source = units[str(key)]
            target = current[name]
            forms.form(name, target, source)
            forms.equal(name, "attack", target.attack, source["displayed_attack"] if source["attack_entries"] else 0)
            forms.equal(name, "reach", target.reach, round(source["range"], 6) if source["attack_entries"] else 0)
    return dict(objects=objects.checked, research=research.checked, building_ages=forms.checked,
                approximations=objects.exceptions)


def overlap(sample, catalog):
    both = sample.types.keys() & catalog.types.keys()
    return dict(common_names=len(both), matches={
        f: sum(getattr(sample.types[k], f) == getattr(catalog.types[k], f) for k in both)
        for f in SAMPLE_FIELDS
    })


def verified():
    """Pin all three inputs before evaluating any numerical claims."""
    cache = sim_data.load(sim_data.LOCAL_RULES)
    sim_data.checked(cache, sim_data.load(sim_data.PIN), sim_data.load(sim_data.BASELINE))
    profile = sim_data.load(sim_catalog.DEFAULT / "match.rules.json")
    index = sim_data.load(sim_catalog.DEFAULT / "lookup.json")
    published = sim_data.load(sim_catalog.PUBLIC)
    for source, key in ((cache, "source_sha256"), (profile, "rules_sha256"), (index, "index_sha256")):
        if sim_profile.checksum(source) != published[key]:
            raise ValueError("unrecognized artifact: "+key)
    rules = Rules.from_dict(profile)
    audit = reconcile(cache, index, rules)
    sample = Rules.load(sim_data.ROOT / "sim" / "standard.json")
    return rules, dict(schema="sim.catalog.numeric.v1", build=cache["build"], rules=rules.fingerprint,
                       sample=sample.fingerprint, fields=audit, sample_comparison=overlap(sample, rules),
                       calibrated=False, training_updates=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="also compare the pinned count summary")
    args = cli.parse_args()
    try:
        _, result = verified()
        if args.check and sim_data.load(SUMMARY) != result:
            raise ValueError("numeric summary changed")
        print(sim_data.encode(result).decode().strip())
    except (TypeError, ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
