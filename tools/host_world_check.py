"""Check PER/XS against local work-v1 openings. No game, training, or match results."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from tools import host_opening_check as startup

SCHEMA = "ab.host.economy.v1"
RECEIPT = startup.RECEIPT.with_name("host-economy.json")
RECORDS = RECEIPT.parents[1] / "catalog"
DURATION = 180


def bind_classes(index, raw, expected_digest, *, frames=False):
    """Attach local engine classes only after source identity and all entries agree."""
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError("local game catalog changed")
    units = json.loads(raw)["units"]
    checked = {}
    for name, spec in index["types"].items():
        code = spec["id"]
        row = units.get(str(code), {})
        value = row.get("class_id")
        if (type(code) is not int or type(row.get("id")) is not int or row["id"] != code
                or type(value) is not int or not 0 <= value < 70
                or ("class_id" in spec and spec["class_id"] != value)):
            raise ValueError(f"missing or inconsistent object class for {name}")
        fields = {"class_id": value}
        if frames:
            delay = row.get("frame_delay")
            if (type(delay) is not int or delay < 0
                    or "frame_delay" in spec and spec["frame_delay"] != delay):
                raise ValueError(f"missing or inconsistent frame delay for {name}")
            fields["frame_delay"] = delay
        checked[name] = fields
    for name, fields in checked.items():
        index["types"][name].update(fields)


def bind_inventory(index, raw, expected_digest):
    """Only the original class codes for local lookup. No new unit definitions."""
    if sha256(raw).hexdigest() != expected_digest or "inventory_classes" in index:
        raise ValueError("unexpected reference source or duplicate inventory")
    units = json.loads(raw)["units"]
    if not units or set(units) != set(index["units"]):
        raise ValueError("incomplete inventory")
    classes = {}
    for key, row in units.items():
        code, value = row.get("id"), row.get("class_id")
        if (type(code) is not int or str(code) != key or type(value) is not int
                or value not in range(70) or type(row.get("age")) is not int
                or row["age"] not in range(1, 5) or row["age"] != index["units"][key]["age"]):
            raise ValueError("invalid inventory id, age or class")
        classes[key] = value
    index["inventory_classes"] = classes


def training_capacity(catalog, raw, digest, producers):
    """Building slots for new recruits. Do not grant a general right to board."""
    if sha256(raw).hexdigest() != digest:
        raise ValueError("local game catalog changed")
    source = json.loads(raw)["units"]
    slots = {}
    for name in sorted(producers):
        code = catalog.ids[name]
        row = source.get(str(code), {})
        capacity = row.get("garrison")
        spec = catalog.rules.types[name]
        if (type(code) is not int or type(row.get("id")) is not int or row["id"] != code
                or type(capacity) is not int or capacity < 0 or spec.transport or not spec.footprint
                or spec.garrison and spec.garrison != capacity):
            raise ValueError(f"inconsistent producer or slots for {name}")
        if capacity and not spec.garrison:
            slots[name] = capacity
    return slots


def shelter(home, catalog):
    from sim.rules import producers
    digest = json.loads((RECORDS / "coverage-v1.json").read_bytes())["source_sha256"]
    makers = {k for spec in catalog.rules.types.values() for k in producers(spec)}
    slots = training_capacity(catalog, (home / "rules.json").read_bytes(), digest, makers)
    return dict(training_capacity=slots)


def gate_spec(row, code):
    """Adapt an audited horizontal gate. No substitution for an unavailable orientation."""
    size = row.get("collision")
    expense = row.get("cost", {})
    age, hp, duration = (row.get(k) for k in ("age", "hp", "time_s"))
    armor = row.get("armors")
    if (type(row.get("id")) is not int or row["id"] != code or row.get("class_id") != 39
            or row.get("producer_id") != 118 or row.get("speed") != 0
            or size != [2, .5] or row.get("clearance") != size
            or any(type(v) is not int or v <= 0 for v in (age, hp, duration))
            or set(expense) != {"food", "wood", "gold", "stone"}
            or any(type(v) is not int or v < 0 for v in expense.values())
            or not isinstance(armor, dict) or not {"3", "4"} <= armor.keys()):
        raise ValueError(f"unsupported gate record {code}")
    return dict(footprint=int(size[0]*2), footprint_height=int(size[1]*2),
                age=age, hp=hp, seconds=duration, sight=row["los"],
                cost=[expense[k] for k in ("food", "wood", "gold", "stone")],
                armor=armor["4"], shield=armor["3"],
                armors=sorted((int(k), v) for k, v in armor.items()))


def add_gates(rules, index, book, raw, expected_digest):
    from sim.rules import Rules
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError("local game catalog changed")
    units = json.loads(raw)["units"]
    expanded = rules.export()
    names = {487: "gate", 792: "palisade_gate"}
    bound = {v["id"] for v in index["types"].values()}
    for code, name in names.items():
        if (name in expanded["types"] or name in index["types"] or code in bound
                or f"id{code}" in index["unit_keys"] and index["unit_keys"][f"id{code}"] != name):
            raise ValueError(f"conflicting gate mapping {code}")
        expanded["types"][name] = gate_spec(units.get(str(code), {}), code)
    result = Rules.from_dict(expanded)
    for code, name in names.items():
        index["types"][name] = dict(id=code, form_id=code, production_id=code, notes=[])
        index["unit_keys"][f"id{code}"] = name
    index["rules_sha256"] = result.fingerprint
    systems = book["systems"]
    systems["relations"] = dict(systems["relations"], gates=list(names.values()))
    systems["fortifications"] = dict(segments=["palisade", "wall", "fortified_wall"])
    return result


def profile(home, *, classes=False, frames=False, gates=False, civilizations=None, labels=(),
            inventory=False):
    """Bind the pinned work profile, including its one extra structure (tools.sim_work)."""
    from sim.per.host_catalog import Catalog
    from sim.rules import Rules, digest
    manifest = json.loads((RECORDS / "work-v1.json").read_bytes())
    coverage = json.loads((RECORDS / "coverage-v1.json").read_bytes())
    raw_index = (home / "catalog-v1/lookup.json").read_bytes()
    if sha256(raw_index).hexdigest() != coverage["index_sha256"]:
        raise ValueError("local catalog index changed")
    index = json.loads(raw_index)
    base = Catalog.load(home / "catalog-v1/match.rules.json", home / "catalog-v1/lookup.json")
    rules_file = home / "work-v1/match.rules.json"
    rules = Rules.load(rules_file)
    book = json.loads((home / "work-v1/combined.json").read_bytes())
    if (base.rules.fingerprint != manifest["base_rules"] or rules.fingerprint != manifest["rules"]
            or digest(book) != manifest["openings"] or manifest["build"] != coverage["source_build"]):
        raise ValueError("work profile differs from the audited inputs")
    if (set(rules.types) != set(base.rules.types) | {"fish_trap"}
            or "fish_trap" in index["types"] or "id199" in index["unit_keys"]
            or rules.types["fish_trap"].medium != "water"):
        raise ValueError("conflicting fish trap mapping")
    index["types"]["fish_trap"] = dict(id=199, form_id=199, production_id=199, notes=[])
    index["unit_keys"]["id199"] = "fish_trap"
    index["rules_sha256"] = sha256(rules_file.read_bytes()).hexdigest()
    if classes or frames or gates or inventory:
        raw = (home / "rules.json").read_bytes()
        if gates:
            rules = add_gates(rules, index, book, raw, coverage["source_sha256"])
        bind_classes(index, raw, coverage["source_sha256"], frames=frames)
        if inventory:
            bind_inventory(index, raw, coverage["source_sha256"])
    if civilizations is not None or labels:
        return Catalog(rules, index, civilizations=civilizations, labels=labels), book
    return Catalog(rules, index), book


def run(script, cfg, catalog, book, *, seconds=DURATION, auto_gather=True, seed=11, between_scans=False):
    from sim.per.host import inspect
    from sim.per.host_probe import probe
    from sim.per.host_services import Services
    args = dict(config=cfg, seed=seed, seat=1, civ="britons", every=2, catalog=catalog, book=book)
    strict = probe(script, **args)
    if between_scans:
        args["between_scans"] = True
    result = probe(script, seconds=seconds, allow_approximate=True, auto_gather=auto_gather, **args)
    result["approximations"] = dict(Counter(tag.split(":")[0] for tag in result["approximations"]))
    result["strict_first_stop"] = strict.get("error")
    result["inputs"] = dict(entry_sha256=script.files[script.entry], file_count=len(script.files),
                            constants=len(script.symbols))
    result["static_gaps"] = [g["operation"] for g in inspect(script, service=Services)["gaps"]]
    return json.loads(json.dumps(result))


def verify(receipt, actual):
    samples = receipt.get("samples", {})
    if (receipt.get("schema") != SCHEMA or set(samples) != set(startup.OPENINGS)
            or receipt.get("samples_sha256") != startup.digest(samples) or not actual):
        raise ValueError("invalid economy receipt or empty selection")
    for key, result in actual.items():
        if (result.get("schema") != "sim.per.probe.v2" or result.get("training_eligible") is not False
                or result.get("fixture") != "one-active-seat" or result.get("seconds") != DURATION
                or result != samples.get(key)):
            raise ValueError(f"economy check changed: {key}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    parser.add_argument("--game", type=Path)
    parser.add_argument("--releases", type=Path)
    parser.add_argument("--sample", choices=startup.OPENINGS, action="append")
    parser.add_argument("--seconds", type=int, default=DURATION)
    parser.add_argument("--no-helper", action="store_true", help="diagnose the script without worker allocation")
    parser.add_argument("--check", action="store_true", help="compare requested samples to the frozen run")
    args = parser.parse_args()
    if not 0 <= args.seconds <= 300 or args.check and (args.seconds != DURATION or args.no_helper):
        parser.error("expected 0..300 seconds, --check requires frozen settings")
    match = startup.use_sim(args.sim)
    catalog, book = profile(args.profiles)
    cfg = match.Match(cap=100, limit_s=max(60, args.seconds+1), civs=("britons", ""))
    samples = {}
    for key in dict.fromkeys(args.sample or startup.OPENINGS):
        script = startup.expand(key, cfg, releases=args.releases, game=args.game)
        samples[key] = run(script, cfg, catalog, book, seconds=args.seconds, auto_gather=not args.no_helper)
        print(key, samples[key]["scans"], "scans", samples[key]["deliveries"], "deliveries",
              file=sys.stderr, flush=True)
    if args.check:
        verify(json.loads(RECEIPT.read_bytes()), samples)
        print("Verified", len(samples), "economic openings", startup.digest(samples))
    else:
        print(json.dumps(dict(schema=SCHEMA, samples=samples, samples_sha256=startup.digest(samples)),
                         sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False))
    return int(not all(s["ok"] for s in samples.values()))


if __name__ == "__main__":
    raise SystemExit(main())
