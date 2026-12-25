"""Keep every game release in its own write-once folder, bound to its build and sources.

Reads an authorised local installation, never starts the game, never downloads game data.
The pinned 188329 files (rules.json, catalog-v1, work-v1, combat-v1, live-v1) are inputs
only: nothing here writes to them. Everything lands in build/sim-data/releases/<build>/.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp

from sim import Rules
from sim.civilizations import derive
from tools import sim_catalog as catalog
from tools import sim_catalog_effects as fx
from tools import sim_combat_profile as combat
from tools import sim_data as data
from tools import sim_profile as base
from tools.sim_catalog import require

REGISTRY = data.ROOT / "experiments/catalog/releases-v1.json"
SOURCE, CONVERTED = "ab.release.source.v1", "ab.release.converted.v1"
MANIFEST = "release.json"
# 104 marks the starting age. The others are the three age researches.
STAGES = {104: None, 101: "feudal", 102: "castle_age", 103: "imperial"}
CHECKS = {"unit", "tech", "object", "access", "removed", "civilization"}


def signature(raw):
    return sha256(raw).hexdigest()


def unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate key in input file")
    return row


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def registry(path=REGISTRY):
    """The reviewed official releases. A preview or an unknown build is never added on the fly."""
    doc = parse(path.read_bytes())
    require(doc.get("schema") == "ab.releases.v1" and str(doc["latest"]) in doc["releases"], "unknown release registry")
    require(int(max(doc["releases"], key=int)) == doc["latest"], "latest is not the newest registered release")
    for build, row in doc["releases"].items():
        require(build.isdecimal() and row["url"].startswith("https://www.ageofempires.com/news/")
                and build in row["url"], f"release {build} lacks its official page")
        ids = [c["id"] for c in row["changes"]]
        require(len(ids) == len(set(ids)), f"repeated change in {build}")
        for change in row["changes"]:
            require(change["checks"] or change.get("needs"), f"{change['id']} has neither a check nor a reason")
            require({c["type"] for c in change["checks"]} <= CHECKS, f"unknown check in {change['id']}")
    return doc


def binding(build, doc=None):
    """(sources, baseline) that pin this build, or None if nobody has reviewed it yet."""
    row = (doc or registry())["releases"].get(str(build), {}).get("binding")
    if row is None:
        return None
    pin, baseline = (data.load(data.ROOT / row[k]) for k in ("sources", "baseline"))
    require(pin["build"] == baseline["build"] == build, "registry binds another build")
    return pin, baseline


def home(build, root=None):
    require(type(build) is int and build > 0, "a positive in-game Build number is required")
    return (Path(root) if root else data.WORK / "releases") / str(build)


def install(folder, files, meta):
    """Create a complete folder at once. An existing one is only compared, never changed."""
    payload = {name: data.encode(doc) for name, doc in files.items()}
    payload[MANIFEST] = data.encode(dict(meta, files={k: signature(v) for k, v in sorted(payload.items())}))
    if folder.exists():
        same = (not folder.is_symlink() and {p.name for p in folder.iterdir()} == payload.keys()
                and all((folder / k).read_bytes() == v for k, v in payload.items()))
        require(same, f"{folder.name} already holds a different conversion, keep it and choose another root")
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(dir=folder.parent, prefix=".stage-"))
    try:
        for name, raw in payload.items():
            (stage / name).write_bytes(raw)
        stage.rename(folder)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return folder


def load(folder, build, schema):
    """Every file must match the manifest, and the manifest must name the requested build."""
    meta = parse((folder / MANIFEST).read_bytes())
    require(meta.get("schema") == schema, f"{folder.name} is not a {schema} folder")
    require(meta["build"] == build, f"requested Build {build}, folder holds Build {meta['build']}")
    require({p.name for p in folder.iterdir()} == {MANIFEST, *meta["files"]}, "missing or unlisted release file")
    files = {}
    for name, expected in meta["files"].items():
        raw = (folder / name).read_bytes()
        require(signature(raw) == expected, f"{name} changed after publication")
        files[name] = parse(raw)
    return files, meta


def census(raw, build, base_civs, labels=None):
    """List every object slot of the DAT, so the denominator does not stop at the tech tree."""
    rows = {}
    slots = {i: raw.civs[i].units for i in (0, *sorted(base_civs))}
    for uid in range(max(len(v) for v in slots.values())):
        found = [(i, v[uid]) for i, v in slots.items() if uid < len(v) and v[uid] is not None]
        if not found:
            continue
        u = found[0][1]
        require(all(x.id == uid for _, x in found), f"misaligned object slot {uid}")
        fight, make, site = u.type_50, u.creatable, u.building
        links = dict(dead=u.dead_unit_id, blood=u.blood_unit_id)
        if fight:
            links["projectile"] = fight.projectile_unit_id
        if make:
            links.update(secondary_projectile=make.secondary_projectile_unit,
                         charge_projectile=make.charge_projectile_unit)
        if site:
            links.update(head=site.head_unit, stack=site.stack_unit_id, transform=site.transform_unit,
                         pile=site.pile_unit, **{f"annex{n}": a.unit_id for n, a in enumerate(site.annexes)})
        rows[str(uid)] = dict(
            id=uid, name=(labels or {}).get(u.language_dll_name) or u.name, type=u.type,
            class_id=u.class_, hp=u.hit_points, hidden=bool(u.hide_in_editor),
            start_civs=[i for i, x in found if i and x.enabled],
            sites=sorted({t.unit_id for t in make.train_locations if t.unit_id >= 0}) if make else [],
            displayed_attack=fight.displayed_attack if fight else None,
            reload_s=fight.reload_time if fight else None,
            links={k: v for k, v in links.items() if v is not None and v >= 0})
    return dict(schema="ab.census.v1", build=build, civs=sorted(base_civs), objects=rows)


def ingest(game, build, *, wheel=None, root=None, doc=None):
    """Decode one installation into releases/<build>/source. A changed 188329 is refused."""
    wheel = wheel or data.WORK / "wheels" / data.WHEEL
    observed = data.inventory(game)
    doc = doc or registry()
    pinned = binding(build, doc)
    for other in doc["releases"]:
        known = binding(int(other), doc) if int(other) != build else None
        require(not known or known[0]["inventory"] != observed,
                f"this installation is the pinned Build {other}, not {build}")
    if pinned:
        data.check_sources(observed, pinned[0]["inventory"])
    raw = data.read_dat(game / data.RULES, wheel)
    require(data.inventory(game) == observed, "installation changed while reading")
    pin = pinned[0] if pinned else dict(
        build=build, build_source="title screen, entered by the operator", dat_version=raw.version,
        parser=dict(wheel=data.WHEEL, sha256=data.WHEEL_HASH), inventory=observed)
    cache = data.extract(game, raw, pin)
    audit = data.checked(cache, *pinned) if pinned else data.audit(cache, pin)
    objects = census(raw, build, [int(k) for k in cache["civs"]], data.labels(game / data.LABELS.format("en")))
    return install(home(build, root) / "source",
                   {"pin.json": pin, "rules.json": cache, "audit.json": audit, "census.json": objects},
                   dict(schema=SOURCE, build=build, pinned=bool(pinned), official=str(build) in doc["releases"]))


def staged_bonuses(cache, doc, index):
    """Add automatic civilization bonuses that one age unlocks, only if every command translates.

    Returns a new document plus the decision for each candidate. A bonus with one command
    that the rules cannot carry stays out as a whole, so no half of a trade-off is applied.
    """
    # Every step of a tiered bonus is its own technology record, so steps add up. A document
    # that already carries age effects (such as the work profile) could receive one twice.
    require(not any(c.get("on_research") for c in doc["civilizations"].values()), "age effects already present")
    result, decisions = deepcopy(doc), {}
    names = {row["id"]: name for name, row in index["types"].items()}
    civs = {row["id"]: name for name, row in index["civilizations"].items()}
    for key, tech in sorted(cache["techs"].items(), key=lambda item: int(item[0])):
        tid = int(key)
        if (tech["producer_id"] != -1 or tech["civ_id"] not in civs or tid in fx.BASE_BONUSES
                or not tech["name"].startswith("C-Bonus")):
            continue
        rows = fx.commands(cache, tid)
        if not rows:
            decisions[key] = "no_commands"
        elif len(tech["required"]) != 1 or tech["required_count"] != 1 or tech["required"][0] not in STAGES:
            decisions[key] = "prerequisite_is_not_one_age"
        else:
            effects, skipped = fx.translate(cache, names, doc["types"], tid)
            faction = result["civilizations"][civs[tech["civ_id"]]]
            stage = STAGES[tech["required"][0]]
            if set(skipped) - {"out_of_scope_target"}:
                decisions[key] = "command_not_translated"
            elif not effects:
                decisions[key] = "no_converted_target"
            elif stage is None:
                faction.setdefault("effects", []).extend(effects)
                decisions[key] = "added_at_start"
            else:
                faction.setdefault("on_research", {}).setdefault(stage, []).extend(effects)
                decisions[key] = "added_on_age"
    result["label"] += " + age bonuses"
    return json.loads(data.encode(result)), decisions


def convert(cache, reference):
    """Run the existing converters unchanged, then the opt-in extension. Report a refused stage."""
    files, stages = {}, {}
    try:
        doc, index = catalog.convert(cache, reference)
        catalog.validate(doc, index)
        files.update({"match.rules.json": doc, "lookup.json": index})
        stages["catalog"] = "ok"
        fight, systems, meta = combat.convert(cache, doc, index)
        files.update({"combat.rules.json": fight, "systems.json": systems, "combat.audit.json": meta})
        stages["combat"] = "ok"
        # The extension follows the catalog index, so types that combat adds keep their own notes.
        extended, decisions = staged_bonuses(cache, fight, index)
        rules = Rules.from_dict(extended)
        for civ in rules.civilizations:
            derive(rules, civ, ["feudal", "castle_age", "imperial"])
        lookup = joint_index(index, rules, meta)
        files.update({"extended.rules.json": rules.export(), "extended.lookup.json": lookup,
                      "bonuses.json": decisions})
        stages["extended"] = "ok"
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        failed = next(k for k in ("catalog", "combat", "extended") if k not in stages)
        stages[failed] = f"refused: {type(exc).__name__}: {exc}"
    return files, stages


def joint_index(index, rules, meta):
    """Bind the types and researches that the combat profile adds, like the Studio profile does."""
    lookup = deepcopy(index)
    for uid, name in combat.SIEGE.items():
        lookup["types"][name] = dict(id=uid, form_id=uid, production_id=uid, notes=meta["types"][name]["notes"])
        lookup["unit_keys"][f"id{uid}"] = name
        lookup["excluded_units"].pop(str(uid), None)
    for tid, name in combat.TECHS.items():
        lookup["techs"][name] = dict(id=tid)
        lookup["tech_keys"][f"tech{tid}"] = name
    lookup["rules_sha256"] = rules.fingerprint
    return lookup


def compile_release(build, *, root=None, reference=None):
    source, meta = load(home(build, root) / "source", build, SOURCE)
    cache = source["rules.json"]
    require(cache["build"] == build == source["census.json"]["build"], "mixed builds in one source folder")
    files, stages = convert(cache, reference or data.load(base.REFERENCE))
    return install(home(build, root) / "converted", files,
                   dict(schema=CONVERTED, build=build, calibrated=False, training_eligible=False,
                        source_sha256=base.checksum(cache), stages=stages))


def named(rows, name):
    return [r for r in rows if r["name"] and r["name"].casefold() == name.casefold()]


def field(row, path):
    for part in path.split("."):
        row = row.get(part) if isinstance(row, dict) else None
    return row


def _verify(check, cache, objects):
    """matches, differs or name_not_found. A name that several records share must agree in all."""
    kind = check["type"]
    entries = [e for c in cache["civs"].values() for e in c["entries"]]
    listed = {scope: {e["id"] for e in entries if (e["kind"] == "tech") == (scope == "techs")}
              for scope in ("units", "techs")}
    listed["techs"] |= {link["trigger"] for link in cache["triggers"].values()}
    pools = {k: [r for r in cache[k].values() if r["id"] in listed[k]] for k in listed}
    if kind == "civilization":
        return "matches" if all(_civ(cache, n) for n in check["names"]) else "name_not_found"
    if kind == "removed":
        found = any(named(rows, n) for rows in pools.values() for n in check["names"])
        return "differs" if found else "matches"
    if kind == "access":
        civ, seen = _civ(cache, check["civ"]), []
        for name in check["names"]:
            ids = {(k, r["id"]) for k in pools for r in named(pools[k], name)}
            if civ is None or not ids:
                return "name_not_found"
            mine = {("techs" if e["kind"] == "tech" else "units", e["id"]) for e in civ["entries"]}
            seen.append(bool(ids & mine))
        return "matches" if all(s is check["present"] for s in seen) else "differs"
    if kind == "object":
        if objects is None:
            return "input_missing"
        pool = list(objects["objects"].values())
    else:
        pool = pools[kind + "s"]
    results = []
    for name in check["names"]:
        rows = named(pool, name)
        if not rows:
            return "name_not_found"
        for path, expected in check["fields"].items():
            for row in rows:
                actual = field(row, path)
                results.append(type(actual) in (int, float) and abs(actual - expected) < 1e-4)
    return "matches" if all(results) else "differs"


def _civ(cache, name):
    found = [c for c in cache["civs"].values()
             if name.casefold() in {str(c.get(k)).casefold() for k in ("name", "tree", "dat_name")}]
    return found[0] if len(found) == 1 else None


def compare_notes(cache, objects=None, doc=None):
    """Check official statements up to this build. A later release may restate an earlier value."""
    doc = doc or registry()
    rows, newest = [], {}
    for build in sorted((int(b) for b in doc["releases"] if int(b) <= cache["build"]), reverse=True):
        for change in doc["releases"][str(build)]["changes"]:
            results = []
            for check in change["checks"]:
                keys = {(check["type"], n, f) for n in check["names"] for f in check.get("fields", ())}
                if keys and all(k in newest for k in keys):
                    results.append("superseded")
                    continue
                newest.update(dict.fromkeys(keys, build))
                results.append(_verify(check, cache, objects))
            rows.append(dict(build=build, id=change["id"], kind=change["kind"], needs=change.get("needs"),
                             results=results))
    return rows


def compare_builds(old, new):
    """Added, removed and changed source records between two caches. IDs only, for local use."""
    require(old["build"] != new["build"], "compare two different builds")
    report = {}
    for section in ("units", "techs", "effects", "civs", "lines"):
        a, b = old[section], new[section]
        changed = defaultdict(list)
        for key in sorted(a.keys() & b.keys(), key=int):
            if a[key] != b[key]:
                rows = a[key], b[key]
                changed[key] = (sorted(k for k in rows[0].keys() | rows[1].keys() if rows[0].get(k) != rows[1].get(k))
                                if isinstance(rows[0], dict) else ["value"])
        report[section] = dict(added=sorted(b.keys() - a.keys(), key=int), removed=sorted(a.keys() - b.keys(), key=int),
                               changed=dict(changed))
    return dict(schema="ab.release.diff.v1", old=old["build"], new=new["build"], sections=report)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for name, text in (("ingest", "decode an installed, authorised game"), ("convert", "convert an ingested build"),
                       ("notes", "compare an ingested build with the official notes"),
                       ("diff", "compare two ingested builds"), ("list", "show the registered releases")):
        cmd = sub.add_parser(name, help=text)
        if name != "list":
            cmd.add_argument("--build", type=int, required=True, help="Build number shown on the title screen")
            cmd.add_argument("--root", type=Path, help="defaults to build/sim-data/releases")
        if name == "ingest":
            cmd.add_argument("--game", type=Path, required=True)
            cmd.add_argument("--wheel", type=Path)
        if name == "diff":
            cmd.add_argument("--against", type=int, required=True)
    args = cli.parse_args(argv)
    try:
        if args.action == "list":
            doc = registry()
            report = dict(latest=doc["latest"], checked_on=doc["checked_on"], releases={
                b: dict(date=r["date"], url=r["url"], pinned=bool(r["binding"]), changes=len(r["changes"]),
                        checks=sum(len(c["checks"]) for c in r["changes"])) for b, r in doc["releases"].items()})
        elif args.action == "ingest":
            folder = ingest(args.game, args.build, wheel=args.wheel, root=args.root)
            report = load(folder, args.build, SOURCE)[1]
        elif args.action == "convert":
            report = load(compile_release(args.build, root=args.root), args.build, CONVERTED)[1]
        else:
            files, _ = load(home(args.build, args.root) / "source", args.build, SOURCE)
            if args.action == "notes":
                rows = compare_notes(files["rules.json"], files["census.json"])
                report = dict(build=args.build, results=dict(Counter(r for row in rows for r in row["results"])),
                              rows=rows)
            else:
                other, _ = load(home(args.against, args.root) / "source", args.against, SOURCE)
                report = compare_builds(other["rules.json"], files["rules.json"])
    except (KeyError, OSError, ValueError, IndexError, ImportError, AttributeError) as exc:
        cli.error(f"{type(exc).__name__}: {exc}")
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
