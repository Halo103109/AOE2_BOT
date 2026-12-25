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
import re
import shutil
import sys
from tempfile import mkdtemp

from sim import Rules
from sim.civilizations import derive
from tools import sim_catalog as catalog
from tools import sim_catalog_effects as fx
from tools import sim_combat_profile as combat
from tools import sim_data as data
from tools import sim_profile as base
from tools import conversion_identity as identity
from tools import conversion_intake as intake
from tools.conversion_ledger import START, eligibility, repeated, switches
from tools.conversion_reach import DECORATION, PROJECTILE, World, automatic
from tools.sim_catalog import require

REGISTRY = data.ROOT / "experiments/catalog/releases-v1.json"
SOURCE, CONVERTED = "ab.release.source.v1", "ab.release.converted.v1"
DIAGNOSTIC = "ab.release.diagnostic.v1"      # a separate folder, never read as a conversion
ADMITTED = ("pinned", "strict")
MANIFEST = "release.json"
FLAGS = ("training_eligible", "calibrated")      # nothing in this repository can set either of them yet
# Storage types of a carried resource. Worker tasks read food as 0 (herd), 15 (hunt), 16 and 17 (fish).
STORES = dict(food={0, 15, 16, 17}, wood={1}, stone={2}, gold={3})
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
            open_claims = unchecked(change)
            require(not open_claims or change.get("needs"),
                    f"{change['id']} states {open_claims} without a check or a reason")
    return doc


def unchecked(change):
    """Numbers in the official statement that no check compares. Each check covers one mention."""
    stated = Counter(float(n) for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", change.get("summary", "")))
    checked = Counter(float(v) for c in change["checks"] for v in c.get("fields", {}).values())
    return sorted((stated - checked).elements())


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


def unqualified(doc, name, required=False):
    """Refuse a document that claims a qualification. Its own flag is a statement, never evidence."""
    for flag in FLAGS if isinstance(doc, dict) else ():
        require(doc.get(flag, None if required else False) is False,
                f"{name} must state {flag}=false, found {doc.get(flag)!r}. No conversion is qualified yet")
    return doc


def load(folder, build, schema):
    """Every file must match the manifest, and the manifest must name the requested build.

    A conversion states both flags of ``FLAGS`` as false. No other document may claim one either.
    """
    require((folder / MANIFEST).is_file(), f"no {folder.name} data for Build {build}. Run conversion_coverage local "
            "with an authorised installation first, see docs/conversion-coverage.md")
    meta = parse((folder / MANIFEST).read_bytes())
    require(meta.get("schema") == schema, f"{folder.name} is not a {schema} folder")
    require(intake.same(meta["build"], build), f"requested Build {build}, folder holds Build {meta['build']}")
    unqualified(meta, f"{folder.name}/{MANIFEST}", schema in (CONVERTED, DIAGNOSTIC))
    require({p.name for p in folder.iterdir()} == {MANIFEST, *meta["files"]}, "missing or unlisted release file")
    files = {}
    for name, expected in meta["files"].items():
        raw = (folder / name).read_bytes()
        require(signature(raw) == expected, f"{name} changed after publication")
        files[name] = unqualified(parse(raw), f"{folder.name}/{name}")
    return files, meta


# Values that a player of one civilization would notice. The rules hold one template for all of them.
SLOT_VALUES = ("hp", "class_id", "speed", "los", "capacity", "garrison", "collision", "cost", "build_times", "attacks",
               "armors", "displayed_attack", "reload_s", "range", "min_range", "accuracy", "projectiles", "blast")


def _stated(part, *names):
    """One attribute, or a list of several. None as soon as the record does not state one."""
    found = [getattr(part, name, None) for name in names]
    return None if None in found else found if len(found) > 1 else found[0]


def _listed(part, name, *names):
    """A nested list of the DAT, in its own order. None if any part of it is not stated."""
    rows = getattr(part, name, None)
    found = None if rows is None else [_stated(row, *names) for row in rows]
    return None if found is None or None in found else found


def _slot(u, labels):
    """The compared values of one object in one civilization slot. None means not stated."""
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
    stores = getattr(u, "resource_storages", ())
    return dict(
        name=(labels or {}).get(u.language_dll_name) or u.name, type=u.type, class_id=u.class_, hp=u.hit_points,
        hidden=bool(u.hide_in_editor), sites=sorted({t.unit_id for t in make.train_locations if t.unit_id >= 0})
        if make else [], displayed_attack=fight.displayed_attack if fight else None,
        reload_s=fight.reload_time if fight else None,
        # Only stated entries. A missing one stays unknown and is never read as zero.
        resources={name: sum(r.amount for r in stores if r.type in codes) for name, codes in STORES.items()
                   if any(r.type in codes for r in stores)},
        links={k: v for k, v in links.items() if v is not None and v >= 0},
        built_tech=_stated(site, "tech_id"), speed=_stated(u, "speed"), los=_stated(u, "line_of_sight"),
        capacity=_stated(u, "resource_capacity"), garrison=_stated(u, "garrison_capacity"),
        collision=_stated(u, "collision_size_x", "collision_size_y"),
        cost=_listed(make, "resource_costs", "type", "amount", "flag"),
        build_times=_listed(make, "train_locations", "unit_id", "train_time"),
        attacks=_listed(fight, "attacks", "class_", "amount"), armors=_listed(fight, "armours", "class_", "amount"),
        range=_stated(fight, "max_range"), min_range=_stated(fight, "min_range"),
        accuracy=_stated(fight, "accuracy_percent"),
        projectiles=_stated(make, "total_projectiles", "max_total_projectiles"),
        blast=_stated(fight, "blast_width", "blast_attack_level"))


def census(raw, build, base_civs, labels=None):
    """List every object slot of the DAT, so the denominator does not stop at the tech tree.

    The playable civilizations decide. Gaia is kept apart, because its template may name another
    production site or none. Values that differ between slots are listed in ``variants``.
    """
    rows, empty = {}, []
    slots = {i: raw.civs[i].units for i in (*sorted(base_civs), 0)}
    for uid in range(max(len(v) for v in slots.values())):
        found = {i: v[uid] for i, v in slots.items() if uid < len(v) and v[uid] is not None}
        if not found:
            empty.append(uid)
            continue
        require(all(u.id == uid for u in found.values()), f"misaligned object slot {uid}")
        read = {i: _slot(u, labels) for i, u in found.items()}
        base = next(iter(read.values()))     # a playable civilization if one has the object
        variants = {}
        for key in base:
            values = []
            for i, row in read.items():
                same = next((v for v in values if v[0] == row[key]), None)
                same[1].append(i) if same else values.append([row[key], [i]])
            if len(values) > 1:
                variants[key] = [[value, sorted(civs)] for value, civs in values]
        gaia = read.pop(0, None)
        rows[str(uid)] = dict(
            base, id=uid, civs=sorted(read), start_civs=[i for i in read if found[i].enabled],
            sites=sorted({site for row in read.values() for site in row["sites"]}),
            civ_sites={str(i): row["sites"] for i, row in read.items() if row["sites"]},
            gaia_sites=gaia["sites"] if gaia else [], variants=variants)
    return dict(schema=intake.CENSUS, build=build, civs=sorted(base_civs), objects=rows, scope=dict(
        slots={str(i): len(v) for i, v in slots.items()}, empty=empty, populated=len(rows),
        other_civs=[i for i in range(1, len(raw.civs)) if i not in base_civs]))


def census_problems(objects, referenced=()):
    """Why this census cannot serve as a complete denominator. An empty list means that it can."""
    if objects is None:
        return ["object_census_missing"]
    scope, listed = objects.get("scope"), {int(k) for k in objects["objects"]}
    if not scope:
        return ["object_census_without_scope"]
    empty, sizes, found = set(scope["empty"]), set(scope["slots"].values()), []
    if len(sizes) != 1 or scope["slots"].keys() != {str(i) for i in (0, *objects["civs"])}:
        found.append("civilization_slots_differ")
    if (listed & empty or listed | empty != set(range(max(sizes, default=0)))
            or scope["populated"] != len(listed)):
        found.append("object_census_truncated")
    if set(referenced) - listed - empty:
        found.append("referenced_object_not_in_census")
    return found


def missing_files(game, wheel):
    """Paths below the installation that this step needs and cannot find. Nothing is downloaded."""
    absent = [name for name in data.INPUTS if not (game / name).is_file()]
    if not (game / data.DAT / "CivTechTrees").is_dir():
        absent.append(f"{data.DAT}/CivTechTrees")
    return absent + ([] if wheel.is_file() else [f"wheels/{wheel.name}"])


def ingest(game, build, *, wheel=None, root=None, doc=None):
    """Decode one installation into releases/<build>/source. A changed 188329 is refused."""
    wheel = wheel or data.WORK / "wheels" / data.WHEEL
    try:
        return _ingest(game, build, wheel, root, doc)
    except FileNotFoundError as exc:
        absent = missing_files(game, wheel) or [str(exc.filename)]
        raise ValueError(f"missing authorised input, see docs/conversion-coverage.md: {absent}") from exc


def _ingest(game, build, wheel, root, doc):
    observed = data.inventory(game)
    doc = doc or registry()
    pinned = binding(build, doc)
    for other in doc["releases"]:
        known = binding(int(other), doc) if int(other) != build else None
        require(not known or known[0]["inventory"] != observed,
                f"this installation is the pinned Build {other}, not {build}")
    if pinned:
        data.check_sources(observed, pinned[0]["inventory"])
    reading = {}
    raw = data.read_dat(game / data.RULES, wheel, reading)
    table = None if pinned else intake.table((game / data.LINES).read_bytes())
    require(data.inventory(game) == observed, "installation changed while reading")
    pin = pinned[0] if pinned else dict(
        build=build, build_source=intake.ENTERED, dat_version=raw.version,
        parser=dict(wheel=data.WHEEL, sha256=data.WHEEL_HASH), inventory=observed)
    cache = data.extract(game, raw, pin)
    audit = data.checked(cache, *pinned) if pinned else data.audit(cache, pin)
    objects = census(raw, build, [int(k) for k in cache["civs"]], data.labels(game / data.LABELS.format("en")))
    files = {"pin.json": pin, "rules.json": cache, "audit.json": audit, "census.json": objects}
    meta = dict(schema=SOURCE, build=build, pinned=bool(pinned), official=str(build) in doc["releases"])
    if not pinned:       # the pinned folder keeps its published content
        files[intake.TABLE] = table
        files[intake.RECEIPT] = intake.seal(build, files, reading)
        meta["intake"] = intake.SCHEMA
        status, reasons = standing(build, intake.stored(files), meta, doc)
        require(status == "strict", f"the new source does not pass its own check: {reasons}")
    return install(home(build, root) / "source", files, meta)


def standing(build, files, meta, doc=None):
    """What a loaded source folder may be used for: (status, reasons). Nothing is written.

    pinned: rules and audit equal the locked baseline of its Build. Its census only has to agree with
    those rules, because no digest of a real 188329 census was ever published.
    strict: its receipt proves the strict reading.
    legacy: older than such receipts, for diagnosis only. invalid: claims more than it can prove.
    None of them makes a source calibrated or eligible for training.
    """
    doc = doc or registry()
    pinned, official = binding(build, doc), meta.get("official", False)
    # False stays valid, because a Build may be registered after it was read.
    if type(official) is not bool or official and str(build) not in doc["releases"]:
        return "invalid", ["not_a_registered_release"]
    if pinned or meta.get("pinned"):
        if not pinned or meta.get("pinned") is not True or files.get("pin.json") != pinned[0]:
            return "invalid", ["not_the_pinned_source"]
        try:
            data.checked(files["rules.json"], *pinned)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            return "invalid", [f"not_the_pinned_rules: {exc}"]
        try:
            reasons = [] if intake.same(files["audit.json"], pinned[1]) else ["not_the_pinned_audit"]
            reasons += intake.census_conflicts(build, files["rules.json"], files["census.json"])
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            reasons = [f"unreadable: {type(exc).__name__}: {exc}"]
        return "invalid" if reasons else "pinned", reasons
    reasons = intake.problems(build, files)
    if not reasons and (meta.get("intake") != intake.SCHEMA or meta.get("pinned") is not False):
        reasons.append("manifest_differs")
    known = [pin for pin, _ in filter(None, (binding(int(b), doc) for b in doc["releases"]))]
    if files.get("pin.json", {}).get("inventory") in [pin["inventory"] for pin in known]:
        reasons.append("inputs_of_a_pinned_build")
    if not reasons:
        return "strict", []
    return "invalid" if intake.claims(files, meta) else "legacy", reasons


def stamp(build, root, files, meta):
    """The standing as a record, bound to every byte of the source folder through its manifest."""
    status, reasons = standing(build, files, meta)
    return dict(status=status, admitted=status in ADMITTED, reasons=reasons,
                source_manifest_sha256=signature((home(build, root) / "source" / MANIFEST).read_bytes()))


def unreached(world, names, forms, reach, tid):
    """Why some target of this record would miss its effect, or None if all of them are known.

    ``names`` are the source IDs of the final catalog, siege included. A target outside it may
    only be ignored if this civilization can never have it. An open question counts against it.
    """
    commands, units = fx.commands(world.cache, tid), world.cache["units"]
    own = {name: uid for uid, name in names.items()}
    for command in commands:
        op, uid, group = command[:3]
        if op not in (4, 5):
            return "command_not_translated"
        if uid >= 0 and str(uid) not in units:
            return "target_not_converted"
        targets = [uid] if uid >= 0 else [int(k) for k, u in units.items() if u["class_id"] == group]
        for target in targets:
            if target in names:
                continue
            if target in forms:
                if own[forms[target]] not in targets and not repeated(commands, command, own[forms[target]]):
                    return "form_without_its_type"
            elif target in reach.objects:
                return "target_not_converted"
            elif target in reach.doubtful:
                return "target_reachability_unknown"
        if uid < 0 and (others := world.outside(reach.objects | reach.doubtful, group)):
            # Members of the class that only the census describes, or that nothing describes.
            certain = any(world.class_of(k) == group for k in others & reach.objects)
            return "target_not_converted" if certain else "target_reachability_unknown"
    return None


def staged_bonuses(cache, doc, index, objects=None):
    """Add automatic civilization bonuses that one age unlocks, only if all of a record applies.

    Returns a new document plus the decision for each candidate. A record stays out as a whole if
    the civilization cannot have it, if it depends on an unsupported condition, if a command does
    not translate, or if a target is missing from the final catalog of ``doc``. The census
    ``objects`` names what a player can own beyond the tree cache.
    """
    # Every step of a tiered bonus is its own technology record, so steps add up. A document
    # that already carries age effects (such as the work profile) could receive one twice.
    require(not any(c.get("on_research") for c in doc["civilizations"].values()), "age effects already present")
    result, decisions = deepcopy(doc), {}
    names = {row["id"]: name for name, row in index["types"].items()}
    names.update({uid: name for uid, name in combat.SIEGE.items() if name in doc["types"]})
    require(set(names.values()) == doc["types"].keys(), "a type of the final catalog has no source ID")
    forms = {**{int(k[2:]): name for k, name in index["unit_keys"].items()}, **names}
    civs = {row["id"]: name for name, row in index["civilizations"].items()}
    world = World(cache, objects)
    reach = {civ["id"]: world.reach(civ) for civ in cache["civs"].values()}
    switched = switches(cache)
    for key, tech in sorted(cache["techs"].items(), key=lambda item: int(item[0])):
        tid, cid = int(key), tech["civ_id"]
        if not automatic(tech) or cid not in civs:
            continue
        stage, refusal = eligibility(cache, cache["civs"][str(cid)], tech, reach[cid].techs, switched)
        if tid in fx.BASE_BONUSES:
            # The pinned catalog has already applied these. A contradiction is reported, not hidden.
            if refusal:
                decisions[key] = f"in_catalog_but_{refusal}"
            continue
        if not fx.commands(cache, tid):
            decisions[key] = "no_commands"
        elif not tech["name"].startswith("C-Bonus"):
            decisions[key] = "unreviewed_record"
        elif refusal or stage == START and not tech["required"]:
            decisions[key] = refusal or "unreviewed_start_bonus"
        else:
            effects, skipped = fx.translate(cache, names, doc["types"], tid)
            reason = unreached(world, names, forms, reach[cid], tid)
            if set(skipped) - {"out_of_scope_target"}:
                decisions[key] = "command_not_translated"
            elif reason or not effects:
                decisions[key] = reason or "no_converted_target"
            elif stage == START:
                result["civilizations"][civs[cid]].setdefault("effects", []).extend(effects)
                decisions[key] = "added_at_start"
            else:
                result["civilizations"][civs[cid]].setdefault("on_research", {}).setdefault(stage, []).extend(effects)
                decisions[key] = "added_on_age"
    result["label"] += " + age bonuses"
    return json.loads(data.encode(result)), decisions


def convert(cache, reference, objects=None):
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
        extended, decisions = staged_bonuses(cache, fight, index, objects)
        rules = Rules.from_dict(extended)
        for civ in rules.civilizations:
            derive(rules, civ, ["feudal", "castle_age", "imperial"])
        lookup = dict(joint_index(index, rules, meta), bonus_decisions=decisions)
        wrong = [k for k, rows in identity.check(cache, rules, lookup)[0].items() if rows]
        require(not wrong, f"broken mapping: {wrong}")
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
        lookup["units"][str(uid)].update(key=name, available_in_rules=True)
    for tid, name in combat.TECHS.items():
        lookup["techs"][name] = dict(id=tid)
        lookup["tech_keys"][f"tech{tid}"] = name
        lookup["research"][str(tid)]["key"] = name
    for row in lookup["lines"].values():
        for item in row:
            item["key"] = combat.SIEGE.get(item["id"], item["key"])
    lookup["rules_sha256"] = rules.fingerprint
    return lookup


def compile_release(build, *, root=None, reference=None, diagnostic=False):
    """Convert an admitted source. Any other one only converts on request, into its own marked folder."""
    source, meta = load(home(build, root) / "source", build, SOURCE)
    cache = source["rules.json"]
    require(cache["build"] == build == source["census.json"]["build"], "mixed builds in one source folder")
    record = stamp(build, root, source, meta)
    require(record["admitted"] or diagnostic, f"the source of Build {build} is {record['status']}, not admitted: "
            f"{record['reasons']}. Ingest it again into another root, or use --diagnostic to only inspect it")
    files, stages = convert(cache, reference or data.load(base.REFERENCE), source["census.json"])
    result = dict(schema=DIAGNOSTIC if diagnostic else CONVERTED, build=build, calibrated=False,
                  training_eligible=False, source_sha256=base.checksum(cache), stages=stages)
    if diagnostic or record["status"] != "pinned":       # the pinned conversion keeps its published manifest
        result["intake"] = record
    return install(home(build, root) / ("diagnostic" if diagnostic else "converted"), files, result)


def converted(build, *, root=None, diagnostic=False):
    """(source, files, meta, record) of a finished conversion that still belongs to its source.

    A conversion from before the receipts carries no record. It stays readable for a legacy source.
    """
    source, origin = load(home(build, root) / "source", build, SOURCE)
    files, meta = load(home(build, root) / ("diagnostic" if diagnostic else "converted"), build,
                       DIAGNOSTIC if diagnostic else CONVERTED)
    record = stamp(build, root, source, origin)
    require(diagnostic or record["status"] != "invalid", f"the source of Build {build} is invalid: {record['reasons']}")
    bound = diagnostic or record["status"] == "strict"
    require(intake.same(meta.get("intake"), record if bound else None),
            "this conversion is not bound to its source folder")
    require(meta["source_sha256"] == base.checksum(source["rules.json"]), "this conversion belongs to other rules")
    return source, files, meta, record


def named(rows, name):
    return [r for r in rows if r["name"] and r["name"].casefold() == name.casefold()]


def field(row, path):
    for part in path.split("."):
        row = row.get(part) if isinstance(row, dict) else None
    return row


def compared(row, path, expected):
    """One field of one record: matches, differs, or unverified if the source does not state it."""
    root, *rest = path.split(".")
    values = [v for v, _ in row["variants"][root]] if root in row.get("variants", {}) else [row.get(root)]
    found = [field({"value": v}, ".".join(("value", *rest))) for v in values]
    if any(type(v) in (int, float) and abs(v - expected) >= 1e-4 for v in found):
        return "differs"
    return "matches" if all(type(v) in (int, float) for v in found) else "unverified"


def worst(results):
    return next((r for r in ("differs", "name_not_found", "input_missing", "unverified") if r in results), "matches")


def _verify(check, cache, objects, fields=None):
    """The result of a whole check. ``fields`` receives the result of each name and field.

    A name that several records share must agree in all of them. A value that the source does
    not contain is unverified, never a match.
    """
    fields = {} if fields is None else fields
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
        # A corpse or decoration may share the name of the living object.
        pool = [r for r in (objects or {"objects": {}})["objects"].values()
                if r.get("type") not in DECORATION | PROJECTILE]
    else:
        pool = pools[kind + "s"]
    results = []
    for name in check["names"]:
        rows = named(pool, name)
        missing = "input_missing" if kind == "object" and objects is None else None if rows else "name_not_found"
        if missing:
            results.append(missing)
        for path, expected in check["fields"].items():
            fields[name, path] = missing or worst({compared(r, path, expected) for r in rows})
            results.append(fields[name, path])
    return worst(results)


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
            results, table = [], []
            for check in change["checks"]:
                found = {}
                result = _verify(check, cache, objects, found)
                old = {k for k in found if (check["type"], *k) in newest}
                if old:
                    # Only the restated fields are out of date. The others still have to agree.
                    rest = {v for k, v in found.items() if k not in old}
                    result = worst(rest) if rest else "superseded"
                newest.update({(check["type"], *k): build for k in found.keys() - old})
                results.append(result)
                table += [dict(type=check["type"], name=n, field=f, result="superseded" if (n, f) in old else r)
                          for (n, f), r in found.items()]
            rows.append(dict(build=build, id=change["id"], kind=change["kind"], needs=change.get("needs"),
                             results=results, fields=table, unchecked=unchecked(change)))
    return rows


def note_counts(rows):
    """Checks, single fields and stated numbers that nothing compares, counted apart."""
    return dict(results=dict(Counter(r for row in rows for r in row["results"])),
                fields=dict(Counter(f["result"] for row in rows for f in row["fields"])),
                unchecked_numbers=sum(len(row["unchecked"]) for row in rows))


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
                       ("status", "show whether an ingested build is admitted"),
                       ("notes", "compare an ingested build with the official notes"),
                       ("diff", "compare two ingested builds"), ("list", "show the registered releases")):
        cmd = sub.add_parser(name, help=text)
        if name != "list":
            cmd.add_argument("--build", type=int, required=True, help="Build number shown on the title screen")
            cmd.add_argument("--root", type=Path, help="defaults to build/sim-data/releases")
        if name == "ingest":
            cmd.add_argument("--game", type=Path, required=True)
            cmd.add_argument("--wheel", type=Path)
        if name == "convert":
            cmd.add_argument("--diagnostic", action="store_true",
                             help="also convert a source that is not admitted, into a separate marked folder")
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
            folder = compile_release(args.build, root=args.root, diagnostic=args.diagnostic)
            report = load(folder, args.build, DIAGNOSTIC if args.diagnostic else CONVERTED)[1]
        else:
            files, meta = load(home(args.build, args.root) / "source", args.build, SOURCE)
            if args.action == "status":
                record = stamp(args.build, args.root, files, meta)
                report = dict(record, build=args.build, build_verified=False, behavior="not_assessed",
                              calibrated=False, training_eligible=False,
                              official=str(args.build) in registry()["releases"],        # not what the folder says
                              census=dict(bound_by="receipt" if record["status"] == "strict" else None,
                                          open=census_problems(files["census.json"]) if record["admitted"] else None))
            elif args.action == "notes":
                rows = compare_notes(files["rules.json"], files["census.json"])
                report = dict(build=args.build, **note_counts(rows), rows=rows)
            else:
                other, _ = load(home(args.against, args.root) / "source", args.against, SOURCE)
                report = compare_builds(other["rules.json"], files["rules.json"])
    except (KeyError, OSError, ValueError, IndexError, ImportError, AttributeError) as exc:
        cli.error(f"{type(exc).__name__}: {exc}")
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    if args.action == "status" and not report["admitted"]:
        sys.exit(data.NOT_PASSED)


if __name__ == "__main__":
    main()
