"""Version-bound wildlife conversion from authorized AoE2 DE data to sim.wildlife.v1.

Reads local DAT and authorized version-matched supplements/RMS files, binds output strictly to
the target joint Rules fingerprint (kind="converted", rules_sha256=<fingerprint>), classifies
every field as direct_source / provable_derivation / engine_approximation / unknown, and refuses
to publish whenever required parameters, rules bindings, or map terrains are missing or invalid.

Never embeds real game numbers, never falls back to illustrative demo values, never overwrites
pinned profiles (188329 rules.json, catalog-v1, work-v1, combat-v1, live-v1), and never enables
frozen research studies.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import importlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
from tempfile import mkdtemp

from tools import dat_strict
from tools import sim_data as data
from tools import wildlife_rms as rms
from tools.conversion_reach import DECORATION, PROJECTILE

MANIFEST = "release.json"
FLAGS = ("training_eligible", "calibrated")
REGISTRY = data.ROOT / "experiments/catalog/releases-v1.json"

SIM_SCHEMA = "sim.wildlife.v1"
SOURCE_SCHEMA = "ab.wildlife.source.v1"
BINDINGS_SCHEMA = "ab.wildlife.bindings.v1"
SUPPLEMENT_SCHEMA = "ab.wildlife.supplement.v1"
COVERAGE_SCHEMA = "ab.wildlife.coverage.v1"
SUMMARY_SCHEMA = "ab.wildlife.summary.v1"
RELEASE_SCHEMA = "ab.release.wildlife.v1"

ORIGINS = ("direct_source", "provable_derivation", "engine_approximation", "unknown")
NON_UNKNOWN_ORIGINS = ("direct_source", "provable_derivation", "engine_approximation")
BEHAVIORS = ("herd", "prey", "defensive", "predator")
HUNTED = ("prey", "defensive")
MAY_BE_ZERO = ("armor", "alarm_radius")
BEHAVIOR_ONLY_FIELDS = ("capture_radius", "flee_distance", "alarm_radius", "leash")
DEFAULT_TERRAINS = ("open", "coast", "islands")
FOOD_STORAGE_CODES = (0, 15)
ALL_FOOD_STORAGE_CODES = (0, 15, 16, 17)
DAT_ANIMAL_CLASSES = (9, 10, 58)

# Exact match to sim/wildlife.py NEEDS (AOE2_sim PR #106, commit 3eae0434).
NEEDS = {
    "herd": (("food", "speed", "capture_radius"), ()),
    "prey": (("food", "speed", "hp", "flee_distance"), ("armor", "alarm_radius")),
    "defensive": (("food", "speed", "hp", "attack", "reload", "reach", "leash"), ("armor",)),
    "predator": (("hp", "speed", "attack", "reload", "reach", "leash", "sight"), ("armor",)),
}

# Reviewed worker role bindings matching tools/sim_work.py SOURCES.
DEFAULT_WORKERS = {
    "herd": {"unit_key": "villager", "unit_ids": [592, 590], "target_class": 58, "target_id": -1, "input": 0},
    "hunt": {"unit_key": "villager", "unit_ids": [122, 216], "target_class": -1, "target_id": 48, "input": 15},
}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SPECIES_KEY = re.compile(r"^[a-z][a-z0-9_]*$")
_TOP_KEYS = frozenset({"schema", "label", "provenance", "species", "hunters", "sources", "replaces", "groups"})
_PROV_KEYS = frozenset({"kind", "note", "build", "rules_sha256"})
_GROUP_KEYS = frozenset({"species", "count", "distance", "spread", "terrains"})
_HUNTER_KEYS = frozenset({"range", "damage", "reload"})
_SUPPLEMENT_KEYS = frozenset({
    "schema",
    "build",
    "dat_sha256",
    "rules_sha256",
    "note",
    "behavior_parameters",
    "maps",
    "grouping_spread",
    "required_terrains",
    "replaces",
    "species_bindings",
})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _reject_constant(token):
    raise ValueError(f"invalid JSON constant: {token}")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r} in JSON input")
        result[key] = value
    return result


def parse_strict(raw):
    """Parse JSON bytes/str strictly: reject duplicate keys and NaN/Infinity."""
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_pairs)


def load_strict(path):
    return parse_strict(Path(path).read_bytes())


def sim_digest(obj):
    """Canonical digest matching sim.rules.digest (compact UTF-8 JSON, no trailing LF)."""
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode("utf-8")).hexdigest()


def _is_int(value):
    return type(value) is int


def _is_num(value):
    return type(value) in (int, float) and math.isfinite(value)


def _round6(value):
    val = round(float(value), 6)
    return int(val) if val.is_integer() and type(value) is int else val


def _hex64(value):
    return isinstance(value, str) and bool(_HEX64.match(value))


# ---------------------------------------------------------------------------
# Optional trusted SIM loader (supports empty submodule + --sim checkout)
# ---------------------------------------------------------------------------

def _load_sim(sim_root=None):
    """Import sim.rules (and sim.wildlife if available) from sim_root or sys.path."""
    if sim_root is not None:
        root = Path(sim_root).resolve(strict=True)
        sim_dir = root / "sim"
        require((sim_dir / "__init__.py").is_file(), f"sim/ package not found under {root}")
        # Clear any empty namespace 'sim' package (e.g. uninitialized submodule folder).
        existing = sys.modules.get("sim")
        if existing is not None:
            existing_file = getattr(existing, "__file__", None)
            if existing_file is None or sim_dir not in Path(existing_file).resolve().parents:
                for name in [k for k in sys.modules if k == "sim" or k.startswith("sim.")]:
                    del sys.modules[name]
        sys.path.insert(0, str(root))
        try:
            rules_mod = importlib.import_module("sim.rules")
            require(
                sim_dir in Path(rules_mod.__file__).resolve().parents,
                "sim.rules imported outside --sim",
            )
            wildlife_mod = None
            if (sim_dir / "wildlife.py").is_file():
                wildlife_mod = importlib.import_module("sim.wildlife")
                require(
                    sim_dir in Path(wildlife_mod.__file__).resolve().parents,
                    "sim.wildlife imported outside --sim",
                )
            return rules_mod, wildlife_mod
        finally:
            if sys.path and sys.path[0] == str(root):
                sys.path.pop(0)
    try:
        rules_mod = importlib.import_module("sim.rules")
    except ModuleNotFoundError:
        return None, None
    try:
        wildlife_mod = importlib.import_module("sim.wildlife")
    except ModuleNotFoundError:
        wildlife_mod = None
    return rules_mod, wildlife_mod


def rules_binding(rules_doc, *, sim_root=None):
    """Return (rules_sha256, types_meta, rules_obj_or_None) for the bound Rules document."""
    require(isinstance(rules_doc, dict) and rules_doc.get("schema") == "sim.rules.v1",
            "expected a sim.rules.v1 rules document")
    rules_mod, _ = _load_sim(sim_root)
    if rules_mod is not None:
        rules_obj = rules_mod.Rules.from_dict(rules_doc)
        exported = rules_obj.export()
        fp = rules_obj.fingerprint
        require(sim_digest(exported) == fp, "rules document failed round-trip fingerprint check")
        types_meta = {
            name: dict(
                gathers=tuple(spec.gathers),
                capacity=spec.capacity,
                attack=spec.attack,
                reload=spec.reload,
            )
            for name, spec in rules_obj.types.items()
        }
        rates = dict(rules_obj.rates)
        return fp, dict(types=types_meta, rates=rates, rules_obj=rules_obj)
    # Fallback when sim package is unavailable: only accept canonical exported sim.rules.v1.
    require(isinstance(rules_doc.get("types"), dict) and rules_doc["types"],
            "rules document lacks types")
    require(isinstance(rules_doc.get("rates"), dict) and "food" in rules_doc["rates"],
            "rules document lacks rates")
    types_meta = {}
    for name, row in rules_doc["types"].items():
        require(isinstance(row, dict), f"malformed type {name!r} in rules document")
        types_meta[name] = dict(
            gathers=tuple(row.get("gathers") or ()),
            capacity=row.get("capacity", 10),
            attack=row.get("attack", 0),
            reload=row.get("reload", 2),
        )
    return sim_digest(rules_doc), dict(types=types_meta, rates=dict(rules_doc["rates"]), rules_obj=None)


# ---------------------------------------------------------------------------
# Bindings & Supplement validation
# ---------------------------------------------------------------------------

def validate_bindings(bindings):
    """Validate reviewed species-ID and worker-ID bindings. Reject duplicates and alias chains."""
    require(isinstance(bindings, dict) and bindings.get("schema") == BINDINGS_SCHEMA,
            f"expected bindings schema {BINDINGS_SCHEMA}")
    allowed_top = {"schema", "label", "species", "workers"}
    extra = set(bindings) - allowed_top
    require(not extra, f"unknown bindings keys: {sorted(extra)}")
    raw_species = bindings.get("species")
    require(isinstance(raw_species, dict) and raw_species, "bindings.species must be a non-empty object")

    seen_ids = {}
    species = {}
    for key, row in raw_species.items():
        require(isinstance(key, str) and bool(_SPECIES_KEY.match(key)),
                f"invalid species key {key!r}")
        require(isinstance(row, dict), f"bindings.species.{key} must be an object")
        allowed = {"unit_id", "behavior", "alias_of", "harvest_source", "expected_class_id", "food_storage_types"}
        require(not (set(row) - allowed), f"unknown keys in bindings.species.{key}: {sorted(set(row) - allowed)}")
        uid = row.get("unit_id")
        require(_is_int(uid) and uid >= 0, f"bindings.species.{key}.unit_id must be a non-negative int")
        if uid in seen_ids:
            raise ValueError(f"duplicate DAT unit_id {uid} bound to both {seen_ids[uid]!r} and {key!r}")
        seen_ids[uid] = key
        behavior = row.get("behavior")
        require(behavior in BEHAVIORS, f"bindings.species.{key}.behavior must be in {BEHAVIORS}")
        alias_of = row.get("alias_of")
        require(alias_of is None or isinstance(alias_of, str) and alias_of,
                f"bindings.species.{key}.alias_of must be a species name or null")
        harvest_source = row.get("harvest_source")
        if behavior == "predator":
            require(harvest_source is None, f"predator {key!r} cannot declare harvest_source")
        else:
            require(isinstance(harvest_source, str) and harvest_source,
                    f"food-bearing species {key!r} requires harvest_source")
        exp_cls = row.get("expected_class_id")
        require(exp_cls is None or (_is_int(exp_cls) and exp_cls >= 0),
                f"bindings.species.{key}.expected_class_id must be a non-negative int or null")
        storage_types = row.get("food_storage_types")
        if storage_types is None:
            storage_tuple = () if behavior == "predator" else FOOD_STORAGE_CODES
        else:
            require(
                isinstance(storage_types, list)
                and (not storage_types if behavior == "predator" else bool(storage_types))
                and all(_is_int(v) and v in ALL_FOOD_STORAGE_CODES for v in storage_types)
                and len(set(storage_types)) == len(storage_types),
                f"invalid food_storage_types on {key!r}",
            )
            storage_tuple = tuple(storage_types)
        species[key] = dict(
            unit_id=uid,
            behavior=behavior,
            alias_of=alias_of,
            harvest_source=harvest_source,
            expected_class_id=exp_cls,
            food_storage_types=storage_tuple,
        )

    # Second pass: verify alias_of targets exist, are non-alias canonicals, and match behavior/source.
    for key, row in species.items():
        target = row["alias_of"]
        if target is None:
            continue
        require(target != key, f"species {key!r} cannot alias itself")
        require(target in species, f"species {key!r} aliases unknown species {target!r}")
        canonical = species[target]
        require(canonical["alias_of"] is None, f"chained alias {key!r} -> {target!r} -> {canonical['alias_of']!r}")
        require(canonical["behavior"] == row["behavior"],
                f"alias {key!r} behavior {row['behavior']!r} differs from {target!r} {canonical['behavior']!r}")
        require(canonical["harvest_source"] == row["harvest_source"],
                f"alias {key!r} harvest_source differs from {target!r}")

    raw_workers = bindings.get("workers")
    if raw_workers is None:
        raw_workers = deepcopy(DEFAULT_WORKERS)
    require(isinstance(raw_workers, dict) and "hunt" in raw_workers,
            "bindings.workers must be an object containing at least 'hunt'")
    workers = {}
    worker_ids_global = {}
    for role, row in raw_workers.items():
        require(isinstance(role, str) and role, f"invalid worker role {role!r}")
        require(isinstance(row, dict), f"bindings.workers.{role} must be an object")
        allowed_w = {"unit_key", "unit_ids", "target_class", "target_id", "input"}
        require(not (set(row) - allowed_w), f"unknown keys in bindings.workers.{role}")
        ukey = row.get("unit_key")
        uids = row.get("unit_ids")
        require(isinstance(ukey, str) and ukey, f"bindings.workers.{role}.unit_key required")
        require(isinstance(uids, list) and uids and all(_is_int(v) and v >= 0 for v in uids),
                f"bindings.workers.{role}.unit_ids must be a non-empty list of unit IDs")
        require(len(set(uids)) == len(uids), f"duplicate worker unit_id inside role {role!r}")
        for uid in uids:
            if uid in worker_ids_global:
                raise ValueError(f"duplicate worker unit_id {uid} in roles {worker_ids_global[uid]!r} and {role!r}")
            worker_ids_global[uid] = role
            if uid in seen_ids:
                raise ValueError(f"unit_id {uid} bound as both wildlife {seen_ids[uid]!r} and worker {role!r}")
        tcls, tid, res_in = row.get("target_class", -1), row.get("target_id", -1), row.get("input")
        require(_is_int(tcls) and _is_int(tid) and _is_int(res_in) and res_in >= 0,
                f"invalid task selector in bindings.workers.{role}")
        workers[role] = dict(unit_key=ukey, unit_ids=list(uids), target_class=tcls, target_id=tid, input=res_in)

    return dict(schema=BINDINGS_SCHEMA, label=bindings.get("label", ""), species=species, workers=workers)


def _check_supplement_rules_sha256(supplement, rules_sha256):
    """Strictly check supplement.rules_sha256 without ever substituting target rules_sha256."""
    if "rules_sha256" not in supplement:
        detail = (
            "supplement is missing required rules_sha256; cannot substitute target rules "
            f"{rules_sha256}"
        )
        return (
            False,
            dict(
                status="missing",
                matched=False,
                supplement_rules_sha256=None,
                target_rules_sha256=rules_sha256,
            ),
            dict(
                code="supplement_rules_sha256_missing",
                target="supplement.rules_sha256",
                detail=detail,
                owner="input",
            ),
        )
    raw_sha = supplement["rules_sha256"]
    if raw_sha is None:
        detail = (
            "supplement rules_sha256 is null; explicit 64-char lowercase hex rules binding "
            f"matching {rules_sha256} is required"
        )
        return (
            False,
            dict(
                status="null",
                matched=False,
                supplement_rules_sha256=None,
                target_rules_sha256=rules_sha256,
            ),
            dict(
                code="supplement_rules_sha256_null",
                target="supplement.rules_sha256",
                detail=detail,
                owner="input",
            ),
        )
    if isinstance(raw_sha, str) and not raw_sha.strip():
        detail = (
            "supplement rules_sha256 is empty; explicit 64-char lowercase hex rules binding "
            f"matching {rules_sha256} is required"
        )
        return (
            False,
            dict(
                status="empty",
                matched=False,
                supplement_rules_sha256=raw_sha,
                target_rules_sha256=rules_sha256,
            ),
            dict(
                code="supplement_rules_sha256_empty",
                target="supplement.rules_sha256",
                detail=detail,
                owner="input",
            ),
        )
    if not _hex64(raw_sha):
        detail = (
            f"supplement rules_sha256 {raw_sha!r} is invalid; expected 64-char lowercase hex string"
        )
        return (
            False,
            dict(
                status="invalid",
                matched=False,
                supplement_rules_sha256=raw_sha,
                target_rules_sha256=rules_sha256,
            ),
            dict(
                code="supplement_rules_sha256_invalid",
                target="supplement.rules_sha256",
                detail=detail,
                owner="input",
            ),
        )
    if raw_sha != rules_sha256:
        detail = (
            f"supplement rules_sha256 {raw_sha!r} does not match bound rules {rules_sha256}"
        )
        return (
            False,
            dict(
                status="mismatch",
                matched=False,
                supplement_rules_sha256=raw_sha,
                target_rules_sha256=rules_sha256,
            ),
            dict(
                code="supplement_rules_sha256_mismatch",
                target="supplement.rules_sha256",
                detail=detail,
                owner="input",
            ),
        )
    return (
        True,
        dict(
            status="matched",
            matched=True,
            supplement_rules_sha256=raw_sha,
            target_rules_sha256=rules_sha256,
        ),
        None,
    )


def validate_supplement(supplement, *, build, dat_sha256, rules_sha256, allow_unbound_draft=False):
    """Validate an authorized version-matched supplement for non-DAT behavior/map inputs.

    Strictly requires supplement.rules_sha256 to be a 64-char lowercase hex string matching
    the bound target rules_sha256. Missing, null, empty, invalid, or mismatched rules_sha256
    always raises ValueError unless ``allow_unbound_draft=True`` (for report-only diagnostics).
    """
    require(isinstance(supplement, dict) and supplement.get("schema") == SUPPLEMENT_SCHEMA,
            f"expected supplement schema {SUPPLEMENT_SCHEMA}")
    extra = set(supplement) - _SUPPLEMENT_KEYS
    require(not extra, f"unknown supplement keys: {sorted(extra)}")
    require(_is_int(supplement.get("build")) and supplement["build"] == build,
            f"supplement build {supplement.get('build')!r} does not match target build {build}")
    require(_hex64(supplement.get("dat_sha256")) and supplement["dat_sha256"] == dat_sha256,
            "supplement dat_sha256 does not match the extracted DAT")
    ok_sha, binding_info, binding_blocker = _check_supplement_rules_sha256(supplement, rules_sha256)
    if not ok_sha and not allow_unbound_draft:
        raise ValueError(binding_blocker["detail"])
    if "note" in supplement:
        require(isinstance(supplement["note"], str), "supplement.note must be a string")

    behavior_params = supplement.get("behavior_parameters", {})
    require(isinstance(behavior_params, dict), "supplement.behavior_parameters must be an object")
    for sp_name, fields in behavior_params.items():
        require(isinstance(sp_name, str) and sp_name and isinstance(fields, dict),
                f"invalid supplement.behavior_parameters.{sp_name}")
        for field_name, entry in fields.items():
            require(field_name in BEHAVIOR_ONLY_FIELDS,
                    f"unsupported behavior parameter {sp_name}.{field_name}: DAT fields cannot be overridden here")
            require(isinstance(entry, dict), f"behavior parameter {sp_name}.{field_name} must be an object")
            allowed = {"value", "origin", "evidence", "source_file", "source_sha256"}
            require(not (set(entry) - allowed), f"unknown keys in behavior parameter {sp_name}.{field_name}")
            origin = entry.get("origin")
            require(origin in ORIGINS,
                    f"invalid origin {origin!r} on {sp_name}.{field_name} (illustrative/demo origins are refused)")
            require(isinstance(entry.get("evidence"), str) and entry["evidence"].strip(),
                    f"behavior parameter {sp_name}.{field_name} requires non-empty evidence")
            if "source_sha256" in entry and entry["source_sha256"] is not None:
                require(_hex64(entry["source_sha256"]),
                        f"invalid source_sha256 on {sp_name}.{field_name}")
            val = entry.get("value")
            if origin == "unknown":
                require(val is None, f"unknown parameter {sp_name}.{field_name} must have value=null")
            else:
                require(_is_num(val), f"behavior parameter {sp_name}.{field_name} requires a finite number")
                if field_name in MAY_BE_ZERO:
                    require(val >= 0, f"{sp_name}.{field_name} must be >= 0")
                else:
                    require(val > 0, f"{sp_name}.{field_name} must be > 0")

    grouping_spread = supplement.get("grouping_spread")
    if grouping_spread is not None:
        require(isinstance(grouping_spread, dict) and set(grouping_spread) <= {"tight", "loose"},
                "supplement.grouping_spread may only define 'tight' and/or 'loose'")
        for mode, val in grouping_spread.items():
            require(_is_num(val) and val >= 0, f"supplement.grouping_spread.{mode} must be >= 0")

    maps = supplement.get("maps", {})
    require(isinstance(maps, dict), "supplement.maps must be an object")
    for terrain, spec in maps.items():
        require(isinstance(terrain, str) and terrain and isinstance(spec, dict),
                f"invalid map spec for terrain {terrain!r}")
        kind = spec.get("kind")
        require(kind in ("rms", "table"), f"map spec for {terrain!r} must have kind 'rms' or 'table'")
        if kind == "rms":
            allowed_m = {"kind", "path", "sha256", "includes_dir", "defines", "allow_empty"}
            require(not (set(spec) - allowed_m), f"unknown keys in rms map spec {terrain!r}")
            require(isinstance(spec.get("path"), str) and spec["path"], f"rms map {terrain!r} requires path")
            if "sha256" in spec and spec["sha256"] is not None:
                require(_hex64(spec["sha256"]), f"invalid sha256 on rms map {terrain!r}")
        else:
            allowed_m = {"kind", "source_file", "source_sha256", "origin", "evidence", "groups", "allow_empty"}
            require(not (set(spec) - allowed_m), f"unknown keys in table map spec {terrain!r}")
            require(isinstance(spec.get("source_file"), str) and spec["source_file"],
                    f"table map {terrain!r} requires source_file")
            require(_hex64(spec.get("source_sha256")), f"table map {terrain!r} requires 64-hex source_sha256")
            require(spec.get("origin") in NON_UNKNOWN_ORIGINS,
                    f"table map {terrain!r} origin must be in {NON_UNKNOWN_ORIGINS}")
            require(isinstance(spec.get("evidence"), str) and spec["evidence"].strip(),
                    f"table map {terrain!r} requires non-empty evidence")
            require(isinstance(spec.get("groups"), list), f"table map {terrain!r} requires groups list")

    req_terrains = supplement.get("required_terrains")
    if req_terrains is not None:
        require(
            isinstance(req_terrains, list)
            and req_terrains
            and all(isinstance(t, str) and t for t in req_terrains)
            and len(set(req_terrains)) == len(req_terrains),
            "supplement.required_terrains must be a non-empty list of unique terrain names",
        )

    replaces = supplement.get("replaces")
    if replaces is not None:
        require(isinstance(replaces, list) and all(isinstance(s, str) and s for s in replaces),
                "supplement.replaces must be a list of harvest source names")
    return binding_info, binding_blocker


# ---------------------------------------------------------------------------
# Strict DAT extraction for wildlife + hunter/shepherd roles
# ---------------------------------------------------------------------------

def _extract_type50(u, graphics=None, units=None):
    t50 = getattr(u, "type_50", None)
    if t50 is None:
        return None
    attacks = data.class_values(getattr(t50, "attacks", ()) or ())
    armors = data.class_values(getattr(t50, "armours", ()) or ())
    attack_entries = [[a.class_, a.amount] for a in (getattr(t50, "attacks", ()) or ())]
    armor_entries = [[a.class_, a.amount] for a in (getattr(t50, "armours", ()) or ())]
    proj_id = getattr(t50, "projectile_unit_id", -1)
    proj_speed = None
    if units is not None and _is_int(proj_id) and 0 <= proj_id < len(units) and units[proj_id] is not None:
        proj_speed = _round6(units[proj_id].speed)
    atk_gfx = getattr(t50, "attack_graphic", -1)
    frame_delay = getattr(t50, "frame_delay", None)
    delay_s = None
    if (
        graphics is not None
        and _is_int(atk_gfx)
        and 0 <= atk_gfx < len(graphics)
        and graphics[atk_gfx] is not None
        and frame_delay is not None
        and getattr(graphics[atk_gfx], "frame_duration", 0) > 0
    ):
        delay_s = _round6(graphics[atk_gfx].frame_duration * frame_delay)
    return dict(
        displayed_attack=getattr(t50, "displayed_attack", None),
        base_armor=getattr(t50, "base_armor", None),
        max_range=_round6(t50.max_range) if getattr(t50, "max_range", None) is not None else None,
        min_range=_round6(t50.min_range) if getattr(t50, "min_range", None) is not None else None,
        reload_time=_round6(t50.reload_time) if getattr(t50, "reload_time", None) is not None else None,
        accuracy_percent=getattr(t50, "accuracy_percent", None),
        frame_delay=frame_delay,
        attack_delay_s=delay_s,
        projectile_unit_id=proj_id,
        projectile_speed=proj_speed,
        blast_width=_round6(t50.blast_width) if getattr(t50, "blast_width", None) is not None else None,
        blast_attack_level=getattr(t50, "blast_attack_level", None),
        attacks=attacks,
        attack_entries=attack_entries,
        armors=armors,
        armor_entries=armor_entries,
    )


def _extract_bird(u):
    bird = getattr(u, "bird", None)
    if bird is None:
        return None
    tasks = []
    for t in getattr(bird, "tasks", ()) or ():
        tasks.append(dict(
            action=getattr(t, "action_type", None),
            target_id=getattr(t, "unit_id", -1),
            target_class=getattr(t, "class_id", -1),
            input=getattr(t, "resource_in", -1),
            output=getattr(t, "resource_out", -1),
            multiplier=getattr(t, "resource_multiplier", -1),
            work=_round6(t.work_value_1) if getattr(t, "work_value_1", None) is not None else None,
            secondary_work=_round6(t.work_value_2) if getattr(t, "work_value_2", None) is not None else None,
            work_range=_round6(t.work_range) if getattr(t, "work_range", None) is not None else None,
        ))
    search_r = getattr(bird, "search_radius", None)
    work_r = getattr(bird, "work_rate", None)
    return dict(
        search_radius=_round6(search_r) if search_r is not None else None,
        work_rate=_round6(work_r) if work_r is not None else None,
        drop_sites=list(dict.fromkeys(getattr(bird, "drop_sites", ()) or ())),
        tasks=tasks,
    )


def _storages(u):
    rows = []
    for s in getattr(u, "resource_storages", ()) or ():
        if getattr(s, "type", -1) >= 0:
            rows.append([s.type, _round6(s.amount), getattr(s, "flag", 0)])
    return rows


def _food_by_type(storage_rows):
    totals = {}
    for rtype, amount, _ in storage_rows:
        if rtype in ALL_FOOD_STORAGE_CODES:
            key = str(rtype)
            totals[key] = _round6(totals.get(key, 0.0) + amount)
    return totals


def _unit_snapshot(u, *, graphics=None, units=None, labels_en=None, labels_zh=None):
    storages = _storages(u)
    cx = getattr(u, "collision_size_x", None)
    cy = getattr(u, "collision_size_y", None)
    clearance = getattr(u, "clearance_size", None)
    dead_id = getattr(u, "dead_unit_id", -1)
    dead_food = {}
    if units is not None and _is_int(dead_id) and 0 <= dead_id < len(units) and units[dead_id] is not None:
        dead_food = _food_by_type(_storages(units[dead_id]))
    speed = getattr(u, "speed", None)
    los = getattr(u, "line_of_sight", None)
    decay = getattr(u, "resource_decay", None)
    dll = getattr(u, "language_dll_name", -1)
    return dict(
        id=u.id,
        internal_name=u.name,
        name_en=(labels_en or {}).get(dll, u.name),
        name_zh=(labels_zh or {}).get(dll),
        dat_type=getattr(u, "type", None),
        class_id=getattr(u, "class_", None),
        hide_in_editor=bool(getattr(u, "hide_in_editor", 0)),
        enabled=bool(getattr(u, "enabled", 0)),
        hp=getattr(u, "hit_points", None),
        speed=_round6(speed) if speed is not None else None,
        los=_round6(los) if los is not None else None,
        collision=[_round6(cx), _round6(cy)] if cx is not None and cy is not None else None,
        clearance=[_round6(v) for v in clearance] if clearance is not None else None,
        terrain_restriction=getattr(u, "terrain_restriction", None),
        resource_capacity=getattr(u, "resource_capacity", None),
        resource_decay=_round6(decay) if decay is not None else None,
        resource_storages=storages,
        food_by_storage_type=_food_by_type(storages),
        dead_unit_id=dead_id,
        dead_unit_food_storages=dead_food,
        type_50=_extract_type50(u, graphics=graphics, units=units),
        bird=_extract_bird(u),
    )


def _compare_civ_slots(raw, uid, base_civs, graphics=None, labels_en=None, labels_zh=None):
    """Compare one unit slot in Gaia (0) against all base civilizations."""
    gaia_units = raw.civs[0].units
    require(0 <= uid < len(gaia_units) and gaia_units[uid] is not None,
            f"DAT Gaia slot {uid} is empty or out of range")
    require(gaia_units[uid].id == uid, f"misaligned DAT Gaia unit slot {uid}")
    gaia_snap = _unit_snapshot(gaia_units[uid], graphics=graphics, units=gaia_units,
                               labels_en=labels_en, labels_zh=labels_zh)
    compared_keys = ("class_id", "hp", "speed", "los", "collision", "resource_capacity",
                     "resource_decay", "food_by_storage_type", "type_50")
    variants = {}
    missing_civs = []
    for cid in base_civs:
        cunits = raw.civs[cid].units
        if uid >= len(cunits) or cunits[uid] is None:
            missing_civs.append(cid)
            continue
        require(cunits[uid].id == uid, f"misaligned DAT unit slot {uid} in civ {cid}")
        csnap = _unit_snapshot(cunits[uid], graphics=graphics, units=cunits,
                               labels_en=labels_en, labels_zh=labels_zh)
        for key in compared_keys:
            if csnap[key] != gaia_snap[key]:
                variants.setdefault(key, []).append(cid)
    gaia_snap["civ_variants"] = {k: sorted(v) for k, v in sorted(variants.items())}
    gaia_snap["missing_in_civs"] = sorted(missing_civs)
    return gaia_snap


def _check_intake_receipt(dat_intake):
    require(
        isinstance(dat_intake, dict)
        and dat_intake.get("schema") == dat_strict.SCHEMA
        and _hex64(dat_intake.get("file_sha256"))
        and _hex64(dat_intake.get("parser_sha256"))
        and dat_intake.get("states", {}).get("structure") == "complete"
        and dat_intake.get("states", {}).get("conversion") == "admitted"
        and not dat_intake.get("admission", {}).get("refusals"),
        "DAT intake receipt must show schema=ab.dat.intake.v1, structure=complete and conversion=admitted",
    )


def extract_source_from_dat(
    raw,
    *,
    build,
    dat_intake,
    inventory,
    airesourcetypes,
    dropsites,
    labels_en,
    labels_zh,
    bindings,
    base_civs=None,
):
    """Extract raw DAT wildlife + hunter/shepherd snapshot after verifying strict DAT admission."""
    require(_is_int(build) and build > 0, "positive integer build is required")
    _check_intake_receipt(dat_intake)
    checked_bindings = validate_bindings(bindings)
    civ_indices = (
        sorted(base_civs)
        if base_civs is not None
        else list(range(1, len(raw.civs)))
    )
    require(len(raw.civs) >= 1 and raw.civs[0].units, "DAT lacks Gaia civilization unit table")
    graphics = getattr(raw, "graphics", None)

    ai_nodes = {}
    for group in (airesourcetypes or {}).get("ResourceTypes", ()):
        res_name = str(group.get("Resource", "")).lower()
        for item in group.get("Types", ()):
            ai_nodes[int(item["ID"])] = dict(resource=res_name, name=item.get("Name", ""))

    units_out = {}
    for sp_key, row in sorted(checked_bindings["species"].items(), key=lambda kv: kv[1]["unit_id"]):
        uid = row["unit_id"]
        snap = _compare_civ_slots(raw, uid, civ_indices, graphics=graphics,
                                  labels_en=labels_en, labels_zh=labels_zh)
        snap["in_airesourcetypes"] = ai_nodes.get(uid)
        units_out[str(uid)] = snap

    workers_out = {}
    for role, wspec in sorted(checked_bindings["workers"].items()):
        for uid in wspec["unit_ids"]:
            snap = _compare_civ_slots(raw, uid, civ_indices, graphics=graphics,
                                      labels_en=labels_en, labels_zh=labels_zh)
            # Extract player resource work multipliers referenced by matching gather tasks.
            mults = {}
            mult_variants = {}
            for t in (snap["bird"] or {}).get("tasks", ()):
                m_idx = t.get("multiplier", -1)
                if _is_int(m_idx) and m_idx >= 0:
                    civ_vals = {}
                    for cid in (0, *civ_indices):
                        res_arr = getattr(raw.civs[cid], "resources", ())
                        if m_idx < len(res_arr):
                            civ_vals[cid] = _round6(res_arr[m_idx])
                    unique_vals = set(civ_vals.values())
                    if len(unique_vals) == 1:
                        mults[str(m_idx)] = unique_vals.pop()
                    elif unique_vals:
                        mults[str(m_idx)] = civ_vals.get(0)
                        mult_variants[str(m_idx)] = {str(k): v for k, v in sorted(civ_vals.items())}
            snap["player_multipliers"] = mults
            snap["player_multiplier_variants"] = mult_variants
            workers_out[str(uid)] = snap

    livestock_drops = []
    for row in (dropsites or {}).get("drop_site_list", ()):
        if row.get("accepts_livestock"):
            livestock_drops.append(dict(
                building_id=row["building_id"],
                worker_class=row.get("worker_object_group"),
                worker_ids=list(row.get("worker_object_list", ())),
                civ_ids=list(row.get("target_civs", ())),
            ))

    inv_files = (inventory or {}).get("files", {})
    dat_sha = dat_intake["file_sha256"]
    if data.RULES in inv_files:
        require(inv_files[data.RULES] == dat_sha, "inventory DAT SHA-256 differs from intake receipt")

    return dict(
        schema=SOURCE_SCHEMA,
        build=build,
        dat_version=raw.version,
        dat_sha256=dat_sha,
        dat_intake=deepcopy(dat_intake),
        inventory_sha256=sha256(data.encode(inventory)).hexdigest(),
        airesourcetypes_sha256=inv_files.get(f"{data.DAT}/airesourcetypes.json"),
        dropsites_sha256=inv_files.get(f"{data.DAT}/dropsites.json"),
        labels_en_sha256=inv_files.get(data.LABELS.format("en")),
        labels_zh_sha256=inv_files.get(data.LABELS.format("zh")),
        base_civ_count=len(civ_indices),
        units=units_out,
        workers=workers_out,
        livestock_drops=livestock_drops,
    )


def _unqualified(doc, name, required=False):
    for flag in FLAGS if isinstance(doc, dict) else ():
        require(
            doc.get(flag, None if required else False) is False,
            f"{name} must state {flag}=false, found {doc.get(flag)!r}. No conversion is qualified yet",
        )
    return doc


def _release_home(build, root=None):
    require(_is_int(build) and build > 0, "a positive in-game Build number is required")
    return (Path(root) if root else data.WORK / "releases") / str(build)


def _release_install(folder, files, meta):
    """Create a complete write-once folder matching conversion_release.install()."""
    payload = {name: data.encode(doc) for name, doc in files.items()}
    payload[MANIFEST] = data.encode(dict(meta, files={k: sha256(v).hexdigest() for k, v in sorted(payload.items())}))
    if folder.exists():
        same = (
            not folder.is_symlink()
            and {p.name for p in folder.iterdir()} == payload.keys()
            and all((folder / k).read_bytes() == v for k, v in payload.items())
        )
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


def _release_load(folder, build, schema):
    """Load and verify a write-once folder matching conversion_release.load()."""
    manifest_path = folder / MANIFEST
    require(manifest_path.is_file(), f"no {folder.name} release manifest for Build {build}")
    meta = parse_strict(manifest_path.read_bytes())
    require(meta.get("schema") == schema, f"{folder.name} is not a {schema} folder")
    require(_is_int(meta.get("build")) and meta["build"] == build,
            f"requested Build {build}, folder holds Build {meta.get('build')}")
    _unqualified(meta, f"{folder.name}/{MANIFEST}", required=True)
    require({p.name for p in folder.iterdir()} == {MANIFEST, *meta["files"]}, "missing or unlisted release file")
    files = {}
    for name, expected in meta["files"].items():
        raw = (folder / name).read_bytes()
        require(sha256(raw).hexdigest() == expected, f"{name} changed after publication")
        files[name] = _unqualified(parse_strict(raw), f"{folder.name}/{name}")
    return files, meta


def _pinned_bindings():
    """Read pinned release inventories from experiments/catalog/releases-v1.json."""
    doc = load_strict(REGISTRY)
    out = {}
    for b_str, row in doc.get("releases", {}).items():
        b_row = row.get("binding")
        if b_row is None:
            continue
        pin = data.load(data.ROOT / b_row["sources"])
        out[int(b_str)] = pin
    return out


def extract_from_game(game, build, bindings, *, wheel=None):
    """Strictly read an authorized local AoE2 DE installation and extract wildlife DAT source."""
    game = Path(game)
    wheel = Path(wheel) if wheel else data.WORK / "wheels" / data.WHEEL
    observed = data.inventory(game)
    pinned_map = _pinned_bindings()
    for other, pin in pinned_map.items():
        if other != build:
            require(
                pin["inventory"] != observed,
                f"this installation is the pinned Build {other}, not {build}",
            )
    if build in pinned_map:
        data.check_sources(observed, pinned_map[build]["inventory"])
    reading = {}
    raw = data.read_dat(game / data.RULES, wheel, reading)
    require(data.inventory(game) == observed, "installation changed while reading")
    folder = game / data.DAT
    civ_catalog = data.load(folder / "civilizations.json")["civilization_list"]
    base_civs = [i for i, c in enumerate(civ_catalog) if i > 0 and c.get("era") == "base"]
    return extract_source_from_dat(
        raw,
        build=build,
        dat_intake=reading,
        inventory=observed,
        airesourcetypes=data.load(folder / "airesourcetypes.json"),
        dropsites=data.load(folder / "dropsites.json"),
        labels_en=data.labels(game / data.LABELS.format("en")),
        labels_zh=data.labels(game / data.LABELS.format("zh")),
        bindings=bindings,
        base_civs=base_civs,
    )


def discover_gaia_animals(raw, *, airesourcetypes=None, labels_en=None, classes=DAT_ANIMAL_CLASSES):
    """Read-only local inspection helper listing candidate Gaia animal slots by DAT class."""
    ai_ids = set()
    for group in (airesourcetypes or {}).get("ResourceTypes", ()):
        if str(group.get("Resource", "")).lower() == "food":
            for item in group.get("Types", ()):
                ai_ids.add(int(item["ID"]))
    rows = []
    gaia_units = raw.civs[0].units
    for uid, u in enumerate(gaia_units):
        if u is None:
            continue
        if u.class_ not in classes and uid not in ai_ids:
            continue
        if getattr(u, "type", None) in DECORATION | PROJECTILE:
            continue
        snap = _unit_snapshot(u, graphics=getattr(raw, "graphics", None),
                              units=gaia_units, labels_en=labels_en)
        rows.append(dict(
            id=uid,
            internal_name=snap["internal_name"],
            name_en=snap["name_en"],
            dat_type=snap["dat_type"],
            class_id=snap["class_id"],
            hp=snap["hp"],
            speed=snap["speed"],
            los=snap["los"],
            food_by_storage_type=snap["food_by_storage_type"],
            resource_decay=snap["resource_decay"],
            displayed_attack=(snap["type_50"] or {}).get("displayed_attack"),
            attacks=(snap["type_50"] or {}).get("attacks"),
            armors=(snap["type_50"] or {}).get("armors"),
            in_airesourcetypes=uid in ai_ids,
        ))
    return rows


# ---------------------------------------------------------------------------
# Conversion, Provenance Audit & Contract Validation
# ---------------------------------------------------------------------------

def _record_field(value, origin, source_ref, *, raw=None, notes=()):
    require(origin in ORIGINS, f"invalid origin {origin!r}")
    return dict(
        value=value,
        origin=origin,
        source_ref=source_ref,
        raw_value=raw,
        notes=sorted(set(notes)),
    )


def _extract_hunter_and_harvest(source, bindings, rules_meta, opening_book, blockers, notices):
    """Extract villager hunter combat stats and audit herd/hunt gathering parameters."""
    workers_src = source["workers"]
    hunters_out = {}
    hunter_audit = {}
    harvest_audit = {}
    hunter_attack_class = None

    for role, wspec in sorted(bindings["workers"].items()):
        unit_key, uids = wspec["unit_key"], wspec["unit_ids"]
        records = [workers_src.get(str(uid)) for uid in uids]
        missing = [uid for uid, rec in zip(uids, records) if rec is None]
        if missing:
            blockers.append(dict(
                code="missing_worker_dat_record",
                target=f"workers.{role}",
                detail=f"missing worker unit IDs {missing} in wildlife source",
                owner="input",
            ))
            continue

        # Audit gathering task + effective rate + capacity across male/female worker forms.
        gather_tuples = set()
        task_errors = []
        for uid, rec in zip(uids, records):
            bird = rec.get("bird")
            if not bird:
                task_errors.append(f"worker {uid} lacks bird/tasks")
                continue
            matches = [
                t for t in bird.get("tasks", ())
                if t.get("action") in (5, 110)
                and t.get("target_id") == wspec["target_id"]
                and t.get("target_class") == wspec["target_class"]
                and t.get("input") == wspec["input"]
            ]
            if len(matches) != 1:
                task_errors.append(f"worker {uid} has {len(matches)} matching {role} tasks (expected 1)")
                continue
            t = matches[0]
            m_idx = str(t.get("multiplier", -1))
            mult = rec.get("player_multipliers", {}).get(m_idx)
            wrate = bird.get("work_rate")
            cap = rec.get("resource_capacity")
            twork = t.get("work")
            if not (_is_num(wrate) and wrate > 0 and _is_int(cap) and cap > 0
                    and _is_num(twork) and twork > 0 and _is_num(mult) and mult > 0):
                task_errors.append(f"worker {uid} has invalid work rate/capacity/multiplier")
                continue
            if rec.get("player_multiplier_variants"):
                notices.append(f"worker_multiplier_civ_variants:{role}:{uid}")
            if rec.get("civ_variants"):
                notices.append(f"worker_civ_variants:{role}:{uid}")
            gather_tuples.add((_round6(wrate * twork * mult), cap, _round6(wrate), _round6(twork), _round6(mult)))

        if task_errors:
            blockers.append(dict(
                code="invalid_worker_gather_task",
                target=f"workers.{role}",
                detail="; ".join(task_errors),
                owner="input",
            ))
        elif len(gather_tuples) != 1:
            blockers.append(dict(
                code="worker_forms_disagree",
                target=f"workers.{role}",
                detail=f"worker forms {uids} have inconsistent gather rates/capacities",
                owner="converter",
            ))
        else:
            eff_rate, cap, wrate, twork, mult = gather_tuples.pop()
            hcheck = dict(
                role=role,
                unit_key=unit_key,
                unit_ids=list(uids),
                effective_rate=_record_field(
                    eff_rate, "provable_derivation",
                    f"dat:workers:{'+'.join(map(str, uids))}.work_rate*task.work*player_mult",
                    raw=dict(work_rate=wrate, task_work=twork, player_multiplier=mult),
                ),
                capacity=_record_field(
                    cap, "direct_source",
                    f"dat:workers:{'+'.join(map(str, uids))}.resource_capacity",
                    raw=cap,
                ),
                opening_comparison=None,
            )
            if opening_book is not None:
                h_cfg = (opening_book.get("systems") or {}).get("harvest") or {}
                h_sources = h_cfg.get("sources")
                if h_sources is None:
                    notices.append("opening_uses_default_harvest_sources_not_dat_work")
                elif role in h_sources:
                    scfg = h_sources[role]
                    base_food_rate = rules_meta["rates"].get("food", 0)
                    book_mult = scfg.get("rate_multiplier", 1.0) * (
                        scfg.get("gatherer_multipliers") or {}
                    ).get(unit_key, 1.0)
                    book_rate = _round6(base_food_rate * book_mult)
                    base_cap = rules_meta["types"].get(unit_key, {}).get("capacity")
                    book_cap = (scfg.get("gatherer_capacities") or {}).get(unit_key, base_cap)
                    rate_ok = abs(book_rate - eff_rate) < 1e-4
                    cap_ok = book_cap == cap
                    hcheck["opening_comparison"] = dict(
                        harvest_source=role,
                        opening_effective_rate=book_rate,
                        rate_matches=rate_ok,
                        opening_capacity=book_cap,
                        capacity_matches=cap_ok,
                        opening_decay_rate=scfg.get("decay_rate"),
                    )
                    if not rate_ok:
                        notices.append(f"opening_harvest_rate_differs:{role}")
                    if not cap_ok:
                        notices.append(f"opening_harvest_capacity_differs:{role}")
                else:
                    notices.append(f"opening_missing_harvest_source:{role}")
            harvest_audit[role] = hcheck

        if role != "hunt":
            continue

        # Validate hunter unit exists in bound Rules and can gather food.
        rtype = rules_meta["types"].get(unit_key)
        if rtype is None or "food" not in rtype["gathers"]:
            blockers.append(dict(
                code="invalid_hunter_rules_unit",
                target=f"hunters.{unit_key}",
                detail=f"unit {unit_key!r} is missing from bound rules or cannot gather food",
                owner="converter",
            ))

        # Extract hunter combat parameters (bow range, damage, reload) from DAT type_50.
        combat_rows = []
        combat_errors = []
        for uid, rec in zip(uids, records):
            t50 = rec.get("type_50")
            if not t50:
                combat_errors.append(f"hunter {uid} lacks type_50 combat block")
                continue
            atk_map = t50.get("attacks") or {}
            primaries = [cls for cls in ("3", "4") if atk_map.get(cls, 0) > 0]
            if len(primaries) != 1:
                combat_errors.append(f"hunter {uid} has ambiguous primary attack classes {primaries}")
                continue
            pcls = primaries[0]
            dmg = atk_map[pcls]
            disp = t50.get("displayed_attack")
            if disp is not None and disp != dmg:
                combat_errors.append(f"hunter {uid} displayed_attack {disp} != class {pcls} attack {dmg}")
                continue
            rng = t50.get("max_range")
            rld = t50.get("reload_time")
            extra_atk = {k: v for k, v in atk_map.items() if k != pcls and v != 0}
            combat_rows.append((
                pcls,
                dmg,
                rng,
                rld,
                tuple(sorted(extra_atk.items())),
                t50.get("accuracy_percent"),
                t50.get("projectile_unit_id"),
                t50.get("attack_delay_s"),
            ))

        if combat_errors:
            blockers.append(dict(
                code="invalid_hunter_combat_data",
                target=f"hunters.{unit_key}",
                detail="; ".join(combat_errors),
                owner="input",
            ))
            hunters_out[unit_key] = {"range": None, "damage": None, "reload": None}
            continue

        if len(set(combat_rows)) != 1:
            blockers.append(dict(
                code="hunter_forms_disagree",
                target=f"hunters.{unit_key}",
                detail=f"hunter forms {uids} disagree on combat fields",
                owner="converter",
            ))
            hunters_out[unit_key] = {"range": None, "damage": None, "reload": None}
            continue

        pcls, dmg, rng, rld, extra_atk, acc, proj_id, delay_s = combat_rows[0]
        hunter_attack_class = pcls
        src_ref = f"dat:workers:{'+'.join(map(str, uids))}.type_50"
        h_fields = {}

        if _is_num(rng) and rng > 0:
            h_fields["range"] = _record_field(rng, "direct_source", f"{src_ref}.max_range", raw=rng)
        else:
            h_fields["range"] = _record_field(None, "unknown", f"{src_ref}.max_range", raw=rng)
            blockers.append(dict(
                code="unknown_hunter_field",
                target=f"hunters.{unit_key}.range",
                detail=f"hunter max_range must be positive, got {rng!r}",
                owner="input",
            ))

        dmg_notes = []
        if extra_atk:
            dmg_notes.append("hunter_bonus_attack_classes_omitted")
        if acc is not None and acc < 100:
            dmg_notes.append("hunter_accuracy_omitted_by_sim")
        if _is_int(proj_id) and proj_id >= 0:
            dmg_notes.append("hunter_projectile_flight_omitted_by_sim")
        if delay_s is not None and delay_s > 0:
            dmg_notes.append("hunter_windup_omitted_by_sim")
        if _is_num(dmg) and dmg > 0:
            dmg_origin = "engine_approximation" if dmg_notes else "direct_source"
            h_fields["damage"] = _record_field(
                dmg, dmg_origin, f"{src_ref}.attacks.{pcls}",
                raw=dict(primary_class=int(pcls), attack_type="pierce" if pcls == "3" else "melee",
                         value=dmg, extra_classes=dict(extra_atk), accuracy=acc,
                         projectile_id=proj_id, attack_delay_s=delay_s),
                notes=dmg_notes,
            )
        else:
            h_fields["damage"] = _record_field(None, "unknown", f"{src_ref}.attacks", raw=dmg)
            blockers.append(dict(
                code="unknown_hunter_field",
                target=f"hunters.{unit_key}.damage",
                detail=f"hunter damage must be positive, got {dmg!r}",
                owner="input",
            ))

        if _is_num(rld) and rld > 0:
            h_fields["reload"] = _record_field(rld, "direct_source", f"{src_ref}.reload_time", raw=rld)
        else:
            h_fields["reload"] = _record_field(None, "unknown", f"{src_ref}.reload_time", raw=rld)
            blockers.append(dict(
                code="unknown_hunter_field",
                target=f"hunters.{unit_key}.reload",
                detail=f"hunter reload_time must be positive, got {rld!r}",
                owner="input",
            ))

        hunters_out[unit_key] = {k: h_fields[k]["value"] for k in ("range", "damage", "reload")}
        hunter_audit[unit_key] = dict(
            unit_ids=list(uids),
            attack_type="pierce" if pcls == "3" else "melee",
            fields=h_fields,
        )

    return hunters_out, hunter_audit, harvest_audit, hunter_attack_class


def _extract_species_record(
    sp_key,
    binding,
    unit,
    *,
    hunter_attack_class,
    behavior_params,
    opening_book,
    blockers,
    notices,
):
    """Extract all DAT + supplement fields for one species and build its field provenance table."""
    uid = binding["unit_id"]
    behavior = binding["behavior"]
    required_fields, optional_fields = NEEDS[behavior]
    all_sim_fields = (*required_fields, *optional_fields)
    src_prefix = f"dat:unit:{uid}"
    fields = {}
    aux = {}

    if unit is None:
        blockers.append(dict(
            code="missing_dat_unit",
            target=f"species.{sp_key}",
            detail=f"DAT unit_id {uid} not found in wildlife source",
            owner="input",
        ))
        return None, dict(unit_id=uid, behavior=behavior, alias_of=binding["alias_of"], fields=fields, aux=aux)

    if unit.get("id") != uid:
        blockers.append(dict(
            code="misaligned_dat_unit_id",
            target=f"species.{sp_key}",
            detail=f"slot key {uid} holds unit id {unit.get('id')!r}",
            owner="input",
        ))
    if unit.get("dat_type") in DECORATION | PROJECTILE:
        blockers.append(dict(
            code="non_living_dat_unit",
            target=f"species.{sp_key}",
            detail=f"DAT unit {uid} has non-living type {unit.get('dat_type')!r}",
            owner="input",
        ))
    if binding["expected_class_id"] is not None and unit.get("class_id") != binding["expected_class_id"]:
        blockers.append(dict(
            code="class_id_mismatch",
            target=f"species.{sp_key}",
            detail=f"DAT unit {uid} has class_id {unit.get('class_id')!r}, expected {binding['expected_class_id']}",
            owner="input",
        ))
    if unit.get("civ_variants"):
        notices.append(f"species_civ_variants:{sp_key}")
    if unit.get("missing_in_civs"):
        notices.append(f"species_missing_in_some_civs:{sp_key}")

    # 1. Food storage check
    raw_storages = unit.get("resource_storages") or []
    all_food_total = sum(amt for rtype, amt, _ in raw_storages if rtype in ALL_FOOD_STORAGE_CODES)
    if behavior == "predator":
        if all_food_total > 0:
            blockers.append(dict(
                code="predator_has_food_storage",
                target=f"species.{sp_key}.food",
                detail=f"predator unit {uid} carries food storage {all_food_total}",
                owner="input",
            ))
        aux["food_storages"] = _record_field(0, "direct_source", f"{src_prefix}.resource_storages",
                                             raw=unit.get("food_by_storage_type"))
    else:
        allowed_codes = set(binding["food_storage_types"])
        matched_entries = [(rtype, amt) for rtype, amt, _ in raw_storages if rtype in allowed_codes and amt != 0]
        total = sum(amt for _, amt in matched_entries)
        if not matched_entries or not _is_num(total) or total <= 0:
            fields["food"] = _record_field(None, "unknown", f"{src_prefix}.resource_storages",
                                           raw=unit.get("food_by_storage_type"))
            blockers.append(dict(
                code="unknown_species_field",
                target=f"species.{sp_key}.food",
                detail=f"unit {uid} has no positive food in storage codes {sorted(allowed_codes)}",
                owner="input",
            ))
        elif abs(total - round(total)) >= 1e-6:
            fields["food"] = _record_field(None, "unknown", f"{src_prefix}.resource_storages",
                                           raw=unit.get("food_by_storage_type"),
                                           notes=("fractional_food_amount",))
            blockers.append(dict(
                code="fractional_food_amount",
                target=f"species.{sp_key}.food",
                detail=f"unit {uid} has fractional food amount {total}; sim.wildlife.v1 requires int >= 1",
                owner="converter",
            ))
        else:
            origin = "direct_source" if len(matched_entries) == 1 else "provable_derivation"
            fields["food"] = _record_field(
                int(round(total)), origin, f"{src_prefix}.resource_storages",
                raw=dict(entries=matched_entries, dead_unit_food=unit.get("dead_unit_food_storages")),
            )

    # 2. HP (exported for prey/defensive/predator; audited in aux for herd)
    hp_val = unit.get("hp")
    hp_rec = (
        _record_field(hp_val, "direct_source", f"{src_prefix}.hit_points", raw=hp_val)
        if _is_num(hp_val) and hp_val > 0
        else _record_field(None, "unknown", f"{src_prefix}.hit_points", raw=hp_val)
    )
    if "hp" in all_sim_fields:
        fields["hp"] = hp_rec
        if hp_rec["value"] is None:
            blockers.append(dict(
                code="unknown_species_field",
                target=f"species.{sp_key}.hp",
                detail=f"unit {uid} hit_points must be positive, got {hp_val!r}",
                owner="input",
            ))
    else:
        aux["hp"] = hp_rec

    # 3. Speed (exported for all behaviors)
    spd_val = unit.get("speed")
    if _is_num(spd_val) and spd_val > 0:
        fields["speed"] = _record_field(spd_val, "direct_source", f"{src_prefix}.speed", raw=spd_val)
    else:
        fields["speed"] = _record_field(None, "unknown", f"{src_prefix}.speed", raw=spd_val)
        blockers.append(dict(
            code="unknown_species_field",
            target=f"species.{sp_key}.speed",
            detail=f"unit {uid} speed must be positive, got {spd_val!r}",
            owner="input",
        ))

    # 4. Sight / Line of sight (exported for predator; audited in aux for others)
    los_val = unit.get("los")
    search_r = (unit.get("bird") or {}).get("search_radius")
    los_notes = []
    if behavior == "predator" and _is_num(search_r) and _is_num(los_val) and abs(search_r - los_val) > 1e-6:
        los_notes.append("predator_search_radius_differs_from_los")
        notices.append(f"predator_search_radius_differs_from_los:{sp_key}")
    los_rec = (
        _record_field(los_val, "direct_source", f"{src_prefix}.line_of_sight",
                      raw=dict(los=los_val, search_radius=search_r), notes=los_notes)
        if _is_num(los_val) and los_val > 0
        else _record_field(None, "unknown", f"{src_prefix}.line_of_sight",
                           raw=dict(los=los_val, search_radius=search_r))
    )
    if "sight" in all_sim_fields:
        fields["sight"] = los_rec
        if los_rec["value"] is None:
            blockers.append(dict(
                code="unknown_species_field",
                target=f"species.{sp_key}.sight",
                detail=f"predator unit {uid} line_of_sight must be positive, got {los_val!r}",
                owner="input",
            ))
    else:
        aux["sight"] = los_rec

    # 5. Combat block (attack, attack_type, reload, reach, armor)
    t50 = unit.get("type_50")
    if behavior in ("defensive", "predator"):
        if t50 is None:
            for k in ("attack", "reload", "reach"):
                fields[k] = _record_field(None, "unknown", f"{src_prefix}.type_50", raw=None)
                blockers.append(dict(
                    code="unknown_species_field",
                    target=f"species.{sp_key}.{k}",
                    detail=f"combat species {sp_key!r} (unit {uid}) lacks DAT type_50 block",
                    owner="input",
                ))
        else:
            # Attack & attack_type
            atk_map = t50.get("attacks") or {}
            primaries = [cls for cls in ("4", "3") if atk_map.get(cls, 0) > 0]
            disp = t50.get("displayed_attack")
            if len(primaries) != 1 or (disp is not None and disp != atk_map[primaries[0]]):
                fields["attack"] = _record_field(None, "unknown", f"{src_prefix}.type_50.attacks",
                                                 raw=dict(attacks=atk_map, displayed_attack=disp))
                blockers.append(dict(
                    code="ambiguous_animal_attack",
                    target=f"species.{sp_key}.attack",
                    detail=f"unit {uid} primary attack classes {primaries} / displayed {disp!r} ambiguous",
                    owner="input",
                ))
            else:
                pcls = primaries[0]
                dmg = atk_map[pcls]
                extra_atk = {k: v for k, v in atk_map.items() if k != pcls and v != 0}
                atk_notes = []
                if pcls == "3":
                    atk_notes.append("pierce_attack_mapped_to_melee_bite")
                if extra_atk:
                    atk_notes.append("bonus_attack_classes_omitted")
                atk_origin = "engine_approximation" if atk_notes else "direct_source"
                atk_type = ("pierce" if pcls == "3" else "melee") + ("+bonus" if extra_atk else "")
                fields["attack"] = _record_field(
                    dmg, atk_origin, f"{src_prefix}.type_50.attacks.{pcls}",
                    raw=dict(attack_type=atk_type, primary_class=int(pcls), attacks=atk_map, displayed_attack=disp),
                    notes=atk_notes,
                )
                aux["attack_type"] = atk_type

            # Reload
            rld = t50.get("reload_time")
            delay_s = t50.get("attack_delay_s")
            rld_notes = ("wildlife_windup_omitted",) if delay_s is not None and delay_s > 0 else ()
            if _is_num(rld) and rld > 0:
                fields["reload"] = _record_field(
                    rld, "direct_source", f"{src_prefix}.type_50.reload_time",
                    raw=dict(reload_time=rld, frame_delay=t50.get("frame_delay"), attack_delay_s=delay_s),
                    notes=rld_notes,
                )
            else:
                fields["reload"] = _record_field(None, "unknown", f"{src_prefix}.type_50.reload_time", raw=rld)
                blockers.append(dict(
                    code="unknown_species_field",
                    target=f"species.{sp_key}.reload",
                    detail=f"unit {uid} reload_time must be positive, got {rld!r}",
                    owner="input",
                ))

            # Reach (SIM Species lacks separate radius and checks dist - foe.radius <= reach with reach > 0)
            max_r = t50.get("max_range")
            coll = unit.get("collision")
            if not (_is_num(max_r) and max_r >= 0):
                fields["reach"] = _record_field(None, "unknown", f"{src_prefix}.type_50.max_range", raw=max_r)
                blockers.append(dict(
                    code="unknown_species_field",
                    target=f"species.{sp_key}.reach",
                    detail=f"unit {uid} max_range invalid: {max_r!r}",
                    owner="input",
                ))
            elif coll is not None and (not isinstance(coll, list) or len(coll) != 2
                                       or not (_is_num(coll[0]) and _is_num(coll[1])) or coll[0] != coll[1]
                                       or coll[0] < 0):
                fields["reach"] = _record_field(None, "unknown", f"{src_prefix}.collision", raw=coll)
                blockers.append(dict(
                    code="rectangular_wildlife_collision",
                    target=f"species.{sp_key}.reach",
                    detail=f"unit {uid} has unsupported collision shape {coll!r}",
                    owner="converter",
                ))
            else:
                radius = coll[0] if coll is not None else 0.0
                if max_r == 0:
                    if radius > 0:
                        fields["reach"] = _record_field(
                            _round6(radius), "engine_approximation",
                            f"{src_prefix}.type_50.max_range+collision",
                            raw=dict(max_range=max_r, collision=coll),
                            notes=("melee_reach_from_collision_radius",),
                        )
                    else:
                        fields["reach"] = _record_field(
                            None, "unknown", f"{src_prefix}.type_50.max_range+collision",
                            raw=dict(max_range=max_r, collision=coll),
                        )
                        blockers.append(dict(
                            code="unknown_species_field",
                            target=f"species.{sp_key}.reach",
                            detail=f"melee unit {uid} has max_range=0 and no positive collision radius",
                            owner="input",
                        ))
                else:
                    if radius > 0:
                        fields["reach"] = _record_field(
                            _round6(max_r + radius), "engine_approximation",
                            f"{src_prefix}.type_50.max_range+collision",
                            raw=dict(max_range=max_r, collision=coll),
                            notes=("reach_includes_animal_collision_radius",),
                        )
                    else:
                        fields["reach"] = _record_field(
                            _round6(max_r), "direct_source", f"{src_prefix}.type_50.max_range",
                            raw=dict(max_range=max_r, collision=coll),
                        )
    else:
        # Passive species (herd / prey) must not carry positive attack in DAT.
        if t50 and any(v > 0 for v in (t50.get("attacks") or {}).values()):
            blockers.append(dict(
                code="unexpected_attack_on_passive_species",
                target=f"species.{sp_key}",
                detail=f"passive {behavior} species {sp_key!r} (unit {uid}) has positive DAT attacks {t50['attacks']}",
                owner="input",
            ))
        aux["attack_type"] = "none"

    # 6. Armor (optional in SIM for prey/defensive/predator; audited in aux for herd)
    armor_rec = _extract_armor(sp_key, uid, behavior, t50, hunter_attack_class, blockers, notices)
    if "armor" in all_sim_fields:
        fields["armor"] = armor_rec
    else:
        aux["armor"] = armor_rec

    # 7. Behavior parameters NOT stored in DAT (capture_radius, flee_distance, alarm_radius, leash)
    sp_override = (behavior_params or {}).get(sp_key, {})
    canon_override = (behavior_params or {}).get(binding["alias_of"], {}) if binding["alias_of"] else {}
    for bfield in BEHAVIOR_ONLY_FIELDS:
        if bfield not in all_sim_fields:
            continue
        if bfield in sp_override and bfield in canon_override and sp_override[bfield] != canon_override[bfield]:
            blockers.append(dict(
                code="conflicting_alias_behavior_parameter",
                target=f"species.{sp_key}.{bfield}",
                detail=f"alias {sp_key!r} and canonical {binding['alias_of']!r} declare different {bfield}",
                owner="input",
            ))
        entry = sp_override.get(bfield) if bfield in sp_override else canon_override.get(bfield)
        if entry is None:
            fields[bfield] = _record_field(
                None, "unknown", f"supplement:behavior_parameters:{sp_key}.{bfield}",
                notes=("not_in_dat_requires_authorized_supplement",),
            )
            if bfield in required_fields:
                blockers.append(dict(
                    code="unknown_species_field",
                    target=f"species.{sp_key}.{bfield}",
                    detail=f"DAT does not provide {bfield}; authorized version-matched supplement required",
                    owner="input",
                ))
            else:
                notices.append(f"optional_behavior_field_unknown:{sp_key}.{bfield}")
        else:
            ref = f"supplement:behavior_parameters:{sp_key}.{bfield}"
            if entry.get("source_file"):
                ref += f"({entry['source_file']})"
            fields[bfield] = _record_field(
                entry["value"], entry["origin"], ref,
                raw=dict(evidence=entry["evidence"], source_file=entry.get("source_file"),
                         source_sha256=entry.get("source_sha256")),
            )
            if entry["origin"] == "unknown":
                if bfield in required_fields:
                    blockers.append(dict(
                        code="unknown_species_field",
                        target=f"species.{sp_key}.{bfield}",
                        detail=f"supplement marks required {sp_key}.{bfield} as unknown",
                        owner="input",
                    ))
                else:
                    notices.append(f"optional_behavior_field_unknown:{sp_key}.{bfield}")

    # 8. Resource decay audit (not a direct key in sim.wildlife.v1; inherited from harvest source)
    decay_val = unit.get("resource_decay")
    if behavior != "predator":
        decay_notes = []
        if _is_num(decay_val) and decay_val >= 0:
            decay_rec = _record_field(decay_val, "direct_source", f"{src_prefix}.resource_decay", raw=decay_val)
            if opening_book is not None:
                hsrc = (opening_book.get("systems", {}).get("harvest") or {}).get("sources") or {}
                base_src = binding["harvest_source"]
                if base_src in hsrc:
                    book_decay = hsrc[base_src].get("decay_rate", 0.0)
                    if abs(book_decay - decay_val) > 1e-5:
                        decay_notes.append("decay_rate_differs_from_harvest_source")
                        notices.append(f"species_decay_differs_from_opening:{sp_key}")
                        decay_rec = _record_field(
                            decay_val, "engine_approximation", f"{src_prefix}.resource_decay",
                            raw=dict(dat_decay=decay_val, opening_harvest_decay=book_decay,
                                     harvest_source=base_src),
                            notes=decay_notes,
                        )
            aux["decay_rate"] = decay_rec
        else:
            aux["decay_rate"] = _record_field(None, "unknown", f"{src_prefix}.resource_decay", raw=decay_val)
            notices.append(f"species_decay_unknown:{sp_key}")

    # Build the sim.wildlife.v1 row (preserving None on unknown required fields for non-publishable drafts)
    sim_row = {"behavior": behavior}
    for key in required_fields:
        sim_row[key] = fields[key]["value"]
    for key in optional_fields:
        val = fields[key]["value"]
        if val is not None:
            sim_row[key] = val

    audit_row = dict(
        unit_id=uid,
        internal_name=unit.get("internal_name"),
        name_en=unit.get("name_en"),
        name_zh=unit.get("name_zh"),
        class_id=unit.get("class_id"),
        behavior=behavior,
        alias_of=binding["alias_of"],
        harvest_source=binding["harvest_source"],
        civ_variants=unit.get("civ_variants", {}),
        missing_in_civs=unit.get("missing_in_civs", []),
        fields=fields,
        aux=aux,
    )
    return sim_row, audit_row


def _extract_armor(sp_key, uid, behavior, t50, hunter_attack_class, blockers, notices):
    src_ref = f"dat:unit:{uid}.type_50.armours"
    if t50 is None:
        if behavior in ("prey", "defensive", "predator"):
            notices.append(f"species_armor_unknown:{sp_key}")
        return _record_field(None, "unknown", src_ref, raw=None)
    armors = t50.get("armors") or {}
    base_armor = t50.get("base_armor")
    if armors:
        melee = armors.get("4")
        pierce = armors.get("3")
        want_cls = "3" if behavior in HUNTED and hunter_attack_class == "3" else "4"
        chosen = armors.get(want_cls)
        if chosen is None:
            notices.append(f"species_armor_class_{want_cls}_missing:{sp_key}")
            return _record_field(None, "unknown", src_ref, raw=dict(armors=armors, base_armor=base_armor))
        if not _is_num(chosen):
            blockers.append(dict(
                code="invalid_animal_armor",
                target=f"species.{sp_key}.armor",
                detail=f"non-numeric armor {chosen!r} on unit {uid}",
                owner="input",
            ))
            return _record_field(None, "unknown", src_ref, raw=dict(armors=armors, base_armor=base_armor))
        if chosen < 0:
            blockers.append(dict(
                code="negative_armor_unsupported_by_sim",
                target=f"species.{sp_key}.armor",
                detail=f"unit {uid} has negative armor {chosen} in class {want_cls}; sim.wildlife.v1 requires >= 0",
                owner="simulator",
            ))
            return _record_field(None, "unknown", src_ref, raw=dict(armors=armors, base_armor=base_armor),
                                 notes=("negative_armor_unsupported_by_sim",))
        notes = []
        if melee is not None and pierce is not None and melee != pierce:
            notes.append("melee_pierce_armor_collapsed")
        if any(k not in ("3", "4") and v != 0 for k, v in armors.items()):
            notes.append("extra_armor_classes_omitted")
        origin = "engine_approximation" if notes else "direct_source"
        return _record_field(
            chosen, origin, f"{src_ref}.{want_cls}",
            raw=dict(selected_class=int(want_cls), armors=armors, base_armor=base_armor),
            notes=notes,
        )
    if _is_num(base_armor) and base_armor != 10000 and base_armor >= 0:
        return _record_field(base_armor, "direct_source", f"dat:unit:{uid}.type_50.base_armor",
                             raw=dict(armors=armors, base_armor=base_armor))
    notices.append(f"species_armor_unknown:{sp_key}")
    return _record_field(None, "unknown", src_ref, raw=dict(armors=armors, base_armor=base_armor))


def _same_species_row(a, b):
    if a.keys() != b.keys():
        return False
    for key in a:
        va, vb = a[key], b[key]
        if type(va) in (int, float) and type(vb) in (int, float):
            if key == "food":
                if va != vb or type(va) is not int or type(vb) is not int:
                    return False
            elif abs(va - vb) > 1e-6:
                return False
        elif va != vb:
            return False
    return True


def _extract_maps(
    *,
    species_keys,
    species_by_id,
    supplement,
    extra_rms,
    required_terrains,
    base_dir,
    blockers,
    notices,
):
    """Collect map wildlife groups from authorized RMS / version-matched tables and check terrain completeness."""
    map_specs = {}
    if supplement and supplement.get("maps"):
        for terrain, spec in supplement["maps"].items():
            map_specs[terrain] = spec
    for terrain, spec in (extra_rms or {}).items():
        if terrain in map_specs:
            blockers.append(dict(
                code="duplicate_terrain_source",
                target=f"maps.{terrain}",
                detail=f"terrain {terrain!r} is defined in both supplement and CLI --rms",
                owner="input",
            ))
            continue
        map_specs[terrain] = spec

    grouping_spread = supplement.get("grouping_spread") if supplement else None
    missing_terrains = [t for t in required_terrains if t not in map_specs]
    if missing_terrains:
        blockers.append(dict(
            code="missing_terrains",
            target="maps",
            detail=f"missing authorized map sources for required terrains: {missing_terrains}",
            owner="input",
        ))

    groups_out = []
    maps_audit = {}
    for terrain in sorted(map_specs):
        spec = map_specs[terrain]
        allow_empty = bool(spec.get("allow_empty", False))
        if spec["kind"] == "rms":
            path = Path(spec["path"])
            if not path.is_absolute() and base_dir is not None:
                path = (Path(base_dir) / path).resolve()
            inc_dir = spec.get("includes_dir")
            if inc_dir is not None:
                inc_path = Path(inc_dir)
                if not inc_path.is_absolute() and base_dir is not None:
                    inc_dir = (Path(base_dir) / inc_path).resolve()
            try:
                parsed = rms.parse_rms_file(
                    path,
                    species_by_id=species_by_id,
                    terrain=terrain,
                    expected_sha256=spec.get("sha256"),
                    defines=spec.get("defines"),
                    includes_dir=inc_dir,
                    grouping_spread=grouping_spread,
                )
            except (rms.RmsError, OSError) as exc:
                blockers.append(dict(
                    code="rms_parse_error",
                    target=f"maps.{terrain}",
                    detail=str(exc),
                    owner="input",
                ))
                maps_audit[terrain] = dict(kind="rms", status="error", error=str(exc))
                continue
            blockers.extend(parsed["blockers"])
            notices.extend(parsed["notices"])
            existing_targets = {b.get("target") for b in parsed["blockers"]}
            for idx, item in enumerate(parsed["groups"]):
                for fname, origin in item.get("field_origins", {}).items():
                    if origin == "unknown":
                        target_prefix = f"maps.{terrain}."
                        if not any(t and t.startswith(target_prefix) and t.endswith(f".{fname}") for t in existing_targets):
                            blockers.append(dict(
                                code="unknown_map_field",
                                target=f"maps.{terrain}.groups[{idx}].{fname}",
                                detail=f"RMS group field {fname!r} resolved to unknown",
                                owner="input",
                            ))
            if not parsed["groups"] and not allow_empty and not parsed["blockers"]:
                blockers.append(dict(
                    code="empty_terrain_groups",
                    target=f"maps.{terrain}",
                    detail=f"RMS for terrain {terrain!r} produced 0 wildlife groups without allow_empty=true",
                    owner="input",
                ))
            for item in parsed["groups"]:
                groups_out.append(item["group"])
            maps_audit[terrain] = parsed
        else:
            # Structured authorized table
            table_groups = []
            for idx, raw_row in enumerate(spec["groups"]):
                if not isinstance(raw_row, dict):
                    blockers.append(dict(
                        code="invalid_map_group",
                        target=f"maps.{terrain}.groups[{idx}]",
                        detail="map group must be an object",
                        owner="input",
                    ))
                    continue
                allowed_g = {"species", "count", "distance", "spread", "conditions", "field_origins"}
                if extra_g := set(raw_row) - allowed_g:
                    blockers.append(dict(
                        code="invalid_map_group",
                        target=f"maps.{terrain}.groups[{idx}]",
                        detail=f"unknown keys {sorted(extra_g)}",
                        owner="input",
                    ))
                    continue
                sp_raw = raw_row.get("species")
                names = [sp_raw] if isinstance(sp_raw, str) else sp_raw
                if not isinstance(names, list) or not names or any(n not in species_keys for n in names):
                    blockers.append(dict(
                        code="unknown_group_species",
                        target=f"maps.{terrain}.groups[{idx}].species",
                        detail=f"unknown species {sp_raw!r}",
                        owner="input",
                    ))
                    continue
                if len(set(names)) != len(names):
                    blockers.append(dict(
                        code="duplicate_group_species",
                        target=f"maps.{terrain}.groups[{idx}].species",
                        detail=f"duplicate species entries {names!r} cannot be used to encode weights in sim.wildlife.v1",
                        owner="input",
                    ))
                    continue
                cnt = raw_row.get("count")
                dist_band = raw_row.get("distance")
                spread = raw_row.get("spread")
                if not (_is_int(cnt) and cnt >= 1):
                    blockers.append(dict(
                        code="invalid_map_group",
                        target=f"maps.{terrain}.groups[{idx}].count",
                        detail=f"count must be int >= 1, got {cnt!r}",
                        owner="input",
                    ))
                    continue
                if (not isinstance(dist_band, list) or len(dist_band) != 2
                        or not all(_is_num(v) for v in dist_band) or not (0 < dist_band[0] <= dist_band[1])):
                    blockers.append(dict(
                        code="invalid_map_group",
                        target=f"maps.{terrain}.groups[{idx}].distance",
                        detail=f"invalid distance band {dist_band!r}",
                        owner="input",
                    ))
                    continue
                if not (_is_num(spread) and spread >= 0):
                    blockers.append(dict(
                        code="invalid_map_group",
                        target=f"maps.{terrain}.groups[{idx}].spread",
                        detail=f"spread must be >= 0, got {spread!r}",
                        owner="input",
                    ))
                    continue
                if cnt > rms.lattice_capacity(spread):
                    blockers.append(dict(
                        code="group_spread_too_small",
                        target=f"maps.{terrain}.groups[{idx}].spread",
                        detail=f"count {cnt} does not fit lattice disk of spread {spread}",
                        owner="input",
                    ))
                    continue
                f_origins = raw_row.get("field_origins") or {}
                if not isinstance(f_origins, dict):
                    blockers.append(dict(
                        code="invalid_map_group",
                        target=f"maps.{terrain}.groups[{idx}].field_origins",
                        detail="field_origins must be an object",
                        owner="input",
                    ))
                    continue
                default_origin = spec["origin"]
                resolved_origins = {}
                origin_bad = False
                for fname in ("species", "count", "distance", "spread"):
                    val_o = f_origins.get(fname, default_origin)
                    if val_o not in ORIGINS:
                        blockers.append(dict(
                            code="invalid_origin",
                            target=f"maps.{terrain}.groups[{idx}].{fname}",
                            detail=f"invalid origin {val_o!r}",
                            owner="input",
                        ))
                        origin_bad = True
                    elif val_o == "unknown":
                        blockers.append(dict(
                            code="unknown_map_field",
                            target=f"maps.{terrain}.groups[{idx}].{fname}",
                            detail=f"map group field {fname!r} marked unknown",
                            owner="input",
                        ))
                        origin_bad = True
                    resolved_origins[fname] = val_o
                if origin_bad:
                    continue
                conditions = raw_row.get("conditions") or []
                require(isinstance(conditions, list) and all(isinstance(c, str) for c in conditions),
                        f"maps.{terrain}.groups[{idx}].conditions must be a list of strings")
                g_obj = dict(
                    species=names[0] if len(names) == 1 else list(names),
                    count=cnt,
                    distance=[dist_band[0], dist_band[1]],
                    spread=spread,
                    terrains=[terrain],
                )
                groups_out.append(g_obj)
                table_groups.append(dict(
                    group=g_obj,
                    source_ref=f"table:{terrain}:{spec['source_file']}#{idx}",
                    source_sha256=spec["source_sha256"],
                    field_origins=resolved_origins,
                    unmodeled_conditions=sorted(conditions),
                ))
            if not table_groups and not allow_empty:
                blockers.append(dict(
                    code="empty_terrain_groups",
                    target=f"maps.{terrain}",
                    detail=f"table for terrain {terrain!r} has 0 groups without allow_empty=true",
                    owner="input",
                ))
            maps_audit[terrain] = dict(
                terrain=terrain,
                source_kind="table",
                source_name=spec["source_file"],
                source_sha256=spec["source_sha256"],
                evidence=spec["evidence"],
                groups=table_groups,
                notices=[],
            )

    return groups_out, maps_audit, missing_terrains


def validate_wildlife_doc(doc, *, expected_rules_sha256=None, rules_types=None, opening_book=None):
    """Strict local contract validator matching sim/wildlife.py (PR #106) line-for-line."""
    require(isinstance(doc, dict), "wildlife profile must be an object")
    require(not (set(doc) - _TOP_KEYS), f"unknown top-level wildlife keys: {sorted(set(doc) - _TOP_KEYS)}")
    require(doc.get("schema") == SIM_SCHEMA, f"expected schema {SIM_SCHEMA}")
    require(isinstance(doc.get("label"), str) and doc["label"], "wildlife profile requires a non-empty label")

    prov = doc.get("provenance")
    require(isinstance(prov, dict), "provenance must be an object")
    require(not (set(prov) - _PROV_KEYS), f"unknown provenance keys: {sorted(set(prov) - _PROV_KEYS)}")
    require(prov.get("kind") == "converted",
            f"converted wildlife export requires provenance.kind='converted', got {prov.get('kind')!r}")
    sha = prov.get("rules_sha256")
    require(_hex64(sha), "converted wildlife requires 64-char lowercase hex provenance.rules_sha256")
    if expected_rules_sha256 is not None:
        require(sha == expected_rules_sha256,
                f"provenance.rules_sha256 {sha} does not match target rules {expected_rules_sha256}")
    for key in ("build", "note"):
        if key in prov:
            require(isinstance(prov[key], str), f"provenance.{key} must be a string")

    raw_species = doc.get("species")
    require(isinstance(raw_species, dict) and raw_species, "wildlife requires at least one species")
    canonicals = {}
    for name, row in raw_species.items():
        require(isinstance(name, str) and name and isinstance(row, dict), f"malformed species {name!r}")
        if "as" in row:
            require(set(row) == {"as"}, f"alias species {name!r} may only contain 'as'")
            target = row["as"]
            require(isinstance(target, str) and target in raw_species and "as" not in raw_species[target],
                    f"alias {name!r} must point to a complete canonical species")
            continue
        behavior = row.get("behavior")
        require(behavior in NEEDS, f"species {name!r} needs a behavior from {tuple(NEEDS)}")
        required_f, optional_f = NEEDS[behavior]
        allowed_f = {"behavior", *required_f, *optional_f}
        require(not (set(row) - allowed_f), f"unknown keys on species {name!r}: {sorted(set(row) - allowed_f)}")
        missing = [k for k in (*required_f, *row) if row.get(k) is None]
        require(not missing, f"unknown/null fields on species {name!r}: {missing}")
        for key in (*required_f, *optional_f):
            if key not in row:
                continue
            val = row[key]
            if key == "food":
                require(_is_int(val) and val >= 1, f"species {name}.food must be int >= 1")
            else:
                require(_is_num(val) and (val >= 0 if key in MAY_BE_ZERO else val > 0),
                        f"species {name}.{key} out of bounds: {val!r}")
        canonicals[name] = behavior

    raw_hunters = doc.get("hunters", {})
    require(isinstance(raw_hunters, dict), "hunters must be an object")
    for hname, hrow in raw_hunters.items():
        require(isinstance(hname, str) and hname and isinstance(hrow, dict), f"malformed hunter {hname!r}")
        require(not (set(hrow) - _HUNTER_KEYS), f"unknown hunter keys on {hname!r}")
        require("range" in hrow and hrow["range"] is not None, f"hunter {hname!r} requires range")
        for key, val in hrow.items():
            require(_is_num(val) and val > 0, f"hunter {hname}.{key} must be positive")
        if rules_types is not None:
            require(hname in rules_types and "food" in rules_types[hname]["gathers"],
                    f"hunter {hname!r} is not a food-gathering unit in bound rules")

    raw_sources = doc.get("sources", {})
    require(isinstance(raw_sources, dict), "sources must be an object")
    require(set(raw_sources) <= set(raw_species), "sources contains unknown species")
    opening_harvest = (
        ((opening_book or {}).get("systems") or {}).get("harvest") or {}
    ).get("sources")
    for cname, behavior in canonicals.items():
        if behavior == "predator":
            require(cname not in raw_sources, f"predator {cname!r} must not appear in sources")
            continue
        base = raw_sources.get(cname)
        require(isinstance(base, str) and base, f"species {cname!r} requires a harvest source mapping")
        if opening_harvest is not None:
            require(base in opening_harvest, f"opening book lacks harvest source {base!r} for {cname!r}")
    for name, row in raw_species.items():
        if "as" in row:
            require(name not in raw_sources, f"alias {name!r} must not appear in sources")

    replaced = doc.get("replaces", [])
    require(isinstance(replaced, list) and all(isinstance(s, str) and s for s in replaced),
            "replaces must be a list of harvest source names")

    groups = doc.get("groups")
    require(isinstance(groups, list) and groups, "groups must be a non-empty list")
    for idx, grow in enumerate(groups):
        require(isinstance(grow, dict), f"group {idx} must be an object")
        require(not (set(grow) - _GROUP_KEYS), f"unknown keys in group {idx}: {sorted(set(grow) - _GROUP_KEYS)}")
        sp_entry = grow.get("species")
        names = [sp_entry] if isinstance(sp_entry, str) else sp_entry
        require(isinstance(names, list) and names and all(n in raw_species for n in names),
                f"group {idx} references unknown species {sp_entry!r}")
        require(len(set(names)) == len(names),
                f"group {idx} contains duplicate species names {names!r}")
        band = grow.get("distance")
        require(isinstance(band, list) and len(band) == 2 and all(_is_num(v) for v in band)
                and 0 < band[0] <= band[1], f"group {idx} invalid distance {band!r}")
        cnt = grow.get("count")
        spread = grow.get("spread", 2)
        require(_is_int(cnt) and cnt >= 1, f"group {idx} count must be int >= 1")
        require(_is_num(spread) and spread >= 0, f"group {idx} spread must be >= 0")
        require(cnt <= rms.lattice_capacity(spread), f"group {idx} count {cnt} exceeds spread {spread} lattice")
        terrains = grow.get("terrains")
        if terrains is not None:
            require(isinstance(terrains, list) and terrains and all(isinstance(t, str) and t for t in terrains),
                    f"group {idx} terrains must be a non-empty list of strings")


def verify_with_sim(
    wildlife_doc,
    rules_doc,
    *,
    opening_book=None,
    sim_root=None,
    run_match=True,
    seed=17,
    seconds=20,
):
    """Verify converted wildlife profile with the real SIM PR #106+ reader, setup, and ledger."""
    rules_mod, wildlife_mod = _load_sim(sim_root)
    if rules_mod is None or wildlife_mod is None:
        return dict(available=False, ok=False, reason="sim_wildlife_module_unavailable")

    rules = rules_mod.Rules.from_dict(rules_doc)
    wildlife_mod.verify_rules(wildlife_doc["provenance"], rules)
    cfg = {k: v for k, v in wildlife_doc.items() if k not in ("sources", "replaces", "groups")}
    wildlife_mod.parse(cfg)

    checked_terrains = []
    if opening_book is not None:
        before_book = sim_digest(opening_book)
        extended = wildlife_mod.opening(opening_book, wildlife_doc, rules=rules)
        require(sim_digest(opening_book) == before_book, "wildlife.opening mutated original opening book")
        require(sim_digest(extended) != before_book, "wildlife.opening failed to produce distinct digest")
        if run_match:
            match_mod = importlib.import_module("sim.match")
            econ_mod = importlib.import_module("sim.economy")
            acct_mod = importlib.import_module("sim.accounting")
            terrains = sorted({
                t for g in wildlife_doc.get("groups", ())
                for t in (g.get("terrains") or ("open",))
            }) or ["open"]
            for terrain in terrains:
                mcfg = match_mod.Match(terrain=terrain, limit_s=seconds)
                world, _ = match_mod.setup(mcfg, seed=seed, rules=rules, book=extended, trace=True)
                require(world.systems.wildlife.provenance["kind"] == "converted",
                        "world did not preserve converted provenance")
                require(world.systems.wildlife.provenance["rules_sha256"] == rules.fingerprint,
                        "world wildlife rules_sha256 mismatch")
                steps = max(1, min(world.hz * seconds, 24))
                for _ in range(steps):
                    if world.outcome:
                        break
                    world.step()
                world.systems.wildlife.audit(world)
                econ_mod.audit(world)
                summary = acct_mod.summarize(world)
                require(summary["reconciliation"]["ok"], f"accounting reconciliation failed on {terrain}")
                w_report = world.systems.wildlife.report(world)
                require(w_report["provenance"]["kind"] == "converted"
                        and w_report["provenance"]["rules_sha256"] == rules.fingerprint,
                        "wildlife report provenance mismatch")
                for sp_name, sp_row in w_report["species"].items():
                    if "food_left" in sp_row:
                        sp_spec = world.systems.wildlife.species[sp_name]
                        total_food = sp_row["food_left"] + sp_row["food_collected"] + sp_row["food_decayed"]
                        require(total_food == sp_row["placed"] * sp_spec.food,
                                f"wildlife food conservation failed for {sp_name} on {terrain}")
                checked_terrains.append(dict(
                    terrain=terrain,
                    world_checksum=world.checksum(),
                    wildlife_config=world.systems.wildlife.config,
                    unplaced_count=len(world.systems.wildlife.unplaced),
                    reconciliation_ok=True,
                ))
    return dict(
        available=True,
        ok=True,
        rules_fingerprint=rules.fingerprint,
        wildlife_sha256=sim_digest(wildlife_doc),
        terrains_checked=checked_terrains,
    )


def summarize(coverage):
    """Sanitized aggregate summary (ab.wildlife.summary.v1): counts and fingerprints only."""
    require(coverage.get("schema") == COVERAGE_SCHEMA, "unexpected wildlife coverage report")
    origin_counts = Counter()
    for sp in coverage["species"].values():
        for rec in sp["fields"].values():
            origin_counts[rec["origin"]] += 1
    hunter_origins = Counter()
    for h in coverage["hunters"].values():
        for rec in h["fields"].values():
            hunter_origins[rec["origin"]] += 1
    map_origins = Counter()
    total_groups = 0
    rms_maps = 0
    table_maps = 0
    unmodeled_count = 0
    non_uniform_weight_groups = 0
    scaled_groups = 0
    resolved_include_files = 0
    for m in coverage["maps"].values():
        kind = m.get("source_kind") or m.get("kind")
        if kind == "rms":
            rms_maps += 1
            resolved_include_files += len(m.get("resolved_includes", ()))
        elif kind == "table":
            table_maps += 1
        for g in m.get("groups", ()):
            total_groups += 1
            for o in g.get("field_origins", {}).values():
                map_origins[o] += 1
            unmodeled_count += len(g.get("unmodeled_conditions", ()))
            sw_info = g.get("species_weights")
            if isinstance(sw_info, dict) and sw_info.get("exact_uniform") is False:
                non_uniform_weight_groups += 1
            if g.get("scaling"):
                scaled_groups += 1

    by_behavior = Counter(sp["behavior"] for sp in coverage["species"].values())
    aliases = sum(1 for sp in coverage["species"].values() if sp["alias_of"] is not None)
    blocker_counts = Counter(b["code"] for b in coverage["blockers"])
    notice_counts = Counter(n.split(":", 1)[0] for n in coverage["notices"])
    sim_v = coverage.get("sim_verification") or {}
    binding_info = coverage.get("supplement_rules_binding") or {}

    return dict(
        schema=SUMMARY_SCHEMA,
        build=coverage["build"],
        publishable=coverage["publishable"],
        version_matched=bool(coverage.get("version_matched", False)),
        rules_binding_status=binding_info.get("status", "unknown"),
        calibrated=False,
        training_eligible=False,
        meaning="exported_wildlife_values_compared_with_source_not_engine_behaviour",
        source_sha256=coverage["source_sha256"],
        dat_sha256=coverage["dat_sha256"],
        rules_sha256=coverage["rules_sha256"],
        supplement_sha256=coverage["supplement_sha256"],
        opening_sha256=coverage["opening_sha256"],
        wildlife_sha256=coverage["wildlife_sha256"],
        coverage_sha256=sim_digest(coverage),
        species_counts=dict(
            total=len(coverage["species"]),
            canonical=len(coverage["species"]) - aliases,
            aliases=aliases,
            by_behavior=dict(sorted(by_behavior.items())),
        ),
        field_origins={k: origin_counts[k] for k in ORIGINS},
        hunter_origins={k: hunter_origins[k] for k in ORIGINS},
        map_origins={k: map_origins[k] for k in ORIGINS},
        map_summary=dict(
            required_terrains=len(coverage["required_terrains"]),
            covered_terrains=len(coverage["required_terrains"]) - len(coverage["missing_terrains"]),
            missing_terrains=len(coverage["missing_terrains"]),
            rms_sources=rms_maps,
            table_sources=table_maps,
            total_groups=total_groups,
            unmodeled_condition_entries=unmodeled_count,
            non_uniform_weight_groups=non_uniform_weight_groups,
            scaled_groups=scaled_groups,
            resolved_include_files=resolved_include_files,
        ),
        blocker_count=len(coverage["blockers"]),
        blocker_counts=dict(sorted(blocker_counts.items())),
        notice_counts=dict(sorted(notice_counts.items())),
        sim_verification=dict(
            available=bool(sim_v.get("available", False)),
            ok=bool(sim_v.get("ok", False)),
            terrains_checked=len(sim_v.get("terrains_checked", ())),
        ),
    )


def convert_wildlife(
    source,
    rules_doc,
    *,
    bindings,
    supplement=None,
    opening_book=None,
    lookup=None,
    extra_rms=None,
    required_terrains=DEFAULT_TERRAINS,
    sim_root=None,
    base_dir=None,
    verify_sim=True,
    report_only=False,
):
    """Convert wildlife DAT source + authorized supplement/maps into sim.wildlife.v1 + coverage + summary."""
    require(isinstance(source, dict) and source.get("schema") == SOURCE_SCHEMA,
            f"expected source schema {SOURCE_SCHEMA}")
    _check_intake_receipt(source.get("dat_intake"))
    build = source["build"]
    require(_is_int(build) and build > 0, "source build must be a positive integer")
    dat_sha = source.get("dat_sha256")
    require(_hex64(dat_sha) and dat_sha == source["dat_intake"].get("file_sha256"),
            "source dat_sha256 mismatch with intake receipt")

    checked_bindings = validate_bindings(bindings)
    rules_sha, rules_meta = rules_binding(rules_doc, sim_root=sim_root)

    if lookup is not None:
        require(isinstance(lookup, dict), "lookup must be an object")
        require(lookup.get("build") == build,
                f"lookup build {lookup.get('build')!r} does not match wildlife source build {build}")
        require(lookup.get("rules_sha256") == rules_sha,
                f"lookup rules_sha256 {lookup.get('rules_sha256')!r} does not match bound rules {rules_sha}")
        # Ensure no wildlife DAT ID collides with playable tech-tree catalog units.
        playable_units = set((lookup.get("units") or {}).keys())
        for sp_key, row in checked_bindings["species"].items():
            require(str(row["unit_id"]) not in playable_units,
                    f"wildlife species {sp_key!r} unit_id {row['unit_id']} collides with playable catalog")

    if opening_book is not None:
        require(isinstance(opening_book, dict) and "harvest" in (opening_book.get("systems") or {}),
                "opening_book must contain systems.harvest")
        require("wildlife" not in opening_book and "wildlife" not in (opening_book.get("systems") or {}),
                "opening_book already has wildlife attached")

    blockers = []
    notices = []

    if supplement is not None:
        supplement_rules_binding, binding_blocker = validate_supplement(
            supplement,
            build=build,
            dat_sha256=dat_sha,
            rules_sha256=rules_sha,
            allow_unbound_draft=report_only,
        )
        if binding_blocker is not None:
            blockers.append(binding_blocker)
        version_matched = bool(supplement_rules_binding["matched"])
        supplement_rules_sha256 = supplement_rules_binding["supplement_rules_sha256"]
        if supplement.get("species_bindings") is not None:
            require(validate_bindings(supplement["species_bindings"]) == checked_bindings,
                    "supplement.species_bindings differs from supplied bindings")
        if supplement.get("required_terrains") is not None:
            required_terrains = tuple(supplement["required_terrains"])
    else:
        version_matched = False
        supplement_rules_sha256 = None
        supplement_rules_binding = dict(
            status="missing_supplement",
            matched=False,
            supplement_rules_sha256=None,
            target_rules_sha256=rules_sha,
        )
        blockers.append(dict(
            code="missing_supplement",
            target="supplement",
            detail="authorized version-matched supplement is required for formal publication",
            owner="input",
        ))

    hunters_out, hunter_audit, harvest_audit, hunter_attack_class = _extract_hunter_and_harvest(
        source, checked_bindings, rules_meta, opening_book, blockers, notices
    )

    behavior_params = supplement.get("behavior_parameters", {}) if supplement else {}
    # Reject behavior_parameters targeting unknown species keys.
    for sp_name in sorted(set(behavior_params) - set(checked_bindings["species"])):
        blockers.append(dict(
            code="unknown_supplement_species",
            target=f"supplement.behavior_parameters.{sp_name}",
            detail=f"supplement references species {sp_name!r} not present in bindings",
            owner="input",
        ))

    extracted_rows = {}
    species_audit = {}
    # Extract canonicals first, then aliases so we can compare every alias rigorously.
    ordered_species = sorted(
        checked_bindings["species"].items(),
        key=lambda kv: (kv[1]["alias_of"] is not None, kv[0]),
    )
    for sp_key, bspec in ordered_species:
        unit = source["units"].get(str(bspec["unit_id"]))
        sim_row, audit_row = _extract_species_record(
            sp_key,
            bspec,
            unit,
            hunter_attack_class=hunter_attack_class,
            behavior_params=behavior_params,
            opening_book=opening_book,
            blockers=blockers,
            notices=notices,
        )
        extracted_rows[sp_key] = sim_row
        species_audit[sp_key] = audit_row

    species_out = {}
    sources_out = {}
    for sp_key, bspec in ordered_species:
        row = extracted_rows[sp_key]
        target = bspec["alias_of"]
        if target is None:
            species_out[sp_key] = row
            if bspec["behavior"] != "predator":
                sources_out[sp_key] = bspec["harvest_source"]
            continue
        canon_row = extracted_rows.get(target)
        if row is None or canon_row is None:
            species_out[sp_key] = {"as": target}
            continue
        if _same_species_row(row, canon_row):
            species_out[sp_key] = {"as": target}
            species_audit[sp_key]["alias_resolution"] = dict(
                canonical=target,
                origin="provable_derivation",
                exported_as_alias=True,
            )
            # Audit aux decay equality because aliases inherit canonical harvest source.
            a_decay = (species_audit[sp_key]["aux"].get("decay_rate") or {}).get("value")
            c_decay = (species_audit[target]["aux"].get("decay_rate") or {}).get("value")
            if a_decay is not None and c_decay is not None and abs(a_decay - c_decay) > 1e-6:
                notices.append(f"alias_decay_differs:{sp_key}!={target}")
        else:
            blockers.append(dict(
                code="alias_stats_differ",
                target=f"species.{sp_key}",
                detail=f"alias {sp_key!r} (id {bspec['unit_id']}) differs from canonical {target!r}; "
                       "cannot collapse into {'as': canonical}",
                owner="converter",
            ))
            species_out[sp_key] = row
            species_audit[sp_key]["alias_resolution"] = dict(
                canonical=target,
                origin="unknown",
                exported_as_alias=False,
            )

    # Check harvest sources exist in opening book if supplied with explicit sources.
    if opening_book is not None:
        h_cfg = (opening_book.get("systems") or {}).get("harvest") or {}
        h_sources = h_cfg.get("sources")
        if h_sources is not None:
            for sp_key, base_src in sorted(sources_out.items()):
                if base_src not in h_sources:
                    blockers.append(dict(
                        code="missing_harvest_source_in_opening",
                        target=f"sources.{sp_key}",
                        detail=f"opening book lacks harvest source {base_src!r}",
                        owner="input",
                    ))
        else:
            default_stock_sources = {"herd", "hunt", "berry", "farm", "forest", "gold_vein", "stone_vein",
                                     "deep_fish", "shore_fish"}
            for sp_key, base_src in sorted(sources_out.items()):
                if base_src not in default_stock_sources:
                    blockers.append(dict(
                        code="missing_harvest_source_in_opening",
                        target=f"sources.{sp_key}",
                        detail=f"opening book uses default harvest sources and lacks {base_src!r}",
                        owner="input",
                    ))

    replaces_out = (
        list(supplement["replaces"])
        if supplement and supplement.get("replaces") is not None
        else sorted(set(sources_out.values()))
    )

    species_by_id = {row["unit_id"]: key for key, row in checked_bindings["species"].items()}
    groups_out, maps_audit, missing_terrains = _extract_maps(
        species_keys=set(checked_bindings["species"]),
        species_by_id=species_by_id,
        supplement=supplement,
        extra_rms=extra_rms,
        required_terrains=tuple(required_terrains),
        base_dir=base_dir,
        blockers=blockers,
        notices=notices,
    )

    publishable = (not blockers) and version_matched
    if supplement is not None and not version_matched:
        # Never auto-fill target rules_sha256 onto an unbound/mismatched supplement draft.
        provenance_rules_sha = supplement_rules_sha256
        label_str = f"Build {build} / wildlife-draft (unpublishable, unbound, uncalibrated)"
        note_parts = [
            f"Unpublishable report-only draft for Build {build}: supplement rules_sha256 is "
            f"{supplement_rules_binding['status']} and unbound to target rules.",
            "Unmatched, uncalibrated, and not training_eligible.",
        ]
    elif supplement is None:
        # DAT-only draft (explicit null behavior parameters; never publishable or matched).
        provenance_rules_sha = rules_sha
        label_str = f"Build {build} / wildlife-draft (unpublishable, no-supplement, uncalibrated)"
        note_parts = [
            f"Unpublishable DAT-only draft for Build {build}: no supplement supplied.",
            "Unmatched, uncalibrated, and not training_eligible.",
        ]
    elif not publishable:
        provenance_rules_sha = supplement_rules_sha256
        label_str = f"Build {build} / wildlife-draft (unpublishable, uncalibrated)"
        note_parts = [
            f"Unpublishable wildlife draft for Build {build}: conversion blockers remain.",
            "Uncalibrated and not training_eligible.",
        ]
    else:
        provenance_rules_sha = supplement_rules_sha256
        label_str = f"Build {build} / wildlife-converted (uncalibrated)"
        note_parts = [
            f"Converted from local Build {build} DAT and authorized version-matched inputs; uncalibrated.",
            "See wildlife.coverage.json for direct_source, provable_derivation, engine_approximation and unknown provenance.",
            "Does not claim full original-game equivalence.",
        ]
        if supplement and supplement.get("note"):
            note_parts.append(supplement["note"])

    wildlife_doc = dict(
        schema=SIM_SCHEMA,
        label=label_str,
        provenance=dict(
            kind="converted",
            build=str(build),
            rules_sha256=provenance_rules_sha,
            note=" ".join(note_parts),
        ),
        hunters=hunters_out,
        species=species_out,
        sources=sources_out,
        replaces=replaces_out,
        groups=groups_out,
    )

    sim_verification = None
    if publishable:
        validate_wildlife_doc(
            wildlife_doc,
            expected_rules_sha256=rules_sha,
            rules_types=rules_meta["types"],
            opening_book=opening_book,
        )
        if verify_sim:
            sim_verification = verify_with_sim(
                wildlife_doc,
                rules_doc,
                opening_book=opening_book,
                sim_root=sim_root,
                run_match=opening_book is not None,
            )

    coverage = json.loads(data.encode(dict(
        schema=COVERAGE_SCHEMA,
        build=build,
        publishable=publishable,
        version_matched=version_matched,
        calibrated=False,
        training_eligible=False,
        meaning="exported_wildlife_values_compared_with_source_not_engine_behaviour",
        source_sha256=sim_digest(source),
        dat_sha256=dat_sha,
        rules_sha256=rules_sha,
        supplement_rules_sha256=supplement_rules_sha256,
        supplement_rules_binding=supplement_rules_binding,
        bindings_sha256=sim_digest(checked_bindings),
        supplement_sha256=sim_digest(supplement) if supplement is not None else None,
        opening_sha256=sim_digest(opening_book) if opening_book is not None else None,
        wildlife_sha256=sim_digest(wildlife_doc) if publishable else None,
        required_terrains=list(required_terrains),
        missing_terrains=missing_terrains,
        species=species_audit,
        hunters=hunter_audit,
        harvest_checks=harvest_audit,
        maps=maps_audit,
        blockers=blockers,
        notices=sorted(set(notices)),
        sim_verification=sim_verification,
    )))
    summary = json.loads(data.encode(summarize(coverage)))
    return wildlife_doc, coverage, summary


# ---------------------------------------------------------------------------
# Write-once private versioned publishing & verification
# ---------------------------------------------------------------------------

def default_output(build, rules_sha256, root=None):
    require(_hex64(rules_sha256), "rules_sha256 must be 64 lowercase hex chars")
    return _release_home(build, root) / f"wildlife-{rules_sha256[:12]}"


def publish_wildlife(folder, wildlife_doc, coverage, summary, *, build):
    """Write a complete versioned private wildlife profile atomically. Never overwrites different data."""
    require(coverage.get("schema") == COVERAGE_SCHEMA, "invalid wildlife coverage document")
    require(coverage.get("build") == build, f"coverage build {coverage.get('build')!r} != {build}")
    require(coverage.get("publishable") is True and not coverage.get("blockers"),
            f"refusing to publish incomplete wildlife profile: {[b['code'] for b in coverage.get('blockers', ())]}")
    require(coverage.get("version_matched") is True,
            "refusing to publish wildlife profile without verified version-matched supplement binding")
    require(_hex64(coverage.get("supplement_sha256")),
            "refusing to publish wildlife profile without authorized supplement")
    require(
        _hex64(coverage.get("supplement_rules_sha256"))
        and coverage["supplement_rules_sha256"] == coverage["rules_sha256"],
        "refusing to publish wildlife profile: supplement_rules_sha256 does not match bound rules_sha256",
    )
    _unqualified(coverage, "wildlife.coverage.json", required=True)
    _unqualified(summary, "wildlife.summary.json", required=True)
    validate_wildlife_doc(wildlife_doc, expected_rules_sha256=coverage["rules_sha256"])
    recomputed = json.loads(data.encode(summarize(coverage)))
    require(recomputed == summary, "wildlife.summary.json does not match wildlife.coverage.json")

    files = {
        "wildlife.json": wildlife_doc,
        "wildlife.coverage.json": coverage,
        "wildlife.summary.json": summary,
    }
    meta = dict(
        schema=RELEASE_SCHEMA,
        build=build,
        calibrated=False,
        training_eligible=False,
        rules_sha256=coverage["rules_sha256"],
        source_sha256=coverage["source_sha256"],
        dat_sha256=coverage["dat_sha256"],
        wildlife_sha256=sim_digest(wildlife_doc),
    )
    installed = _release_install(Path(folder), files, meta)
    # Re-read from disk to verify manifest integrity and qualification flags.
    load_published(installed, build, expected_rules_sha256=coverage["rules_sha256"])
    return installed


def load_published(folder, build, *, expected_rules_sha256=None):
    """Load and verify a write-once published private wildlife profile folder."""
    files, meta = _release_load(Path(folder), build, RELEASE_SCHEMA)
    _unqualified(meta, f"{Path(folder).name}/{MANIFEST}", required=True)
    for name in ("wildlife.json", "wildlife.coverage.json", "wildlife.summary.json"):
        require(name in files, f"missing {name} in published wildlife profile")
    wildlife_doc = files["wildlife.json"]
    coverage = files["wildlife.coverage.json"]
    summary = files["wildlife.summary.json"]
    _unqualified(coverage, "wildlife.coverage.json", required=True)
    _unqualified(summary, "wildlife.summary.json", required=True)
    require(coverage.get("publishable") is True and coverage.get("version_matched") is True,
            "published wildlife coverage must be publishable and version_matched")
    require(
        meta["rules_sha256"]
        == coverage["rules_sha256"]
        == coverage.get("supplement_rules_sha256")
        == wildlife_doc["provenance"]["rules_sha256"],
        "inconsistent rules_sha256 across published wildlife files",
    )
    if expected_rules_sha256 is not None:
        require(meta["rules_sha256"] == expected_rules_sha256,
                f"published wildlife binds rules {meta['rules_sha256']}, expected {expected_rules_sha256}")
    require(sim_digest(wildlife_doc) == meta["wildlife_sha256"] == coverage["wildlife_sha256"],
            "wildlife.json digest mismatch")
    validate_wildlife_doc(wildlife_doc, expected_rules_sha256=meta["rules_sha256"])
    require(json.loads(data.encode(summarize(coverage))) == summary,
            "published wildlife summary disagrees with coverage report")
    return files, meta


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_rms_flags(entries):
    out = {}
    for item in entries or ():
        require("=" in item, f"--rms expects TERRAIN=PATH, got {item!r}")
        terrain, path = item.split("=", 1)
        terrain, path = terrain.strip(), path.strip()
        require(terrain and path, f"invalid --rms argument {item!r}")
        require(terrain not in out, f"duplicate --rms terrain {terrain!r}")
        out[terrain] = dict(kind="rms", path=path)
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)

    p_disc = sub.add_parser("discover", help="inspect candidate Gaia animal slots in an authorized DAT (read-only)")
    p_disc.add_argument("--game", type=Path, required=True)
    p_disc.add_argument("--wheel", type=Path)

    p_ext = sub.add_parser("extract", help="extract raw wildlife DAT snapshot from an authorized installation")
    p_ext.add_argument("--game", type=Path, required=True)
    p_ext.add_argument("--build", type=int, required=True)
    p_ext.add_argument("--bindings", type=Path, required=True)
    p_ext.add_argument("--wheel", type=Path)
    p_ext.add_argument("--output", type=Path, help="write wildlife-source.json atomically (refuses overwrite)")

    p_pub = sub.add_parser("publish", help="convert and publish a rule-bound versioned private wildlife profile")
    src_grp = p_pub.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--game", type=Path, help="authorized AoE2 DE installation directory")
    src_grp.add_argument("--source", type=Path, help="previously extracted wildlife-source.json")
    p_pub.add_argument("--build", type=int, required=True)
    p_pub.add_argument("--bindings", type=Path, required=True)
    p_pub.add_argument("--rules", type=Path, required=True, help="target joint sim.rules.v1 rules.json")
    p_pub.add_argument("--openings", type=Path, help="optional paired openings.json for harvest/SIM check")
    p_pub.add_argument("--lookup", type=Path, help="optional paired lookup.json for build/catalog cross-check")
    p_pub.add_argument("--supplement", type=Path, help="authorized version-matched behavior & map supplement JSON")
    p_pub.add_argument("--rms", action="append", help="optional TERRAIN=PATH authorized RMS file(s)")
    p_pub.add_argument("--wheel", type=Path)
    p_pub.add_argument("--sim", type=Path, help="optional trusted AOE2_sim PR #106+ checkout for real reader check")
    p_pub.add_argument("--root", type=Path, help="release root (defaults to build/sim-data/releases)")
    p_pub.add_argument("--output", type=Path, help="explicit write-once output directory")
    p_pub.add_argument("--report-only", action="store_true",
                       help="audit coverage and blockers without writing a release; exits 3 if blocked")

    p_chk = sub.add_parser("check", help="verify a published private wildlife profile against bound rules & SIM")
    p_chk.add_argument("--profile", type=Path, required=True)
    p_chk.add_argument("--build", type=int, required=True)
    p_chk.add_argument("--rules", type=Path, required=True)
    p_chk.add_argument("--openings", type=Path)
    p_chk.add_argument("--sim", type=Path, help="optional trusted AOE2_sim PR #106+ checkout")

    args = cli.parse_args(argv)
    try:
        if args.action == "discover":
            wheel = args.wheel or data.WORK / "wheels" / data.WHEEL
            raw = data.read_dat(args.game / data.RULES, wheel)
            rows = discover_gaia_animals(
                raw,
                airesourcetypes=data.load(args.game / data.DAT / "airesourcetypes.json"),
                labels_en=data.labels(args.game / data.LABELS.format("en")),
            )
            print(json.dumps(dict(count=len(rows), candidates=rows), indent=2, sort_keys=True, ensure_ascii=False))
            return

        if args.action == "extract":
            bindings = load_strict(args.bindings)
            source = extract_from_game(args.game, args.build, bindings, wheel=args.wheel)
            if args.output:
                raw_bytes = data.encode(source)
                if args.output.exists():
                    require(args.output.read_bytes() == raw_bytes,
                            f"{args.output} already exists with different content; choose another path")
                else:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    with args.output.open("xb") as fh:
                        fh.write(raw_bytes)
                print(json.dumps(dict(output=str(args.output), source_sha256=sim_digest(source),
                                      dat_sha256=source["dat_sha256"]), indent=2, sort_keys=True))
            else:
                print(json.dumps(source, indent=2, sort_keys=True, ensure_ascii=False))
            return

        if args.action == "publish":
            bindings = load_strict(args.bindings)
            source = (
                extract_from_game(args.game, args.build, bindings, wheel=args.wheel)
                if args.game is not None
                else load_strict(args.source)
            )
            require(source.get("build") == args.build,
                    f"source build {source.get('build')!r} does not match --build {args.build}")
            rules_doc = load_strict(args.rules)
            opening_book = load_strict(args.openings) if args.openings else None
            lookup = load_strict(args.lookup) if args.lookup else None
            supplement = load_strict(args.supplement) if args.supplement else None
            base_dir = args.supplement.resolve().parent if args.supplement else Path.cwd()
            wildlife_doc, coverage, summary = convert_wildlife(
                source,
                rules_doc,
                bindings=bindings,
                supplement=supplement,
                opening_book=opening_book,
                lookup=lookup,
                extra_rms=_parse_rms_flags(args.rms),
                sim_root=args.sim,
                base_dir=base_dir,
                report_only=args.report_only,
            )
            if args.report_only:
                print(json.dumps(
                    dict(
                        summary=summary,
                        rules_binding=coverage["supplement_rules_binding"],
                        blockers=coverage["blockers"],
                    ),
                    indent=2, sort_keys=True, ensure_ascii=False,
                ))
                if not coverage["publishable"]:
                    sys.exit(data.NOT_PASSED)
                return
            target = args.output or default_output(args.build, coverage["rules_sha256"], root=args.root)
            folder = publish_wildlife(target, wildlife_doc, coverage, summary, build=args.build)
            print(json.dumps(dict(folder=str(folder), summary=summary), indent=2, sort_keys=True, ensure_ascii=False))
            return

        if args.action == "check":
            rules_doc = load_strict(args.rules)
            rules_sha, _ = rules_binding(rules_doc, sim_root=args.sim)
            files, meta = load_published(args.profile, args.build, expected_rules_sha256=rules_sha)
            opening_book = load_strict(args.openings) if args.openings else None
            sim_res = verify_with_sim(
                files["wildlife.json"],
                rules_doc,
                opening_book=opening_book,
                sim_root=args.sim,
                run_match=opening_book is not None,
            )
            print(json.dumps(dict(ok=True, build=args.build, rules_sha256=rules_sha,
                                  wildlife_sha256=meta["wildlife_sha256"],
                                  sim_verification=sim_res), indent=2, sort_keys=True, ensure_ascii=False))
            return
    except (KeyError, OSError, ValueError, TypeError, IndexError, ImportError) as exc:
        cli.error(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
