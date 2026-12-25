"""Strict subset extractor for wildlife placement in authorized AoE2 DE .rms scripts.

Reads only explicit local files supplied by the caller. Never guesses unresolved
includes, undeclared conditionals, missing distance bounds, or unstated group spreads.
Unsupported RMS constraints are recorded in full so downstream coverage reports can
distinguish direct source values, provable derivations, engine approximations, and unknowns.
"""
from __future__ import annotations

from hashlib import sha256
from math import floor, hypot
from pathlib import Path
import re

# Directives that change object count, spacing, or filtering beyond sim.wildlife.v1.
UNMODELED_DIRECTIVES = frozenset({
    "actor_area",
    "actor_area_radius",
    "actor_area_to_place_in",
    "avoid_actor_area",
    "avoid_all_actor_areas",
    "avoid_cliff_zone",
    "avoid_forest_zone",
    "find_closest",
    "force_placement",
    "group_variance",
    "max_distance_to_other_zones",
    "min_distance_group_placement",
    "min_distance_to_map_edge",
    "second_object",
    "set_circular_placement",
    "set_scaling_to_map_size",
    "set_scaling_to_player_number",
    "temp_min_distance_group_placement",
    "terrain_to_place_on",
})

_SECTIONS = frozenset({
    "PLAYER_SETUP",
    "LAND_GENERATION",
    "ELEVATION_GENERATION",
    "CLIFF_GENERATION",
    "TERRAIN_GENERATION",
    "CONNECTION_GENERATION",
    "OBJECTS_GENERATION",
})

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INT = re.compile(r"^-?(?:0|[1-9]\d*)$")
_NUM = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?$")


class RmsError(ValueError):
    """The RMS source is malformed, ambiguous, or outside the audited subset."""


def lattice_capacity(spread):
    """Exact integer-grid capacity matching sim/wildlife.py populate()."""
    if type(spread) not in (int, float) or spread < 0:
        return 0
    radius = floor(spread)
    return sum(
        1
        for y in range(-radius, radius + 1)
        for x in range(-radius, radius + 1)
        if hypot(x, y) <= spread
    )


def strip_comments(text):
    """Remove /* ... */ comments and refuse unclosed or stray comment delimiters."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i:i + 2] == "/*":
            end = text.find("*/", i + 2)
            if end < 0:
                raise RmsError("unclosed /* comment in RMS file")
            # Preserve line breaks so downstream line-oriented diagnostics stay accurate.
            out.append("\n" * text[i:end + 2].count("\n"))
            i = end + 2
        elif text[i:i + 2] == "*/":
            raise RmsError("stray */ comment terminator in RMS file")
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _sha256_bytes(raw):
    return sha256(raw).hexdigest()


def _resolve_include(target, includes_dir):
    if includes_dir is None:
        raise RmsError(f"unresolved RMS include {target!r}: no authorized includes_dir provided")
    base = Path(includes_dir).resolve(strict=True)
    name = target.strip().strip('"').strip("'")
    if not name or Path(name).is_absolute():
        raise RmsError(f"invalid RMS include path {target!r}")
    candidate = (base / name).resolve()
    if base not in candidate.parents or not candidate.is_file():
        raise RmsError(f"unresolved RMS include {target!r} inside {base}")
    return candidate


def load_with_includes(path, *, includes_dir=None, _stack=()):
    """Read an RMS file and recursively expand explicit authorized includes.

    Returns (expanded_text, file_digests) where file_digests maps display path -> sha256.
    """
    resolved = Path(path).resolve(strict=True)
    if resolved in _stack:
        raise RmsError(f"circular RMS include detected: {resolved.name}")
    raw = resolved.read_bytes()
    digests = {resolved.name: _sha256_bytes(raw)}
    text = strip_comments(raw.decode("utf-8-sig"))
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#include_drs ") or stripped.startswith("#include "):
            parts = stripped.split()
            if len(parts) < 2:
                raise RmsError(f"malformed include directive: {stripped!r}")
            inc_path = _resolve_include(parts[1], includes_dir)
            inc_text, inc_digests = load_with_includes(
                inc_path, includes_dir=includes_dir, _stack=(*_stack, resolved)
            )
            digests.update(inc_digests)
            out.append(inc_text)
        else:
            out.append(line)
    return "\n".join(out) + "\n", digests


def evaluate_conditionals(text, defines=None):
    """Evaluate if/elseif/else/endif using only explicitly declared boolean flags.

    ``defines`` may be:
      - None: no flags are pre-declared (any undeclared `if` outside #define raises RmsError)
      - dict[str, bool]: explicit truth values for declared flags
    """
    if defines is None:
        flags = {}
    elif isinstance(defines, dict) and all(isinstance(k, str) and type(v) is bool for k, v in defines.items()):
        flags = dict(defines)
    else:
        raise RmsError("defines must be a mapping of flag name -> bool")

    out = []
    # Stack entries: [parent_active, any_branch_taken, current_active, seen_else]
    stack = []

    def is_active():
        return all(frame[2] for frame in stack)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if is_active():
                out.append("")
            continue
        tokens = line.split()
        head = tokens[0]
        if head == "#define":
            if len(tokens) != 2 or not _IDENT.match(tokens[1]):
                raise RmsError(f"malformed #define directive: {line!r}")
            if is_active():
                flags[tokens[1]] = True
            continue
        if head == "if":
            if len(tokens) != 2 or not _IDENT.match(tokens[1]):
                raise RmsError(f"malformed if directive: {line!r}")
            parent = is_active()
            if parent:
                if tokens[1] not in flags:
                    raise RmsError(f"undeclared RMS conditional flag {tokens[1]!r}")
                cond = flags[tokens[1]]
            else:
                cond = False
            stack.append([parent, cond, parent and cond, False])
            continue
        if head == "elseif":
            if not stack or stack[-1][3]:
                raise RmsError(f"misplaced elseif directive: {line!r}")
            if len(tokens) != 2 or not _IDENT.match(tokens[1]):
                raise RmsError(f"malformed elseif directive: {line!r}")
            parent, taken, _, _ = stack[-1]
            if parent and not taken:
                if tokens[1] not in flags:
                    raise RmsError(f"undeclared RMS conditional flag {tokens[1]!r}")
                cond = flags[tokens[1]]
            else:
                cond = False
            stack[-1][1] = taken or cond
            stack[-1][2] = parent and (not taken) and cond
            continue
        if head == "else":
            if not stack or stack[-1][3] or len(tokens) != 1:
                raise RmsError(f"misplaced else directive: {line!r}")
            parent, taken, _, _ = stack[-1]
            stack[-1][2] = parent and (not taken)
            stack[-1][3] = True
            continue
        if head == "endif":
            if not stack or len(tokens) != 1:
                raise RmsError("unmatched endif directive")
            stack.pop()
            continue
        if is_active():
            out.append(raw_line)
    if stack:
        raise RmsError("unclosed if directive in RMS file")
    return "\n".join(out) + "\n", flags


def _tokenize(text):
    return re.findall(r"<[A-Z_]+>|\{|\}|[^\s\{\}]+", text)


def _parse_int(token, label):
    if not _INT.match(token):
        raise RmsError(f"{label} expects an integer, got {token!r}")
    return int(token)


def _parse_number(token, label):
    if not _NUM.match(token):
        raise RmsError(f"{label} expects a number, got {token!r}")
    value = float(token)
    return int(token) if "." not in token else value


def _parse_start_random(tokens, pos, consts, random_consts, notices):
    """Parse start_random ... percent_chance N #const NAME VAL ... end_random."""
    pos += 1  # consume 'start_random'
    branches = []
    current_pct = None
    current_defs = {}

    def flush():
        if current_pct is not None:
            branches.append((current_pct, dict(current_defs)))

    while pos < len(tokens):
        tok = tokens[pos]
        if tok == "end_random":
            flush()
            pos += 1
            break
        if tok == "percent_chance":
            flush()
            if pos + 1 >= len(tokens):
                raise RmsError("truncated percent_chance in start_random")
            pct = _parse_int(tokens[pos + 1], "percent_chance")
            if not 1 <= pct <= 100:
                raise RmsError(f"percent_chance out of range: {pct}")
            current_pct = pct
            current_defs = {}
            pos += 2
            continue
        if tok == "#const":
            if current_pct is None or pos + 2 >= len(tokens):
                raise RmsError("misplaced or truncated #const inside start_random")
            name = tokens[pos + 1]
            val = _parse_int(tokens[pos + 2], f"#const {name}")
            if not _IDENT.match(name):
                raise RmsError(f"invalid #const name {name!r}")
            if name in current_defs and current_defs[name] != val:
                raise RmsError(f"conflicting #const {name!r} inside one start_random branch")
            current_defs[name] = val
            pos += 3
            continue
        if tok == "create_object":
            raise RmsError("create_object directly inside start_random is not supported without explicit table")
        raise RmsError(f"unsupported token {tok!r} inside start_random")
    else:
        raise RmsError("unclosed start_random block")

    if not branches:
        raise RmsError("empty start_random block")
    total_pct = sum(pct for pct, _ in branches)
    if total_pct > 100:
        raise RmsError(f"start_random percent_chance total {total_pct} exceeds 100")
    all_names = {name for _, defs in branches for name in defs}
    for name in sorted(all_names):
        if name in consts or name in random_consts:
            raise RmsError(f"conflicting redefinition of #const {name!r} in start_random")
        if total_pct < 100 or any(name not in defs for _, defs in branches):
            raise RmsError(
                f"start_random for {name!r} does not cover 100% of branches (total={total_pct})"
            )
        weighted = [(defs[name], pct) for pct, defs in branches]
        random_consts[name] = weighted
        pcts = [pct for _, pct in weighted]
        if max(pcts) - min(pcts) > 1:
            notices.append(f"non_uniform_start_random:{name}")
    return pos


def _parse_block(tokens, pos):
    if pos >= len(tokens) or tokens[pos] != "{":
        raise RmsError("expected '{' after create_object target")
    pos += 1
    body = []
    while pos < len(tokens) and tokens[pos] != "}":
        if tokens[pos] == "{":
            raise RmsError("nested '{' inside create_object block")
        body.append(tokens[pos])
        pos += 1
    if pos >= len(tokens) or tokens[pos] != "}":
        raise RmsError("unclosed create_object block")
    return body, pos + 1


def _parse_object_directives(body):
    """Parse directives inside one create_object { ... } block."""
    directives = {
        "number_of_objects": None,
        "number_of_groups": None,
        "min_distance_to_players": None,
        "max_distance_to_players": None,
        "group_placement_radius": None,
        "resource_delta": None,
        "set_gaia_object_only": False,
        "set_place_for_every_player": False,
        "grouping": None,
        "unmodeled": [],
    }
    i, n = 0, len(body)
    single_int = {"number_of_objects", "number_of_groups", "resource_delta"}
    single_num = {"min_distance_to_players", "max_distance_to_players", "group_placement_radius"}
    unmodeled_with_arg = {
        "actor_area",
        "actor_area_radius",
        "actor_area_to_place_in",
        "avoid_actor_area",
        "avoid_cliff_zone",
        "avoid_forest_zone",
        "group_variance",
        "max_distance_to_other_zones",
        "min_distance_group_placement",
        "min_distance_to_map_edge",
        "second_object",
        "temp_min_distance_group_placement",
        "terrain_to_place_on",
    }
    while i < n:
        tok = body[i]
        if tok in single_int:
            if i + 1 >= n:
                raise RmsError(f"missing argument for {tok}")
            directives[tok] = _parse_int(body[i + 1], tok)
            i += 2
        elif tok in single_num:
            if i + 1 >= n:
                raise RmsError(f"missing argument for {tok}")
            directives[tok] = _parse_number(body[i + 1], tok)
            i += 2
        elif tok == "set_gaia_object_only":
            directives["set_gaia_object_only"] = True
            i += 1
        elif tok == "set_place_for_every_player":
            directives["set_place_for_every_player"] = True
            i += 1
        elif tok == "set_tight_grouping":
            directives["grouping"] = "tight"
            i += 1
        elif tok == "set_loose_grouping":
            directives["grouping"] = "loose"
            i += 1
        elif tok in unmodeled_with_arg:
            if i + 1 >= n:
                raise RmsError(f"missing argument for {tok}")
            directives["unmodeled"].append(f"{tok}:{body[i + 1]}")
            i += 2
        elif tok in UNMODELED_DIRECTIVES:
            directives["unmodeled"].append(tok)
            i += 1
        else:
            # Record unknown directives explicitly instead of silently ignoring them.
            if i + 1 < n and _NUM.match(body[i + 1]):
                directives["unmodeled"].append(f"unknown_directive:{tok}:{body[i + 1]}")
                i += 2
            else:
                directives["unmodeled"].append(f"unknown_directive:{tok}")
                i += 1
    return directives


def _resolve_target(target, consts, random_consts):
    if _INT.match(target):
        return [(int(target), 100)], False
    if target in random_consts:
        entries = random_consts[target]
        pcts = [pct for _, pct in entries]
        return entries, (max(pcts) - min(pcts) > 1)
    if target in consts:
        return [(consts[target], 100)], False
    return None, False


def parse_rms_text(
    text,
    *,
    species_by_id,
    terrain,
    defines=None,
    grouping_spread=None,
    source_name="<rms>",
    source_sha256=None,
    file_digests=None,
):
    """Parse already-expanded RMS text into structured wildlife groups + provenance audit.

    Does NOT fill in demo defaults. Any missing required placement parameter produces a
    blocker entry instead of inventing a number.
    """
    if not isinstance(terrain, str) or not terrain:
        raise RmsError("terrain must be a non-empty string")
    cleaned = strip_comments(text)
    evaluated, resolved_flags = evaluate_conditionals(cleaned, defines=defines)
    tokens = _tokenize(evaluated)

    consts, random_consts, notices = {}, {}, []
    objects_seen = False
    section = None
    non_wildlife_objects = 0
    raw_groups = []
    neutral_wildlife = []
    blockers = []

    pos = 0
    while pos < len(tokens):
        tok = tokens[pos]
        if tok.startswith("<") and tok.endswith(">"):
            sec = tok[1:-1]
            if sec not in _SECTIONS:
                raise RmsError(f"unknown RMS section {tok}")
            section = sec
            if sec == "OBJECTS_GENERATION":
                objects_seen = True
            pos += 1
            continue
        if tok == "#const":
            if pos + 2 >= len(tokens):
                raise RmsError("truncated #const directive")
            name = tokens[pos + 1]
            val = _parse_int(tokens[pos + 2], f"#const {name}")
            if not _IDENT.match(name):
                raise RmsError(f"invalid #const name {name!r}")
            if name in random_consts or (name in consts and consts[name] != val):
                raise RmsError(f"conflicting #const definition for {name!r}")
            if name in consts:
                notices.append(f"duplicate_identical_const:{name}")
            consts[name] = val
            pos += 3
            continue
        if tok == "start_random":
            pos = _parse_start_random(tokens, pos, consts, random_consts, notices)
            continue
        if section == "OBJECTS_GENERATION" and tok == "create_object":
            if pos + 1 >= len(tokens):
                raise RmsError("truncated create_object")
            target = tokens[pos + 1]
            body, pos = _parse_block(tokens, pos + 2)
            resolved, non_uniform = _resolve_target(target, consts, random_consts)
            if resolved is None:
                # Could be a built-in engine constant (e.g. TOWN_CENTER, VILLAGER, GOLD, STONE, TREE).
                non_wildlife_objects += 1
                continue
            matched = [species_by_id[uid] for uid, _ in resolved if uid in species_by_id]
            unmatched = [uid for uid, _ in resolved if uid not in species_by_id]
            if not matched:
                non_wildlife_objects += 1
                continue
            if unmatched:
                blockers.append(dict(
                    code="rms_mixed_species_pool",
                    target=f"maps.{terrain}.{target}",
                    detail=f"start_random pool mixes wildlife and unmapped unit IDs: {unmatched}",
                    owner="converter",
                ))
                continue
            species_pool = list(dict.fromkeys(matched))
            info = _parse_object_directives(body)
            if info["resource_delta"] not in (None, 0):
                blockers.append(dict(
                    code="rms_resource_delta_unsupported",
                    target=f"maps.{terrain}.{target}",
                    detail=f"resource_delta {info['resource_delta']} changes food amount beyond sim.wildlife.v1",
                    owner="simulator",
                ))
                continue
            if not info["set_place_for_every_player"]:
                neutral_wildlife.append(dict(
                    target=target,
                    species=species_pool,
                    count=info["number_of_objects"] or 1,
                    groups=info["number_of_groups"] or 1,
                    unmodeled_conditions=list(info["unmodeled"]),
                ))
                notices.append(f"neutral_map_wildlife_unmodeled:{terrain}:{target}")
                continue
            if not info["set_gaia_object_only"]:
                notices.append(f"missing_gaia_only_flag:{terrain}:{target}")

            count = info["number_of_objects"]
            count_origin = "direct_source"
            if count is None:
                count = 1
                count_origin = "provable_derivation"
            elif count <= 0:
                blockers.append(dict(
                    code="rms_invalid_count",
                    target=f"maps.{terrain}.{target}.count",
                    detail=f"number_of_objects must be >= 1, got {count}",
                    owner="input",
                ))
                continue
            if any(item.startswith("group_variance:") for item in info["unmodeled"]):
                count_origin = "engine_approximation"

            repeats = info["number_of_groups"]
            repeats_origin = "direct_source"
            if repeats is None:
                repeats = 1
                repeats_origin = "provable_derivation"
            elif repeats <= 0:
                blockers.append(dict(
                    code="rms_invalid_group_count",
                    target=f"maps.{terrain}.{target}.groups",
                    detail=f"number_of_groups must be >= 1, got {repeats}",
                    owner="input",
                ))
                continue

            near, far = info["min_distance_to_players"], info["max_distance_to_players"]
            if near is None or far is None:
                distance = None
                distance_origin = "unknown"
                blockers.append(dict(
                    code="rms_missing_distance_bounds",
                    target=f"maps.{terrain}.{target}.distance",
                    detail="min_distance_to_players and max_distance_to_players are both required",
                    owner="input",
                ))
            elif not (0 < near <= far):
                distance = None
                distance_origin = "unknown"
                blockers.append(dict(
                    code="rms_invalid_distance_bounds",
                    target=f"maps.{terrain}.{target}.distance",
                    detail=f"expected 0 < near <= far, got [{near}, {far}]",
                    owner="input",
                ))
            else:
                distance = [near, far]
                distance_origin = "engine_approximation" if info["unmodeled"] else "direct_source"

            raw_spread = info["group_placement_radius"]
            if raw_spread is not None:
                if raw_spread < 0:
                    spread = None
                    spread_origin = "unknown"
                    blockers.append(dict(
                        code="rms_invalid_spread",
                        target=f"maps.{terrain}.{target}.spread",
                        detail=f"group_placement_radius must be >= 0, got {raw_spread}",
                        owner="input",
                    ))
                else:
                    spread = raw_spread
                    spread_origin = "direct_source"
            elif count == 1:
                spread = 0
                spread_origin = "provable_derivation"
            elif (
                info["grouping"] is not None
                and isinstance(grouping_spread, dict)
                and info["grouping"] in grouping_spread
            ):
                spread = grouping_spread[info["grouping"]]
                spread_origin = "engine_approximation"
            else:
                spread = None
                spread_origin = "unknown"
                blockers.append(dict(
                    code="rms_missing_spread",
                    target=f"maps.{terrain}.{target}.spread",
                    detail="group_placement_radius missing for multi-animal group without grouping_spread rule",
                    owner="input",
                ))

            if spread is not None and count > lattice_capacity(spread):
                blockers.append(dict(
                    code="rms_spread_too_small",
                    target=f"maps.{terrain}.{target}.spread",
                    detail=f"count {count} does not fit lattice disk of spread {spread}",
                    owner="input",
                ))

            species_origin = (
                "engine_approximation"
                if non_uniform
                else ("direct_source" if len(species_pool) == 1 else "provable_derivation")
            )
            species_value = species_pool[0] if len(species_pool) == 1 else species_pool
            unmodeled = sorted(info["unmodeled"])
            if non_uniform:
                unmodeled.append("non_uniform_percent_chance")

            for group_idx in range(repeats):
                raw_groups.append(dict(
                    group=dict(
                        species=species_value,
                        count=count,
                        distance=distance,
                        spread=spread,
                        terrains=[terrain],
                    ),
                    source_ref=f"rms:{terrain}:{source_name}:{target}#{group_idx}",
                    source_sha256=source_sha256,
                    unit_ids=[uid for uid, _ in resolved],
                    field_origins=dict(
                        species=species_origin,
                        count=count_origin,
                        distance=distance_origin,
                        spread=spread_origin,
                        repeats=repeats_origin if repeats > 1 else "direct_source",
                    ),
                    unmodeled_conditions=unmodeled,
                ))
            continue
        pos += 1

    if not objects_seen:
        raise RmsError(f"missing <OBJECTS_GENERATION> section in {source_name}")

    return dict(
        terrain=terrain,
        source_kind="rms",
        source_name=source_name,
        source_sha256=source_sha256,
        file_digests=dict(file_digests or ({source_name: source_sha256} if source_sha256 else {})),
        resolved_defines=resolved_flags,
        groups=raw_groups,
        neutral_wildlife=neutral_wildlife,
        non_wildlife_objects=non_wildlife_objects,
        notices=sorted(set(notices)),
        blockers=blockers,
    )


def parse_rms_file(
    path,
    *,
    species_by_id,
    terrain,
    expected_sha256=None,
    defines=None,
    includes_dir=None,
    grouping_spread=None,
):
    """Load an authorized local .rms file, verify optional SHA-256, and extract wildlife groups."""
    resolved = Path(path).resolve(strict=True)
    raw_sha = _sha256_bytes(resolved.read_bytes())
    if expected_sha256 is not None and raw_sha != expected_sha256:
        raise RmsError(
            f"RMS file {resolved.name} SHA-256 mismatch: expected {expected_sha256}, got {raw_sha}"
        )
    expanded, digests = load_with_includes(resolved, includes_dir=includes_dir)
    return parse_rms_text(
        expanded,
        species_by_id=species_by_id,
        terrain=terrain,
        defines=defines,
        grouping_spread=grouping_spread,
        source_name=resolved.name,
        source_sha256=raw_sha,
        file_digests=digests,
    )
