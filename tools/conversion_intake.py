"""Prove that an unpinned source folder is the strict reading of exactly its stated inputs.

The receipt is recomputed from the stored files, not trusted. It protects against missing, mixed
up, outdated and edited files. It is not a signature: whoever rewrites a whole folder consistently
is not detected. Fields whose meaning is fixed here are checked against that meaning, because an
editor can renew a digest. None of this says anything about behaviour, training or the real Build.
"""
from __future__ import annotations

from hashlib import sha256
import json
import re

from tools import dat_strict
from tools import sim_data as data

SCHEMA, RECEIPT, TABLE = "ab.release.intake.v2", "intake.json", "unitlines.json"
CENSUS = "ab.census.v1"
ENTERED = "title screen, entered by the operator"
INVENTORY = {"exe_version", "steam_build", "files", "tree_count", "trees_sha256"}
OUTPUTS = ("pin.json", "rules.json", "audit.json", "census.json", TABLE)
READING = {"schema", "dat_version", "parser_sha256", "file_sha256", "file_bytes", "content_bytes", "rewritten_pointers",
           "operations", "attributes", "unknown_operations", "states", "admission"}
VERSION_BYTES, POINTER_BYTES = 8, 4       # the least that a content holds, and the size of one slot pointer


def digest(doc):
    return sha256(data.encode(doc)).hexdigest()


def same(a, b):
    """Equal as stored JSON. A plain comparison takes true for 1, and 1.0 as well."""
    return data.encode(a) == data.encode(b)


def _count(value, low, high=None):
    return type(value) is int and low <= value and (high is None or value <= high)


def table(raw):
    """The unit lines as they were read. The kept lines alone cannot show what the filter removed."""
    return dict(path=data.LINES, text=raw.decode("utf8"))


def _lines(files):
    raw, slots = files[TABLE]["text"].encode("utf8"), files["census.json"]["scope"]["slots"]["0"]
    listed = data.tree_objects(files["rules.json"])
    kept = {line: chain for line, chain in data.unit_lines(raw, slots)[0] if set(chain) & listed}
    return data.line_audit(raw, slots, listed), kept


def seal(build, files, reading):
    """The receipt of a new folder. ``reading`` is what sim_data.read_dat reported about the DAT."""
    pin = files["pin.json"]
    receipt = dict(schema=SCHEMA, build=build, dat=reading, lines=_lines(files)[0], sources=dict(
        dat_version=pin["dat_version"], parser=pin["parser"], input_sha256=digest(pin)))
    return dict(receipt, binding=_binding(files, receipt))


def _binding(files, receipt):
    return dict(files={name: digest(files[name]) for name in OUTPUTS},
                receipt_sha256=digest({k: v for k, v in receipt.items() if k != "binding"}))


def claims(files, meta):
    """Whether this folder presents itself as strictly read. An older one never does."""
    receipt = files.get(RECEIPT) or {}
    return SCHEMA in (meta.get("intake"), receipt.get("schema")) or "binding" in receipt


def problems(build, files):
    """Every reason why this folder is not what its receipt says. An empty list means that it is."""
    receipt = files.get(RECEIPT)
    if receipt is None:
        return ["receipt_missing"]
    if receipt.get("schema") != SCHEMA:
        return ["receipt_without_binding"]
    if absent := [name for name in OUTPUTS if name not in files]:
        return [f"missing_{name}" for name in absent]
    found = []
    try:
        for name, fine in _checks(build, files, receipt):
            if not fine and name not in found:
                found.append(name)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        found.append(f"unreadable: {type(exc).__name__}: {exc}")
    return found


def census_conflicts(build, rules, census):
    """Where an object census contradicts these rules or itself. This program never writes such a census.

    What a real installation may contain is no conflict: civilizations with unequal slot counts,
    references to objects that nobody lists, or a first census that did not record its scope.
    conversion_release.census_problems reports those as an incomplete denominator.
    """
    civs, rows, scope = census["civs"], census["objects"], census.get("scope")
    found = [name for name, wrong in (
        ("another_census_format", census["schema"] != CENSUS),
        ("another_build", not same(census["build"], build)),
        ("census_differs", not same(civs, sorted(int(k) for k in rules["civs"]))),
        ("census_object_differs", not all(_placed(key, row, civs) for key, row in rows.items()))) if wrong]
    if not found and scope is not None:      # the scope only means something for the right objects and civilizations
        found = _scope_conflicts(rules, civs, rows, scope)
    if rules["units"].keys() - rows.keys():
        found.append("census_misses_converted_objects")
    return found


def _scope_conflicts(rules, civs, rows, scope):
    slots, empty, other = scope["slots"], scope["empty"], scope["other_civs"]
    if (slots.keys() != {str(c) for c in (0, *civs)} or not all(_count(v, 0) for v in slots.values())
            or not all(_count(c, 1) for c in other) or other != sorted(set(other) - set(civs))):
        return ["census_scope_differs"]
    found, listed, size = [], {int(key) for key in rows}, max(slots.values())
    # Together, the listed objects and the empty slots fill the longest civilization exactly once.
    if (not all(_count(uid, 0, size - 1) for uid in (*listed, *empty)) or empty != sorted(set(empty) - listed)
            or len(listed) + len(empty) != size or not same(scope["populated"], len(listed))):
        found.append("object_census_truncated")
    if (any(int(key) >= slots[str(c)] for key, row in rows.items() for c in _holders(row))
            or any(int(key) >= slots["0"] for key in rules["units"])):       # the rules were read from Gaia
        found.append("census_object_outside_its_slots")
    return found


def _holders(row):
    """Every slot list that has the object, as far as the row itself shows it.

    Gaia is not among ``civs``. It has the object if it states production sites for it, if it is a
    user of any compared value, or if no civilization has the object. The IDs of the sites are
    references to other objects, so they say nothing about the slot of this one.
    """
    gaia = row.get("gaia_sites") or any(
        0 in users for values in row.get("variants", {}).values() for _, users in values)
    return [*row["civs"], 0] if gaia or not row["civs"] else row["civs"]


def _placed(key, row, civs):
    """Whether a census row carries its own ID and only names civilizations that have the object."""
    held = row.get("civs", civs)            # the first census did not list them
    named = {*row["start_civs"], *(int(c) for c in row.get("civ_sites", {}))}
    named |= {c for values in row.get("variants", {}).values() for _, users in values for c in users if c != 0}
    return (type(row["id"]) is int and row["id"] >= 0 and str(row["id"]) == key
            and same(held, [c for c in civs if c in held]) and named <= set(held))


def _checks(build, files, receipt):
    pin, rules, census, reading = files["pin.json"], files["rules.json"], files["census.json"], receipt["dat"]
    inputs, parser = pin["inventory"]["files"], dict(wheel=data.WHEEL, sha256=data.WHEEL_HASH)
    commands = [(c[0], c[3]) for rows in rules["effects"].values() for c in rows]
    lines, kept = _lines(files)
    yield "another_build", all(same(doc["build"], build) for doc in (receipt, pin, rules))
    for name in census_conflicts(build, rules, census):
        yield name, False
    yield "another_parser", (pin["parser"] == receipt["sources"]["parser"] == parser
                             and reading["parser_sha256"] == data.WHEEL_HASH)
    versions = {doc["dat_version"] for doc in (pin, rules, reading, receipt["sources"])}
    yield "another_dat_version", len(versions) == 1
    yield "unreviewed_dat_version", (data.FORMATS.get(dat_strict.number(pin["dat_version"].encode()))
                                     == data.WHEEL_HASH)
    yield "another_input", (inputs.keys() == set(data.INPUTS) and reading["file_sha256"] == inputs[data.RULES]
                            and lines["file_sha256"] == inputs[data.LINES]
                            and digest(pin) == rules["input_sha256"] == receipt["sources"]["input_sha256"])
    yield "another_source_record", (
        pin.keys() == {"build", "build_source", "dat_version", "parser", "inventory"} and pin["build_source"] == ENTERED
        and pin["inventory"].keys() == INVENTORY
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in (*inputs.values(), pin["inventory"]["trees_sha256"])))
    yield "another_line_table", same(files[TABLE], dict(path=data.LINES, text=files[TABLE]["text"]))
    yield "another_receipt_format", (receipt.keys() == {"schema", "build", "dat", "lines", "sources", "binding"}
                                     and receipt["sources"].keys() == {"dat_version", "parser", "input_sha256"}
                                     and reading.get("schema") == dat_strict.SCHEMA)
    yield "incomplete_reading", (reading.keys() == READING and same({**reading, **dat_strict.usage(commands)}, reading)
                                 and reading["rewritten_pointers"].keys() == set(dat_strict.POINTER_SLOTS))
    size, pointers = reading.get("content_bytes"), reading["rewritten_pointers"].values()
    sized = _count(size, VERSION_BYTES, dat_strict.MAX_CONTENT)
    yield "impossible_size", sized and _count(reading.get("file_bytes"), 1, dat_strict.MAX_STREAM)
    # Every rewritten pointer takes its own place in the content, behind the version.
    room = ((size if sized else dat_strict.MAX_CONTENT) - VERSION_BYTES) // POINTER_BYTES
    yield "impossible_pointer_count", all(_count(n, 0, room) for n in pointers) and sum(pointers) <= room
    # The exception for the pinned file belongs to its own Build, so it admits nothing here.
    yield "not_admitted", (not dat_strict.usage(commands)["unknown_operations"] and not reading["unknown_operations"]
                           and same({**reading, **data.admission(reading)}, reading))
    yield "lines_differ", (not lines["problems"] and same(lines, receipt["lines"])
                           and same(kept, rules["lines"]))
    yield "content_changed", receipt["binding"] == _binding(files, receipt)
    yield "audit_differs", digest(data.audit(rules, pin)) == digest(files["audit.json"])      # may raise, so it is last


def stored(files):
    """The same documents as they come back from disk."""
    return {name: json.loads(data.encode(doc)) for name, doc in files.items()}
