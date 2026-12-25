"""Prove that an unpinned source folder is the strict reading of exactly its stated inputs.

The receipt is recomputed from the stored files, not trusted. It protects against missing, mixed
up, outdated and edited files. It is not a signature: whoever rewrites a whole folder consistently
is not detected. It says nothing about behaviour, training or which Build the game really is.
"""
from __future__ import annotations

from hashlib import sha256
import json

from tools import dat_strict
from tools import sim_data as data

SCHEMA, RECEIPT, TABLE = "ab.release.intake.v2", "intake.json", "unitlines.json"
OUTPUTS = ("pin.json", "rules.json", "audit.json", "census.json", TABLE)
READING = {"schema", "dat_version", "parser_sha256", "file_sha256", "file_bytes", "content_bytes", "rewritten_pointers",
           "operations", "attributes", "unknown_operations", "states", "admission"}


def digest(doc):
    return sha256(data.encode(doc)).hexdigest()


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
            if not fine:
                found.append(name)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        found.append(f"unreadable: {type(exc).__name__}: {exc}")
    return found


def _checks(build, files, receipt):
    pin, rules, census, reading = files["pin.json"], files["rules.json"], files["census.json"], receipt["dat"]
    inputs, parser = pin["inventory"]["files"], dict(wheel=data.WHEEL, sha256=data.WHEEL_HASH)
    commands = [(c[0], c[3]) for rows in rules["effects"].values() for c in rows]
    lines, kept = _lines(files)
    yield "another_build", {doc["build"] for doc in (receipt, pin, rules, census)} == {build}
    yield "another_parser", (pin["parser"] == receipt["sources"]["parser"] == parser
                             and reading["parser_sha256"] == data.WHEEL_HASH)
    versions = {doc["dat_version"] for doc in (pin, rules, reading, receipt["sources"])}
    yield "another_dat_version", len(versions) == 1
    yield "unreviewed_dat_version", (data.FORMATS.get(dat_strict.number(pin["dat_version"].encode()))
                                     == data.WHEEL_HASH)
    yield "another_input", (inputs.keys() == set(data.INPUTS) and reading["file_sha256"] == inputs[data.RULES]
                            and lines["file_sha256"] == inputs[data.LINES]
                            and digest(pin) == rules["input_sha256"] == receipt["sources"]["input_sha256"])
    yield "incomplete_reading", (reading.keys() == READING and {**reading, **dat_strict.usage(commands)} == reading
                                 and all(type(reading[k]) is int and reading[k] > 0
                                         for k in ("file_bytes", "content_bytes"))
                                 and reading["rewritten_pointers"].keys() == set(dat_strict.POINTER_SLOTS))
    # The exception for the pinned file belongs to its own Build, so it admits nothing here.
    yield "not_admitted", (not dat_strict.usage(commands)["unknown_operations"] and not reading["unknown_operations"]
                           and {**reading, **data.admission(reading)} == reading)
    yield "lines_differ", not lines["problems"] and lines == receipt["lines"] and kept == rules["lines"]
    yield "census_differs", census["civs"] == sorted(int(k) for k in rules["civs"])
    yield "content_changed", receipt["binding"] == _binding(files, receipt)
    yield "audit_differs", digest(data.audit(rules, pin)) == digest(files["audit.json"])      # may raise, so it is last


def stored(files):
    """The same documents as they come back from disk."""
    return {name: json.loads(data.encode(doc)) for name, doc in files.items()}
