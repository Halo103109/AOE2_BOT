"""Compare the effect operations and attributes of one DAT with the reviewed list of its own Build.

A known operation can carry an attribute that nobody has reviewed. The strict reader counts such
pairs but only refuses unknown operations. This offline report names them. It is not connected to
any conversion, it certifies nothing, and a survey that it writes is always pending.

Only experiments/sim-data/effect-pairs.json holds reviews. No option names another registry. A
digest shows which contents were compared. It is not a signature.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from tools import conversion_intake as intake
from tools import dat_strict
from tools import sim_data as data

REGISTRY = data.PIN.with_name("effect-pairs.json")
OUTPUT = data.WORK / "effect-pairs"
REVIEWS, SURVEY = "ab.effect.pairs.reviews.v1", "ab.effect.pairs.survey.v1"
RECEIPT, DIFF = "ab.effect.pairs.check.v1", "ab.effect.pairs.diff.v1"
MAX_DOCUMENT = 4 << 20                  # protects against hostile input, not a measured size
READING = {"schema", "dat_version", "parser_sha256", "file_sha256", "file_bytes", "content_bytes",
           "rewritten_pointers", "operations", "attributes", "unknown_operations"}
SOURCE = {"dat_version", "file_sha256", "file_bytes", "content_bytes", "parser"}
ENTRY = {"operation", "attribute", "kind", "count", "basis"}
# What a match does not say. The strict reader does not count these operands.
NOT_COVERED = ["operands_of_plain_operations", "targets", "values", "behavior"]


class ReviewError(ValueError):
    """A fixed code. It never repeats any part of the input, which may hold private text."""


def require(ok, code):
    if not ok:
        raise ReviewError(code)


def parser():
    return dict(wheel=data.WHEEL, sha256=data.WHEEL_HASH)


def whole(value, low, high=None):
    return type(value) is int and low <= value and (high is None or value <= high)


def shaped(doc, keys, code):
    require(type(doc) is dict and doc.keys() == set(keys), code)


def parse(raw):
    """One JSON document without repeated keys. Python would silently keep the last of them."""
    def pairs(items):
        require(len({k for k, _ in items}) == len(items), "repeated_key")
        return dict(items)
    require(len(raw) <= MAX_DOCUMENT, "document_too_large")
    try:
        doc = json.loads(raw, object_pairs_hook=pairs)
        data.encode(doc)                # also refuses infinite numbers and broken text
    except ReviewError:
        raise
    except (RecursionError, ValueError) as exc:
        raise ReviewError("not_json") from exc
    return doc


def sealed(doc):
    return dict(doc, sha256=intake.digest(doc))


# The commands of one DAT

def kind(operation):
    if operation in dat_strict.ATTRIBUTE_OPERATIONS:
        return "attribute"
    return "plain" if operation in dat_strict.OPERATIONS else "unknown"


def order(entry):
    """Operation and attribute. Only an attribute operation has the latter, see checked_entries."""
    return entry["operation"], entry["attribute"] or 0


def checked_entries(rows):
    require(type(rows) is list, "malformed_commands")
    for row in rows:
        shaped(row, ENTRY, "malformed_command")
        require(whole(row["operation"], -128, 255) and whole(row["count"], 1), "malformed_command")
        require(row["kind"] == kind(row["operation"]), "wrong_command_kind")
        # An unknown operation may well have an attribute. Nobody knows, so none is stated.
        require(whole(row["attribute"], -32768, 32767) if row["kind"] == "attribute" else row["attribute"] is None,
                "wrong_attribute")
        require(row["basis"] is None or type(row["basis"]) is str and row["basis"].strip(), "empty_basis")
    keys = [order(row) for row in rows]
    require(keys == sorted(set(keys)), "commands_not_sorted_or_repeated")
    return rows


def entries(reading):
    """One entry for each pair of an attribute operation, and one for each other operation."""
    operations, attributes = reading["operations"], reading["attributes"]
    require(type(operations) is dict and type(attributes) is dict, "malformed_reading")
    require(all(type(k) is str for k in (*operations, *attributes)), "malformed_reading")
    require(all(re.fullmatch(r"0|-?[1-9]\d{0,2}", k) and whole(n, 1) for k, n in operations.items())
            and all(re.fullmatch(r"(0|[1-9]\d{0,2}):(0|-?[1-9]\d{0,4})", k) and whole(n, 1)
                    for k, n in attributes.items()), "malformed_reading")
    counts = {int(k): n for k, n in operations.items()}
    pairs = {tuple(map(int, k.split(":"))): n for k, n in attributes.items()}
    totals = {}
    for (op, _), n in pairs.items():
        totals[op] = totals.get(op, 0) + n
    require(totals == {op: n for op, n in counts.items() if kind(op) == "attribute"}, "attributes_do_not_add_up")
    require(intake.same(reading["unknown_operations"], sorted(op for op in counts if kind(op) == "unknown")),
            "unknown_operations_differ")
    rows = [(op, c, n) for (op, c), n in pairs.items()]
    rows += [(op, None, n) for op, n in counts.items() if kind(op) != "attribute"]
    return checked_entries(sorted((dict(operation=op, attribute=c, kind=kind(op), count=n, basis=None)
                                   for op, c, n in rows), key=order))


def checked_source(source):
    shaped(source, SOURCE, "malformed_source")
    require(intake.same(source["parser"], parser()), "another_parser")
    version = source["dat_version"]
    try:
        known = type(version) is str and data.FORMATS.get(dat_strict.number(version.encode())) == data.WHEEL_HASH
    except dat_strict.DatError:
        known = False
    require(known, "unreviewed_dat_version")
    require(type(source["file_sha256"]) is str and re.fullmatch("[0-9a-f]{64}", source["file_sha256"])
            and whole(source["file_bytes"], 1, dat_strict.MAX_STREAM)
            and whole(source["content_bytes"], intake.VERSION_BYTES, dat_strict.MAX_CONTENT), "malformed_source")
    return source


def survey(build, reading):
    """What one DAT contains, for a person to review. ``reading`` is the receipt of dat_strict.read."""
    require(whole(build, 1), "malformed_build")
    # A reading that brings its own admission is refused here, together with incomplete ones.
    shaped(reading, READING, "incomplete_or_extended_reading")
    require(reading["schema"] == dat_strict.SCHEMA, "another_reading_format")
    require(reading["parser_sha256"] == data.WHEEL_HASH, "another_parser")
    source = {k: reading[k] for k in SOURCE - {"parser"}}
    return sealed(dict(schema=SURVEY, status="pending_review", build=build, build_source=intake.ENTERED,
                       source=checked_source(dict(source, parser=parser())), commands=entries(reading)))


def checked_survey(doc):
    """A stored survey, for comparison only. One that states a review of its own is refused."""
    shaped(doc, {"schema", "status", "build", "build_source", "source", "commands", "sha256"}, "malformed_survey")
    require(doc["schema"] == SURVEY and doc["build_source"] == intake.ENTERED, "another_survey_format")
    require(whole(doc["build"], 1), "malformed_build")
    checked_source(doc["source"])
    checked_entries(doc["commands"])
    require(doc["status"] == "pending_review" and all(row["basis"] is None for row in doc["commands"]),
            "self_declared_review")
    require(doc["sha256"] == intake.digest({k: v for k, v in doc.items() if k != "sha256"}), "survey_changed")
    return doc


# The reviewed lists

def pinned():
    pin = data.load(data.PIN)
    return pin["build"], pin["inventory"]["files"][data.RULES]


def checked_registry(doc):
    shaped(doc, {"schema", "builds"}, "malformed_registry")
    require(doc["schema"] == REVIEWS and type(doc["builds"]) is dict, "malformed_registry")
    build, file = pinned()
    for key, row in doc["builds"].items():
        require(re.fullmatch(r"[1-9]\d{0,17}", key), "malformed_registry")
        shaped(row, {"source", "commands"}, "malformed_registry")
        checked_source(row["source"])
        checked_entries(row["commands"])
        require(all(entry["kind"] != "unknown" for entry in row["commands"]), "registry_names_unknown_operation")
        require(key != str(build) or row["source"]["file_sha256"] == file, "registry_contradicts_the_pinned_file")
    return doc


def registry():
    return checked_registry(parse(REGISTRY.read_bytes()))


# Reports

def named(row, **more):
    return dict({k: row[k] for k in ("operation", "attribute", "kind")}, **more)


def differences(old, new):
    """Added and removed entries, and those that occur a different number of times."""
    a, b = ({order(row): row for row in rows} for rows in (old, new))
    return dict(added=[named(b[k], count=b[k]["count"]) for k in sorted(b.keys() - a.keys())],
                removed=[named(a[k], count=a[k]["count"]) for k in sorted(a.keys() - b.keys())],
                changed=[named(b[k], before=a[k]["count"], after=b[k]["count"]) for k in sorted(a.keys() & b.keys())
                         if a[k]["count"] != b[k]["count"]])


def judge(found, reviews):
    """Compare a survey with the review of exactly its Build. Other Builds never stand in for it."""
    checked_survey(found)
    checked_registry(reviews)
    build, source, commands = found["build"], found["source"], found["commands"]
    row = reviews["builds"].get(str(build))
    approved = {order(entry) for entry in row["commands"] if entry["basis"]} if row else set()
    # Without a review there is nothing to compare with, which is not the same as no difference.
    changes = differences(row["commands"], commands) if row else None
    open_ = [named(entry, count=entry["count"]) for entry in commands if order(entry) not in approved]
    pin, file = pinned()
    owners = {key for key, other in reviews["builds"].items()
              if other["source"]["file_sha256"] == source["file_sha256"]}
    owners |= {str(pin)} if source["file_sha256"] == file else set()
    reasons = [name for name, wrong in (
        ("build_not_reviewed", row is None),
        ("dat_belongs_to_another_build", owners and str(build) not in owners),
        ("not_the_pinned_file", build == pin and source["file_sha256"] != file),
        ("another_source", row and not intake.same(row["source"], source)),
        ("unknown_operations", any(entry["kind"] == "unknown" for entry in commands)),
        ("commands_differ", changes and any(changes.values())),
        ("commands_not_reviewed", open_)) if wrong]
    return sealed(dict(
        schema=RECEIPT, verdict="refused" if reasons else "matches_review", reasons=reasons, build=build,
        build_source=intake.ENTERED, build_verified=False, source=source, survey_sha256=found["sha256"],
        registry_sha256=intake.digest(reviews), review_sha256=intake.digest(row) if row else None,
        differences=changes, not_reviewed=open_, not_covered=NOT_COVERED,
        production="not_connected", certified=False, training_eligible=False, calibrated=False))


def compare(old, new):
    """Two surveys side by side. This helps a reviewer and never admits anything."""
    checked_survey(old)
    checked_survey(new)
    head = [dict(build=doc["build"], file_sha256=doc["source"]["file_sha256"], survey_sha256=doc["sha256"])
            for doc in (old, new)]
    return dict(schema=DIFF, use="information_only", old=head[0], new=head[1],
                **differences(old["commands"], new["commands"]))


# Command line

class Cli(argparse.ArgumentParser):
    def error(self, message):           # the usual message repeats arguments, and with them local paths
        self.print_usage(sys.stderr)
        self.exit(2, "refused: wrong_arguments\n")


def read(path, wheel):
    """The strict reading of a DAT. Its detailed errors stay with ``tools.sim_data dat``."""
    require(path.is_file(), "dat_missing")
    require(wheel.is_file(), "parser_missing")
    try:
        return data.decode_dat(path, wheel)[1]
    except (ImportError, ValueError) as exc:
        raise ReviewError("dat_or_parser_refused") from exc


def document(path):
    require(path.is_file(), "document_missing")
    with path.open("rb") as stream:
        return parse(stream.read(MAX_DOCUMENT + 1))


def show(doc):
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def save(name, doc):
    """Write once below the ignored build folder. The name holds a digest, so a rerun is identical."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path, raw = OUTPUT / name, show(doc).encode()
    try:
        with path.open("xb") as stream:
            stream.write(raw)
    except FileExistsError:
        require(path.read_bytes() == raw, "stored_file_differs")
    print(f"stored as build/sim-data/effect-pairs/{name}", file=sys.stderr)


def run(args):
    if args.action == "diff":
        result = compare(document(args.old), document(args.new))
        print(show(result), end="")
        return any(result[k] for k in ("added", "removed", "changed"))
    stated = document(args.receipt) if args.action == "verify" else None
    found = survey(args.build, read(args.dat, args.wheel))
    if args.action == "survey":
        save(f"survey-{args.build}-{found['sha256'][:12]}.json", found)
        print(show(found), end="")
        return False
    receipt = judge(found, registry())
    if args.action == "verify":
        equal = intake.same(stated, receipt)
        print(show(dict(receipt="matches" if equal else "differs", verdict=receipt["verdict"],
                        reasons=receipt["reasons"])), end="")
        return not equal or bool(receipt["reasons"])
    save(f"check-{args.build}-{receipt['sha256'][:12]}.json", receipt)
    print(show(receipt), end="")
    return bool(receipt["reasons"])


def main(argv=None):
    cli = Cli(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="action", required=True)
    rows = {"survey": "list the operations and attributes of a DAT, pending review",
            "check": "compare a DAT with the reviewed list of its Build",
            "verify": "read the DAT again and compare with a stored check"}
    for name, text in rows.items():
        action = sub.add_parser(name, help=text)
        if name == "verify":
            action.add_argument("receipt", type=Path)
        action.add_argument("dat", type=Path)
        action.add_argument("--build", type=int, required=True, help="the Build on the title screen")
        action.add_argument("--wheel", type=Path, default=data.WORK / "wheels" / data.WHEEL)
    action = sub.add_parser("diff", help="compare two stored surveys, for information only")
    action.add_argument("old", type=Path)
    action.add_argument("new", type=Path)
    args = cli.parse_args(argv)
    try:
        failed = run(args)
    except ReviewError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        sys.exit(2)
    except OSError:                     # its own text would show a local path
        print("refused: file_not_accessible", file=sys.stderr)
        sys.exit(2)
    if failed:
        sys.exit(data.NOT_PASSED)


if __name__ == "__main__":
    main()
