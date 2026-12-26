"""Reviewed operations and attributes for each Build. Every number here is synthetic.

Attributes from 9000 on are invented, so that no list in this file looks like a real one.
"""
import contextlib
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from tests import dat_stub as stub
from tools import dat_strict
from tools import effect_pairs as pairs
from tools import sim_data as data

OLD, NEW, PIN = 900001, 900002, 188329
# (operation, field c) of every command. Field c of 1, 3 and 101 is not an attribute.
COMMANDS = [(4, 9001)] * 3 + [(5, 9002)] * 2 + [(0, 9001), (3, -1), (101, 2), (101, 0), (1, 9009)]
SECRET = "C:/Users/private-name/AoE2DE"


def reading(commands=COMMANDS, raw=b"synthetic", **changes):
    return dict(dict(schema=dat_strict.SCHEMA, dat_version="VER 8.9", parser_sha256=data.WHEEL_HASH,
                     file_sha256=sha256(raw).hexdigest(), file_bytes=len(raw), content_bytes=560,
                     rewritten_pointers={k: 0 for k in dat_strict.POINTER_SLOTS}, **dat_strict.usage(commands)),
                **changes)


def reviewed(*surveys, basis="synthetic review"):
    """A registry as a maintainer would commit it."""
    return dict(schema=pairs.REVIEWS, builds={str(s["build"]): dict(
        source=deepcopy(s["source"]), commands=[dict(row, basis=basis) for row in s["commands"]]) for s in surveys})


def resealed(doc, **changes):
    """What an editor can do without any secret."""
    return pairs.sealed({k: v for k, v in dict(doc, **changes).items() if k != "sha256"})


def rows(entries):
    return [(e["operation"], e["attribute"]) for e in entries]


class Case(unittest.TestCase):
    def setUp(self):
        self.old = pairs.survey(OLD, reading())
        self.reviews = reviewed(self.old)

    def refuse(self, code, call, *args):
        with self.assertRaises(pairs.ReviewError) as caught:
            call(*args)
        self.assertEqual(str(caught.exception), code)


class SurveyTests(Case):
    def test_only_attribute_operations_have_attributes(self):
        self.assertEqual([(e["operation"], e["attribute"], e["kind"], e["count"]) for e in self.old["commands"]],
                         [(0, 9001, "attribute", 1), (1, None, "plain", 1), (3, None, "plain", 1),
                          (4, 9001, "attribute", 3), (5, 9002, "attribute", 2), (101, None, "plain", 2)])
        self.assertEqual(self.old["status"], "pending_review")
        self.assertEqual({e["basis"] for e in self.old["commands"]}, {None})
        self.assertNotIn("9009", json.dumps(self.old))
        odd = pairs.survey(OLD, reading([(200, 9001), (4, 0), (4, -1)]))["commands"]
        self.assertEqual([(e["operation"], e["attribute"], e["kind"]) for e in odd],
                         [(4, -1, "attribute"), (4, 0, "attribute"), (200, None, "unknown")])

    def test_missing_extended_and_inconsistent_readings(self):
        for name in reading():
            with self.subTest(missing=name):
                short = reading()
                del short[name]
                self.refuse("incomplete_or_extended_reading", pairs.survey, OLD, short)
        whole = reading()
        for code, changes in (
                ("incomplete_or_extended_reading", data.admission(whole)),            # brings its own admission
                ("incomplete_or_extended_reading", dict(reviewed=True)),
                ("another_reading_format", dict(schema="ab.dat.intake.v0")),
                ("another_parser", dict(parser_sha256="0" * 64)),
                ("unreviewed_dat_version", dict(dat_version="VER 9.0")),
                ("unreviewed_dat_version", dict(dat_version=8.9)),
                ("malformed_source", dict(file_sha256="0" * 63)), ("malformed_source", dict(file_bytes=True)),
                ("malformed_source", dict(content_bytes=7)), ("malformed_reading", dict(attributes=None)),
                ("attributes_do_not_add_up", dict(attributes={})),
                ("attributes_do_not_add_up", dict(attributes={**whole["attributes"], "4:9001": 2})),
                ("attributes_do_not_add_up", dict(attributes={**whole["attributes"], "3:9001": 1})),
                ("malformed_reading", dict(attributes={**whole["attributes"], "4:09001": 1})),
                ("malformed_reading", dict(operations={**whole["operations"], "4": 3.0})),
                ("malformed_reading", dict(operations={**whole["operations"], 6: 1})),
                ("unknown_operations_differ", dict(unknown_operations=[200])),
                ("unknown_operations_differ", dict(operations={**whole["operations"], "200": 1}))):
            with self.subTest(changes=changes):
                self.refuse(code, pairs.survey, OLD, reading(**changes))
        for build in (0, -1, True, "900001", None):
            self.refuse("malformed_build", pairs.survey, build, whole)

    def test_stored_surveys(self):
        self.assertEqual(pairs.checked_survey(json.loads(pairs.show(self.old))), self.old)
        approved = [dict(row, basis="approved") for row in self.old["commands"]]
        plain = deepcopy(self.old["commands"])
        plain[1]["attribute"] = 9009                      # a plain operation with an attribute
        hidden = deepcopy(self.old["commands"])
        hidden[0].update(kind="plain", attribute=None)    # an attribute operation without one
        lost = deepcopy(self.old["commands"])
        del lost[0]["attribute"]
        for code, doc in (
                ("self_declared_review", resealed(self.old, status="reviewed")),
                ("self_declared_review", resealed(self.old, commands=approved)),
                ("malformed_survey", resealed(self.old, admitted=True)),
                ("malformed_source", resealed(self.old, source=dict(self.old["source"], path=SECRET))),
                ("wrong_attribute", resealed(self.old, commands=plain)),
                ("wrong_command_kind", resealed(self.old, commands=hidden)),
                ("malformed_command", resealed(self.old, commands=lost)),
                ("commands_not_sorted_or_repeated", resealed(self.old, commands=self.old["commands"] * 2)),
                ("commands_not_sorted_or_repeated", resealed(self.old, commands=self.old["commands"][::-1])),
                ("survey_changed", dict(self.old, build=NEW))):
            with self.subTest(code=code):
                self.refuse(code, pairs.checked_survey, doc)


class JudgeTests(Case):
    def judge(self, build, commands=COMMANDS, raw=b"synthetic", reviews=None):
        return pairs.judge(pairs.survey(build, reading(commands, raw)), reviews or self.reviews)

    def test_the_reviewed_dat_matches_and_is_still_not_certified(self):
        found = self.judge(OLD)
        self.assertEqual((found["verdict"], found["reasons"], found["not_reviewed"]), ("matches_review", [], []))
        self.assertEqual(found["differences"], dict(added=[], removed=[], changed=[]))
        for name in ("build_verified", "certified", "training_eligible", "calibrated"):
            self.assertIs(found[name], False)
        self.assertEqual(found["production"], "not_connected")

    def test_a_known_operation_does_not_hide_a_new_attribute(self):
        commands = [*COMMANDS, (4, 9003)]
        found = reading(commands, b"new")
        self.assertEqual(data.admission(found)["admission"]["refusals"], [])       # the gap this report covers
        result = self.judge(OLD, commands, b"new")
        self.assertEqual(rows(result["differences"]["added"]), [(4, 9003)])
        self.assertEqual(rows(result["not_reviewed"]), [(4, 9003)])
        self.assertEqual(result["reasons"], ["another_source", "commands_differ", "commands_not_reviewed"])

    def test_exchanged_operations_with_equal_totals(self):
        """Each operation and each attribute keeps its own total. Only the pairs differ."""
        before = [(4, 9001), (4, 9002), (5, 9001), (5, 9002), (4, 9001), (5, 9002)]
        after = [(4, 9002), (4, 9002), (5, 9001), (5, 9001), (4, 9001), (5, 9002)]
        self.assertEqual(dat_strict.usage(before)["operations"], dat_strict.usage(after)["operations"])
        reviews = reviewed(pairs.survey(OLD, reading(before)))
        result = self.judge(OLD, after, reviews=reviews)
        self.assertEqual(result["reasons"], ["commands_differ"])
        self.assertEqual([(e["operation"], e["attribute"], e["before"], e["after"])
                          for e in result["differences"]["changed"]],
                         [(4, 9001, 2, 1), (4, 9002, 1, 2), (5, 9001, 1, 2), (5, 9002, 2, 1)])
        moved = self.judge(OLD, [(5 if op == 4 else op, c) for op, c in COMMANDS])
        self.assertEqual((rows(moved["differences"]["added"]), rows(moved["differences"]["removed"])),
                         ([(5, 9001)], [(4, 9001)]))
        plain = self.judge(OLD, [(3 if op == 0 else op, c) for op, c in COMMANDS])
        self.assertEqual((rows(plain["differences"]["removed"]), rows(plain["differences"]["changed"])),
                         ([(0, 9001)], [(3, None)]))

    def test_removed_and_recounted_commands(self):
        result = self.judge(OLD, COMMANDS[1:-1])
        self.assertEqual(rows(result["differences"]["removed"]), [(1, None)])
        self.assertEqual(result["differences"]["changed"],
                         [dict(operation=4, attribute=9001, kind="attribute", before=3, after=2)])
        self.assertEqual((result["verdict"], result["reasons"]), ("refused", ["commands_differ"]))

    def test_a_new_build_needs_its_own_review(self):
        same = self.judge(NEW)                            # the very DAT that another Build had reviewed
        self.assertEqual(same["reasons"],
                         ["build_not_reviewed", "dat_belongs_to_another_build", "commands_not_reviewed"])
        self.assertEqual((same["differences"], same["review_sha256"]), (None, None))
        self.assertEqual(len(same["not_reviewed"]), len(self.old["commands"]))
        other = self.judge(NEW, raw=b"new")
        self.assertEqual(other["reasons"], ["build_not_reviewed", "commands_not_reviewed"])
        both = reviewed(self.old, pairs.survey(NEW, reading()))        # one DAT in two Builds, each reviewed
        self.assertEqual(self.judge(NEW, reviews=both)["reasons"], [])

    def test_another_source_with_equal_commands(self):
        self.assertEqual(self.judge(OLD, raw=b"other")["reasons"], ["another_source"])
        changed = pairs.survey(OLD, reading(content_bytes=561))
        self.assertEqual(pairs.judge(changed, self.reviews)["reasons"], ["another_source"])

    def test_one_open_entry_refuses_the_whole_dat(self):
        reviews = deepcopy(self.reviews)
        reviews["builds"][str(OLD)]["commands"][3]["basis"] = None
        result = self.judge(OLD, reviews=reviews)
        self.assertEqual((result["reasons"], rows(result["not_reviewed"])), (["commands_not_reviewed"], [(4, 9001)]))

    def test_unknown_operations(self):
        result = self.judge(OLD, [*COMMANDS, (200, 9001)])
        self.assertIn("unknown_operations", result["reasons"])
        self.assertEqual(result["not_reviewed"], [dict(operation=200, attribute=None, kind="unknown", count=1)])
        listed = reviewed(pairs.survey(OLD, reading([(200, 9001)])))
        self.refuse("registry_names_unknown_operation", pairs.checked_registry, listed)

    def test_the_pinned_file_gets_no_exception(self):
        file = data.load(data.PIN)["inventory"]["files"][data.RULES]
        pinned = pairs.survey(PIN, reading([(200, 0)], file_sha256=file))
        self.assertEqual(pairs.judge(pinned, self.reviews)["reasons"],
                         ["build_not_reviewed", "unknown_operations", "commands_not_reviewed"])
        moved = pairs.survey(NEW, reading(file_sha256=file))
        self.assertIn("dat_belongs_to_another_build", pairs.judge(moved, self.reviews)["reasons"])
        self.assertIn("not_the_pinned_file", self.judge(PIN)["reasons"])
        self.refuse("registry_contradicts_the_pinned_file", pairs.checked_registry,
                    reviewed(pairs.survey(PIN, reading())))

    def test_a_survey_cannot_approve_itself(self):
        approved = resealed(self.old, commands=[dict(row, basis="approved") for row in self.old["commands"]])
        self.refuse("self_declared_review", pairs.judge, approved, self.reviews)

    def test_comparison_of_two_surveys_admits_nothing(self):
        new = pairs.survey(NEW, reading([*COMMANDS[1:], (0, 9003)], b"new"))
        found = pairs.compare(self.old, new)
        self.assertEqual((rows(found["added"]), found["removed"], rows(found["changed"])),
                         ([(0, 9003)], [], [(4, 9001)]))
        self.assertEqual((found["use"], found["old"]["build"], found["new"]["build"]), ("information_only", OLD, NEW))
        self.assertFalse(found.keys() & {"verdict", "admitted"})


class RegistryTests(Case):
    def test_the_published_registry_has_no_review(self):
        """Nobody has given this repository a real list. Whoever adds one has to change this test as well."""
        self.assertEqual(pairs.registry(), dict(schema=pairs.REVIEWS, builds={}))
        self.assertEqual(pairs.REGISTRY, data.ROOT / "experiments" / "sim-data" / "effect-pairs.json")

    def test_damaged_registries(self):
        row = self.reviews["builds"][str(OLD)]
        for code, doc in (
                ("malformed_registry", {}), ("malformed_registry", dict(self.reviews, default="admit")),
                ("malformed_registry", dict(self.reviews, builds={"0900001": row})),
                ("malformed_registry", dict(self.reviews, builds={"*": row})),
                ("malformed_registry", dict(self.reviews, builds={str(OLD): dict(row, admitted=True)})),
                ("another_parser", dict(self.reviews, builds={str(OLD): dict(row, source=dict(
                    row["source"], parser=dict(wheel=data.WHEEL, sha256="0" * 64)))})),
                ("empty_basis", dict(self.reviews, builds={str(OLD): dict(row, commands=[dict(
                    row["commands"][0], basis=" ")])}))):
            with self.subTest(doc=doc):
                self.refuse(code, pairs.checked_registry, doc)

    def test_strict_json(self):
        for code, raw in (("repeated_key", b'{"schema":1,"schema":1}'), ("not_json", b'{"a":NaN}'),
                          ("not_json", b'{"a":1e999}'), ("not_json", b'{"a":"\\ud800"}'), ("not_json", b"\xff"),
                          ("not_json", b"[" * 200000), ("document_too_large", b" " * (pairs.MAX_DOCUMENT + 1))):
            with self.subTest(raw=raw[:20]):
                self.refuse(code, pairs.parse, raw)


class CommandTests(Case):
    """The command line with a replaced decoder, registry and output folder."""

    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dat, self.wheel, self.registry = (self.root / n for n in ("private-name.dat", "wheel", "registry.json"))
        self.dat.write_bytes(b"synthetic")
        self.wheel.write_bytes(b"")
        self.registry.write_bytes(data.encode(dict(schema=pairs.REVIEWS, builds={})))
        self.found = reading()
        for name, value in (("REGISTRY", self.registry), ("OUTPUT", self.root / "out")):
            self.enterContext(patch.object(pairs, name, value))
        self.enterContext(patch.object(data, "decode_dat", lambda *a: (Obj(), self.found)))

    def call(self, action, *args, build=OLD):
        read = () if action == "diff" else (self.dat, "--build", build, "--wheel", self.wheel)
        out, err, code = io.StringIO(), io.StringIO(), 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                pairs.main([str(v) for v in (action, *args, *read)])
            except SystemExit as exc:
                code = exc.code
        self.assertNotIn("private-name", out.getvalue() + err.getvalue())
        self.assertNotIn(str(self.root), out.getvalue() + err.getvalue())
        return code, json.loads(out.getvalue() or "null"), err.getvalue()

    def stored(self, kind):
        found, = (self.root / "out").glob(f"{kind}-*.json")
        return found

    def test_first_survey_review_and_check(self):
        code, survey, _ = self.call("survey")
        self.assertEqual((code, survey), (0, self.old))
        self.assertEqual(json.loads(self.stored("survey").read_bytes()), survey)
        self.assertEqual(self.call("survey")[0], 0)                      # identical, so nothing is replaced
        code, refused, _ = self.call("check")
        self.assertEqual((code, refused["reasons"]), (data.NOT_PASSED, ["build_not_reviewed", "commands_not_reviewed"]))
        self.registry.write_bytes(data.encode(self.reviews))
        self.assertEqual(self.call("check")[:2], (0, pairs.judge(self.old, self.reviews)))
        self.assertEqual(self.call("check", build=NEW)[0], data.NOT_PASSED)

    def test_no_option_names_another_registry(self):
        self.assertEqual(self.call("check", "--registry", self.root / "mine.json")[0], 2)

    def test_a_receipt_is_bound_to_the_dat_the_build_and_the_registry(self):
        self.registry.write_bytes(data.encode(self.reviews))
        self.call("check")
        path = self.stored("check")
        self.assertEqual(self.call("verify", path)[:2],
                         (0, dict(receipt="matches", verdict="matches_review", reasons=[])))
        receipt = json.loads(path.read_bytes())
        forged = self.root / "forged.json"
        for changes in (dict(certified=True), dict(survey_sha256="0" * 64), dict(build=NEW), dict(note=SECRET),
                        dict(certified=0), dict(source=dict(receipt["source"], file_sha256="0" * 64))):
            with self.subTest(changes=changes):
                forged.write_bytes(data.encode(resealed(receipt, **changes)))
                code, result, _ = self.call("verify", forged)
                self.assertEqual((code, result["receipt"]), (data.NOT_PASSED, "differs"))
        self.assertEqual(self.call("verify", path, build=NEW)[1]["receipt"], "differs")
        self.found = reading(raw=b"other")
        self.assertEqual(self.call("verify", path)[1]["receipt"], "differs")
        self.found = reading()
        self.registry.write_bytes(data.encode(reviewed(self.old, basis="another review")))
        self.assertEqual(self.call("verify", path)[:2],
                         (data.NOT_PASSED, dict(receipt="differs", verdict="matches_review", reasons=[])))

    def test_a_true_receipt_of_a_refusal_stays_a_refusal(self):
        self.call("check")
        code, result, _ = self.call("verify", self.stored("check"))
        self.assertEqual((code, result["receipt"], result["verdict"]), (data.NOT_PASSED, "matches", "refused"))

    def test_a_receipt_that_states_its_own_success(self):
        receipt = pairs.judge(self.old, self.reviews)                    # made with a registry of its own
        path = self.root / "mine.json"
        path.write_bytes(data.encode(receipt))
        code, result, _ = self.call("verify", path)
        self.assertEqual((code, result["receipt"], result["verdict"]), (data.NOT_PASSED, "differs", "refused"))

    def test_diff(self):
        new = pairs.survey(NEW, reading([*COMMANDS, (4, 9003)], b"new"))
        paths = self.root / "a.json", self.root / "b.json"
        for path, doc in zip(paths, (self.old, new)):
            path.write_text(pairs.show(doc))
        code, found, _ = self.call("diff", *paths)
        self.assertEqual((code, rows(found["added"])), (data.NOT_PASSED, [(4, 9003)]))
        self.assertEqual(self.call("diff", paths[0], paths[0])[0], 0)
        paths[1].write_text(json.dumps(dict(new, note=SECRET)))
        self.assertEqual(self.call("diff", *paths), (2, None, "refused: malformed_survey\n"))

    def test_errors_do_not_repeat_the_input(self):
        def fail(*args):
            raise dat_strict.DatError(f"private-name {SECRET}")
        with patch.object(data, "decode_dat", fail):
            self.assertEqual(self.call("check"), (2, None, "refused: dat_or_parser_refused\n"))
        self.registry.write_text('{"private-name": 1}')
        self.assertEqual(self.call("check"), (2, None, "refused: malformed_registry\n"))
        self.registry.unlink()
        self.assertEqual(self.call("check"), (2, None, "refused: file_not_accessible\n"))
        self.assertEqual(self.call("verify", self.root / "private-name.json"), (2, None, "refused: document_missing\n"))
        self.wheel.unlink()
        self.assertEqual(self.call("survey"), (2, None, "refused: parser_missing\n"))
        self.dat.unlink()
        self.assertEqual(self.call("survey"), (2, None, "refused: dat_missing\n"))

    def test_a_stored_file_is_never_replaced(self):
        self.call("survey")
        path = self.stored("survey")
        path.write_bytes(b"notes of a reviewer")
        self.assertEqual(self.call("survey")[::2], (2, "refused: stored_file_differs\n"))
        self.assertEqual(path.read_bytes(), b"notes of a reviewer")


@unittest.skipUnless(stub.AVAILABLE, stub.REASON)
class ParserTests(Case):
    def test_from_real_bytes(self):
        """The unmodified parser reads synthetic files that differ in a single attribute."""
        lib, digest = stub.module(), stub.wheel_hash()
        dat = lib.DatFile.from_bytes(lib.ByteHandler(memoryview(stub.content())))
        dat.effects[0].effect_commands[0].c = 9003
        with (TemporaryDirectory() as tmp, patch.object(data, "WHEEL_HASH", digest),
              patch.object(data, "FORMATS", {(8, 9): digest})):
            path = Path(tmp) / "small.dat"
            path.write_bytes(stub.pack(stub.content()))
            old = pairs.survey(OLD, pairs.read(path, stub.wheel()))
            self.assertEqual([(*k, e["count"]) for k, e in zip(rows(old["commands"]), old["commands"])],
                             [(3, None, 1), (4, 0, 1)])
            reviews = reviewed(old)
            self.assertEqual(pairs.judge(old, reviews)["verdict"], "matches_review")
            path.write_bytes(stub.pack(dat.to_bytes()))
            data.read_dat(path, stub.wheel())                            # production still accepts it
            new = pairs.judge(pairs.survey(OLD, pairs.read(path, stub.wheel())), reviews)
            self.assertEqual((rows(new["differences"]["added"]), rows(new["differences"]["removed"])),
                             ([(4, 9003)], [(4, 0)]))
            self.assertEqual(new["verdict"], "refused")
            path.write_bytes(path.read_bytes()[:-9])
            self.refuse("dat_or_parser_refused", pairs.read, path, stub.wheel())


if __name__ == "__main__":
    unittest.main()
