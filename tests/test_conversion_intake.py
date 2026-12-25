"""What a source folder has to prove before it is converted. Synthetic data only."""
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

from tests import intake_stub as stub
from tools import conversion_intake as intake
from tools import conversion_release as release
from tools import sim_data as data


def tree(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


class AdmissionTests(unittest.TestCase):
    def test_reading_conversion_and_behaviour_are_separate_answers(self):
        pin = data.load(data.PIN)
        same = pin["inventory"]["files"][data.RULES]
        for file, unknown, conversion, basis, build in (
                ("0" * 64, [], "admitted", "known_operations", None), ("0" * 64, [200], "refused", None, None),
                (same, [], "admitted", "known_operations", None), (same, [200], "admitted", "pinned_file", 188329),
                (same[:-1] + "x", [200], "refused", None, None)):
            with self.subTest(file=file[:4], unknown=unknown):
                found = data.admission(dict(file_sha256=file, unknown_operations=unknown))
                self.assertEqual(found["states"], dict(structure="complete", conversion=conversion,
                                                       behavior="not_assessed"))
                self.assertEqual((found["admission"]["basis"], found["admission"]["only_for_build"]), (basis, build))
                self.assertIs(found["admission"]["build_verified"], False)

    def test_the_candidate_report_states_its_comparison(self):
        rules, _ = stub.cache()
        pin = dict(build=stub.BUILD, dat_version=stub.VERSION, inventory=stub.inventory(rules))
        rules["input_sha256"] = intake.digest(pin)
        baseline = data.audit(rules, pin)
        same = data.candidate(rules, pin, baseline, stub.table(), 2000)
        self.assertEqual((same["baseline"]["matches"], same["baseline"]["differs"]), (True, []))
        self.assertIs(same["published"], False)
        self.assertEqual(same["unit_lines"]["hidden_by_filter"], ["35"])
        other = data.candidate(rules, pin, dict(baseline, tech_slots=0), stub.table(), 2000)
        self.assertEqual((other["baseline"]["matches"], other["baseline"]["differs"]), (False, ["tech_slots"]))
        self.assertEqual(other["audit"], same["audit"])
        self.assertEqual(data.differences({"a": None}, {}), ["a"])

    def test_the_report_command_separates_a_result_from_a_pass(self):
        rules, _ = stub.cache()
        pin = data.load(data.PIN)
        files, units = pin["inventory"], [None] * 2000
        with TemporaryDirectory() as tmp:
            (Path(tmp) / data.DAT).mkdir(parents=True)
            (Path(tmp) / data.LINES).write_bytes(stub.table())
            for baseline, code in ((data.load(data.BASELINE), None), (dict(data.load(data.BASELINE), civs=0), 3)):
                observed = data.load(data.BASELINE)
                with (patch.object(data, "inventory", lambda game: files),
                      patch.object(data, "audit", lambda *a: observed),
                      patch.object(data, "read_dat", lambda *a: Obj(civs=[Obj(units=units)])),
                      patch.object(data, "extract", lambda *a: rules), patch.object(data, "publish") as publish,
                      patch.object(data, "load", lambda path: baseline if path == data.BASELINE else pin),
                      contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO())):
                    try:
                        data.main(["extract", tmp, "--report-only"])
                        found = None
                    except SystemExit as end:
                        found = end.code
                report = json.loads(out.getvalue())
                self.assertEqual((found, report["baseline"]["matches"]), (code, code is None))
                publish.assert_not_called()


class SourceCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            cls.files, meta = release.load(stub.ingest(tmp), stub.BUILD, release.SOURCE)
        cls.meta = {k: v for k, v in meta.items() if k != "files"}
        cls.reference = stub.cache()[1]

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, files, build=stub.BUILD, **meta):
        """A folder with a correct manifest, so that only the receipt can reveal the change."""
        return release.install(release.home(build, self.root) / "source", files, dict(self.meta, build=build, **meta))

    def convert(self, build=stub.BUILD, **options):
        return release.compile_release(build, root=self.root, reference=self.reference, **options)

    def main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            try:
                release.main([*argv, "--build", str(stub.BUILD), "--root", str(self.root)])
                code = 0
            except SystemExit as end:
                code = end.code
        return code, json.loads(out.getvalue() or "null")


class BindingTests(SourceCase):
    def standing(self, change=None, seal=False, **meta):
        files = deepcopy(self.files)
        if change:
            change(files)
        if seal:            # an editor who also renews the digests still has to match the content
            files["intake.json"]["binding"] = intake._binding(files, files["intake.json"])
        return release.standing(stub.BUILD, files, dict(self.meta, **meta))

    def test_the_untouched_folder(self):
        self.assertEqual(self.standing(), ("strict", []))
        lines = self.files["intake.json"]["lines"]
        self.assertEqual((lines["source"]["shared"], lines["kept"]["shared"]), ({"35": ["-291", "33"]}, {}))
        self.assertEqual(self.files["rules.json"]["lines"], {"-291": [1258, 35, 422], "1": [4, 24, 492]})

    def test_any_edited_document(self):
        edits = {"pin.json": lambda d: d.update(build_source="elsewhere"),
                 "rules.json": lambda d: d["units"]["74"].update(hp=1), "audit.json": lambda d: d.update(note=1),
                 "census.json": lambda d: d.update(note=1), "unitlines.json": lambda d: d.update(note=1),
                 "intake.json": lambda d: d.update(note=1)}
        for name, edit in edits.items():
            with self.subTest(name):
                status, reasons = self.standing(lambda f: edit(f[name]))
                self.assertEqual(status, "invalid")
                self.assertIn("content_changed", reasons)

    def test_renewed_digests_do_not_help(self):
        def lines(f, rows):
            f["unitlines.json"]["text"] = stub.table(rows).decode()
        digest = "f" * 64
        for reason, change in (
                ("another_build", lambda f: f["census.json"].update(build=5)),
                ("another_build", lambda f: f["intake.json"].update(build=5)),
                ("another_parser", lambda f: f["pin.json"]["parser"].update(sha256=digest)),
                ("another_parser", lambda f: f["pin.json"]["parser"].update(wheel="other.whl")),
                ("another_parser", lambda f: f["intake.json"]["dat"].update(parser_sha256=digest)),
                ("another_dat_version", lambda f: f["intake.json"]["dat"].update(dat_version="VER 9.0")),
                ("unreviewed_dat_version", lambda f: f["pin.json"].update(dat_version="VER 9.0")),
                ("another_input", lambda f: f["pin.json"]["inventory"]["files"].update({data.RULES: digest})),
                ("another_input", lambda f: f["pin.json"]["inventory"]["files"].pop(data.LABELS.format("en"))),
                ("another_input", lambda f: f["intake.json"]["dat"].update(file_sha256=digest)),
                ("another_input", lambda f: f["intake.json"]["sources"].update(input_sha256=digest)),
                ("another_input", lambda f: f["rules.json"].update(input_sha256=digest)),
                ("another_input", lambda f: lines(f, [*stub.SHARED, (9, [2])])),
                ("lines_differ", lambda f: lines(f, [stub.SHARED[0], stub.SHARED[2]])),
                ("lines_differ", lambda f: f["intake.json"]["lines"]["source"].update(shared={})),
                ("lines_differ", lambda f: f["rules.json"]["lines"].update({"33": [35]})),
                ("incomplete_reading", lambda f: f["intake.json"]["dat"].pop("content_bytes")),
                ("incomplete_reading", lambda f: f["intake.json"]["dat"]["operations"].update({"4": 1})),
                ("incomplete_reading", lambda f: f["rules.json"]["effects"]["5385"].append([4, 1, -1, 0, 1])),
                ("not_admitted", lambda f: f["rules.json"]["effects"]["5385"].append([200, 1, -1, 0, 1])),
                ("not_admitted", lambda f: f["intake.json"]["dat"].update(unknown_operations=[200])),
                ("not_admitted", lambda f: f["intake.json"]["dat"]["states"].update(behavior="verified")),
                ("audit_differs", lambda f: f["rules.json"]["units"]["74"].update(hp=1)),
                ("census_differs", lambda f: f["census.json"]["civs"].pop()),
                ("missing_audit.json", lambda f: f.pop("audit.json")),
                ("missing_unitlines.json", lambda f: f.pop("unitlines.json")),
                ("unreadable", lambda f: f["intake.json"].pop("lines")),
                ("unreadable", lambda f: f["rules.json"]["units"]["74"].update(hp=-1))):
            with self.subTest(reason):
                status, reasons = self.standing(change, seal="missing" not in reason)
                self.assertEqual(status, "invalid")
                self.assertIn(reason, " ".join(reasons))

    def test_an_older_folder_and_a_removed_receipt_are_told_apart(self):
        def remove(f):
            del f["intake.json"]
        self.assertEqual(self.standing(remove), ("invalid", ["receipt_missing"]))              # the manifest claims one
        self.assertEqual(self.standing(remove, intake=None), ("legacy", ["receipt_missing"]))

        def older(f):
            f["intake.json"] = dict(f["intake.json"]["dat"], units_in_several_lines={})
        self.assertEqual(self.standing(older, intake=None), ("legacy", ["receipt_without_binding"]))

    def test_nothing_passes_as_the_pinned_build(self):
        self.assertEqual(self.standing(pinned=True), ("invalid", ["not_the_pinned_source"]))
        pin, baseline = release.binding(188329)
        self.assertEqual(self.standing(lambda f: f["pin.json"].update(inventory=pin["inventory"]))[0], "invalid")
        self.assertIn("inputs_of_a_pinned_build",
                      self.standing(lambda f: f["pin.json"].update(inventory=pin["inventory"]))[1])
        files = dict(self.files, **{"pin.json": pin})
        for pinned in (True, False):
            status, reasons = release.standing(188329, files, dict(pinned=pinned))
            self.assertEqual(status, "invalid")
            self.assertRegex(reasons[0], "not_the_pinned_rules: wrong" if pinned else "not_the_pinned_source")
        with patch.object(data, "audit", lambda *a: baseline):          # stands in for the real 188329 rules
            self.assertEqual(release.standing(188329, files, dict(pinned=True)), ("pinned", []))


class ConversionTests(SourceCase):
    def test_a_bound_source_converts_and_still_trains_nothing(self):
        self.write(self.files)
        files, meta = release.load(self.convert(), stub.BUILD, release.CONVERTED)
        self.assertEqual((len(files), set(meta["stages"].values())), (8, {"ok"}))
        self.assertEqual((meta["training_eligible"], meta["calibrated"]), (False, False))
        self.assertEqual((meta["intake"]["status"], meta["intake"]["admitted"]), ("strict", True))
        source = release.home(stub.BUILD, self.root) / "source" / release.MANIFEST
        self.assertEqual(meta["intake"]["source_manifest_sha256"], sha256(source.read_bytes()).hexdigest())
        code, report = self.main("status")
        self.assertEqual((code, report["status"], report["admitted"]), (0, "strict", True))
        self.assertEqual((report["build_verified"], report["behavior"], report["training_eligible"]),
                         (False, "not_assessed", False))

    def test_an_older_source_only_converts_as_a_marked_diagnosis(self):
        old = {k: self.files[k] for k in ("pin.json", "rules.json", "audit.json", "census.json")}
        self.write(old, intake=None)
        before = tree(self.root)
        self.assertRaisesRegex(ValueError, "is legacy, not admitted: .*receipt_missing.*--diagnostic", self.convert)
        self.assertEqual(self.main("convert"), (2, None))
        self.assertEqual(tree(self.root), before)
        code, report = self.main("convert", "--diagnostic")
        self.assertEqual((code, report["schema"], len(report["files"])), (0, release.DIAGNOSTIC, 8))
        self.assertEqual((report["intake"]["status"], report["intake"]["admitted"], report["training_eligible"],
                          report["calibrated"]), ("legacy", False, False, False))
        after = tree(self.root)
        self.assertEqual({k: v for k, v in after.items() if k in before}, before)              # not one byte changed
        self.assertFalse((release.home(stub.BUILD, self.root) / "converted").exists())
        self.assertRaisesRegex(ValueError, "is not a ab.release.converted.v1", release.load,
                               release.home(stub.BUILD, self.root) / "diagnostic", stub.BUILD, release.CONVERTED)
        code, report = self.main("status")
        self.assertEqual((code, report["status"], report["reasons"]), (data.NOT_PASSED, "legacy", ["receipt_missing"]))
        # The diagnosis holds the same eight documents as a conversion of the same rules.
        found = release.load(release.home(stub.BUILD, self.root) / "diagnostic", stub.BUILD, release.DIAGNOSTIC)[0]
        plain, _ = release.convert(old["rules.json"], self.reference, old["census.json"])
        self.assertEqual(found, intake.stored(plain))

    def test_a_forged_source_is_refused(self):
        files = deepcopy(self.files)
        files["rules.json"]["units"]["74"]["hp"] += 1
        self.write(files)
        self.assertRaisesRegex(ValueError, "is invalid, not admitted: .*content_changed", self.convert)
        self.assertEqual(self.main("status")[0], data.NOT_PASSED)
        # The folder of one Build under the number of another one.
        self.write(self.files, build=stub.BUILD + 1)
        self.assertRaisesRegex(ValueError, "mixed builds", self.convert, stub.BUILD + 1)

    def test_a_conversion_belongs_to_one_source_folder(self):
        self.write(self.files)
        folder = self.convert()
        self.assertEqual(release.converted(stub.BUILD, root=self.root)[3]["status"], "strict")
        files, meta = release.load(folder, stub.BUILD, release.CONVERTED)
        raw = (folder / release.MANIFEST).read_bytes()
        for change in (dict(intake=None), dict(intake=dict(meta["intake"], source_manifest_sha256="0" * 64))):
            altered = {k: v for k, v in {**meta, **change}.items() if v is not None}
            (folder / release.MANIFEST).write_bytes(data.encode(altered))
            self.assertRaisesRegex(ValueError, "not bound to its source", release.converted, stub.BUILD, root=self.root)
        (folder / release.MANIFEST).write_bytes(raw)
        release.converted(stub.BUILD, root=self.root)

    def test_the_pinned_conversion_keeps_its_published_manifest(self):
        pin, baseline = release.binding(188329)
        files = {**{k: v for k, v in self.files.items() if k not in ("intake.json", "unitlines.json")}, "pin.json": pin}
        files = dict(files, **{k: dict(files[k], build=188329) for k in ("rules.json", "census.json")})
        self.write(files, 188329, pinned=True, intake=None)
        with patch.object(data, "audit", lambda *a: baseline):
            _, meta = release.load(self.convert(188329), 188329, release.CONVERTED)
        self.assertEqual(meta.keys(), {"schema", "build", "calibrated", "training_eligible", "source_sha256", "stages",
                                       "files"})


if __name__ == "__main__":
    unittest.main()
