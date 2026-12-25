"""What a source folder has to prove before it is converted. Synthetic data only."""
import contextlib
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from tests import intake_stub as stub
from tools import conversion_coverage as coverage
from tools import conversion_intake as intake
from tools import conversion_release as release
from tools import dat_strict
from tools import sim_data as data


def tree(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


def renew(files):
    """What an editor can do without any secret: compute the digests of the receipt again."""
    files["intake.json"]["binding"] = intake._binding(files, files["intake.json"])


def unequal(files):
    """Civilization 1 ends before the last object, which only the others have. Its census stays truthful."""
    census = files["census.json"]
    last = max(census["objects"], key=int)
    census["scope"]["slots"]["1"] = int(last)
    row = census["objects"][last]
    row["civs"].remove(1)
    for key in ("start_civs", "sites", "gaia_sites"):
        row[key] = []
    row.update(civ_sites={}, variants={})


def beyond_gaia(**fields):
    """Civilization 1 has one slot more than all others, Gaia included. Only it has the object there."""
    def change(f):
        census = f["census.json"]
        uid, scope = max(map(int, census["objects"])) + 1, census["scope"]
        census["objects"][str(uid)] = dict(deepcopy(census["objects"]["4007"]), id=uid, civs=[1], **fields)
        scope["slots"]["1"] = uid + 1
        scope["populated"] += 1
    return change


# What only Gaia can have written into a row.
GAIA = (dict(gaia_sites=[12]), dict(variants={"hp": [[10, [1]], [11, [0]]]}),
        dict(variants={"hp": [[10, [1]], [11, [0]]], "los": [[4, [0, 1]]]}, gaia_sites=[12]))


def of_reading(**fields):
    return lambda f: f["intake.json"]["dat"].update(fields)


def pointers(**fields):
    return lambda f: f["intake.json"]["dat"]["rewritten_pointers"].update(fields)


def of_object(uid, **fields):
    return lambda f: f["census.json"]["objects"][uid].update(fields)


def of_scope(**fields):
    return lambda f: f["census.json"]["scope"].update(fields)


# Local edits of a real ingest output that the fixed meaning of a field already refutes.
CONTRADICTIONS = (
    ("another_receipt_format", of_reading(schema="ab.unrecognized")),
    ("another_receipt_format", lambda f: f["intake.json"].update(verified=True)),
    ("another_receipt_format", lambda f: f["intake.json"]["sources"].update(official=True)),
    ("impossible_size", of_reading(file_bytes=dat_strict.MAX_STREAM + 1)),
    ("impossible_size", of_reading(content_bytes=dat_strict.MAX_CONTENT + 1)),
    ("impossible_size", of_reading(content_bytes=7)), ("impossible_size", of_reading(file_bytes=True)),
    ("impossible_size", of_reading(file_bytes=9.0)), ("impossible_size", of_reading(file_bytes=0)),
    ("impossible_pointer_count", pointers(Unit=-1)), ("impossible_pointer_count", pointers(Graphic="not-a-count")),
    ("impossible_pointer_count", pointers(Unit=False)), ("impossible_pointer_count", pointers(Unit=13)),
    ("impossible_pointer_count", pointers(Unit=7, Graphic=6)),           # 13 pointers do not fit into 56 bytes
    ("incomplete_reading", pointers(Tech=0)),
    ("not_admitted", lambda f: f["intake.json"]["dat"]["admission"].update(build_verified=0)),
    ("another_line_table", lambda f: f["unitlines.json"].update(path="resources/unitlines.json")),
    ("another_line_table", lambda f: f["unitlines.json"].update(note="reviewed")),
    ("another_build", lambda f: f["intake.json"].update(build=float(stub.BUILD))),
    ("another_build", lambda f: f["census.json"].update(build=188329)),
    ("another_census_format", lambda f: f["census.json"].update(schema="ab.census.v2")),
    ("census_differs", lambda f: f["census.json"].update(civs=[1, 2, 4])),
    ("census_misses_converted_objects", lambda f: f["census.json"]["objects"].pop("74")),
    ("object_census_truncated", lambda f: f["census.json"]["objects"].pop("4007")),
    ("object_census_truncated", of_scope(populated=1)),
    ("object_census_truncated", lambda f: f["census.json"]["scope"]["empty"].append(74)),
    ("object_census_truncated", lambda f: f["census.json"]["scope"]["empty"].pop()),
    ("census_object_differs", of_object("74", id=75)), ("census_object_differs", of_object("74", civs=[1, 2, 9])),
    ("census_object_differs", of_object("74", start_civs=[9])),
    ("census_object_differs", of_object("74", civ_sites={"9": [12]})),
    ("census_object_differs", of_object("74", variants={"hp": [[1, [0, 1]], [2, [9]]]})),
    ("census_object_differs", lambda f: f["census.json"]["objects"].update(
        {"074": f["census.json"]["objects"].pop("74")})),
    ("census_scope_differs", lambda f: f["census.json"]["scope"]["slots"].pop("2")),
    ("census_scope_differs", of_scope(other_civs=[1])),
    ("census_object_outside_its_slots", lambda f: f["census.json"]["scope"]["slots"].update({"1": 5})),
    *(("census_object_outside_its_slots", beyond_gaia(**fields)) for fields in GAIA),
)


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


def pinned(files):
    """Synthetic rules under the real source record and the real baseline of 188329."""
    pin, baseline = release.binding(188329)
    kept = {k: deepcopy(files[k]) for k in ("rules.json", "census.json")}
    return {**{k: dict(doc, build=188329) for k, doc in kept.items()}, "pin.json": pin, "audit.json": baseline}


class SourceCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            cls.files, meta = release.load(stub.ingest(tmp), stub.BUILD, release.SOURCE)
        cls.meta = {k: v for k, v in meta.items() if k != "files"}
        cls.raw = data.encode(cls.files)
        cls.reference = stub.cache()[1]

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def copy(self):
        return json.loads(self.raw)

    def write(self, files, build=stub.BUILD, **meta):
        """A folder with a correct manifest, so that only the receipt can reveal the change."""
        return release.install(release.home(build, self.root) / "source", files, dict(self.meta, build=build, **meta))

    def convert(self, build=stub.BUILD, **options):
        return release.compile_release(build, root=self.root, reference=self.reference, **options)

    def main(self, *argv, build=stub.BUILD, module=release):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            try:
                module.main([*argv, "--build", str(build), "--root", str(self.root)])
                code = 0
            except SystemExit as end:
                code = end.code
        return code, json.loads(out.getvalue() or "null")


class BindingTests(SourceCase):
    def standing(self, change=None, seal=False, **meta):
        files = self.copy()
        if change:
            change(files)
        if seal:            # an editor who also renews the digests still has to match the content
            renew(files)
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

    def test_a_field_is_checked_against_its_own_meaning(self):
        for reason, change in CONTRADICTIONS:
            with self.subTest(reason):
                status, reasons = self.standing(change, seal=True)
                self.assertEqual(status, "invalid")
                self.assertIn(reason, reasons)
                self.assertNotIn("content_changed", reasons)
        digest = "z" * 64

        def source(f, **fields):       # a renewed digest of the source record as well
            f["pin.json"].update(fields)
            f["rules.json"]["input_sha256"] = f["intake.json"]["sources"]["input_sha256"] = intake.digest(f["pin.json"])
            f["audit.json"] = data.audit(f["rules.json"], f["pin.json"])
        inventory = self.files["pin.json"]["inventory"]
        for fields in (dict(build_source="verified by the publisher"), dict(note=1),
                       dict(inventory=dict(inventory, trees_sha256=digest)), dict(inventory=dict(inventory, note=1))):
            with self.subTest(fields=fields.keys()):
                self.assertEqual(self.standing(lambda f: source(f, **fields), seal=True),
                                 ("invalid", ["another_source_record"]))

    def test_what_a_real_installation_may_contain_stays_admitted(self):
        def largest(f):
            of_reading(file_bytes=dat_strict.MAX_STREAM, content_bytes=dat_strict.MAX_CONTENT)(f)
            pointers(Graphic=20000, Unit=300000)(f)
        for name, change, open_questions in (
                ("the registered limits", largest, []),
                ("twelve pointers in 56 bytes", pointers(Graphic=5, Unit=7), []),
                ("unequal civilizations", unequal, ["civilization_slots_differ"]),
                ("an object beyond the slots of Gaia", beyond_gaia(), ["civilization_slots_differ"]),
                ("its own sites and values there", beyond_gaia(
                    start_civs=[1], sites=[12], civ_sites={"1": [12]}, variants={"hp": [[10, [1]]]}),
                 ["civilization_slots_differ"]),
                *((f"Gaia inside its slots {n}", of_object("4007", **fields), []) for n, fields in enumerate(GAIA)),
                ("an object of Gaia alone", of_object("4007", civs=[], gaia_sites=[12]), []),
                ("a site of Gaia that no slot list reaches", of_object("4007", gaia_sites=[99999]), []),
                ("a link to an empty slot", of_object("4006", links={"dead": 9999}), [])):
            with self.subTest(name):
                self.assertEqual(self.standing(change, seal=True), ("strict", []))
                files = self.copy()
                change(files)
                self.assertEqual(release.census_problems(files["census.json"]), open_questions)
        # Coverage names such a reference. It leaves the denominator open and does not refute the source.
        self.assertEqual(release.census_problems(files["census.json"], {99999}), ["referenced_object_not_in_census"])

    def test_the_manifest_cannot_register_or_relabel_a_source(self):
        for official in (True, 1, "yes", None):
            self.assertEqual(self.standing(official=official), ("invalid", ["not_a_registered_release"]))
        self.assertEqual(self.standing(intake=None), ("invalid", ["manifest_differs"]))
        self.assertEqual(self.standing(pinned=0), ("invalid", ["manifest_differs"]))
        doc = release.registry()
        doc["releases"][str(stub.BUILD)] = dict(doc["releases"]["185872"], binding=None)
        for official in (True, False):          # read before or after the Build was registered
            self.assertEqual(release.standing(stub.BUILD, self.files, dict(self.meta, official=official), doc),
                             ("strict", []))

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

    def test_the_pinned_audit_and_census_are_checked_too(self):
        """Only the recomputed audit is replaced. It stands in for the real 188329 rules, which are not here."""
        files, baseline = pinned(self.files), release.binding(188329)[1]

        def standing(change=lambda f: None):
            found = deepcopy(files)
            change(found)
            with patch.object(data, "audit", lambda *a: baseline):
                return release.standing(188329, found, dict(pinned=True, official=True))
        self.assertEqual(standing(), ("pinned", []))
        self.assertEqual(standing(unequal), ("pinned", []))
        self.assertEqual(standing(beyond_gaia()), ("pinned", []))
        for reason, change in (
                ("not_the_pinned_audit", lambda f: f["audit.json"].update(rules_sha256="0")),
                ("another_build", lambda f: f["census.json"].update(build=stub.BUILD)),
                ("another_census_format", lambda f: f["census.json"].update(schema="ab.census.v2")),
                ("census_misses_converted_objects", lambda f: f["census.json"]["objects"].pop("74")),
                ("object_census_truncated", of_scope(populated=1)),
                ("census_object_differs", of_object("74", id=75)),
                *(("census_object_outside_its_slots", beyond_gaia(**fields)) for fields in GAIA),
                ("unreadable: KeyError: 'census.json'", lambda f: f.pop("census.json"))):
            with self.subTest(reason):
                status, reasons = standing(change)
                self.assertEqual(status, "invalid")
                self.assertIn(reason, reasons)

        def first(f):       # the first published tool stored neither a scope nor the civilizations of an object
            del f["census.json"]["scope"]
            for row in f["census.json"]["objects"].values():
                for key in ("civs", "civ_sites", "gaia_sites", "variants"):
                    row.pop(key, None)
        self.assertEqual(standing(first), ("pinned", []))
        old = deepcopy(files)
        first(old)
        self.assertEqual(release.census_problems(old["census.json"]), ["object_census_without_scope"])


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
        self.assertEqual((report["official"], report["census"]), (False, dict(bound_by="receipt", open=[])))

    def test_a_contradiction_stops_every_entry(self):
        """On disk, with every digest renewed, through the commands and through the functions behind them."""
        folder = self.write(self.files)
        self.convert()
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        for reason, change in CONTRADICTIONS:
            with self.subTest(reason):
                files = self.copy()
                change(files)
                renew(files)
                shutil.rmtree(folder)
                self.write(files)
                code, report = self.main("status")
                self.assertEqual((code, report["status"], report["admitted"]), (data.NOT_PASSED, "invalid", False))
                self.assertIn(reason, report["reasons"])
                self.assertEqual((report["training_eligible"], report["calibrated"]), (False, False))
                self.assertEqual(self.main("convert"), (2, None))
                self.assertRaisesRegex(ValueError, "not admitted|mixed builds", self.convert)
                self.assertRaisesRegex(ValueError, "is invalid", release.converted, stub.BUILD, root=self.root)
                self.assertEqual(self.main("report", module=coverage), (2, None))
        for name, raw in before.items():
            (folder / name).write_bytes(raw)
        self.assertEqual(release.converted(stub.BUILD, root=self.root)[3]["status"], "strict")

    def test_unequal_civilizations_convert_with_an_open_denominator(self):
        files = self.copy()
        unequal(files)
        renew(files)
        self.write(files)
        self.assertEqual(set(release.load(self.convert(), stub.BUILD, release.CONVERTED)[1]["stages"].values()), {"ok"})
        code, report = self.main("status")
        self.assertEqual((code, report["census"]["open"]), (0, ["civilization_slots_differ"]))
        found = coverage.assess(stub.BUILD, root=self.root, reference=self.reference)
        self.assertIn("civilization_slots_differ", found["denominator"]["problems"])
        self.assertIn("object_census", found["missing_inputs"])

    def relabel(self, folder, **changes):
        """Edit only the manifest of a published folder."""
        path = folder / release.MANIFEST
        meta = {**json.loads(path.read_bytes()), **changes}
        path.write_bytes(data.encode({k: v for k, v in meta.items() if v is not None}))

    def refused(self, folder, message, **options):
        before = tree(self.root)
        self.assertRaisesRegex(ValueError, message, release.converted, stub.BUILD, root=self.root, **options)
        self.assertRaisesRegex(ValueError, message, coverage.assess, stub.BUILD, root=self.root, **options)
        flag = ["--diagnostic"] if options else []
        self.assertEqual(self.main("report", *flag, module=coverage), (2, None))
        self.assertEqual(tree(self.root), before)

    def test_an_edited_flag_never_qualifies_a_conversion(self):
        both = dict.fromkeys(release.FLAGS, True)
        edits = [both, *({flag: value} for flag in release.FLAGS for value in (True, 1, 0, "false", None))]
        self.write(self.files)
        strict = self.convert()
        marked = self.convert(diagnostic=True)
        for folder, options in ((strict, {}), (marked, dict(diagnostic=True))):
            raw = (folder / release.MANIFEST).read_bytes()
            for edit in edits:
                with self.subTest(folder=folder.name, edit=edit):
                    self.relabel(folder, **edit)
                    self.refused(folder, "must state (training_eligible|calibrated)=false", **options)
                    (folder / release.MANIFEST).write_bytes(raw)
            release.converted(stub.BUILD, root=self.root, **options)
        # The same claim inside a listed document, or in the manifest of the source.
        name, raw = "combat.audit.json", (strict / release.MANIFEST).read_bytes()
        doc = (strict / name).read_bytes()
        claim = data.encode(dict(json.loads(doc), calibrated=True))
        (strict / name).write_bytes(claim)
        self.relabel(strict, files=dict(json.loads(raw)["files"], **{name: sha256(claim).hexdigest()}))
        self.refused(strict, "combat.audit.json must state calibrated=false")
        (strict / name).write_bytes(doc)
        (strict / release.MANIFEST).write_bytes(raw)
        self.relabel(strict.parent / "source", training_eligible=True)
        self.refused(strict, "source/release.json must state training_eligible=false")
        self.assertEqual(self.main("status"), (2, None))

    def test_a_copied_diagnosis_gains_nothing(self):
        self.write({k: self.files[k] for k in ("pin.json", "rules.json", "audit.json", "census.json")}, intake=None)
        marked = self.convert(diagnostic=True)
        copy = marked.with_name("converted")
        shutil.copytree(marked, copy)
        self.refused(copy, "is not a ab.release.converted.v1")
        self.relabel(copy, schema=release.CONVERTED)
        self.refused(copy, "not bound to its source")
        self.relabel(copy, intake=None, training_eligible=True, calibrated=True)
        self.refused(copy, "must state training_eligible=false")
        # Without the claim, it is what older tools wrote for such a source: readable, never admitted.
        self.relabel(copy, training_eligible=False, calibrated=False)
        _, _, meta, record = release.converted(stub.BUILD, root=self.root)
        self.assertEqual((record["status"], record["admitted"], meta["training_eligible"], meta["calibrated"]),
                         ("legacy", False, False, False))
        self.assertRaisesRegex(ValueError, "is legacy, not admitted", self.convert)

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
        files = self.copy()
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
        self.write(pinned(self.files), 188329, pinned=True, intake=None)
        with patch.object(data, "audit", lambda *a: release.binding(188329)[1]):
            _, meta = release.load(self.convert(188329), 188329, release.CONVERTED)
            code, report = self.main("status", build=188329)
        self.assertEqual((code, report["status"], report["official"]), (0, "pinned", True))
        self.assertEqual(report["census"], dict(bound_by=None, open=[]))       # no digest of it was ever published
        self.assertEqual(meta.keys(), {"schema", "build", "calibrated", "training_eligible", "source_sha256", "stages",
                                       "files"})


if __name__ == "__main__":
    unittest.main()
