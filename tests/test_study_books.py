"""Test the notebook generator and staging helper without Colab, weights or private inputs."""
import ast
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import study_books as kit


class StudyBooksTests(unittest.TestCase):
    def setUp(self):
        raw = b"raise AssertionError('file was executed')\n"
        self.sha = kit.digest(raw)
        self.pool = {self.sha: base64.b64encode(raw).decode("ascii")}
        self.job = dict(id="a", revision="1", files={"training/sample.py": self.sha})

    def test_seven_exact_preselections_no_executed_cells(self):
        jobs = kit.studies()
        self.assertEqual(tuple(x["id"] for x in jobs), kit.IDS)
        self.assertEqual(sum(len(x["files"]) for x in jobs), 68)
        self.assertEqual(len({h for j in jobs for h in j["files"].values()}), 34)
        for job in jobs:
            book = kit.prepare(job)
            kit.validate_book(book, job["id"])
            self.assertRaises(ValueError, kit.validate_book, book, "other")
            book["cells"][1]["outputs"].append({"output_type": "stream"})
            self.assertRaises(ValueError, kit.validate_book, book, job["id"])

    def test_local_book_has_no_network_or_default_training(self):
        book = kit.offline_book(kit.studies()[0], "0" * 64)
        kit.validate_book(book, kit.IDS[0])
        self.assertNotIn("accelerator", book["metadata"])
        text = kit.encoded(book)
        for marker in (b"urllib", b"github.com", b"google.colab", b"files.download", b"pip install"):
            self.assertNotIn(marker, text)
        launch = ast.parse("".join(book["cells"][3]["source"])).body
        self.assertEqual(len(launch), 2)
        self.assertIs(ast.literal_eval(launch[0].value), False)
        self.assertEqual(launch[0].targets[0].id, launch[1].test.id)
        self.assertNotIn("Popen", ast.dump(launch[1].orelse[0]))

    def test_unsafe_paths_and_changed_inputs_stop_before_staging(self):
        for rel in ("../sample.py", "training/../sample.py", "C:/tmp/a.py", "training/a.exe",
                    "training/a.py:stream", "experiments/x/../../x.json"):
            job = dict(self.job, files={rel: self.sha})
            self.assertRaises(ValueError, kit.checked_sources, job, self.pool)
        with patch.object(kit.tempfile, "mkdtemp") as mkdir:
            self.assertRaisesRegex(ValueError, "mismatch", kit.stage, self.job, {self.sha: "YQ=="}, Path(), {})
            mkdir.assert_not_called()

    def test_opaque_input_and_workspace_reuse(self):
        opaque = bytes(range(256))
        h = kit.digest(opaque)
        self.job["files"]["experiments/raid-duration/inference.npz"] = h
        self.pool[h] = base64.b64encode(opaque)
        with TemporaryDirectory() as temp:
            parent, cache = Path(temp).resolve(), {}
            new = kit.stage(self.job, self.pool, parent, cache)
            self.assertEqual((new / "experiments/raid-duration/inference.npz").read_bytes(), opaque)
            self.assertEqual(new, kit.stage(self.job, self.pool, parent, cache))
            other = kit.stage(dict(self.job, revision="2"), self.pool, parent, cache)
            self.assertNotEqual(new, other)
            (new / "training/sample.py").write_bytes(b"modified")
            self.assertRaisesRegex(ValueError, "changed", kit.stage, self.job, self.pool, parent, cache)
            self.assertEqual((new / "training/sample.py").read_bytes(), b"modified")

    def test_restore_label_and_exclusive_mode(self):
        for args in (["--restored", "../other"], ["--stage-check", "--build"]):
            with patch("sys.argv", ["books", *args]), patch.object(kit, "build") as build:
                self.assertRaises(ValueError, kit.main)
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
