"""Fresh stores must keep live observations, templates, and simulator runs separate."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import duel_benchmark, play, project_data as records, save_snapshot, sim_source, teacher_trials
from training.sim_env import __main__ as env


def invoke(fn, *args):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = fn(list(args))
    return code, json.loads(out.getvalue()), err.getvalue().strip()


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "local data"
        env_vars = patch.object(os, "environ", {**os.environ, records.ENV: str(self.root),
                                                  "AOE2_SIM_ROOT": str(records.PROJECT)})
        env_vars.start()
        self.addCleanup(env_vars.stop)

    def test_project_relative_and_out_of_tree(self):
        self.assertEqual(records.data_root(), self.root)
        with patch.object(os, "environ", dict(os.environ)), patch.object(records, "PROJECT", self.root / "test-project"):
            del os.environ[records.ENV]
            self.assertEqual(records.data_root(), records.PROJECT / "data")
            os.environ[records.ENV] = "data/subset"
            self.assertEqual(records.data_root(), records.PROJECT / "data/subset")
            for value in ("", ".", ".git/data", "sim/data"):
                os.environ[records.ENV] = value
                with self.assertRaises(ValueError):
                    records.data_root()

    def test_concurrent_runs_do_not_share_files(self):
        def record(i):
            return records.save_json("training", "seed", {"index": i})
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(record, range(12)))
        self.assertEqual(len(set(paths)), 12)
        for i, path in enumerate(paths):
            self.assertEqual(records.verify(path.parent)["group"], "training")
            self.assertEqual(json.loads(path.read_bytes()), {"index": i})
        paths[0].write_text("{}", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "changed"):
            records.verify(paths[0].parent)

    def test_bad_result_never_published(self):
        for group, kind in [("../wrong", "test"), ("matches", "../bad")]:
            with self.assertRaises(ValueError):
                records.save_json(group, kind, [])
        with self.assertRaises(ValueError):
            records.save_json("matches", "example", [float("nan")])
        with self.assertRaises(ValueError):
            records.publish("matches", "example", lambda path: None)
        self.assertEqual(list((self.root / "matches").iterdir()), [])

    def test_paths_in_manifest_cannot_select_arbitrary_files(self):
        result = records.save_json("simulations", "arena", [])
        manifest = result.parent / "manifest.json"
        doc = json.loads(manifest.read_bytes())
        doc["artifact"]["file"] = "../../elsewhere"
        manifest.write_text(json.dumps(doc), encoding="ascii")
        with self.assertRaises(ValueError):
            records.verify(result.parent)

    def test_game_records_exclude_raw_saves(self):
        stats = [{"kind": "checkpoint", "world_ms": 123, "players": [{"slot": 1}]}]
        with patch.object(save_snapshot, "read_snapshot", return_value=stats[0]):
            _, printed, path = invoke(save_snapshot.main, "private-name.aoe2spgame")
            self.assertEqual(printed, stats)
            self.assertEqual(json.loads(Path(path).read_bytes()), stats)
            manifest = records.verify(Path(path).parent)
            self.assertEqual(manifest["group"], "matches")
            self.assertNotIn("private-name", json.dumps(manifest))
            _, _, path = invoke(save_snapshot.main, "--stdout-only", "other.aoe2spgame")
            self.assertEqual(path, "")
        self.assertEqual(len(list(self.root.rglob("manifest.json"))), 1)

    def test_empty_sheets_not_measurements(self):
        code, teacher, path = invoke(teacher_trials.main, "plan")
        self.assertEqual(code, 0)
        self.assertGreater(teacher["runs"], 0)
        self.assertEqual(Path(path).parent, self.root / "matches/plans")
        self.assertEqual(invoke(teacher_trials.main, "check", path)[1]["filled_runs"], 0)
        bundle = records.PROJECT / "candidates/AOE2_BOT-Commanders-056.zip"
        _, planned, sheet = invoke(duel_benchmark.main, "plan", str(bundle))
        self.assertEqual(planned["complete_games"], 0)
        self.assertTrue(Path(sheet).exists())
        self.assertEqual(list(self.root.rglob("manifest.json")), [])
        rows = duel_benchmark.read(Path(sheet))
        rows[0].update(game_build="1", map_seed="999", result="win", elapsed_s="20")
        scored = self.root / "test.csv"
        duel_benchmark.create(scored, rows)
        _, info, path = invoke(duel_benchmark.main, "score", str(bundle), str(scored))
        self.assertEqual(info["complete_games"], 1)
        self.assertEqual(info["verdict"], "unassessed")
        self.assertEqual(records.verify(Path(path).parent)["kind"], "duel")

    def test_offline_uses_project_storage(self):
        path, code = play.run("arena", ["--left", "knight:2", "--right", "pikeman:3",
                                       "--seconds", "20", "--seed", "9", "--trace"],
                              root=records.PROJECT)
        self.assertEqual(code, 0)
        self.assertEqual(path.parents[1], self.root / "simulations")
        report = json.loads(path.read_bytes())
        self.assertGreater(report["events"]["damage"], 0)
        self.assertTrue(report["trace"])
        self.assertEqual(records.verify(path.parent)["metadata"]["simulator"],
                         sim_source.check(records.PROJECT)["content"]["sha256"])
        for flag in ("--out", "--output", "--output=x"):
            with self.assertRaises(ValueError):
                play.run("match", [flag])
        self.assertFalse((self.root / "matches").exists())

    def test_missing_or_changed_release_is_refused(self):
        checkout = self.root / "engine"
        with self.assertRaisesRegex(ValueError, "submodule"):
            play.run("match", [], root=checkout)
        (checkout / "sim").mkdir(parents=True)
        (checkout / "sim/__init__.py").write_bytes(b"raise RuntimeError('do not import')")
        with self.assertRaisesRegex(ValueError, "differs"):
            play.run("match", [], root=checkout)
        self.assertFalse((self.root / "simulations").exists())

    def test_env_file_and_explicit_outputs(self):
        checkout = self.root / "project"
        checkout.mkdir(parents=True)
        config = checkout / ".env"
        config.write_text('OTHER=unrelated\nAOE2_DATA_DIR = "test folder"\n', encoding="utf-8-sig")
        with patch.object(records, "PROJECT", checkout), patch.object(os, "environ", dict(os.environ)):
            del os.environ[records.ENV]
            self.assertEqual(records.data_root(), checkout / "test folder")
            os.environ[records.ENV] = "override"
            self.assertEqual(records.data_root(), checkout / "override")
            self.assertEqual(records.data_root("flag"), checkout / "flag")
        flags = ["arena", "--left", "knight:2", "--right", "pikeman:3", "--seconds", "5"]
        target = self.root / "custom" / "one.json"
        with redirect_stdout(StringIO()) as stdout:
            self.assertEqual(play.main([*flags, "--output", str(target)]), 0)
            self.assertEqual(stdout.getvalue().strip(), str(target))
        initial = target.read_bytes()
        with self.assertRaises(FileExistsError):
            play.run("arena", flags[1:], output=target)
        self.assertEqual(target.read_bytes(), initial)
        other = self.root / "alternate"
        self.assertFalse((self.root / "simulations").exists())
        with redirect_stdout(StringIO()) as stdout:
            self.assertEqual(play.main(["--data-dir", str(other), *flags]), 0)
        second = Path(stdout.getvalue().strip())
        self.assertEqual(second.parents[1], other / "simulations")
        self.assertEqual(second.read_bytes(), initial)

    def test_env_default_private_and_single_seat_paths(self):
        source = records.PROJECT / "training/sim_env/arena.json"
        _, private, _ = invoke(env.main, "collect", str(source))
        self.assertEqual(Path(private["output"]).parent, self.root / "simulations")
        _, export, _ = invoke(env.main, "export", private["output"], "1")
        path = Path(export["output"])
        self.assertTrue(path.is_file())
        self.assertEqual(path.parents[1], self.root / "training")
        self.assertEqual(path.name, "seat-1.jsonl")
        self.assertEqual(len(export["seat_sha256"]), 64)
        _, checked, _ = invoke(env.main, "verify", private["output"])
        self.assertNotIn("output", checked)
        self.assertEqual(checked["steps"], private["steps"])
