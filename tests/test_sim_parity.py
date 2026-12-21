"""Tests for tools.sim_parity: real two-root copy smoke and targeted counterexamples."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import unittest

from tools import sim_parity

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_SRC = REPO_ROOT / "sim"


def _snapshot_tree(root: Path) -> list[str]:
    entries: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        base = Path(dirpath)
        for name in dirnames:
            entries.append("D:" + (base / name).relative_to(root).as_posix())
        for name in filenames:
            entries.append("F:" + (base / name).relative_to(root).as_posix())
    return entries


def _run_cli(
    left: Path,
    right: Path,
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, object], str]:
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-E",
            "-S",
            "-m",
            "tools.sim_parity",
            "--left",
            str(left),
            "--right",
            str(right),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )
    payload = json.loads(proc.stdout, parse_constant=sim_parity._reject_constant)
    return proc.returncode, payload, proc.stderr


def _write_fake_sim(root: Path, behavior: dict[str, object]) -> None:
    """Create a tiny self-contained fake sim/ package for fast negative tests."""
    sim_dir = root / "sim"
    (sim_dir / "examples").mkdir(parents=True, exist_ok=True)
    (sim_dir / "examples" / "shore.json").write_text('{"schema":"sim.scenario.v1"}\n', encoding="utf-8")
    (sim_dir / "behavior.json").write_text(json.dumps(behavior), encoding="utf-8")
    (sim_dir / "__init__.py").write_text("", encoding="utf-8")
    (sim_dir / "__main__.py").write_text(
        textwrap.dedent(
            """\
            import json, sys
            from pathlib import Path

            cfg = json.loads((Path(__file__).parent / "behavior.json").read_text(encoding="utf-8"))
            if cfg.get("assert_isolated"):
                assert "site" not in sys.modules, "site should not be imported under -S"
                poison = cfg.get("poison_dir")
                assert poison not in sys.path, f"PYTHONPATH leaked: {poison}"

            cmd = sys.argv[1]
            spec = cfg.get(cmd, {})
            if "exit_code" in spec:
                print(spec.get("stderr", "forced failure"), file=sys.stderr)
                raise SystemExit(spec["exit_code"])
            if "raw_stdout" in spec:
                sys.stdout.write(spec["raw_stdout"])
                raise SystemExit(0)

            base = {
                "time": 10.0,
                "tick": 40,
                "seed": 0,
                "rules": "stub-rules",
                "fingerprint": "fp-stub-001",
                "events": {"spawn": 4, "damage": 12, "ended": 1},
                "status": "win" if cmd == "arena" else "timeout",
                "winners": [1] if cmd == "arena" else [],
                "players": {
                    "1": {"remaining_hp": {"archer": 44}, "stock": [100, 100, 50, 0]},
                    "2": {"remaining_hp": {}, "stock": [0, 0, 0, 0]},
                },
                "mode": cmd,
            }
            if "override" in spec:
                base.update(spec["override"])
            if "hp_archer" in spec:
                base["players"]["1"]["remaining_hp"]["archer"] = spec["hp_archer"]
            print(json.dumps(base))
            """
        ),
        encoding="utf-8",
    )
    (sim_dir / "batch.py").write_text(
        textwrap.dedent(
            """\
            import json, sys
            from pathlib import Path

            cfg = json.loads((Path(__file__).parent / "behavior.json").read_text(encoding="utf-8"))
            spec = cfg.get("batch", {})
            if "exit_code" in spec:
                print(spec.get("stderr", "batch failure"), file=sys.stderr)
                raise SystemExit(spec["exit_code"])

            out_path = None
            if "--output" in sys.argv:
                out_path = Path(sys.argv[sys.argv.index("--output") + 1])

            summary = {
                "workers": 2,
                "counts": {"ok": 1},
                "elapsed_s": spec.get("elapsed_s", 0.5),
                "ticks": 40,
                "games_per_s": spec.get("games_per_s", 2.0),
                "ticks_per_s": spec.get("ticks_per_s", 80.0),
                "executor_peaks_bytes": spec.get("executor_peaks_bytes", [1000, 2000]),
                "parent_peak_bytes": spec.get("parent_peak_bytes", 1500),
            }
            reference = {
                "workers": 1,
                "counts": {"ok": 1},
                "elapsed_s": spec.get("ref_elapsed_s", 0.4),
                "ticks": 40,
                "games_per_s": spec.get("ref_games_per_s", 2.5),
                "ticks_per_s": spec.get("ref_ticks_per_s", 100.0),
                "executor_peaks_bytes": spec.get("ref_executor_peaks_bytes", [1200]),
                "parent_peak_bytes": spec.get("ref_parent_peak_bytes", 1200),
            }
            if "summary_patch" in spec:
                summary.update(spec["summary_patch"])
            if "drop_summary_key" in spec:
                summary.pop(spec["drop_summary_key"], None)

            row_result = {
                "time": 10.0,
                "tick": 40,
                "seed": 71,
                "rules": "stub-rules",
                "fingerprint": "fp-stub-001",
                "events": {"damage": 9, "ended": 1},
                "status": "win",
                "winners": [1],
                "players": {"1": {"remaining_hp": {"knight": 100}, "stock": [10, 20, spec.get("gold", 30), 0]}},
            }
            full = {
                "schema": "sim.batch.results.v1",
                "summary": summary,
                "rows": [
                    {
                        "id": "job-71",
                        "input": "in-71",
                        "status": "ok",
                        "result": row_result,
                        "samples": 5,
                        "events": 10,
                        "trajectory": spec.get("trajectory", "traj-aaa"),
                        "state": "state-aaa",
                    }
                ],
                "reference": reference,
                "comparison": {
                    "all_match": spec.get("all_match", True),
                    "counts": spec.get("comp_counts", {"match": 1}),
                    "maximum": {"tick_error": 0, "hp_error": 0, "stock_error": 0},
                    "rows": [{"id": "job-71", "status": "match"}],
                },
            }
            if out_path is not None:
                out_path.write_text(json.dumps(full) + "\\n", encoding="utf-8")
            stdout_doc = {k: v for k, v in full.items() if k != "rows"}
            stdout_doc["comparison"] = {k: v for k, v in full["comparison"].items() if k != "rows"}
            if "stdout_ticks" in spec:
                stdout_doc["summary"] = dict(stdout_doc["summary"], ticks=spec["stdout_ticks"])
            print(json.dumps(stdout_doc))
            """
        ),
        encoding="utf-8",
    )


class UnitDivergenceTests(unittest.TestCase):
    def test_type_and_float_edge_cases(self):
        self.assertEqual(sim_parity.find_first_divergence(True, 1)["kind"], "type_mismatch")
        self.assertEqual(sim_parity.find_first_divergence(0, 0.0)["kind"], "type_mismatch")
        self.assertEqual(sim_parity.find_first_divergence(-0.0, 0.0)["kind"], "value_mismatch")
        self.assertIsNone(sim_parity.find_first_divergence({"a": [1, 2.5]}, {"a": [1, 2.5]}))

    def test_dict_and_list_paths(self):
        diff = sim_parity.find_first_divergence({"b": 1, "a.x": 2}, {"b": 1})
        self.assertEqual(diff["path"], '$["a.x"]')
        self.assertEqual(diff["kind"], "missing_in_right")

        diff_list = sim_parity.find_first_divergence([1, 2, 3], [1, 9])
        self.assertEqual(diff_list["path"], "$[1]")
        self.assertEqual(diff_list["kind"], "value_mismatch")

        diff_len = sim_parity.find_first_divergence([1, 2], [1, 2, 3])
        self.assertEqual(diff_len["path"], "$")
        self.assertEqual(diff_len["kind"], "length_mismatch")

    def test_non_finite_float_rejected(self):
        with self.assertRaises(sim_parity.ParityError):
            sim_parity.find_first_divergence(float("nan"), 1.0)
        with self.assertRaises(sim_parity.ParityError):
            sim_parity.find_first_divergence(1.0, float("inf"))


class StubbedCounterexampleTests(unittest.TestCase):
    def test_volatile_batch_telemetry_allowed_and_deep_row_divergence_caught(self):
        with TemporaryDirectory() as tmp:
            left = Path(tmp) / "left"
            right = Path(tmp) / "right"
            _write_fake_sim(
                left,
                {
                    "batch": {
                        "elapsed_s": 0.41,
                        "games_per_s": 2.4,
                        "ticks_per_s": 95.0,
                        "executor_peaks_bytes": [1000, 1200],
                        "parent_peak_bytes": 1100,
                    }
                },
            )
            _write_fake_sim(
                right,
                {
                    "batch": {
                        "elapsed_s": 1.85,
                        "games_per_s": 0.54,
                        "ticks_per_s": 21.6,
                        "executor_peaks_bytes": [4000, 5000],
                        "parent_peak_bytes": None,
                    }
                },
            )
            rc, report, stderr = _run_cli(left, right)
            self.assertEqual(rc, 0, stderr)
            self.assertTrue(report["ok"])
            self.assertEqual(report["counts"], {"total": 4, "match": 4, "mismatch": 0, "error": 0})
            self.assertIsNone(report["first_divergence"])

            # Now mutate only a deep deterministic stock value inside batch rows while
            # keeping summary, comparison, status, and winners identical.
            _write_fake_sim(right, {"batch": {"gold": 31}})
            rc, report, _ = _run_cli(left, right)
            self.assertEqual(rc, 1)
            self.assertFalse(report["ok"])
            self.assertEqual(report["counts"]["mismatch"], 1)
            self.assertEqual(report["first_divergence"]["case"], "batch_verify")
            self.assertEqual(
                report["first_divergence"]["path"], "$.rows[0].result.players.1.stock[2]"
            )
            self.assertEqual(report["first_divergence"]["left"], 30)
            self.assertEqual(report["first_divergence"]["right"], 31)

    def test_deep_arena_divergence_with_same_winner_and_status(self):
        with TemporaryDirectory() as tmp:
            left = Path(tmp) / "left"
            right = Path(tmp) / "right"
            _write_fake_sim(left, {})
            _write_fake_sim(right, {"arena": {"hp_archer": 43}})
            rc, report, _ = _run_cli(left, right)
            self.assertEqual(rc, 1)
            self.assertFalse(report["ok"])
            self.assertEqual(report["counts"], {"total": 4, "match": 3, "mismatch": 1, "error": 0})
            self.assertEqual(
                report["first_divergence"],
                {
                    "case": "arena",
                    "path": "$.players.1.remaining_hp.archer",
                    "kind": "value_mismatch",
                    "left": 44,
                    "right": 43,
                },
            )

    def test_rejects_corrupt_volatile_telemetry_and_batch_contract_failures(self):
        bad_cases = [
            ("negative_elapsed", {"batch": {"elapsed_s": -0.1}}),
            ("wrong_type_peak", {"batch": {"parent_peak_bytes": "1500"}}),
            ("missing_volatile_key", {"batch": {"drop_summary_key": "ticks_per_s"}}),
            ("all_match_false", {"batch": {"all_match": False}}),
            ("stdout_disagrees_with_file", {"batch": {"stdout_ticks": 999}}),
        ]
        for label, right_cfg in bad_cases:
            with self.subTest(label=label), TemporaryDirectory() as tmp:
                left = Path(tmp) / "left"
                right = Path(tmp) / "right"
                # For all_match_false, test when BOTH sides return the same failing doc
                # to ensure identical bad data is never silently treated as a match.
                left_cfg = right_cfg if label == "all_match_false" else {}
                _write_fake_sim(left, left_cfg)
                _write_fake_sim(right, right_cfg)
                rc, report, _ = _run_cli(left, right)
                self.assertEqual(rc, 1)
                self.assertFalse(report["ok"])
                self.assertEqual(report["counts"]["error"], 1)
                self.assertEqual(report["first_divergence"]["case"], "batch_verify")
                self.assertEqual(report["first_divergence"]["kind"], "error")

    def test_rejects_malformed_json_nan_and_nonzero_exit(self):
        bad_cases = [
            ("malformed_json", "scenario", {"scenario": {"raw_stdout": "{not json"}}),
            ("nan_constant", "arena", {"arena": {"raw_stdout": '{"tick": NaN}'}}),
            ("nonzero_exit", "match", {"match": {"exit_code": 2, "stderr": "boom"}}),
        ]
        case_map = {"arena": "arena", "match": "coast_2v1", "scenario": "shore"}
        for label, cmd_key, right_cfg in bad_cases:
            with self.subTest(label=label), TemporaryDirectory() as tmp:
                left = Path(tmp) / "left"
                right = Path(tmp) / "right"
                _write_fake_sim(left, {})
                _write_fake_sim(right, right_cfg)
                rc, report, _ = _run_cli(left, right)
                self.assertEqual(rc, 1)
                self.assertFalse(report["ok"])
                self.assertEqual(report["counts"]["error"], 1)
                self.assertEqual(report["first_divergence"]["case"], case_map[cmd_key])
                self.assertEqual(report["first_divergence"]["kind"], "error")

    def test_ignores_poisoned_pythonpath_and_site(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            left = base / "left"
            right = base / "right"
            poison = base / "poison"
            (poison / "sim").mkdir(parents=True)
            (poison / "sim" / "__init__.py").write_text(
                'raise RuntimeError("poisoned PYTHONPATH imported")\n', encoding="utf-8"
            )
            (poison / "sitecustomize.py").write_text(
                'raise RuntimeError("poisoned sitecustomize imported")\n', encoding="utf-8"
            )
            cfg = {"assert_isolated": True, "poison_dir": str(poison)}
            _write_fake_sim(left, cfg)
            _write_fake_sim(right, cfg)
            rc, report, stderr = _run_cli(
                left,
                right,
                extra_env={"PYTHONPATH": str(poison), "PYTHONSTARTUP": str(poison / "sitecustomize.py")},
            )
            self.assertEqual(rc, 0, stderr)
            self.assertTrue(report["ok"])

    def test_rejects_invalid_roots_and_symlink_escapes(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            good = base / "good"
            _write_fake_sim(good, {})
            outside_file = base / "outside.json"
            outside_file.write_text('{"schema":"sim.scenario.v1"}\n', encoding="utf-8")
            outside_dir = base / "outside_dir"
            outside_dir.mkdir()

            # Non-existent root, file-as-root, missing sim/
            missing = base / "does_not_exist"
            not_dir = base / "plain.txt"
            not_dir.write_text("hi", encoding="utf-8")
            no_sim = base / "no_sim"
            no_sim.mkdir()

            for label, bad_root in [
                ("missing_root", missing),
                ("file_as_root", not_dir),
                ("missing_sim", no_sim),
            ]:
                with self.subTest(label=label):
                    rc, report, _ = _run_cli(good, bad_root)
                    self.assertEqual(rc, 1)
                    self.assertFalse(report["ok"])
                    self.assertEqual(report["cases"], [])

            # Symlink escape cases
            symlink_builders = []
            try:
                sym_root = base / "sym_root"
                os.symlink(good, sym_root, target_is_directory=True)
                symlink_builders.append(("symlink_root", sym_root))

                sym_sim = base / "sym_sim_root"
                sym_sim.mkdir()
                os.symlink(good / "sim", sym_sim / "sim", target_is_directory=True)
                symlink_builders.append(("symlink_sim_dir", sym_sim))

                esc_file = base / "esc_file_root"
                _write_fake_sim(esc_file, {})
                os.symlink(outside_file, esc_file / "sim" / "escape.py")
                symlink_builders.append(("file_symlink_escape", esc_file))

                esc_shore = base / "esc_shore_root"
                _write_fake_sim(esc_shore, {})
                (esc_shore / "sim" / "examples" / "shore.json").unlink()
                os.symlink(outside_file, esc_shore / "sim" / "examples" / "shore.json")
                symlink_builders.append(("shore_symlink_escape", esc_shore))

                esc_dir = base / "esc_dir_root"
                _write_fake_sim(esc_dir, {})
                os.symlink(outside_dir, esc_dir / "sim" / "ext", target_is_directory=True)
                symlink_builders.append(("dir_symlink_escape", esc_dir))

                broken = base / "broken_link_root"
                _write_fake_sim(broken, {})
                os.symlink(base / "nonexistent_target", broken / "sim" / "dangling.py")
                symlink_builders.append(("broken_symlink", broken))
            except OSError as exc:
                self.skipTest(f"symlinks unavailable on this platform: {exc}")

            for label, bad_root in symlink_builders:
                with self.subTest(label=label):
                    rc, report, _ = _run_cli(good, bad_root)
                    self.assertEqual(rc, 1)
                    self.assertFalse(report["ok"])
                    self.assertEqual(report["cases"], [])
                    self.assertIn("symlink", report["error"].lower())


class RealTwoRootSmokeTests(unittest.TestCase):
    def _copy_sim_to(self, root: Path) -> None:
        shutil.copytree(
            SIM_SRC,
            root / "sim",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    def test_real_two_directory_copy_smoke_and_no_pollution(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            left = base / "left_repo"
            right = base / "right_repo"
            poison = base / "poison"
            self._copy_sim_to(left)
            self._copy_sim_to(right)
            (poison / "sim").mkdir(parents=True)
            (poison / "sim" / "__init__.py").write_text(
                'raise RuntimeError("PYTHONPATH must be ignored")\n', encoding="utf-8"
            )

            before_left = _snapshot_tree(left)
            before_right = _snapshot_tree(right)

            rc, report, stderr = _run_cli(left, right, extra_env={"PYTHONPATH": str(poison)})
            self.assertEqual(rc, 0, stderr)
            self.assertEqual(stderr, "")
            self.assertEqual(report["schema"], "sim.parity.v1")
            self.assertTrue(report["ok"])
            self.assertEqual(report["counts"], {"total": 4, "match": 4, "mismatch": 0, "error": 0})
            self.assertIsNone(report["first_divergence"])
            self.assertEqual(
                [c["name"] for c in report["cases"]],
                ["arena", "coast_2v1", "shore", "batch_verify"],
            )

            fps = set()
            for case in report["cases"]:
                self.assertEqual(case["status"], "match")
                self.assertEqual(case["left_digest"], case["right_digest"])
                self.assertEqual(len(case["left_digest"]), 64)
                self.assertIsNone(case["first_divergence"])
                if case["name"] == "batch_verify":
                    self.assertEqual(case["left_summary"]["jobs"], 8)
                    self.assertTrue(case["left_summary"]["all_match"])
                    fps.update(case["left_summary"]["fingerprints"])
                else:
                    fps.add(case["left_summary"]["fingerprint"])
            self.assertEqual(len(fps), 1)
            self.assertEqual(len(report["cases"][1]["left_summary"]["players"]), 3)

            # Verify zero temp-file or bytecode pollution in either directory.
            self.assertEqual(_snapshot_tree(left), before_left)
            self.assertEqual(_snapshot_tree(right), before_right)

    def test_real_two_directory_copy_detects_subtle_migration_divergence(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            left = base / "left_repo"
            right = base / "right_repo"
            self._copy_sim_to(left)
            self._copy_sim_to(right)

            # Mutate shore.json castle position on right: status ("timeout")
            # and winners ([]) stay identical, while deterministic combat events diverge.
            shore_file = right / "sim" / "examples" / "shore.json"
            shore_doc = json.loads(shore_file.read_text(encoding="utf-8"))
            shore_doc["units"][0]["pos"] = [25, 13]
            shore_file.write_text(json.dumps(shore_doc, indent=2) + "\n", encoding="utf-8")

            before_left = _snapshot_tree(left)
            before_right = _snapshot_tree(right)
            shore_cmd = dict((name, cmd) for name, cmd, _ in sim_parity.PROBES)["shore"]
            left_root = sim_parity.validate_root(left, "left")
            right_root = sim_parity.validate_root(right, "right")
            left_doc = sim_parity.run_probe(left_root, shore_cmd, "scenario", base, "left", 60.0)
            right_doc = sim_parity.run_probe(right_root, shore_cmd, "scenario", base, "right", 60.0)

            self.assertEqual(left_doc["status"], right_doc["status"])
            self.assertEqual(left_doc["winners"], right_doc["winners"])
            diff = sim_parity.find_first_divergence(left_doc, right_doc)
            self.assertIsNotNone(diff)
            self.assertEqual(diff["path"], "$.events.damage")
            self.assertEqual(diff["kind"], "value_mismatch")
            self.assertNotEqual(diff["left"], diff["right"])
            self.assertEqual(_snapshot_tree(left), before_left)
            self.assertEqual(_snapshot_tree(right), before_right)


if __name__ == "__main__":
    unittest.main()
