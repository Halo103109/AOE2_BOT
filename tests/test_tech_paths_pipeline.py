"""Offline CLI, checkpoint resume, bad-archive rejection, catalog, and notebook tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from training.tech_paths import runner
from training.tech_paths.__main__ import build_parser

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "training/tech_paths/tech_paths.ipynb"
DOC = ROOT / "docs/tech-paths.md"
# Fields that name the checkpoint chain, not the trained result. A pause at a
# non-aligned epoch (e.g. 10) legitimately changes them; nothing else may differ.
PROVENANCE = {"model.json": {"final_checkpoint_sha256"}, "evaluations.json": {"model_sha256"},
              "metrics.json": {"model_sha256"}, "failures.json": {"model_sha256"}}


def run_cli(*args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-E", "-S", "-B", "-m", "training.tech_paths", *args]
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)


def synthetic_local_catalog(path: Path, *, extra_wood_discount: float = 0.9) -> Path:
    """Create a small synthetic sim.rules.v1 ruleset in a temp dir for --catalog tests."""
    doc = {
        "schema": "sim.rules.v1",
        "label": "synthetic-local-test-catalog",
        "extends": "reference",
        "types": {
            "swordsman": {
                "hp": 55,
                "attack": 7,
                "armor": 1,
                "shield": 1,
                "speed": 0.9,
                "age": 2,
                "producer": "barracks",
                "requires": ["weapons_drill"],
                "cost": [60, 0, 20, 0],
                "seconds": 21,
            },
            "cavalier": {
                "hp": 120,
                "speed": 1.35,
                "attack": 12,
                "armor": 2,
                "shield": 2,
                "radius": 0.38,
                "group": "cavalry",
                "age": 4,
                "producer": "stable",
                "requires": ["cavalier_line"],
                "cost": [60, 0, 75, 0],
                "seconds": 30,
                "reload": 1.8,
                "windup": 0.4,
            },
        },
        "techs": {
            "feudal": {
                "requires": [],
                "requires_any": ["mill", "lumber_camp", "mining_camp", "barracks", "dock"],
                "min_required": 2,
            },
            "castle_age": {
                "requires": [],
                "requires_any": ["stable", "range", "market", "smith"],
                "min_required": 2,
            },
            "imperial": {
                "requires": [],
                "requires_any": ["workshop", "market"],
                "min_required": 2,
                "bypass_any": ["castle"],
            },
            "weapons_drill": {
                "producer": "barracks",
                "age": 2,
                "seconds": 40,
                "cost": [100, 0, 40, 0],
                "convert": ["militia", "swordsman"],
            },
            "cavalier_line": {
                "producer": "stable",
                "age": 4,
                "seconds": 100,
                "cost": [300, 0, 300, 0],
                "convert": ["knight", "cavalier"],
            },
        },
        "civilizations": {
            "franks": {
                "effects": [
                    {"targets": ["barracks"], "cost": {"wood": extra_wood_discount}},
                ],
            },
        },
    }
    path.write_text(json.dumps(doc), encoding="utf8")
    return path


class TechPathsPipelineTests(unittest.TestCase):
    def test_smoke_cli_train_verify_repeatability_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            run_a = Path(tmp) / "smoke-a"
            run_b = Path(tmp) / "smoke-b"

            p1 = run_cli("train", "--smoke", "--output", str(run_a))
            self.assertEqual(p1.returncode, 0, p1.stderr)
            out1 = json.loads(p1.stdout)
            self.assertEqual(out1["status"], "complete")
            self.assertTrue(out1["smoke"])
            self.assertTrue(out1["disclaimers"]["static_only"])
            self.assertTrue(out1["disclaimers"]["legality_is_not_win_rate"])
            self.assertFalse(out1["disclaimers"]["eligible_for_release"])

            # Default must refuse to overwrite an existing run directory.
            p_dup = run_cli("train", "--smoke", "--output", str(run_a))
            self.assertNotEqual(p_dup.returncode, 0)
            self.assertIn("refusing to overwrite", p_dup.stderr)

            # Verify works both with and without --smoke flag.
            p_v1 = run_cli("verify", "--smoke", "--output", str(run_a))
            self.assertEqual(p_v1.returncode, 0, p_v1.stderr)
            v1 = json.loads(p_v1.stdout)
            self.assertTrue(v1["verified"] and v1["uninterrupted_match"])

            p_v2 = run_cli("verify", "--output", str(run_a))
            self.assertEqual(p_v2.returncode, 0, p_v2.stderr)

            # Second independent smoke run reproduces all deterministic artifacts byte-for-byte.
            p2 = run_cli("train", "--smoke", "--output", str(run_b))
            self.assertEqual(p2.returncode, 0, p2.stderr)
            manifest_a = json.loads((run_a / "manifest.json").read_bytes())
            manifest_b = json.loads((run_b / "manifest.json").read_bytes())
            self.assertEqual(manifest_a["files"], manifest_b["files"])
            self.assertIn("source/training/tech_paths/tech_paths.ipynb", manifest_a["files"])

            # Check metrics report completion rates, costs, and failure counts cleanly.
            metrics = json.loads((run_a / "metrics.json").read_bytes())
            failures = json.loads((run_a / "failures.json").read_bytes())
            held_f = metrics["splits"]["held"]["feasible"]
            for m in ("cheap", "near", "learned", "teacher"):
                self.assertIn("completion_rate", held_f["methods"][m])
                self.assertIn("mean_excess", held_f["methods"][m])
            for ref in ("cheap", "near", "teacher"):
                self.assertIn(ref, held_f["learned_vs"])
            learned_stats = held_f["methods"]["learned"]
            self.assertEqual(
                failures["held"]["counts"]["suboptimal_learned"],
                learned_stats["completed"] - learned_stats["path_optimal"],
            )

    def test_checkpoint_pause_and_resume_reproduces_uninterrupted_run(self):
        with TemporaryDirectory() as tmp:
            full_dir = Path(tmp) / "full"
            aligned_dir = Path(tmp) / "aligned-resume"
            custom_dir = Path(tmp) / "custom-resume"

            runner.train(full_dir, smoke=True)

            # Aligned pause at epoch 16, confirm held/model not created before finish, then resume.
            partial = runner.train(aligned_dir, smoke=True, stop_epoch=16)
            self.assertEqual(partial["status"], "partial")
            self.assertEqual(partial["epoch"], 16)
            for forbidden in runner.FINAL_FILES:
                self.assertFalse((aligned_dir / forbidden).exists())

            # Partial archive must be rejected by verify.
            with self.assertRaisesRegex(ValueError, "incomplete"):
                runner.verify(aligned_dir, smoke=True)

            # Resume from epoch 16 to 32.
            resumed = runner.train(aligned_dir, smoke=True, resume=True)
            self.assertEqual(resumed["status"], "complete")
            self.assertTrue(runner.verify(aligned_dir, smoke=True)["verified"])

            # Aligned resume must match uninterrupted run byte-for-byte on every file.
            m_full = json.loads((full_dir / "manifest.json").read_bytes())
            m_aligned = json.loads((aligned_dir / "manifest.json").read_bytes())
            self.assertEqual(m_full, m_aligned)
            for rel in m_full["files"]:
                self.assertEqual((full_dir / rel).read_bytes(), (aligned_dir / rel).read_bytes())

            # Non-aligned pause at epoch 10, resume to 32 -> same final model, evaluations, metrics, failures.
            runner.train(custom_dir, smoke=True, stop_epoch=10)
            runner.train(custom_dir, smoke=True, resume=True)
            v_custom = runner.verify(custom_dir, smoke=True)
            self.assertTrue(v_custom["verified"] and v_custom["uninterrupted_match"])
            for rel, keys in PROVENANCE.items():
                a = json.loads((full_dir / rel).read_bytes())
                b = json.loads((custom_dir / rel).read_bytes())
                self.assertEqual(set(a), set(b))
                self.assertLessEqual({k for k in a if a[k] != b[k]}, keys, rel)
                self.assertEqual({k: v for k, v in a.items() if k not in keys},
                                 {k: v for k, v in b.items() if k not in keys}, rel)
            full_model = json.loads((full_dir / "model.json").read_bytes())
            custom_model = json.loads((custom_dir / "model.json").read_bytes())
            self.assertEqual(full_model["weights"], custom_model["weights"])
            self.assertEqual(full_model["loss_log"], custom_model["loss_log"])

    def test_bad_archive_rejection_and_no_script_execution(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)

            def fresh_smoke(name: str, stop_epoch=None) -> Path:
                d = base / name
                runner.train(d, smoke=True, stop_epoch=stop_epoch)
                return d

            # 1. Corrupt JSON in manifest.
            d1 = fresh_smoke("corrupt-json")
            (d1 / "manifest.json").write_bytes(b"{not valid json")
            with self.assertRaisesRegex(ValueError, "corrupt JSON"):
                runner.verify(d1)

            # 2. Non-canonical formatting rejected.
            d2 = fresh_smoke("non-canonical")
            (d2 / "model.json").write_bytes((d2 / "model.json").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                runner.verify(d2)

            # 3. NaN weight injected (even if manifest checksum is rewritten).
            d3 = fresh_smoke("nan-weight")
            ck3 = json.loads((d3 / "checkpoints/epoch-008.json").read_bytes())
            ck3["weights"][0] = float("nan")
            bad_ckpt = (json.dumps(ck3, sort_keys=True, separators=(",", ":")) + "\n").encode("utf8")
            self.assertIn(b"NaN", bad_ckpt)
            (d3 / "checkpoints/epoch-008.json").write_bytes(bad_ckpt)
            m3 = json.loads((d3 / "manifest.json").read_bytes())
            m3["files"]["checkpoints/epoch-008.json"] = runner.digest(bad_ckpt)
            m3["checkpoints"][0]["sha256"] = runner.digest(bad_ckpt)
            runner.replace_json(d3 / "manifest.json", m3)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                runner.verify(d3)

            # 4. Self-consistent tampered model.json (checksums rewritten) still caught by independent replay.
            d4 = fresh_smoke("tampered-model")
            model4 = json.loads((d4 / "model.json").read_bytes())
            model4["weights"][0] = 9.5
            raw_m4 = runner.encode(model4)
            (d4 / "model.json").write_bytes(raw_m4)
            m4 = json.loads((d4 / "manifest.json").read_bytes())
            m4["files"]["model.json"] = runner.digest(raw_m4)
            runner.replace_json(d4 / "manifest.json", m4)
            with self.assertRaisesRegex(ValueError, "model.json differs"):
                runner.verify(d4)

            # 5. Extra unexpected file in archive.
            d5 = fresh_smoke("extra-file")
            (d5 / "rogue.txt").write_text("hi", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                runner.verify(d5)

            # 6. Missing file in archive.
            d6 = fresh_smoke("missing-file")
            (d6 / "failures.json").unlink()
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                runner.verify(d6)

            # 7. Broken checkpoint chain (previous_sha256 altered + self sha updated + manifest updated).
            d7 = fresh_smoke("broken-chain", stop_epoch=16)
            ck16 = json.loads((d7 / "checkpoints/epoch-016.json").read_bytes())
            ck16["previous_sha256"] = "0" * 64
            body = {k: v for k, v in ck16.items() if k != "sha256"}
            ck16["sha256"] = runner.digest(runner.encode(body))
            raw_ck16 = runner.encode(ck16)
            (d7 / "checkpoints/epoch-016.json").write_bytes(raw_ck16)
            m7 = json.loads((d7 / "manifest.json").read_bytes())
            m7["files"]["checkpoints/epoch-016.json"] = runner.digest(raw_ck16)
            m7["checkpoints"][1]["sha256"] = runner.digest(raw_ck16)
            runner.replace_json(d7 / "manifest.json", m7)
            with self.assertRaisesRegex(ValueError, "broken checkpoint chain"):
                runner.train(d7, smoke=True, resume=True)

            # 8. Premature held/queries.json in partial archive rejected on resume.
            d8 = fresh_smoke("premature-held", stop_epoch=8)
            raw_fake = runner.encode({"premature": True})
            (d8 / "held").mkdir(exist_ok=True)
            (d8 / "held/queries.json").write_bytes(raw_fake)
            m8 = json.loads((d8 / "manifest.json").read_bytes())
            m8["files"]["held/queries.json"] = runner.digest(raw_fake)
            runner.replace_json(d8 / "manifest.json", m8)
            with self.assertRaisesRegex(ValueError, "partial archive"):
                runner.train(d8, smoke=True, resume=True)

            # 9. Tampered script in source/ must be rejected WITHOUT executing it.
            d9 = fresh_smoke("malicious-source")
            sentinel = base / "should_never_exist.txt"
            payload = f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('pwned')\n".encode("utf8")
            (d9 / "source/training/tech_paths/solver.py").write_bytes(payload)
            m9 = json.loads((d9 / "manifest.json").read_bytes())
            m9["files"]["source/training/tech_paths/solver.py"] = runner.digest(payload)
            runner.replace_json(d9 / "manifest.json", m9)
            with self.assertRaisesRegex(ValueError, "archived source differs"):
                runner.verify(d9)
            self.assertFalse(sentinel.exists())

            # 10. Path traversal in manifest rejected.
            d10 = fresh_smoke("path-traversal")
            m10 = json.loads((d10 / "manifest.json").read_bytes())
            m10["files"]["../escape.json"] = "0" * 64
            runner.replace_json(d10 / "manifest.json", m10)
            with self.assertRaises(ValueError):
                runner.verify(d10)

            # 11. Symlink inside archive rejected.
            d11 = fresh_smoke("symlink-in-archive")
            target = base / "outside.txt"
            target.write_text("x", encoding="utf8")
            try:
                os.symlink(target, d11 / "link.txt")
            except (OSError, NotImplementedError):
                pass  # e.g. Windows without symlink privilege: nothing to reject
            else:
                with self.assertRaisesRegex(ValueError, "symlink"):
                    runner.verify(d11)

            # 12. Resume on already-complete run or rewind stop_epoch rejected.
            d12 = fresh_smoke("complete-no-resume")
            with self.assertRaisesRegex(ValueError, "already complete"):
                runner.train(d12, smoke=True, resume=True)

            d13 = fresh_smoke("no-rewind", stop_epoch=16)
            with self.assertRaisesRegex(ValueError, "invalid --stop-epoch"):
                runner.train(d13, smoke=True, resume=True, stop_epoch=8)

    def test_resume_replays_checkpoints_and_rejects_forged_weights(self):
        """A checkpoint with altered weights and every hash rewritten must not be resumed."""
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "forged"
            runner.train(d, smoke=True, stop_epoch=16)
            rel = "checkpoints/epoch-016.json"
            ck = json.loads((d / rel).read_bytes())
            ck["weights"][0] += 0.5
            body = {k: v for k, v in ck.items() if k != "sha256"}
            ck["sha256"] = runner.digest(runner.encode(body))
            raw = runner.encode(ck)
            (d / rel).write_bytes(raw)
            m = json.loads((d / "manifest.json").read_bytes())
            m["files"][rel] = runner.digest(raw)
            m["checkpoints"][1]["sha256"] = runner.digest(raw)
            runner.replace_json(d / "manifest.json", m)
            with self.assertRaisesRegex(ValueError, "replayed checkpoint differs"):
                runner.train(d, smoke=True, resume=True)
            self.assertFalse((d / "model.json").exists())
            self.assertFalse((d / "checkpoints/epoch-024.json").exists())

    def test_interrupted_runs_resume_from_last_recorded_checkpoint(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            full = base / "full"
            runner.train(full, smoke=True)
            m_full = json.loads((full / "manifest.json").read_bytes())

            # Killed during training after the first checkpoint was recorded.
            crashed = base / "crash-training"
            real = runner.ranker.optimize
            calls = []

            def flaky(*args, **kwargs):
                calls.append(1)
                if len(calls) == 2:
                    raise KeyboardInterrupt("simulated interruption")
                return real(*args, **kwargs)

            with mock.patch.object(runner.ranker, "optimize", flaky):
                with self.assertRaises(KeyboardInterrupt):
                    runner.train(crashed, smoke=True)
            partial = json.loads((crashed / "manifest.json").read_bytes())
            self.assertEqual((partial["status"], partial["epoch"]), ("partial", 8))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                runner.verify(crashed, smoke=True)
            runner.train(crashed, smoke=True, resume=True)
            self.assertEqual(json.loads((crashed / "manifest.json").read_bytes()), m_full)
            for rel in m_full["files"]:
                self.assertEqual((full / rel).read_bytes(), (crashed / rel).read_bytes(), rel)

            # Killed after the last checkpoint but before any final file was written.
            before_final = base / "crash-before-final"
            with mock.patch.object(runner, "_finalize_outputs", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    runner.train(before_final, smoke=True)
            partial = json.loads((before_final / "manifest.json").read_bytes())
            self.assertEqual((partial["status"], partial["epoch"]), ("partial", 32))
            with self.assertRaisesRegex(ValueError, "invalid --stop-epoch"):
                runner.train(before_final, smoke=True, resume=True, stop_epoch=16)
            runner.train(before_final, smoke=True, resume=True)
            self.assertTrue(runner.verify(before_final, smoke=True)["verified"])
            for rel in m_full["files"]:
                self.assertEqual((full / rel).read_bytes(), (before_final / rel).read_bytes(), rel)

            # Killed half-way through writing final files: undeclared outputs are refused.
            mid_final = base / "crash-mid-final"
            with mock.patch.object(runner, "evaluate_split", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    runner.train(mid_final, smoke=True)
            self.assertTrue((mid_final / "model.json").exists())
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                runner.train(mid_final, smoke=True, resume=True)

    def test_documented_commands_parse_and_cover_required_topics(self):
        text = DOC.read_text(encoding="utf8")
        commands = [line.strip() for line in text.splitlines()
                    if line.strip().startswith("python3 -E -S -B -m training.tech_paths ")]
        self.assertGreaterEqual(len(commands), 6)
        parser = build_parser()
        seen = set()
        for line in commands:
            argv = shlex.split(line)[6:]
            args = parser.parse_args(argv)
            seen.add((args.command, args.smoke, args.catalog is not None,
                      getattr(args, "resume", False)))
        self.assertIn(("train", True, False, False), seen)
        self.assertIn(("verify", True, False, False), seen)
        self.assertIn(("train", False, True, False), seen)
        self.assertIn(("verify", False, True, False), seen)
        self.assertTrue(any(c == "train" and r for c, _, _, r in seen))
        for needle in ("build/study-inputs", "sim/standard.json", "--catalog", "--resume",
                       "--stop-epoch", "tech_paths.ipynb", "manifest.json", "failures.json",
                       "test_tech_paths"):
            self.assertIn(needle, text)

    def test_optional_catalog_isolation_and_fingerprint_binding(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            cat_a = synthetic_local_catalog(base / "private_secret_catalog_a.json", extra_wood_discount=0.9)
            cat_b = synthetic_local_catalog(base / "private_secret_catalog_b.json", extra_wood_discount=0.8)
            out_local = base / "with-local"
            out_std = base / "std-only"

            p_train = run_cli("train", "--smoke", "--output", str(out_local), "--catalog", str(cat_a))
            self.assertEqual(p_train.returncode, 0, p_train.stderr)
            res = json.loads(p_train.stdout)
            self.assertEqual(sorted(res["rules_fingerprints"]), ["local", "standard"])

            # Verify must pass with the exact same catalog.
            p_ver = run_cli("verify", "--smoke", "--output", str(out_local), "--catalog", str(cat_a))
            self.assertEqual(p_ver.returncode, 0, p_ver.stderr)

            # Raw catalog path and private catalog filename must NOT leak into saved JSON files.
            for rel in ("environment.json", "rules.json", "plan.json", "manifest.json", "metrics.json"):
                text = (out_local / rel).read_text(encoding="utf8")
                self.assertNotIn("private_secret_catalog_a", text)

            # Missing catalog or different catalog fingerprint must be rejected.
            with self.assertRaisesRegex(ValueError, "rules metadata|fingerprint"):
                runner.verify(out_local, smoke=True)
            with self.assertRaisesRegex(ValueError, "rules metadata|fingerprint"):
                runner.verify(out_local, smoke=True, catalog=cat_b)

            # Unexpected catalog passed to a standard-only archive must be rejected.
            runner.train(out_std, smoke=True)
            with self.assertRaisesRegex(ValueError, "rules metadata|fingerprint"):
                runner.verify(out_std, smoke=True, catalog=cat_a)

    def test_notebook_clean_compiles_and_executes_offline(self):
        book = json.loads(NOTEBOOK.read_bytes())
        code_cells = [c for c in book["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 4)
        for cell in code_cells:
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            src = "".join(cell["source"])
            compile(src, NOTEBOOK.name, "exec")
            self.assertNotIn("urllib", src)
            self.assertNotIn("requests", src)
            self.assertNotIn("torch", src)
            self.assertNotIn("cuda", src)

        # Execute all notebook cells against a temporary output path to verify end-to-end reuse.
        with TemporaryDirectory() as tmp:
            ns = {}
            for idx, cell in enumerate(code_cells):
                src = "".join(cell["source"])
                if idx == 0:
                    src = src.replace(
                        'out = root / "build/study-inputs" / RUN',
                        f"out = Path({str(Path(tmp) / 'nb-smoke')!r})",
                    )
                exec(compile(src, f"{NOTEBOOK.name}#cell-{idx}", "exec"), ns)
            self.assertTrue(ns["check"]["verified"])
            self.assertTrue(ns["check"]["uninterrupted_match"])

    def test_sim_remains_decoupled_from_training(self):
        for py in (ROOT / "sim").rglob("*.py"):
            text = py.read_text(encoding="utf8")
            self.assertNotIn("import training", text, f"{py} must not import training")
            self.assertNotIn("from training", text, f"{py} must not import training")


if __name__ == "__main__":
    unittest.main()
