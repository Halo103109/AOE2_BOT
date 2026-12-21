"""Replay check over sealed training examples: synthetic tiny-row & negative tests.

Remote workspaces do not hold the real sealed study archive. Synthetic fixtures
below use tiny made-up rows and explicit test pins; they are always marked
official=False and are rejected under the official sealed study pins and CLI.
"""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from training.tactical_clone import archive, frozen_policy as fp, replay_check as rc, tactics
from training.tactical_clone.learner import fit

PLAN = fp.study()
FEATURES = PLAN["features"]
FAR = fp.FAR


def observation(riders=2, workers=1, spears=0, pikes=0, tc=FAR, hp=100.0, loss=0,
                worker_range=12, spear_range=9, worker_hp=25):
    return dict(
        riders=riders, workers=workers, spears=spears, pikes=pikes,
        spears_per_rider=round(spears / max(1, riders), 4),
        worker_range=worker_range if workers and riders else FAR,
        worker_hp=worker_hp if workers else 0,
        spear_range=spear_range if spears and riders else FAR,
        tc_range=tc if riders else FAR, mean_hp=hp if riders else 0, recent_loss=loss,
    )


def synthetic_rows(seed, n=36):
    rng, rows = Random(seed), []
    for _ in range(n):
        riders = rng.randint(1, 3)
        spears = rng.choice([0, 0, 1, 2 * riders])
        workers = rng.randint(0, 1)
        x = observation(
            riders, workers, spears, rng.randint(0, spears),
            rng.choice([FAR, rng.randint(0, 300)]), rng.choice([100.0, 42.5, 8.0]),
            rng.randint(0, 50), rng.randint(0, 300), rng.randint(0, 300), rng.choice([25, 5]),
        )
        label = "withdraw" if x["spears"] or x["tc_range"] < 60 else (
            "raid" if x["workers"] else "front")
        rows.append(dict(x=x, label=label))
    return rows


def fit_pair(rows, seed=0):
    settings = dict(PLAN["learner"], max_depth=2)
    model = fit(rows, FEATURES, list(fp.ACTIONS), settings)
    labels = [r["label"] for r in rows]
    Random(seed + 999).shuffle(labels)
    shuffled = fit([dict(x=r["x"], label=y) for r, y in zip(rows, labels)],
                   FEATURES, list(fp.ACTIONS), settings)
    return model, shuffled


def write_synthetic_run(folder, rows, seed=0, *, model=None, shuffled=None):
    folder = Path(folder)
    if model is None or shuffled is None:
        m, s = fit_pair(rows, seed)
        model = model or m
        shuffled = shuffled or s
    pins = dict(examples=archive.store(folder / rc.EXAMPLES, rows))
    pins["model"] = archive.store(folder / "fit/model.json", model)
    pins["shuffled"] = archive.store(folder / "fit/shuffled.json", shuffled)
    pins["environment"] = archive.store(folder / "environment.json", dict(
        schema="tactical-clone.snapshot.v1", phase="study", revision=fp.PINS["engine"]))
    pins["lock"] = archive.store(folder / "fit/lock.json", dict(
        inputs=pins["examples"], weights=pins["model"], environment=pins["environment"],
        train=dict(shuffled_weights=pins["shuffled"])))
    return pins, model, shuffled


def cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "-E", "-S", "-m", "training.tactical_clone.replay_check", *args],
        cwd=archive.ROOT, capture_output=True, text=True, timeout=60,
    )


class ReplaySyntheticVerification(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_single_run_matches_tactics_decide_and_counts_across_seeds(self):
        for seed in range(5):
            rows = synthetic_rows(seed, n=32)
            folder = self.base / f"seed_{seed}"
            pins, model, shuffled = write_synthetic_run(folder, rows, seed)
            summary = rc.replay(folder, pins=pins)

            self.assertFalse(summary["official"])
            self.assertEqual(summary["run"], f"seed_{seed}")
            self.assertNotIn(str(self.base), json.dumps(summary))
            self.assertFalse(Path(summary["run"]).is_absolute())
            self.assertEqual(summary["digests"], pins)
            self.assertEqual(summary["rows"], len(rows))
            self.assertEqual(summary["legal_rows"], len(rows))
            self.assertEqual(summary["no_rider_rows"], 0)
            self.assertEqual(summary["decisions"], len(rows) * len(fp.POLICIES))
            self.assertEqual(summary["decide_mismatches"], 0)
            self.assertEqual(summary["illegal_actions"], 0)
            self.assertLessEqual(summary["max_score_sum_error"], rc.SCORE_TOL)

            models = dict(clone=model, shuffled=shuffled)
            expected_labels = Counter(r["label"] for r in rows)
            self.assertEqual(summary["labels"], {a: expected_labels[a] for a in fp.ACTIONS})
            for policy in fp.POLICIES:
                expected_counts = Counter(
                    tactics.decide(policy, r["x"], models.get(policy)) for r in rows
                )
                self.assertEqual(
                    summary["action_counts"][policy],
                    {a: expected_counts[a] for a in fp.ACTIONS},
                )
                self.assertEqual(sum(summary["action_counts"][policy].values()), len(rows))
                self.assertAlmostEqual(summary["score_sum_totals"][policy], len(rows), places=4)
                expected_agree = sum(
                    tactics.decide(policy, r["x"], models.get(policy)) == r["label"]
                    for r in rows
                )
                self.assertEqual(summary["label_agreement"][policy], expected_agree)

            # Re-running is deterministic.
            self.assertEqual(summary, rc.replay(folder, pins=pins))

    def test_zero_rider_row_reports_no_legal_actions(self):
        rows = synthetic_rows(11, n=25)
        model, shuffled = fit_pair(rows, seed=11)
        rows_with_zero = [*rows, dict(x=observation(riders=0, spears=2), label="withdraw")]
        folder = self.base / "zero_rider"
        pins, _, _ = write_synthetic_run(folder, rows_with_zero, model=model, shuffled=shuffled)
        summary = rc.replay(folder, pins=pins)

        self.assertEqual(summary["rows"], 26)
        self.assertEqual(summary["legal_rows"], 25)
        self.assertEqual(summary["no_rider_rows"], 1)
        self.assertEqual(summary["decisions"], 25 * len(fp.POLICIES))
        for policy in fp.POLICIES:
            self.assertEqual(sum(summary["action_counts"][policy].values()), 25)
            self.assertAlmostEqual(summary["score_sum_totals"][policy], 25.0, places=4)

    def test_compare_two_identical_and_two_different_runs(self):
        rows_a = synthetic_rows(21, n=30)
        run_a, run_b = self.base / "study_copy", self.base / "notebook_copy"
        pins_a, _, _ = write_synthetic_run(run_a, rows_a, seed=21)
        shutil.copytree(run_a, run_b)

        same = rc.compare([run_a, run_b], pins=pins_a)
        self.assertEqual(same["schema"], rc.SCHEMA)
        self.assertEqual(same["actions"], list(fp.ACTIONS))
        self.assertEqual(same["policies"], list(fp.POLICIES))
        self.assertEqual(len(same["runs"]), 2)
        self.assertEqual(same["comparison"], dict(
            runs=["study_copy", "notebook_copy"], identical=True, digests_equal=True,
            rows_equal=True, action_counts_equal=True, replay_sha256_equal=True,
            decision_diffs=0, score_diffs=0,
        ))
        self.assertNotIn(str(self.base), json.dumps(same))

        rows_c = synthetic_rows(22, n=30)
        run_c = self.base / "other_seed"
        pins_c, _, _ = write_synthetic_run(run_c, rows_c, seed=22)
        diff = rc.compare([run_a, run_c], pins=[pins_a, pins_c])
        comp = diff["comparison"]
        self.assertFalse(comp["identical"])
        self.assertFalse(comp["digests_equal"])
        self.assertTrue(comp["rows_equal"])
        self.assertFalse(comp["replay_sha256_equal"])
        self.assertGreater(comp["decision_diffs"], 0)
        self.assertGreaterEqual(comp["score_diffs"], comp["decision_diffs"])

        for bad_runs in ([], [run_a, run_b, run_c]):
            with self.assertRaisesRegex(ValueError, "one or two"):
                rc.compare(bad_runs, pins=pins_a)
        with self.assertRaisesRegex(ValueError, "pins count"):
            rc.compare([run_a, run_b], pins=[pins_a])

    def test_never_reads_diagnostics_or_holdout_files(self):
        rows = synthetic_rows(31, n=24)
        folder = self.base / "isolated"
        pins, _, _ = write_synthetic_run(folder, rows, seed=31)
        # Plant corrupted diagnostics and summary files; replay must ignore them completely.
        diag = folder / "diagnostics"
        diag.mkdir()
        (diag / "examples.json").write_bytes(b"{not valid json")
        (folder / "summary.json").write_bytes(b"{corrupt holdout scores")
        try:
            (diag / "broken.json").symlink_to(folder / "nonexistent")
        except (OSError, NotImplementedError):
            pass

        opened = []
        real_read_bytes = Path.read_bytes

        def spy_read_bytes(path_obj):
            opened.append(path_obj.resolve())
            return real_read_bytes(path_obj)

        with mock.patch.object(Path, "read_bytes", spy_read_bytes):
            summary = rc.replay(folder, pins=pins)

        self.assertEqual(summary["rows"], 24)
        run_reads = sorted(p.relative_to(folder.resolve()).as_posix()
                           for p in opened if p.is_relative_to(folder.resolve()))
        self.assertEqual(run_reads, [
            "environment.json", "fit/lock.json", "fit/model.json",
            "fit/shuffled.json", "train/examples.json",
        ])
        self.assertFalse(any("diagnostics" in str(p) or p.name == "summary.json" for p in opened))


class ReplayNegativeCases(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_missing_directory_or_examples_or_weights_raises_unavailable(self):
        with self.assertRaisesRegex(fp.Unavailable, "lacks"):
            rc.replay(self.base / "missing_run")

        rows = synthetic_rows(41, n=24)
        no_ex = self.base / "no_examples"
        pins, _, _ = write_synthetic_run(no_ex, rows, seed=41)
        (no_ex / rc.EXAMPLES).unlink()
        with self.assertRaisesRegex(fp.Unavailable, "train/examples.json") as ctx:
            rc.replay(no_ex, pins=pins)
        self.assertNotIn(str(self.base), str(ctx.exception))

        no_model = self.base / "no_model"
        pins2, _, _ = write_synthetic_run(no_model, rows, seed=41)
        (no_model / "fit/model.json").unlink()
        with self.assertRaisesRegex(fp.Unavailable, "fit/model.json"):
            rc.replay(no_model, pins=pins2)

    def test_substituted_or_tampered_examples_and_symlinks_rejected(self):
        rows = synthetic_rows(42, n=24)
        folder = self.base / "tamper"
        pins, _, _ = write_synthetic_run(folder, rows, seed=42)

        # Synthetic files never pass official pins.
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            rc.replay(folder)

        # Appending a byte breaks train/examples.json digest.
        with (folder / rc.EXAMPLES).open("ab") as handle:
            handle.write(b" ")
        with self.assertRaisesRegex(ValueError, "digest mismatch for examples.json"):
            rc.replay(folder, pins=pins)

        # Replacing train/examples.json with another valid dataset breaks digest & lock binding.
        other = self.base / "other"
        pins_other, _, _ = write_synthetic_run(other, synthetic_rows(43, n=24), seed=43)
        shutil.copyfile(other / rc.EXAMPLES, folder / rc.EXAMPLES)
        with self.assertRaisesRegex(ValueError, "digest mismatch for examples.json"):
            rc.replay(folder, pins=pins)
        bad_pins = dict(pins, examples=pins_other["examples"])
        with self.assertRaisesRegex(ValueError, "lock"):
            rc.replay(folder, pins=bad_pins)

        # Symlinked examples.json (valid and broken) are refused as non-regular files.
        sym = self.base / "symlink_run"
        shutil.copytree(other, sym)
        (sym / rc.EXAMPLES).unlink()
        try:
            (sym / rc.EXAMPLES).symlink_to(other / rc.EXAMPLES)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "regular file"):
            rc.replay(sym, pins=pins_other)

        (sym / rc.EXAMPLES).unlink()
        (sym / rc.EXAMPLES).symlink_to(self.base / "does_not_exist.json")
        with self.assertRaisesRegex(ValueError, "regular file"):
            rc.replay(sym, pins=pins_other)

    def test_bad_example_rows_and_non_directory_rejected(self):
        not_dir = self.base / "file_as_run"
        not_dir.write_text("hi", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "not a directory"):
            rc.replay(not_dir)

        good_rows = synthetic_rows(44, n=24)
        model, shuffled = fit_pair(good_rows, seed=44)
        bad_payloads = [
            ("non-empty list", []),
            ("non-empty list", dict(rows=good_rows)),
            ("valid action label", [dict(x=good_rows[0]["x"], label="charge")]),
            ("valid action label", [dict(x=good_rows[0]["x"], label="front", crew=8)]),
            ("inconsistent observation", [dict(x=dict(good_rows[0]["x"], pikes=99), label="front")]),
            ("public features", [dict(x=dict(good_rows[0]["x"], seed=123), label="front")]),
        ]
        for idx, (pattern, payload) in enumerate(bad_payloads):
            with self.subTest(idx=idx, pattern=pattern):
                folder = self.base / f"bad_{idx}"
                pins, _, _ = write_synthetic_run(folder, payload, model=model, shuffled=shuffled)
                with self.assertRaisesRegex(ValueError, pattern):
                    rc.replay(folder, pins=pins)

    def test_manifest_drift_rejected(self):
        rows = synthetic_rows(45, n=24)
        folder = self.base / "manifest_run"
        pins, _, _ = write_synthetic_run(folder, rows, seed=45)
        fake_root = self.base / "repo"
        shutil.copytree(archive.ROOT / archive.PLANS, fake_root / archive.PLANS)
        path = fake_root / archive.PLANS / "study-v1.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["examples_sha256"] = "9" * 64
        path.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "drift"):
            rc.replay(folder, pins=pins, root=fake_root)

    def test_catches_decide_mismatch_illegal_action_and_bad_scores(self):
        rows = synthetic_rows(46, n=24)
        folder = self.base / "invariants"
        pins, _, _ = write_synthetic_run(folder, rows, seed=46)
        real_query = fp.query

        def wrong_action(*args, **kwargs):
            out = real_query(*args, **kwargs)
            out["policies"]["blind"]["action"] = "withdraw"
            out["policies"]["blind"]["scores"] = [0.0, 0.0, 1.0]
            return out

        with mock.patch.object(fp, "query", wrong_action):
            with self.assertRaisesRegex(ValueError, "!= decide"):
                rc.replay(folder, pins=pins)

        def bad_score_sum(*args, **kwargs):
            out = real_query(*args, **kwargs)
            out["policies"]["manual"]["scores"] = [0.5, 0.5, 0.5]
            return out

        with mock.patch.object(fp, "query", bad_score_sum):
            with self.assertRaisesRegex(ValueError, "score sum"):
                rc.replay(folder, pins=pins)

        def bool_scores(*args, **kwargs):
            out = real_query(*args, **kwargs)
            out["policies"]["blind"]["scores"] = [True, False, False]
            return out

        with mock.patch.object(fp, "query", bool_scores):
            with self.assertRaisesRegex(ValueError, "invalid score vector"):
                rc.replay(folder, pins=pins)

        def bad_argmax(*args, **kwargs):
            out = real_query(*args, **kwargs)
            act = out["policies"]["manual"]["action"]
            scores = [0.0, 0.0, 0.0]
            scores[(fp.ACTIONS.index(act) + 1) % 3] = 1.0
            out["policies"]["manual"]["scores"] = scores
            return out

        with mock.patch.object(fp, "query", bad_argmax):
            with self.assertRaisesRegex(ValueError, "argmax"):
                rc.replay(folder, pins=pins)

        def bad_legal(*args, **kwargs):
            out = real_query(*args, **kwargs)
            out["legal"] = ["front"]
            return out

        with mock.patch.object(fp, "query", bad_legal):
            with self.assertRaisesRegex(ValueError, "legal actions"):
                rc.replay(folder, pins=pins)


class ReplayCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def _assert_no_abs_paths(self, text):
        self.assertNotIn(str(self.base), text)
        self.assertNotIn(str(archive.ROOT), text)

    def test_cli_default_missing_and_invalid_exit_codes_without_abs_paths(self):
        default = cli()
        self.assertIn(default.returncode, (0, 3), default.stderr)
        self._assert_no_abs_paths(default.stdout + default.stderr)
        parsed = json.loads(default.stdout)
        self.assertEqual(parsed["runs"][0]["run"], "build/study-inputs/tactical-clone-study-01")

        absent_a, absent_b = self.base / "absent_a", self.base / "absent_b"
        one_absent = cli("--run", str(absent_a))
        self.assertEqual(one_absent.returncode, 3, one_absent.stderr)
        self._assert_no_abs_paths(one_absent.stdout + one_absent.stderr)
        rep1 = json.loads(one_absent.stdout)
        self.assertEqual(rep1["status"], "unavailable")
        self.assertEqual(rep1["runs"][0]["run"], "absent_a")

        two_absent = cli("--run", str(absent_a), "--run", str(absent_b))
        self.assertEqual(two_absent.returncode, 3, two_absent.stderr)
        self._assert_no_abs_paths(two_absent.stdout + two_absent.stderr)
        rep2 = json.loads(two_absent.stdout)
        self.assertEqual(rep2["status"], "unavailable")
        self.assertEqual([r["run"] for r in rep2["runs"]], ["absent_a", "absent_b"])
        self.assertNotIn("comparison", rep2)

        synth = self.base / "synthetic_run"
        write_synthetic_run(synth, synthetic_rows(51, n=24), seed=51)
        bad = cli("--run", str(synth))
        self.assertEqual(bad.returncode, 1, bad.stderr)
        self._assert_no_abs_paths(bad.stdout + bad.stderr)
        rep_bad = json.loads(bad.stdout)
        self.assertEqual(rep_bad["status"], "invalid")
        self.assertEqual(rep_bad["runs"][0]["status"], "invalid")

        mixed = cli("--run", str(absent_a), "--run", str(synth))
        self.assertEqual(mixed.returncode, 1, mixed.stderr)
        self._assert_no_abs_paths(mixed.stdout + mixed.stderr)
        rep_mix = json.loads(mixed.stdout)
        self.assertEqual(rep_mix["status"], "invalid")
        self.assertEqual([r["status"] for r in rep_mix["runs"]], ["unavailable", "invalid"])

        too_many = cli("--run", str(absent_a), "--run", str(absent_b), "--run", str(synth))
        self.assertEqual(too_many.returncode, 1, too_many.stderr)
        self._assert_no_abs_paths(too_many.stdout + too_many.stderr)
        self.assertEqual(json.loads(too_many.stdout)["status"], "invalid")

    def test_cli_two_verified_runs_comparison_wiring(self):
        rows = synthetic_rows(52, n=24)
        run_a, run_b = self.base / "run_alpha", self.base / "run_beta"
        pins, _, _ = write_synthetic_run(run_a, rows, seed=52)
        shutil.copytree(run_a, run_b)

        orig_eval = rc._evaluate
        buf = StringIO()
        with mock.patch.object(rc, "_evaluate", side_effect=lambda r: orig_eval(r, pins=pins)):
            with redirect_stdout(buf):
                code = rc.main(["--run", str(run_a), "--run", str(run_b)])
        self.assertEqual(code, 0)
        text = buf.getvalue()
        self._assert_no_abs_paths(text)
        report = json.loads(text)
        self.assertEqual(report["status"], "verified")
        self.assertTrue(report["comparison"]["identical"])
        self.assertEqual(report["comparison"]["runs"], ["run_alpha", "run_beta"])
        self.assertEqual(report["comparison"]["decision_diffs"], 0)
        self.assertEqual(report["comparison"]["score_diffs"], 0)

        run_c = self.base / "run_gamma"
        pins_c, _, _ = write_synthetic_run(run_c, synthetic_rows(53, n=24), seed=53)
        pin_map = {run_a: pins, run_c: pins_c}
        buf2 = StringIO()
        with mock.patch.object(rc, "_evaluate", side_effect=lambda r: orig_eval(r, pins=pin_map[r])):
            with redirect_stdout(buf2):
                code2 = rc.main(["--run", str(run_a), "--run", str(run_c)])
        self.assertEqual(code2, 1)
        text2 = buf2.getvalue()
        self._assert_no_abs_paths(text2)
        report2 = json.loads(text2)
        self.assertEqual(report2["status"], "invalid")
        self.assertFalse(report2["comparison"]["identical"])
        self.assertGreater(report2["comparison"]["decision_diffs"], 0)


if __name__ == "__main__":
    unittest.main()
