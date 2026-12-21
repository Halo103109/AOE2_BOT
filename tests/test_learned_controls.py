"""Unit tests for tools.learned_controls provenance and integrity verification."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import learned_controls as lc
from training.apprentice import baselines, batch_data as bd, compact, tree


def _synthetic_spec(topic: str, offset: int) -> dict:
    actions = ["none", "immediate", "delayed"] if topic in ("E03", "E04") else ["guard", "attack", "retreat"]
    rows = [
        {
            "topic": topic,
            "x": {"score": n + offset},
            "legal": list(actions),
            "label": actions[0] if n < 4 else actions[1],
            "group": f"{topic}:{n}",
        }
        for n in range(8)
    ]
    full_tree = tree.fit(rows, max_depth=3, min_leaf=1)
    student_net = {
        "schema": "apprentice.mlp.v1",
        "topic": topic,
        "features": ["score"],
        "actions": list(actions),
        "mean": [3.5 + offset],
        "scale": [1.0],
        "w1": [[1.0]],
        "b1": [0.0],
        "w2": [[0.0], [2.0], [0.0]],
        "b2": [1.0, 0.0, 0.0],
    }
    return {
        "topic": topic,
        "student": student_net,
        "tree": compact.compile_tree(full_tree, max_nodes=15),
        "full_tree": full_tree,
        "mask": baselines.fit(rows),
    }


def _write_fixture(root: Path, specs: dict[str, dict] | None = None):
    controls_dir = root / "controls"
    meta_dir = root / "meta"
    controls_dir.mkdir(exist_ok=True)
    meta_dir.mkdir(exist_ok=True)

    if specs is None:
        specs = {topic: _synthetic_spec(topic, idx) for idx, topic in enumerate(lc.TOPICS)}

    selected = {topic: f"{topic}-17" for topic in lc.TOPICS}
    receipt_models = {}
    verified = {}
    for topic in lc.TOPICS:
        spec = specs[topic]
        (controls_dir / f"{topic}.json").write_bytes(bd.raw(spec))
        receipt_models[topic] = bd.digest(spec)
        verified[selected[topic]] = {
            "topic": topic,
            "model": bd.digest(spec["student"]),
        }

    plan_digest = "1" * 64
    receipt = {
        "schema": "apprentice.execution.v1",
        "plan": plan_digest,
        "models": receipt_models,
    }
    (controls_dir / "receipt.json").write_bytes(bd.raw(receipt))

    results = {
        "schema": "apprentice.results.v1",
        "plan": plan_digest,
        "controls": bd.digest(receipt),
        "models": selected,
    }
    gpu = {
        "schema": "apprentice.t4.receipt.v1",
        "selected": selected,
        "verified": verified,
    }
    results_path = meta_dir / "apprentice-results-v1.json"
    gpu_path = meta_dir / "apprentice-gpu-v1.json"
    results_path.write_bytes(bd.raw(results))
    gpu_path.write_bytes(bd.raw(gpu))
    return controls_dir, results_path, gpu_path, specs, receipt, results, gpu


class LearnedControlsTest(unittest.TestCase):
    def test_tracked_experiment_metadata_is_strict_and_consistent(self):
        results = lc._read_json(lc.RESULTS_PATH)
        gpu = lc._read_json(lc.GPU_PATH)
        self.assertEqual(set(results["models"]), set(lc.TOPICS))
        self.assertEqual(results["models"], gpu["selected"])
        self.assertEqual(len(results["controls"]), 64)
        for topic, model_id in results["models"].items():
            record = gpu["verified"][model_id]
            self.assertEqual(record["topic"], topic)
            self.assertEqual(len(record["model"]), 64)

    def test_load_controls_valid_bundle_ignores_unrelated_files(self):
        with TemporaryDirectory() as tmp:
            controls_dir, results_path, gpu_path, specs, *_ = _write_fixture(Path(tmp))
            # An unrelated invalid file must never be opened or parsed.
            (controls_dir / "unrelated.json").write_text("{not valid json", encoding="utf-8")

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                loaded = lc.load_controls(controls_dir)

            self.assertEqual(tuple(loaded), lc.TOPICS)
            for topic in lc.TOPICS:
                self.assertEqual(set(loaded[topic]), lc.SPEC_KEYS)
                self.assertEqual(loaded[topic], specs[topic])

    def test_rejects_receipt_digest_mismatch(self):
        with TemporaryDirectory() as tmp:
            controls_dir, results_path, gpu_path, _, receipt, *_ = _write_fixture(Path(tmp))
            tampered = deepcopy(receipt)
            tampered["plan"] = "2" * 64
            (controls_dir / "receipt.json").write_bytes(bd.raw(tampered))

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaisesRegex(ValueError, "receipt digest mismatch"):
                    lc.load_controls(controls_dir)

    def test_rejects_spec_digest_mismatch_and_swapped_topic_files(self):
        with TemporaryDirectory() as tmp:
            controls_dir, results_path, gpu_path, specs, *_ = _write_fixture(Path(tmp))
            tampered = deepcopy(specs["cavalry"])
            tampered["student"]["b2"][0] = 9.0
            (controls_dir / "cavalry.json").write_bytes(bd.raw(tampered))

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaisesRegex(ValueError, "cavalry: spec digest mismatch"):
                    lc.load_controls(controls_dir)

            # Restore cavalry and swap E03/E04 files.
            (controls_dir / "cavalry.json").write_bytes(bd.raw(specs["cavalry"]))
            (controls_dir / "E03.json").write_bytes(bd.raw(specs["E04"]))
            (controls_dir / "E04.json").write_bytes(bd.raw(specs["E03"]))
            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaisesRegex(ValueError, "E03: spec topic mismatch"):
                    lc.load_controls(controls_dir)

    def test_rejects_student_digest_mismatch_against_gpu_verified(self):
        with TemporaryDirectory() as tmp:
            controls_dir, results_path, gpu_path, specs, receipt, results, _ = _write_fixture(Path(tmp))
            altered = deepcopy(specs["siege"])
            altered["student"]["b2"][0] = 4.25
            (controls_dir / "siege.json").write_bytes(bd.raw(altered))
            receipt["models"]["siege"] = bd.digest(altered)
            (controls_dir / "receipt.json").write_bytes(bd.raw(receipt))
            results["controls"] = bd.digest(receipt)
            results_path.write_bytes(bd.raw(results))

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaisesRegex(ValueError, "siege: student digest mismatch"):
                    lc.load_controls(controls_dir)

    def test_rejects_missing_spec_field_or_component_topic_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = {topic: _synthetic_spec(topic, idx) for idx, topic in enumerate(lc.TOPICS)}
            specs["E03"].pop("mask")
            controls_dir, results_path, gpu_path, *_ = _write_fixture(root, specs)

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaisesRegex(ValueError, "E03: unexpected control bundle fields"):
                    lc.load_controls(controls_dir)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = {topic: _synthetic_spec(topic, idx) for idx, topic in enumerate(lc.TOPICS)}
            specs["naval"]["tree"]["topic"] = "siege"
            controls_dir, results_path, gpu_path, *_ = _write_fixture(root, specs)

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaisesRegex(ValueError, "naval: component topic mismatch"):
                    lc.load_controls(controls_dir)

    def test_rejects_duplicate_json_keys(self):
        with TemporaryDirectory() as tmp:
            controls_dir, results_path, gpu_path, *_ = _write_fixture(Path(tmp))
            raw_receipt = (controls_dir / "receipt.json").read_text(encoding="utf-8")
            dup_receipt = raw_receipt[:-1] + ',"plan":"' + ("1" * 64) + '"}'
            (controls_dir / "receipt.json").write_text(dup_receipt, encoding="utf-8")

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                    lc.load_controls(controls_dir)

        with TemporaryDirectory() as tmp:
            controls_dir, results_path, gpu_path, *_ = _write_fixture(Path(tmp))
            raw_spec = (controls_dir / "E04.json").read_text(encoding="utf-8")
            dup_spec = raw_spec.replace('"topic":"E04"', '"topic":"E04","topic":"E04"', 1)
            (controls_dir / "E04.json").write_text(dup_spec, encoding="utf-8")

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                    lc.load_controls(controls_dir)

    def test_rejects_non_finite_json_numbers(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e500"):
            with self.subTest(token=token), TemporaryDirectory() as tmp:
                controls_dir, results_path, gpu_path, *_ = _write_fixture(Path(tmp))
                raw_spec = (controls_dir / "E03.json").read_text(encoding="utf-8")
                bad_spec = raw_spec.replace("[1.0,0.0,0.0]", f"[{token},0.0,0.0]", 1)
                self.assertNotEqual(raw_spec, bad_spec)
                (controls_dir / "E03.json").write_text(bad_spec, encoding="utf-8")

                with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                    with self.assertRaisesRegex(ValueError, "non-finite JSON number"):
                        lc.load_controls(controls_dir)

    def test_rejects_missing_file_invalid_folder_and_symlinks(self):
        with self.assertRaises(TypeError):
            lc.load_controls(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lc.load_controls("")  # type: ignore[arg-type]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            controls_dir, results_path, gpu_path, *_ = _write_fixture(root)
            (controls_dir / "naval.json").unlink()

            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaises(FileNotFoundError):
                    lc.load_controls(controls_dir)

            # Symlinked folder and symlinked topic file must be rejected.
            link_dir = root / "controls-link"
            try:
                link_dir.symlink_to(controls_dir, target_is_directory=True)
            except OSError:
                return
            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaises(ValueError):
                    lc.load_controls(link_dir)

            real_naval = root / "naval-outside.json"
            real_naval.write_text("{}", encoding="utf-8")
            (controls_dir / "naval.json").symlink_to(real_naval)
            with patch.object(lc, "RESULTS_PATH", results_path), patch.object(lc, "GPU_PATH", gpu_path):
                with self.assertRaises(ValueError):
                    lc.load_controls(controls_dir)


if __name__ == "__main__":
    unittest.main()
