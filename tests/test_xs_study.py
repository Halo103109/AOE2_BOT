"""Offline network bridge with synthetic inputs only, no model archive needed."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import learned_controls, xs_float, xs_inputs, xs_study as study


def model():
    return dict(schema="apprentice.mlp.v1", topic="demo",
                features=["wood", "enemy_dist_ct", "missing_enemy_dist_ct", "can_build"],
                actions=["wait", "build"], mean=[0, 0, 0, 0], scale=[1, 1, 1, 1],
                w1=[[0.1, 1, -10, 1]], b1=[0], w2=[[0], [1]], b2=[0, 0])


def rows():
    return [dict(topic="demo", x=dict(wood=1, enemy_dist_ct=d), legal=menu,
                 teacher="unused", y="never-read")
            for d, menu in [(99999, ["build", "wait"]), (3, ["wait", "build"]),
                            (3, ["wait"]), (3, ["other"])]]


class NetworkAudit(unittest.TestCase):
    def test_scores_read_from_text_and_goals(self):
        m = model()
        record, src, desc = study._artifact(m)
        self.assertEqual(record["affine_parameters"], 9)
        self.assertEqual(record["normalization_constants"], 8)
        self.assertEqual(record["raw_inputs"], 2)
        self.assertEqual(record["mapping_sha256"], sha256(desc).hexdigest())
        self.assertEqual(json.loads(desc)["actions"][0], dict(goal=12600, name="wait"))
        data = rows()
        result = study._panel(m, src, data)
        self.assertEqual((result["rows"], result["matched"], result["abstained"]), (4, 3, 1))
        self.assertEqual(result["choices"], {"wait": 2, "build": 1})
        # Equal scores, higher score, only one legal, no known action.
        expected = sha256(bytes([0, 1, 0, 255])).hexdigest()
        self.assertEqual(result["reference_sha256"], expected)
        self.assertEqual(result["float32_sha256"], expected)
        self.assertGreater(result["max_abs_error"], 0)
        for row in data:
            row.pop("teacher")
            row.pop("y")
        self.assertEqual(result, study._panel(m, src, data))
        self.assertEqual(m, model())

    def test_changed_decision_is_counted(self):
        m = model()
        m.update(w2=[[0], [0]], b2=[1.0, 1.0 + 2 ** -30])
        _, src, _ = study._artifact(m)
        report = study._panel(m, src, rows()[:1])
        self.assertEqual(report["changed"], 1)
        self.assertEqual(report["near_ties"], 1)
        self.assertNotEqual(report["reference_sha256"], report["float32_sha256"])

    def test_rejects_even_unexercised_weight_and_bad_goals(self):
        m = model()
        _, src, _ = study._artifact(m)
        bad = deepcopy(m)
        bad["w1"][0][1] = -1
        _, other, _ = study._artifact(bad)
        with self.assertRaisesRegex(ValueError, "exported w1"):
            study._panel(m, other, rows()[:1])
        with self.assertRaisesRegex(ValueError, "missing rows"):
            study._panel(m, src, [])
        goals = xs_inputs.encode(m, rows()[0]["x"], rows()[0]["legal"])
        for key, value in [(12301, 99999), (12600, 0), (12700, 0), (12601, True)]:
            with self.subTest(key=key), patch.object(xs_inputs.Encoder, "encode",
                                                    return_value={**goals, key: value}):
                with self.assertRaisesRegex(ValueError, "Goal mismatch"):
                    study._panel(m, src, rows()[:1])

    def test_raw_suffix_must_supply_the_very_same_observation(self):
        m = model()
        _, src, _ = study._artifact(m)
        for before, after in [
            (b"xsSetGoal(12300, xsGetGoal(12801));", b"xsSetGoal(12300, xsGetGoal(12800));"),
            (b"xsSetGoal(12701, 2);", b"xsSetGoal(12701, 1);"),
            (b"xsSetGoal(12601, -1);", b"xsSetGoal(12601, 0);"),
            (b"abPredict();", b"abPredict();\n        abPredict();"),
        ]:
            with self.subTest(text=before):
                self.assertIn(before, src)
                with self.assertRaises(ValueError):
                    study._panel(m, src.replace(before, after), rows())

    def test_research_files_are_local_and_non_overwriting(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "research"
            files = {"a.xs": b"aaa", "b.xs": b"bbb"}
            study._export(folder, files)
            study._export(folder, files)
            with self.assertRaises(FileExistsError):
                study._export(folder, {"c.xs": b"ccc", "b.xs": b"xxx"})
            self.assertEqual((folder / "b.xs").read_bytes(), b"bbb")
            self.assertFalse((folder / "c.xs").exists())
            with self.assertRaises(ValueError):
                study._export(folder, {"../escape.xs": b"abc"})
            with patch.object(study, "reproduce", return_value=({}, files)), \
                    patch("argparse.ArgumentParser.error", side_effect=SystemExit), \
                    patch.object(study, "_export") as writer:
                with self.assertRaises(SystemExit):
                    study.main(["--controls", root, "--camp", root, "--battle", root,
                                "--export-dir", root])
                writer.assert_not_called()

    def test_locked_results_cover_all_selected_models_and_rows(self):
        table = json.loads(study.CHECKS.read_bytes())
        runs = json.loads(learned_controls.GPU_PATH.read_bytes())["verified"]
        selection = json.loads(learned_controls.RESULTS_PATH.read_bytes())
        self.assertEqual(table["controls"], selection["controls"])
        self.assertEqual(set(table["networks"]), set(learned_controls.TOPICS))
        total = 0
        for topic, net in table["networks"].items():
            self.assertEqual(net["run"], selection["models"][topic])
            self.assertEqual(net["model_sha256"], runs[net["run"]]["model"])
            self.assertEqual(net["inputs"], sum(net["features"].values()))
            self.assertEqual(net["feature_reads"], net["inputs"])
            self.assertEqual(net["expanded_feature_reads"], net["inputs"] * net["hidden"])
            self.assertLess(net["xs_bytes"], net["expanded_bytes"])
            self.assertEqual(set(net["splits"]), {"train", "validation", "final"})
            for audit in net["splits"].values():
                self.assertEqual(audit["rows"], audit["matched"])
                self.assertEqual(audit["reference_sha256"], audit["float32_sha256"])
                total += audit["rows"]
                self.assertEqual(sum(audit["choices"].values()), audit["rows"])
        self.assertEqual(sum(net["rejected_frames"] for net in table["networks"].values()), 192)
        self.assertEqual(total, 45053)
        self.assertEqual(total, table["totals"]["matched"])
        self.assertEqual(table["near_tie_margin"], xs_float.NEAR_TIE_MARGIN)
