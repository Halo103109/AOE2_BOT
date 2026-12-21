from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.apprentice import execution as ex, one_step, tree


def fixture():
    rows = [dict(topic="E03", x={"n": n}, legal=["none", "immediate", "delayed"],
                 label="none" if n < 4 else "immediate", group=f"x:{n}") for n in range(8)]
    full = tree.fit(rows, max_depth=3, min_leaf=1)
    net = dict(topic="E03", schema="apprentice.mlp.v1", features=["n"],
               actions=["none", "immediate", "delayed"], mean=[3], scale=[1],
               w1=[[1]], b1=[0], w2=[[0],[2],[0]], b2=[1,0,0])
    return dict(topic="E03", student=net, full_tree=full, tree=ex.compact.compile_tree(full),
                mask=ex.baselines.fit(rows)), rows


class Execution(unittest.TestCase):
    def test_inference_does_not_call_teacher(self):
        spec, rows = fixture()
        with patch.object(ex.doctrine, "advise", ex.disabled):
            policies = ex.bind(spec)
            for row in rows:
                args = ("E03", row["x"], row["legal"])
                self.assertEqual(policies["student"](*args), row["label"])
                self.assertEqual(policies["tree"](*args), row["label"])
                self.assertEqual(policies["rule"](*args), "none")
                for choose in policies.values():
                    self.assertIn(choose(*args), row["legal"])
            with self.assertRaisesRegex(ValueError, "trained"):
                policies["student"]("E03", {"n": 5}, ["new"])

    def test_projection_is_double_checked(self):
        spec, rows = fixture()
        policy = ex.bind(spec)["tree"]
        with patch.object(tree, "predict", return_value="unknown"):
            with self.assertRaisesRegex(ValueError, "integer tree"):
                policy("E03", rows[0]["x"], rows[0]["legal"])

    def test_bad_fingerprint_stops_read(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ex.write(root / "receipt.json", dict(plan="changed"))
            ex.write(root / "train.json", [])
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                ex.read_controls(root, "siege")
            with self.assertRaisesRegex(ValueError, "panel digest"):
                ex.get_rows(root, "E03", "train")
            with self.assertRaisesRegex(ValueError, "bad panel"):
                ex.get_rows(root, "E03", "../train")

    def test_choices_commitment_excludes_labels(self):
        spec, rows = fixture()
        with TemporaryDirectory() as directory, patch.object(ex, "read_controls", return_value=spec):
            outputs = []
            for index in (0, 1):
                altered = deepcopy(rows)
                if index:
                    for r in altered:
                        r["label"] = "delayed"
                dest = Path(directory) / str(index)
                dest.mkdir()
                with patch.object(ex, "get_rows", return_value=altered):
                    outputs.append(one_step._choices((None, "lock", None, None, "E03", "validation", dest)))
            self.assertEqual(*outputs)

    def test_disabled_hook_and_safety_scope(self):
        with self.assertRaises(AssertionError):
            ex.disabled()
        self.assertFalse(ex.PLAN["deployment"])
        self.assertEqual(ex.PLAN["environment"], "uncalibrated_sim")
        self.assertEqual(ex.PLAN["split_order"], ["validation", "final"])
        self.assertEqual(len(ex.PLAN["skills"]), 9)
        self.assertEqual(ex.bd.digest(ex.GPU), ex.PLAN["receipt"])
        self.assertEqual(ex.GPU["identity"]["plan"], ex.bd.digest(ex.bd.plan()))
