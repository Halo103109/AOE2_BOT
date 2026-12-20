"""Value-guided builder dispatch. Small synthetic cases and pinned setup smoke checks."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Rules
from training import paired_runs as io
from training.site_policy import PIN, PLAN, model, rollouts, study


class Assignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = io.read(io.ROOT / PLAN)

    def test_pin_and_disjoint_layouts(self):
        self.assertEqual(io.stamp(io.take(io.ROOT, PLAN)), PIN)
        p = deepcopy(self.plan)
        rollouts.validate(p)
        p["layouts"]["study"]["holdout"][0] = p["layouts"]["study"]["train"][1]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            rollouts.validate(p)
        q = deepcopy(self.plan)
        q["layouts"]["study"]["holdout"][0]["cutters"] = 2
        with self.assertRaisesRegex(ValueError, "seen holdout"):
            rollouts.validate(q)

    def test_no_action_oracle(self):
        p = self.plan
        layout = p["layouts"]["pilot"]["train"][0]
        for group in p["views"]:
            observations = []
            for scenario in group:
                s = rollouts.prepare(p, Rules.load(), layout, "town_center", scenario, False)
                v = s.w.observe(s.home)
                observations.append(v)
                features = model.features(v, "town_center", s.w.rules)
                self.assertEqual(
                    set(features),
                    {
                        "crew",
                        "duration_s",
                        "low_distance",
                        "high_distance",
                        "low_hp",
                        "high_hp",
                        "low_danger",
                        "high_danger",
                    },
                )
            self.assertEqual(observations, [observations[0]] * len(group))

    def test_cost_sensitive_split_and_prior_margin(self):
        p = self.plan

        def data(x, value):
            return dict(x={"low_danger": x, "crew": 2}, values=dict(lower_hp=1, keep=value, higher_hp=0))

        rows = [data(4, 12), data(4, 10), data(99, -6), data(99, -4)]
        tree = model.fit(rows, model.ACTIONS, 1, p["model"], "pilot")
        self.assertEqual(model.predict(tree, rows[0]["x"]), "keep")
        self.assertEqual(model.predict(tree, rows[-1]["x"]), "lower_hp")
        prior = model.fit([data(4, 4)] * 4, model.ACTIONS, 1, p["model"], "pilot")
        self.assertEqual(prior["action"], "lower_hp")
        blind = model.fit(rows, model.ACTIONS, 1, p["model"], "pilot", "masked")
        self.assertNotIn("feature", blind)
        candidates = model.fit_all(rows, p, "pilot")
        self.assertEqual(model.select(candidates, rows)["policy"]["depth"], 1)
        with self.assertRaisesRegex(ValueError, "trainer"):
            model.fit([dict(rows[0], assignment="secret")], model.ACTIONS, 1, p["model"], "pilot")

    def test_costs_use_actual_wood_workers_and_survival(self):
        record = dict(
            completion_s={"a": 12, "b": 10},
            status={"a": "completed", "b": "completed_lost"},
            surviving_completed=1,
            wood=10,
            loss_workers=1,
        )
        self.assertEqual(model.utility(record, 20, self.plan["credit"]), 130 + 8 + 10 - 75)
        prices = self.plan["credit"] | {"worker_lost": 100}
        self.assertEqual(model.utility(record, 20, prices), 130 + 8 + 10 - 100)

    def test_content_bound_resume(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "train" / "mini.json.gz"
            data = {"training": True}
            io.save(out, data, "source")
            self.assertEqual(io.resume(out, "source"), data)
            self.assertIsNone(io.resume(out, "source", True))
            with self.assertRaisesRegex(ValueError, "changed"):
                io.resume(out, "other")
            with self.assertRaisesRegex(ValueError, "differs"):
                io.save(out, {"training": False}, "source")
            out.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "changed"):
                io.resume(out, "source")
            for label in ("../../oops", "C:/users", "\\\\private"):
                with self.assertRaises(ValueError):
                    io.checked_path(Path(tmp), label)

    def test_notebook_has_no_outputs_and_compiles(self):
        book = io.read(io.ROOT / "training/site_policy/train.ipynb")
        cells = [c for c in book["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 4)
        for c in cells:
            self.assertFalse(c["outputs"])
            self.assertIsNone(c["execution_count"])
            compile("".join(c["source"]), "study.ipynb", "exec")
