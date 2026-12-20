"""No external cache needed. Real workbooks and trained weights remain private."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Rules
from training.worker_clone import evaluation as e
from training.worker_clone import __main__ as runner
from training.worker_clone.model import State, Label, Model, apportion, fit, folds, nearest, row_weights


def sample():
    return tuple(
        Label(State(age, n, plan), (n - x, x, 0, 0))
        for age in (1, 2)
        for n in (8, 10, 15)
        for plan, x in (("one", 1), ("two", 2))
        if (plan == "one") == (n != 10)
    )


class WorkerCloneTests(unittest.TestCase):
    def test_quota_deduplication_and_intercept(self):
        rows = [
            Label(State(1, 10, k), q)
            for k, q in (("a", (8, 2, 0, 0)), ("b", (8, 2, 0, 0)), ("c", (2, 8, 0, 0)))
        ]
        self.assertEqual(row_weights(rows), (0.25, 0.25, 0.5))
        self.assertEqual(fit(rows, 0.25, use_plan=False).predict(State(1, 10, "unknown")), (5, 5, 0, 0))
        self.assertEqual(fit(rows, 0.25, use_plan=True).predict(State(1, 10, "a"))[:2], (7, 3))
        self.assertRaises(ValueError, fit, [rows[0]] * 2, 0.25)

    def test_projected_counts_round_trip_and_held_out_anchors(self):
        self.assertEqual(apportion((2, -0.1, -0.7, 0.1), 9), (9, 0, 0, 0))
        self.assertEqual(apportion((0.25,) * 4, 5), (2, 1, 1, 1))
        self.assertRaises(ValueError, apportion, (float("nan"), 0.0, 0.0, 1.0), 7)
        self.assertRaises(ValueError, Label, State(2, 7, "a"), (3, 2, 1, 0))
        m = fit(sample(), 0.25)
        self.assertEqual(m, Model.restore(json.loads(json.dumps(asdict(m)))))
        for n in range(1, 96):
            output = m.predict(State(1, n, "unknown"))
            self.assertTrue(all(type(x) is int and x >= 0 for x in output))
            self.assertEqual(sum(output), n)
        self.assertRaises(ValueError, Model.restore, dict(asdict(m), label=1))

    def test_every_row_evaluated_once_without_shared_context(self):
        rows = (*sample(), Label(State(1, 8, "three"), (6, 2, 0, 0)))
        for name in ("context", "book"):
            seen = []
            for k, train, test in folds(rows, name):
                self.assertTrue(
                    {r.state.context for r in train}.isdisjoint(r.state.context for r in test)
                )
                if name == "book":
                    self.assertNotIn(k, fit(train, 0.25).plans)
                seen.extend(test)
            self.assertCountEqual(seen, rows)
        self.assertRaises(ValueError, list, folds(rows, "unknown"))

    def test_held_out_labels_cannot_change_predictions_for_their_own_fold(self):
        rows = sample()
        other = (Label(rows[0].state, (0, 0, 0, 8)), *rows[1:])
        for split in ("context", "book"):
            a = next(e.estimate(rows, 0.25, split))
            b = next(e.estimate(other, 0.25, split))
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[1][0][1], b[1][0][1])
            self.assertNotEqual(a[1][0][0], b[1][0][0])
        self.assertEqual(nearest(rows, State(1, 8, "one")), (7, 1, 0, 0))
        self.assertEqual(e.jobs((7, 1, 0, 0), (7, 0, 1, 0)), 1)
        self.assertEqual(e.mix((10, 10), (25, 25)), 0)
        self.assertRaises(ValueError, e.jobs, (1, 1), (1, 2))

    def test_delivery_is_measured_and_does_not_change_a_prediction(self):
        book = json.loads((runner.ROOT / "sim/openings.json").read_bytes())
        fixture = e.Fixtures(Rules.load(), book)
        s = State(1, 8, "one")
        key, delivered = fixture.evaluate(s, (7, 1, 0, 0))
        self.assertGreater(sum(delivered), 0)
        self.assertEqual(fixture.assignments["accepted"], 16)
        self.assertEqual(fixture.evaluate(State(1, 8, "two"), (7, 1, 0, 0)), (key, delivered))
        self.assertEqual(fixture.assignments["branches"], 2)
        self.assertRaises(ValueError, fixture.evaluate, s, (7, 0, 0, 0))

    def test_export_without_overwrite_and_pinned_plan(self):
        self.assertFalse(runner.settings()["eligible_for_release"])
        self.assertRaises(ValueError, runner.experiment, "../outside")
        with TemporaryDirectory() as root:
            file = Path(root) / "trace.json.gz"
            self.assertEqual(
                runner.store(file, b"text", compressed=True), runner.store(file, b"text", True, True)
            )
            self.assertRaises(FileExistsError, runner.store, file, b"different")
            self.assertRaises(ValueError, runner.store, file, b"changed", True, True)

    def test_snapshot_has_no_raw_labels_and_uses_context_as_its_unit(self):
        raw = json.loads(runner.INDEX.read_bytes())
        self.assertEqual(raw["original_ai_traces"], 0)
        self.assertEqual(raw["physical"]["branches"], 2 * raw["physical"]["matched_orientations"])
        self.assertNotIn("predictions", raw)
        self.assertNotIn("coefficients", raw)
        for name, size in (("context", raw["contexts"]), ("book", raw["books"])):
            stat = raw["tests"][name]
            self.assertEqual(stat["folds"], size)
            self.assertEqual(stat["pooled"]["rows"], raw["rows"])
            for counts in stat["pooled"]["conditioned_vs"].values():
                self.assertEqual(sum(counts.values()), raw["contexts"])
        held = raw["tests"]["book"]["pooled"]["methods"]
        self.assertGreater(held["conditioned"]["fraction"], held["default"]["fraction"])

    def test_notebook_is_output_free_and_compiles(self):
        data = json.loads((runner.HERE / "imitation.ipynb").read_bytes())
        for cell in data["cells"]:
            if cell["cell_type"] == "code":
                self.assertFalse(cell["outputs"])
                compile("".join(cell["source"]), "imitation", "exec")
