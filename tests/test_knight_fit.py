from __future__ import annotations

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from training.knight_search import actions, arrays, evolution, fit, inputs, protocol as pr, shards
from training.tactical_clone.archive import encoded, stamp


def sample():
    # Synthetic, no student file or registered layout required.
    choices = {k: [[(t * 91 + j) % 385 for j in range(13)] for t in range(24)]
               for k in pr.plan()["search"]}
    return dict(schema="knight.fitness.v1", plan=pr.PLAN_HASH, split="smoke",
                utilities=[[-150000000 + k * j for k in range(27)] for j in range(24)],
                source="4" * 64, codes=choices)


class Fitness(unittest.TestCase):
    def test_python_and_vector_tables(self):
        cases = inputs.cases(sample(), "manual")
        pop = evolution.start(17, 32)["population"]
        reference = actions.scores(cases, pop)
        self.assertLess(max(reference), -(2 ** 31))
        batch = arrays.Batch(cases, "python")
        self.assertEqual(batch.preflight(pop), reference)

    @unittest.skipUnless(find_spec("numpy"), "NumPy is an optional scoring backend")
    def test_numpy(self):
        cases = inputs.cases(sample(), "manual")
        pop = evolution.start(29, 256)["population"]
        self.assertEqual(arrays.Batch(cases, "numpy").preflight(pop), actions.scores(cases, pop))

    def test_integer_guard_and_no_implicit_device(self):
        cases = [([384] * 13, [2**62] * 27)] * 2
        with self.assertRaisesRegex(ValueError, "overflow"):
            arrays.Batch(cases, "python")
        with self.assertRaisesRegex(ValueError, "unknown"):
            arrays.Batch(cases[:1], "automatic")
        with self.assertRaises(ValueError):
            arrays.Batch([], "python")

    def test_inputs_for_training_only(self):
        data = sample()
        inputs.validate(data, "smoke")
        for name in ("train", "validation", "final", "unknown"):
            with self.assertRaises(ValueError):
                inputs.validate(data, name)
        for key in ("train", "validation", "final"):
            with self.assertRaises(ValueError):
                inputs.validate(dict(data, split=key), key)
        original = deepcopy(data)
        data["codes"]["manual"][0][2] = 400
        with self.assertRaises(ValueError):
            inputs.validate(data, "smoke")
        with self.assertRaises(ValueError):
            inputs.validate(dict(original, experiment="extra"), "smoke")
        for key in ("validation", "final"):
            with self.assertRaises(ValueError):
                fit.schedule(key)

    def test_real_phase_boundaries_and_restart(self):
        payload = sample()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards.save(root, "smoke", "fitness", payload, study=pr.PLAN_HASH)

            def run(folder="out", **opts):
                return fit.fit(root, root / folder, "smoke", stamp(encoded(payload)),
                               "python", log=lambda msg: None, **opts)

            with self.assertRaisesRegex(ValueError, "missing checkpoint"):
                run(verify=True)
            with self.assertRaisesRegex(ValueError, "early checkpoint"):
                run(stop=3)
            self.assertIsNone(run(stop=2))
            result = run()
            self.assertEqual(result, run(verify=True))
            self.assertEqual(result, run("second"))
            self.assertEqual(len(result["winners"]), 3)
            self.assertFalse((root / "out/train").exists())
            with self.assertRaisesRegex(ValueError, "wrong training input"):
                inputs.load(root, "smoke", expected="0" * 64)

    def test_modified_scoring_history(self):
        batch = arrays.Batch(inputs.cases(sample(), "manual"), "python")
        state = evolution.start(19, 16)
        earlier = fit._continue(batch, state, 2, "manual")
        earlier["evaluations"][0]["scores"][0] += 1
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            fit._continue(batch, state, 2, "manual", earlier)


if __name__ == "__main__":
    unittest.main()
