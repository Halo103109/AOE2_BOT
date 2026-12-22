"""Offline synthetic tests for tools.net_eco_verify."""
from copy import deepcopy
import math
import sys
import unittest

from tools.net_eco_verify import SEEDS, verify
from training.economy import batch, policy


def _model(b2, scale=0.0):
    return {"w1": [[scale * ((r + c) % 3 - 1) for c in range(13)] for r in range(16)],
            "b1": [scale * (r % 2) for r in range(16)],
            "w2": [[scale * ((r - c) % 3 - 1) for c in range(16)] for r in range(5)], "b2": list(b2)}


def _metrics(model, rows, col):
    losses, hits = [], 0
    for row in rows:
        p, y = policy.forward(model, row[0]), row[col]
        losses.append(-sum(yi * math.log(pi) for pi, yi in zip(p, y, strict=True) if yi > 0))
        hits += int(max(range(5), key=p.__getitem__) == max(range(5), key=y.__getitem__))
    return math.fsum(losses) / len(rows), hits / len(rows)


def _fixture(n=4, best=7):
    base = [
        ([1, 0, 0, 0, 0, 0.2, 0.3, 0.3, 0.0, 0.5, 1, 0.0, 0.1], [0.6, 0.1, 0.1, 0.1, 0.1], [0.05, 0.8, 0.05, 0.05, 0.05]),
        ([0, 1, 0, 0, 0, 0.4, 0.2, 0.4, 0.1, 0.4, 1, 0.0, 0.3], [0.5, 0.2, 0.1, 0.1, 0.1], [0.05, 0.8, 0.05, 0.05, 0.05]),
        ([0, 0, 1, 0, 0, 0.5, 0.4, 0.2, 0.2, 0.3, 1, 0.5, 0.5], [0.55, 0.15, 0.1, 0.1, 0.1], [0.05, 0.8, 0.05, 0.05, 0.05]),
        ([0, 0, 0, 1, 0, 0.7, 0.5, 0.5, 0.3, 0.2, 0, 1.0, 0.8], [0.1, 0.1, 0.6, 0.1, 0.1], [0.05, 0.8, 0.05, 0.05, 0.05]),
    ]
    valid = [base[i % 4] for i in range(n)]
    data, zero = {"schema": "ab.eco.paired-clone.v1", "train": [base[0]], "valid": valid}, _model([0.0] * 5)
    models = [deepcopy(zero) for _ in range(64)]
    models[best], models[best + 32] = _model([1.4, 0.0, 0.4, 0.0, 0.0], 0.05), _model([0.0, 2.5, 0.0, 0.0, 0.0], 0.05)
    zc, zc0, bc, bc0 = _metrics(zero, valid, 1), _metrics(zero, valid, 2), _metrics(models[best], valid, 1), _metrics(models[best + 32], valid, 2)
    losses, agrees = [zc[0]] * 32 + [zc0[0]] * 32, [zc[1]] * 32 + [zc0[1]] * 32
    losses[best], agrees[best], losses[best + 32], agrees[best + 32] = *bc, *bc0
    return data, {"job": batch.digest(data), "step": 320, "seeds": list(SEEDS), "best": best,
                  "history": [{"step": 320, "valid": losses, "agreement": agrees}], "models": models}


class TestNetEcoVerify(unittest.TestCase):
    def test_verify_valid_and_no_torch(self):
        data, result = _fixture()
        out = verify(data, result)
        self.assertNotIn("torch", sys.modules)
        self.assertEqual((out["index"], out["seed"], out["n"]), (7, SEEDS[7], 4))
        self.assertLess(out["C0"]["loss"], out["C"]["loss"])
        self.assertAlmostEqual(out["C"]["loss"], result["history"][-1]["valid"][7], places=12)
        self.assertAlmostEqual(out["C0"]["loss"], result["history"][-1]["valid"][39], places=12)
        self.assertEqual((out["C"]["accuracy"], out["C0"]["accuracy"]), (0.75, 1.0))

    def test_tolerances(self):
        data, result = _fixture(n=250)
        result["history"][-1]["valid"][7] += 9e-5
        result["history"][-1]["agreement"][39] -= 0.004
        verify(data, result)
        for key, idx, delta in (("valid", 7, 1.1e-4), ("agreement", 39, -0.002)):
            bad = deepcopy(result)
            bad["history"][-1][key][idx] += delta
            with self.assertRaises(ValueError):
                verify(data, bad)
        sd, sr = _fixture(n=4)
        sr["history"][-1]["agreement"][7] -= 0.24
        verify(sd, sr)
        sr["history"][-1]["agreement"][7] -= 0.02
        with self.assertRaises(ValueError):
            verify(sd, sr)

    def test_rejects_corrupt_artifacts(self):
        data, result = _fixture()
        for mutate in (
            lambda d, r: r.update(job="0" * 64), lambda d, r: r.update(step=280),
            lambda d, r: r["history"][-1].update(step=280), lambda d, r: r.update(seeds=list(SEEDS[:-1]) + [9999]),
            lambda d, r: r["models"].pop(), lambda d, r: r["models"][0]["w1"][0].pop(),
            lambda d, r: r["models"][12]["b2"].__setitem__(0, float("nan")),
            lambda d, r: r.update(best=0), lambda d, r: r.update(best=32),
            lambda d, r: r["models"][7]["b2"].__setitem__(0, -2.0),
            lambda d, r: r["models"][39]["b2"].__setitem__(1, -2.0),
            lambda d, r: d.update(schema="ab.eco.clone.v1"),
        ):
            d, r = deepcopy(data), deepcopy(result)
            mutate(d, r)
            with self.assertRaises(ValueError):
                verify(d, r)
