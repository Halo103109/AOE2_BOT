"""Synthetic tests for training/apprentice/oracle.py; pure stdlib, no torch or numpy."""
from __future__ import annotations

import ast
from copy import deepcopy
from math import log
from pathlib import Path
from random import Random
import unittest

from training.apprentice.oracle import evaluate

KEYS = ("w1", "b1", "w2", "b2")


def model(w1, b1, w2, b2, features=("food",), actions=("hold", "push"), mean=None, scale=None):
    f = len(features)
    return dict(schema="apprentice.mlp.v1", topic="tempo", features=list(features),
                actions=list(actions), mean=mean or [0] * f, scale=scale or [1] * f,
                w1=w1, b1=b1, w2=w2, b2=b2)


def row(label, legal=("hold", "push"), group="g0", **x):
    return dict(topic="tempo", group=group, x=x or {"food": 3}, legal=list(legal), label=label)


def flat(grad):
    return [v for k in KEYS for e in grad[k] for v in (e if isinstance(e, list) else [e])]


def synthetic(seed, f=3, h=4, actions=("hold", "push", "raid", "wall"), n=6):
    rng = Random(seed)
    names = ["food", "wood", "gold", "stone"][:f]
    u = lambda: round(rng.uniform(-1.5, 1.5), 3)
    m = model([[u() for _ in names] for _ in range(h)], [u() for _ in range(h)],
              [[u() for _ in range(h)] for _ in actions], [u() for _ in actions],
              names, actions, [u() for _ in names], [round(rng.uniform(0.5, 3), 3) for _ in names])
    rows = []
    for i in range(n):
        legal = rng.sample(actions, rng.randint(2, len(actions)))
        rows.append(row(rng.choice(legal), legal, f"g{i % 2}",
                        **{k: rng.randint(-5, 9) for k in names}))
    return m, rows


def margin(m, rows):
    """Smallest |pre-activation| over rows, to keep finite differences off relu kinks."""
    out = []
    for r in rows:
        z = [(r["x"][k] - mu) / s for k, mu, s in zip(m["features"], m["mean"], m["scale"])]
        out += [abs(sum(w * v for w, v in zip(wr, z)) + b) for wr, b in zip(m["w1"], m["b1"])]
    return min(out)


class HandComputed(unittest.TestCase):
    def test_one_row_by_hand(self):
        # z = (3-1)/2 = 1; pre = 2*1-1 = 1; logits = [0, ln 3]; softmax = [1/4, 3/4].
        m = model([[2]], [-1], [[0], [log(3)]], [0, 0], mean=[1], scale=[2])
        out = evaluate(m, [row("hold")])
        self.assertAlmostEqual(out["loss"], log(4), places=12)
        g = out["gradient"]
        self.assertAlmostEqual(g["w2"][0][0], -0.75, places=12)
        self.assertAlmostEqual(g["w2"][1][0], 0.75, places=12)
        self.assertEqual(len(g["b2"]), 2)
        self.assertAlmostEqual(g["b2"][0], -0.75, places=12)
        self.assertAlmostEqual(g["b1"][0], 0.75 * log(3), places=12)
        self.assertAlmostEqual(g["w1"][0][0], 0.75 * log(3), places=12)

    def test_mean_over_rows(self):
        m, rows = synthetic(5)
        parts = [evaluate(m, [r]) for r in rows]
        out = evaluate(m, rows)
        self.assertAlmostEqual(out["loss"], sum(p["loss"] for p in parts) / len(rows), places=12)
        for a, *bs in zip(flat(out["gradient"]), *(flat(p["gradient"]) for p in parts)):
            self.assertAlmostEqual(a, sum(bs) / len(rows), places=12)

    def test_stable_logsumexp(self):
        m = model([[1]], [0], [[0], [0]], [1000, 1000 + log(3)])
        self.assertAlmostEqual(evaluate(m, [row("hold")])["loss"], log(4), places=9)

    def test_equal_large_legal_logits(self):
        m = model([[1]], [0], [[0], [0]], [1e25, 1e25])
        self.assertAlmostEqual(evaluate(m, [row("hold")])["loss"], log(2), places=12)

    def test_relu_zero_has_zero_gradient(self):
        m = model([[0]], [0], [[1], [-1]], [0, 0])
        g = evaluate(m, [row("hold")])["gradient"]
        self.assertEqual((g["w1"], g["b1"]), ([[0.0]], [0.0]))
        self.assertEqual(g["w2"], [[0.0], [0.0]])
        self.assertNotEqual(g["b2"], [0.0, 0.0])


class FiniteDifference(unittest.TestCase):
    def test_matches_central_differences(self):
        step = 1e-6
        for seed in range(4):
            m, rows = synthetic(seed, f=1 + seed % 3, h=2 + seed, n=3 + seed)
            self.assertGreater(margin(m, rows), 1e-3, seed)
            grad = evaluate(m, rows)["gradient"]
            for key in KEYS:
                for i, entry in enumerate(m[key]):
                    for j in range(len(entry) if isinstance(entry, list) else 1):
                        def at(delta):
                            p = deepcopy(m)
                            if isinstance(entry, list):
                                p[key][i][j] += delta
                            else:
                                p[key][i] += delta
                            return evaluate(p, rows)["loss"]
                        num = (at(step) - at(-step)) / (2 * step)
                        ana = grad[key][i][j] if isinstance(entry, list) else grad[key][i]
                        self.assertAlmostEqual(ana, num, delta=1e-6, msg=(seed, key, i, j))


class Legality(unittest.TestCase):
    def test_huge_illegal_logit_is_ignored(self):
        base, rows = synthetic(7, actions=("hold", "push", "raid"))
        for r in rows:  # make "raid" illegal everywhere
            r["legal"] = [a for a in r["legal"] if a != "raid"]
            r["label"] = r["label"] if r["label"] in r["legal"] else r["legal"][0]
        big = deepcopy(base)
        big["actions"].append("wall")
        big["w2"].append([1e300] * len(big["b1"]))
        big["b2"].append(1e300)
        big["w2"][2] = [-1e300] * len(big["b1"])
        a, b = evaluate(base, rows), evaluate(big, rows)
        self.assertEqual(b["loss"], a["loss"])
        self.assertEqual(b["gradient"]["w2"][:2], a["gradient"]["w2"][:2])
        self.assertEqual(b["gradient"]["w2"][2:], [[0.0] * len(big["b1"])] * 2)
        self.assertEqual(b["gradient"]["b2"][2:], [0.0, 0.0])
        self.assertEqual((b["gradient"]["w1"], b["gradient"]["b1"]),
                         (a["gradient"]["w1"], a["gradient"]["b1"]))

    def test_single_legal_action(self):
        m, _ = synthetic(3)
        out = evaluate(m, [row("raid", ("raid",), food=1, wood=2, gold=0)])
        self.assertEqual(out["loss"], 0.0)
        self.assertTrue(all(v == 0 for v in flat(out["gradient"])))

    def test_action_and_row_permutation(self):
        m, rows = synthetic(11)
        out = evaluate(m, rows)
        order = [2, 0, 3, 1]
        p = deepcopy(m)
        for key in ("actions", "w2", "b2"):
            p[key] = [m[key][i] for i in order]
        perm = evaluate(p, rows[::-1])
        self.assertAlmostEqual(perm["loss"], out["loss"], places=12)
        unpermuted = dict(perm["gradient"], w2=[None] * 4, b2=[None] * 4)
        for pos, i in enumerate(order):
            unpermuted["w2"][i] = perm["gradient"]["w2"][pos]
            unpermuted["b2"][i] = perm["gradient"]["b2"][pos]
        for x, y in zip(flat(unpermuted), flat(out["gradient"]), strict=True):
            self.assertAlmostEqual(x, y, places=12)


class Inputs(unittest.TestCase):
    def test_shapes_types_and_no_mutation(self):
        m, rows = synthetic(2, f=2, h=3)
        before = deepcopy((m, rows))
        out = evaluate(m, rows)
        self.assertEqual(deepcopy((m, rows)), before)
        self.assertIs(type(out["loss"]), float)
        self.assertEqual(set(out["gradient"]), set(KEYS))
        for key in KEYS:
            self.assertEqual(len(out["gradient"][key]), len(m[key]))
            if key.startswith("w"):
                self.assertEqual([len(r) for r in out["gradient"][key]], [len(r) for r in m[key]])
        self.assertTrue(all(type(v) is float for v in flat(out["gradient"])))

    def test_rejects_invalid_inputs(self):
        m, rows = synthetic(1)
        bad_models = [
            dict(m, schema="apprentice.mlp.v0"), dict(m, topic=""),
            dict(m, features=["food", "food", "gold"]), dict(m, actions=[]),
            dict(m, scale=[1, 0, 1]), dict(m, mean=[0, 0]), dict(m, b2=[True, 0, 0, 0]),
            dict(m, w1=[]), dict(m, w1=[r[:-1] for r in m["w1"]]), dict(m, w2=m["w2"][:-1]),
            dict(m, b1=m["b1"] + [0]), dict(m, b2=[float("nan"), 0, 0, 0]),
        ]
        for bad in bad_models:
            with self.assertRaises(ValueError, msg=bad):
                evaluate(bad, rows)
        bad_rows = [
            [], [dict(rows[0], topic="other")], [dict(rows[0], x={"food": 1})],
            [dict(rows[0], legal=["fly"], label="fly")], [dict(rows[0], label="nope")],
        ]
        for bad in bad_rows:
            with self.assertRaises(ValueError, msg=bad):
                evaluate(m, bad)

    def test_stdlib_only(self):
        src = Path(__file__).resolve().parents[1] / "training/apprentice/oracle.py"
        mods = {n.module for n in ast.walk(ast.parse(src.read_text())) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(ast.parse(src.read_text())) if isinstance(n, ast.Import)
                 for a in n.names}
        self.assertEqual(mods, {"__future__", "math", "metrics"})


if __name__ == "__main__":
    unittest.main()
