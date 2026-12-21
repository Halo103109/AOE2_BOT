"""Synthetic offline tests for the paired candidate-vs-baseline comparison."""
from __future__ import annotations

import random
import time
import unittest

from training.apprentice.paired import compare


def synthetic(n_groups: int, per_group: int, n_metrics: int, seed: int = 3):
    """Deterministic synthetic rows: per-group effect plus per-row noise, some negative."""
    rng = random.Random(seed)
    groups, cand, base = [], [], []
    for g in range(n_groups):
        effect = rng.uniform(-2.0, 3.0)
        for _ in range(per_group):
            b = {f"m{k}": rng.uniform(-50.0, 50.0) for k in range(n_metrics)}
            c = {key: v + effect * (k + 1) + rng.gauss(0.0, 1.0) for k, (key, v) in enumerate(b.items())}
            groups.append(f"layout-{g:03d}")
            cand.append(c)
            base.append(b)
    return groups, cand, base


class ComparePositiveTest(unittest.TestCase):
    def test_hand_computed_layout_weighting(self):
        # Layout A has three rows, layout B one: each layout weighs 1/2.
        groups = ["A", "A", "A", "B"]
        cand = [{"kills": 3, "food": 10}, {"kills": 5, "food": 20}, {"kills": 4, "food": 30}, {"kills": 0, "food": -4}]
        base = [{"kills": 1, "food": 10}, {"kills": 1, "food": 20}, {"kills": 1, "food": 30}, {"kills": 2, "food": -4}]
        out = compare(groups, cand, base, seed=5, draws=500)
        self.assertEqual((out["groups"], out["rows"], out["seed"], out["draws"]), (2, 4, 5, 500))
        self.assertEqual(sorted(out["metrics"]), ["food", "kills"])
        kills = out["metrics"]["kills"]
        self.assertEqual(kills["candidate"], (4.0 + 0.0) / 2)
        self.assertEqual(kills["baseline"], (1.0 + 2.0) / 2)
        self.assertEqual(kills["delta"], (3.0 + -2.0) / 2)
        self.assertEqual((kills["positive"], kills["negative"], kills["tied"]), (1, 1, 0))
        # With 2 groups the resampled mean is one of -2, 0.5, 3.
        self.assertTrue(-2.0 <= kills["lo"] <= kills["delta"] <= kills["hi"] <= 3.0)
        food = out["metrics"]["food"]
        self.assertEqual((food["candidate"], food["baseline"], food["delta"]), ((20.0 + -4.0) / 2, 8.0, 0.0))
        self.assertEqual((food["lo"], food["hi"]), (0.0, 0.0))
        self.assertEqual((food["positive"], food["negative"], food["tied"]), (0, 0, 2))

    def test_variants_are_averaged_before_resampling(self):
        split = compare(["A", "A", "B", "C"], [{"x": 1}, {"x": 3}, {"x": 5}, {"x": -1}], [{"x": 0}] * 4, draws=300)
        merged = compare(["A", "B", "C"], [{"x": 2}, {"x": 5}, {"x": -1}], [{"x": 0}] * 3, draws=300)
        self.assertEqual(split["metrics"], merged["metrics"])
        self.assertEqual((split["rows"], merged["rows"]), (4, 3))

    def test_constant_delta_gives_degenerate_interval(self):
        groups, cand, base = synthetic(6, 2, 1)
        cand = [{"m0": b["m0"] + 2.5} for b in base]
        m = compare(groups, cand, base, draws=200)["metrics"]["m0"]
        self.assertAlmostEqual(m["delta"], 2.5, places=12)
        self.assertAlmostEqual(m["lo"], 2.5, places=12)
        self.assertAlmostEqual(m["hi"], 2.5, places=12)
        self.assertEqual((m["positive"], m["negative"], m["tied"]), (6, 0, 0))

    def test_same_resamples_for_all_metrics(self):
        groups, cand, base = synthetic(12, 2, 1)
        for c, b in zip(cand, base):
            c["double"] = 2 * c["m0"]
            b["double"] = 2 * b["m0"]
        out = compare(groups, cand, base, seed=11, draws=400)["metrics"]
        # Scaling by 2 is exact in binary floating point, so only a shared
        # resample set can make the intervals match exactly.
        for key in ("delta", "lo", "hi"):
            self.assertEqual(out["double"][key], 2 * out["m0"][key])

    def test_row_order_and_global_random_do_not_matter(self):
        groups, cand, base = synthetic(40, 3, 4)
        random.seed(123)
        state = random.getstate()
        ref = compare(groups, cand, base, seed=9, draws=500)
        self.assertEqual(random.getstate(), state)
        order = list(range(len(groups)))
        random.Random(1).shuffle(order)
        random.seed(999)
        shuffled = compare([groups[i] for i in order], [cand[i] for i in order], [base[i] for i in order], seed=9, draws=500)
        self.assertEqual(ref, shuffled)
        self.assertEqual(ref, compare(tuple(groups), tuple(cand), tuple(base), seed=9, draws=500))
        renamed = {g: f"z{g}" for g in set(groups)}  # same sorted order, different ids
        self.assertEqual(ref["metrics"], compare([renamed[g] for g in groups], cand, base, seed=9, draws=500)["metrics"])

    def test_seed_changes_interval_but_not_point_estimates(self):
        groups, cand, base = synthetic(30, 2, 2)
        a = compare(groups, cand, base, seed=1, draws=500)["metrics"]
        b = compare(groups, cand, base, seed=2, draws=500)["metrics"]
        for m in a:
            for key in ("candidate", "baseline", "delta", "positive", "negative", "tied"):
                self.assertEqual(a[m][key], b[m][key])
        self.assertNotEqual([(a[m]["lo"], a[m]["hi"]) for m in a], [(b[m]["lo"], b[m]["hi"]) for m in b])

    def test_swapping_sides_mirrors_the_result(self):
        groups, cand, base = synthetic(25, 2, 3)
        fwd = compare(groups, cand, base, seed=4, draws=800)["metrics"]
        rev = compare(groups, base, cand, seed=4, draws=800)["metrics"]
        for m in fwd:
            self.assertEqual(rev[m]["candidate"], fwd[m]["baseline"])
            self.assertEqual(rev[m]["delta"], -fwd[m]["delta"])
            self.assertAlmostEqual(rev[m]["lo"], -fwd[m]["hi"], places=9)
            self.assertAlmostEqual(rev[m]["hi"], -fwd[m]["lo"], places=9)
            self.assertEqual((rev[m]["positive"], rev[m]["negative"], rev[m]["tied"]),
                             (fwd[m]["negative"], fwd[m]["positive"], fwd[m]["tied"]))

    def test_interval_tracks_true_effect(self):
        # m1 carries twice the per-layout effect (mean +1 over layouts), so its
        # interval should sit above zero with 60 layouts.
        groups, cand, base = synthetic(60, 2, 2, seed=8)
        out = compare(groups, cand, base, draws=1000)["metrics"]
        for m in out.values():
            self.assertLessEqual(m["lo"], m["delta"])
            self.assertLessEqual(m["delta"], m["hi"])
            self.assertEqual(m["positive"] + m["negative"] + m["tied"], 60)
        self.assertGreater(out["m1"]["lo"], 0.0)

    def test_large_input_is_fast(self):
        groups, cand, base = synthetic(100, 4, 10)
        start = time.perf_counter()
        out = compare(groups, cand, base)
        elapsed = time.perf_counter() - start
        self.assertEqual((out["groups"], out["rows"], out["draws"], len(out["metrics"])), (100, 400, 2000, 10))
        self.assertLess(elapsed, 10.0)


class CompareNegativeTest(unittest.TestCase):
    def setUp(self):
        self.groups = ["A", "B"]
        self.cand = [{"x": 1.0, "y": -2}, {"x": 0.5, "y": 3}]
        self.base = [{"x": 0.0, "y": 1}, {"x": 0.5, "y": 3}]

    def assertRejected(self, groups=None, cand=None, base=None, **kw):
        with self.assertRaises(ValueError):
            compare(self.groups if groups is None else groups,
                    self.cand if cand is None else cand,
                    self.base if base is None else base, **kw)

    def test_baseline_fixture_is_valid(self):
        self.assertEqual(compare(self.groups, self.cand, self.base)["groups"], 2)

    def test_fewer_than_two_groups_rejected(self):
        self.assertRejected(groups=["A", "A"])
        self.assertRejected(groups=["A"], cand=self.cand[:1], base=self.base[:1])

    def test_container_and_length_errors(self):
        self.assertRejected(groups=[], cand=[], base=[])
        self.assertRejected(groups="AB")
        self.assertRejected(cand=iter(self.cand))
        self.assertRejected(base={"x": 1})
        self.assertRejected(cand=self.cand[:1])
        self.assertRejected(base=self.base + [{"x": 1, "y": 1}])

    def test_group_id_errors(self):
        for bad in ("", "  ", None, 3, ("A",)):
            self.assertRejected(groups=["A", bad])

    def test_row_errors(self):
        for bad in ({}, None, [("x", 1)], {"x": 1}, {"x": 1, "y": 1, "z": 1}, {"x": 1, "z": 1}):
            self.assertRejected(cand=[self.cand[0], bad])
            self.assertRejected(base=[self.base[0], bad])
        self.assertRejected(cand=[{"x": 1, "y": 1, 2: 1}, self.cand[1]])
        self.assertRejected(cand=[{"x": 1, "y": 1, "": 1}, self.cand[1]])

    def test_value_errors(self):
        for bad in (True, False, float("nan"), float("inf"), -float("inf"), 10 ** 400, "1", None, [1]):
            self.assertRejected(cand=[{"x": bad, "y": 1}, self.cand[1]])
            self.assertRejected(base=[self.base[0], {"x": 1, "y": bad}])

    def test_seed_and_draw_errors(self):
        for bad in (True, 1.0, "17", None):
            self.assertRejected(seed=bad)
            self.assertRejected(draws=bad)
        self.assertRejected(draws=0)
        self.assertRejected(draws=-5)
        self.assertEqual(compare(self.groups, self.cand, self.base, seed=-3, draws=1)["draws"], 1)


if __name__ == "__main__":
    unittest.main()
