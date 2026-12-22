"""Unit tests for tools.net_branch_gain."""

from __future__ import annotations

import copy
from decimal import Decimal
from fractions import Fraction
import json
import math
import random
import unittest

from tools.net_branch_gain import SCHEMA, summarize


def sample_rows() -> list[dict[str, object]]:
    return [
        {"group": "seed-1", "gain": 10.0, "take": True},   # never=10, always=0, oracle=10
        {"group": "seed-2", "gain": -6.0, "take": False},  # never=4/3, always=4/3, oracle=2
        {"group": "seed-2", "gain": 4.0, "take": True},
        {"group": "seed-2", "gain": 2.0, "take": False},
        {"group": "seed-3", "gain": -4.0, "take": True},   # never=-2, always=-4, oracle=4
        {"group": "seed-3", "gain": 8.0, "take": False},
        {"group": "seed-4", "gain": 6.0, "take": True},    # never=6, always=0, oracle=6
    ]


class SummarizeTest(unittest.TestCase):
    def test_equal_group_means_counts_and_bootstrap_reference(self) -> None:
        rows = sample_rows()
        snapshot = copy.deepcopy(rows)
        state_before = random.getstate()
        out = summarize(rows, seed=75, draws=200)
        self.assertEqual(rows, snapshot)
        self.assertEqual(random.getstate(), state_before)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        self.assertEqual(out["schema"], SCHEMA)
        self.assertIs(out["evaluation_only"], True)
        self.assertEqual((out["seed"], out["draws"]), (75, 200))
        self.assertEqual((out["orders"], out["groups"], out["changes"]), (7, 4, 4))
        gn = [10.0, 4.0 / 3.0, -2.0, 6.0]
        ga = [0.0, 4.0 / 3.0, -4.0, 0.0]
        self.assertAlmostEqual(out["vs_never"]["mean"], sum(gn) / 4.0)
        self.assertAlmostEqual(out["vs_always"]["mean"], sum(ga) / 4.0)
        self.assertAlmostEqual(out["lookahead_upper_bound"], (10.0 + 2.0 + 4.0 + 6.0) / 4.0)

        rng = random.Random(75)
        bn, ba = [], []
        for _ in range(200):
            idx = [rng.randrange(4) for _ in range(4)]
            bn.append(math.fsum(gn[i] for i in idx) / 4.0)
            ba.append(math.fsum(ga[i] for i in idx) / 4.0)
        for key, series in (("vs_never", bn), ("vs_always", ba)):
            series.sort()
            for slot, q in ((0, 0.025), (1, 0.975)):
                pos = 199 * q
                lo = math.floor(pos)
                exp = series[lo] + (pos - lo) * (series[lo + 1] - series[lo])
                self.assertAlmostEqual(out[key]["ci95"][slot], exp, places=12)

    def test_order_invariance_defaults_and_generator_input(self) -> None:
        rows = sample_rows()
        base = summarize(rows)
        self.assertEqual((base["seed"], base["draws"]), (75, 2000))
        self.assertEqual(base, summarize(list(reversed(copy.deepcopy(rows)))))
        shuffled = [rows[5], rows[1], rows[6], rows[0], rows[4], rows[2], rows[3]]
        self.assertEqual(base, summarize(r for r in shuffled))
        alt = summarize(rows, seed=76, draws=15)
        self.assertEqual(alt["vs_never"]["mean"], base["vs_never"]["mean"])
        self.assertNotEqual(alt["vs_never"]["ci95"], summarize(rows, seed=75, draws=15)["vs_never"]["ci95"])

    def test_constant_oracle_and_single_group_edges(self) -> None:
        rows = sample_rows()
        never = summarize([{**r, "take": False} for r in rows], draws=50)
        always = summarize([{**r, "take": True} for r in rows], draws=50)
        oracle = summarize([{**r, "take": r["gain"] > 0} for r in rows], draws=50)
        self.assertEqual(never["changes"], 0)
        self.assertEqual(never["vs_never"], {"mean": 0.0, "ci95": [0.0, 0.0]})
        self.assertEqual(always["changes"], 7)
        self.assertEqual(always["vs_always"], {"mean": 0.0, "ci95": [0.0, 0.0]})
        self.assertAlmostEqual(never["vs_always"]["mean"], -always["vs_never"]["mean"])
        self.assertAlmostEqual(oracle["vs_never"]["mean"], oracle["lookahead_upper_bound"])

        one = summarize([{"group": "only", "gain": -0.0, "take": False},
                         {"group": "only", "gain": Fraction(3, 2), "take": True}])
        self.assertEqual((one["orders"], one["groups"], one["changes"]), (2, 1, 1))
        self.assertEqual(one["vs_never"], {"mean": 0.75, "ci95": None})
        self.assertEqual(one["vs_always"], {"mean": 0.0, "ci95": None})
        self.assertEqual(math.copysign(1.0, one["vs_always"]["mean"]), 1.0)
        self.assertEqual(one["lookahead_upper_bound"], 0.75)

    def test_paired_coupling_and_extreme_finite_gains(self) -> None:
        coupled = [
            {"group": "a", "gain": 5, "take": True}, {"group": "b", "gain": 5, "take": False},
            {"group": "c", "gain": 5, "take": True}, {"group": "c", "gain": 5, "take": False},
        ]
        out = summarize(coupled, seed=9, draws=300)
        for i in (0, 1):
            self.assertAlmostEqual(out["vs_never"]["ci95"][i] - out["vs_always"]["ci95"][i], 5.0, places=12)

        huge = [{"group": "a", "gain": 1e308, "take": True}, {"group": "a", "gain": 1e308, "take": True},
                {"group": "b", "gain": -1e308, "take": True}]
        res = summarize(huge, seed=3, draws=20)
        self.assertEqual(res["vs_never"]["mean"], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in res["vs_never"]["ci95"]))
        single_draw = summarize(coupled, seed=9, draws=1)
        self.assertEqual(single_draw["vs_never"]["ci95"][0], single_draw["vs_never"]["ci95"][1])

    def test_rejects_empty_illegal_and_non_finite(self) -> None:
        valid = sample_rows()
        with self.assertRaises(TypeError):
            summarize(valid, 75)  # type: ignore[misc]
        for bad_rows in ([], (), (x for x in ()), None, "abc", b"abc", {"group": "a"}):
            with self.subTest(bad_rows=bad_rows), self.assertRaises(ValueError):
                summarize(bad_rows)  # type: ignore[arg-type]
        for bad_row in (None, "row", [], {"group": "a", "gain": 1.0}, {"group": "a", "take": True}):
            with self.subTest(bad_row=bad_row), self.assertRaises(ValueError):
                summarize([bad_row])  # type: ignore[list-item]
        for key, val in (("group", ""), ("group", "   "), ("group", 7), ("group", None),
                         ("gain", math.nan), ("gain", math.inf), ("gain", -math.inf),
                         ("gain", 10**400), ("gain", True), ("gain", "1.0"), ("gain", Decimal("1.0")),
                         ("gain", 1 + 0j), ("take", 1), ("take", 0), ("take", "true"), ("take", None)):
            with self.subTest(key=key, val=val), self.assertRaises(ValueError):
                summarize([{"group": "g1", "gain": 1.0, "take": True, key: val}])
        for kw in ({"seed": True}, {"seed": 1.5}, {"seed": "75"},
                   {"draws": 0}, {"draws": -5}, {"draws": True}, {"draws": 2.0}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                summarize(valid, **kw)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
