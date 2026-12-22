"""Synthetic offline unit tests for tools.net_eco_changes."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

from tools.net_eco_changes import compare, historical_support
from training.economy import policy


def _model(b2, w1_row0=None, w2_col0=None, hidden=16):
    w1 = [list(w1_row0) if i == 0 and w1_row0 else [0.0] * 13 for i in range(hidden)]
    w2 = [[w2_col0[i] if j == 0 and w2_col0 else 0.0 for j in range(hidden)] for i in range(5)]
    return {"w1": w1, "b1": [0.0] * hidden, "w2": w2, "b2": list(b2)}


def _state(phase, tail=0.25):
    return [int(i == phase) for i in range(5)] + [tail] * 8


class TestNetEcoChanges(unittest.TestCase):
    def test_metrics_phases_ties_and_zero_prob(self):
        before = _model([1.0, 1.0, 0, 0, 0], [0, 0, 0, 1, 0] + [0] * 8, [0, 0, 0, 2.0, 0])
        after = _model([0, 1.0, 1.0, 0, 0], [0, 0, 0, 1, 0] + [0] * 8, [0, 0, 0, 2.0, 0])
        states = [_state(0, 0.1), _state(0, 0.4), _state(3, 0.7)]
        out = compare(before, after, states)
        self.assertEqual(set(out["by_phase"]), {"0", "3"})
        self.assertEqual((out["all"]["n"], out["all"]["changed"], out["all"]["before"], out["all"]["after"]),
                         (3, 2, [2, 0, 0, 1, 0], [0, 2, 0, 1, 0]))
        self.assertEqual((out["by_phase"]["0"]["n"], out["by_phase"]["0"]["before"], out["by_phase"]["0"]["after"]),
                         (2, [2, 0, 0, 0, 0], [0, 2, 0, 0, 0]))
        self.assertEqual((out["by_phase"]["3"]["n"], out["by_phase"]["3"]["changed"], out["by_phase"]["3"]["after"]),
                         (1, 0, [0, 0, 0, 1, 0]))
        p0, q0, p3, q3 = (policy.forward(m, s) for s in (states[0], states[2]) for m in (before, after))
        tv, ent = lambda p, q: 0.5 * sum(abs(a - b) for a, b in zip(p, q)), lambda d: -sum(v * math.log(v) for v in d if v > 0)
        self.assertAlmostEqual(out["by_phase"]["0"]["mean_tv"], tv(p0, q0), places=12)
        self.assertAlmostEqual(out["all"]["mean_tv"], (2 * tv(p0, q0) + tv(p3, q3)) / 3, places=12)
        self.assertAlmostEqual(out["all"]["entropy_before"], (2 * ent(p0) + ent(p3)) / 3, places=12)
        self.assertAlmostEqual(out["all"]["entropy_after"], (2 * ent(q0) + ent(q3)) / 3, places=12)
        same = compare(_model([1000.0, 0, 0, 0, 0]), _model([1000.0, 0, 0, 0, 0]), [_state(2)])
        self.assertEqual((same["all"]["changed"], same["all"]["mean_tv"], same["all"]["entropy_before"],
                          same["all"]["entropy_after"]), (0, 0.0, 0.0, 0.0))

    def test_uses_policy_forward_without_mutation(self):
        before, after, states = _model([0.5, 0, 0, 0, 0]), _model([0, 0, 0, 0, 0.5]), [_state(1), _state(4)]
        snap, seen, real_fwd = deepcopy((before, after, states)), [], policy.forward
        with patch.object(policy, "forward", side_effect=lambda m, x: (d := real_fwd(m, x), seen.append((d, list(d))))[0]) as mf:
            compare(before, after, states)
        self.assertEqual((mf.call_count, (before, after, states)), (4, snap))
        self.assertTrue(all(cur == orig for cur, orig in seen))

    def test_rejects_bad_inputs(self):
        m = _model([0.0] * 5, hidden=1)
        for bad in ([], None, [_state(0)[:-1]], [_state(0) + [0.0]], ["x"], [[0] * 13], [[1, 1] + [0] * 11],
                    [[0.5, 0.5] + [0] * 11], [[2, -1] + [0] * 11], [[True] + [0] * 12],
                    [[1, 0, 0, 0, 0, float("nan")] + [0] * 7], [[1, 0, 0, 0, 0, float("inf")] + [0] * 7],
                    [[1, 0, 0, 0, 0, "0.1"] + [0] * 7]):
            with self.assertRaises(ValueError):
                compare(m, m, bad)
        for bad in (None, {"w1": m["w1"], "b1": m["b1"], "w2": m["w2"]}, {**m, "b1": []}, {**m, "w1": [[0.0] * 12]},
                    {**m, "w2": [[0.0]] * 4}, _model([float("nan"), 0, 0, 0, 0]), _model([float("inf"), 0, 0, 0, 0]),
                    _model([True, 0, 0, 0, 0])):
            for pair in ((bad, m), (m, bad)):
                with self.assertRaises(ValueError):
                    compare(*pair, [_state(0)])

    def test_historical_support_multi_boost_ties_promotion_and_purity(self):
        # Row 0 (phase 0): tie between 0 and 2 -> smallest index 0 wins, NOT in boosted {2, 4}.
        # Row 1 (phase 3): tie between 1 and 3 -> smallest index 1 wins, IN boosted {1, 3}.
        # Row 2 (phase 2, promotion): identical mix == control -> excluded from n.
        # Row 3 (phase 1): diff == 1e-12 (not > 1e-12) -> excluded from n.
        m = _model([1.0, 0.0, 1.0, 0.0, 0.0], [0, 0, 0, 1, 0] + [0] * 8, [-1.0, 1.0, -1.0, 1.0, 0.0])
        ctrl = [0.51, 0.01, 0.46, 0.01, 0.01]
        valid = [
            [_state(0), [0.16, 0.01, 0.635, 0.01, 0.185], list(ctrl)],
            [_state(3), [0.16, 0.185, 0.46, 0.185, 0.01], list(ctrl)],
            [_state(2), list(ctrl), list(ctrl)],
            [_state(1), [0.51 - 1e-12, 0.01 + 1e-12, 0.46, 0.01, 0.01], list(ctrl)],
        ]
        snap = deepcopy((m, valid))
        got = historical_support(m, valid)
        self.assertEqual((m, valid), snap)
        p0, p1 = policy.forward(m, valid[0][0]), policy.forward(m, valid[1][0])
        self.assertEqual((got["total"], got["n"], got["top"]), (4, 2, 1))
        self.assertAlmostEqual(got["mass"], ((p0[2] + p0[4]) + (p1[1] + p1[3])) / 2, places=12)

        promo_only = [[_state(2), list(ctrl), list(ctrl)], [_state(2, 0.5), list(ctrl), list(ctrl)]]
        self.assertEqual(historical_support(m, promo_only), {"total": 2, "n": 0, "top": 0, "mass": None})

    def test_historical_support_rejects_bad_inputs(self):
        m = _model([0.0] * 5, hidden=1)
        ok_p = [0.2] * 5
        for bad_valid in (
            [], None, "x", [[_state(0), ok_p]], [[_state(0), ok_p, ok_p, ok_p]],
            [[_state(0)[:-1], ok_p, ok_p]], [[[0] * 13, ok_p, ok_p]],
            [[_state(0), [0.25] * 4, ok_p]], [[_state(0), ok_p, [0.25] * 4]],
            [[_state(0), [-0.1, 0.3, 0.3, 0.3, 0.2], ok_p]],
            [[_state(0), [0.3, 0.3, 0.3, 0.3, 0.3], ok_p]],
            [[_state(0), ok_p, [0.1, 0.1, 0.1, 0.1, 0.1]]],
            [[_state(0), [float("nan"), 0.25, 0.25, 0.25, 0.25], ok_p]],
            [[_state(0), ok_p, [True, 0.0, 0.0, 0.0, 0.0]]],
        ):
            with self.assertRaises(ValueError):
                historical_support(m, bad_valid)
        with self.assertRaises(ValueError):
            historical_support({"w1": m["w1"]}, [[_state(0), ok_p, ok_p]])
