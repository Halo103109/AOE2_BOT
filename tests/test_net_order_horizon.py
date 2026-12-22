"""Unit tests for tools.net_order_horizon."""

from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_order_horizon import summarize


def _cp(tick: int, seat: int, created: int, civ: int, mil: int | float, *, other: int = 2):
    alt = other if other != seat else seat + 1
    return {
        "tick": tick,
        "world_ms": tick * 100,
        "players": [
            {"slot": alt, "villagers_created": 99, "civilian_population": 88,
             "military_population": 77.5, "extra": "ignored"},
            {"slot": seat, "villagers_created": created, "civilian_population": civ,
             "military_population": mil, "age": 2},
        ],
    }


def _side(checkpoints, *, hz: int = 10, seat: int = 1):
    return {"hz": hz, "seat": seat, "checkpoints": checkpoints, "meta": "ok"}


class NetOrderHorizonTests(unittest.TestCase):
    def test_multi_horizon_deltas_no_divergence_and_early_end(self):
        p1 = {
            "id": "p1", "tick": 650,
            "a": _side([_cp(600, 1, 20, 18, 2), _cp(1200, 1, 23, 20, 4.5),
                        _cp(1800, 1, 26, 22, 6.0), _cp(2400, 1, 29, 25, 8.0)]),
            "b": _side([_cp(600, 1, 20, 18, 2), _cp(1200, 1, 24, 21, 6.0),
                        _cp(1800, 1, 25, 20, 9.0), _cp(2400, 1, 30, 26, 8.0)]),
        }
        # Different hz/seat; b ends at 120s (tick 2400) so 120s/240s are missing (no extrapolation).
        p2 = {
            "tick": 1800,
            "a": _side([_cp(1200, 2, 15, 14, 1.0, other=1), _cp(2400, 2, 18, 17, 3.0, other=1),
                        _cp(3600, 2, 21, 19, 5.0, other=1)], hz=20, seat=2),
            "b": _side([_cp(1200, 2, 15, 14, 1.0, other=1),
                        _cp(2400, 2, 17, 16, 4.0, other=1)], hz=20, seat=2),
        }
        p3 = {"tick": None, "a": _side([_cp(600, 1, 20, 18, 2)]), "b": _side([_cp(600, 1, 20, 18, 2)])}
        pairs = [p1, p2, p3]
        snapshot = copy.deepcopy(pairs)

        res = summarize(pairs)
        self.assertEqual(pairs, snapshot)
        self.assertEqual(json.loads(json.dumps(res, allow_nan=False)), res)
        self.assertTrue(res["diagnostic_only"])
        self.assertEqual(res["scope"], "post_divergence_subset_only")
        self.assertEqual((res["pairs"], res["diverged"], res["no_divergence"]), (3, 2, 1))

        h60, h120, h240 = res["horizons"]
        self.assertEqual((h60["horizon_s"], h60["samples"], h60["missing"]), (60, 2, 0))
        self.assertAlmostEqual(h60["min_delay_s"], 30.0)
        self.assertAlmostEqual(h60["max_delay_s"], 55.0)
        self.assertEqual(h60["mean_delta"], {
            "villagers_created": 0.0, "civilian_population": 0.0, "military_population": 1.25,
        })
        self.assertEqual((h120["horizon_s"], h120["samples"], h120["missing"]), (120, 1, 1))
        self.assertAlmostEqual(h120["min_delay_s"], 115.0)
        self.assertAlmostEqual(h120["max_delay_s"], 115.0)
        self.assertEqual(h120["mean_delta"], {
            "villagers_created": -1.0, "civilian_population": -2.0, "military_population": 3.0,
        })
        self.assertEqual((h240["horizon_s"], h240["samples"], h240["missing"]), (240, 0, 2))
        self.assertIsNone(h240["min_delay_s"])
        self.assertIsNone(h240["max_delay_s"])
        self.assertEqual(h240["mean_delta"], {
            "villagers_created": None, "civilian_population": None, "military_population": None,
        })

    def test_lag_post_divergence_boundaries_and_common_ticks(self):
        # hz=10, t0=600: t_sel=1200 hits h=60 (lag=0s) but misses h=120 (lag=60s exact).
        # t_sel=1201 misses h=60 (only 600<=t0) and hits h=120 (lag=59.9s); a-only 1500 is skipped.
        exact = {"tick": 600, "a": _side([_cp(600, 1, 10, 10, 0), _cp(1200, 1, 12, 12, 1)]),
                 "b": _side([_cp(600, 1, 10, 10, 0), _cp(1200, 1, 14, 13, 3)])}
        under = {"tick": 600, "a": _side([_cp(600, 1, 10, 10, 0), _cp(1201, 1, 12, 12, 1),
                                          _cp(1500, 1, 15, 15, 5)]),
                 "b": _side([_cp(600, 1, 10, 10, 0), _cp(1201, 1, 15, 14, 2)])}
        res = summarize((p for p in (exact, under)), horizons=(30, 60, 120))
        h30, h60, h120 = res["horizons"]
        self.assertEqual((h30["samples"], h30["missing"]), (0, 2))
        self.assertEqual((h60["samples"], h60["missing"]), (1, 1))
        self.assertAlmostEqual(h60["min_delay_s"], 60.0)
        self.assertEqual((h120["samples"], h120["missing"]), (1, 1))
        self.assertAlmostEqual(h120["min_delay_s"], 60.1)
        self.assertEqual(h120["mean_delta"]["villagers_created"], 3.0)

    def test_empty_and_all_no_divergence(self):
        empty = summarize([])
        self.assertEqual((empty["pairs"], empty["diverged"], empty["no_divergence"]), (0, 0, 0))
        self.assertTrue(all(h["samples"] == 0 and h["missing"] == 0 for h in empty["horizons"]))
        only_none = summarize([{"tick": None, "a": _side([]), "b": _side([])}], horizons=(60,))
        self.assertEqual((only_none["pairs"], only_none["diverged"], only_none["no_divergence"]), (1, 0, 1))
        self.assertEqual((only_none["horizons"][0]["samples"], only_none["horizons"][0]["missing"]), (0, 0))

    def test_validation_rejects_invalid_inputs(self):
        good = {"tick": 0, "a": _side([_cp(600, 1, 10, 10, 1)]), "b": _side([_cp(600, 1, 10, 10, 1)])}
        for bad_h in ((), (0,), (-10,), (True,), (60.0,), (60, 60), "60", {60: 1}):
            with self.assertRaises(ValueError):
                summarize([good], horizons=bad_h)
        for bad_pairs in ("bad", {1: good}, [123], [{"a": good["a"], "b": good["b"]}]):
            with self.assertRaises(ValueError):
                summarize(bad_pairs)
        p_ok = {"slot": 1, "villagers_created": 1, "civilian_population": 1, "military_population": 0}
        bad_cases = [
            {"tick": -1, "a": good["a"], "b": good["b"]},
            {"tick": True, "a": good["a"], "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, 0)], hz=10), "b": _side([_cp(600, 1, 1, 1, 0)], hz=20)},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, 0)], seat=1), "b": _side([_cp(600, 2, 1, 1, 0)], seat=2)},
            {"tick": None, "a": _side([_cp(600, 1, 1, 1, 0)], hz=0), "b": _side([_cp(600, 1, 1, 1, 0)], hz=0)},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, 0), _cp(600, 1, 2, 2, 0)]), "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, 0), _cp(500, 1, 2, 2, 0)]), "b": good["b"]},
            {"tick": 0, "a": _side([{"tick": 600, "players": []}]), "b": good["b"]},
            {"tick": 0, "a": _side([{"tick": 600, "players": [{**p_ok, "slot": 2}]}]), "b": good["b"]},
            {"tick": 0, "a": _side([{"tick": 600, "players": [p_ok, p_ok]}]), "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, -1, 1, 0)]), "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, 1, True, 0)]), "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, math.nan)]), "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, math.inf)]), "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, -0.1)]), "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, False)]), "b": good["b"]},
            {"tick": 0, "a": _side([_cp(600, 1, 1, 1, 10**400)]), "b": good["b"]},
        ]
        for case in bad_cases:
            with self.assertRaises(ValueError):
                summarize([case])


if __name__ == "__main__":
    unittest.main()
