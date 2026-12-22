"""Unit tests for non-interpolated real-vs-sim checkpoint bracketing."""
import json
from pathlib import Path
import unittest

from tools.net_time_bracket import FIELDS, compare


def _p(slot, food=0.0, wood=0.0, gold=0.0, stone=0.0, vills=0, **extra):
    return {"slot": slot, "food_total": food, "wood_total": wood, "gold_total": gold,
            "stone_total": stone, "villagers_created": vills, **extra}


def _cp(ms, *players, **extra):
    return {"world_ms": ms, "players": list(players), **extra}


class TimeBracketTests(unittest.TestCase):
    def test_exact_bracket_gaps_and_mae(self):
        sim = [
            _cp(10000, _p(2, 100.0, 50, 0, 0, 10), _p(1, 999, 999, 999, 999, 99)),
            _cp(40000, _p(2, 200.5, 100, 30, 0, 15)),
            _cp(70000, _p(2, 300.0, 200, 60, 20, 20)),
        ]
        real = [
            _cp(10000, _p(2, 100.0, 60, 0, 0, 8, age=0), _p(3, 5, 5, 5, 5, 5), tag="r0"),
            _cp(25000, _p(2, 100.0, 75, 45, 0, 15)),
            _cp(55000, _p(2, 180.0, 220, 45, 20, 22)),
        ]
        res = compare(real, sim, slot=2, max_span_ms=30000)
        json.dumps(res, allow_nan=False)
        self.assertEqual(res["missing"], [])
        self.assertIn("lower bound", res["note"].lower())
        self.assertEqual([(r["time"], r["left"], r["right"]) for r in res["rows"]], [
            (10000, 10000, 10000), (25000, 10000, 40000), (55000, 40000, 70000),
        ])
        self.assertEqual(res["rows"][0]["gap"], {
            "food_total": 0.0, "wood_total": -10.0, "gold_total": 0.0,
            "stone_total": 0.0, "villagers_created": 2,
        })
        self.assertEqual(res["rows"][1]["gap"], {
            "food_total": 0.0, "wood_total": 0.0, "gold_total": -15.0,
            "stone_total": 0.0, "villagers_created": 0,
        })
        self.assertEqual(res["rows"][2]["gap"], {
            "food_total": 20.5, "wood_total": -20.0, "gold_total": 0.0,
            "stone_total": 0.0, "villagers_created": -2,
        })
        self.assertAlmostEqual(res["mae_lower"]["food_total"], 20.5 / 3)
        self.assertAlmostEqual(res["mae_lower"]["wood_total"], 10.0)
        self.assertAlmostEqual(res["mae_lower"]["gold_total"], 5.0)
        self.assertAlmostEqual(res["mae_lower"]["stone_total"], 0.0)
        self.assertAlmostEqual(res["mae_lower"]["villagers_created"], 4.0 / 3)

    def test_no_extrapolation_and_span_threshold(self):
        sim = [
            _cp(10000, _p(1, 100, 10, 0, 0, 5)),
            _cp(70000, _p(1, 200, 20, 0, 0, 10)),
            _cp(130001, _p(1, 300, 30, 0, 0, 15)),
        ]
        real = [
            _cp(9999, _p(1, 90, 5, 0, 0, 4)),
            _cp(40000, _p(1, 150, 15, 0, 0, 8)),
            _cp(100000, _p(1, 250, 25, 0, 0, 12)),
            _cp(130002, _p(1, 310, 35, 0, 0, 16)),
        ]
        res = compare(real, sim, slot=1, max_span_ms=60000)
        self.assertEqual(res["missing"], [9999, 100000, 130002])
        self.assertEqual(len(res["rows"]), 1)
        self.assertEqual((res["rows"][0]["left"], res["rows"][0]["right"]), (10000, 70000))
        exact_only = compare([_cp(10000, _p(1, 95)), _cp(40000, _p(1, 150))], sim, slot=1, max_span_ms=0)
        self.assertEqual(exact_only["missing"], [40000])
        self.assertEqual(exact_only["rows"][0]["gap"]["food_total"], 5.0)
        none_cov = compare([_cp(0, _p(1, food=-0.0))], [_cp(10, _p(1))], slot=1)
        self.assertEqual(none_cov["rows"], [])
        self.assertEqual(none_cov["missing"], [0])
        self.assertEqual(none_cov["mae_lower"], {k: None for k in FIELDS})

    def test_reference_fixture_shape(self):
        path = Path(__file__).resolve().parents[1] / "experiments/teachers/ab-net-071-arabia-01.json"
        cps = json.loads(path.read_bytes())["checkpoints"]
        res = compare(cps, cps, slot=2, max_span_ms=0)
        self.assertEqual(res["missing"], [])
        self.assertEqual(len(res["rows"]), len(cps))
        self.assertTrue(all(v == 0.0 for v in res["mae_lower"].values()))

    def test_invalid_inputs_rejected(self):
        ok = [_cp(0, _p(1, 10, 10, 0, 0, 3)), _cp(1000, _p(1, 20, 20, 0, 0, 4))]
        bad_cases = [
            ([], ok, 1, 60000), (ok, [], 1, 60000), ("bad", ok, 1, 60000),
            (ok, ok, 0, 60000), (ok, ok, True, 60000), (ok, ok, 1, -1), (ok, ok, 1, False),
            ([{"world_ms": 0}], ok, 1, 60000), ([_cp(-1, _p(1))], ok, 1, 60000),
            ([_cp(1.5, _p(1))], ok, 1, 60000), ([_cp(True, _p(1))], ok, 1, 60000),
            ([_cp(10, _p(1)), _cp(10, _p(1))], ok, 1, 60000),
            (ok, [_cp(20, _p(1)), _cp(10, _p(1))], 1, 60000),
            ([_cp(0)], ok, 1, 60000), ([_cp(0, _p(1), _p(1))], ok, 1, 60000),
            ([_cp(0, _p(2))], ok, 1, 60000), ([_cp(0, _p(0))], ok, 1, 60000),
            ([_cp(0, {"slot": 1, "villagers_created": 0})], ok, 1, 60000),
            ([_cp(0, _p(1, food=-0.1))], ok, 1, 60000),
            ([_cp(0, _p(1, food=float("nan")))], ok, 1, 60000),
            ([_cp(0, _p(1, gold=float("inf")))], ok, 1, 60000),
            ([_cp(0, _p(1, wood=True))], ok, 1, 60000),
            ([_cp(0, _p(1, vills=1.0))], ok, 1, 60000),
            ([_cp(0, _p(1, vills=-1))], ok, 1, 60000),
            ([_cp(0, _p(1, vills=False))], ok, 1, 60000),
            ([_cp(0, {"slot": 1, "food_total": 0, "wood_total": 0, "gold_total": 0, "stone_total": 0})], ok, 1, 60000),
            ([_cp(0, _p(1, food=50)), _cp(10, _p(1, food=49.9))], ok, 1, 60000),
            (ok, [_cp(0, _p(1, vills=5)), _cp(10, _p(1, vills=4))], 1, 60000),
        ]
        for real_in, sim_in, slot, span in bad_cases:
            with self.assertRaises(ValueError):
                compare(real_in, sim_in, slot=slot, max_span_ms=span)
