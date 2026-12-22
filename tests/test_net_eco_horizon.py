"""Synthetic unit tests for tools.net_eco_horizon."""
from __future__ import annotations

import copy
import json
import unittest

from tools.net_eco_horizon import SCHEMES, select
from tools.net_eco_pairs import summarize as summarize_pairs


def _cp(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {"villagers": 36, "military": 10, "delivered": 6000.0, "age": 2,
                               "idle_tc_s": 0.0, "blocked_s": 0.0, "lost_villagers": 0,
                               "castle": 0, "idle_need_s": 20.0, "no_army": 0, "feudal_capped_s": 680.0}
    base.update(kw)
    if "no_army" not in kw:
        base["no_army"] = int(base["military"] == 0)
    if "castle" not in kw:
        base["castle"] = int(base["age"] >= 3)
    return base


def _row(sample: int, m20: dict[str, object], m25: dict[str, object], *, arm: str = "D",
         seed: int = 802000, slot: int = 1, start: str = "w0", seconds: float = 1500.0) -> dict[str, object]:
    return {"arm": arm, "seed": seed, "slot": slot, "sample": sample, "start": start,
            "seconds": seconds, "checkpoints": {"1200.0": m20, "1500.0": m25}}


class NetEcoHorizonTests(unittest.TestCase):
    def test_schemes_order_immutability_and_pairs_compat(self) -> None:
        g1 = [  # 20m winners: old->s0, no_loss->s1, income->s2, joint->s3
            _row(0, _cp(villagers=36, lost_villagers=0, delivered=6000, military=10, feudal_capped_s=670),
                 _cp(delivered=9100, villagers=35, military=20, lost_villagers=2, age=2, idle_need_s=30)),
            _row(1, _cp(villagers=48, lost_villagers=4, delivered=6000, military=0, feudal_capped_s=690),
                 _cp(delivered=9500, villagers=38, military=18, lost_villagers=5, age=3, idle_need_s=15)),
            _row(2, _cp(villagers=34, lost_villagers=0, delivered=6200, military=10, feudal_capped_s=660),
                 _cp(delivered=9900, villagers=36, military=24, lost_villagers=1, age=3, idle_need_s=10)),
            _row(3, _cp(villagers=34, lost_villagers=4, delivered=6250, military=10, feudal_capped_s=685),
                 _cp(delivered=10400, villagers=39, military=26, lost_villagers=4, age=3, idle_need_s=12)),
        ]
        g2 = [_row(10 + i, _cp(villagers=38 - i, delivered=6400 - 100 * i),
                   _cp(delivered=10000 - 200 * i, villagers=40 - i, age=3),
                   seed=802001, slot=2, start="w1") for i in range(4)]
        rows = g2[::-1] + g1[::-1]
        before = copy.deepcopy(rows)
        out = select(rows)
        self.assertEqual(rows, before)
        self.assertEqual(out, select(iter(g1 + g2)))
        json.dumps(out, allow_nan=False)
        self.assertEqual([(r["seed"], r["slot"], r["arm"]) for r in out],
                         [(802000, 1, s) for s in SCHEMES] + [(802001, 2, s) for s in SCHEMES])
        by_arm = {r["arm"]: r["metrics"] for r in out[:4]}
        self.assertEqual(by_arm["old"], {
            "delivered": 9100.0, "villagers": 35.0, "military": 20.0, "lost_villagers": 2.0,
            "castle": 0.0, "idle_need_s": 30.0, "military20": 10.0, "no_army20": 0.0,
            "delivered20": 6000.0, "feudal_capped_s": 670.0, "future": 3100.0, "ties": 1, "changed": 0,
        })
        self.assertEqual((by_arm["no_loss"]["no_army20"], by_arm["no_loss"]["future"], by_arm["no_loss"]["changed"]),
                         (1.0, 3500.0, 1))
        self.assertEqual((by_arm["income"]["delivered"], by_arm["income"]["future"], by_arm["income"]["changed"]),
                         (9900.0, 3700.0, 1))
        self.assertEqual((by_arm["joint"]["delivered"], by_arm["joint"]["future"], by_arm["joint"]["changed"]),
                         (10400.0, 4150.0, 1))
        self.assertTrue(all(r["metrics"]["changed"] == 0 for r in out[4:]))
        for arm, exp_future in (("no_loss", 200.0), ("income", 300.0), ("joint", 525.0)):
            paired = summarize_pairs(out, baseline="old", treatment=arm, draws=20, seed=7)
            self.assertEqual((paired["n_seeds"], paired["n_pairs"], paired["metrics"]["future"]["delta"],
                              paired["metrics"]["changed"]["mean"]), (2, 2, exp_future, 0.5))

    def test_no_25m_leakage(self) -> None:
        base = [_row(0, _cp(villagers=38, delivered=6000), _cp(delivered=9200, villagers=36, military=14)),
                _row(1, _cp(villagers=35, delivered=6200), _cp(delivered=9400, villagers=35, military=16)),
                _row(2, _cp(villagers=30, delivered=5500), _cp(delivered=8500, villagers=30, military=10)),
                _row(3, _cp(villagers=28, delivered=5400), _cp(delivered=8200, villagers=28, military=8))]
        perturbed = copy.deepcopy(base)
        perturbed[0]["checkpoints"]["1500.0"].update(delivered=5000.0, villagers=10, military=0, age=2, castle=0)
        perturbed[3]["checkpoints"]["1500.0"].update(delivered=99000.0, villagers=99, military=99, age=4, castle=1)
        a, b = select(base), select(perturbed)
        for ra, rb in zip(a, b, strict=True):
            for k in ("military20", "no_army20", "delivered20", "feudal_capped_s", "ties", "changed"):
                self.assertEqual(ra["metrics"][k], rb["metrics"][k])
        self.assertEqual((b[0]["metrics"]["delivered"], b[0]["metrics"]["future"]), (5000.0, -1000.0))
        self.assertEqual((b[2]["metrics"]["delivered"], b[2]["metrics"]["future"]), (9400.0, 3200.0))

    def test_ties_and_isclose_averaging(self) -> None:
        rows = [  # s0 & s1 tie within 1e-12; s2 misses by ~3e-8
            _row(0, _cp(delivered=6000.0, feudal_capped_s=660.0),
                 _cp(delivered=9000.0, villagers=36, military=20, idle_need_s=10.0, age=2), arm="D2"),
            _row(1, _cp(delivered=6000.0 + 1e-11, feudal_capped_s=680.0),
                 _cp(delivered=9600.0, villagers=40, military=24, idle_need_s=30.0, age=3), arm="D2"),
            _row(2, _cp(delivered=6000.0 - 1e-6), _cp(delivered=12000.0), arm="D2"),
            _row(3, _cp(delivered=5900.0, lost_villagers=2), _cp(delivered=8000.0), arm="D2"),
        ]
        by_arm = {r["arm"]: r["metrics"] for r in select(rows)}
        self.assertEqual((by_arm["old"]["ties"], by_arm["old"]["changed"], by_arm["no_loss"]["changed"]), (2, 0, 0))
        for k, exp in (("delivered", 9300.0), ("future", 3300.0), ("castle", 0.5), ("feudal_capped_s", 670.0)):
            self.assertAlmostEqual(by_arm["old"][k], exp)
        tb = [_row(0, _cp(villagers=36, lost_villagers=0), _cp(delivered=9000.0), arm="D2"),
              _row(1, _cp(villagers=37, lost_villagers=2), _cp(delivered=9400.0), arm="D2"),
              _row(2, _cp(villagers=34), _cp(delivered=8500.0), arm="D2"),
              _row(3, _cp(villagers=33), _cp(delivered=8200.0), arm="D2")]
        tb_arm = {r["arm"]: r["metrics"] for r in select(tb)}
        self.assertEqual((tb_arm["old"]["ties"], tb_arm["old"]["changed"], tb_arm["old"]["delivered"]), (2, 0, 9200.0))
        self.assertEqual((tb_arm["income"]["ties"], tb_arm["income"]["changed"]), (2, 0))
        self.assertEqual((tb_arm["no_loss"]["ties"], tb_arm["no_loss"]["changed"], tb_arm["no_loss"]["delivered"]),
                         (1, 1, 9400.0))
        self.assertEqual((tb_arm["joint"]["ties"], tb_arm["joint"]["changed"], tb_arm["joint"]["delivered"]),
                         (1, 1, 9400.0))

    def test_rejects_bad_inputs(self) -> None:
        good = [_row(i, _cp(), _cp(delivered=9000.0 + i * 100)) for i in range(4)]
        second = [_row(i, _cp(), _cp(delivered=9000.0), arm="D2", seed=803000) for i in range(4)]
        bad = [
            [], "bad", {}, 123, good[:3], good + [_row(4, _cp(), _cp())], good + second,
            [dict(good[0], start="x"), *good[1:]], [dict(good[0], sample=1), *good[1:]],
            [dict(good[0], seconds=1200.0), *good[1:]],
            [_row(0, {k: v for k, v in _cp().items() if k != "no_army"}, _cp()), *good[1:]],
            [_row(0, _cp(feudal_capped_s=-1.0), _cp()), *good[1:]],
            [_row(0, _cp(), {k: v for k, v in _cp().items() if k != "castle"}), *good[1:]],
            [_row(0, _cp(), _cp(castle=True)), *good[1:]],
            [_row(0, _cp(), _cp(idle_need_s=float("nan"))), *good[1:]],
        ]
        for idx, case in enumerate(bad):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                select(case)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
