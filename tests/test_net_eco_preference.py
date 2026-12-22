"""Unit tests for tools.net_eco_preference (synthetic rollout rows only)."""
from __future__ import annotations

import copy
import json
import unittest

from tools.net_eco_preference import summarize
from tools.net_eco_reward import score


def _m(**kw: object) -> dict[str, object]:
    return {"villagers": 36, "military": 10, "delivered": 6000, "age": 2,
            "idle_tc_s": 60.0, "blocked_s": 10.0, "lost_villagers": 1, **kw}


def _row(sample: int, m20: dict[str, object], m25: dict[str, object], *, arm: str = "D",
         seed: int = 802000, slot: int = 1, start: str = "w0", seconds: float = 1500) -> dict[str, object]:
    return dict(arm=arm, seed=seed, slot=slot, sample=sample, start=start, seconds=seconds,
                checkpoints={"1200.0": m20, "1500.0": m25})


class NetEcoPreferenceTests(unittest.TestCase):
    def test_aligned_and_ties(self) -> None:
        rows = [
            _row(0, _m(delivered=6001, idle_tc_s=90.5), _m(delivered=9001, idle_tc_s=90.5), seconds=1500.0),
            _row(1, _m(delivered=6036, idle_tc_s=90.5), _m(delivered=9001, idle_tc_s=92.0)),  # cross-horizon tie
            _row(2, _m(military=12, delivered=6200), _m(villagers=38, delivered=9400)),
            _row(3, _m(military=12, delivered=6500), _m(villagers=40, delivered=9800)),
        ]
        before = copy.deepcopy(rows)
        out = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(out, dict(groups=1, pairs=6, ties=1, strict=5, better_less_delivered=0,
                                   better_no_army=0, better_fewer_troops=0, better_fewer_workers=0,
                                   better_dominated=0, worst_delivered_drop=None))
        json.dumps(out, allow_nan=False)

    def test_inversions_mean_reward_and_worst_drop(self) -> None:
        g1 = [  # r3 > r2 > r1 > r0; s1 beats s0 on 20m+25m mean despite lower 25m score.
            _row(10, _m(military=8, age=2, idle_tc_s=80), _m(villagers=36, delivered=9000, age=2, idle_tc_s=80)),
            _row(11, _m(military=0, age=4, idle_tc_s=0), _m(villagers=36, delivered=9500, age=2, idle_tc_s=120)),
            _row(12, _m(military=6, age=3, idle_tc_s=0), _m(villagers=35, delivered=8600, age=3, idle_tc_s=0)),
            _row(13, _m(military=0, age=4, idle_tc_s=0), _m(villagers=36, delivered=8200, age=4, idle_tc_s=0)),
        ]
        g2 = [_row(20 + i, _m(idle_tc_s=40 - 10 * i), _m(delivered=9100), slot=2, start="w1") for i in range(4)]
        self.assertLess(score(g1[1]["checkpoints"]["1500.0"]), score(g1[0]["checkpoints"]["1500.0"]))
        out = summarize(g2[::-1] + g1[::-1])
        self.assertEqual(out, summarize(g1 + g2))
        self.assertEqual(out, dict(
            groups=2, pairs=12, ties=0, strict=12, better_less_delivered=5, better_no_army=3,
            better_fewer_troops=4, better_fewer_workers=2, better_dominated=3,
            worst_delivered_drop=dict(arm="D", seed=802000, slot=1, better_sample=13, worse_sample=11,
                                      reward_diff=322.5, delivered_diff=-1300.0),
        ))
        json.dumps(out, allow_nan=False)

    def test_rejects_bad_inputs(self) -> None:
        base = [_row(i, _m(), _m(delivered=9000 + i * 100)) for i in range(4)]
        for bad in ([], "bad", base[:3], base + [_row(4, _m(), _m())],
                    [dict(base[0], start="other"), *base[1:]], [dict(base[0], sample=1), *base[1:]],
                    [dict(base[0], seconds=1200), *base[1:]], [dict(base[0], slot=0), *base[1:]],
                    [dict(base[0], sample=True), *base[1:]],
                    [dict(base[0], checkpoints={"1500.0": _m()}), *base[1:]],
                    [_row(0, _m(villagers=-1), _m()), *base[1:]]):
            with self.assertRaises(ValueError):
                summarize(bad)


if __name__ == "__main__":
    unittest.main()
