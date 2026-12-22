"""Unit tests for tools.net_eco_audit using synthetic arena.play() row shapes."""
from __future__ import annotations

import copy
import json
import unittest

from tools.net_eco_audit import audit
from tools.net_eco_reward import score


def _cp(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "age": 2, "villagers": 36, "trained": 33, "lost_villagers": 0, "military": 10, "army_alive": 10,
        "delivered": 7000.0, "food": 3500.0, "wood": 2500.0, "gold": 800.0, "stone": 200.0,
        "idle_tc_s": 20.0, "blocked_s": 10.0, "at_capacity_s": 10.0, "idle_need_s": 20.0, "worker_s": 20000.0,
        "no_army": 0, "defeated": 0, "feudal": 1, "castle": 0, "feudal_capped_s": 680.0,
        "castle_capped_s": 1200.0, "rejected": 0, "gather_orders": 50,
    }
    base.update(overrides)
    base["no_army"] = int(not base["military"])
    return base


def _row(seed: int, slot: int, arm: str, *, start: str = "h0", c20: dict[str, object] | None = None,
         c25: dict[str, object] | None = None, outcome: dict[str, object] | None = None) -> dict[str, object]:
    cps = {k: v for k, v in (("1200.0", c20), ("1500.0", c25)) if v is not None}
    return {"seed": seed, "slot": slot, "arm": arm, "sample": None, "start": start, "checksum": f"end-{arm}",
            "seconds": 1500.0 if c25 else 1200.0, "outcome": outcome or {"status": "timeout"}, "rejected": {},
            "decisions": [], "checkpoints": cps, "metrics": c25 or c20 or {}, "stock": [100, 100, 50, 0]}


class NetEcoAuditTests(unittest.TestCase):
    def test_discordance_counts_worst_three_and_purity(self) -> None:
        b20, b25 = _cp(military=6, feudal_capped_s=680.0), _cp(age=2, villagers=36, delivered=10000.0)
        rows = [
            _row(1, 1, "A", c20=_cp()),  # irrelevant incomplete arm ignored
            _row(1, 1, "C", c20=b20, c25=b25, outcome={"status": "win", "winner": 1}),
            _row(1, 1, "D", c20=_cp(age=3, military=0, villagers=44, feudal_capped_s=705.0, reward=-999),
                 c25=_cp(age=3, villagers=34, delivered=9500.0, reward=-999)),
            _row(1, 2, "C", c20=b20, c25=b25),
            _row(1, 2, "D", c20=_cp(military=6, villagers=42, feudal_capped_s=700.0), c25=_cp(villagers=38, delivered=9800.0)),
            _row(2, 1, "C", c20=b20, c25=b25),
            _row(2, 1, "D", c20=_cp(age=3, military=8, villagers=42), c25=_cp(age=3, villagers=37, delivered=9800.0)),
            _row(2, 2, "C", c20=b20, c25=b25),
            _row(2, 2, "D", c20=_cp(military=8, villagers=40), c25=_cp(villagers=37, delivered=9950.0)),
            _row(3, 1, "C", c20=b20, c25=b25),  # exact reward tie -> not reward_up
            _row(3, 1, "D", c20=_cp(age=3, military=0, villagers=38, feudal_capped_s=750.0),
                 c25=_cp(villagers=35, delivered=9500.0, blocked_s=20.0)),
            _row(3, 2, "C", c20=_cp(military=0), c25=b25),  # both zero military -> not no_military discordance
            _row(3, 2, "D", c20=_cp(military=0, villagers=40), c25=_cp(villagers=36, delivered=10000.0)),
            _row(4, 1, "C", c20=b20, c25=b25),  # reward down -> not counted
            _row(4, 1, "D", c20=_cp(military=0, villagers=30, feudal_capped_s=730.0), c25=_cp(villagers=30, delivered=8000.0)),
        ]
        self.assertEqual(score(rows[-6]["checkpoints"]["1200.0"]) + score(rows[-6]["checkpoints"]["1500.0"]),
                         score(rows[-5]["checkpoints"]["1200.0"]) + score(rows[-5]["checkpoints"]["1500.0"]))
        before = copy.deepcopy(rows)
        got = audit(rows)
        self.assertEqual(rows, before)
        json.dumps(got, allow_nan=False)
        self.assertEqual((got["n_pairs"], got["skipped"], got["reward_up"]), (7, [], 5))
        self.assertEqual((got["more_reward_less_delivered"], got["more_reward_fewer_workers"],
                          got["more_reward_no_military"], got["more_reward_late_feudal"]), (4, 1, 1, 1))
        self.assertEqual([(w["seed"], w["slot"], w["delivered_delta"]) for w in got["worst_delivered"]],
                         [(1, 1, -500.0), (2, 1, -200.0), (1, 2, -200.0)])
        self.assertEqual(got["worst_delivered"][0], {"seed": 1, "slot": 1, "reward_delta": 277.5, "delivered_delta": -500.0,
                                                     "villagers_delta": -2.0, "military_20_delta": -6.0, "feudal_delta_s": 25.0})

    def test_records_skipped_incomplete_pairs_and_custom_arms(self) -> None:
        rows = [
            _row(10, 1, "B", c20=_cp(), c25=_cp()), _row(10, 2, "D2", c20=_cp(), c25=_cp()),
            _row(11, 1, "B", c20=_cp(), c25=_cp()), _row(11, 1, "D2", c20=_cp(), c25=None),
            _row(11, 2, "B", c20=None, c25=_cp()), _row(11, 2, "D2", c20=_cp(), c25=_cp()),
            _row(12, 1, "B", c20=_cp(), c25=_cp()), _row(12, 1, "D2", c20=_cp(villagers=38), c25=_cp(delivered=7200.0)),
        ]
        got = audit(rows, treatment="D2", baseline="B")
        self.assertEqual((got["n_pairs"], got["reward_up"], got["worst_delivered"]), (1, 1, []))
        self.assertEqual(got["skipped"], [
            {"seed": 10, "slot": 1, "reason": "missing_treatment"}, {"seed": 10, "slot": 2, "reason": "missing_baseline"},
            {"seed": 11, "slot": 1, "reason": "missing_checkpoint"}, {"seed": 11, "slot": 2, "reason": "missing_checkpoint"},
        ])
        self.assertEqual(audit([])["n_pairs"], 0)

    def test_rejects_duplicates_start_mismatch_and_malformed_inputs(self) -> None:
        good = [_row(1, 1, "C", c20=_cp(), c25=_cp()), _row(1, 1, "D", c20=_cp(), c25=_cp())]
        for idx, case in enumerate([
            good + [good[0]],
            [_row(1, 1, "C", start="h1", c20=_cp(), c25=_cp()), _row(1, 1, "D", start="h2", c20=_cp())],
            [_row(1, 1, "C", c20=_cp(feudal_capped_s=-1.0), c25=_cp()), good[1]],
            [_row(1, 1, "C", c20=_cp(feudal_capped_s=True), c25=_cp()), good[1]],
            [{"seed": True, "slot": 1, "arm": "C", "start": "h0", "checkpoints": {}}],
            [{"seed": 1, "slot": 1, "arm": "C", "start": "h0", "checkpoints": None}],
        ]):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                audit(case)
        for bad in ({"treatment": "C", "baseline": "C"}, {"treatment": "", "baseline": "C"}):
            with self.assertRaises(ValueError):
                audit(good, **bad)
        with self.assertRaises(ValueError):
            audit("not-a-list")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
