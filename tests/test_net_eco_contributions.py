"""Synthetic unit tests for tools.net_eco_contributions."""
from __future__ import annotations

import copy
import json
import unittest

from tools.net_eco_contributions import decompose
from tools.net_eco_reward import FIELDS


def _cp(**overrides: object) -> dict[str, object]:
    return {"villagers": 20, "military": 4, "delivered": 2000, "age": 2,
            "idle_tc_s": 0.0, "blocked_s": 0.0, "lost_villagers": 0, **overrides}


def _group(specs: list[tuple[dict[str, object], dict[str, object]]], *,
           arm: str = "D", seed: int = 802000, slot: int = 1, start: str = "h0") -> list[dict[str, object]]:
    return [{"arm": arm, "seed": seed, "slot": slot, "sample": 100 * seed + 10 * slot + i,
             "start": start, "seconds": 1500.0, "checkpoints": {"1200.0": c20, "1500.0": c25}}
            for i, (c20, c25) in enumerate(specs)]


class NetEcoContributionsTests(unittest.TestCase):
    def test_sum_to_one_and_negative_shares(self) -> None:
        rows = _group([(_cp(), _cp()), (_cp(), _cp()),
                       (_cp(villagers=22), _cp()), (_cp(), _cp(villagers=22, age=3))])
        before = copy.deepcopy(rows)
        out = decompose(rows)
        self.assertEqual(rows, before)
        json.dumps(out, allow_nan=False)
        self.assertEqual((out["groups"], tuple(out["shares"])), (1, FIELDS))
        self.assertAlmostEqual(out["within_ss"], 26875.0)
        self.assertAlmostEqual(out["shares"]["villagers"], 10.0 / 43.0)
        self.assertAlmostEqual(out["shares"]["age"], 33.0 / 43.0)
        self.assertAlmostEqual(sum(out["shares"].values()), 1.0)

        neg = decompose(_group([(_cp(), _cp())] * 2 + [(_cp(villagers=22, idle_tc_s=50.0), _cp(villagers=22, idle_tc_s=50.0))] * 2))
        self.assertAlmostEqual(neg["within_ss"], 4225.0)
        self.assertAlmostEqual(neg["shares"]["villagers"], 20.0 / 13.0)
        self.assertAlmostEqual(neg["shares"]["idle_tc_s"], -7.0 / 13.0)
        self.assertAlmostEqual(sum(neg["shares"].values()), 1.0)

    def test_ties_and_zero_variance(self) -> None:
        tied = decompose(_group([(_cp(blocked_s=100.0), _cp(blocked_s=100.0))] * 2 + [(_cp(villagers=21), _cp(villagers=21))] * 2))
        self.assertAlmostEqual(tied["shares"]["villagers"], 0.5)
        self.assertAlmostEqual(tied["shares"]["blocked_s"], 0.5)
        self.assertEqual(decompose(_group([(_cp(), _cp())] * 4)), {"groups": 1, "within_ss": 0.0, "shares": None})
        cancel = _group([(_cp(), _cp())] * 2 + [(_cp(villagers=21, lost_villagers=2), _cp(villagers=21, lost_villagers=2))] * 2)
        self.assertEqual(decompose(cancel), {"groups": 1, "within_ss": 0.0, "shares": None})
        self.assertEqual(decompose([]), {"groups": 0, "within_ss": 0.0, "shares": None})

    def test_between_group_shift_invariance(self) -> None:
        g1 = _group([(_cp(), _cp()), (_cp(villagers=22), _cp(villagers=22)),
                     (_cp(military=6), _cp(military=6)), (_cp(idle_tc_s=40.0), _cp(idle_tc_s=40.0))], arm="D", start="s1")
        g2_specs = [(_cp(), _cp()), (_cp(age=3), _cp(age=3)),
                    (_cp(delivered=3000), _cp(delivered=3000)), (_cp(blocked_s=60.0), _cp(blocked_s=60.0))]
        g2 = _group(g2_specs, arm="D2", start="s2")
        shifted_g2 = _group([(dict(a, villagers=a["villagers"] + 15, delivered=a["delivered"] + 4000, age=a["age"] + 1),
                              dict(b, villagers=b["villagers"] + 10, blocked_s=b["blocked_s"] + 30.0))
                             for a, b in g2_specs], arm="D2", start="s2")
        base, shifted = decompose(g1 + g2), decompose(list(reversed(g1 + shifted_g2)))
        self.assertEqual((base["groups"], shifted["groups"]), (2, 2))
        self.assertAlmostEqual(base["within_ss"], shifted["within_ss"])
        for k in FIELDS:
            self.assertAlmostEqual(base["shares"][k], shifted["shares"][k])

    def test_rejects_missing_and_mismatched_inputs(self) -> None:
        good = _group([(_cp(), _cp())] * 4)
        bad_cases = [good[:3], good + [dict(good[0], sample=999)], "bad"]
        for mutate in (
            lambda r: r[1].__setitem__("sample", r[0]["sample"]),
            lambda r: r[2].__setitem__("start", "other"),
            lambda r: r[0]["checkpoints"].pop("1200.0"),
            lambda r: r[3]["checkpoints"].pop("1500.0"),
            lambda r: r[0]["checkpoints"]["1200.0"].pop("villagers"),
            lambda r: r[0].__setitem__("seconds", 1200.0),
        ):
            copy_rows = copy.deepcopy(good)
            mutate(copy_rows)
            bad_cases.append(copy_rows)
        for idx, case in enumerate(bad_cases):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                decompose(case)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
