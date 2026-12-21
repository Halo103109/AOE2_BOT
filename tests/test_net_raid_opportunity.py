"""Unit tests for training.net_raid_opportunity."""

from __future__ import annotations

import copy
import json
import unittest

from training.net_raid_opportunity import GROUPS, summarize


class _SubInt(int):
    pass


def _pair(sv: int, sl: int, lv: int, ll: int, seed: int = 1, rev: bool = False) -> dict[str, object]:
    return {
        "seed": seed, "reverse": rev,
        "stay": {"loss": float(sl * 45), "dealt": 0.0, "lost": sl, "kills": sv, "villagers": sv},
        "leave": {"loss": float(ll * 45), "dealt": 0.0, "lost": ll, "kills": lv, "villagers": lv},
    }


def _row(workers: int, army: int, samples: list[dict[str, object]]) -> dict[str, object]:
    return {
        "case": {"unit": "scout", "fort": "tower", "n": 4, "occupied": True,
                 "band": 5, "army": army, "workers": workers, "seeds": [1, 2, 3]},
        "x": [8, 0, 0, 0, 0, 8, 0, 4, 8, 5, army, workers],
        "cost": 320,
        "samples": samples,
    }


class NetRaidOpportunityTests(unittest.TestCase):
    def test_groups_counterexamples_and_partition_sums(self) -> None:
        cases = [
            # no_workers with army=2 and army=0 both land in no_workers
            _row(0, 2, [_pair(0, 3, 0, 0), _pair(0, 1, 0, 1)]),
            _row(0, 0, [_pair(0, 1, 0, 0)]),
            # workers_no_army: s0 has diff=2 (no loss drop), s1 has loss drop only (different
            # pair -> not tradeoff), s2 has leave > stay villagers (must not cancel lost_opps).
            _row(3, 0, [_pair(3, 1, 1, 1), _pair(0, 2, 0, 0), _pair(0, 0, 2, 0)]),
            # workers_screened, retreat=False: two tradeoff pairs in one context count once; 0 lost.
            _row(2, 1, [_pair(2, 3, 0, 1), _pair(1, 2, 0, 0)]),
            # workers_screened, retreat=True: s0 has leave_lost > stay_lost, s1 is true tradeoff.
            _row(4, 2, [_pair(1, 1, 0, 2), _pair(2, 4, 1, 1)]),
        ]
        retreat = [True, False, True, False, True]
        before = copy.deepcopy(cases)
        out = summarize(cases, retreat)

        self.assertIs(type(out), dict)
        self.assertEqual(tuple(out), GROUPS)
        self.assertTrue(all(type(v) is dict for v in out.values()))
        self.assertEqual(cases, before)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        expected = {
            "no_workers": {
                "contexts": 2, "trials": 3, "retreats": 1, "opportunities": 0,
                "opportunity_contexts": 0, "attack_villagers": 0, "model_villagers": 0,
                "lost_opportunities": 0, "tradeoff_contexts": 0, "attack_lost": 5, "model_lost": 2,
            },
            "workers_no_army": {
                "contexts": 1, "trials": 3, "retreats": 1, "opportunities": 1,
                "opportunity_contexts": 1, "attack_villagers": 3, "model_villagers": 3,
                "lost_opportunities": 2, "tradeoff_contexts": 0, "attack_lost": 3, "model_lost": 1,
            },
            "workers_screened": {
                "contexts": 2, "trials": 4, "retreats": 1, "opportunities": 4,
                "opportunity_contexts": 2, "attack_villagers": 6, "model_villagers": 4,
                "lost_opportunities": 2, "tradeoff_contexts": 2, "attack_lost": 10, "model_lost": 8,
            },
        }
        for g, want in expected.items():
            self.assertEqual(out[g], want)
        for key in out["all"]:
            self.assertEqual(out["all"][key], sum(out[g][key] for g in expected))

    def test_empty_subgroups_ties_and_tuple_inputs(self) -> None:
        out = summarize((_row(1, 0, [_pair(1, 2, 1, 0)]),), (True,))
        self.assertEqual(out["all"], out["workers_no_army"])
        self.assertEqual(out["workers_no_army"], {
            "contexts": 1, "trials": 1, "retreats": 1, "opportunities": 0,
            "opportunity_contexts": 0, "attack_villagers": 1, "model_villagers": 1,
            "lost_opportunities": 0, "tradeoff_contexts": 0, "attack_lost": 2, "model_lost": 0,
        })
        self.assertEqual(out["no_workers"]["contexts"], 0)
        self.assertEqual(out["workers_screened"]["contexts"], 0)

    def test_validation_rejects_bad_inputs(self) -> None:
        good = _row(1, 0, [_pair(1, 1, 0, 0)])
        for bad in (None, 1, "ab", b"ab", bytearray(b"a"), memoryview(b"a"), {0: good}, (x for x in (good,))):
            with self.assertRaises(TypeError):
                summarize(bad, [False])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                summarize([good], bad)  # type: ignore[arg-type]

        for c, r in (([], []), ([good], [False, True]), ([_row(1, 0, [])], [False])):
            with self.assertRaises(ValueError):
                summarize(c, r)
        for bad_flag in (0, 1, None, "False"):
            with self.assertRaises(TypeError):
                summarize([good], [bad_flag])  # type: ignore[list-item]
        for bad_row in (
            {"case": {"workers": 0}},
            {"case": {"workers": 0}, "samples": [_pair(0, 0, 0, 0)]},
            {"case": {"workers": 0, "army": 0}, "samples": [{"stay": {"villagers": 0, "lost": 0}}]},
            {"case": {"workers": 0, "army": 0}, "samples": [{"stay": {"villagers": 0}, "leave": {"villagers": 0, "lost": 0}}]},
        ):
            with self.assertRaises(ValueError):
                summarize([bad_row], [False])
        for bad_row in (None, {"case": None, "samples": [_pair(0, 0, 0, 0)]},
                        {"case": {"workers": 0, "army": 0}, "samples": "x"}):
            with self.assertRaises(TypeError):
                summarize([bad_row], [False])  # type: ignore[list-item]
        for bad_int in (True, False, 1.0, "1", None, _SubInt(1)):
            with self.assertRaises(TypeError):
                summarize([_row(bad_int, 0, [_pair(0, 0, 0, 0)])], [False])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                summarize([_row(0, 0, [_pair(0, 0, bad_int, 0)])], [False])  # type: ignore[arg-type]
        for row in (_row(-1, 0, [_pair(0, 0, 0, 0)]), _row(0, -1, [_pair(0, 0, 0, 0)]),
                    _row(0, 0, [_pair(-1, 0, 0, 0)]), _row(0, 0, [_pair(0, -1, 0, 0)]),
                    _row(0, 0, [_pair(0, 0, -1, 0)]), _row(0, 0, [_pair(0, 0, 0, -1)])):
            with self.assertRaises(ValueError):
                summarize([row], [False])


if __name__ == "__main__":
    unittest.main()
