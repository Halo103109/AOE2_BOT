"""Unit tests for tools.net_eco_reward (synthetic fixed-horizon metrics only)."""

from __future__ import annotations

import copy
import json
import math
from types import MappingProxyType
import unittest

from tools.net_eco_reward import FIELDS, components, score


def _metrics(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "villagers": 24,
        "military": 6,
        "delivered": 3500,
        "age": 2,
        "idle_tc_s": 15.0,
        "blocked_s": 10.0,
        "lost_villagers": 1,
    }
    base.update(overrides)
    return base


class NetEcoRewardTests(unittest.TestCase):
    def test_components_and_score_exact_formula(self) -> None:
        raw = _metrics()
        before = copy.deepcopy(raw)
        parts = components(raw)
        expected = {
            "villagers": 1200.0,
            "military": 330.0,
            "delivered": 105.0,
            "age": 300.0,
            "idle_tc_s": -10.5,
            "blocked_s": -5.0,
            "lost_villagers": -25.0,
        }
        self.assertEqual(raw, before)
        self.assertEqual(tuple(parts), FIELDS)
        self.assertEqual(parts, expected)
        self.assertTrue(all(type(value) is float for value in parts.values()))
        total = score(raw)
        self.assertIs(type(total), float)
        self.assertEqual(total, sum(parts.values()))
        self.assertEqual(total, 1894.5)
        self.assertEqual(score(MappingProxyType(raw)), total)
        json.dumps(parts, allow_nan=False)

    def test_zero_baseline_and_age_levels(self) -> None:
        zero = _metrics(
            villagers=-0.0,
            military=0,
            delivered=0.0,
            age=1,
            idle_tc_s=0,
            blocked_s=0.0,
            lost_villagers=0,
        )
        parts = components(zero)
        for key, value in parts.items():
            self.assertEqual(value, 0.0, key)
            self.assertEqual(math.copysign(1.0, value), 1.0, key)
        self.assertEqual(score(zero), 0.0)
        self.assertEqual(math.copysign(1.0, score(zero)), 1.0)

        for age in (1, 2, 3, 4):
            for value in (age, float(age)):
                with self.subTest(age=value):
                    self.assertEqual(components(_metrics(age=value))["age"], 300.0 * (age - 1))

    def test_basic_army_beats_zero_military_with_same_economy(self) -> None:
        no_army = _metrics(military=0)
        small_army = _metrics(military=4)
        base_army = _metrics(military=12)
        self.assertLess(score(no_army), score(small_army))
        self.assertLess(score(small_army), score(base_army))
        self.assertEqual(score(small_army) - score(no_army), 220.0)
        self.assertEqual(score(base_army) - score(no_army), 660.0)

    def test_military_above_cap_adds_no_extra_score(self) -> None:
        capped = _metrics(military=12)
        self.assertEqual(components(capped)["military"], 660.0)
        for extra in (12.5, 13, 25, 100, 10**6):
            with self.subTest(military=extra):
                over = _metrics(military=extra)
                self.assertEqual(components(over)["military"], 660.0)
                self.assertEqual(score(over), score(capped))
        overbuilt_at_eco_cost = _metrics(military=24, villagers=22, idle_tc_s=40.0)
        self.assertLess(score(overbuilt_at_eco_cost), score(capped))

    def test_idle_tc_housing_block_and_lost_villagers_hurt_score(self) -> None:
        clean = _metrics(idle_tc_s=0, blocked_s=0, lost_villagers=0)
        idled = _metrics(idle_tc_s=60, blocked_s=0, lost_villagers=0)
        housed = _metrics(idle_tc_s=0, blocked_s=60, lost_villagers=0)
        raided = _metrics(villagers=22, idle_tc_s=0, blocked_s=0, lost_villagers=2)
        self.assertLess(score(idled), score(clean))
        self.assertLess(score(housed), score(clean))
        self.assertLess(score(raided), score(clean))
        self.assertEqual(score(idled) - score(clean), -42.0)
        self.assertEqual(score(housed) - score(clean), -30.0)
        self.assertEqual(score(raided) - score(clean), -150.0)

    def test_no_stockpile_or_win_loss_bonus(self) -> None:
        plain = _metrics(military=4, idle_tc_s=5, blocked_s=0)
        hoarding_extra = _metrics(
            military=4,
            idle_tc_s=5,
            blocked_s=0,
            stockpile=99999,
            food=50000,
            wood=30000,
            gold=15000,
            stone=4999,
            win=True,
            won=1,
            win_rate=1.0,
            outcome=1,
        )
        self.assertEqual(components(hoarding_extra), components(plain))
        self.assertEqual(score(hoarding_extra), score(plain))
        self.assertEqual(set(components(hoarding_extra)), set(FIELDS))

        passive_hoarder = _metrics(
            villagers=18,
            military=0,
            idle_tc_s=90,
            blocked_s=30,
            stockpile=5000,
            win=True,
        )
        self.assertLess(score(passive_hoarder), score(plain))

    def test_rejects_huge_and_overflowing_inputs(self) -> None:
        for field in FIELDS:
            for bad in (math.nan, math.inf, -math.inf, 10**400, -(10**400)):
                row = _metrics(**{field: bad})
                with self.subTest(field=field, bad=str(bad)[:16]):
                    with self.assertRaises(ValueError):
                        components(row)
                    with self.assertRaises(ValueError):
                        score(row)

        overflow_rows = (
            _metrics(villagers=1e307),
            _metrics(villagers=1e308),
            _metrics(lost_villagers=1e307),
            _metrics(lost_villagers=1e308),
            _metrics(
                villagers=0,
                military=0,
                delivered=0,
                age=1,
                idle_tc_s=1e308,
                blocked_s=1e308,
                lost_villagers=5e306,
            ),
            _metrics(
                villagers=3.55e306,
                military=0,
                delivered=1.7e308,
                age=1,
                idle_tc_s=0,
                blocked_s=0,
                lost_villagers=0,
            ),
        )
        for idx, row in enumerate(overflow_rows):
            with self.subTest(overflow_case=idx):
                with self.assertRaises(ValueError):
                    components(row)
                with self.assertRaises(ValueError):
                    score(row)

    def test_rejects_invalid_containers_missing_fields_types_negatives_and_age(self) -> None:
        for bad in (None, [], (), "metrics", 123, {1, 2}):
            with self.subTest(metrics=bad):
                with self.assertRaises(ValueError):
                    components(bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    score(bad)  # type: ignore[arg-type]

        for field in FIELDS:
            missing = _metrics()
            del missing[field]
            with self.subTest(missing=field):
                with self.assertRaises(ValueError):
                    components(missing)
                with self.assertRaises(ValueError):
                    score(missing)

            for bad in (-1, -0.01, -1e-9, True, False, None, "1", 1j, [1], {}):
                row = _metrics(**{field: bad})
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(ValueError):
                        components(row)
                    with self.assertRaises(ValueError):
                        score(row)

        for bad_age in (0, -1, 5, 10, 1.5, 2.5, 0.5, 4.1, 1e308):
            row = _metrics(age=bad_age)
            with self.subTest(age=bad_age):
                with self.assertRaises(ValueError):
                    components(row)
                with self.assertRaises(ValueError):
                    score(row)


if __name__ == "__main__":
    unittest.main()
