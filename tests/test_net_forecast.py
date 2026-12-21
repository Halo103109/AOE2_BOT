"""Synthetic unit tests for training.net_forecast."""

from __future__ import annotations

import unittest

from training.net_forecast import forecast

COSTS = {4: (0, 25, 45), 7: (25, 35, 0)}
TIMES = {4: 35, 7: 22}


class _SubInt(int):
    pass


class NetForecastTests(unittest.TestCase):
    def test_defaults_schema_and_immutability(self) -> None:
        stock = [100, 100, 150]
        income = [120, 60, 60]
        plan = [4, 7]
        costs = {4: [0, 25, 45], 7: [25, 35, 0]}
        times = {4: 35, 7: 22}

        got = forecast(stock, income, plan, costs=costs, times=times)

        self.assertEqual(stock, [100, 100, 150])
        self.assertEqual(income, [120, 60, 60])
        self.assertEqual(plan, [4, 7])
        self.assertEqual(costs, {4: [0, 25, 45], 7: [25, 35, 0]})
        self.assertEqual(times, {4: 35, 7: 22})

        self.assertEqual(
            set(got), {"army", "villagers", "tc_idle", "range_idle", "stock60"}
        )
        self.assertIs(type(got["army"]), list)
        self.assertEqual(len(got["army"]), 2)
        self.assertTrue(all(type(v) is int for v in got["army"]))
        self.assertIs(type(got["villagers"]), int)
        self.assertIs(type(got["tc_idle"]), int)
        self.assertIs(type(got["range_idle"]), int)
        self.assertIs(type(got["stock60"]), list)
        self.assertEqual(len(got["stock60"]), 3)
        self.assertTrue(all(type(v) is int for v in got["stock60"]))

        # Over 90s:
        # TC orders at t=0, 25, 50, 75 -> 3 completed, 4th in progress (200 food spent).
        # Range orders: 4 at t=0 (done 35), 7 at t=35 (done 57), 4 at t=57 (in progress at 90).
        # Total spent: food 225, wood 85, gold 90.
        # Total income (90s): food 180, wood 90, gold 90.
        # End stock: food 55, wood 105, gold 150.
        self.assertEqual(
            got,
            {
                "army": [1, 1],
                "villagers": 3,
                "tc_idle": 0,
                "range_idle": 0,
                "stock60": [55 * 60, 105 * 60, 150 * 60],
            },
        )

    def test_expensive_plan_waits_in_place_and_economy_impact(self) -> None:
        # Unaffordable first item (4 needs gold) must wait in place and never skip to 7.
        blocked = forecast(
            (500, 500, 0),
            (0, 0, 0),
            (4, 7),
            costs=COSTS,
            times=TIMES,
            duration=90,
        )
        self.assertEqual(
            blocked,
            {
                "army": [0, 0],
                "villagers": 3,
                "tc_idle": 0,
                "range_idle": 90,
                "stock60": [300 * 60, 500 * 60, 0],
            },
        )

        # Expensive item waits until affordable, starts late, and is not refunded at duration.
        high_cost = {4: (0, 100, 200), 7: (25, 35, 0)}
        late_order = forecast(
            (0, 100, 0),
            (0, 0, 240),  # 4 gold/sec -> 200 gold ready at t=50
            (4,),
            costs=high_cost,
            times={4: 35, 7: 22},
            duration=80,
            villager_cost=50,
            villager_seconds=25,
        )
        # Starts 4 at t=50 (needs until t=85 > 80), 50s idle, 30s * 4 gold left = 120 gold.
        self.assertEqual(
            late_order,
            {
                "army": [0, 0],
                "villagers": 0,
                "tc_idle": 80,
                "range_idle": 50,
                "stock60": [0, 0, 120 * 60],
            },
        )

        # Food-draining skirmisher plan causes TC idle when food income only covers TC.
        tight_stock = (80, 300, 300)
        tight_income = (120, 60, 60)  # 2 food/sec = exactly 50 food per 25s villager
        archers_only = forecast(
            tight_stock, tight_income, (4,), costs=COSTS, times=TIMES, duration=90
        )
        skirms_only = forecast(
            tight_stock, tight_income, (7,), costs=COSTS, times=TIMES, duration=90
        )
        self.assertEqual(archers_only["tc_idle"], 0)
        self.assertEqual(archers_only["villagers"], 3)
        self.assertEqual(archers_only["army"], [2, 0])
        self.assertEqual(
            skirms_only,
            {
                "army": [0, 3],
                "villagers": 2,
                "tc_idle": 35,
                "range_idle": 4,
                "stock60": [10 * 60, (300 + 90 - 4 * 35) * 60, (300 + 90) * 60],
            },
        )

    def test_tc_priority_over_range(self) -> None:
        # At t=0, 50 food goes to TC; range cannot start a 25-food skirmisher.
        res_t0 = forecast(
            (50, 35, 0),
            (0, 0, 0),
            (7,),
            costs=COSTS,
            times=TIMES,
            duration=30,
        )
        self.assertEqual(
            res_t0,
            {
                "army": [0, 0],
                "villagers": 1,
                "tc_idle": 5,
                "range_idle": 30,
                "stock60": [0, 35 * 60, 0],
            },
        )

        # With 75 food at t=0, both start immediately.
        res_both = forecast(
            (75, 35, 0),
            (0, 0, 0),
            (7,),
            costs=COSTS,
            times=TIMES,
            duration=30,
        )
        self.assertEqual(
            res_both,
            {
                "army": [0, 1],
                "villagers": 1,
                "tc_idle": 5,
                "range_idle": 8,
                "stock60": [0, 0, 0],
            },
        )

        # Simultaneous completion at t=10 with 50 food accumulated: TC wins, range waits 5s.
        res_tie = forecast(
            (75, 70, 0),
            (300, 0, 0),  # 5 food/sec
            (7,),
            costs=COSTS,
            times={4: 10, 7: 10},
            duration=20,
            villager_cost=50,
            villager_seconds=10,
        )
        self.assertEqual(
            res_tie,
            {
                "army": [0, 1],
                "villagers": 2,
                "tc_idle": 0,
                "range_idle": 5,
                "stock60": [25 * 60, 0, 0],
            },
        )

        # Starved TC does not block a food-free archer order.
        res_archer = forecast(
            (49, 25, 45),
            (0, 0, 0),
            (4,),
            costs=COSTS,
            times={4: 10, 7: 10},
            duration=10,
        )
        self.assertEqual(
            res_archer,
            {
                "army": [1, 0],
                "villagers": 0,
                "tc_idle": 10,
                "range_idle": 0,
                "stock60": [49 * 60, 0, 0],
            },
        )

    def test_boundaries(self) -> None:
        # duration=0 performs no ticks and leaves initial stock untouched.
        zero_dur = forecast(
            (10, 20, 30),
            (600, 600, 600),
            (4, 7),
            costs=COSTS,
            times=TIMES,
            duration=0,
        )
        self.assertEqual(
            zero_dur,
            {
                "army": [0, 0],
                "villagers": 0,
                "tc_idle": 0,
                "range_idle": 0,
                "stock60": [600, 1200, 1800],
            },
        )

        # Exact completion at duration counts as output; nothing starts at t=duration.
        exact_done = forecast(
            (200, 200, 200),
            (0, 0, 0),
            (4,),
            costs=COSTS,
            times={4: 25, 7: 25},
            duration=25,
            villager_cost=50,
            villager_seconds=25,
        )
        self.assertEqual(
            exact_done,
            {
                "army": [1, 0],
                "villagers": 1,
                "tc_idle": 0,
                "range_idle": 0,
                "stock60": [150 * 60, 175 * 60, 155 * 60],
            },
        )

        # One second short: nothing completes and spent resources are not refunded.
        one_short = forecast(
            (200, 200, 200),
            (0, 0, 0),
            (4,),
            costs=COSTS,
            times={4: 25, 7: 25},
            duration=24,
            villager_cost=50,
            villager_seconds=25,
        )
        self.assertEqual(
            one_short,
            {
                "army": [0, 0],
                "villagers": 0,
                "tc_idle": 0,
                "range_idle": 0,
                "stock60": [150 * 60, 175 * 60, 155 * 60],
            },
        )

        # 1-second production started on the final tick t=duration-1 completes at duration.
        one_sec = forecast(
            (3, 2, 1),
            (0, 0, 0),
            (4, 7),
            costs={4: (0, 1, 1), 7: (1, 1, 0)},
            times={4: 1, 7: 1},
            duration=2,
            villager_cost=1,
            villager_seconds=1,
        )
        self.assertEqual(
            one_sec,
            {
                "army": [1, 1],
                "villagers": 2,
                "tc_idle": 0,
                "range_idle": 0,
                "stock60": [0, 0, 0],
            },
        )

        # Zero costs and extra unit keys in costs/times mappings are accepted.
        free_extra = forecast(
            (0, 0, 0),
            (0, 0, 0),
            (7,),
            costs={4: (0, 0, 0), 7: (0, 0, 0), 38: (60, 0, 75), 93: (25, 35, 0)},
            times={4: 2, 7: 3, 38: 30, 93: 22},
            duration=6,
            villager_cost=0,
            villager_seconds=2,
        )
        self.assertEqual(
            free_extra,
            {
                "army": [0, 2],
                "villagers": 3,
                "tc_idle": 0,
                "range_idle": 0,
                "stock60": [0, 0, 0],
            },
        )

    def test_plan_cycling_and_wait_resume(self) -> None:
        # Uninterrupted cycling of (4, 7, 4) across 5 completions.
        cycled = forecast(
            (1000, 1000, 1000),
            (0, 0, 0),
            (4, 7, 4),
            costs=COSTS,
            times={4: 10, 7: 10},
            duration=50,
            villager_seconds=25,
        )
        self.assertEqual(cycled["army"], [3, 2])
        self.assertEqual(cycled["range_idle"], 0)
        self.assertEqual(cycled["villagers"], 2)

        # Stall mid-cycle on item index 2 (second 4 in (4, 7, 4)), then resume and wrap to index 0 (4).
        # t=0: start 4 (spend 25w, 45g; done at t=5), plan_idx -> 1
        # t=5: start 7 (spend 25f, 35w; done at t=10), plan_idx -> 2
        # t=10..12: gold is 15 + 10*3 = 45? Let income_g = 600 (10g/s), initial gold = 45 ->
        # Actually set initial gold = 45, income_g = 180 (3g/s):
        # After t=0 spends 45g -> gold=0. At t=10 start: gold = 30 < 45 -> waits t=10..14 (5s).
        # At t=15 start: gold = 45 -> starts plan[2]=4 (done at t=20), plan_idx wraps to 0.
        # At t=20 start: gold = 15 < 45 -> waits t=20..29 (10s).
        # At t=30 start: gold = 45 -> starts plan[0]=4 (done at t=35), plan_idx -> 1.
        # At t=35 start: starts plan[1]=7 (done at t=40), plan_idx -> 2.
        stalled = forecast(
            (0, 500, 45),
            (0, 0, 180),  # 3 gold/sec
            (4, 7, 4),
            costs={4: (0, 25, 45), 7: (0, 35, 0)},
            times={4: 5, 7: 5},
            duration=40,
            villager_cost=50,
            villager_seconds=25,
        )
        self.assertEqual(
            stalled,
            {
                "army": [3, 2],
                "villagers": 0,
                "tc_idle": 40,
                "range_idle": 15,
                "stock60": [0, (500 - 3 * 25 - 2 * 35) * 60, (45 + 120 - 3 * 45) * 60],
            },
        )

    def test_fractional_income_exact_integer_arithmetic(self) -> None:
        # 1/60 food per second: float sum([1/60]*60) < 1.0 would miss t=60,
        # integer 1/60 arithmetic must reach exact 60/60 at end of t=59 and start at t=60.
        exact_one = forecast(
            (0, 0, 0),
            (1, 0, 0),
            (4,),
            costs={4: (0, 0, 1), 7: (1, 0, 0)},
            times={4: 5, 7: 5},
            duration=65,
            villager_cost=1,
            villager_seconds=5,
        )
        self.assertEqual(
            exact_one,
            {
                "army": [0, 0],
                "villagers": 1,
                "tc_idle": 60,
                "range_idle": 65,
                "stock60": [5, 0, 0],
            },
        )

        # Prime per-minute incomes: verify 1/60 threshold waiting and exact final stock60.
        # Need 2 food (=120/60) with income 7/60 per sec:
        # After 17s -> 119/60 (still 1/60 short!), after 18s -> 126/60 >= 120/60 -> starts at t=18.
        prime = forecast(
            (0, 0, 0),
            (7, 13, 19),
            (7, 4),
            costs={4: (0, 2, 3), 7: (2, 1, 0)},
            times={4: 4, 7: 4},
            duration=22,
            villager_cost=100,  # never affordable
            villager_seconds=25,
        )
        # t=0..17: range waits 18s (food60 hits 119 at t=17, 126 at t=18; wood60=234 >= 60).
        # t=18: range starts 7 (spends 120f, 60w), finishes at t=22 == duration!
        self.assertEqual(
            prime,
            {
                "army": [0, 1],
                "villagers": 0,
                "tc_idle": 22,
                "range_idle": 18,
                "stock60": [22 * 7 - 120, 22 * 13 - 60, 22 * 19],
            },
        )

        # Large integer values preserve exact precision beyond 53-bit float range.
        big = 10**18
        big_res = forecast(
            (big, 0, 0),
            (1, 0, 0),
            (4,),
            costs={4: (0, 0, 1), 7: (1, 0, 0)},
            times={4: 10, 7: 10},
            duration=3,
            villager_cost=big,
            villager_seconds=2,
        )
        self.assertEqual(big_res["villagers"], 1)
        self.assertEqual(big_res["tc_idle"], 1)
        self.assertEqual(big_res["stock60"], [3, 0, 0])

    def test_invalid_arguments(self) -> None:
        base_kwargs = {"costs": COSTS, "times": TIMES}

        # Keyword-only parameters rejected when passed positionally.
        with self.assertRaises(TypeError):
            forecast((0, 0, 0), (0, 0, 0), (4,), COSTS, TIMES)  # type: ignore[misc]

        # Bad container types for stock, income, plan.
        bad_seqs: tuple[object, ...] = (
            None,
            0,
            "444",
            b"444",
            bytearray(b"444"),
            memoryview(b"444"),
            {4, 7},
            {0: 4, 1: 7, 2: 4},
            (v for v in (4, 4, 4)),
        )
        for bad in bad_seqs:
            with self.subTest(bad_seq=bad):
                with self.assertRaises(TypeError):
                    forecast(bad, (0, 0, 0), (4,), **base_kwargs)
                with self.assertRaises(TypeError):
                    forecast((0, 0, 0), bad, (4,), **base_kwargs)
                with self.assertRaises(TypeError):
                    forecast((0, 0, 0), (0, 0, 0), bad, **base_kwargs)

        # Bad lengths and negative values for stock and income.
        for bad_triple in ((), (0, 0), (0, 0, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -5)):
            with self.subTest(bad_triple=bad_triple):
                with self.assertRaises(ValueError):
                    forecast(bad_triple, (0, 0, 0), (4,), **base_kwargs)
                with self.assertRaises(ValueError):
                    forecast((0, 0, 0), bad_triple, (4,), **base_kwargs)

        # Non-strict int elements in stock, income, and plan.
        for bad_num in (True, False, 1.0, "1", None, _SubInt(4)):
            with self.subTest(bad_num=bad_num):
                with self.assertRaises(TypeError):
                    forecast((bad_num, 0, 0), (0, 0, 0), (4,), **base_kwargs)
                with self.assertRaises(TypeError):
                    forecast((0, 0, 0), (0, bad_num, 0), (4,), **base_kwargs)
                with self.assertRaises(TypeError):
                    forecast((0, 0, 0), (0, 0, 0), (bad_num,), **base_kwargs)

        # Empty or invalid-unit plan.
        for bad_plan in ((), [], (0,), (3,), (5,), (38,), (93,), (4, 8), (-4,)):
            with self.subTest(bad_plan=bad_plan):
                with self.assertRaises(ValueError):
                    forecast((0, 0, 0), (0, 0, 0), bad_plan, **base_kwargs)

        # Invalid costs and times mappings.
        for bad_map in (None, [], [(4, (0, 0, 0)), (7, (0, 0, 0))], "47", 4):
            with self.subTest(bad_map=bad_map):
                with self.assertRaises(TypeError):
                    forecast((0, 0, 0), (0, 0, 0), (4,), costs=bad_map, times=TIMES)
                with self.assertRaises(TypeError):
                    forecast((0, 0, 0), (0, 0, 0), (4,), costs=COSTS, times=bad_map)

        # Missing required unit keys even if unused in plan.
        for missing_costs in ({}, {4: (0, 25, 45)}, {7: (25, 35, 0)}):
            with self.subTest(missing_costs=missing_costs):
                with self.assertRaises(ValueError):
                    forecast((0, 0, 0), (0, 0, 0), (4,), costs=missing_costs, times=TIMES)
        for missing_times in ({}, {4: 35}, {7: 22}):
            with self.subTest(missing_times=missing_times):
                with self.assertRaises(ValueError):
                    forecast((0, 0, 0), (0, 0, 0), (4,), costs=COSTS, times=missing_times)

        # Non-strict int keys in costs/times (e.g. 4.0 or int subclass).
        for bad_key in (4.0, _SubInt(4)):
            with self.subTest(bad_key=bad_key):
                with self.assertRaises(TypeError):
                    forecast(
                        (0, 0, 0),
                        (0, 0, 0),
                        (4,),
                        costs={bad_key: (0, 25, 45), 7: (25, 35, 0)},
                        times=TIMES,
                    )
                with self.assertRaises(TypeError):
                    forecast(
                        (0, 0, 0),
                        (0, 0, 0),
                        (4,),
                        costs=COSTS,
                        times={bad_key: 35, 7: 22},
                    )

        # Bad cost tuples and non-positive or non-int times.
        for bad_cost_val in ((0, 25), (0, 25, 45, 0), (-1, 25, 45)):
            with self.subTest(bad_cost_val=bad_cost_val):
                with self.assertRaises(ValueError):
                    forecast(
                        (0, 0, 0),
                        (0, 0, 0),
                        (4,),
                        costs={4: bad_cost_val, 7: (25, 35, 0)},
                        times=TIMES,
                    )
        for bad_cost_type in (None, "025", (0, 25.0, 45), (False, 25, 45)):
            with self.subTest(bad_cost_type=bad_cost_type):
                with self.assertRaises(TypeError):
                    forecast(
                        (0, 0, 0),
                        (0, 0, 0),
                        (4,),
                        costs={4: bad_cost_type, 7: (25, 35, 0)},
                        times=TIMES,
                    )
        for bad_time in (0, -1, -35):
            with self.subTest(bad_time=bad_time):
                with self.assertRaises(ValueError):
                    forecast(
                        (0, 0, 0),
                        (0, 0, 0),
                        (4,),
                        costs=COSTS,
                        times={4: bad_time, 7: 22},
                    )
        for bad_time_type in (True, 35.0, "35", None, _SubInt(35)):
            with self.subTest(bad_time_type=bad_time_type):
                with self.assertRaises(TypeError):
                    forecast(
                        (0, 0, 0),
                        (0, 0, 0),
                        (4,),
                        costs=COSTS,
                        times={4: bad_time_type, 7: 22},
                    )

        # Bad duration, villager_cost, villager_seconds.
        for bad_kw in (
            {"duration": -1},
            {"villager_cost": -1},
            {"villager_seconds": 0},
            {"villager_seconds": -5},
        ):
            with self.subTest(bad_kw=bad_kw):
                with self.assertRaises(ValueError):
                    forecast((0, 0, 0), (0, 0, 0), (4,), **base_kwargs, **bad_kw)
        for bad_kw_type in (
            {"duration": True},
            {"duration": 90.0},
            {"duration": _SubInt(90)},
            {"villager_cost": False},
            {"villager_cost": 50.0},
            {"villager_seconds": True},
            {"villager_seconds": 25.0},
        ):
            with self.subTest(bad_kw_type=bad_kw_type):
                with self.assertRaises(TypeError):
                    forecast((0, 0, 0), (0, 0, 0), (4,), **base_kwargs, **bad_kw_type)


if __name__ == "__main__":
    unittest.main()
