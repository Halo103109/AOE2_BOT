"""Unit tests for tools.net_tc_occupancy."""

from __future__ import annotations

import copy
import math
import unittest

from tools.net_tc_occupancy import BUCKETS, REQUIRED, summarize


def row(seconds=1.0, queue=None, food=50, room=1, villagers=10, goal=20, present=True, **extra):
    return {"seconds": seconds, "queue": [] if queue is None else queue, "food": food,
            "room": room, "villagers": villagers, "goal": goal, "present": present, **extra}


class TownCenterOccupancyTest(unittest.TestCase):
    def test_priority_order_and_all_buckets(self):
        samples = [
            row(1.5, present=False, food=0, room=-2, villagers=20, goal=20),
            row(2.0, queue=["villager", "loom"], food=0, room=-1, villagers=25, goal=20),
            row(2.5, queue=["loom", "villager"], food=0, room=-1, villagers=25, goal=20),
            row(3.0, food=0, room=-3, villagers=20, goal=20),
            row(3.5, food=49, room=0, villagers=19, goal=20),
            row(4.0, food=49, room=1, villagers=19, goal=20),
            row(4.5, food=50, room=0, villagers=19, goal=20),
            row(5.0, food=50, room=1, villagers=19, goal=20, seat=1, note="extra"),
        ]
        before = copy.deepcopy(samples)
        self.assertEqual(summarize(samples), {
            "absent": 1.5, "villager": 2.0, "research": 2.5, "idle_at_goal": 3.0,
            "idle_both": 3.5, "idle_food": 4.0, "idle_room": 4.5, "idle_other": 5.0, "total": 26.0,
        })
        self.assertEqual(samples, before)

    def test_boundaries_and_fsum_precision(self):
        samples = [
            row(0.1, food=49, room=-2, villagers=0, goal=1),
            row(0.1, food=50, room=-5, villagers=0, goal=1),
            row(0.1, food=0, room=0, villagers=0, goal=0),
            row(0.1, food=50, room=1, villagers=5, goal=4),
            *[row(0.1, food=50, room=1, villagers=3, goal=4) for _ in range(6)],
        ]
        res = summarize(samples)
        self.assertEqual(set(res), {*BUCKETS, "total"})
        self.assertEqual((res["idle_both"], res["idle_room"], res["idle_at_goal"]), (0.1, 0.1, 0.2))
        self.assertEqual((res["idle_other"], res["villager"], res["total"]), (math.fsum([0.1] * 6), 0.0, 1.0))
        self.assertEqual(summarize([row(seconds=5, food=0, room=1)])["idle_food"], 5.0)

    def test_rejects_contradictory_and_invalid_inputs(self):
        for queue in (["villager"], ["loom"]):
            with self.subTest(contradiction=queue), self.assertRaises(ValueError):
                summarize([row(present=False, queue=queue)])
        bad = {
            "seconds": (0, -1, -0.1, True, False, math.nan, math.inf, -math.inf, "1", None, 10**400),
            "present": (0, 1, None, "true"),
            "queue": ("villager", ("villager",), None, [1], [""], ["  "], ["villager", 2], ["villager", ""]),
            "food": (-1, True, False, 50.0, "50", None),
            "room": (True, False, 1.0, "1", None),
            "villagers": (-1, True, 1.0, None),
            "goal": (-1, False, 1.0, None),
        }
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=str(value)[:12]), self.assertRaises(ValueError):
                    summarize([row(), {**row(), key: value}])
        for key in REQUIRED:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                summarize([{k: v for k, v in row().items() if k != key}])
        for samples in ([], (), None, "rows", row(), [None], [[1]]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                summarize(samples)


if __name__ == "__main__":
    unittest.main()
