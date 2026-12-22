"""Validate the archived official branch outcomes without any private files."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_wall_check as walls, host_world_check as world


class HostWalls(TestCase):
    def setUp(self):
        self.data = json.loads(walls.RECEIPT.read_bytes())

    def test_defense_gate_and_no_request_controls(self):
        walls.check(self.data)
        d = self.data["samples"]
        self.assertEqual(d["stone"]["gate_completed"], 227)
        self.assertEqual(d["wood"]["gate_completed"], 147)
        self.assertEqual(d["stone"]["issued"][:4], d["wood"]["issued"][:4])
        self.assertEqual(d["gate-short"]["survivors"], 4)
        self.assertEqual(self.data["rules"]["build-wall"] - self.data["rules"]["build-gate"], 1)
        for case in ("enemy", "silent", "disabled", "wall-escrow"):
            self.assertEqual(d[case]["issued"], [])

    def test_do_not_hide_side_effects_or_wrong_budget(self):
        for name, key, value in (("enemy", "constructed", 1), ("gate-short", "replaced", 1),
                                 ("silent", "spent", [0, 1, 0, 0]), ("wood", "survivors", 1),
                                 ("stone", "gate_completed", None), ("stone", "approximations", [])):
            data = deepcopy(self.data)
            data["samples"][name][key] = value
            with self.assertRaises(ValueError):
                walls.check(data)
        with self.assertRaises(ValueError):
            walls.check(dict(self.data, training_eligible=True))

    def test_adapter_rejects_missing_wrong_or_unrecognized_shape(self):
        gate = dict(id=5, class_id=39, producer_id=118, speed=0, age=2, hp=800, time_s=10, los=3,
                    armors={"4": 2, "3": 6}, collision=[2, .5], clearance=[2, .5],
                    cost=dict(food=0, wood=10, gold=2, stone=8))
        result = world.gate_spec(gate, 5)
        self.assertEqual((result["footprint"], result["footprint_height"]), (4, 1))
        self.assertEqual(result["cost"], [0, 10, 2, 8])
        for change in (dict(id=6), dict(age=None), dict(speed=1), dict(class_id=27),
                       dict(collision=[.5, 2]), dict(clearance=[2, 2]), dict(producer_id=0),
                       dict(cost={}), dict(time_s=False), dict(armors={})):
            with self.assertRaises(ValueError):
                world.gate_spec(dict(gate, **change), 5)
