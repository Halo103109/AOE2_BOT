"""Reproduce the limitations of the frozen 0.5.6 ZIP, without prescribing future behaviour.

The VM observes orders, never native pathfinding, executed attacks or casualties.
"""
from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from zipfile import ZipFile

import numpy as np

from tools.per_program import MODE
from tools.per_vm import Machine, Reader
from tools.relations import COVERED, RAID
from training.per_eval import setup


ARCHIVE = Path(__file__).resolve().parents[1] / "candidates/AOE2_BOT-Commanders-056.zip"


def visible_worker(spears):
    n = len(spears)
    board = setup(n, 1, (2,))
    board["game-time",] = 1800
    board["military-population",] = 12
    for unit in ("38", "24"):  # six knights and six crossbowmen
        board["unit-type-count", unit] = 6
    board["worker-xy",] = np.full((n, 9, 2), -1)
    board["worker-xy",][:, 2] = (40, 50)
    board["worker-visible",] = np.zeros((n, 9), bool)
    board["worker-visible",][:, 2] = True
    for unit, count in (("villager", 1), ("93", spears)):
        board["players-unit-type-count", unit] = np.zeros((n, 9), int)
        board["players-unit-type-count", unit][:, 2] = count
    return board


class Native056Evidence(TestCase):
    @classmethod
    def setUpClass(cls):
        digest = sha256(ARCHIVE.read_bytes()).hexdigest()
        if digest != "ecaa67d21be8dd8a112e9639baa7461f925c08357bf8c5d24eb8d65532cffa16":
            raise ValueError("Expected the original 0.5.6 playtest archive")
        with ZipFile(ARCHIVE) as z:
            cls.control = Reader(z.read("resources/_common/ai/AB-Control.per").decode("ascii"))

    def test_spear_warning_lowers_score_but_the_same_knights_are_sent(self):
        board = visible_worker([0, 3, 12])
        vm = Machine(self.control, 3).scan(board)
        np.testing.assert_array_equal(vm.goals[MODE], [2, 2, 2])
        np.testing.assert_array_equal(vm.goals[COVERED], [0, 1, 1])
        np.testing.assert_array_equal(vm.goals[RAID], [96, 48, 48])
        np.testing.assert_array_equal(vm.signals.sent, [38, 38, 38])
        np.testing.assert_array_equal(vm.signals.troops, [6, 6, 6])
        np.testing.assert_array_equal(vm.signals.point, [[40, 50]] * 3)
        self.assertEqual(vm.orders["up-target-point", "170", "2", "-1", "0"].tolist(), [1, 1, 1])

    def test_moving_worker_does_not_get_a_new_order_before_cooldown(self):
        board = visible_worker([0])
        vm = Machine(self.control, 1).scan(board)
        self.assertEqual(vm.signals.point.tolist(), [[40, 50]])
        board["worker-xy",][0, 2] = (60, 65)
        board["players-unit-type-count", "93"][0, 2] = 12
        for elapsed in range(15, 90, 15):
            board["game-time",] = 1800 + elapsed
            vm.scan(board)
            self.assertFalse(vm.signals.troops.any())
            self.assertFalse(vm.orders["attack-now",].any())
        board["game-time",] = 1890
        vm.scan(board)
        self.assertEqual(vm.signals.point.tolist(), [[60, 65]])

    def test_existing_camp_or_foundation_blocks_another_even_with_surplus(self):
        board = setup(3, 1, (2,))
        board["game-time",] = 2700
        board["current-age",] = 3
        board["wood-amount",] = 3000
        board["unit-type-count", "villager"] = 89
        buildings = ("lumber-camp", "mining-camp", "mill", "barracks", "stable",
                     "archery-range", "siege-workshop")
        for building in buildings:
            board["can-build", building] = True
            board["building-type-count", building] = np.array([0, 0, 1])
            board["building-type-count-total", building] = np.array([0, 1, 1])
        vm = Machine(self.control, 3).scan(board)
        for building in buildings:
            with self.subTest(building=building):
                self.assertEqual(vm.orders["build", building].tolist(), [1, 0, 0])

    def test_ram_can_be_trained_but_is_never_selected_by_a_direct_order(self):
        board = visible_worker([0])
        board["wood-amount",] = 800
        board["gold-amount",] = 500
        board["building-type-count", "siege-workshop"] = 1
        board["building-type-count-total", "siege-workshop"] = 1
        board["can-train", "battering-ram"] = True
        vm = Machine(self.control, 1).scan(board)
        self.assertEqual(vm.orders["train", "battering-ram"].tolist(), [1])
        selected = {order[2] for rule in self.control.rules for order in rule.orders
                    if order[0] == "up-find-local"}
        self.assertEqual(selected, {"38", "24", "358", "93", "4", "6", "7"})
