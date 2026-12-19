import unittest

import numpy as np

from tools.generals import KHAN, LOG6, PROBES, SALADIN
from tools.per_program import PULSE
from tools.per_vm import Machine, Reader
from tools.read_probe import read_records
from tools.relations import book
from tools.relay import RELIEF_LOG, render
from training.per_eval import setup
from training.relay import fight, scenario, transmit


def state(t, friends=(3,), invite=(), call=(), marks=(), cancel=(), army=10, alarm=False):
    x = setup(1, 1, (6,), friends)
    x['game-time',] = t
    x['military-population',] = army
    x['town-under-attack',] = alarm
    x['home-xy',] = np.array([[30, 30]])
    x['unit-type-count', '38'] = min(6, army)
    x['can-train', '38'] = True
    x['flare-xy',] = np.full((1, 9, 2), -1)
    for i, d in marks:
        x['flare-xy',][0, i] = (30+d, 30)
    if marks:
        x['unit-type-count', '274'] = 1
    for code, people in ((231, invite), (232, call), (233, cancel)):
        for i in people:
            x['taunt-detected', str(i), str(code)] = True
    return x


def messages(vm, fields):
    return [f'ABP6 {k}={vm.logs[k][0]}' for k, _ in fields]


class RelayChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readers = {c: Reader(render(c)) for c in (KHAN, SALADIN, PROBES[1])}

    def ready(self, cap=SALADIN, friends=(3,), invite=(3,)):
        vm = Machine(self.readers[cap], 1)
        vm.scan(state(600, friends, invite, army=0))
        return vm

    def test_either_order_but_only_a_pledged_guard(self):
        for point_first in (True, False):
            first, second = dict(marks=((3, 40),)), dict(call=(3,))
            if not point_first:
                first, second = second, first
            vm = self.ready()
            vm.scan(state(601, **first))
            self.assertFalse(vm.signals.sent[0])
            vm.scan(state(602, **second))
            self.assertEqual(vm.signals.sent[0], 38)
            self.assertEqual(vm.signals.troops[0], 6)
            self.assertFalse(vm.goals[PULSE][0])
            self.assertFalse(vm.orders['train', '38'][0])
            np.testing.assert_equal(vm.signals.point[0], [70, 30])
            vm.scan(state(603, **second))
            self.assertFalse(vm.signals.sent[0])
            vm.scan(state(615))
            self.assertTrue(vm.goals[PULSE][0])
            self.assertEqual(vm.goals[book(3).honored][0], 1)
        for vm in (self.ready(KHAN), self.ready(invite=())):
            vm.scan(state(601, call=(3,), marks=((3, 33),)))
            self.assertFalse(vm.signals.sent[0])

    def test_bad_requests_do_not_start_a_raid_or_spend_pledge(self):
        for case in (dict(alarm=True), dict(army=5), dict(marks=()), dict(marks=((3, 97),)),
                     dict(cancel=(3,)), dict(friends=()), dict(call=(6,)), dict(marks=((6, 13),))):
            vm = self.ready()
            x = state(602, **{**dict(call=(3,), marks=((3, 60),)), **case})
            x['worker-visible',] = np.ones((1, 9), bool)
            x['worker-xy',] = np.full((1, 9, 2), 40)
            vm.scan(x)
            self.assertFalse(vm.signals.sent[0])
            self.assertFalse(vm.orders['attack-now',][0])
            self.assertEqual(vm.goals[book(3).honored][0], 0)

    def test_expired_point_or_request_and_mixed_senders(self):
        vm = self.ready(friends=(3, 7), invite=(3, 7))
        vm.scan(state(601, friends=(3, 7), call=(3,), marks=((7, 15),)))
        self.assertFalse(vm.signals.sent[0])
        vm.scan(state(615, friends=(3, 7), army=0))
        vm.scan(state(627, friends=(3, 7), call=(7,)))
        self.assertFalse(vm.signals.sent[0])
        vm.scan(state(630, friends=(3, 7), army=0))
        vm.scan(state(636, friends=(3, 7), marks=((3, 10),)))
        self.assertFalse(vm.signals.sent[0])

    def test_pledges_compete_by_distance_and_leave_a_reserve(self):
        vm = self.ready(friends=(3, 7), invite=(3, 7))
        vm.scan(state(601, friends=(3, 7), call=(3, 7), marks=((3, 51), (7, 16)), army=8))
        np.testing.assert_equal(vm.signals.point[0], [46, 30])
        self.assertEqual(vm.signals.troops[0], 3)
        self.assertEqual(vm.goals[book(7).honored][0], 1)
        self.assertEqual(vm.goals[book(3).honored][0], 0)
        vm.scan(state(602, friends=(3, 7), call=(3,), marks=((3, 33),)))
        self.assertFalse(vm.signals.sent[0])

    def test_diagnostic_stream_rejects_partial_relief(self):
        vm = self.ready(PROBES[1])
        normal = messages(vm, LOG6)
        vm.scan(state(603, call=(3,), marks=((3, 20),)))
        urgent = messages(vm, RELIEF_LOG)
        joined = normal+urgent+normal
        self.assertEqual(len(list(read_records(joined))), 2)
        self.assertEqual(list(read_records(joined, urgent=True))[0]['utime'], 603)
        for bad in (normal+urgent[:-1], urgent[:3]+['ABP6 uunit=109']+urgent[4:]):
            with self.assertRaises(ValueError):
                list(read_records(bad))

    def test_two_controllers_and_public_messages(self):
        battle, bus = scenario(1, 150420, 32)
        data = transmit(battle, bus, 1, 'D', probe=True)
        np.testing.assert_equal(data['issued'], np.maximum(bus.marker, bus.message))
        result = fight(battle, 1, data)
        self.assertTrue((result['travel'] > data['issued']).all())
        self.assertTrue((result['caught'] <= result['arrived']).all())
