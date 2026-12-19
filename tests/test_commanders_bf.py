from hashlib import sha256
import json
import unittest

import numpy as np

from tools.commanders_bf import CAPTAINS, PROBES, inputs, script
from tools.generals import LOG6
from tools.per_vm import Machine, Reader
from tools.read_probe import read_records
from training.commanders_check import RESULT
from training.opening_check import candidate
from training.per_eval import setup


class CommanderUpdateTests(unittest.TestCase):
    def test_script_is_the_one_under_mobilization_test(self):
        self.assertEqual(script(CAPTAINS[0]), candidate('BF'))
        report = json.loads(RESULT.read_text())
        self.assertEqual(inputs(), report['evidence'])
        for k, variants in (('play', CAPTAINS), ('probes', PROBES)):
            for item in variants:
                data = script(item).replace('\n', '\r\n').encode('ascii')
                self.assertEqual(sha256(data).hexdigest(), report[k]['scripts'][item.name]['sha256'])

    def test_change_at_next_pulse(self):
        vm = Machine(Reader(script(PROBES[1])), 1)
        x = setup(1, 4, (2, 8))
        x['can-train', '93'] = True
        x['building-type-count', 'barracks'] = 1
        for t, signal, mode in ((0, False, 0), (1, True, 0), (15, True, 2), (30, False, 0)):
            x['game-time',] = t
            x['town-under-attack',] = signal
            vm.scan(x)
            self.assertEqual(vm.goals[109][0], mode)
            if t == 1:
                self.assertFalse(vm.logs)
            else:
                packet = [f'ABP6 {k}={vm.logs[k][0]}' for k, _ in LOG6]
                record, = list(read_records(packet))
                self.assertEqual(record['alarm'], int(signal))
                self.assertEqual(record['mutual'], 2)
                if signal:
                    self.assertEqual(record['sent'], 5)
                    with self.assertRaises(ValueError):
                        list(read_records([s.replace('alarm=1', 'alarm=0') for s in packet]))

    def test_enemy_count_does_not_assume_an_alliance(self):
        vm = Machine(Reader(script(CAPTAINS[0])), 5)
        info = setup(5, 6, (1, 4))
        info['town-under-attack',] = np.ones(5, bool)
        info['players-stance',][1, 4] = 3
        info['player-in-game',][2, 8] = True
        info['players-stance',][2, 8] = info['stance-toward',][2, 8] = 3
        info['stance-toward',][3, 1] = 3
        info['town-under-attack',][4] = False
        vm.scan(info)
        np.testing.assert_equal(vm.goals[109], [2, 0, 0, 0, 0])
