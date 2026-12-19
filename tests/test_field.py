import json
import unittest

from tools.field import CANDIDATES, render
from tools.per_vm import Machine, Reader
from tools.read_probe import read_records
from training.field_eval import OUT, generate, scan
from training.per_eval import setup


class FieldTests(unittest.TestCase):
    def test_switch_layout_on_defeat_and_diplomacy(self):
        machine = Machine(Reader(render(CANDIDATES[0])), 1)
        data = setup(1, 4, [1, 2, 5, 7])
        expected = [1, 0, 2, 0, 2, 0]
        for t in range(6):
            if t == 1:
                data['player-in-game',][0, 5] = False
            if t == 2:
                for kind in ('stance-toward', 'players-stance'):
                    data[kind,][0, 1] = 2
            if t == 3:
                data['player-in-game',][0, 1] = False  # 1v2 or FFA
            if t == 4:
                data['player-in-game',][0, 7] = False  # duel
            if t == 5:
                data['players-stance',][0, 2] = 3
            data['game-time',] = t*15
            machine.scan(data)
            self.assertEqual(machine.goals[109][0], expected[t])

    def test_nonadjacent_slots_and_both_probe_modes(self):
        machine = Machine(Reader(render(CANDIDATES[1])), 1)
        for t, enemies in enumerate(((6,), (1, 4), (1, 4, 6, 7))):
            data = setup(1, 8, enemies)
            data['game-time',] = t*15
            machine.scan(data)
            lines = [f'ABP4 {key}={value[0]}' for key, value in machine.logs.items()]
            packet = list(read_records(lines))[0]
            self.assertEqual(packet['mode'], (2, 0, 1)[t])
            self.assertEqual(packet['target'], min(enemies))

    def test_scores_and_request_parity(self):
        raw, valid = generate(224, 813)
        for variant in CANDIDATES:
            data = setup(len(raw), 6, [1, 3], [7])
            scan(Machine(Reader(render(variant)), len(raw)), data, raw, valid, 1, variant.probe)

    def test_held_out(self):
        report = json.loads(OUT.read_text())
        self.assertTrue(report['passed'])
        self.assertEqual(report['older_branch_checks'], 32768)
        for r in [report['random'], *report['continuous'].values()]:
            self.assertGreater(r['float_to_integer'], .95)
            self.assertTrue(all(n > 0 for n in r['counts'].values()))
            self.assertEqual(r['integer_to_per'], 1)
            self.assertEqual(r['duplicate']+r['illegal'], 0)
