import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from tools.export_per import AI, VARIANTS, build, compile_program
from tools.per_program import Program, compile_weights
from tools.per_vm import Machine, Reader
from tools.read_probe import read_records
from training.per_eval import OUT, TROOPS, generate_states, setup, supply
from training.production import warm_start


class PerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scripts = {v.name: Reader(compile_program(v)) for v in VARIANTS}

    def test_distribution_reproducibility(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp)/'candidate'
            for i in range(2):
                built = build(dest)
                self.assertEqual(built['scripts'], json.loads(OUT.read_text())['scripts'])
            with ZipFile(dest.with_suffix('.zip')) as archive:
                self.assertEqual(len(archive.infolist()), 6)
                for variant in VARIANTS:
                    marker = (AI/(variant.name+'.ai')).as_posix()
                    self.assertEqual(archive.read(marker), b'')
                    body = archive.read((AI/(variant.name+'.per')).as_posix()).decode('ascii')
                    self.assertNotIn('(load ', body)
                    self.assertNotIn('cc-players', body)
                    self.assertNotIn('xs-script', body)
                    self.assertEqual('up-log-data' in body, variant.probe)

    def test_arbitrary_slots_diplomacy_and_exit(self):
        rng = np.random.default_rng(8073)
        n = 3500
        rows = np.arange(n)
        me = rng.integers(1, 9, n)
        info = setup(n, me, ())
        machine = Machine(self.scripts['AB-General'], n)
        for pulse in range(3):
            active = rng.random((n, 9)) > .22
            active[:, 0] = False
            active[rows, me] = True
            relation = rng.choice([1, 2, 3], size=active.shape, p=[.71, .19, .10])
            outgoing = relation.copy()
            incoming = relation.copy()
            incoming[rng.random(active.shape) < .15] = 2
            info['player-in-game',] = active
            info['stance-toward',] = outgoing
            info['players-stance',] = incoming
            info['game-time',] = 15*pulse
            machine.scan(info)
            other = active & (np.arange(9) != me[:, None])
            wanted = other & (outgoing == 1)
            mutual = wanted & (incoming == 1)
            modes = (mutual.sum(axis=1) >= 4) & np.all(other == mutual, axis=1)
            self.assertTrue(modes.any())
            np.testing.assert_array_equal(machine.goals[109], modes)
            np.testing.assert_array_equal(machine.goals[106], wanted.sum(axis=1))
            ranks = (np.arange(9)-me[:, None]) % 8
            expected = np.where(wanted.any(axis=1), np.where(wanted, ranks, 99).argmin(axis=1), 0)
            np.testing.assert_array_equal(machine.sns['sn-target-player-number'], expected)
        info[('player-in-game',)][:] = False
        info[('game-time',)] = 45
        info[('military-population',)] = 45
        machine.scan(info)
        self.assertTrue((machine.goals[108] == 0).all())
        self.assertTrue((machine.goals[109] == 0).all())
        self.assertNotIn(('attack-now',), machine.orders)

    def test_timer_defense_and_legal_mask(self):
        states, mask = generate_states(4, 9)
        mask[:, :4] = False
        mask[0, 0], mask[1, 1], mask[2, 2] = True, True, True
        states[:] = 0
        states[2, 12] = 1
        machine = Machine(self.scripts['AB-Counter'], 4)
        info = setup(4, 6, [3])
        info[('town-under-attack',)] = np.array([1, 0, 0, 1], dtype=bool)
        info[('military-population',)] = 18
        supply(info, states, mask, 3)
        machine.scan(info)
        np.testing.assert_array_equal(machine.goals[112], [1, 11, 3, 0])
        np.testing.assert_array_equal(machine.orders['attack-now',], [0, 1, 1, 0])
        info[('game-time',)] = 14
        self.assertFalse(machine.scan(info).commands)
        info[('game-time',)] = 15
        self.assertTrue(machine.scan(info).commands)
        self.assertNotIn(('attack-now',), machine.orders)
        info[('game-time',)] = 75
        self.assertIn(('attack-now',), machine.scan(info).orders)
        info[('game-time',)] = 90
        info[('current-age',)] = 1
        self.assertFalse(machine.scan(info).commands)

    def test_equal_logits_and_gate_on_upgrades(self):
        # Zero the parameters in an in-memory program and read it back.
        from tools.per_program import start, roster, set_target
        p = Program()
        start(p)
        roster(p)
        set_target(p)
        compile_weights(p, None, warm_start()*0)
        body = compile_program(VARIANTS[0])
        suffix = body[body.index('; Stable argmax'):]
        machine = Machine(Reader(p.text()+suffix), 4)
        info = setup(4, 1, [2])
        info['can-train', TROOPS[0]] = [1, 0, 0, 0]
        info['can-train', TROOPS[1]] = np.array([1, 1, 1, 1])
        info['can-research', 'ri-pikeman'] = np.array([1, 1, 1, 0])
        info['research-completed', 'ri-pikeman'] = np.array([0, 1, 0, 0])
        machine.scan(info)
        np.testing.assert_array_equal(machine.goals[112], [1, 2, 11, 0])

    def test_probe_rejects_invalid_log(self):
        machine = Machine(self.scripts['AB-Probe'], 1)
        machine.scan(setup(1, 3, (1, 2)))
        lines = ['[00:12] ABP3 %s=%d' % (k, v[0]) for k, v in machine.logs.items()]
        record = list(read_records(['unrelated']+lines))[0]
        self.assertEqual((record['start'], record['target'], record['choice']), (3, 1, 4))
        for damaged in (lines[:-1], lines+lines[:1], lines[:-1]+['ABP3 end=6']):
            with self.assertRaises(ValueError):
                list(read_records(damaged))

    def test_parser_rejects_broken_rules(self):
        for bad in ('(defrule (true) => (set-goal 33 0))', '(defrule (true) => (set-goal 120 2147483648))',
                    '(defrule (true) => (train 99999))', '(defrule (true) => (cc-players-unit-count))',
                    '(defrule (true) => (set-goal 120 1)', '(load "other")',
                    '(defrule (true) => '+' (set-goal 125 1)\n'*32+')'):
            with self.assertRaises(ValueError):
                Reader(bad)

    def test_frozen_report(self):
        data = json.loads(OUT.read_text())
        self.assertTrue(data['passed'])
        for key in ('general', 'crowd'):
            group = data['random'][key]
            self.assertEqual(group['n'], 16384)
            self.assertEqual(group['integer_to_per'], 1)
            self.assertGreater(group['float_to_integer'], .95)
            self.assertGreater(group['wait_only'], 0)
            self.assertGreater(group['upgrades'], 0)
            self.assertTrue(all(x['integer_count'] > 0 for x in group['actions'].values()))
