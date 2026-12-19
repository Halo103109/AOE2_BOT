import json
import unittest

from tools.per_program import Program
from tools.per_vm import Reader
from training.farm_check import Renew, digest_renewal
from training.muster_eval import evaluate
from training.muster_run import digest
from training.opening_check import FOLDER


class FarmTests(unittest.TestCase):
    def test_count_excludes_spent_but_keeps_pending_farms(self):
        program = Program()
        program.rule(['(true)'], ['(set-goal 101 1)'])
        machine = Renew(Reader(program.text()), {}, 'normal', 2)
        machine.sent['build_farm'] = 3
        state = dict(tasks={'villager-2': 'gather:food:farm_patch'}, counts=dict(villager=3, farm=2),
                     stock={'pop': 2}, checks=[540, 670, 840, 1000], events=[
                         dict(time=1, entityId='villager-1', to='gather:food:farm_patch'),
                         dict(time=600, entityId='villager-1', to='idle')])
        self.assertEqual(machine.snapshot(state, 1000)['building-type-count-total', 'farm'], 3)
        machine.refresh = True
        now = machine.snapshot(state, 1000)
        self.assertEqual(now['building-type-count-total', 'farm'], 2)
        self.assertEqual(now['building-type-count', 'farm'], 1)
        state['counts']['farm'] = 1
        with self.assertRaises(ValueError):
            machine.snapshot(state, 1000)

    def test_both_production_budgets_pass_with_identical_openings(self):
        reference = json.loads((FOLDER/'validation.json').read_text())['results']
        for title, token in (('muster', digest()), ('farms', digest_renewal())):
            data = json.loads((FOLDER/(title+'.json')).read_text())
            self.assertEqual(token, data['fingerprint'])
            recomputed = evaluate(data['results'])
            self.assertTrue(recomputed['passed'])
            for key in recomputed:
                self.assertEqual(data[key], recomputed[key])
            for row in data['results']:
                anchor = reference[row['code']][row['index']]
                self.assertEqual(anchor['dsl_sha256'], row['opening'])
                self.assertEqual(anchor['script'], row['script'])
                self.assertTrue(row['cli'])
                self.assertFalse(row['warnings'] or row['late'] or row['debt'] or row['missing'])
                self.assertIsNotNone(row['military']['1500']['eight'])
