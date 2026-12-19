from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.generals import ALARM, HANDLED, RECALLED
from tools.package_receipt import PACKING, assemble, generate
from tools.per_program import MODE
from tools.per_vm import Machine, Reader
from tools.roster import PLAY
from training.per_eval import setup
from training.receipt import PROTOCOL, plans, read_block
from training.receipt_check import REPORT as RULE_TESTS, cases, pattern_set
from training.receipt_eval import FFA, REPORT, gates
from training.receipt_review import REVIEW, review, sensitivity
from training.sentry import sampled
from training.waves import WAVES


class ReceiptTests(unittest.TestCase):
    def test_frozen_three_version_result(self):
        result = json.loads(REPORT.read_text())
        self.assertEqual(result['protocol'], PROTOCOL)
        self.assertEqual(result['decision'], gates(result))
        self.assertEqual(len(result['blocks']), 72)
        self.assertEqual(json.loads(REVIEW.read_text()), review(result))
        self.assertEqual(result['sustained_orders'], 4096*3*24)
        self.assertEqual(result['sustained_order_differences'], 0)
        self.assertEqual(result['sustained_result_differences'], 0)
        self.assertEqual({k for k, ok in result['decision']['gates'].items() if not ok}, {'retain_defense'})
        for totals in result['totals'].values():
            self.assertEqual(totals['decisions'], 79872*24)
            self.assertEqual(totals['scans'], 79872*346)
            self.assertEqual(totals['decisions'], sum(totals[k] for k in ('wait', 'research', 'train')))

    def test_exclude_whole_strata_and_reject_swapped_blocks(self):
        data = np.zeros((20, 512))
        data[::4] = 1
        groups = sensitivity(data)
        self.assertEqual(groups['together']['without']['delta'], 0)
        self.assertEqual(groups['together']['only']['delta'], 1)
        self.assertEqual(groups['normal']['without']['delta'], .25)
        self.assertRaises(ValueError, sensitivity, data[:-1])
        result = json.loads(REPORT.read_text())
        result['blocks'][:2] = reversed(result['blocks'][:2])
        self.assertRaises(ValueError, review, result)

    def test_sampling_all_sixteen_bit_patterns(self):
        x = pattern_set(16)
        reset_at = np.where(~x, np.arange(16)[:, None], 99).min(axis=0)
        active_at = np.where(x, np.arange(16)[:, None], -1).max(axis=0)
        expected = x[-1] | (reset_at < active_at)
        np.testing.assert_equal(sampled(x, 15, 'once', 1), expected)
        np.testing.assert_equal(sampled(x, 0, 'once', 1), x[0])
        self.assertRaises(ValueError, sampled, x, 14, 'once', 1)
        self.assertRaises(ValueError, sampled, x, 15, 'once', 4)

    def test_ongoing_vs_repeated_and_still_live(self):
        vm = Machine(Reader(generate(PLAY[1])), 5)
        x = setup(5, 8, (1, 7))
        for offset, pulse in [(0, [1, 1, 0, 0, 1]), (4, [1, 0, 1, 0, 1]),
                              (12, [1, 1, 0, 0, 1]), (15, [0, 0, 0, 0, 1])]:
            x['game-time',] = 1200+offset
            x['town-under-attack',] = np.array(pulse, bool)
            vm.scan(x)
        np.testing.assert_equal(vm.goals[ALARM], [0, 0, 0, 0, 1])
        np.testing.assert_equal(vm.goals[HANDLED], [0, 0, 0, 0, 1])
        np.testing.assert_equal(vm.goals[RECALLED], [0, 1, 1, 0, 0])
        np.testing.assert_equal(vm.goals[MODE], [0, 2, 2, 0, 2])
        self.assertEqual(cases(vm.reader, 5)['renewed'], 1)

    def test_isolated_seeds_and_schedules(self):
        pilot, formal = list(plans(True)), list(plans())
        self.assertEqual(len(pilot), 2)
        self.assertEqual(len(formal), 72)
        self.assertEqual([p['spec']['seed'] for p in pilot], [1940001, 1940002])
        self.assertEqual(formal[0]['spec']['seed'], 1941000)
        self.assertEqual(formal[59]['spec']['seed'], 1941043)
        self.assertEqual(formal[60]['spec']['seed'], 1942000)
        self.assertEqual([p['actor'] for p in formal[60:63]], [p['actor'] for p in formal[-3:]])
        self.assertEqual(formal[-1]['spec']['scenario'], 'sustained')

    def test_incompatible_cache_refused(self):
        spec = next(plans())
        with TemporaryDirectory() as directory:
            path = Path(directory)/'invalid.npz'
            np.savez_compressed(path, record=json.dumps(dict(plan=spec, identity='different')))
            self.assertRaises(ValueError, read_block, path, spec, PROTOCOL)

    def test_exact_recovery_does_not_override_a_failed_short_warning_gate(self):
        def info(effect):
            return dict(delta={'once': dict(gap=dict(delta=effect, ci95=[effect-1, effect+1]),
                                           exposed=dict(delta=-.04), points_pp=dict(ci95_pp=[-1, 1]))})
        good = dict(defense=dict(overall=info(30), modes={k: info(30) for k in WAVES}),
                    vs_previous=info(-3), ffa={k: dict(vs_instant=info(2), vs_latch=info(1)) for k in FFA},
                    sustained_order_differences=0, sustained_result_differences=0,
                    sustained_orders=3*4096*24, checks_passed=True)
        self.assertTrue(gates(good)['passed'])
        test = deepcopy(good)
        test['vs_previous'] = info(-4.01)
        self.assertFalse(gates(test)['passed'])
        for k in ('sustained_order_differences', 'sustained_result_differences', 'sustained_orders'):
            self.assertFalse(gates(dict(good, **{k: 1}))['passed'])

    def test_build_matches_exhaustive_record(self):
        record = json.loads(RULE_TESTS.read_text())
        self.assertTrue(record['passed'])
        self.assertEqual(record['exhaustive']['cases'], 65536)
        with TemporaryDirectory() as temp:
            result = assemble(Path(temp))
            self.assertEqual(result, json.loads(PACKING.read_text()))
            self.assertEqual([result[k]['archive_sha256'] for k in ('play', 'probes')], record['archives'])
