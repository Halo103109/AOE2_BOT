import json
import unittest

import numpy as np

from tools.export_per import VARIANTS, compile_program
from tools.per_vm import Reader
from training.availability import audit, cases, OUT as AUDIT
from training.guard_eval import CANDIDATE, OUT, choose, fixed
from training.production import from_file, quantize
from training.per_eval import GENERAL


class GuardTests(unittest.TestCase):
    def test_upper_bound_on_first_order(self):
        self.assertEqual(json.loads(AUDIT.read_text()), audit())
        script = Reader(compile_program(CANDIDATE))
        self.assertEqual(fixed(script, False), [100, 0, 20, 0])
        self.assertEqual(fixed(script, True), [104, 0, 16, 0])

    def test_failed_guard_is_off_by_default(self):
        result = json.loads(OUT.read_text())
        self.assertFalse(result['passed'])
        self.assertLess(result['restricted']['ci95_pp'][1], 0)
        self.assertTrue(all(not v.guard for v in VARIANTS))
        case = result['temporary_duel_example']
        self.assertGreater(case['base']['points'], case['guard']['points'])
        self.assertEqual(case['guard']['steps'][2]['op'], 'upgrade')
        self.assertLess(case['guard']['steps'][6]['stock'][2], case['base']['steps'][6]['stock'][2])

    def test_natural_wait_clears_streak(self):
        raw, mask, _ = cases()
        start = np.full(len(raw), 2)
        w = quantize(from_file(GENERAL))
        raw[:, 3] = 4
        first, reset = choose(w, raw, mask, start)
        self.assertTrue((reset == 0).all())
        np.testing.assert_array_equal(first, choose(w, raw, mask)[0])
        raw[:, 3] = 0
        mask[:, :4] = False
        move, reset = choose(w, raw, mask, start)
        self.assertTrue((move == 4).all())
        self.assertTrue((reset == 0).all())
