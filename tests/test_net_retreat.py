import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools import net_lure, net_retreat_data, net_retreat_job
from training import net_retreat as fire


def dummy(split):
    cases = (case for i in range(net_lure.SPLITS[split]) for case in net_lure.design()[split, i])
    return b''.join(fire.ROW_FIRE.pack(*net_lure.vector(case), .2, .1, .05, .07) for case in cases)


class TestFire(unittest.TestCase):
    def test_label_signature_and_independent_holdout(self):
        raw = dummy('test')
        panel = fire.decode_fire(raw, 'test')
        self.assertEqual(panel['x'].shape, (768, 12))
        self.assertEqual(int(panel['gate'].sum()), 640)
        for bad in (raw[:-1], raw[:-44] + raw[:44], b'\xff' + raw[1:]):
            with self.assertRaises(ValueError):
                fire.decode_fire(bad, 'test')
        a = fire.baselines(panel)
        self.assertFalse(a['attack'].any())
        for x, action in zip(panel['x'], a['range'], strict=True):
            self.assertEqual(action, not (x[4] and not x[8]) and x[9] <= (6 if x[5] else 9))

    def test_empty_tc_and_ties_preserve_native(self):
        data = fire.decode_fire(dummy('valid'), 'valid')
        m = dict(w1=[[0] * 12], b1=[0], w2=[[0]] * 4, b2=[0] * 4)
        regret, n = fire.fire_key(m, data)
        self.assertAlmostEqual(regret, .07)
        self.assertEqual(n, 0)
        m['b2'][3] = 1
        regret, n = fire.fire_key(m, data)
        self.assertAlmostEqual(regret, .07 / 6)
        self.assertEqual(n, 480)

    def test_colab_notebook_excludes_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(ValueError):
                net_retreat_data.prepare({'train': [], 'valid': [], 'test': []}, path)
            for split in ('train', 'valid'):
                (path / (split + '.bin')).write_bytes(dummy(split))
            job = net_retreat_job.save(path)
            self.assertEqual(job, net_retreat_job.save(path))
            book = json.loads((path / 'net_068.ipynb').read_bytes())
            self.assertEqual(len(book['cells']), 6)
            code = [''.join(c['source']) for c in book['cells'][1:]]
            ast.parse('\n'.join(code))
            self.assertIn(job, code[1])
            self.assertIn('fire_fit(datasets', code[3])
            self.assertNotIn("'test':", code[1])
            self.assertNotIn('AB-Core.per', code[0])

    def test_paired_arms(self):
        rows = net_lure.design()['valid', 0]
        x = net_lure.vector(rows[0])
        samples = [dict(seed=i+1, reverse=side, stay=dict(loss=30., dealt=20.),
                        leave=dict(loss=10., dealt=10.)) for side in (True, False) for i in range(3)]
        r = fire.ROW_FIRE.unpack(fire.serialize([dict(samples=samples, x=x, cost=100)]))
        self.assertEqual(list(r[:12]), x)
        self.assertAlmostEqual(r[-1], .07)
        self.assertAlmostEqual(r[-2], 0.)
