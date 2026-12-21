"""Reproducible CPU checks on the order study before acquiring a GPU."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools import net_early as sim, net_early_job as job
from training import net_early as e


def synth(split):
    for i in range(sim.SPLITS[split]):
        for case in sim.entries(split, i):
            yield dict(case=case, paired=(case['seed'] % 20000001 - 10000000)/100000)


class EarlyLearning(unittest.TestCase):
    def test_four_seed_input(self):
        rows = list(synth('valid'))
        raw = e.early_serialize(rows)
        data = e.early_decode(raw, 'valid')
        self.assertEqual(data['x'].shape, (768*32, 12))
        self.assertTrue((data['x'] <= 15).all())
        self.assertEqual(data['paired'].shape, (768, 4))
        expected = sum(r['paired'] for r in rows[:4])/4
        np.testing.assert_allclose(data['targets'][:32, 0], expected)
        for i, x in enumerate(data['x'][::32]):
            c = rows[i*4]['case']
            self.assertEqual(x[:6].tolist(), c['own'] + c['known'])
        self.assertTrue((data['gate'] == (data['stock'][:, 0] >= 69)).all())
        for bad in (raw[:-1], raw + b'x', raw[:1]+bytes([200])+raw[2:]):
            with self.assertRaises(ValueError):
                e.early_decode(bad, 'valid')
        rows[0], rows[4] = rows[4], rows[0]
        with self.assertRaises(ValueError):
            e.early_serialize(rows)
        with self.assertRaises(ValueError):
            e.early_serialize(rows[1:])

    def test_linear_reduction(self):
        panel = e.early_decode(e.early_serialize(list(synth('valid'))), 'valid')
        r = np.random.default_rng(184)
        w, b, v, c = [r.normal(size=s) for s in ((32, 12), 32, (4, 32), 4)]
        h = np.maximum(0, panel['x'][:64]/8 @ w.T + b)
        predictions = (h @ v.T + c)*[100., 10., 10., 1.]
        for prices in e.EARLY_PENALTIES:
            ww, bb, vv, cc = e.early_fold((w, b, v, c), prices)
            z = np.maximum(0, panel['x'][:64]/8 @ ww.T + bb) @ vv.T + cc
            np.testing.assert_allclose(z[:, 3]*100, predictions @ [1, 2, -prices[0], -prices[1]])
            self.assertFalse(z[:, :3].any())
        controls = e.early_controls(panel)
        self.assertEqual(e.early_rank(controls['archer'], panel), (0, 0, 0, 0, 0))
        self.assertFalse((controls['gatherers'] & ~controls['reserve']).any())
        model = dict(w1=[[0]*12], b1=[0], w2=[[0]]*4, b2=[0]*4)
        self.assertFalse(e.early_pick(model, panel).any())
        model['b2'][3] = 1
        np.testing.assert_array_equal(e.early_pick(model, panel), controls['reserve'])

    def test_embedded_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for split in ('train', 'valid'):
                (folder / (split + '.bin')).write_bytes(e.early_serialize(list(synth(split))))
            version = job.save(folder)
            self.assertEqual(len(version), 64)
            nb = json.loads((folder/'net_070.ipynb').read_bytes())
            self.assertEqual(len(nb['cells']), 6)
            self.assertNotIn("'test': '", ''.join(nb['cells'][2]['source']))
            self.assertIn(version, ''.join(nb['cells'][2]['source']))
            self.assertIn('early_smoke', ''.join(nb['cells'][3]['source']))
            self.assertIn('early_fit', ''.join(nb['cells'][4]['source']))
            self.assertIn('early_finish', ''.join(nb['cells'][5]['source']))
