"""Verify the complete notebook, candidate comparisons and isolated XS function."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import net_wave, net_wave_job as job, net_wave_report as report, net_wave_xs as xs
from training import net_wave as train


def fixture(split):
    cases = (r for i in range(net_wave.SPLITS[split]) for r in net_wave.entries(split, i))
    return train.wave_pack([dict(case=c, paired=30 - 50*(i % 4 == 0)) for i, c in enumerate(cases)])


class WaveJob(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.valid = fixture('valid')

    def test_only_fit_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'train.bin').write_bytes(fixture('train'))
            (root/'valid.bin').write_bytes(self.valid)
            key, book = job.notebook(root)
            self.assertEqual(len(key), 64)
            self.assertEqual(book['metadata']['accelerator'], 'GPU')
            self.assertEqual(len(book['cells']), 6)
            self.assertEqual(set(job.panels(root)), {'train', 'valid'})
            for cell in book['cells'][1:]:
                compile(''.join(cell['source']), 'net_073.ipynb', 'exec')
            # No final-trial bytes may affect the training notebook or the job id.
            (root/'test.bin').write_bytes(b'never read this')
            self.assertEqual((key, book), job.notebook(root))
            altered = bytearray(self.valid)
            altered[7] ^= 1
            (root/'valid.bin').write_bytes(altered)
            self.assertNotEqual(key, job.program(root)[0])
            (root/'valid.bin').write_bytes(self.valid[:-1])
            with self.assertRaises(ValueError):
                job.program(root)

    def test_grouped_controls(self):
        p = train.wave_decode(self.valid, 'valid')
        for name, pick in train.wave_controls(p).items():
            result = report.outcomes(p, pick)
            self.assertEqual(result['totals'][name], result['totals']['model'])
            self.assertEqual(result['intervals'][name]['mean'], 0)
            self.assertEqual(result['intervals'][name]['groups'], 512)
            self.assertEqual(result['sign_changes'], 512)
            self.assertFalse(result['eligible'])
            json.dumps(result, allow_nan=False)

    def test_reject_invalid_decisions_and_outcomes(self):
        p = train.wave_decode(self.valid, 'valid')
        pick = p['gate'].copy()
        for bad in (pick.reshape(-1, 1), pick[:-1], pick.astype(int), None):
            with self.assertRaises(ValueError):
                report.outcomes(p, bad)
        for field, bad in (('paired', p['paired'][:-1]), ('gate', ~pick),
                           ('targets', p['targets']+1), ('targets', p['targets']*np.nan)):
            with self.assertRaises(ValueError):
                report.outcomes(dict(p, **{field: bad}), pick)

    def test_private_goals(self):
        model = dict(w1=[[1]*12]*32, b1=[0]*32, w2=[[0]*32]*3+[[2]*32], b2=[0]*4)
        text = xs.render(model)
        self.assertIn('void abWave()', text)
        self.assertIn('xsGetGoal(12700)', text)
        self.assertIn('xsSetGoal(12715, ', text)
        self.assertEqual(xs.decode(text), model)
        with self.assertRaises(ValueError):
            xs.decode(text.replace('12700', '12400'))
        with self.assertRaises(ValueError):
            xs.render(dict(model, w1=[[1]*12], b1=[0], w2=[[0]]*4))
