from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
    from tools import net_choice_job as job
    from training import net_choice as c
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    np = None


@unittest.skipUnless(np is not None, 'NumPy training tools required')
class TestChoiceNotebook(unittest.TestCase):
    def test_rebuilds_without_any_test_inputs(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            for k in ('train', 'valid'):
                raw = c.ROW.pack(5, 2, 0, 2, 0, 4, 155000, 1, 1)
                (path / (k + '.bin')).write_bytes(raw * c.NAMES[k])
            first, nb = job.notebook(path)
            self.assertEqual(len(nb['cells']), 6)
            combined = ''.join(''.join(cell['source']) for cell in nb['cells'])
            self.assertIn('torch.cuda.is_available()', combined)
            self.assertIn('smoke(datasets', combined)
            self.assertIn('resume=', combined)
            self.assertNotIn('test.bin', combined)
            self.assertNotIn('test.npz', combined)
            self.assertNotIn('drive.mount', combined)
            self.assertEqual(len(first), 64)
            self.assertIn(first, combined)
