import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from training.colab_jobs import ARTIFACTS, jobs, prepare, progress, read_status


class ColabJobsTest(unittest.TestCase):
    def setUp(self):
        self.job = jobs()['raid-replication']
        self.state = dict(step=3000, target=3000, config=self.job['config'],
                          updated='2026-12-19T12:00:00+00:00', phase='completed',
                          checkpoint_verified=True, test={'gain': 0.1}, stress={'gain': -0.2})

    def test_make_notebook(self):
        book = prepare(self.job)
        source = ''.join(''.join(c['source']) for c in book['cells'] if c['cell_type'] == 'code')
        self.assertIn('seed = 20261220', source)
        self.assertEqual(source.count('seed=seed, batch=batch'), 2)
        self.assertIn('target_steps = 3000', source)
        with self.assertRaises(ValueError):
            prepare(jobs()['personality'])

    def test_pilot_and_mismatched_run(self):
        state = dict(self.state, step=200, target=200)
        self.assertEqual(progress(state, True, self.job)['phase'], 'pilot_complete')
        state['config'] = dict(state['config'], seed=20261219)
        self.assertEqual(progress(state, True, self.job)['phase'], 'wrong_job')
        self.assertEqual(progress(self.state, False, self.job)['phase'], 'unverified')
        result = progress(self.state, True, self.job)
        self.assertEqual(result['phase'], 'completed')
        self.assertFalse(result['above_rule'])

    def test_heartbeat(self):
        state = dict(self.state, step=1500, phase='running', eta_s=8)
        now = datetime(2026, 12, 19, 12, 1, tzinfo=timezone.utc)
        live = progress(state, True, self.job, now)
        self.assertEqual(live['percent'], 50)
        self.assertEqual(live['eta_s'], 8)
        stale = progress(state, True, self.job, now, stale_seconds=30)
        self.assertEqual(stale['phase'], 'stale')
        self.assertNotIn('eta_s', stale)
        state['phase'] = 'failed'
        self.assertEqual(progress(state, True, self.job)['phase'], 'failed')

    def test_directory_and_bundle(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'status.json').write_text(json.dumps(self.state))
            self.assertFalse(read_status(root)[1])
            with ZipFile(root / 'run.zip', 'w') as z:
                for name in ARTIFACTS:
                    z.writestr(name, b'placeholder')
                z.write(root / 'status.json', 'status.json')
            self.assertEqual(read_status(root / 'run.zip'), (self.state, True))
