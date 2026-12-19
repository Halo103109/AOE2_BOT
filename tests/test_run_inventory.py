import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.run_inventory import INDEX, inventory
from training.studies import studies


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.ppo = next(j for j in studies() if j['id'] == 'ppo-lines')

    def mark(self, job, index=0, second=900):
        seed = job['seeds'][index]
        folder = self.root/job['id']/str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        progress = dict(config=dict(job['config'], seed=seed), step=24, target=job['target'],
                        updated=second, phase='running', eta_s=72)
        (folder/'progress.json').write_text(json.dumps(progress))

    def test_clean_checkout_retains_history_without_inventing_live_access(self):
        state = inventory(self.root)
        self.assertEqual(state['historical_verified'], 35)
        self.assertEqual(state['matching_archives'], 0)
        self.assertEqual(state['observed_running'], [])
        self.assertEqual(state['next'], 'evaluate_before_retraining')
        self.assertEqual(state['outstanding'], [])

    def test_distinguish_one_active_seed_from_stale_and_overlap(self):
        self.mark(self.ppo)
        report = inventory(self.root, now=1000, jobs=[self.ppo])
        self.assertEqual(report['next'], 'monitor')
        self.assertEqual(report['details'][0]['active'][0]['eta_s'], 72)
        self.assertEqual(report['details'][0]['observed']['verified'], 0)
        self.assertEqual(report['historical_verified'], 5)
        stale = inventory(self.root, now=1401, jobs=[self.ppo])
        self.assertEqual(stale['observed_running'], [])
        self.assertEqual(stale['details'][0]['observed']['phase'], 'stale')
        self.assertEqual(stale['outstanding'][0]['next'], 'inspect_runtime')
        self.mark(self.ppo, index=1)
        self.assertEqual(inventory(self.root, now=1000)['next'], 'inspect_overlap')

    def test_wrong_archive_is_separate_from_a_missing_or_corrupt_history(self):
        absent = inventory(self.root, self.root/'none', jobs=[self.ppo])
        self.assertEqual(absent['details'][0]['next'], 'review_need')
        index = json.loads(INDEX.read_text())
        index[self.ppo['id']]['progress'][1]['step'] -= 1
        path = self.root/'index.json'
        path.write_text(json.dumps(index))
        wrong = inventory(self.root, path)
        self.assertEqual(wrong['historical_verified'], 30)
        self.assertEqual(wrong['outstanding'][0]['next'], 'inspect_error')
        (self.root/(self.ppo['id']+'.zip')).write_text('invalid')
        incomplete = inventory(self.root, jobs=[self.ppo])
        self.assertEqual(incomplete['details'][0]['error'], 'BadZipFile')
        self.assertEqual(incomplete['next'], 'review')
