import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from training.colab_jobs import jobs, prepare
from training.studies import MANIFEST, notebook, snapshot, studies


class StudiesTests(unittest.TestCase):
    def assert_saved_run(self, book):
        # Colab can save the completed run alongside the generated source.
        # Verify its stdout as data. Never evaluate stored display outputs.
        records = MANIFEST.parents[1] / 'experiments' / 'colab-runs.json'
        archived = json.loads(records.read_text(encoding='utf8'))
        log = {}
        self.assertEqual(book['metadata'].pop('colab', {}), {'provenance': []})
        for index, cell in enumerate(book['cells'][1:], 1):
            name = cell['metadata']['id']
            self.assertEqual(cell['execution_count'], index)
            self.assertLessEqual(set(cell['metadata'].pop('colab', {})), {'base_uri', 'height'})
            cell['metadata'].pop('outputId', None)
            log[name] = []
            for output in cell['outputs']:
                if name == 'download' and output['output_type'] == 'display_data':
                    continue
                self.assertEqual((output['output_type'], output['name']), ('stream', 'stdout'))
                log[name].extend(''.join(output['text']).splitlines())
            cell.update(execution_count=None, outputs=[])

        filename, size, digest = log['download'][-1].split()
        job = jobs()[filename.removesuffix('.zip')]
        record = archived[job['id']]
        self.assertEqual(filename, job['id'] + '.zip')
        self.assertTrue(book['cells'][1]['source'][0].startswith('study = ' + json.dumps(job['id']) + ' '))
        self.assertGreater(int(size), 0)
        self.assertEqual((record['phase'], record['revision'], record['archive_sha256']),
                         ('completed', job['revision'], digest))
        self.assertIn(f"Verified {len(job['files'])} files at {job['revision']}", log['prepare'])
        self.assertEqual(log['run'][-1], 'SHA256 ' + digest)
        self.assertIn('READY ' + log['download'][-1], log['run'])
        if job['id'].startswith('ppo-'):
            verified = [line.split()[1:3] for line in log['run'] if line.startswith('VERIFIED ')]
            self.assertEqual(verified, [[str(seed), str(job['target'])] for seed in job['seeds']])

    def test_generated_book_and_manifest(self):
        book = json.loads(MANIFEST.with_name('selfplay.ipynb').read_text(encoding='utf8'))
        if any(cell.get('outputs') for cell in book['cells']):
            self.assert_saved_run(book)
        self.assertEqual(book, notebook())
        for j in studies():
            self.assertEqual(j, jobs()[j['id']])
            self.assertEqual(len(set(j['seeds'])), 5)
            self.assertRegex(j['revision'], r'^[0-9a-f]{40}$')
            for name, digest in j['files'].items():
                self.assertTrue(name.startswith(('training/', 'experiments/')))
                self.assertNotIn('..', name)
                self.assertRegex(digest, r'^[0-9a-f]{64}$')
            cfg = {}
            exec(''.join(prepare(j)['cells'][1]['source']), cfg)
            self.assertEqual(cfg['plans'][cfg['study']], j)
        crowd = jobs()['ppo-crowd']['files']
        for dependency in ('training/matches.py', 'experiments/campaign-v2/policy.json'):
            self.assertIn(dependency, crowd)

    def test_multi_seed_progress(self):
        job = jobs()['ppo-production']
        with TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(snapshot(job, root)['phase'], 'pending')
            for seed in job['seeds']:
                folder = root/str(seed)
                folder.mkdir()
                report = folder/'progress.json'
                status = dict(step=40, target=320, config=dict(job['config'], seed=seed), updated=100,
                              phase='running', games=81920)
                report.write_text(json.dumps(status))
                self.assertEqual(snapshot(job, root, 105)['phase'], 'running')
                self.assertEqual(snapshot(job, root, 500)['phase'], 'stale')
                status.update(step=320, games=655360, phase='completed', checkpoint_verified=True)
                report.write_text(json.dumps(status))
                self.assertEqual(snapshot(job, root)['phase'], 'unverified')
                for name in ('actor.json', 'checkpoint.pt', 'metrics.json'):
                    (folder/name).write_bytes(b'no pickle loading')
            info = snapshot(job, root)
            self.assertEqual((info['phase'], info['verified'], info['percent']), ('completed', 5, 100))
            with ZipFile(root/'run.zip', 'w') as z:
                for p in root.glob('*/*'):
                    z.write(p, p.relative_to(root).as_posix())
            zinfo = snapshot(job, root/'run.zip')
            self.assertEqual(len(zinfo.pop('archive_sha256')), 64)
            self.assertEqual(zinfo, info)
            self.assertEqual(snapshot(jobs()['ppo-crowd'], root/'run.zip')['phase'], 'wrong_job')
            status['config']['source'] = 'different'
            report.write_text(json.dumps(status))
            self.assertEqual(snapshot(job, root)['phase'], 'wrong_job')

    def test_pilot_is_not_full_completion(self):
        job = jobs()['raid-duration']
        seed = job['seeds'][0]
        with TemporaryDirectory() as d:
            folder = Path(d)/str(seed)
            folder.mkdir()
            status = dict(config=dict(job['config'], seed=seed), step=200, target=200, phase='completed',
                          examples=200*8192, checkpoint_verified=True)
            (folder/'status.json').write_text(json.dumps(status))
            for name in ('best.pt', 'last.pt', 'metrics.jsonl'):
                (folder/name).write_bytes(b'placeholder')
            info = snapshot(job, Path(d))
            self.assertEqual((info['phase'], info['verified']), ('pilot_complete', 0))
