import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from training.lines import (ACTIONS, BATCH, FEATURES, FOLDER, GROUPS, SCALE, SEEDS,
                            UPDATES, Lines, load_actor, quantize)
from training.lines_eval import MODES, OLD, PRIMARY, WARM, command, run
from training.production import from_file, quantize as old_fixed
from training.series_check import collect
from training.studies import studies


class LineReportTests(unittest.TestCase):
    def test_five_complete_replicas(self):
        specs = json.loads((FOLDER/'actors.json').read_text())
        status = json.loads((FOLDER/'training.json').read_text())
        job = next(j for j in studies() if j['id'] == 'ppo-lines')
        self.assertEqual(specs['source'], job['config']['source'])
        self.assertEqual(specs['archive_sha256'], status['archive_sha256'])
        self.assertEqual(tuple(specs['seeds']), SEEDS)
        self.assertEqual(specs['games'], len(SEEDS)*BATCH*UPDATES)
        self.assertEqual(status['verified'], len(SEEDS))
        w = np.asarray(specs['weights'])
        np.testing.assert_array_equal(load_actor(FOLDER/'policy.json'), quantize(w.mean(axis=0)))

    def test_no_replacement_or_reordering_of_v3(self):
        from training.lines import PRIOR, V3_FEATURES
        base = old_fixed(from_file(PRIOR))
        env = Lines(71, 123, group='train')
        for _ in range(7):
            legal = env.legal()
            x = env.features(legal)
            scores = x[:, :len(V3_FEATURES)] @ base
            ref = np.where(legal[:, [0, 1, 2, 3, 7]], scores, -np.inf).argmax(axis=1)
            np.testing.assert_array_equal(command(x, legal, OLD), np.where(ref == 4, 7, ref))
            env.step(command(x, legal, WARM))

    def test_report_and_determinism(self):
        data = json.loads((FOLDER/'report.json').read_text())
        self.assertEqual(tuple(data['conditions']), GROUPS)
        self.assertTrue(all(tuple(v) == MODES for v in data['conditions'].values()))
        cells = [v[m]['learned']['points'] for v in data['conditions'].values() for m in PRIMARY]
        self.assertAlmostEqual(np.mean(cells), data['primary']['learned'], places=6)
        self.assertTrue(data['passed'])
        w = load_actor(FOLDER/'policy.json')
        a = run('short_gold', 'duel', 5120, 16, w)
        b = run('short_gold', 'duel', 5120, 16, w)
        self.assertEqual(a[1], b[1])
        np.testing.assert_array_equal(a[0], b[0])

    def test_incomplete_archive_fails(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with ZipFile(root/'empty.zip', 'w') as z:
                z.writestr('old-actor.json', b'{}')
            with self.assertRaises(ValueError):
                collect(root/'empty.zip', root/'out', 'ppo-lines', FEATURES, ACTIONS, SCALE)
            self.assertFalse((root/'out').exists())
