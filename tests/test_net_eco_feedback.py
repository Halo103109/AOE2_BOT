"""Tests for matched trajectory advantages, splits and safe Colab transfer."""
import base64
import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import zlib

from training.economy import batch, notebook, policy, reinforce as rl


def network():
    return dict(w1=[[0]*len(policy.FEATURES)], b1=[0], w2=[[0] for _ in policy.DARK],
                b2=[0]*len(policy.DARK))


def matched():
    jobs = list(rl.schedule('D', 1, network()))[:4]
    rows = []
    for j in jobs:
        metric = dict(villagers=38, lost_villagers=2, military=14, delivered=6500,
                      age=2, idle_tc_s=90, blocked_s=17)
        row = {k: j[k] for k in ('seed', 'slot', 'sample', 'arm')}
        row.update(start='world', seconds=1500,
                   decisions=[dict(t=t, action=0, x=[0]*len(policy.FEATURES)) for t in (690, 1197, 1200)],
                   checkpoints={'1200.0': metric, '1500.0': dict(metric, age=3, delivered=9500)})
        rows.append(row)
    return jobs, rows


class EconomicFeedback(TestCase):
    def test_difference_is_causal(self):
        jobs, rows = matched()
        self.assertEqual({adv for _, adv in rl.feedback(rows)}, {0})
        rows[0]['checkpoints']['1200.0']['villagers'] += 3
        raw = rl.feedback(rows)
        self.assertEqual([a for _, a in raw], [75, 75, 0]+[-25, -25, 0]*3)
        data = rl.update(jobs, rows)
        self.assertEqual({s[2] for s in data['steps']}, {.2})
        self.assertAlmostEqual(sum(s[3]**2 for s in data['steps']), len(raw))

    def test_rejects_mismatches_and_unfinished_games(self):
        jobs, rows = matched()
        with self.assertRaises(ValueError):
            rl.update(jobs, rows[::-1])
        with self.assertRaises(ValueError):
            rl.feedback(rows[:2])
        for key, value in [('sample', rows[1]['sample']), ('seconds', 600), ('start', 'other')]:
            wrong = copy.deepcopy(rows)
            wrong[0][key] = value
            with self.assertRaises(ValueError):
                rl.feedback(wrong)

    def test_opponent_pool_and_disjoint_seeds(self):
        groups = []
        for arm in ('D', 'D2'):
            episodes = [j for i in range(1, rl.ROUNDS+1) for j in rl.schedule(arm, i, network())]
            self.assertEqual(len(episodes), 2048)
            self.assertEqual(sum(bool(j['enemy_model']) for j in episodes), 1024)
            self.assertEqual(len({j['sample'] for j in episodes}), 2048)
            groups.append({j['seed'] for j in episodes})
        self.assertFalse(groups[0] & groups[1])

    def test_workbook_rechecks_job_and_transfer(self):
        data = rl.update(*matched())
        key = batch.digest(data)
        nb = notebook.book(data)
        self.assertIn(key, ''.join(nb['cells'][2]['source']))
        for c in nb['cells'][1:]:
            compile(''.join(c['source']), 'cell', 'exec')
        files = {'result.json': batch.encode(dict(job=key, step=6)), 'checkpoint.pt': b'weights'}
        files['info.json'] = batch.encode(dict(job=key, engine=dict(device='cuda'),
              smoke=dict(job=key, resume_exact=True), checkpoint=sha256(files['checkpoint.pt']).hexdigest()))
        s = '\n'.join(f'ECO080 {name} {len(b)} {sha256(b).hexdigest()} '
                      +base64.b64encode(zlib.compress(b)).decode() for name, b in files.items())
        with TemporaryDirectory() as d:
            out = Path(d)/'run'
            with self.assertRaises(ValueError):
                notebook.recover(s.replace('checkpoint.pt', '../outside'), data, out)
            with self.assertRaises(ValueError):
                notebook.recover(s, dict(data, other=1), out)
            self.assertFalse(out.exists())
            notebook.recover(s, data, out)
            self.assertEqual((out/'checkpoint.pt').read_bytes(), b'weights')
            self.assertEqual(batch.read(out/'receipt.json')['job'], key)
