import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import net_league as lab, net_study as study, net_finish, net_fork_batch as batch


class TestStudy(unittest.TestCase):
    def test_disjoint_jobs(self):
        jobs = batch.schedule()
        self.assertEqual(len(jobs), 1120)
        self.assertEqual(len({j['game']['seed'] for j in jobs}), len(jobs))
        self.assertFalse({j['game']['seed'] for j in jobs}
                         & {j['game']['seed'] for j in batch.schedule(smoke=True)})
        for split, counts in [('train', (64, 8)), ('valid', (16, 2)), ('test', (32, 4))]:
            for mode, n, expected in zip(('1v1', '2v2'), (2, 4), counts):
                dist = Counter((j['profile'], j['game']['slot']) for j in jobs
                               if (j['split'], j['mode']) == (split, mode))
                self.assertEqual(dist, {(p, i): expected for p in batch.PROFILES
                                        for i in range(1, n+1)})
        self.assertTrue(all(lab.identify(j['game']) == lab.REFERENCE for j in jobs))
        self.assertTrue(all(j['verify'] for j in batch.schedule(smoke=True)))

    def test_closure_matched_seats(self):
        jobs = net_finish.protocol()['jobs']
        self.assertEqual(72, len(jobs))
        for a, b in zip(jobs[::2], jobs[1::2]):
            self.assertEqual(a['game'], b['game'])
            self.assertEqual((a['config'], b['config']), ('base', 'extra'))
            self.assertEqual(lab.identify(a['game']), lab.NETWORK)
        self.assertFalse({j['game']['seed'] for j in jobs} & set(range(741000, 741016)))

    def test_complete_unmixed_plan(self):
        protocol = {'jobs': [dict(seed=1), dict(seed=2)], 'version': 3}
        plan = dict(protocol, files={})
        key = lab.digest(plan)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'simulations'/lab.save(root, 'study-plan', plan)
            with self.assertRaises(ValueError):
                study.existing(root, {'jobs': [0, 0]})
            for job in reversed(plan['jobs']):
                with self.assertRaises(ValueError):
                    study.read(folder, protocol)
                row = dict(plan=key, job=job, result=42, source='simulation')
                lab.save(root, 'study-'+key[:20], row)
            data, rows = study.read(folder, protocol)
            self.assertEqual(data, plan)
            self.assertEqual([r['job'] for r in rows], plan['jobs'])
            with self.assertRaises(ValueError):
                study.read(folder, dict(protocol, version=4))
            lab.save(root, 'study-'+key[:20], row)
            with self.assertRaises(ValueError):
                study.read(folder, protocol)

    def test_only_after_castle(self):
        from tools.net_finish_report import prefix
        def sample(age, amount):
            return dict(players=[dict(age=age, gold_total=amount)])
        a = dict(checkpoints=[sample(0, 30), sample(1, 40), sample(2, 60)])
        b = dict(checkpoints=[sample(0, 30), sample(1, 40), sample(2, 70)])
        self.assertEqual(prefix(a, b), 2)
        b['checkpoints'][1]['players'][0]['gold_total'] = 45
        with self.assertRaises(ValueError):
            prefix(a, b)

    def test_reference_report(self):
        p = Path(__file__).resolve().parents[1]/'experiments/teachers/ab-net-074-league.json'
        r = json.loads(p.read_bytes())
        self.assertEqual(r['matches'], 288)
        self.assertEqual(r['siege']['timeouts'], 288)
        self.assertEqual(r['siege']['all_seats']['seats'], 960)
        self.assertEqual(r['files']['engine'], lab.net_arena_report.ENGINE)
        for group in r['contrasts']['modes'].values():
            self.assertTrue(group['contrasts']['net-rule']['no_different_order'])
            self.assertEqual(group['arms']['net'], group['arms']['rule'])
            self.assertEqual(group['resolved_wins_or_losses'], 0)
