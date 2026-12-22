from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.economy import batch, league as le, league_report as rep


def fake(job, t=1600, winner=1):
    status = 'timeout' if t == le.LIMIT else ('win' if winner else 'draw')
    player = dict(totals={'delivered': [3, 5, 7, 9]}, alive={'villager': 20},
                  produced={'villager': 17, 'archer': 7}, loss_value=90, era_s={'3': 1401})
    seats = {'1': player, '2': dict(player, totals={'delivered': [1, 2, 3, 4]})}
    fields = dict(seed=job['seed'], status=status, winners=[winner] if status == 'win' else [])
    return dict(players=job['players'], seconds=t, start=str(job['seed']), checksum=str(winner),
                end=dict(time=t, tick=t*2, players=seats, **fields), **fields,
                decisions={str(i): [1] for i, name in enumerate(job['players'], 1)
                           if name not in le.COMMON},
                checkpoints={str(m): seats for m in le.CHECKPOINTS if t >= m*60})


def plan(pilot):
    return dict(pilot=pilot, stages=[
        dict(name=s, games=len(le.schedule(s, pilot)), schedule=batch.digest(le.schedule(s, pilot)))
        for s in le.STAGES])


class LeagueTest(unittest.TestCase):
    def test_worker_path_isolation(self):
        def mock_load(_engine, _profile):
            sys.path.insert(0, 'other-tools')
            return object(), {'economy': {'site_fallback': {'types': ['house']}}}
        before = sys.path[:]
        with patch.object(le.arena, 'load', side_effect=mock_load):
            _, book = le.environment('engine', 'profile')
        self.assertEqual(sys.path, before)
        self.assertIn('workshop', book['economy']['site_fallback']['types'])

    def test_protocol_swap_coverage(self):
        seen = set()
        for stage, size in zip(le.STAGES, (1536, 1920, 1536), strict=True):
            jobs = le.schedule(stage)
            rows = {(j['seed'], *j['players']) for j in jobs}
            self.assertEqual(size, len(rows))
            self.assertEqual(size, len(jobs))
            self.assertTrue(seen.isdisjoint(rows))
            self.assertEqual(set(le.SEEDS), {s for s, _, _ in rows})
            self.assertEqual(rows, {(s, b, a) for s, a, b in rows})
            seen.update(rows)
        self.assertTrue(set(le.PILOT).isdisjoint(le.SEEDS))
        self.assertEqual({(a, b) for a in le.ARMS for b in le.ARMS if a != b},
                         {tuple(j['players']) for j in le.schedule('mutual')})
        with self.assertRaises(ValueError):
            le.schedule('extra')

    def test_receipt_and_crossed_starts(self):
        a, b = le.schedule('mutual', True)
        row = fake(a)
        starts = {}
        le.check(row, a, starts)
        le.check(fake(b, 1000), b, starts)
        for change in [dict(start='changed'), dict(seconds=1500), dict(checkpoints={}),
                       dict(decisions={}), dict(status='timeout'), dict(winners=[]),
                       dict(seed=0), dict(players=b['players'])]:
            with self.assertRaises(ValueError):
                le.check(dict(row, **change), a, starts)
        with TemporaryDirectory() as d:
            f = Path(d)
            batch.save(f/'00000.json', dict(hash=batch.digest(row), plan='p', id=0, row=row))
            self.assertEqual(row, le.stored(f, 'p', 0, a, {}))
            with self.assertRaises(ValueError):
                le.stored(f, 'wrong', 0, a, {})
            row['checksum'] = 'tamper'
            batch.save(f/'00001.json', dict(hash='invalid', plan='p', id=1, row=row))
            with self.assertRaises(ValueError):
                le.stored(f, 'p', 1, a, {})

    def test_short_and_complete(self):
        job = le.schedule('common')[0]
        for t in (1000, 1200, 1499.5, 1500, le.LIMIT):
            raw = fake(job, t)
            le.check(raw, job, {})
            d = dict(zip(rep.COLUMNS, rep.compact(raw), strict=True))
            self.assertEqual(d['delivered25'], None if t < 1500 else [24, 10])
            self.assertEqual(d['military20'], None if t < 1200 else [7, 7])
            self.assertEqual(d['villagers25'], None if t < 1500 else [20, 20])

    def test_matched_bounds(self):
        # A paired win replaces a loss on seed 1. On seed 2 both are unresolved.
        rows = []
        for seed in (1, 2):
            for name in ('C', 'D'):
                for players in ([name, 'R'], ['R', name]):
                    w = players.index(name if name == 'D' else 'R')+1
                    rows.append(fake(dict(seed=seed, players=players), 1600 if seed == 1 else le.LIMIT, w))
        s = rep.contrast(rows, 'R', 'D-C')
        self.assertEqual([s[k] for k in ('lower', 'upper', 'better', 'worse', 'unresolved')],
                         [0.0, 1.0, 2, 0, 2])
        self.assertEqual([s['lower_lo'], s['upper_hi']], [-1.0, 1.0])
        with self.assertRaises(ValueError):
            rep.contrast(rows[:-1], 'R', 'D-C')

    def test_ledger_reproduces_scores(self):
        p = plan(True)
        for stage in le.STAGES:
            expected = le.stage_plan(p, stage)
            games = [rep.compact(fake(job)) for job in expected['jobs']]
            record = dict(stage=stage, plan=batch.digest(expected), columns=list(rep.COLUMNS), games=games)
            stats = rep.summarize(record, p)
            self.assertEqual(stats['n'], len(games))
            self.assertEqual(stats['wins_by_seat']['1'], len(games))
            for pair in stats['pairs'].values():
                self.assertEqual(pair['wins'], 1)
                self.assertEqual(pair['conversion']['ahead_wins'], 2)
                self.assertIsNone(pair['lower_lo'])
            for bad in (dict(record, games=games[:-1]), dict(record, plan='wrong'), deepcopy(record)):
                if bad == record:
                    bad['games'][0][rep.COLUMNS.index('start')] = 'other'
                with self.assertRaises(ValueError):
                    rep.summarize(bad, p)
