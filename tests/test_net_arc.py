"""Tests for the 0.7.1 geometry, portable inputs and independent comparisons."""
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import net_arc as arc, net_arc_data as data, net_arc_xs
from tools import net_raid_job
from training import net_arc, net_raid


def template(c):
    data = dict(villagers=0, lost=0, kills=0, loss=0., dealt=0.)
    samples = []
    for i, direction in enumerate(arc.REACTIONS):
        for reverse in (False, True):
            samples.append(dict(reaction=direction, seed=c['seeds'][i], reverse=reverse,
                                focus=dict(data, villagers=1, kills=1, lost=1, loss=42., dealt=50.),
                                burst=dict(data, villagers=1, kills=1, dealt=49.), withdraw=dict(data)))
    return dict(x=arc.vector(c), case=c, cost=arc.crew_cost(c), samples=samples)


def examples(k):
    return [template(c) for i in range(arc.SPLITS[k]) for c in arc.batch(k, i)]


class ArcStudy(unittest.TestCase):
    def test_disjoint_measurements_and_full_coverage(self):
        excluded = set(json.loads(arc.EXCLUDE.read_bytes())['reserved'])
        keys, seeds = set(), set()
        for (split, part), rows in arc.design().items():
            self.assertEqual(len(rows), arc.BATCH)
            for r in rows:
                x = data.observer(r)
                self.assertEqual(x, arc.vector(r))
                key = arc.signature(x)
                self.assertNotIn(key, keys)
                self.assertNotIn(key, excluded)
                keys.add(key)
                self.assertTrue(seeds.isdisjoint(r['seeds']))
                seeds.update(r['seeds'])
                self.assertTrue(arc._sighted(r, *r['offset']))
        self.assertEqual((len(keys), len(seeds)), (3200, 9600))

    def test_inputs_and_visibility(self):
        for c in arc.batch('train', 0):
            a, b = [arc.scene(c, reverse, 'cross', 'focus', {}) for reverse in (False, True)]
            self.assertEqual(a['seed'], b['seed'])
            for u, v in zip(a['units'], b['units'], strict=True):
                self.assertAlmostEqual(u['pos'][0]+v['pos'][0], arc.WIDTH)
                self.assertEqual(u['pos'][1], v['pos'][1])
            actors = [u for u in a['units'] if u['owner'] == 1]
            for u in a['units']:
                if u['owner'] == 2 and u['kind'] not in arc.FORTS.values():
                    self.assertLess(min(math.dist(u['pos'], v['pos']) for v in actors), arc.sight(c)/100)
            w = arc.scene(c, False, 'cross', 'withdraw', {})
            self.assertEqual(a['units'], w['units'])
            self.assertNotEqual(a['orders'], w['orders'])

    def test_guarded_serialization(self):
        rows = [template(r) for r in arc.batch('train', 0)]
        record = dict(**arc._meta('train', 0), rows=rows)
        arc.verify(record, 'train', 0)
        for field, v in (('lost', 100), ('villagers', -1), ('dealt', float('nan'))):
            bad = deepcopy(record)
            bad['rows'][0]['samples'][0]['burst'][field] = v
            with self.assertRaises(ValueError):
                arc.verify(bad, 'train', 0)
        for badkey in (-1, 64, True):
            with self.assertRaises(ValueError):
                arc.batch('train', badkey)
        raw = net_raid.raid_serialize(examples('valid'))
        for bad in (raw[:-1], b'\1'+raw[1:], raw[:84]+raw[:-84]):
            with self.assertRaises(ValueError):
                net_arc.arc_decode(bad, 'valid')

    def test_same_training_math_separate_job(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for k in ('train', 'valid'):
                (root/(k+'.bin')).write_bytes(net_raid.raid_serialize(examples(k)))
            job = net_raid_job.save(root, arc=True)
            nb = json.loads((root/'net_071.ipynb').read_bytes())
            self.assertEqual(job, net_raid_job.program(root, arc=True)[0])
            code = ''.join(nb['cells'][2]['source'])
            self.assertIn('ab-net-071', code)
            self.assertIn('arc_decode', code)
            self.assertNotIn("'test'", code)
            with self.assertRaises(ValueError):
                net_raid_job.program(root)

    def test_policy_comparisons(self):
        rows = examples('valid')
        raw = net_raid.raid_serialize(rows)
        panel = net_arc.arc_decode(raw, 'valid')
        self.assertEqual(data.previous(rows)['x'].shape, (512, 12))
        a = np.ones(len(rows), dtype=np.int64)
        result = data.outcomes(rows, panel, a, a-1)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['totals']['model']['villagers'], len(rows)*6)
        self.assertEqual(result['groups']['upgraded']['model']['n'], 256)
        self.assertFalse(data.outcomes(rows, panel, a+1, a)['eligible'])
        with self.assertRaises(ValueError):
            data.outcomes(rows, panel, a+2, a)

    def test_xs_goals_and_live_filter(self):
        m = dict(w1=[[1]*12], b1=[0], w2=[[1], [2], [0], [0]], b2=[0]*4)
        source = net_arc_xs.render(m)
        self.assertEqual(m, net_arc_xs.decode(source))
        with self.assertRaises(ValueError):
            net_arc_xs.decode(source.replace('12501', '12301'))
        r = dict(visible=1, mode=1, n=14, majority=14, unit=4, upgrade=24, crew=1,
                 army=5, workers=2, total=7, fort=79, reach=900, distance=1120,
                 worker_distance=715, worker_to_fort=1384)
        self.assertFalse(arc.supported(r))
        self.assertEqual(arc.observation(r), [0, 8, 8, 8, 14, 5, 2, 9, 7, 14, 10, 5])
        self.assertIn('target', arc.supported(dict(r, upgrade=4)))
        self.assertIn('roster', arc.supported(dict(r, total=9)))
        self.assertIn('visible', arc.supported(dict(r, visible=0)))
        self.assertIn('fort', arc.supported(dict(r, reach=1100)))
