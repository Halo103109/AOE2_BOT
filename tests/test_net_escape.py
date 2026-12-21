"""Verify independent withdrawal cases, gates, routes, provenance and grouped statistics."""
from copy import deepcopy
import json
from math import dist, isclose, sqrt
import unittest

from tools import net_arc as arc, net_escape as e, net_escape_results as results


def data(c):
    stay = dict(loss=arc.crew_cost(c)/c['n'], dealt=5., lost=1, kills=1, villagers=1)
    out = dict(loss=0., dealt=0., lost=0, kills=0, villagers=0)
    pairs = [dict(reaction=r, seed=seed, reverse=m, focus=stay.copy(),
                  **{k: out.copy() for k in e.ANGLES})
             for r, seed in zip(arc.REACTIONS, c['seeds'], strict=True) for m in (False, True)]
    return dict(case=c, cost=arc.crew_cost(c), x=arc.vector(c), samples=pairs)


class Escape(unittest.TestCase):
    def test_new_groups(self):
        denied = set(json.loads(arc.EXCLUDE.read_bytes())['reserved'])
        denied.update(arc.signature(arc.vector(c)) for v in arc.design().values() for c in v)
        self.assertEqual(len(denied), 3276)
        seeds = set()
        for group in e.design():
            for c in group:
                self.assertEqual(c['cover'], -1)
                key = arc.signature(arc.vector(c))
                self.assertNotIn(key, denied)
                denied.add(key)
                seeds.update(c['seeds'])
        self.assertEqual(len(denied), 3276+1024)
        self.assertEqual(len(seeds), 3072)
        self.assertGreaterEqual(min(seeds), 720000000)
        with self.assertRaises(ValueError):
            e.batch('train', 0)

    def test_move_and_mirror(self):
        for c in e.batch('test', 0):
            for m in (False, True):
                orig = arc.scene(c, m, 'escape', 'withdraw', [])
                for angle in e.ANGLES.values():
                    scene = e.route(angle)(c, m, 'escape', 'withdraw', [])
                    self.assertEqual(scene['units'], orig['units'])
                    self.assertEqual([r for r in scene['orders'] if r['owner'] == 2],
                                     [r for r in orig['orders'] if r['owner'] == 2])
                    starts = {u['label']: u['pos'] for u in scene['units'] if u['owner'] == 1}
                    for order in scene['orders']:
                        if order['owner'] != 1:
                            continue
                        p = starts[order['actor']]
                        q = order['point']
                        self.assertTrue(isclose(dist(p, q), 18))
                        self.assertAlmostEqual((1 if m else -1)*(q[0]-p[0]), 9 if angle else 18)
                        self.assertAlmostEqual(q[1]-p[1], (1 if angle > 0 else -1)*9*sqrt(3) if angle else 0)

    def test_gates(self):
        self.assertTrue(results.exposed(109, 1, 800, 600))
        self.assertFalse(results.exposed(109, 1, 801, 600))
        self.assertFalse(results.exposed(109, 0, 350, 600))
        self.assertTrue(results.exposed(79, 0, 1050, 1000))
        self.assertFalse(results.exposed(79, 1, 1051, 1000))
        self.assertTrue(results.decision([-1, -1, 0, 0], True))
        self.assertFalse(results.decision([-1, -1, 0, 0], False))
        self.assertFalse(results.decision([0, -1, 0, 0], True))
        self.assertFalse(results.decision([-1, 0, 0, 0], True))
        with self.assertRaises(ValueError):
            results.decision([-1, -1, 1, 0], True)

    def test_cannot_relabel_or_drop_pairs(self):
        rows = [data(c) for c in e.batch('test', 0)]
        record = dict(e.meta('test', 0), rows=rows)
        e.verify(record, 'test', 0)
        for k, v in [('reverse', 0), ('seed', 0), ('unused', {})]:
            bad = deepcopy(record)
            bad['rows'][0]['samples'][0][k] = v
            with self.assertRaises(ValueError):
                e.verify(bad, 'test', 0)
        rows[0]['samples'].pop()
        with self.assertRaises(ValueError):
            e.verify(record, 'test', 0)
        with self.assertRaises(ValueError):
            results.report([], b'no model')

    def test_saving_everyone_but_never_attacking_fails(self):
        rows = [data(c) for c in e.batch('test', 0)]
        switches = [dict(focus=False, always=True, model=True, army=False, edge=True) for _ in rows]
        report = results.outcomes(rows, switches, 'right', draws=40)
        self.assertEqual(report['interval']['contexts'], 32)
        self.assertEqual(report['totals']['focus']['lost'], 192)
        self.assertEqual(report['totals']['model']['lost'], 0)
        self.assertTrue(report['checks']['survival'])
        self.assertFalse(report['checks']['pressure'])
        self.assertFalse(report['passed'])
        for r in rows:
            for sample in r['samples']:
                sample['right']['villagers'] = sample['right']['kills'] = 1
        self.assertTrue(results.outcomes(rows, switches, 'right', draws=40)['passed'])
        self.assertFalse(results.outcomes(rows, switches, 'left', draws=40)['passed'])
