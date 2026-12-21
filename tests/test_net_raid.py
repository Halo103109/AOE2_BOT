"""Raid construction does not require a copy of the game or a live simulator."""
import copy
import json
import unittest

from tools import net_raid as r


class RaidTest(unittest.TestCase):
    def test_split_and_inputs(self):
        seen = set()
        seeds = set()
        for (split, part), rows in r.design().items():
            self.assertIn(part, range(r.SPLITS[split]))
            self.assertEqual(len(rows), r.BATCH)
            for row in rows:
                v = r.vector(row)
                self.assertEqual(len(v), 12)
                self.assertEqual(sum(v[:4]), 8)
                self.assertTrue(all(type(i) is int and 0 <= i <= 15 for i in v))
                self.assertNotIn(tuple(v), seen)
                seen.add(tuple(v))
                seeds.update(row['seeds'])
        self.assertEqual((len(seen), len(seeds)), (4800, 14400))

    def test_arms_share_start_and_reflection(self):
        for row in r.design()['train', 0]:
            for behavior in r.REACTIONS:
                worlds = [r.scene(row, False, behavior, a, {}) for a in r.ACTIONS]
                one = worlds[0]
                self.assertEqual(one, worlds[1])
                self.assertEqual(one['units'], worlds[2]['units'])
                self.assertEqual(one['orders'][row['n']:], worlds[2]['orders'][row['n']:])
                self.assertTrue(all(order['target'] == 'focus' for order in one['orders'][:row['n']]))
                self.assertTrue(all(order['verb'] == 'move' for order in worlds[2]['orders'][:row['n']]))
                mirror = r.scene(row, True, behavior, 'focus', {})
                for a, b in zip(one['units'], mirror['units'], strict=True):
                    self.assertEqual(a['kind'], b['kind'])
                    self.assertAlmostEqual(a['pos'][0] + b['pos'][0], r.WIDTH)
                    self.assertEqual(a['pos'][1], b['pos'][1])

    def test_batch_seal_checks(self):
        rows = []
        zero = dict(loss=0., dealt=0., lost=0, kills=0, villagers=0)
        for c in r.design()['valid', 1]:
            reps = [dict(reverse=b, reaction=v, seed=s, **dict.fromkeys(r.ACTIONS, zero))
                    for v, s in zip(r.REACTIONS, c['seeds'], strict=True) for b in (False, True)]
            rows.append(dict(case=c, x=r.vector(c), cost=c['n'] * r.COST[c['unit']], samples=reps))
        record = dict(schema=r.SCHEMA, engine=r.prev.report.ENGINE, fingerprint=r.prev.arena.PROFILE,
                      systems_sha256=r.prev.report.SYSTEMS, limit_s=r.HORIZON, split='valid', part=1,
                      rows=rows)
        doc = json.loads(json.dumps(record))
        r.verify(doc, 'valid', 1)
        for key, bad in [('villagers', 2), ('kills', False), ('loss', float('nan')), ('lost', -2)]:
            twin = copy.deepcopy(doc)
            twin['rows'][0]['samples'][0]['burst'][key] = bad
            with self.assertRaises(ValueError):
                r.verify(twin, 'valid', 1)
        doc['rows'][1]['samples'].reverse()
        with self.assertRaises(ValueError):
            r.verify(doc, 'valid', 1)
