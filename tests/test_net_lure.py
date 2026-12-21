import unittest

from tools import net_lure as lure


class LureTest(unittest.TestCase):
    def test_grouped_design(self):
        seen, seeds = set(), set()
        for rows in lure.design().values():
            self.assertEqual(len(rows), lure.BATCH)
            for case in rows:
                x = tuple(lure.vector(case))
                self.assertEqual(len(x), 12)
                self.assertTrue(all(type(v) is int and 0 <= v <= 15 for v in x))
                self.assertNotIn(x, seen)
                seen.add(x)
                seeds.update(case['seeds'])
        self.assertEqual(len(seen), 3648)
        self.assertEqual(len(seeds), 3 * len(seen))

    def test_alternatives_change_only_orders_and_mirror(self):
        for c in lure.design()['train', 0]:
            def make(side, leave):
                return lure.scene(c, c['seeds'][0], side, leave, {})
            a, b, mirror = make(False, False), make(False, True), make(True, False)
            first, second = a.pop('orders'), b.pop('orders')
            self.assertEqual(a, b)
            self.assertEqual(first[c['n']:], second[c['n']:])
            self.assertEqual({x['verb'] for x in first[:c['n']]}, {'assault'})
            self.assertEqual({x['verb'] for x in second[:c['n']]}, {'move'})
            for u, v in zip(a['units'], mirror['units'], strict=True):
                self.assertEqual(u['kind'], v['kind'])
                self.assertEqual(u['pos'][1], v['pos'][1])
                self.assertAlmostEqual(u['pos'][0] + v['pos'][0], lure.WIDTH)
            d = a['units'][0]['pos'][0] - a['units'][1]['pos'][0]
            self.assertAlmostEqual((d - lure.REACH[c['fort']]) * 2 + 5, c['band'])

    def test_generated_scene_clock_and_roster(self):
        case = lure.design()['valid', 0][0]
        spec = lure.scene(case, case['seeds'][0], True, False, {})
        self.assertEqual(spec['victory'], 'sandbox')
        self.assertEqual(spec['limit_s'], 12)
        self.assertEqual(spec['hz'], 10)
        self.assertEqual(len(spec['units']), 1 + case['n'] + case['workers'] + case['army'])
        self.assertEqual(spec['units'][0]['garrison'] > 0, case['occupied'])
        with self.assertRaises(ValueError):
            lure.verify({}, 'all', 1)
