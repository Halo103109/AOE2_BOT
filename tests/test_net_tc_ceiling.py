import unittest

from tools.net_tc_ceiling import measure


def point(ms, counts=(1, 2), *, slots=None, n=None):
    ids = tuple(range(1, len(counts)+1)) if slots is None else slots
    return dict(world_ms=ms, players=[dict(slot=k, villagers_created=q,
                **({} if n is None else dict(buildings=dict(town_center=n)))) for k, q in zip(ids, counts, strict=True)])


class ProductionLines(unittest.TestCase):
    def test_boundaries(self):
        for ms, capacity in ((1, 1), (24999, 1), (25000, 2), (490000, 20), (500000, 21)):
            v, = measure([point(0, (3, 5, 2), slots=(3, 6, 7), n=1),
                          point(ms, (2, capacity+6, 3+2*capacity), slots=(7, 6, 3), n=4)])
            self.assertEqual(v['ceiling'], capacity)
            self.assertEqual([r['created'] for r in v['players']], [2*capacity, capacity+1, 0])
            self.assertEqual([r['required'] for r in v['players']], [2, 2, 0])
            self.assertEqual(v['players'][1]['endpoints'], [1, 4])
        r, = measure([point(0, (0,)*8), point(20000, (4,)*8)], seconds=20)
        self.assertEqual(r['players'][7]['required'], 2)
        self.assertEqual(r['players'][0]['endpoints'], [None, None])

    def test_inconsistent(self):
        for rows in ([point(0)], [point(0), point(0)], [point(0), point(1, (1, 1))],
                     [point(1), point(2, slots=(1, 1))], [point(1), point(2, slots=(1, 3))],
                     [point(-1), point(12)], [point(0, (True, 1)), point(25)],
                     [point(1), point(2, (1, float('nan')))], [point(5), point(10, (1,))]):
            with self.assertRaises(ValueError):
                measure(rows)
