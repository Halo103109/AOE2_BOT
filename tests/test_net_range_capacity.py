import unittest

from tools.net_range_capacity import estimate


def run(**changes):
    # 10 ticks/s and 30 s per archer: one archer per 300 ticks.
    return estimate(**(dict(end_tick=9600, hz=10, completed_ticks=[6000, 8100],
                            trained=10, alive=7, seconds=30) | changes))


class RangeCapacityTest(unittest.TestCase):
    def test_splits_capacity_and_losses(self):
        ticks = [8100, 6000]
        self.assertEqual(run(completed_ticks=ticks), dict(ceiling=17, unused=7, lost=3, alive=7))
        self.assertEqual(ticks, [8100, 6000])
        self.assertEqual(run(trained=17, alive=17), dict(ceiling=17, unused=0, lost=0, alive=17))

    def test_cycle_boundary_is_floored_per_range(self):
        for end, ceiling in ((0, 0), (299, 0), (300, 1), (599, 1), (600, 2)):
            got = run(end_tick=end, completed_ticks=[0], trained=0, alive=0)
            self.assertEqual(got['ceiling'], ceiling)
        # Two partial cycles never add up to a whole archer.
        self.assertEqual(run(end_tick=299, completed_ticks=[0, 0], trained=0, alive=0)['ceiling'], 0)

    def test_repeated_ticks_count_every_range(self):
        got = run(end_tick=600, completed_ticks=[0, 0, 300], trained=5, alive=0)
        self.assertEqual(got, dict(ceiling=5, unused=0, lost=5, alive=0))

    def test_no_capacity(self):
        zero = dict(ceiling=0, unused=0, lost=0, alive=0)
        for end, ticks in ((0, []), (9600, []), (0, [0]), (9600, [9600])):
            self.assertEqual(run(end_tick=end, completed_ticks=ticks, trained=0, alive=0), zero)

    def test_contradictions(self):
        for bad in (dict(trained=18), dict(alive=11), dict(completed_ticks=[6000, 9601]),
                    dict(completed_ticks=[], trained=1, alive=0)):
            with self.subTest(bad), self.assertRaises(ValueError):
                run(**bad)

    def test_strict_types(self):
        bad = [{key: value} for key in ('end_tick', 'hz', 'seconds', 'trained', 'alive')
               for value in (True, False, -1, 1.0, '1', None)]
        bad += [dict(hz=0), dict(seconds=0)]
        bad += [dict(completed_ticks=value) for value in
                (None, 0, (6000, 8100), {6000}, [True, 0], [-1, 0], [0.0], ['0'], [None])]
        for case in bad:
            with self.subTest(case), self.assertRaises(ValueError):
                run(**case)
