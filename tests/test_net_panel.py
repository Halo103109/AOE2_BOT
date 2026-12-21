import random
import unittest

from training.net_panel import GROUPS, panel


class NetPanelTests(unittest.TestCase):
    def test_schema_and_group_rules(self):
        result = panel(())
        self.assertEqual(tuple(result), GROUPS)
        seen = set()
        for name, rows in result.items():
            self.assertIsInstance(rows, list)
            self.assertEqual(len(rows), 128)
            for row in rows:
                self.assertIsInstance(row, tuple)
                self.assertEqual(len(row), 12)
                self.assertTrue(all(type(v) is int for v in row))
                self.assertTrue(all(0 <= v <= 15 for v in row[:8]))
                self.assertTrue(all(v in (0, 8) for v in row[8:]))
                self.assertGreaterEqual(sum(row[4:8]), 1)
                self.assertNotIn(row, seen)
                seen.add(row)
        self.assertEqual(len(seen), 128 * len(GROUPS))

        for row in result['feudal_skirm']:
            self.assertEqual((row[0], row[4], *row[8:]), (0, 0, 0, 0, 0, 0))
            self.assertTrue(1 <= row[7] <= 7 and 0 <= row[6] <= min(2, row[7]))
            self.assertTrue(0 <= row[5] <= 3 and 1 <= row[2] <= 12)
            self.assertTrue(0 <= row[1] <= 4 and 0 <= row[3] <= 4)

        for row in result['feudal_sparse']:
            self.assertEqual((row[0], row[4], *row[8:]), (0, 0, 0, 0, 0, 0))
            self.assertTrue(1 <= sum(row[4:8]) <= 4 and 0 <= sum(row[:4]) <= 7)

        for name, enemy_hi, own_hi in (('castle_sparse', 5, 8), ('castle_mix', 12, 12)):
            rows = result[name]
            for row in rows:
                self.assertEqual(row[11], 8)
                self.assertTrue(1 <= sum(row[4:8]) <= enemy_hi)
                self.assertTrue(0 <= sum(row[:4]) <= own_hi)
                if name == 'castle_mix':
                    self.assertGreaterEqual(sum(v > 0 for v in row[4:8]), 2)
            for bit in (8, 9, 10):
                self.assertEqual({row[bit] for row in rows}, {0, 8})
            self.assertTrue(any(row[0] > 0 or row[4] > 0 for row in rows))

    def test_excluded_and_determinism(self):
        base = panel((), n_per_group=16, seed=101)
        picked = {row for rows in base.values() for row in rows[:4]}
        snapshot = set(picked)
        self.addCleanup(random.setstate, random.getstate())
        random.seed(999)
        first = panel(picked, n_per_group=16, seed=101)
        random.seed(12345)
        second = panel([list(row) for row in sorted(picked)], n_per_group=16, seed=101)
        after = random.getstate()

        self.assertEqual(picked, snapshot)
        self.assertEqual(first, second)
        self.assertNotEqual(first, panel(picked, n_per_group=16, seed=102))
        self.assertEqual(after, random.Random(12345).getstate())
        for rows in first.values():
            self.assertTrue(picked.isdisjoint(rows))

    def test_zero_validation_and_exhaustion(self):
        self.assertEqual(panel((), n_per_group=0), {name: [] for name in GROUPS})
        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                panel((), n_per_group=bad)

        all_feudal_sparse = [
            (0, os_, oa, osk, 0, es, ea, esk, 0, 0, 0, 0)
            for os_ in range(8) for oa in range(8 - os_) for osk in range(8 - os_ - oa)
            for es in range(5) for ea in range(5 - es) for esk in range(5 - es - ea)
            if es + ea + esk >= 1
        ]
        with self.assertRaisesRegex(RuntimeError, 'feudal_sparse'):
            panel(all_feudal_sparse, n_per_group=1)


if __name__ == '__main__':
    unittest.main()
