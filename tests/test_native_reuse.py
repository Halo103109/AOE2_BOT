"""Check the two reviews against the anonymous measurements in any checkout."""
from collections import Counter
import csv
import json
from pathlib import Path
import unittest

from tools import native_reuse as reuse

DATA = Path(__file__).resolve().parents[1] / 'experiments/teachers'


class Review(unittest.TestCase):
    def test_normalize_only_internal_destinations(self):
        a = ['(up-jump-direct c: 51)', '(set-goal 21 7)']
        b = ['(up-jump-direct c: 71)', '(set-goal 21 7)']
        self.assertEqual(reuse.key(a, 50), reuse.key(b, 70))
        self.assertNotEqual(reuse.key(a, 50), reuse.key(b, 69))
        self.assertNotEqual(reuse.key(a, 50), reuse.key([b[0], '(set-goal 21 8)'], 70))
        self.assertNotEqual(reuse.key(a, 51), reuse.key(b, 71 - 2))

    def test_independent_counts_and_nonoverlapping_loop_footprint(self):
        with (DATA / 'ab-core-signatures.csv').open(encoding='ascii', newline='') as f:
            rows = list(csv.DictReader(f))
        snap = json.loads(reuse.CHECKS.read_bytes())
        self.assertEqual(snap['validated_deletions'], 0)
        self.assertEqual(snap['unexpected_operations'], [])
        for skipped, expected in (({'jump'}, (205, 184, 21)), ({'jump', 'noop'}, (203, 182, 21))):
            pairs = [(a, b) for a, b in zip(rows, rows[1:])
                     if all(r['condition'] == 'true' and r['effect'] not in skipped for r in (a, b))]
            entries = sum(int(b['entry']) for a, b in pairs)
            overflow = sum(b['entry'] == '0' and int(a['size']) + int(b['size']) - 1 > 32
                           for a, b in pairs)
            self.assertEqual((len(pairs), entries, overflow), expected)
        equality = [r['equal'] for r in rows]
        self.assertTrue(all(a != b for a, b in zip(equality, equality[1:])))
        counts = Counter(equality)
        sizes = {r['equal']: int(r['size']) for r in rows}
        self.assertEqual(sum((c - 1) * sizes[k] for k, c in counts.items()), 1279)
        starts = snap['repeated_loop']['starts']
        self.assertEqual(len(starts), 25)
        self.assertTrue(all(i + 5 <= j for i, j in zip(starts, starts[1:])))
        self.assertEqual(len({tuple(equality[i + k] for k in (1, 3, 4)) for i in starts}), 1)
        self.assertEqual(len({equality[i + 2] for i in starts}), 25)
        self.assertEqual(equality[1521:1529], equality[1544:1552])
        self.assertEqual(snap['blocked_second_entries'], {'8073': [8071]})
        self.assertEqual(snap['review_in_place'], [8386, 8403, 8441, 8553])
        self.assertEqual(snap['true_noop']['1062'], [1055])
        self.assertEqual(snap['true_noop']['8464'], [8461])
