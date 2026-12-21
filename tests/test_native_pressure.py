"""Recompute the anonymous AB-Core rule pressure without any PER or address data."""
import csv
from collections import Counter
from io import StringIO
import json
from pathlib import Path
import unittest

try:
    from tools import native_inventory as inv, native_pressure as pressure
except ImportError:  # the evidence files live on a separate branch until merged
    inv = pressure = None

ROOT = Path(__file__).resolve().parents[1]
TEACHERS = ROOT / 'experiments/teachers'
INTS = ('id', 'section', 'equal', 'facts', 'actions', 'size', 'entry', 'relative_zone')
FILES = [TEACHERS / n for n in ('ab-core-signatures.csv', 'ab-core-pressure.json',
                                'ab-core-inventory.json')]


def parse(text):
    return [{k: int(v) if k in INTS else v for k, v in r.items()}
            for r in csv.DictReader(StringIO(text, newline=''))]


def load(name, encoding='utf-8'):
    # A Windows checkout may store CRLF; decode bytes so both endings read alike.
    return (TEACHERS / name).read_bytes().decode(encoding)


def write(i, size=2, section=0, entry=0, zone=0, effect='literal_write'):
    return dict(id=i, section=section, group='g', equal=i, facts=1, actions=size - 1,
                size=size, condition='true', effect=effect, entry=entry, relative_zone=zone)


@unittest.skipIf(pressure is None or not all(p.is_file() for p in FILES),
                 'native pressure evidence is not checked out')
class TestNativePressure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = load('ab-core-signatures.csv', 'ascii')  # no PER text inside
        cls.rows = parse(text)
        cls.crlf = parse(text.replace('\r\n', '\n').replace('\n', '\r\n'))
        cls.snap = json.loads(load('ab-core-pressure.json'))
        cls.inv = json.loads(load('ab-core-inventory.json'))

    def test_integrity(self):
        rows, layout = self.rows, list(inv.layout())
        self.assertEqual(rows, self.crlf)
        self.assertEqual([r['id'] for r in rows], list(range(inv.SIZE)))
        self.assertEqual(list(rows[0]), ['id', 'section', 'group', 'equal', 'facts', 'actions',
                                         'size', 'condition', 'effect', 'entry', 'relative_zone'])
        zone = {i: (s, g) for s, e, g, _ in layout for i in range(s, e)}
        self.assertTrue(all((r['section'], r['group']) == zone[r['id']] for r in rows))
        self.assertTrue(all(r['size'] == r['facts'] + r['actions'] and 2 <= r['size'] <= 32
                            for r in rows))
        self.assertLessEqual({r['condition'] for r in rows}, {'true', 'stateful', 'other'})
        self.assertLessEqual({r['effect'] for r in rows},
                             {'jump', 'noop', 'direct', 'literal_write', 'other'})
        self.assertLessEqual({r[k] for r in rows for k in ('entry', 'relative_zone')}, {0, 1})
        seen = []  # equality ids are assigned in first-appearance order
        for r in rows:
            if r['equal'] == len(seen):
                seen.append(r['equal'])
            self.assertLess(r['equal'], len(seen))
        sizes = [r['size'] for r in rows]
        self.assertEqual((sum(sizes), max(sizes), sizes.count(32)),
                         (self.inv['elements'], self.inv['max_elements'], self.inv['full_rules']))
        self.assertEqual(Counter(r['group'] for r in rows),
                         {k: v['rules'] for k, v in self.inv['groups'].items()})
        self.assertEqual(sum(r['entry'] for r in rows), self.snap['flow']['known_entries'])
        self.assertEqual(rows[0]['entry'], 1)

    def test_summary_recomputes(self):
        # Without real addresses the flow block is borrowed, so it is not compared.
        got = pressure.summary(self.rows, self.snap['flow'])
        drop = lambda d: {k: v for k, v in d.items() if k != 'flow'}
        self.assertEqual(drop(got), drop(self.snap))
        self.assertEqual((got['total'], got['distinct'], got['repeated_classes'],
                          got['duplicate_surplus']), (8715, 8346, 89, 369))
        self.assertEqual(got['noops'], {'stateful': 46, 'true': 6})
        self.assertEqual((got['pack_candidates'], got['possible_savings'],
                          got['validated_deletions']), ([], 0, 0))

    def test_numbered_slots_and_blockers(self):
        rows = self.rows
        slots = [r['id'] for r in rows if r['effect'] == 'noop' and r['condition'] == 'true'
                 and not r['entry'] and not r['relative_zone']]
        self.assertEqual(slots, [8386, 8403, 8441, 8553])
        pairs = [(a, b) for a, b in zip(rows, rows[1:])
                 if a['effect'] == b['effect'] == 'literal_write'
                 and not a['relative_zone'] and not b['relative_zone']]
        self.assertTrue(all(a['section'] == b['section'] for a, b in pairs))
        over = [a['id'] for a, b in pairs if a['size'] + b['actions'] > 32]
        entry = [a['id'] for a, b in pairs if a['size'] + b['actions'] <= 32 and b['entry']]
        self.assertEqual((over, entry), ([3641, 3642, 3646, 7682], [3774, 4964]))
        self.assertEqual(len(pairs), len(over) + len(entry))

    def test_pack_synthetic(self):
        span = lambda rows: [(r['first'], r['last'], r['elements']) for r in pressure.pack(rows)]
        self.assertEqual(span([write(0, 2), write(1, 31)]), [(0, 1, 32)])
        self.assertEqual(span([write(0, 3), write(1, 31)]), [])  # 33 elements
        self.assertEqual(span([write(0, 2, entry=1), write(1, 2)]), [(0, 1, 3)])
        self.assertEqual(span([write(0, 2), write(1, 2, entry=1)]), [])
        self.assertEqual(span([write(0, 2), write(1, 2, zone=1), write(2, 2)]), [])
        self.assertEqual(span([write(0, 2), write(1, 2, section=5)]), [])
        self.assertEqual(span([write(0, 2), write(1, 2, effect='noop'), write(2, 2)]), [])
        self.assertEqual(span([write(0, 2), write(1, 2), write(2, 2)]), [(0, 2, 4)])


if __name__ == '__main__':
    unittest.main()
