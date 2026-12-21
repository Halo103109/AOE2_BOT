import itertools
import re
import unittest

import numpy as np

from tools.learned_route import ALLIES, FOES, MODE, MODES, OTHERS, classify, render
from tools.per_vm import Machine, Reader

ABSENT, ENEMY, ALLY, NEUTRAL = 0, 1, 2, 3


def run(own, seats, scans=1):
    """seats maps a slot to (my stance toward it, its stance toward me)."""
    rows = len(seats)
    active = np.zeros((rows, 9), dtype=bool)
    mine, theirs = np.zeros((rows, 9), dtype='int8'), np.zeros((rows, 9), dtype='int8')
    for r, row in enumerate(seats):
        active[r, own] = True
        for slot, (a, b) in row.items():
            active[r, slot], mine[r, slot], theirs[r, slot] = True, a, b
    machine = Machine(Reader(render()), rows)
    for goal in (MODE, OTHERS, FOES, ALLIES):
        machine.goals[goal][:] = -1
    data = {('player-number',): own, ('player-in-game',): active,
            ('stance-toward',): mine, ('players-stance',): theirs}
    for _ in range(scans):
        machine.scan(data)
    return machine


class LearnedRouteTests(unittest.TestCase):
    def test_static_format(self):
        text = render()
        self.assertTrue(text.isascii() and '\r' not in text and text.endswith(')\n'))
        self.assertLess(max(map(len, text.split('\n'))), 240)
        self.assertEqual(set(map(int, re.findall(r'goal (\d+)', text))), {12000, 12001, 12002, 12003})
        for banned in ('jump', 'chat', 'log', 'defconst', '#', 'strategic', 'current-age'):
            self.assertNotIn(banned, text)
        self.assertLessEqual(Reader(text).max_length, 16)

    def test_named_layouts(self):
        E, A = (ENEMY, ENEMY), (ALLY, ALLY)
        cases = [
            ({2: E}, 'lines', (1, 1, 0)),
            ({8: E, 2: A, 5: E}, 'lines', (3, 2, 1)),            # 2v2
            ({2: A, 3: E}, 'general', (2, 1, 1)),                # two humans vs one AI
            ({2: E, 3: E}, 'general', (2, 2, 0)),                # one AI vs two humans
            ({n: E for n in (2, 4, 6, 8)}, 'crowd', (4, 4, 0)),
            ({n: E for n in range(2, 9)}, 'crowd', (7, 7, 0)),
            ({2: E, 3: E, 4: E, 5: A}, 'general', (4, 3, 1)),
            ({2: (ENEMY, ALLY)}, None, (1, 0, 0)),               # one-sided hostility
            ({2: (ALLY, ENEMY), 3: (NEUTRAL, ENEMY)}, None, (2, 0, 0)),
            ({2: (ALLY, NEUTRAL), 3: A}, None, (2, 0, 1)),
            ({2: E, 3: E, 4: E, 5: (ENEMY, NEUTRAL)}, 'general', (4, 3, 0)),
            ({}, None, (0, 0, 0)),
        ]
        m = run(1, [seats for seats, _, _ in cases], scans=2)
        for r, (seats, name, counts) in enumerate(cases):
            with self.subTest(seats=seats):
                got = tuple(int(m.goals[g][r]) for g in (OTHERS, FOES, ALLIES))
                self.assertEqual(got, counts)
                self.assertEqual(classify(*counts), name)
                self.assertEqual(m.goals[MODE][r], MODES.get(name, 0))

    def test_every_relation_from_a_middle_seat(self):
        codes = [ABSENT, (ENEMY, ENEMY), (ALLY, ALLY), (ENEMY, ALLY)]
        others = [n for n in range(1, 9) if n != 4]
        seats = [{n: c for n, c in zip(others, combo) if c}
                 for combo in itertools.product(codes, repeat=7)]
        m = run(4, seats)
        for r in range(len(seats)):
            row = list(seats[r].values())
            counts = len(row), row.count((ENEMY, ENEMY)), row.count((ALLY, ALLY))
            self.assertEqual(m.goals[MODE][r], MODES.get(classify(*counts), 0), seats[r])

    def test_classify_rejects_bad_counts(self):
        self.assertEqual(classify(3, 2, 1), 'lines')
        self.assertIsNone(classify(7, 0, 7))
        for bad in ((8, 1, 0), (-1, 0, 0), (2, 2, 1), (1, True, 0), (2.0, 1, 0)):
            with self.assertRaises(ValueError):
                classify(*bad)


if __name__ == '__main__':
    unittest.main()
