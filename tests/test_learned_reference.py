import unittest

from tools.learned_reference import apply_order, choose_slot

UNIQUE = 1  # an uncontrolled (e.g. unique) line
ALL = {38, 93, 4, 7, UNIQUE}


def queue(top=(38, 5, 9), **slots):
    rows = [(UNIQUE, 0, 0)] * 16
    for k, row in slots.items():
        rows[int(k[1:])] = row
    rows[15] = top
    return rows


def pick(rows, rec, researched=frozenset(), trainable=ALL, ready=ALL):
    return choose_slot(rows, rec, set(researched), set(trainable), set(ready))


class LearnedReference(unittest.TestCase):
    def test_promotes_highest_feasible_duplicate_and_swaps_whole_rows(self):
        rows = queue(s3=(4, 1, 2), s9=(4, 7, 8), s12=(4, 2, -1))
        before = list(rows)
        self.assertEqual(pick(rows, 'archer'), 9)
        out = apply_order(rows, 'archer', set(), ALL, ALL)
        self.assertEqual(rows, before)
        self.assertEqual(out[15], (4, 7, 8))
        self.assertEqual(out[9], (38, 5, 9))
        self.assertEqual(sorted(out), sorted(rows))

    def test_upgrade_state_must_match(self):
        rows = queue(s2=(93, 1, 1))
        self.assertIsNone(pick(rows, 'pikeman'))
        self.assertEqual(pick(rows, 'pikeman', {'pikeman'}), 2)
        self.assertIsNone(pick(rows, 'spearman', {'pikeman'}))
        self.assertEqual(pick(rows, 'spearman'), 2)

    def test_unique_or_locked_top_is_protected(self):
        self.assertIsNone(pick(queue(top=(UNIQUE, 3, 3), s4=(7, 1, 1)), 'skirmisher'))
        self.assertIsNone(pick(queue(top=(38, 3, -1), s4=(7, 1, 1)), 'skirmisher'))

    def test_readiness_and_missing_candidate(self):
        rows = queue(s4=(7, 1, 1))
        self.assertIsNone(pick(rows, 'skirmisher', ready=ALL - {7}))
        self.assertIsNone(pick(rows, 'skirmisher', trainable=ALL - {7}))
        self.assertIsNone(pick(rows, 'skirmisher', ready=ALL - {38}))
        self.assertIsNone(pick(rows, 'archer'))
        self.assertIsNone(pick(queue(s4=(7, 1, -2)), 'skirmisher'))

    def test_falls_back_for_satisfied_wait_and_unknown(self):
        rows = queue(s4=(38, 1, 1), s5=(7, 1, 1))
        for rec in ('knight', 'wait', 'paladin', ''):
            self.assertIsNone(pick(rows, rec))
            self.assertEqual(apply_order(rows, rec, set(), ALL, ALL), rows)

    def test_bad_input_types(self):
        with self.assertRaises(ValueError):
            pick(queue()[:15], 'knight')
        with self.assertRaises(ValueError):
            pick(queue(s0=[38, 1, 1]), 'knight')
        with self.assertRaises(ValueError):
            choose_slot(queue(), 'knight', ['pikeman'], ALL, ALL)


if __name__ == '__main__':
    unittest.main()
