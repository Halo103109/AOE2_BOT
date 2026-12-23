"""Hand-written sibling endings and a scripted scorer. No model, fit or match."""
import unittest
from unittest.mock import patch

from training.loop import contrast
from training.loop.rewards import terminal

LEGAL = (0, 1, 2, 3)


class Scripted:
    """Returns the scores stored in the start's x. Stands in for a frozen Q head."""
    def __init__(self, spec):
        self.spec = spec

    def infer(self, x, mask, *, state=None):
        return dict(q=[v if ok else None for v, ok in zip(x, mask, strict=True)])


def start(number, scores, endings, *, family=None, rule=1, seat=1):
    """One recorded start. endings maps each simulated action to its result."""
    key = dict(start=f's{number}', seat=seat, family=family or f'f{number}')
    censored = 'unresolved' in endings.values()
    rows = [] if censored else [
        dict(key, action=k, target=t, score=terminal(t), x=list(scores), state=None,
             mask=[i in LEGAL for i in range(len(scores))], expert=rule)
        for k, t in endings.items()]
    return rows, dict(key, censored=censored, count=len(endings))


def report(*starts):
    held = dict(rows=[r for rows, _ in starts for r in rows], audits=[a for _, a in starts])
    with patch.object(contrast, 'Frozen', Scripted):
        return contrast.report({}, held, draws=200)


FULL = {0: 'loss', 1: 'loss', 2: 'win', 3: 'draw'}      # uniform mean .375


class ContrastTests(unittest.TestCase):
    def test_correct_order_beats_uniform_base_and_rule(self):
        out = report(*(start(i, [.1, .2, .9, .5], FULL) for i in range(4)))
        self.assertEqual((out['informative_starts'], out['informative_families']), (4, 4))
        self.assertIs(type(out['informative_families']), int)
        self.assertAlmostEqual(out['uniform_gain']['low'], .625)
        self.assertEqual(out['pair_accuracy']['delta'], 1.)
        self.assertEqual((out['pairs'], out['tied_pairs']), (20, 0))
        for name in ('base', 'rule'):
            for side in ('pessimistic', 'optimistic'):
                self.assertEqual(out['menu_gain'][name][side]['delta'], 1.)
        self.assertEqual(set(out['menu_gain']['base']['pessimistic']),
                         {'delta', 'families', 'n', 'low', 'high'})

    def test_reversed_order_is_reported_as_harm(self):
        out = report(*(start(i, [.9, .8, .1, .3], FULL) for i in range(4)))
        self.assertAlmostEqual(out['uniform_gain']['high'], -.375)
        self.assertEqual(out['pair_accuracy']['delta'], 0.)
        self.assertEqual(out['menu_gain']['base']['pessimistic']['delta'], 0.)   # it always picks base

    def test_flat_and_noisy_scores_earn_nothing(self):
        # Noise favours the winner here. An exact argmax would claim a gain.
        for scores in ([.5]*4, [.5, .5, .5+9e-7, .5+4e-7]):
            with self.subTest(scores=scores):
                out = report(*(start(i, scores, FULL) for i in range(4)))
                self.assertEqual(out['tied_first'], 4)
                self.assertEqual([out['uniform_gain'][k] for k in ('delta', 'low', 'high')], [0.]*3)
                self.assertEqual(out['pair_accuracy']['delta'], .5)
                self.assertEqual((out['pairs'], out['tied_pairs']), (20, 20))

    def test_difference_above_the_tolerance_is_a_choice(self):
        out = report(start(0, [.5, .5, .5+1e-5, .5], FULL))
        self.assertEqual(out['tied_first'], 0)
        self.assertAlmostEqual(out['uniform_gain']['delta'], .625)

    def test_flat_scores_do_not_default_to_base(self):
        # Breaking ties by index would pick base and report a full point here.
        endings = {0: 'win', 1: 'loss', 2: 'loss', 3: 'loss'}
        out = report(start(0, [.5]*4, endings))
        self.assertEqual(out['uniform_gain']['delta'], 0.)
        self.assertEqual(out['menu_gain']['base']['pessimistic']['delta'], -.75)
        self.assertEqual(out['menu_gain']['rule']['pessimistic']['delta'], .25)

    def test_partial_tie_averages_its_members(self):
        out = report(start(0, [.1, .1, .8, .8], FULL))
        self.assertAlmostEqual(out['uniform_gain']['delta'], .75-.375)
        self.assertEqual(out['tied_first'], 1)

    def test_equal_endings_carry_no_contrast(self):
        out = report(*(start(i, [.1, .2, .9, .5], {0: end, 2: end}) for i, end in
                       enumerate(('win', 'loss', 'draw'))))
        self.assertEqual((out['informative_starts'], out['informative_families'], out['pairs']), (0, 0, 0))
        self.assertIsNone(out['uniform_gain'])
        self.assertIsNone(out['pair_accuracy'])
        self.assertEqual(out['menu_gain']['base']['pessimistic']['delta'], 0.)

    def test_untested_first_choice_claims_nothing(self):
        out = report(start(0, [.1, .2, .7, .9], {0: 'loss', 1: 'loss', 2: 'win'}))
        self.assertEqual(out['untested_first'], 1)
        self.assertAlmostEqual(out['uniform_gain']['delta'], -1/3)
        self.assertEqual(out['pair_accuracy']['delta'], 1.)    # tested siblings are still ordered
        self.assertEqual(out['menu_gain']['base']['pessimistic']['delta'], 0.)
        self.assertEqual(out['menu_gain']['base']['optimistic']['delta'], 1.)

    def test_untested_comparator_is_bounded_and_itself_is_a_tie(self):
        scores, endings = [.1, .2, .9, .5], {0: 'loss', 2: 'win'}
        unknown = report(start(0, scores, endings, rule=1))['menu_gain']['rule']
        self.assertEqual((unknown['pessimistic']['delta'], unknown['optimistic']['delta']), (0., 1.))
        same = report(start(0, [.1, .2, .3, .9], endings, rule=3))['menu_gain']['rule']
        self.assertEqual((same['pessimistic']['delta'], same['optimistic']['delta']), (0., 0.))

    def test_unresolved_start_widens_only_the_menu_bounds(self):
        good = start(0, [.1, .2, .9, .5], FULL, family='a')
        cut = start(1, [.1, .2, .9, .5], FULL | {1: 'unresolved'}, family='a')
        lone = start(2, [.1, .2, .9, .5], FULL | {1: 'unresolved'}, family='b')
        out = report(good, cut, lone)
        self.assertEqual((out['starts'], out['unresolved_starts'], out['informative_starts']), (3, 2, 1))
        self.assertAlmostEqual(out['uniform_gain']['delta'], .625)
        for name in ('base', 'rule'):
            low, high = (out['menu_gain'][name][s] for s in ('pessimistic', 'optimistic'))
            self.assertEqual((low['families'], low['n']), (2, 3))
            self.assertEqual((low['delta'], high['delta']), (-.5, 1.))
        only = report(lone)
        self.assertIsNone(only['uniform_gain'])
        self.assertEqual(only['informative_families'], 0)
        self.assertEqual(only['menu_gain']['base']['pessimistic']['high'], -1.)
        self.assertEqual(only['menu_gain']['base']['optimistic']['low'], 1.)

    def test_many_starts_from_one_opening_count_once(self):
        right = [start(i, [.1, .2, .9, .5], FULL, family='busy') for i in range(9)]
        wrong = start(9, [.9, .8, .1, .3], FULL, family='quiet')
        out = report(*right, wrong)
        self.assertEqual(out['informative_families'], 2)
        self.assertAlmostEqual(out['uniform_gain']['delta'], (.625-.375)/2)
        self.assertAlmostEqual(out['pair_accuracy']['delta'], .5)

    def test_seats_are_separate_and_illegal_actions_never_win(self):
        out = report(start(0, [.1, .2, .9, .5, 7.], FULL, family='a'),
                     start(0, [.9, .8, .1, .3, 7.], FULL, family='a', seat=2))
        self.assertEqual((out['starts'], out['untested_first']), (2, 0))
        self.assertAlmostEqual(out['uniform_gain']['delta'], .125)

    def test_missing_evidence_is_refused(self):
        a, b = (start(i, [.1, .2, .9, .5], FULL) for i in range(2))
        with patch.object(contrast, 'Frozen', Scripted):
            with self.assertRaisesRegex(ValueError, 'disagree'):
                contrast.report({}, dict(rows=a[0]+b[0], audits=[a[1]]), draws=200)
            with self.assertRaisesRegex(ValueError, 'noncontiguous'):
                contrast.report({}, dict(rows=a[0][:2]+b[0]+a[0][2:], audits=[a[1], b[1]]), draws=200)
        with self.assertRaisesRegex(ValueError, 'unscored'):
            report(start(0, [.1, float('nan'), .9, .5], FULL))


if __name__ == '__main__':
    unittest.main()
