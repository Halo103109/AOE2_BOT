"""Check emitted XS with the independent parser and frozen model files."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from tools import learned_actor, learned_scores, xs_basis, xs_eval, xs_scores


class Program(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = xs_scores.render()
        cls.run_xs = xs_eval.Program(cls.source).run

    def test_all_coefficients_and_receipts(self):
        report = xs_basis.audit(self.run_xs)
        self.assertEqual(report['verified_weights'], 1040)
        self.assertEqual(report['skipped_goals'], [12165])
        self.assertEqual(report['checks']['single_feature'], 3 * 74)

    def test_no_ten_digit_literal_or_global_state(self):
        text = self.source
        self.assertTrue(text.isascii())
        self.assertLess(max(len(f.splitlines()) for f in text.split('\n\n')), 100)
        self.assertLessEqual(max(map(len, text.splitlines())), 200)
        self.assertNotRegex(text, r'\d{10}|12165|static|xsWrite|xsRead|xsChat')
        for mode in (1, 2):
            out = self.run_xs('abPpoScore', {12000: mode, 12027: 1})
            for n in (12014, 12015, 12016):
                self.assertEqual(out[n], -(2**30))

    def test_non_boolean_flags_do_not_trigger(self):
        start = {12000: 3, 12027: 1}
        expected = self.run_xs('abPpoScore', start)
        for value in (-1, 2, 7):
            state = {**start, **dict.fromkeys(range(12100, 12174), value)}
            after = self.run_xs('abPpoScore', state)
            for n in learned_scores.SLOTS.values():
                self.assertEqual(after[n], expected[n])

    def test_unrecognized_model_and_overflow(self):
        actor = learned_actor.load_actor('general')
        with patch.object(learned_actor, 'load_actor', return_value=actor), self.assertRaises(ValueError):
            xs_scores.render()
        row = (1 << 30,) + actor.weights[0][1:]
        with self.assertRaises(ValueError):
            replace(actor, weights=(row, *actor.weights[1:]))

    def test_one_bad_constant_cannot_pass_audit(self):
        source = self.source.replace('s0 = s0 + 151;', 's0 = s0 + 152;', 1)
        self.assertNotEqual(source, self.source)
        with self.assertRaises(ValueError):
            xs_basis.audit(xs_eval.Program(source).run)
