"""The generated PER runs through real predicates and the 0.6.1 control interpreter."""
from unittest import TestCase
from unittest.mock import patch

from tools import learned_facts, learned_priority as policy, learned_probe as probe
from tools import learned_scores, learned_vm, native_inventory
from tools import xs_collect as bank, xs_eval, xs_scores, xs_trace


class Collect(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = bank.render()
        cls.program = xs_eval.Program(xs_scores.render())
        cls.fragment = xs_trace.fragment(cls.text)

    def test_structure_and_compact_bank(self):
        goals = dict(bank.active_features())
        self.assertEqual(len(goals), 73)
        self.assertEqual(set(goals), set(range(12100, 12174)) - {12165})
        self.assertEqual(learned_facts.FEATURES[65], 'foundation_archery-range>=1')
        for n, name in goals.items():
            self.assertEqual(learned_facts.FEATURES[n-12100], name)
            self.assertEqual(self.text.count(f'(set-goal {n} 1)'), 1)
        stats = native_inventory.checked(self.text.encode('ascii'))
        self.assertEqual(stats['rules'], 76)
        self.assertEqual(stats['footprints']['direct_orders'], 0)
        self.assertLessEqual(stats['max_elements'], 32)
        self.assertLess(max(map(len, self.text.splitlines())), 255)
        self.assertNotIn('12165', self.text)
        self.assertNotIn('ri-', self.text)
        self.assertNotIn('up-jump', self.text)

    def test_stale_flags_clear_and_all_scores_match(self):
        state = dict.fromkeys(range(12100, 12174), 1)
        active = bank.active_features()
        old = policy.resolve_tech(learned_scores.render())
        for scene, _ in probe.scenes(28):
            facts, inputs, *_ = probe.game_facts(scene)
            state[policy.MODE] = probe.MODES[probe.LAYOUTS[scene.others]]
            state[12027] = 2
            before = learned_vm.run(old, state, facts)
            state = xs_trace.execute(self.fragment, state, facts, self.program.run)
            self.assertEqual(state[12027], 2)
            for goal, feature in active:
                name, cut = feature.split('>=')
                self.assertEqual(state[goal], int(inputs[name] >= int(cut)), feature)
            for goal in learned_scores.SLOTS.values():
                self.assertEqual(state[goal], before[goal], goal)

    def test_missing_receipt_and_dirty_scores(self):
        facts = probe.game_facts(probe.Scene())[0]
        code = xs_trace.fragment(policy.decision(scoring=self.text))
        for skip, expected in [('abPpoReset', ['abPpoReset']),
                               ('abPpoScore', ['abPpoReset', 'abPpoScore'])]:
            calls = []

            def run(name, goals):
                calls.append(name)
                if name == skip:
                    return {**goals, 12010: 500000}
                return self.program.run(name, goals)

            initial = probe.memory(probe.queue())
            initial[12027] = 2
            after = xs_trace.execute(code, initial, facts, run)
            self.assertEqual(calls, expected)
            self.assertEqual((after[policy.MODE], after[policy.PICK], after[policy.SWAPPED]), (0, 0, -1))
            for col in policy.COLUMNS:
                self.assertTrue(all(after[n] == initial[n] for n in range(col, col+16)))

    def test_drift_rejected(self):
        for changed in ((), ('missing', 'missing'), ('x',)*101):
            with patch.object(learned_facts, 'FEATURES', changed), self.assertRaises(ValueError):
                bank.render()
        with patch.object(learned_scores, 'SLOTS', {'wait': 12000}), self.assertRaises(ValueError):
            bank.render()
        with self.assertRaises(ValueError):
            xs_trace.fragment(self.text.replace('abPpoReset', 'missing'))
