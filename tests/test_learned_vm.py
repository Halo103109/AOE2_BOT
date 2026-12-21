import ast
import pathlib
import unittest

from tools.learned_vm import HIGH, LOW, PerError, run


def rule(conditions, actions):
    return f'(defrule {conditions} => {actions})\n'


class ConditionTests(unittest.TestCase):
    def fires(self, condition, goals=None, facts=None):
        return run(rule(condition, '(set-goal 9 1)'), goals or {}, facts or {}).get(9) == 1

    def test_logic_truth_tables(self):
        facts = {'(a)': True, '(b)': False}
        self.assertTrue(self.fires('(true)'))
        self.assertTrue(self.fires('(a)', facts=facts))
        self.assertFalse(self.fires('(b)', facts=facts))
        self.assertTrue(self.fires('(not (b))', facts=facts))
        self.assertFalse(self.fires('(not (true))'))
        for x, y in ((True, True), (True, False), (False, True), (False, False)):
            values = {'(x)': x, '(y)': y}
            self.assertEqual(self.fires('(and (x) (y))', facts=values), x and y)
            self.assertEqual(self.fires('(or (x) (y))', facts=values), x or y)
        self.assertTrue(self.fires('(or (b) (and (a) (not (or (b) (b)))))', facts=facts))
        self.assertFalse(self.fires('(true) (b)', facts=facts))

    def test_goal_comparisons(self):
        goals = {1: 5, 2: 7}
        self.assertTrue(self.fires('(goal 1 5)', goals))
        self.assertFalse(self.fires('(goal 1 4)', goals))
        self.assertTrue(self.fires('(goal 3 0)', goals))
        self.assertTrue(self.fires('(goal 1 -0005)', {1: -5}))
        expected = {'==': (False, True, False), '!=': (True, False, True),
                    '<': (True, False, False), '>': (False, False, True),
                    '<=': (True, True, False), '>=': (False, True, True)}
        for op, row in expected.items():
            for operand, outcome in zip((6, 5, 4), row):
                self.assertEqual(self.fires(f'(up-compare-goal 1 c:{op} {operand})', goals), outcome)
            for other, outcome in zip((6, 5, 4), row):
                state = {1: 5, 2: other}
                self.assertEqual(self.fires(f'(up-compare-goal 1 g:{op} 2)', state), outcome)
        self.assertTrue(self.fires('(up-compare-goal 4 g:== 3)'))

    def test_external_fact_text_is_normalized(self):
        program = '(defrule\n  (food-amount   >=\n\t60 )  ; comment ( ignored\n => (set-goal 1 1))'
        self.assertEqual(run(program, {}, {'(food-amount >= 60)': True}), {1: 1})
        self.assertEqual(run(program, {}, {'(food-amount >= 60)': False}), {})
        with self.assertRaisesRegex(PerError, 'explicit'):
            run(program, {}, {'(food-amount >=  60)': True})


class OrderAndActionTests(unittest.TestCase):
    def test_single_pass_in_order(self):
        program = ''.join((
            rule('(goal 2 1)', '(set-goal 3 1)'),       # sees no later write
            rule('(goal 1 0)', '(set-goal 1 5) (up-modify-goal 2 g:= 1)'),
            rule('(goal 1 0)', '(set-goal 4 1)'),       # sees the write above
            rule('(goal 2 5)', '(up-modify-goal 2 c:+ 1) (up-modify-goal 2 c:- 10)'),
        ))
        self.assertEqual(run(program, {}, {}), {1: 5, 2: -4})

    def test_modify_operators_and_inputs_are_copied(self):
        goals = {1: 10, 2: 3, 7: 70}
        facts = {'(x)': True}
        before = (dict(goals), dict(facts))
        program = rule('(x)', ' '.join((
            '(up-modify-goal 1 c:+ -4)', '(up-modify-goal 1 c:- 1)', '(up-modify-goal 1 g:+ 2)',
            '(up-modify-goal 1 g:- 2)', '(up-modify-goal 5 g:= 1)', '(up-modify-goal 6 c:= -9)',
            '(up-modify-goal 8 g:- 1)')))
        result = run(program, goals, facts)
        self.assertEqual(result, {1: 5, 2: 3, 5: 5, 6: -9, 7: 70, 8: -5})
        self.assertEqual((goals, facts), before)
        self.assertIsNot(result, goals)

    def test_argmax_fixture(self):
        """Score, then pick the first strictly larger score, as generated rules do."""
        best, pick = 20, 21
        program = rule('(true)', f'(set-goal {best} {-2**30}) (set-goal {pick} -1)')
        program += rule('(enemy-near)', '(up-modify-goal 1 c:+ 3) (up-modify-goal 2 c:+ 3)')
        program += rule('(not (enemy-near))', '(up-modify-goal 2 c:+ 1)')
        for i in (1, 2, 3):
            program += rule(f'(up-compare-goal {i} g:> {best})',
                            f'(up-modify-goal {best} g:= {i}) (set-goal {pick} {i})')
        self.assertEqual(run(program, {1: 1, 2: 1, 3: 0}, {'(enemy-near)': True})[pick], 1)
        self.assertEqual(run(program, {1: 1, 2: 1, 3: 0}, {'(enemy-near)': False})[pick], 2)
        self.assertEqual(run(program, {3: 9}, {'(enemy-near)': True})[pick], 3)


class RejectionTests(unittest.TestCase):
    def rejects(self, program, goals=None, facts=None):
        with self.assertRaises(PerError):
            run(program, {} if goals is None else goals, {} if facts is None else facts)

    def test_disallowed_actions_fail_even_if_never_fired(self):
        for action in ('(up-jump-rule 1)', '(up-jump-direct c: 1)', '(train villager)',
                       '(research loom)', '(set-strategic-number 1 2)', '(up-modify-sn 1 c:= 2)',
                       '(chat-to-all hi)', '(disable-self)', '(up-modify-goal 1 c:* 2)',
                       '(up-modify-goal 1 = 2)', '(up-modify-goal 1 s:= 2)', '(set-goal 1)',
                       'set-goal', '()'):
            with self.subTest(action=action):
                self.rejects(rule('(not (true))', action))

    def test_malformed_facts(self):
        for condition in ('(and (true))', '(or (true) (true) (true))', '(not)', '(true 1)',
                          '(goal 1)', '(goal x 1)', '(up-compare-goal 1 <= 2)',
                          '(up-compare-goal 1 c:=< 2)', '(up-compare-goal 1 g:== 0)',
                          '(missing)', 'true', '()'):
            with self.subTest(condition=condition):
                self.rejects(rule(condition, '(set-goal 1 1)'))
        self.rejects(rule('(x)', '(set-goal 1 1)'), facts={'(x)': 1})

    def test_malformed_programs(self):
        for program in ('(defrule (true) (set-goal 1 1))', '(defrule (true) => => (set-goal 1 1))',
                        '(defrule => (set-goal 1 1))', '(defrule (true) =>)',
                        '(defrule (true) => (set-goal 1 1)', '(defrule (true) => (set-goal 1 1)))',
                        '(defconst x 1)', 'defrule', '(defrule (true) => (set-goal 1 "1"))',
                        '(defrule (true) => (set-goal 1 é))', '(load "x")'):
            with self.subTest(program=program):
                self.rejects(program)
        self.rejects(None)
        self.assertEqual(run('; only a comment\n', {1: 2}, {}), {1: 2})

    def test_goal_ids_and_signed_32_bit_range(self):
        for goal in ('0', '16001', '-1', 'score'):
            self.rejects(rule('(true)', f'(set-goal {goal} 1)'))
        self.assertEqual(run(rule('(true)', f'(set-goal 16000 {LOW}) (set-goal 1 {HIGH})'), {}, {}),
                         {16000: LOW, 1: HIGH})
        for value in (HIGH+1, LOW-1, 10**20):
            self.rejects(rule('(true)', f'(set-goal 1 {value})'))
        goals = {1: HIGH}
        self.rejects(rule('(true)', '(up-modify-goal 1 c:+ 1)'), goals)
        self.assertEqual(goals, {1: HIGH})
        self.rejects(rule('(true)', '(up-modify-goal 1 g:- 2)'), {1: LOW, 2: 1})
        for bad in ({0: 1}, {True: 1}, {'1': 1}, {1: True}, {1: 1.0}, {1: HIGH+1}, []):
            self.rejects('', bad)
        self.rejects('', {}, [])


class SourceTests(unittest.TestCase):
    def test_standard_library_only_without_eval(self):
        path = pathlib.Path(__file__).resolve().parents[1]/'tools'/'learned_vm.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split('.')[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or '').split('.')[0])
        self.assertEqual(imported, {'functools', 'operator', 're'})
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertFalse(names & {'eval', 'exec', 'compile', '__import__'})


if __name__ == '__main__':
    unittest.main()
