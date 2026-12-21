import random
import unittest
from unittest.mock import patch

from tools.xs_eval import MAX_STEPS, Program

SAMPLE = '''
void abGeneral() { int s0 = -20; s0 = s0 + 20; xsSetGoal(12010, s0); }
void abRush() {
  int s1 = 0;
  if (xsGetGoal(12100) == 1) { s1 = s1 - 30; if (xsGetGoal(12101) == -2) { int t = 7; xsSetGoal(12011, t); } }
  if (xsGetGoal(12100) == 2) { }
  xsSetGoal(12027, 1); xsSetGoal(12012, s1); abGeneral();
}
'''


FEATURES = range(12200, 12240)


def synthetic(seed=7, strategies=3, ops=400, slots=12):
    """Feature-guarded quantized scoring: about 50 KB and 1200 additions over three strategies."""
    rng = random.Random(seed)
    lines, plans = ['void abGeneral(){xsSetGoal(12027, 1);}'], []
    for k in range(1, strategies + 1):
        init = [rng.randint(-500, 500) for _ in range(slots)]
        terms = [(rng.choice(FEATURES) if rng.random() < 0.7 else None, rng.randrange(slots),
                  rng.choice('+-'), rng.randint(1, 999)) for _ in range(ops)]
        body = [f'int s{i} = {v};' for i, v in enumerate(init)]
        for goal, i, op, n in terms:
            step = f's{i} = s{i} {op} {n};'
            body.append(step if goal is None else f'if (xsGetGoal({goal}) == 1) {{ {step} }}')
        body += [f'xsSetGoal({12010 + i}, s{i});' for i in range(slots)]
        lines.append(f'void abStrategy{k}() {{\n  ' + '\n  '.join(body) + '\n  abGeneral();\n}')
        plans.append((init, terms))
    lines.append('void abMain() {\n' + ''.join(
        f'  if (xsGetGoal(12100) == {k}) {{ abStrategy{k}(); }}\n' for k in range(1, strategies + 1)) + '}')
    return '\n'.join(lines), plans


def reference(plans, k, features):
    """Expected goals and the exact number of statements abMain executes."""
    init, terms = plans[k - 1]
    values, steps = list(init), len(plans) + 1 + len(init) * 2 + 2
    for goal, i, op, n in terms:
        steps += 1
        if goal is None or features.get(goal) == 1:
            steps += goal is not None
            values[i] += n if op == '+' else -n
    return {12100: k, 12027: 1, **features, **{12010 + i: v for i, v in enumerate(values)}}, steps


class XsEvalTest(unittest.TestCase):
    def test_sample_semantics(self):
        program = Program(SAMPLE)
        goals = {12100: 1, 12101: -2, 500: 9}
        out = program.run('abRush', goals)
        self.assertEqual(out, {12100: 1, 12101: -2, 500: 9, 12010: 0, 12011: 7, 12012: -30, 12027: 1})
        self.assertEqual(goals, {12100: 1, 12101: -2, 500: 9})
        self.assertEqual(program.run('abRush', {}), {12010: 0, 12012: 0, 12027: 1})
        self.assertEqual(program.run('abRush', {12100: 2, 12012: 5}), {12100: 2, 12010: 0, 12012: 0, 12027: 1})
        self.assertIsNot(program.run('abGeneral', goals), goals)

    def test_free_whitespace_and_empty_bodies(self):
        program = Program('void\ta(){}void b ( ) {\r\n int x=-\n5 ;x=x+5;if(xsGetGoal(1)==0){if(xsGetGoal(16000)==0){}}'
                          'xsSetGoal(16000,x);a();}')
        self.assertEqual(program.run('b', {}), {16000: 0})
        self.assertEqual(program.run('a', {7: 7}), {7: 7})

    def test_synthetic_strategies(self):
        source, plans = synthetic()
        self.assertTrue(40_000 < len(source.encode()) < 60_000, len(source))
        self.assertEqual(sum(len(terms) for _, terms in plans), 1200)
        program = Program(source)
        self.assertEqual(program.run('abMain', {}), {})
        rng = random.Random(11)
        for trial in range(30):
            k = trial % len(plans) + 1
            features = {g: rng.randint(0, 1) for g in FEATURES if rng.random() < 0.8}
            want, steps = reference(plans, k, features)
            self.assertTrue(450 < steps < 750, steps)  # about 600 statements per run
            self.assertEqual(program.run('abMain', {12100: k, **features}), want)
            with patch('tools.xs_eval.MAX_STEPS', steps):
                program.run('abMain', {12100: k, **features})
            with patch('tools.xs_eval.MAX_STEPS', steps - 1), self.assertRaises(ValueError):
                program.run('abMain', {12100: k, **features})

    def test_rejects(self):
        void = 'void f() { %s }'
        bad = {
            'else': void % 'if (xsGetGoal(1) == 1) { } else { }',
            'return': void % 'return;',
            'comment': void % '// x',
            'block comment': void % '/* x */',
            'string': void % 'xsSetGoal(1, "a");',
            'global': 'int g = 1; ' + void % '',
            'preprocessor': '#include "x"\n' + void % '',
            'params': 'void f(int a) { }',
            'non-void': 'int f() { }',
            'dynamic rhs': void % 'int a = 1; int b = 2; a = a + b;',
            'other var': void % 'int a = 1; int b = 2; a = b + 1;',
            'multiply': void % 'int a = 1; a = a * 2;',
            'negative step': void % 'int a = 1; a = a + -2;',
            'zero step': void % 'int a = 1; a = a + 0;',
            'two steps': void % 'int a = 1; a = a + 1 + 1;',
            'plain assign': void % 'int a = 1; a = 2;',
            'no init': void % 'int a;',
            'not equal': void % 'if (xsGetGoal(1) != 1) { }',
            'bare if': void % 'if (xsGetGoal(1) == 1) xsSetGoal(1, 1);',
            'goal expr': void % 'xsSetGoal(1 + 1, 1);',
            'goal zero': void % 'xsSetGoal(0, 1);',
            'goal high': void % 'xsSetGoal(16001, 1);',
            'get goal high': void % 'if (xsGetGoal(16001) == 1) { }',
            'goal negative': void % 'xsSetGoal(-1, 1);',
            'leading zero': void % 'int a = 07;',
            'too big': void % 'int a = 2147483648;',
            'too small': void % 'int a = -2147483649;',
            'underscore': void % 'int a_b = 1;',
            'digit first': void % 'int 1a = 1;',
            'unicode digit': void % 'int a = ١;',
            'unicode name': void % 'int é = 1;',
            'reserved name': void % 'int if = 1;',
            'redefine var': void % 'int a = 1; int a = 2;',
            'shadow var': void % 'int a = 1; if (xsGetGoal(1) == 1) { int a = 2; }',
            'out of scope': void % 'if (xsGetGoal(1) == 1) { int a = 2; } a = a + 1;',
            'undefined var': void % 'xsSetGoal(1, a);',
            'undefined func': void % 'g();',
            'self recursion': 'void f() { f(); }',
            'forward call': 'void f() { g(); } void g() { }',
            'redefine func': 'void f() { } void f() { }',
            'var named func': 'void g() { } ' + void % 'int g = 1;',
            'missing semicolon': void % 'xsSetGoal(1, 1)',
            'unclosed': 'void f() {',
            'empty': ' \n',
            'nested too deep': 'void f() {' + 'if (xsGetGoal(1) == 0) {' * 40 + '}' * 41,
        }
        for label, source in bad.items():
            with self.subTest(label), self.assertRaises(ValueError):
                Program(source)
        for source in (None, b'void f() { }', 'void f() { }' * 100_000):
            with self.assertRaises(ValueError):
                Program(source)

    def test_run_rejects(self):
        program = Program(SAMPLE + 'void up() { int a = 2147483640; a = a + 7; a = a + 1; }'
                          ' void down() { int a = -2147483640; a = a - 9; }')
        for entry, goals in (('up', {}), ('down', {}), ('missing', {}), (None, {}), ('abRush', {0: 1}),
                             ('abRush', {16001: 1}), ('abRush', {1: 2**31}), ('abRush', {True: 1}),
                             ('abRush', {1: 1.0}), ('abRush', [(1, 1)])):
            with self.subTest(entry=entry, goals=goals), self.assertRaises(ValueError):
                program.run(entry, goals)
        self.assertEqual(program.run('abRush', {}), {12010: 0, 12012: 0, 12027: 1})

    def test_run_limits(self):
        chain = ['void f0() { xsSetGoal(1, 1); }']
        chain += [f'void f{i}() {{ f{i - 1}(); f{i - 1}(); }}' for i in range(1, 25)]
        program = Program(' '.join(chain))
        self.assertEqual(program.run('f8', {}), {1: 1})
        with self.assertRaises(ValueError):
            program.run('f24', {})  # 2**24 calls exceed the step budget
        deep = ['void g0() { }'] + [f'void g{i}() {{ if (xsGetGoal(1) == 0) {{ g{i - 1}(); }} }}'
                                    for i in range(1, 80)]
        program = Program(' '.join(deep))
        self.assertEqual(program.run('g20', {}), {})
        with self.assertRaises(ValueError):
            program.run('g79', {})  # blocks plus calls exceed the depth limit
        self.assertGreater(MAX_STEPS, 600)


if __name__ == '__main__':
    unittest.main()
