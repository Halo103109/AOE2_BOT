"""Offline unit tests for tools.learned_tree (Python stdlib only)."""
from __future__ import annotations

import ast
import copy
from fractions import Fraction
import inspect
import itertools
import random
import re
import unittest
from unittest.mock import patch

from tools import learned_tree
from tools.learned_tree import (
    CODE_MAX,
    CODE_MIN,
    GOAL_MAX,
    GOAL_MIN,
    MAX_LINE_LENGTH,
    MAX_RULES,
    MAX_RULE_ELEMENTS,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    compile_table,
)
from tools.native_per_scan import inspect_per
from training.apprentice import compact, tree

_TOKEN = re.compile(r'\s+|([()])|([^\s()]+)')
_INT_RE = re.compile(r'-?[0-9]+')


def _parse_strict_per(text: str, *, expected_output: int) -> list[tuple[list[tuple[str, ...]], list[tuple[str, ...]]]]:
    """Parse and strictly validate that text uses ONLY the allowed PER subset."""
    if not isinstance(text, str) or not text:
        raise AssertionError('PER text must be a non-empty str')
    if not text.isascii():
        raise AssertionError('PER text must be pure ASCII')
    if '\x00' in text or ';' in text or '"' in text or '#' in text:
        raise AssertionError('PER text must not contain NUL, comments, strings, or directives')
    if not text.endswith('\n'):
        raise AssertionError('PER text must end with newline')
    for line in text.splitlines():
        if len(line) > MAX_LINE_LENGTH:
            raise AssertionError(f'line exceeds {MAX_LINE_LENGTH} chars: {line!r}')
        if line != line.rstrip(' \t'):
            raise AssertionError(f'trailing whitespace on line: {line!r}')

    stack: list[list] = [[]]
    pos = 0
    for match in _TOKEN.finditer(text):
        if match.start() != pos:
            raise AssertionError(f'unparsed text at {pos}')
        pos = match.end()
        paren, atom = match.group(1), match.group(2)
        if paren == '(':
            stack.append([])
        elif paren == ')':
            if len(stack) < 2 or not stack[-1]:
                raise AssertionError('unbalanced parenthesis or empty form')
            node = tuple(stack.pop())
            stack[-1].append(node)
        elif atom is not None:
            stack[-1].append(atom)
    if pos != len(text) or len(stack) != 1 or not stack[0]:
        raise AssertionError('incomplete PER text')

    rules: list[tuple[list[tuple[str, ...]], list[tuple[str, ...]]]] = []
    for form in stack[0]:
        if not isinstance(form, tuple) or not form or form[0] != 'defrule':
            raise AssertionError(f'unexpected top-level form: {form!r}')
        if form.count('=>') != 1:
            raise AssertionError(f'defrule must have exactly one =>: {form!r}')
        sep = form.index('=>')
        facts = list(form[1:sep])
        actions = list(form[sep + 1:])
        if not facts or not actions:
            raise AssertionError(f'defrule missing facts or actions: {form!r}')
        if len(facts) + len(actions) > MAX_RULE_ELEMENTS:
            raise AssertionError(f'defrule exceeds {MAX_RULE_ELEMENTS} elements')

        for clause in facts:
            if not isinstance(clause, tuple) or not clause:
                raise AssertionError(f'bad fact clause: {clause!r}')
            head = clause[0]
            if head == 'goal':
                if len(clause) != 3 or not all(isinstance(a, str) and _INT_RE.fullmatch(a) for a in clause[1:]):
                    raise AssertionError(f'bad goal clause: {clause!r}')
                gid, val = int(clause[1]), int(clause[2])
                if not (GOAL_MIN <= gid <= GOAL_MAX) or val not in (0, 1):
                    raise AssertionError(f'unexpected goal args: {clause!r}')
            elif head == 'up-compare-goal':
                if len(clause) != 4 or clause[2] not in ('c:<=', 'c:>'):
                    raise AssertionError(f'bad up-compare-goal clause: {clause!r}')
                if not (_INT_RE.fullmatch(clause[1]) and _INT_RE.fullmatch(clause[3])):
                    raise AssertionError(f'non-int up-compare-goal args: {clause!r}')
                gid, thr = int(clause[1]), int(clause[3])
                if not (GOAL_MIN <= gid <= GOAL_MAX) or not (THRESHOLD_MIN <= thr <= THRESHOLD_MAX):
                    raise AssertionError(f'out-of-range up-compare-goal args: {clause!r}')
            else:
                raise AssertionError(f'disallowed fact head: {head!r}')

        for clause in actions:
            if not isinstance(clause, tuple) or len(clause) != 3 or clause[0] != 'set-goal':
                raise AssertionError(f'disallowed action clause: {clause!r}')
            if not all(isinstance(a, str) and _INT_RE.fullmatch(a) for a in clause[1:]):
                raise AssertionError(f'non-int set-goal args: {clause!r}')
            gid, code = int(clause[1]), int(clause[2])
            if gid != expected_output:
                raise AssertionError(f'set-goal writes {gid}, expected only output {expected_output}')
            if not (CODE_MIN <= code <= CODE_MAX):
                raise AssertionError(f'action code out of range: {code}')

        rules.append((facts, actions))
    return rules


def _run_per(
    rules: list[tuple[list[tuple[str, ...]], list[tuple[str, ...]]]],
    initial_goals: dict[int, int],
) -> tuple[dict[int, int], int]:
    """Execute parsed PER rules sequentially in one scan; return (goals, fired_count)."""
    goals = dict(initial_goals)
    fired = 0
    for facts, actions in rules:
        ok = True
        for clause in facts:
            head = clause[0]
            if head == 'goal':
                if goals.get(int(clause[1]), 0) != int(clause[2]):
                    ok = False
                    break
            elif head == 'up-compare-goal':
                lhs = goals.get(int(clause[1]), 0)
                rhs = int(clause[3])
                if clause[2] == 'c:<=':
                    if not (lhs <= rhs):
                        ok = False
                        break
                elif clause[2] == 'c:>':
                    if not (lhs > rhs):
                        ok = False
                        break
                else:
                    raise AssertionError(f'unexpected op: {clause[2]}')
            else:
                raise AssertionError(f'unexpected fact: {head}')
        if ok:
            fired += 1
            for clause in actions:
                goals[int(clause[1])] = int(clause[2])
    return goals, fired


def _hand_table(
    nodes,
    *,
    features=('a', 'b'),
    topic='hand',
    max_depth=6,
    max_nodes=compact.DEFAULT_MAX_NODES,
) -> dict:
    total = sum(
        Fraction(w)
        for n in nodes if 'support' in n
        for _, w in n['support']
    )
    assert total.denominator == 1 and total >= 1
    model = {
        'kind': tree.KIND,
        'version': tree.VERSION,
        'topic': topic,
        'features': sorted(features),
        'max_depth': max_depth,
        'min_leaf': 1,
        'groups': int(total),
        'nodes': nodes,
    }
    tree.check(model)
    return compact.compile_tree(model, max_nodes=max_nodes)


def _chain_compact_table(depth: int, *, threshold_base: int = 0) -> dict:
    """Build a valid right-leaning compact table of exact depth (2*depth + 1 nodes)."""
    nodes = []
    for k in range(depth):
        nodes.append([compact.BRANCH, 0, threshold_base + k, len(nodes) + 1, len(nodes) + 2])
        nodes.append([compact.LEAF, 0])
    nodes.append([compact.LEAF, 1])
    table = {
        'kind': compact.KIND,
        'version': compact.VERSION,
        'topic': f'chain_{depth}',
        'scope': compact.SCOPE,
        'features': ['v'],
        'actions': ['a', 'b'],
        'max_nodes': len(nodes),
        'nodes': nodes,
        'stats': {
            'nodes': len(nodes),
            'branches': depth,
            'leaves': depth + 1,
            'depth': depth,
            'features': 1,
            'used_features': 1 if depth > 0 else 0,
            'actions': 2,
            'priority_entries': depth + 1,
            'max_leaf_candidates': 1,
        },
    }
    return table


def _full_depth10_table(leaf_candidates: list[list[int]], n_actions: int) -> dict:
    """Build a valid complete binary depth-10 compact table (2047 nodes, 1024 leaves)."""
    assert len(leaf_candidates) == 1024
    nodes: list[list[int]] = []
    leaf_iter = iter(leaf_candidates)

    def build(level: int, lo: int) -> None:
        at = len(nodes)
        nodes.append([])
        if level == 10:
            nodes[at] = [compact.LEAF, *next(leaf_iter)]
            return
        nodes[at] = [compact.BRANCH, 0, lo, at + 1, 0]
        build(level + 1, lo * 2)
        nodes[at][4] = len(nodes)
        build(level + 1, lo * 2 + 1)

    build(0, 0)
    priority_entries = sum(len(c) for c in leaf_candidates)
    table = {
        'kind': compact.KIND,
        'version': compact.VERSION,
        'topic': 'dense10',
        'scope': compact.SCOPE,
        'features': ['v'],
        'actions': [f'a{i:02d}' for i in range(n_actions)],
        'max_nodes': len(nodes),
        'nodes': nodes,
        'stats': {
            'nodes': len(nodes),
            'branches': 1023,
            'leaves': 1024,
            'depth': 10,
            'features': 1,
            'used_features': 1,
            'actions': n_actions,
            'priority_entries': priority_entries,
            'max_leaf_candidates': max(len(c) for c in leaf_candidates),
        },
    }
    return compact.check(table)


def _eval_case(
    rules,
    *,
    features_map: dict[str, int],
    legal_map: dict[str, int],
    gate: int,
    output: int,
    x: dict[str, int],
    legal_vals: dict[str, int],
    gate_val: int = 1,
    output_val: int = 0,
    extra_goals: dict[int, int] | None = None,
) -> tuple[int, dict[int, int], int]:
    state = {gate: gate_val, output: output_val}
    for name, gid in features_map.items():
        state[gid] = x[name]
    for name, gid in legal_map.items():
        state[gid] = legal_vals.get(name, 0)
    if extra_goals:
        state.update(extra_goals)
    after, fired = _run_per(rules, state)
    # Verify zero side effects on every goal except output.
    for gid, before_val in state.items():
        if gid != output:
            assert after[gid] == before_val, f'unexpected mutation of goal {gid}'
    assert set(after.keys()) == set(state.keys())
    return after[output], after, fired


class StructureAndPurityTests(unittest.TestCase):
    def test_signature_exact_emission_and_native_per_scan(self):
        sig = inspect.signature(compile_table)
        self.assertEqual(list(sig.parameters.keys()),
                         ['table', 'features', 'legal', 'codes', 'gate', 'output'])
        self.assertEqual(sig.parameters['table'].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for kw in ('features', 'legal', 'codes', 'gate', 'output'):
            self.assertEqual(sig.parameters[kw].kind, inspect.Parameter.KEYWORD_ONLY)

        table = _hand_table([
            {'feature': 'gold', 'threshold': 4, 'left': 1, 'right': 2},
            {'support': [['raid', '3/4'], ['hold', '1/4']]},
            {'support': [['wall', '1']]},
        ], features=('gold', 'wood'), max_depth=1)
        features_map = {'gold': 102, 'wood': 103}
        legal_map = {'hold': 201, 'raid': 202, 'wall': 203}
        codes = {'hold': 1, 'raid': 2, 'wall': 3}

        expected = (
            '(defrule\n'
            '    (goal 100 1)\n'
            '    (goal 101 0)\n'
            '    (up-compare-goal 102 c:<= 4)\n'
            '    (goal 202 1)\n'
            '    =>\n'
            '    (set-goal 101 2)\n'
            ')\n'
            '(defrule\n'
            '    (goal 100 1)\n'
            '    (goal 101 0)\n'
            '    (up-compare-goal 102 c:<= 4)\n'
            '    (goal 201 1)\n'
            '    =>\n'
            '    (set-goal 101 1)\n'
            ')\n'
            '(defrule\n'
            '    (goal 100 1)\n'
            '    (goal 101 0)\n'
            '    (up-compare-goal 102 c:> 4)\n'
            '    (goal 203 1)\n'
            '    =>\n'
            '    (set-goal 101 3)\n'
            ')\n'
        )
        per = compile_table(
            table, features=features_map, legal=legal_map, codes=codes, gate=100, output=101,
        )
        self.assertEqual(per, expected)
        self.assertEqual(
            per,
            compile_table(
                table, features=features_map, legal=legal_map, codes=codes, gate=100, output=101,
            ),
        )
        rules = _parse_strict_per(per, expected_output=101)
        self.assertEqual(len(rules), 3)

        scan = inspect_per(per.encode('ascii'))
        self.assertEqual(scan['rules'], 3)
        self.assertEqual(scan['loads'], 0)
        self.assertEqual(scan['xs'], 0)
        self.assertEqual(scan['direct'], 0)

    def test_single_leaf_tree_needs_no_true_clause(self):
        table = _hand_table(
            [{'support': [['raid', '2/3'], ['hold', '1/3']]}],
            features=('gold', 'wood'),
            max_depth=0,
        )
        per = compile_table(
            table,
            features={'gold': 10, 'wood': 11},
            legal={'hold': 20, 'raid': 21},
            codes={'hold': 5, 'raid': 9},
            gate=1,
            output=15849,
        )
        self.assertNotIn('(true)', per)
        rules = _parse_strict_per(per, expected_output=15849)
        self.assertEqual(len(rules), 2)
        out, _, fired = _eval_case(
            rules,
            features_map={'gold': 10, 'wood': 11},
            legal_map={'hold': 20, 'raid': 21},
            gate=1,
            output=15849,
            x={'gold': 0, 'wood': 0},
            legal_vals={'hold': 1, 'raid': 1},
        )
        self.assertEqual((out, fired), (9, 1))
        out2, _, fired2 = _eval_case(
            rules,
            features_map={'gold': 10, 'wood': 11},
            legal_map={'hold': 20, 'raid': 21},
            gate=1,
            output=15849,
            x={'gold': 0, 'wood': 0},
            legal_vals={'hold': 1, 'raid': 0},
        )
        self.assertEqual((out2, fired2), (5, 1))

    def test_pure_no_io_no_mutation_and_non_ascii_names_stay_ascii(self):
        table = _hand_table([
            {'feature': '血量\n(up-jump-direct c: 0)', 'threshold': 50, 'left': 1, 'right': 2},
            {'support': [['撤退;comment', '1']]},
            {'support': [['进攻"(disable-self)"', '1']]},
        ], features=('血量\n(up-jump-direct c: 0)',), topic='骑兵\n#load-if-defined X', max_depth=1)
        fmap = {'血量\n(up-jump-direct c: 0)': 500}
        lmap = {'撤退;comment': 501, '进攻"(disable-self)"': 502}
        cmap = {'撤退;comment': 1, '进攻"(disable-self)"': 32767}

        snap_table = copy.deepcopy(table)
        snap_f, snap_l, snap_c = dict(fmap), dict(lmap), dict(cmap)

        with patch('builtins.open', side_effect=AssertionError('unexpected IO')):
            with patch.object(compact, 'check', wraps=compact.check) as spy:
                per = compile_table(
                    table, features=fmap, legal=lmap, codes=cmap, gate=1, output=2,
                )
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(table, snap_table)
        self.assertEqual((fmap, lmap, cmap), (snap_f, snap_l, snap_c))
        self.assertTrue(per.isascii())
        self.assertNotIn('up-jump', per)
        self.assertNotIn('disable-self', per)
        self.assertNotIn('#load-if', per)
        rules = _parse_strict_per(per, expected_output=2)
        self.assertEqual(len(rules), 2)

    def test_module_uses_stdlib_and_no_dynamic_execution(self):
        mod = ast.parse(inspect.getsource(learned_tree))
        forbidden_calls = {'eval', 'exec', 'compile', '__import__', 'open'}
        forbidden_imports = {'os', 'sys', 'subprocess', 'pickle', 'importlib', 'ctypes', 'socket', 'urllib', 'numpy'}
        for node in ast.walk(mod):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, forbidden_calls)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split('.')[0], forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split('.')[0], forbidden_imports)


class SemanticsMaskAndFallbackTests(unittest.TestCase):
    def setUp(self):
        self.table = _hand_table([
            {'feature': 'k', 'threshold': 0, 'left': 1, 'right': 2},
            {'support': [['raid', '4'], ['wall', '2'], ['camp', '1'], ['hold', '1']]},
            {'support': [['camp', '2']]},
        ], features=('k',), max_depth=1)
        self.features = {'k': 300}
        self.legal = {'camp': 301, 'hold': 302, 'raid': 303, 'wall': 304}
        self.codes = {'camp': 10, 'hold': 20, 'raid': 30, 'wall': 40}
        self.gate = 305
        self.output = 306
        per = compile_table(
            self.table,
            features=self.features,
            legal=self.legal,
            codes=self.codes,
            gate=self.gate,
            output=self.output,
        )
        self.rules = _parse_strict_per(per, expected_output=self.output)

    def test_all_legal_mask_subsets_priority_and_fallback_to_base(self):
        actions = ['camp', 'hold', 'raid', 'wall']
        left_priority = ['raid', 'wall', 'camp', 'hold']
        right_priority = ['camp']

        for bits in itertools.product((0, 1), repeat=4):
            mask = dict(zip(actions, bits))
            # Left leaf (k <= 0)
            out_l, _, fired_l = _eval_case(
                self.rules,
                features_map=self.features,
                legal_map=self.legal,
                gate=self.gate,
                output=self.output,
                x={'k': 0},
                legal_vals=mask,
            )
            expected_l = next((self.codes[a] for a in left_priority if mask[a] == 1), 0)
            self.assertEqual(out_l, expected_l)
            self.assertEqual(fired_l, 1 if expected_l else 0)

            # Right leaf (k > 0): only 'camp' is a candidate; if camp=0, MUST fall back to 0
            # even when raid/wall/hold are legal!
            out_r, _, fired_r = _eval_case(
                self.rules,
                features_map=self.features,
                legal_map=self.legal,
                gate=self.gate,
                output=self.output,
                x={'k': 1},
                legal_vals=mask,
            )
            expected_r = next((self.codes[a] for a in right_priority if mask[a] == 1), 0)
            self.assertEqual(out_r, expected_r)
            self.assertEqual(fired_r, 1 if expected_r else 0)

    def test_non_one_legal_values_are_not_treated_as_legal(self):
        for bad_flag in (0, -1, 2, 100):
            out, _, fired = _eval_case(
                self.rules,
                features_map=self.features,
                legal_map=self.legal,
                gate=self.gate,
                output=self.output,
                x={'k': 0},
                legal_vals={'raid': bad_flag, 'wall': 1, 'camp': 1, 'hold': 1},
            )
            self.assertEqual((out, fired), (self.codes['wall'], 1))

        out_none, _, fired_none = _eval_case(
            self.rules,
            features_map=self.features,
            legal_map=self.legal,
            gate=self.gate,
            output=self.output,
            x={'k': 0},
            legal_vals={'raid': 2, 'wall': -1, 'camp': 0, 'hold': 99},
        )
        self.assertEqual((out_none, fired_none), (0, 0))

    def test_gate_and_prepopulated_output_are_never_cleared_or_overwritten(self):
        all_legal = {'camp': 1, 'hold': 1, 'raid': 1, 'wall': 1}
        # Gate != 1 -> no rules fire, output untouched (whether 0 or non-zero).
        for gate_val in (0, -1, 2, 99):
            for init_out in (0, 77):
                out, _, fired = _eval_case(
                    self.rules,
                    features_map=self.features,
                    legal_map=self.legal,
                    gate=self.gate,
                    output=self.output,
                    x={'k': 0},
                    legal_vals=all_legal,
                    gate_val=gate_val,
                    output_val=init_out,
                    extra_goals={999: 12345},
                )
                self.assertEqual((out, fired), (init_out, 0))

        # Gate == 1, caller forgot to reset output (output != 0) -> no rule fires, never cleared.
        for init_out in (1, 10, 32767, -1):
            out, _, fired = _eval_case(
                self.rules,
                features_map=self.features,
                legal_map=self.legal,
                gate=self.gate,
                output=self.output,
                x={'k': 0},
                legal_vals=all_legal,
                gate_val=1,
                output_val=init_out,
            )
            self.assertEqual((out, fired), (init_out, 0))


class ThresholdBoundaryAndEquivalenceTests(unittest.TestCase):
    def test_exact_thresholds_including_int32_extremes_and_local_view_sentinels(self):
        table = _hand_table([
            {'feature': 'v', 'threshold': 0, 'left': 1, 'right': 4},
            {'feature': 'v', 'threshold': THRESHOLD_MIN, 'left': 2, 'right': 3},
            {'support': [['min_edge', '1']]},
            {'support': [['neg_mid', '1']]},
            {'feature': 'v', 'threshold': 99_999, 'left': 5, 'right': 6},
            {'support': [['pos_mid', '1']]},
            {'feature': 'v', 'threshold': THRESHOLD_MAX, 'left': 7, 'right': 8},
            {'support': [['max_edge', '1']]},
            {'support': [['unreachable_gt_max', '1']]},
        ], features=('v',), max_depth=3)
        actions = table['actions']
        features_map = {'v': 1}
        legal_map = {a: 2 + i for i, a in enumerate(actions)}
        # Intentionally overlap code values with goal IDs to verify codes are not treated as goals.
        codes = {a: 1 + i for i, a in enumerate(actions)}
        per = compile_table(
            table, features=features_map, legal=legal_map, codes=codes, gate=15848, output=15849,
        )
        rules = _parse_strict_per(per, expected_output=15849)
        all_legal = {a: 1 for a in actions}
        probes = [
            (THRESHOLD_MIN, 'min_edge'),
            (THRESHOLD_MIN + 1, 'neg_mid'),
            (-99_998, 'neg_mid'),
            (-1, 'neg_mid'),
            (0, 'neg_mid'),
            (1, 'pos_mid'),
            (32767, 'pos_mid'),
            (32768, 'pos_mid'),
            (99_998, 'pos_mid'),
            (99_999, 'pos_mid'),
            (100_000, 'max_edge'),
            (THRESHOLD_MAX - 1, 'max_edge'),
            (THRESHOLD_MAX, 'max_edge'),
        ]
        for val, expected_action in probes:
            with self.subTest(v=val):
                out, _, fired = _eval_case(
                    rules,
                    features_map=features_map,
                    legal_map=legal_map,
                    gate=15848,
                    output=15849,
                    x={'v': val},
                    legal_vals=all_legal,
                )
                self.assertEqual((out, fired), (codes[expected_action], 1))
                self.assertEqual(compact.predict(table, {'v': val}, actions), expected_action)

    def test_repeated_same_feature_splits_emit_full_path_conditions(self):
        # Root: v <= 10; left: v <= 5; right: v <= 20
        table = _hand_table([
            {'feature': 'v', 'threshold': 10, 'left': 1, 'right': 4},
            {'feature': 'v', 'threshold': 5, 'left': 2, 'right': 3},
            {'support': [['low', '1']]},
            {'support': [['mid_low', '1']]},
            {'feature': 'v', 'threshold': 20, 'left': 5, 'right': 6},
            {'support': [['mid_high', '1']]},
            {'support': [['high', '1']]},
        ], features=('v',), max_depth=2)
        actions = table['actions']
        fmap = {'v': 50}
        lmap = {a: 60 + i for i, a in enumerate(actions)}
        cmap = {a: 100 + i for i, a in enumerate(actions)}
        per = compile_table(table, features=fmap, legal=lmap, codes=cmap, gate=40, output=41)
        rules = _parse_strict_per(per, expected_output=41)
        # Every rule has gate + output + 2 path conditions + legal = 5 facts
        for facts, _ in rules:
            self.assertEqual(len(facts), 5)
        all_legal = {a: 1 for a in actions}
        for val, expected in ((4, 'low'), (5, 'low'), (6, 'mid_low'), (10, 'mid_low'),
                              (11, 'mid_high'), (20, 'mid_high'), (21, 'high')):
            out, _, fired = _eval_case(
                rules, features_map=fmap, legal_map=lmap, gate=40, output=41,
                x={'v': val}, legal_vals=all_legal,
            )
            self.assertEqual((out, fired), (cmap[expected], 1))

    def test_synthetic_fitted_trees_match_compact_predict_or_fallback_zero(self):
        actions_pool = ['none', 'immediate', 'delayed', 'retreat', 'engage']
        for seed in range(10):
            rng = random.Random(seed + 700)
            rows = []
            for g in range(20):
                for _ in range(rng.randint(1, 5)):
                    x = {
                        'dist_ct': rng.choice([-500, 0, 100, 800, 99_999]),
                        'margin': rng.randint(-200, 300),
                        'count': rng.randint(0, 12),
                        'unused_flag': 1,
                    }
                    legal = rng.sample(actions_pool, rng.randint(1, len(actions_pool)))
                    pref = actions_pool[(x['count'] + (x['dist_ct'] > 500) + (x['margin'] > 0)) % len(actions_pool)]
                    label = pref if pref in legal else legal[0]
                    rows.append({
                        'topic': f'topic_{seed}', 'group': f'g{g}',
                        'x': x, 'legal': legal, 'label': label,
                    })
            for depth in (0, 2, 5):
                model = tree.fit(rows, max_depth=depth, min_leaf=2)
                table = compact.compile_tree(model)
                fmap = {name: 100 + i for i, name in enumerate(table['features'])}
                lmap = {name: 200 + i for i, name in enumerate(table['actions'])}
                cmap = {name: 10 + i for i, name in enumerate(table['actions'])}
                per = compile_table(table, features=fmap, legal=lmap, codes=cmap, gate=50, output=51)
                rules = _parse_strict_per(per, expected_output=51)
                self.assertEqual(len(rules), table['stats']['priority_entries'])

                # Probe both training rows and random points with partial & empty legal masks.
                nodes = table['nodes']
                feats = table['features']
                acts = table['actions']
                for _ in range(25):
                    x = {
                        'dist_ct': rng.choice([-600, -500, -499, 0, 99, 100, 101, 800, 99_998, 99_999]),
                        'margin': rng.randint(-250, 350),
                        'count': rng.randint(-1, 14),
                        'unused_flag': rng.randint(-2, 2),
                    }
                    # Walk table to see which candidates exist at the matched leaf.
                    idx = 0
                    while nodes[idx][0] == compact.BRANCH:
                        _, fid, thr, left, right = nodes[idx]
                        idx = left if x[feats[fid]] <= thr else right
                    leaf_actions = [acts[aid] for aid in nodes[idx][1:]]

                    mask_subset = rng.sample(acts, rng.randint(0, len(acts)))
                    mask_vals = {a: int(a in mask_subset) for a in acts}
                    out, _, fired = _eval_case(
                        rules, features_map=fmap, legal_map=lmap, gate=50, output=51,
                        x=x, legal_vals=mask_vals,
                    )
                    allowed = set(mask_subset)
                    hit = next((a for a in leaf_actions if a in allowed), None)
                    if hit is not None:
                        self.assertEqual((out, fired), (cmap[hit], 1))
                        self.assertEqual(compact.predict(table, x, mask_subset), hit)
                    else:
                        self.assertEqual((out, fired), (0, 0))

    def test_five_independent_trees_compose_without_cross_talk(self):
        topics = (
            ('E03', ['workers', 'patch_amount', 'haul_min_tenths', 'bank_margin'],
             ['none', 'immediate', 'delayed']),
            ('E04', ['workers', 'patch_amount', 'haul_min_tenths', 'stone'],
             ['none', 'immediate', 'delayed']),
            ('cavalry', ['self_hp', 'enemy_spear_dist_ct', 'enemy_eco_dist_ct', 'defense_fire_margin_ct'],
             ['engage', 'raid_eco', 'retreat', 'hold']),
            ('siege', ['self_hp', 'enemy_prod_bldg_dist_ct', 'ally_support_near', 'enemy_threat_near'],
             ['push_prod', 'wait_escort', 'retreat', 'hold']),
            ('naval', ['self_hp', 'enemy_warship_dist_ct', 'defense_fire_margin_ct', 'ally_same_medium_near'],
             ['fight', 'regroup', 'retreat', 'hold']),
        )
        next_goal = 1000
        compiled_chunks = []
        meta = []
        for idx, (topic, feats, acts) in enumerate(topics):
            rng = random.Random(900 + idx)
            rows = []
            for g in range(16):
                for _ in range(3):
                    x = {f: rng.choice([-500, 0, 50, 400, 99_999]) for f in feats}
                    pick = acts[(sum(v > 100 for v in x.values()) + g) % len(acts)]
                    rows.append({'topic': topic, 'group': f'g{g}', 'x': x, 'legal': list(acts), 'label': pick})
            table = compact.compile_tree(tree.fit(rows, max_depth=3, min_leaf=2))
            gate = next_goal
            output = next_goal + 1
            next_goal += 2
            fmap = {f: next_goal + i for i, f in enumerate(table['features'])}
            next_goal += len(fmap)
            lmap = {a: next_goal + i for i, a in enumerate(table['actions'])}
            next_goal += len(lmap)
            cmap = {a: 1 + i for i, a in enumerate(table['actions'])}
            chunk = compile_table(table, features=fmap, legal=lmap, codes=cmap, gate=gate, output=output)
            _parse_strict_per(chunk, expected_output=output)
            compiled_chunks.append(chunk)
            meta.append((table, fmap, lmap, cmap, gate, output))

        combined = ''.join(compiled_chunks)
        self.assertTrue(combined.isascii())
        scan = inspect_per(combined.encode('ascii'))
        self.assertEqual(scan['rules'], sum(m[0]['stats']['priority_entries'] for m in meta))
        self.assertEqual((scan['loads'], scan['xs'], scan['direct']), (0, 0, 0))

        # Parse all combined rules and run with only topic 2 active, then all 5 active.
        all_rules = []
        for chunk, (_, _, _, _, _, out_gid) in zip(compiled_chunks, meta):
            all_rules.extend(_parse_strict_per(chunk, expected_output=out_gid))

        base_state: dict[int, int] = {}
        expected_outputs: dict[int, int] = {}
        for idx, (table, fmap, lmap, cmap, gate, output) in enumerate(meta):
            x = {f: (idx * 100 if i % 2 == 0 else 99_999) for i, f in enumerate(table['features'])}
            base_state[gate] = 1 if idx == 2 else 0
            base_state[output] = 0
            for f, gid in fmap.items():
                base_state[gid] = x[f]
            for a, gid in lmap.items():
                base_state[gid] = 1
            expected_outputs[output] = cmap[compact.predict(table, x, table['actions'])]

        after_one, fired_one = _run_per(all_rules, base_state)
        self.assertEqual(fired_one, 1)
        for idx, (_, _, _, _, _, output) in enumerate(meta):
            self.assertEqual(after_one[output], expected_outputs[output] if idx == 2 else 0)

        all_on = dict(base_state)
        for _, _, _, _, gate, _ in meta:
            all_on[gate] = 1
        after_all, fired_all = _run_per(all_rules, all_on)
        self.assertEqual(fired_all, 5)
        for _, _, _, _, _, output in meta:
            self.assertEqual(after_all[output], expected_outputs[output])


class ValidationConflictAndLimitTests(unittest.TestCase):
    def setUp(self):
        self.table = _hand_table([
            {'feature': 'a', 'threshold': 10, 'left': 1, 'right': 2},
            {'support': [['x', '1']]},
            {'support': [['y', '1']]},
        ], features=('a', 'b'), max_depth=1)
        self.base_kw = dict(
            features={'a': 10, 'b': 11},
            legal={'x': 20, 'y': 21},
            codes={'x': 1, 'y': 2},
            gate=30,
            output=31,
        )

    def test_rejects_malformed_table(self):
        broken = copy.deepcopy(self.table)
        broken['nodes'][0][4] = 1  # DAG / non-preorder
        with self.assertRaises(ValueError):
            compile_table(broken, **self.base_kw)
        for bad_table in (None, [], {}, 'table', 42):
            with self.assertRaises(ValueError):
                compile_table(bad_table, **self.base_kw)

    def test_exact_feature_and_action_coverage(self):
        bad_variants = [
            dict(features={'a': 10}),  # missing unused feature 'b'
            dict(features={'a': 10, 'b': 11, 'c': 12}),  # extra feature
            dict(features={'a': 10, 'c': 11}),  # wrong feature name
            dict(features={'a': 10, 'b': 11, 99: 12}),  # non-str extra key
            dict(features=[('a', 10), ('b', 11)]),  # non-dict
            dict(legal={'x': 20}),  # missing action
            dict(legal={'x': 20, 'y': 21, 'z': 22}),  # extra action
            dict(legal={'x': 20, 'z': 21}),  # wrong action name
            dict(legal=[('x', 20), ('y', 21)]),  # non-dict
            dict(codes={'x': 1}),  # missing action
            dict(codes={'x': 1, 'y': 2, 'z': 3}),  # extra action
            dict(codes={'x': 1, 'z': 2}),  # wrong action name
            dict(codes=[('x', 1), ('y', 2)]),  # non-dict
        ]
        for override in bad_variants:
            kw = {**self.base_kw, **override}
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    compile_table(self.table, **kw)

    def test_goal_range_and_code_range_and_types(self):
        # Valid exact boundary values: goals 1 and 15849, codes 1 and 32767.
        per = compile_table(
            self.table,
            features={'a': GOAL_MIN, 'b': GOAL_MAX},
            legal={'x': 2, 'y': GOAL_MAX - 1},
            codes={'x': CODE_MIN, 'y': CODE_MAX},
            gate=3,
            output=4,
        )
        _parse_strict_per(per, expected_output=4)

        bad_goals = (0, -1, GOAL_MAX + 1, 16000, True, False, 1.0, '10', None)
        for bad in bad_goals:
            for override in (
                dict(gate=bad),
                dict(output=bad),
                dict(features={'a': bad, 'b': 11}),
                dict(features={'a': 10, 'b': bad}),
                dict(legal={'x': bad, 'y': 21}),
            ):
                kw = {**self.base_kw, **override}
                with self.subTest(bad_goal=override):
                    with self.assertRaises(ValueError):
                        compile_table(self.table, **kw)

        bad_codes = (0, -1, -32768, CODE_MAX + 1, 65535, True, False, 1.0, '1', None)
        for bad in bad_codes:
            kw = {**self.base_kw, 'codes': {'x': bad, 'y': 2}}
            with self.subTest(bad_code=bad):
                with self.assertRaises(ValueError):
                    compile_table(self.table, **kw)

    def test_goal_and_action_code_conflicts(self):
        conflicts = [
            dict(gate=30, output=30),  # gate == output
            dict(gate=10),  # gate == features['a']
            dict(gate=11),  # gate == unused features['b']
            dict(gate=20),  # gate == legal['x']
            dict(output=10),  # output == features['a']
            dict(output=21),  # output == legal['y']
            dict(features={'a': 10, 'b': 10}),  # duplicate feature goals
            dict(legal={'x': 20, 'y': 20}),  # duplicate legal goals
            dict(features={'a': 20, 'b': 11}),  # feature == legal
            dict(features={'a': 10, 'b': 21}),  # unused feature == legal
            dict(codes={'x': 5, 'y': 5}),  # duplicate action codes
        ]
        for override in conflicts:
            kw = {**self.base_kw, **override}
            with self.subTest(conflict=override):
                with self.assertRaises(ValueError):
                    compile_table(self.table, **kw)

    def test_rejects_abnormal_thresholds(self):
        for bad_thr in (THRESHOLD_MIN - 1, THRESHOLD_MAX + 1, -10**18, 10**18):
            table = _hand_table([
                {'feature': 'a', 'threshold': bad_thr, 'left': 1, 'right': 2},
                {'support': [['x', '1']]},
                {'support': [['y', '1']]},
            ], features=('a', 'b'), max_depth=1)
            with self.subTest(threshold=bad_thr):
                with self.assertRaises(ValueError):
                    compile_table(table, **self.base_kw)

    def test_depth_cap_chain_and_rule_element_limit(self):
        # Depth 10 (compact.DEPTH_CAP) -> 14 elements per rule, compiles and evaluates cleanly.
        chain10 = compact.check(_chain_compact_table(compact.DEPTH_CAP))
        per10 = compile_table(
            chain10, features={'v': 10}, legal={'a': 11, 'b': 12},
            codes={'a': 1, 'b': 2}, gate=13, output=14,
        )
        rules10 = _parse_strict_per(per10, expected_output=14)
        self.assertEqual(len(rules10), 11)
        self.assertEqual(max(len(f) + len(a) for f, a in rules10), 14)
        for val in (-1, 0, 5, 9, 10, 11):
            out, _, fired = _eval_case(
                rules10, features_map={'v': 10}, legal_map={'a': 11, 'b': 12},
                gate=13, output=14, x={'v': val}, legal_vals={'a': 1, 'b': 1},
            )
            self.assertEqual((out, fired), (1 if val <= 9 else 2, 1))

        # Exact MAX_RULE_ELEMENTS boundary (32 elements = depth 28 ok, depth 29 rejected).
        with patch.object(compact, 'DEPTH_CAP', 30):
            chain28 = compact.check(_chain_compact_table(28))
            per28 = compile_table(
                chain28, features={'v': 10}, legal={'a': 11, 'b': 12},
                codes={'a': 1, 'b': 2}, gate=13, output=14,
            )
            rules28 = _parse_strict_per(per28, expected_output=14)
            self.assertEqual(max(len(f) + len(a) for f, a in rules28), MAX_RULE_ELEMENTS)

            chain29 = compact.check(_chain_compact_table(29))
            with self.assertRaises(ValueError):
                compile_table(
                    chain29, features={'v': 10}, legal={'a': 11, 'b': 12},
                    codes={'a': 1, 'b': 2}, gate=13, output=14,
                )

        # Also check lowered MAX_RULE_ELEMENTS directly without changing compact.DEPTH_CAP.
        chain2 = compact.check(_chain_compact_table(2))  # max rule has 6 elements
        with patch.object(learned_tree, 'MAX_RULE_ELEMENTS', 6):
            compile_table(
                chain2, features={'v': 10}, legal={'a': 11, 'b': 12},
                codes={'a': 1, 'b': 2}, gate=13, output=14,
            )
        with patch.object(learned_tree, 'MAX_RULE_ELEMENTS', 5):
            with self.assertRaises(ValueError):
                compile_table(
                    chain2, features={'v': 10}, legal={'a': 11, 'b': 12},
                    codes={'a': 1, 'b': 2}, gate=13, output=14,
                )

    def test_total_rule_count_limit_exact_boundary(self):
        # 784 * 10 + 240 * 9 = 10,000 rules -> accepted.
        cands_10k = [list(range(10))] * 784 + [list(range(9))] * 240
        table_10k = _full_depth10_table(cands_10k, 10)
        self.assertEqual(table_10k['stats']['priority_entries'], MAX_RULES)
        legal_10 = {a: 100 + i for i, a in enumerate(table_10k['actions'])}
        codes_10 = {a: 1 + i for i, a in enumerate(table_10k['actions'])}
        per_10k = compile_table(
            table_10k, features={'v': 50}, legal=legal_10, codes=codes_10, gate=51, output=52,
        )
        self.assertEqual(per_10k.count('(defrule\n'), MAX_RULES)

        # 785 * 10 + 239 * 9 = 10,001 rules -> rejected.
        cands_10k1 = [list(range(10))] * 785 + [list(range(9))] * 239
        table_10k1 = _full_depth10_table(cands_10k1, 10)
        self.assertEqual(table_10k1['stats']['priority_entries'], MAX_RULES + 1)
        with self.assertRaises(ValueError):
            compile_table(
                table_10k1, features={'v': 50}, legal=legal_10, codes=codes_10, gate=51, output=52,
            )

    def test_line_length_guard(self):
        with patch.object(learned_tree, 'MAX_LINE_LENGTH', 10):
            with self.assertRaises(ValueError):
                compile_table(self.table, **self.base_kw)


if __name__ == '__main__':
    unittest.main()
