import ast
import copy
import inspect
import json
import random
import unittest

from training.apprentice import compact, tree

LEGAL = ['hold', 'raid', 'wall']


def row(group, label, legal=LEGAL, topic='scout', **x):
    return {'topic': topic, 'group': group, 'x': x, 'legal': list(legal), 'label': label}


def threshold_rows(groups=8, per=3):
    """Label raid when gold <= 4, else wall; noise carries no signal."""
    rows = []
    for g in range(groups):
        for k in range(per):
            gold = g + k % 2
            rows.append(row(f'g{g}', 'raid' if gold <= 4 else 'wall',
                            gold=gold, noise=(g * 7 + k) % 3))
    return rows


def random_rows(seed, groups=24):
    rng = random.Random(seed)
    actions = ['a', 'b', 'c', 'd']
    rows = []
    for g in range(groups):
        bias = rng.randrange(4)
        for _ in range(rng.randint(1, 6)):
            x = {'p': rng.randint(-5, 5), 'q': rng.randint(-2, 12), 'r': rng.randint(0, 2)}
            legal = rng.sample(actions, rng.randint(1, 4))
            pick = actions[(bias + (x['q'] > 4) + x['r']) % 4]
            label = pick if pick in legal else legal[0]
            rows.append(row(f'G{g}', label, legal, **x))
    return rows


def hand_tree(nodes, *, features=('a', 'b'), topic='hand', max_depth=6, min_leaf=1, groups=1):
    """Construct a valid apprentice tree dict from hand-written preorder nodes."""
    model = {
        'kind': tree.KIND,
        'version': tree.VERSION,
        'topic': topic,
        'features': sorted(features),
        'max_depth': max_depth,
        'min_leaf': min_leaf,
        'groups': groups,
        'nodes': nodes,
    }
    return tree.check(model)


def balanced_tree(depth):
    """Build a valid complete binary tree of exact depth (2**(depth+1) - 1 nodes)."""
    nodes = []

    def build(level, lo):
        at = len(nodes)
        nodes.append(None)
        if level == depth:
            nodes[at] = {'support': [['a' if lo % 2 == 0 else 'b', '1']]}
            return
        nodes[at] = {'feature': 'v', 'threshold': lo, 'left': at + 1}
        build(level + 1, lo * 2)
        nodes[at]['right'] = len(nodes)
        build(level + 1, lo * 2 + 1)

    build(0, 0)
    return hand_tree(nodes, features=('v',), max_depth=depth, groups=2 ** depth)


def chain_tree(depth):
    """Build a valid right-leaning chain of exact depth (2*depth + 1 nodes)."""
    nodes = []
    for k in range(depth):
        nodes.append({'feature': 'v', 'threshold': k, 'left': len(nodes) + 1,
                      'right': len(nodes) + 2})
        nodes.append({'support': [['a', '1']]})
    nodes.append({'support': [['b', '1']]})
    return hand_tree(nodes, features=('v',), max_depth=depth, groups=depth + 1)


class CompileAndFormat(unittest.TestCase):
    def test_single_leaf_and_scale_report(self):
        model = hand_tree([{'support': [['raid', '3'], ['hold', '1']]}],
                          features=('gold', 'wood'), max_depth=0, groups=4)
        table = compact.compile_tree(model)
        self.assertIs(compact.check(table), table)
        self.assertEqual(table['kind'], compact.KIND)
        self.assertEqual(table['version'], compact.VERSION)
        self.assertEqual(table['topic'], 'hand')
        self.assertEqual(table['scope'], compact.SCOPE)
        self.assertEqual(table['features'], ['gold', 'wood'])
        self.assertEqual(table['actions'], ['hold', 'raid'])
        self.assertEqual(table['max_nodes'], 127)
        self.assertEqual(table['nodes'], [[compact.LEAF, 1, 0]])
        self.assertEqual(table['stats'], {
            'nodes': 1, 'branches': 0, 'leaves': 1, 'depth': 0,
            'features': 2, 'used_features': 0, 'actions': 2,
            'priority_entries': 2, 'max_leaf_candidates': 2,
        })

    def test_pure_integer_rows_and_json_round_trip(self):
        model = tree.fit(threshold_rows(), min_leaf=2)
        table = compact.compile_tree(model)
        self.assertEqual(table['features'], ['gold', 'noise'])
        self.assertEqual(table['actions'], ['raid', 'wall'])
        self.assertEqual(table['nodes'], [
            [compact.BRANCH, 0, 4, 1, 2],
            [compact.LEAF, 0],
            [compact.LEAF, 1],
        ])
        for entry in table['nodes']:
            self.assertIs(type(entry), list)
            self.assertTrue(all(type(v) is int for v in entry))
        self.assertEqual(table['stats'], {
            'nodes': 3, 'branches': 1, 'leaves': 2, 'depth': 1,
            'features': 2, 'used_features': 1, 'actions': 2,
            'priority_entries': 2, 'max_leaf_candidates': 1,
        })
        blob = json.dumps(table, allow_nan=False)
        for forbidden in ('support', 'groups', 'min_leaf', 'max_depth'):
            self.assertNotIn(f'"{forbidden}"', blob)
        restored = json.loads(blob)
        self.assertEqual(restored, table)
        self.assertIs(compact.check(restored), restored)
        for r in threshold_rows():
            self.assertEqual(compact.predict(restored, r['x'], LEGAL),
                             tree.predict(model, r['x'], LEGAL))

    def test_weight_and_training_metadata_elimination(self):
        nodes_a = [
            {'feature': 'a', 'threshold': 0, 'left': 1, 'right': 2},
            {'support': [['raid', '7'], ['wall', '2'], ['hold', '1']]},
            {'support': [['hold', '5'], ['raid', '1']]},
        ]
        nodes_b = [
            {'feature': 'a', 'threshold': 0, 'left': 1, 'right': 2},
            {'support': [['raid', '1/2'], ['wall', '1/3'], ['hold', '1/6']]},
            {'support': [['hold', '2/3'], ['raid', '1/3']]},
        ]
        model_a = hand_tree(nodes_a, features=('a', 'b'), max_depth=5, min_leaf=4, groups=16)
        model_b = hand_tree(nodes_b, features=('a', 'b'), max_depth=1, min_leaf=1, groups=2)
        self.assertEqual(compact.compile_tree(model_a), compact.compile_tree(model_b))

    def test_mutating_source_model_does_not_affect_table(self):
        model = tree.fit(threshold_rows(), min_leaf=2)
        table = compact.compile_tree(model)
        snapshot = copy.deepcopy(table)
        model['features'].append('extra')
        model['nodes'][0]['threshold'] = 999
        self.assertEqual(table, snapshot)
        self.assertIs(compact.check(table), table)

    def test_no_dynamic_code_execution_in_module(self):
        mod = ast.parse(inspect.getsource(compact))
        forbidden_calls = {'eval', 'exec', 'compile', '__import__', 'getattr', 'setattr', 'open'}
        forbidden_imports = {'os', 'subprocess', 'pickle', 'importlib', 'ctypes'}
        for node in ast.walk(mod):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, forbidden_calls)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split('.')[0], forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split('.')[0], forbidden_imports)


class ThresholdsAndEquivalence(unittest.TestCase):
    def test_branch_thresholds_including_negative_zero_and_large_ints(self):
        big = 10 ** 18
        model = hand_tree([
            {'feature': 'v', 'threshold': 0, 'left': 1, 'right': 4},
            {'feature': 'v', 'threshold': -big, 'left': 2, 'right': 3},
            {'support': [['low', '1']]},
            {'support': [['mid_neg', '1']]},
            {'feature': 'v', 'threshold': big, 'left': 5, 'right': 6},
            {'support': [['mid_pos', '1']]},
            {'support': [['high', '1']]},
        ], features=('v',), max_depth=2, groups=4)
        table = compact.compile_tree(model)
        legal = ['low', 'mid_neg', 'mid_pos', 'high']
        probes = [-big - 1, -big, -big + 1, -1, 0, 1, big - 1, big, big + 1]
        for val in probes:
            obs = {'v': val}
            self.assertEqual(compact.predict(table, obs, legal), tree.predict(model, obs, legal))
        self.assertEqual(compact.predict(table, {'v': -big}, legal), 'low')
        self.assertEqual(compact.predict(table, {'v': -big + 1}, legal), 'mid_neg')
        self.assertEqual(compact.predict(table, {'v': 0}, legal), 'mid_neg')
        self.assertEqual(compact.predict(table, {'v': 1}, legal), 'mid_pos')
        self.assertEqual(compact.predict(table, {'v': big}, legal), 'mid_pos')
        self.assertEqual(compact.predict(table, {'v': big + 1}, legal), 'high')

    def test_mirrored_features_keep_decisions(self):
        rows = threshold_rows(10, 2)
        mirror = [dict(r, x={k: -v for k, v in r['x'].items()}) for r in rows]
        ta = compact.compile_tree(tree.fit(rows, min_leaf=2))
        tb = compact.compile_tree(tree.fit(mirror, min_leaf=2))
        for r, m in zip(rows, mirror):
            self.assertEqual(compact.predict(ta, r['x'], LEGAL),
                             compact.predict(tb, m['x'], LEGAL))

    def test_dynamic_legal_priority_and_unseen_fallback(self):
        model = hand_tree([
            {'feature': 'k', 'threshold': 0, 'left': 1, 'right': 2},
            {'support': [['raid', '4'], ['wall', '2'], ['camp', '1'], ['hold', '1']]},
            {'support': [['camp', '2']]},
        ], features=('k',), max_depth=1, groups=10)
        table = compact.compile_tree(model)
        cases = [
            (0, ['hold', 'camp', 'wall', 'raid'], 'raid'),
            (0, ['hold', 'camp', 'wall'], 'wall'),
            (0, ['flee', 'scout', 'hold', 'camp'], 'camp'),
            (0, ['flee', 'hold'], 'hold'),
            (0, ['flee', 'scout'], 'flee'),
            (0, ['scout', 'flee'], 'scout'),
            (0, ['only_unseen'], 'only_unseen'),
            (1, ['raid', 'camp'], 'camp'),
            (1, ['raid', 'wall'], 'raid'),
            (1, ['wall', 'raid'], 'wall'),
        ]
        for k_val, legal, expected in cases:
            x = {'k': k_val}
            self.assertEqual(compact.predict(table, x, legal), expected)
            self.assertEqual(compact.predict(table, x, legal), tree.predict(model, x, legal))

    def test_random_small_trees_match_tree_predict_across_seeds(self):
        pool = ['a', 'b', 'c', 'd', 'unseen_x', 'unseen_y']
        for seed in range(25):
            rows = random_rows(seed)
            rng = random.Random(seed + 1000)
            for depth, min_leaf in ((0, 1), (2, 1), (4, 2), (5, 2)):
                model = tree.fit(rows, max_depth=depth, min_leaf=min_leaf)
                table = compact.compile_tree(model)
                rt = json.loads(json.dumps(table))
                self.assertIs(compact.check(rt), rt)
                stats = rt['stats']
                self.assertEqual(stats['nodes'], len(model['nodes']))
                self.assertEqual(stats['nodes'], stats['branches'] + stats['leaves'])
                self.assertEqual(stats['leaves'], stats['branches'] + 1)
                self.assertLessEqual(stats['depth'], depth)
                self.assertLessEqual(stats['used_features'], stats['features'])
                for r in rows:
                    self.assertEqual(compact.predict(rt, r['x'], r['legal']),
                                     tree.predict(model, r['x'], r['legal']))
                for _ in range(20):
                    x = {'p': rng.randint(-7, 7), 'q': rng.randint(-4, 15), 'r': rng.randint(-1, 4)}
                    legal = rng.sample(pool, rng.randint(1, len(pool)))
                    self.assertEqual(compact.predict(rt, x, legal),
                                     tree.predict(model, x, legal))
                unseen = ['unseen_y', 'unseen_x']
                self.assertEqual(compact.predict(rt, rows[0]['x'], unseen), 'unseen_y')
                self.assertEqual(compact.predict(rt, rows[0]['x'], unseen),
                                 tree.predict(model, rows[0]['x'], unseen))


class BudgetBoundaries(unittest.TestCase):
    def test_exact_node_budget_boundaries_including_default_127(self):
        one = balanced_tree(0)  # 1 node
        self.assertEqual(compact.compile_tree(one, max_nodes=1)['stats']['nodes'], 1)

        three = balanced_tree(1)  # 3 nodes
        self.assertEqual(compact.compile_tree(three, max_nodes=3)['stats']['nodes'], 3)
        with self.assertRaises(ValueError):
            compact.compile_tree(three, max_nodes=2)
        with self.assertRaises(ValueError):
            compact.compile_tree(three, max_nodes=1)

        seven = balanced_tree(2)  # 7 nodes
        self.assertEqual(compact.compile_tree(seven, max_nodes=7)['stats']['nodes'], 7)
        with self.assertRaises(ValueError):
            compact.compile_tree(seven, max_nodes=6)

        # Default max_nodes=127 accepts a complete depth-6 tree (127 nodes)
        at_limit = balanced_tree(6)
        self.assertEqual(len(at_limit['nodes']), 127)
        t127 = compact.compile_tree(at_limit)
        self.assertEqual(t127['stats']['nodes'], 127)
        self.assertEqual(t127['stats']['depth'], 6)
        self.assertEqual(t127['max_nodes'], 127)
        with self.assertRaises(ValueError):
            compact.compile_tree(at_limit, max_nodes=126)

        # 129-node tree exceeds default budget 127, succeeds at 129, fails at 128
        over = copy.deepcopy(at_limit)
        over['max_depth'] = 7
        over['groups'] = 65
        over['nodes'][-1] = {'feature': 'v', 'threshold': 999, 'left': 127, 'right': 128}
        over['nodes'].append({'support': [['a', '1']]})
        over['nodes'].append({'support': [['b', '1']]})
        tree.check(over)
        self.assertEqual(len(over['nodes']), 129)
        with self.assertRaises(ValueError):
            compact.compile_tree(over)
        with self.assertRaises(ValueError):
            compact.compile_tree(over, max_nodes=128)
        t129 = compact.compile_tree(over, max_nodes=129)
        self.assertEqual(t129['stats']['nodes'], 129)
        self.assertEqual(t129['stats']['depth'], 7)
        self.assertEqual(compact.predict(t129, {'v': 1000}, ['a', 'b']),
                         tree.predict(over, {'v': 1000}, ['a', 'b']))

    def test_rejects_invalid_budget_arguments(self):
        one = balanced_tree(0)
        for bad in (0, -1, -127, True, False, 1.0, 127.0, '127', None):
            with self.assertRaises(ValueError):
                compact.compile_tree(one, max_nodes=bad)


class ValidationAndIllegalGraphs(unittest.TestCase):
    def setUp(self):
        self.model = tree.fit(threshold_rows(), min_leaf=2)
        self.table = compact.compile_tree(self.model)
        self.x = {'gold': 3, 'noise': 0}

    def test_compile_tree_rejects_malformed_models(self):
        broken = copy.deepcopy(self.model)
        broken['nodes'][0]['right'] = 1
        with self.assertRaises(ValueError):
            compact.compile_tree(broken)
        broken_w = copy.deepcopy(self.model)
        broken_w['nodes'][1]['support'] = [['raid', '8/2']]
        with self.assertRaises(ValueError):
            compact.compile_tree(broken_w)
        with self.assertRaises(ValueError):
            compact.compile_tree({'not': 'a tree'})

    def test_check_and_predict_reject_illegal_graphs(self):
        deep_model = chain_tree(tree.DEPTH_CAP)
        deep_chain = compact.compile_tree(deep_model, max_nodes=127)
        self.assertEqual(deep_chain['stats']['depth'], tree.DEPTH_CAP)
        for probe in range(-1, tree.DEPTH_CAP + 2):
            self.assertEqual(compact.predict(deep_chain, {'v': probe}, ['a', 'b']),
                             tree.predict(deep_model, {'v': probe}, ['a', 'b']))
        too_deep = copy.deepcopy(deep_chain)
        n = len(too_deep['nodes'])
        too_deep['nodes'][-1] = [compact.BRANCH, 0, 99, n, n + 1]
        too_deep['nodes'].append([compact.LEAF, 0])
        too_deep['nodes'].append([compact.LEAF, 1])
        too_deep['stats'].update(nodes=n + 2, branches=too_deep['stats']['branches'] + 1,
                                 leaves=too_deep['stats']['leaves'] + 1,
                                 depth=tree.DEPTH_CAP + 1,
                                 priority_entries=too_deep['stats']['priority_entries'] + 1)
        with self.assertRaises(ValueError):
            compact.check(too_deep)

        # Two distinct branches sharing a leaf (DAG, not a tree)
        dag = copy.deepcopy(self.table)
        dag['nodes'] = [
            [compact.BRANCH, 0, 4, 1, 3],
            [compact.BRANCH, 0, 2, 2, 4],
            [compact.LEAF, 0],
            [compact.BRANCH, 0, 6, 4, 5],
            [compact.LEAF, 1],
            [compact.LEAF, 0],
        ]
        dag['stats'].update(nodes=6, branches=3, leaves=3, depth=2, priority_entries=3)
        with self.assertRaises(ValueError):
            compact.check(dag)
        with self.assertRaises(ValueError):
            compact.predict(dag, self.x, LEGAL)

        graph_mutations = [
            # Self-loops
            lambda t: t['nodes'][0].__setitem__(3, 0),
            lambda t: t['nodes'][0].__setitem__(4, 0),
            # Back-edge / mutual 2-cycle (0 -> 1 -> 0)
            lambda t: t['nodes'].__setitem__(1, [compact.BRANCH, 0, 1, 2, 0]),
            lambda t: t['nodes'].__setitem__(1, [compact.BRANCH, 0, 1, 0, 2]),
            # Shared child / DAG (left == right)
            lambda t: t['nodes'][0].__setitem__(4, 1),
            # Swapped children (non-preorder)
            lambda t: (t['nodes'][0].__setitem__(3, 2), t['nodes'][0].__setitem__(4, 1)),
            # Out-of-bounds indices
            lambda t: t['nodes'][0].__setitem__(3, -1),
            lambda t: t['nodes'][0].__setitem__(4, 3),
            lambda t: t['nodes'].pop(),
            # Unreachable orphan node
            lambda t: t['nodes'].append([compact.LEAF, 0]),
            # Disconnected cycle behind a root leaf
            lambda t: t.update(nodes=[[compact.LEAF, 0], [compact.BRANCH, 0, 1, 2, 1], [compact.LEAF, 1]]),
            # Exceeding declared max_nodes
            lambda t: t.update(max_nodes=2),
            # Empty table
            lambda t: t.update(nodes=[]),
        ]
        for mutate in graph_mutations:
            broken = copy.deepcopy(self.table)
            mutate(broken)
            with self.assertRaises(ValueError):
                compact.check(broken)
            with self.assertRaises(ValueError):
                compact.predict(broken, self.x, LEGAL)

    def test_check_and_predict_reject_malformed_fields_and_stats(self):
        mutations = [
            lambda t: t.pop('stats'),
            lambda t: t.update(extra=1),
            lambda t: t.update(kind='other'),
            lambda t: t.update(version=2),
            lambda t: t.update(version=True),
            lambda t: t.update(topic=''),
            lambda t: t.update(scope='production ready'),
            lambda t: t.update(features=['noise', 'gold']),
            lambda t: t.update(features=['gold', 'group', 'noise']),
            lambda t: t.update(features=[]),
            lambda t: t.update(actions=['wall', 'raid']),
            lambda t: t.update(actions=['hold', 'raid', 'wall']),  # unused action 'hold'
            lambda t: t.update(actions=[]),
            lambda t: t.update(max_nodes=0),
            lambda t: t.update(max_nodes=True),
            lambda t: t.update(nodes='not-a-list'),
            lambda t: t['nodes'].__setitem__(0, tuple(t['nodes'][0])),
            lambda t: t['nodes'].__setitem__(0, {'feature': 0, 'threshold': 4, 'left': 1, 'right': 2}),
            lambda t: t['nodes'].__setitem__(0, [2, 0, 4, 1, 2]),
            lambda t: t['nodes'].__setitem__(0, [False, 0, 4, 1, 2]),
            lambda t: t['nodes'].__setitem__(1, [True, 0]),
            lambda t: t['nodes'].__setitem__(0, [compact.BRANCH, 0, 4, 1]),
            lambda t: t['nodes'].__setitem__(0, [compact.BRANCH, 0, 4, 1, 2, 0]),
            lambda t: t['nodes'][0].__setitem__(1, -1),
            lambda t: t['nodes'][0].__setitem__(1, 2),
            lambda t: t['nodes'][0].__setitem__(2, 4.0),
            lambda t: t['nodes'][0].__setitem__(2, True),
            lambda t: t['nodes'].__setitem__(1, [compact.LEAF]),
            lambda t: t['nodes'].__setitem__(1, [compact.LEAF, 0, 0]),
            lambda t: t['nodes'].__setitem__(1, [compact.LEAF, -1]),
            lambda t: t['nodes'].__setitem__(1, [compact.LEAF, 2]),
            lambda t: t['nodes'].__setitem__(1, [compact.LEAF, True]),
            lambda t: t['nodes'].__setitem__(1, [compact.LEAF, 'raid']),
            lambda t: t['stats'].update(nodes=99),
            lambda t: t['stats'].update(nodes=3.0),
            lambda t: t['stats'].update(branches=True),
            lambda t: t['stats'].update(used_features=2),
            lambda t: t['stats'].update(depth=2),
            lambda t: t['stats'].pop('depth'),
            lambda t: t['stats'].update(extra=0),
        ]
        for mutate in mutations:
            broken = copy.deepcopy(self.table)
            mutate(broken)
            with self.assertRaises(ValueError):
                compact.check(broken)
            with self.assertRaises(ValueError):
                compact.predict(broken, self.x, LEGAL)
        for bad_table in ([], None, 'table', 123):
            with self.assertRaises(ValueError):
                compact.check(bad_table)
            with self.assertRaises(ValueError):
                compact.predict(bad_table, self.x, LEGAL)

    def test_predict_rechecks_in_place_mutation_and_rejects_bad_inputs(self):
        table = copy.deepcopy(self.table)
        self.assertEqual(compact.predict(table, self.x, LEGAL), 'raid')
        for bad_x in ({}, {'gold': True, 'noise': 0}, {'gold': 1.0, 'noise': 0},
                      {'gold': 1}, {'gold': 1, 'noise': 0, 'extra': 2}, {'silver': 1, 'noise': 0}):
            with self.assertRaises(ValueError):
                compact.predict(table, bad_x, LEGAL)
        for bad_legal in ([], ['hold', 'hold'], ['', 'raid'], 'raid', [1], ('hold', 'raid')):
            with self.assertRaises(ValueError):
                compact.predict(table, self.x, bad_legal)
        # In-place mutation must invalidate cache and fail check
        table['nodes'][0][4] = 1
        with self.assertRaises(ValueError):
            compact.predict(table, self.x, LEGAL)


if __name__ == '__main__':
    unittest.main()
