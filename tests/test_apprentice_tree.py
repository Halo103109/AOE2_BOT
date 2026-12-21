import copy
import json
import random
import unittest

from training.apprentice.tree import check, fit, predict

LEGAL = ['hold', 'raid', 'wall']


def row(group, label, legal=LEGAL, topic='scout', **x):
    return {'topic': topic, 'group': group, 'x': x, 'legal': list(legal), 'label': label}


def threshold_rows(groups=8, per=3):
    """Label raid when gold <= 4, else wall; 'noise' carries no signal."""
    rows = []
    for g in range(groups):
        for k in range(per):
            gold = g + k % 2
            rows.append(row(f'g{g}', 'raid' if gold <= 4 else 'wall', gold=gold, noise=(g * 7 + k) % 3))
    return rows


def leaf_groups(model, rows):
    out = {}
    for r in rows:
        nodes, i = model['nodes'], 0
        while 'support' not in nodes[i]:
            n = nodes[i]
            i = n['left'] if r['x'][n['feature']] <= n['threshold'] else n['right']
        out.setdefault(i, set()).add(r['group'])
    return out


def random_rows(seed, groups=24):
    rng = random.Random(seed)
    actions = ['a', 'b', 'c', 'd']
    rows = []
    for g in range(groups):
        bias = rng.randrange(4)
        for _ in range(rng.randint(1, 6)):
            x = {'p': rng.randint(-3, 3), 'q': rng.randint(0, 9), 'r': rng.randint(0, 1)}
            legal = rng.sample(actions, rng.randint(1, 4))
            pick = actions[(bias + (x['q'] > 4) + x['r']) % 4]
            label = pick if pick in legal else legal[0]
            rows.append(row(f'G{g}', label, legal, **x))
    return rows


class Fit(unittest.TestCase):
    def test_learns_integer_threshold_and_round_trips(self):
        rows = threshold_rows()
        model = fit(rows, min_leaf=2)
        self.assertEqual(json.loads(json.dumps(model)), model)
        self.assertIs(check(model), model)
        root = model['nodes'][0]
        self.assertEqual((root['feature'], root['threshold']), ('gold', 4))
        self.assertEqual(len(model['nodes']), 3)
        for r in rows:
            self.assertEqual(predict(model, r['x'], LEGAL), r['label'])
        self.assertEqual(predict(model, {'gold': -100, 'noise': 9}, LEGAL), 'raid')
        self.assertEqual(predict(model, {'noise': 0, 'gold': 5}, LEGAL), 'wall')

    def test_order_duplication_and_key_order_do_not_change_model(self):
        for rows in (threshold_rows(), random_rows(3), random_rows(11)):
            model = fit(rows, min_leaf=2)
            flipped = [dict(r, x=dict(reversed(list(r['x'].items())))) for r in reversed(rows)]
            doubled = rows + [copy.deepcopy(r) for r in rows if r['group'] == rows[0]['group']]
            everything = rows + copy.deepcopy(rows)
            for other in (flipped, doubled, everything):
                self.assertEqual(fit(other, min_leaf=2), model)

    def test_groups_weigh_equally_and_group_is_not_an_input(self):
        rows = [row('big', 'hold', gold=1) for _ in range(30)]
        rows += [row(f'small{k}', 'raid', gold=1) for k in range(2)]
        model = fit(rows, min_leaf=1)
        self.assertEqual(model['nodes'], [{'support': [['raid', '2'], ['hold', '1']]}])
        self.assertEqual(predict(model, {'gold': 1}, LEGAL), 'raid')

    def test_min_leaf_counts_groups_not_rows(self):
        rows = [row('lone', 'raid', gold=0) for _ in range(20)]
        rows += [row(f'w{k}', 'wall', gold=5) for k in range(5)]
        self.assertEqual(len(fit(rows, min_leaf=2)['nodes']), 1)
        self.assertEqual(len(fit(rows, min_leaf=1)['nodes']), 3)
        for seed in range(6):
            rows = random_rows(seed)
            for min_leaf in (1, 3):
                model = fit(rows, max_depth=4, min_leaf=min_leaf)
                if len(model['nodes']) > 1:
                    self.assertTrue(all(len(g) >= min_leaf for g in leaf_groups(model, rows).values()))

    def test_pure_tied_and_depth_zero_make_one_leaf(self):
        pure = [row(f'g{k}', 'wall', gold=k) for k in range(8)]
        self.assertEqual(fit(pure, min_leaf=1)['nodes'], [{'support': [['wall', '8']]}])
        tied = [row(f'g{k}', 'raid' if k % 2 else 'wall', gold=3) for k in range(8)]
        self.assertEqual(fit(tied, min_leaf=1)['nodes'],
                         [{'support': [['raid', '4'], ['wall', '4']]}])
        self.assertEqual(len(fit(threshold_rows(), max_depth=0, min_leaf=1)['nodes']), 1)

    def test_equal_splits_prefer_smaller_feature_then_threshold(self):
        rows = [row(f'g{k}', 'raid' if k < 4 else 'wall', b=k, a=k) for k in range(8)]
        root = fit(rows, min_leaf=1)['nodes'][0]
        self.assertEqual((root['feature'], root['threshold']), ('a', 3))

    def test_mirrored_feature_keeps_training_decisions(self):
        rows = threshold_rows(10, 2)
        mirror = [dict(r, x={k: -v for k, v in r['x'].items()}) for r in rows]
        a, b = fit(rows, min_leaf=2), fit(mirror, min_leaf=2)
        for r, m in zip(rows, mirror):
            self.assertEqual(predict(a, r['x'], LEGAL), predict(b, m['x'], LEGAL))

    def test_random_models_are_valid_and_bounded(self):
        for seed in range(10):
            rows = random_rows(seed)
            for depth in (0, 2, 5):
                model = fit(rows, max_depth=depth, min_leaf=2)
                check(json.loads(json.dumps(model)))
                self.assertLess(len(model['nodes']), 2 ** (depth + 1))
                for r in rows:
                    self.assertIn(predict(model, r['x'], r['legal']), r['legal'])


class Predict(unittest.TestCase):
    def setUp(self):
        rows = [row(f'g{k}', ['raid', 'raid', 'wall', 'hold'][k % 4], gold=1) for k in range(8)]
        self.model = fit(rows, min_leaf=1)

    def test_masks_by_support_and_falls_back_to_first_legal(self):
        x = {'gold': 1}
        self.assertEqual(predict(self.model, x, ['hold', 'raid']), 'raid')
        self.assertEqual(predict(self.model, x, ['wall', 'hold']), 'hold')
        self.assertEqual(predict(self.model, x, ['flee', 'hold']), 'hold')
        self.assertEqual(predict(self.model, x, ['flee', 'scout']), 'flee')

    def test_rejects_bad_inputs(self):
        for x in ({}, {'gold': True}, {'gold': 1.0}, {'gold': 1, 'extra': 2}, {'silver': 1}):
            with self.assertRaises(ValueError):
                predict(self.model, x, LEGAL)
        for legal in ([], ['hold', 'hold'], ['', 'raid'], 'raid', [1]):
            with self.assertRaises(ValueError):
                predict(self.model, {'gold': 1}, legal)


class Validation(unittest.TestCase):
    def test_fit_rejects_malformed_rows(self):
        good = threshold_rows()
        bad = [
            [], {}, [dict(good[0], extra=1)] + good, [{k: v for k, v in good[0].items() if k != 'label'}],
            [row('', 'raid', gold=1)], [row('g', 'raid', topic='', gold=1)],
            [row('g', 'raid', gold=True)], [row('g', 'raid', gold=1.5)], [row('g', 'raid')],
            [dict(good[0], x={'label': 1})], [row('g', 'raid', legal=['raid', 'raid'], gold=1)],
            [row('g', 'flee', gold=1)], [row('g', 'raid', legal=[], gold=1)],
            good + [row('h', 'raid', topic='other', gold=1, noise=1)],
            good + [row('h', 'raid', gold=1)], [dict(good[0], x=[1])],
        ]
        for rows in bad:
            with self.assertRaises(ValueError):
                fit(rows)
        for kw in ({'max_depth': -1}, {'max_depth': 11}, {'max_depth': True},
                   {'min_leaf': 0}, {'min_leaf': 2.0}):
            with self.assertRaises(ValueError):
                fit(good, **kw)

    def test_check_rejects_malformed_trees(self):
        model = fit(threshold_rows(), min_leaf=2)
        mutations = [
            lambda m: m.pop('groups'),
            lambda m: m.update(kind='other'),
            lambda m: m.update(version=True),
            lambda m: m.update(features=['noise', 'gold']),
            lambda m: m.update(features=['gold', 'group', 'noise']),
            lambda m: m.update(max_depth=0),
            lambda m: m.update(groups=9),
            lambda m: m.update(min_leaf=0),
            lambda m: m['nodes'][0].update(threshold=4.5),
            lambda m: m['nodes'][0].update(feature='silver'),
            lambda m: m['nodes'][0].update(left=True),
            lambda m: m['nodes'][0].update(right=1),
            lambda m: m['nodes'][0].update(right=0),
            lambda m: m['nodes'][0].update(right=9),
            lambda m: m['nodes'].append({'support': [['raid', '1']]}),
            lambda m: m['nodes'][1].update(extra=1),
            lambda m: m['nodes'][1].update(support=[]),
            lambda m: m['nodes'][1].update(support=[['raid', '10/2']]),
            lambda m: m['nodes'][1].update(support=[['raid', '1/0']]),
            lambda m: m['nodes'][2]['support'][0].__setitem__(1, '20/6'),
            lambda m: m['nodes'][0].update(threshold=4.0),
            lambda m: m['nodes'][2].update(support=[tuple(e) for e in m['nodes'][2]['support']]),
            lambda m: m['nodes'][1].update(support=[['raid', 'x']]),
            lambda m: m['nodes'][1].update(support=[['raid', '-5']]),
            lambda m: m['nodes'][1].update(support=[['raid', '3'], ['raid', '2']]),
            lambda m: m['nodes'][1].update(support=[['wall', '2'], ['raid', '3']]),
            lambda m: m['nodes'][1].update(support=[['raid', 5]]),
            lambda m: m.update(nodes=[]),
            lambda m: m.update(nodes={'0': {}}),
        ]
        for mutate in mutations:
            broken = copy.deepcopy(model)
            mutate(broken)
            with self.assertRaises(ValueError):
                check(broken)
            with self.assertRaises(ValueError):
                predict(broken, {'gold': 1, 'noise': 0}, LEGAL)
        with self.assertRaises(ValueError):
            check([])

    def test_predict_rechecks_a_model_changed_in_place(self):
        model = fit(threshold_rows(), min_leaf=2)
        x = {'gold': 1, 'noise': 0}
        self.assertEqual(predict(model, x, LEGAL), 'raid')
        model['nodes'][0]['right'] = 1
        with self.assertRaises(ValueError):
            predict(model, x, LEGAL)


if __name__ == '__main__':
    unittest.main()
