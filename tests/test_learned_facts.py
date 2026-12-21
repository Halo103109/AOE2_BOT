import builtins
import itertools
import json
import re
import unittest
from pathlib import Path
from unittest import mock

from tools.learned_facts import FEATURES, TECHS, UNITS, branches, predicate

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ('lines-v1/policy.json', 'campaign-v3/policy.json', 'crowd-v1/policy.json')

# Independently written expectations (exact IDs and names from tools.per_program / tools.field).
IDS = {'knight': 38, 'pikeman': 358, 'crossbowman': 24, 'elite_skirmisher': 6,
       'spearman': 93, 'archer': 4, 'skirmisher': 7}
UPGRADES = {'pikeman': 'ri-pikeman', 'crossbowman': 'ri-crossbow',
            'elite_skirmisher': 'ri-elite-skirmisher'}
LINE = {'spearman': 'pikeman', 'archer': 'crossbowman', 'skirmisher': 'elite_skirmisher'}
CUTS = {'food': (60, 100, 160, 210, 300), 'wood': (35, 60, 120, 230, 350),
        'gold': (45, 75, 90, 130, 165, 220)}
BUILDINGS = ('barracks', 'archery-range', 'stable')
TARGET_GUARD = '(up-compare-goal 108 c:> 0)'


def policy_features(name):
    data = json.loads((ROOT/'experiments'/name).read_text())
    assert data['features'][0] == 'bias'
    return data['features'][1:]


# A small evaluator for the emitted fact subset over a synthetic engine state.
TOKEN = re.compile(r'\(|\)|[^\s()]+')
OPS = {'>=': int.__ge__, '<': int.__lt__}


def parse(text):
    tokens = TOKEN.findall(text)
    stack = [[]]
    for t in tokens:
        if t == '(':
            stack.append([])
        elif t == ')':
            node = tuple(stack.pop())
            stack[-1].append(node)
        else:
            stack[-1].append(t)
    assert len(stack) == 1 and len(stack[0]) == 1, text
    return stack[0][0]


def holds(node, s):
    head, *args = node
    if head == 'not':
        (x,) = args
        return not holds(x, s)
    if head in ('and', 'or'):
        assert len(args) == 2, 'only binary combinators are emitted'
        values = [holds(x, s) for x in args]
        return all(values) if head == 'and' else any(values)
    if head in ('food-amount', 'wood-amount', 'gold-amount'):
        op, n = args
        return OPS[op](s['stock'][head.split('-')[0]], int(n))
    if head == 'unit-type-count':
        unit, op, n = args
        return OPS[op](s['own'].get(int(unit), 0), int(n))
    if head == 'players-unit-type-count':
        player, unit, op, n = args
        assert player == 'target-player'
        return OPS[op](s['target'].get(int(unit), 0), int(n))
    if head in ('building-type-count', 'building-type-count-total'):
        name, op, n = args
        done, total = s['buildings'].get(name, (0, 0))
        return OPS[op](done if head == 'building-type-count' else total, int(n))
    if head == 'research-completed':
        return args[0] in s['researched']
    if head == 'can-research':
        return args[0] in s['can_research']
    if head == 'can-train':
        return int(args[0]) in s['can_train']
    raise AssertionError('unexpected fact '+head)


def state(**kw):
    s = dict(stock=dict(food=0, wood=0, gold=0), own={}, target={}, buildings={},
             researched=set(), can_research=set(), can_train=set())
    s.update(kw)
    return s


def true(feature, s):
    return all(holds(parse(clause), s) for clause in predicate(feature))


class FeatureSetTests(unittest.TestCase):
    def test_exactly_the_frozen_policy_inputs(self):
        lines = policy_features(POLICIES[0])
        self.assertEqual(list(FEATURES), lines)
        self.assertEqual(len(FEATURES), 74)
        for name in POLICIES[1:]:
            v3 = policy_features(name)
            self.assertEqual(len(v3), 43)
            self.assertEqual(v3, lines[:43])
        for name in ('lines-v1/actors.json', 'campaign-v3/actors.json', 'crowd-v1/actors.json'):
            self.assertTrue(set(policy_features(name)) <= set(FEATURES))
        self.assertNotIn('bias', FEATURES)

    def test_every_feature_maps(self):
        for name in POLICIES:
            for feature in policy_features(name):
                clauses = predicate(feature)
                self.assertIsInstance(clauses, tuple)
                self.assertTrue(clauses and all(type(c) is str for c in clauses), feature)

    def test_matches_training_feature_order(self):
        try:
            from training.lines import FEATURES as trained
        except ModuleNotFoundError as exc:  # numpy is not installed automatically
            self.skipTest(str(exc))
        self.assertEqual(list(FEATURES), trained[1:])


class ExactTableTests(unittest.TestCase):
    def test_resource_thresholds(self):
        for resource, cuts in CUTS.items():
            for n in cuts:
                self.assertEqual(predicate(f'{resource}>={n}'), (f'({resource}-amount >= {n})',))

    def test_own_and_seen_use_exact_unit_ids(self):
        for unit, uid in IDS.items():
            for n in (1, 3, 6):
                self.assertEqual(predicate(f'own_{unit}>={n}'), (f'(unit-type-count {uid} >= {n})',))
                self.assertEqual(predicate(f'seen_{unit}>={n}'),
                                 (f'(players-unit-type-count target-player {uid} >= {n})',))

    def test_ready_is_research_completed(self):
        for unit, tech in UPGRADES.items():
            self.assertEqual(predicate(f'ready_{unit}>=1'), (f'(research-completed {tech})',))

    def test_complete_and_foundation(self):
        for b in BUILDINGS:
            self.assertEqual(predicate(f'complete_{b}>=1'), (f'(building-type-count {b} >= 1)',))
            self.assertEqual(predicate(f'foundation_{b}>=1'),
                             (f'(building-type-count {b} < 1)', f'(building-type-count-total {b} >= 1)'))

    def test_available(self):
        self.assertEqual(predicate('available_knight>=1'), ('(can-train 38)',))
        for base, upgraded in LINE.items():
            tech = UPGRADES[upgraded]
            self.assertEqual(predicate(f'available_{base}>=1'),
                             (f'(not (research-completed {tech}))', f'(can-train {IDS[base]})'))
            research = (f'(not (research-completed {tech}))', f'(can-research {tech})')
            train = (f'(research-completed {tech})', f'(can-train {IDS[upgraded]})')
            self.assertEqual(branches(f'available_{upgraded}>=1'), (research, train))
            self.assertEqual(predicate(f'available_{upgraded}>=1'),
                             (f'(or (and {research[0]} {research[1]}) (and {train[0]} {train[1]}))',))

    def test_single_branch_features_equal_predicate(self):
        for feature in FEATURES:
            options = branches(feature)
            if len(options) == 1:
                self.assertEqual(options[0], predicate(feature))
            else:
                self.assertTrue(feature.startswith('available_'))
                self.assertIn(feature.split('_', 1)[1][:-3], UPGRADES)

    def test_tables(self):
        self.assertEqual(UNITS, IDS)
        self.assertTrue(all(type(v) is int for v in UNITS.values()))
        self.assertEqual(TECHS, UPGRADES)

    def test_public_tables_cannot_change_output(self):
        before = {f: predicate(f) for f in FEATURES}
        saved_units, saved_techs = dict(UNITS), dict(TECHS)
        try:
            UNITS['knight'] = 1
            TECHS['pikeman'] = 'x'
            self.assertEqual({f: predicate(f) for f in FEATURES}, before)
        finally:
            UNITS.clear(), UNITS.update(saved_units)
            TECHS.clear(), TECHS.update(saved_techs)


class RepositoryParityTests(unittest.TestCase):
    """Same facts as the 0.5.6 seven-unit compiler, minus its TARGET goal guard."""

    def setUp(self):
        try:
            from tools import field, per_program
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        self.field, self.per_program = field, per_program

    def test_field_tests_for(self):
        for feature in FEATURES:
            key, n = feature.split('>=')
            expected = [tuple(c for c in alt if c != TARGET_GUARD)
                        for alt in self.field.tests_for(key, int(n))]
            self.assertEqual(list(branches(feature)), expected, feature)
            if key.startswith('seen_'):
                self.assertTrue(all(TARGET_GUARD in alt for alt in self.field.tests_for(key, int(n))))

    def test_v3_predicate(self):
        for feature in policy_features(POLICIES[1]):
            key, n = feature.split('>=')
            expected = tuple(c for c in self.per_program.predicate(key, int(n)) if c != TARGET_GUARD)
            self.assertEqual(predicate(feature), expected)

    def test_tables_match_repository(self):
        self.assertEqual({k: str(v) for k, v in UNITS.items() if k in self.per_program.UNITS},
                         self.per_program.UNITS)
        self.assertEqual({k: str(v) for k, v in UNITS.items() if k in self.field.BASE}, self.field.BASE)
        self.assertEqual(TECHS, self.per_program.TECHS)

    def test_branches_pass_the_verified_per_reader(self):
        try:
            from tools.per_vm import Reader
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        for feature in FEATURES:
            for alt in branches(feature):
                body = '(defrule\n' + '\n'.join(alt) + '\n=>\n(disable-self)\n)\n'
                rule = Reader(body).rules[0]
                self.assertEqual(len(rule.facts), len(alt))


class OutputHygieneTests(unittest.TestCase):
    def test_clauses_are_whole_balanced_forms(self):
        for feature in FEATURES:
            for clause in predicate(feature):
                self.assertTrue(clause.isascii() and len(clause) <= 255)
                self.assertTrue(clause.startswith('(') and clause.endswith(')'))
                self.assertEqual(clause, ' '.join(clause.split()))
                depth = 0
                for i, ch in enumerate(clause):
                    depth += (ch == '(') - (ch == ')')
                    self.assertGreaterEqual(depth, 0)
                    if depth == 0:
                        self.assertEqual(i, len(clause) - 1, clause)
                parse(clause)

    def test_no_state_changes_goals_or_actions(self):
        allowed = {'food-amount', 'wood-amount', 'gold-amount', 'unit-type-count',
                   'players-unit-type-count', 'research-completed', 'can-research', 'can-train',
                   'building-type-count', 'building-type-count-total', 'not', 'and', 'or'}
        for feature in FEATURES:
            for clause in predicate(feature):
                heads = set(re.findall(r'\(([a-z-]+)', clause))
                self.assertTrue(heads <= allowed, (feature, heads - allowed))
                self.assertNotRegex(clause, r'goal|set-|sn-|up-|=>|disable|\((train|research|build) ')

    def test_pure_and_without_io(self):
        first = {f: predicate(f) for f in FEATURES}
        with mock.patch.object(builtins, 'open', side_effect=AssertionError('no I/O')):
            self.assertEqual({f: predicate(f) for f in FEATURES}, first)
            self.assertEqual({f: branches(f) for f in FEATURES}, {f: branches(f) for f in FEATURES})


class RejectionTests(unittest.TestCase):
    def test_rejects_anything_but_an_exact_feature(self):
        bad = ['', 'bias', 'food', 'food>=61', 'food>=060', 'food>= 60', ' food>=60', 'food>=60 ',
               'food>=60\n', 'Food>=60', 'food>=60)', '(food>=60)', 'food>60', 'food>=-60',
               'stone>=100', 'own_knight>=2', 'own_knight>=0', 'own_villager>=1', 'seen_knight>=10',
               'ready_knight>=1', 'ready_spearman>=1', 'ready_pikeman>=3', 'complete_castle>=1',
               'complete_barracks>=2', 'foundation_stable>=0', 'available_wait>=1',
               'available_knight>=2', 'own_knight>=1) (true', 'own_knight>=1\x00',
               'food≥ 60', 'food>=60;', 'seen_knight>=1 target-player']
        for feature in bad:
            with self.assertRaises(ValueError, msg=repr(feature)):
                predicate(feature)
            with self.assertRaises(ValueError):
                branches(feature)

    def test_rejects_non_strings(self):
        class Text(str):
            pass
        for feature in (None, 60, b'food>=60', ('food', 60), Text('food>=60'), ['food>=60']):
            with self.assertRaises(TypeError, msg=repr(feature)):
                predicate(feature)

    def test_error_does_not_echo_input(self):
        with self.assertRaises(ValueError) as caught:
            predicate('food>=60) (set-goal 1 1')
        self.assertNotIn('set-goal', str(caught.exception))


class SemanticTests(unittest.TestCase):
    def test_threshold_boundaries(self):
        for resource, cuts in CUTS.items():
            for n in cuts:
                f = f'{resource}>={n}'
                self.assertFalse(true(f, state(stock=dict(food=0, wood=0, gold=0) | {resource: n-1})))
                self.assertTrue(true(f, state(stock=dict(food=0, wood=0, gold=0) | {resource: n})))
        for unit, uid in IDS.items():
            for n in (1, 3, 6):
                self.assertFalse(true(f'own_{unit}>={n}', state(own={uid: n-1}, target={uid: 99})))
                self.assertTrue(true(f'own_{unit}>={n}', state(own={uid: n})))
                self.assertFalse(true(f'seen_{unit}>={n}', state(target={uid: n-1}, own={uid: 99})))
                self.assertTrue(true(f'seen_{unit}>={n}', state(target={uid: n})))

    def test_upgraded_and_base_counts_are_separate(self):
        s = state(own={93: 6, 4: 6, 7: 6}, target={93: 6, 4: 6, 7: 6})
        for base, upgraded in LINE.items():
            self.assertTrue(true(f'own_{base}>=6', s) and true(f'seen_{base}>=6', s))
            self.assertFalse(true(f'own_{upgraded}>=1', s) or true(f'seen_{upgraded}>=1', s))

    def test_ready_means_researched_not_affordable(self):
        for unit, tech in UPGRADES.items():
            f = f'ready_{unit}>=1'
            self.assertFalse(true(f, state(can_research={tech}, stock=dict(food=999, wood=999, gold=999))))
            self.assertTrue(true(f, state(researched={tech})))

    def test_complete_and_foundation_are_exclusive(self):
        cases = {(0, 0): (False, False), (0, 1): (False, True), (0, 3): (False, True),
                 (1, 1): (True, False), (1, 2): (True, False)}
        for b in BUILDINGS:
            for counts, (complete, foundation) in cases.items():
                s = state(buildings={b: counts})
                self.assertEqual(true(f'complete_{b}>=1', s), complete, (b, counts))
                self.assertEqual(true(f'foundation_{b}>=1', s), foundation, (b, counts))
            other = state(buildings={x: (0, 1) for x in BUILDINGS if x != b})
            self.assertFalse(true(f'foundation_{b}>=1', other))

    def test_available_follows_the_training_action(self):
        self.assertTrue(true('available_knight>=1', state(can_train={38})))
        self.assertFalse(true('available_knight>=1', state(can_train={358, 24, 6, 93, 4, 7})))
        for base, upgraded in LINE.items():
            tech, up, low = UPGRADES[upgraded], IDS[upgraded], IDS[base]
            f = f'available_{upgraded}>=1'
            # Before the upgrade, the action is the research, not the base unit.
            self.assertTrue(true(f, state(can_research={tech})))
            self.assertFalse(true(f, state(can_train={low})))
            # After the upgrade, the action trains the upgraded unit.
            self.assertTrue(true(f, state(researched={tech}, can_train={up})))
            self.assertFalse(true(f, state(researched={tech}, can_train={low})))
            self.assertFalse(true(f, state(researched={tech}, can_research={tech})))
            g = f'available_{base}>=1'
            self.assertTrue(true(g, state(can_train={low})))
            self.assertFalse(true(g, state(researched={tech}, can_train={low})))
            self.assertFalse(true(g, state(can_research={tech}, can_train={up})))
            # Availability is not ownership, research or a finished building.
            self.assertFalse(true(f, state(own={up: 6}, buildings=dict.fromkeys(BUILDINGS, (1, 1)))))

    def test_branches_are_exclusive_and_match_the_combined_form(self):
        for upgraded, tech in UPGRADES.items():
            base = next(b for b, u in LINE.items() if u == upgraded)
            f = f'available_{upgraded}>=1'
            for done, can_r, can_up, can_low in itertools.product((False, True), repeat=4):
                s = state(researched={tech} if done else set(), can_research={tech} if can_r else set(),
                          can_train={u for u, on in ((IDS[upgraded], can_up), (IDS[base], can_low)) if on})
                hits = [all(holds(parse(c), s) for c in alt) for alt in branches(f)]
                self.assertLessEqual(sum(hits), 1)
                self.assertEqual(true(f, s), any(hits))
                self.assertEqual(true(f, s), (not done and can_r) or (done and can_up))


if __name__ == '__main__':
    unittest.main()
