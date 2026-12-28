"""Public, local software tests. No real weights, study directory or simulator required."""
from collections import Counter
from copy import deepcopy
from io import BytesIO
from itertools import product
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pi_match import contract as c, metrics
from pi_match.runtime import Diagnostic
from training.loop import archive
from training.loop.protocol import digest, encode, sealed, unseal


def cli(*args):
    return subprocess.run([sys.executable, '-B', '-m', 'pi_match', *map(str, args)],
                          capture_output=True, check=False)


class RegistrationTests(unittest.TestCase):
    def test_cli_pins_one_public_family_and_all_triplets(self):
        result = cli('plan')
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = unseal(json.loads(result.stdout))
        self.assertEqual(plan, c.registration())
        frozen = Path(__file__).resolve().parents[1]/'docs'/'rl-pi-match-plan.json'
        self.assertEqual(plan, unseal(json.loads(frozen.read_bytes())))
        jobs = plan['jobs']
        self.assertEqual(len(jobs), 12)
        self.assertEqual([j['actors'] for j in jobs], [[arm, opponent]
                         for opponent, _, arm in product(c.OPPONENTS, (False, True), c.ARMS)])
        self.assertEqual(sorted(Counter(j['pair'] for j in jobs).values()), [3]*4)
        self.assertEqual({j['family'] for j in jobs}, {'opening-2528018'})
        self.assertEqual({j['case']['game']['limit_s'] for j in jobs}, {5400})
        self.assertEqual({(j['opponent'], j['reverse']) for j in jobs}, set(product(c.OPPONENTS, (False, True))))
        self.assertEqual(plan['excluded'], 1848)
        self.assertEqual(plan['acceptance']['models'], c.MODELS)
        self.assertFalse(any(plan[k] for k in c.FLAGS))
        self.assertFalse(plan['branches'] or plan['tasks'] or plan['sampling'])
        self.assertEqual(plan['source'], 'diagnostic')
        smoke = c.registration(smoke=True, fixtures=True)
        self.assertIsNone(smoke['acceptance'])
        self.assertEqual({j['case']['game']['limit_s'] for j in smoke['jobs']}, {18})
        self.assertEqual({j['seed'] for j in smoke['jobs']}, {2530012})
        self.assertNotIn(2530012, c.exclusions())

    def test_accepted_smoke_is_distinct_and_fixtures_cannot_enter_the_long_plan(self):
        short = c.registration(smoke=True)
        fixtures = c.registration(smoke=True, fixtures=True)
        self.assertEqual(short['jobs'], fixtures['jobs'])
        self.assertEqual(short['acceptance'], c.registration()['acceptance'])
        self.assertNotEqual(digest(short), digest(fixtures))
        with self.assertRaisesRegex(ValueError, 'short QA'):
            c.registration(fixtures=True)
        for arg in ('--result', '--plan'):
            result = cli('smoke', '--engine', 'absent', '--profile', 'absent', arg, 'wrong')
            self.assertEqual(result.returncode, 3)
            self.assertNotIn(b'No such file', result.stderr)

    def test_refuse_every_kind_of_reserved_seed_even_under_a_new_salt(self):
        for config in (c.sheet.load(), c.sheet.load(c.migration.TARGET)):
            groups = c.migration.allocation(config)[config['formal']['name']]
            for name in ('train', 'dev', 'calibration', 'qualification', 'test', 'league', 'referee', 'update-1'):
                with self.subTest(name=name), patch.object(c, 'SEED', groups[name][0]):
                    with self.assertRaisesRegex(ValueError, 'already reserved'):
                        c.registration()

    def test_shifted_reservations_block_instead_of_assuming_disjointness(self):
        with patch.dict(c.ALLOCATIONS, {'open-study-v1': 'f'*64}):
            with self.assertRaisesRegex(ValueError, 'unconfirmed'):
                c.registration()

    def test_rereading_values_in_sorted_order_is_not_the_same_profile(self):
        book = dict(z=1, a=2)
        other = dict(a=2, z=1)
        self.assertEqual(digest(book), digest(other))
        self.assertNotEqual(c.ordered_profile({}, book), c.ordered_profile({}, other))

    def test_no_long_game_by_default_or_with_wrong_plan(self):
        with TemporaryDirectory() as tmp:
            common = ['--engine', 'absent', '--profile', 'absent', '--result', 'absent',
                      '--plan', '0'*64, '--out', tmp]
            for position in ('0', '13'):
                self.assertEqual(cli('run', position, *common).returncode, 2)
            result = cli('run', '1', *common)
            self.assertEqual(result.returncode, 3)
            self.assertIn(b'preregistration', result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])


class AdaptTests(unittest.TestCase):
    def setUp(self):
        parts = {}
        for role, pin in c.ACCEPTANCE.items():
            old = role == 'history'
            allocation = c.ALLOCATIONS['open-study-v1' if old else 'open-study-v2']
            origin = dict(role=role, allocation=allocation, reference=c.REFERENCE, study=c.STUDY,
                          engine=c.schema.V4.build, producer=c.PRODUCER)
            parts[role] = dict(origin=origin, acceptance=pin)
        def arm(name):
            return dict(model=dict(schema='ab.loop.structured.v2', width=64, phases=['clone'],
                                   temperature=1., reference=c.REFERENCE, fixture=name))
        self.body = dict(schema='ab.continuity.adapt.v2', head='clone', device='cpu',
                         formal_admission=False, pretraining=c.PRETRAIN, inputs=parts,
                         adapted=arm('a'), target_only=arm('b'))
        self.models = dict(warm=digest(self.body['adapted']['model']), cold=digest(self.body['target_only']['model']))

    def load(self, body, *, keep_seal=False):
        # Pin only this temporary in-memory fixture. No CLI hook for alternative pins.
        raw = encode(sealed(body))+b'\n'
        with patch.multiple(c, SIZE=len(raw), FILE=hashlib.sha256(raw).hexdigest(),
                            SEAL=digest(self.body if keep_seal else body), MODELS=self.models):
            return c.accepted(BytesIO(raw))

    def test_full_document_only_and_both_role_pins(self):
        self.assertEqual({k: digest(v) for k, v in self.load(self.body).items()}, self.models)
        with self.assertRaisesRegex(ValueError, 'wrong adaptation JSON'):
            c.accepted(BytesIO(encode(sealed(self.body))))
        swapped = dict(self.body, adapted=self.body['target_only'], target_only=self.body['adapted'])
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.load(swapped, keep_seal=True)
        with self.assertRaisesRegex(ValueError, 'wrong model'):
            self.load(swapped)
        for field, bad in (('formal_admission', True), ('head', 'value'), ('pretraining', 'f'*64)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'provenance'):
                self.load(dict(self.body, **{field: bad}))

    def test_wrong_history_target_dev_and_reference(self):
        for role in c.ACCEPTANCE:
            body = deepcopy(self.body)
            body['inputs'][role]['acceptance'] = digest('unapproved')
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, 'wrong acceptance'):
                self.load(body)
        body = deepcopy(self.body)
        body['inputs']['evaluate']['origin']['reference'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'target study'):
            self.load(body)


class DirectoryTests(unittest.TestCase):
    def test_no_mixing_studies_models_or_legacy_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = Diagnostic.__new__(Diagnostic)
            runtime.binding = {'plan': 'first'}
            (root/'other').write_text('unrelated')
            with self.assertRaisesRegex(ValueError, 'empty'):
                runtime.prepare(root, create=True)
            with self.assertRaisesRegex(ValueError, 'separate'):
                runtime.prepare(root/'rl-loop'/'example', create=True)
            self.assertEqual((root/'other').read_text(), 'unrelated')
            own = runtime.prepare(root/'ours', create=True)
            self.assertEqual(runtime.prepare(own, create=False), own)
            runtime.binding = {'plan': 'another'}
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                runtime.prepare(own, create=True)
            self.assertEqual(archive.read(own/'pi-match.json.gz'), {'plan': 'first'})


def game():
    """Toy receipts with an accepted free order, a paid order and a rejected one."""
    job = c.registration()['jobs'][0]
    orders = [dict(actor=i, verb=verb, item=item) for i, verb, item in
              ((1, 'move', ''), (2, 'train', 'archer'), (3, 'train', 'scout'))]
    receipts = [dict(actor=o['actor'], verb=o['verb'], accepted=i != 2,
                     reason='busy' if i == 2 else None) for i, o in enumerate(orders)]
    jobs = [dict(actor=o['actor'], verb='train', item=o['item'], owner=1, tick=0,
                 paid=0 if i == 0 else None, accepted=i == 0, cost=[0, 25, 45, 0] if i == 0 else None)
            for i, o in enumerate(orders[1:])]
    start = dict(tick=0, state={}, mask=[True, True], x=[1])
    decision = dict(start, seat=1, behavior=c.MODELS['warm'], match='m', source='diagnostic',
                    family=job['family'], forced=False, probability=1., suggested=1,
                    outputs={'pi': [.1, .9]}, waiting=True)
    evidence = dict(snapshot={'body': {'specification': 'same'}}, jobs=jobs,
                    decisions=[decision, dict(start, seat=2)],
                    execution=[dict(tick=0, seat=1, issued=orders, receipts=receipts)])
    subject = dict(accepted_trace=digest([[0, o] for o in orders[:2]]),
                   paid_trace=digest([[0, 2, 'archer', 'train', [0, 25, 45, 0]]]),
                   decisions=1, changes=1, target='unresolved', military=1, losses=0, workers=3)
    summary = dict(job=job, subject=subject, opponent=dict(target='unresolved'), seconds=18,
                   status='win', winners=[1], ending='score', match='m', economy=None)
    return summary, evidence


class AccountingTests(unittest.TestCase):
    def test_paid_at_tick_zero_is_counted_but_rejection_and_free_move_are_not(self):
        row = metrics.measure(*game(), c.MODELS['warm'])
        self.assertEqual(row['counts'], dict(decisions=1, non_delegate=1, changes=1, waiting=1,
                         issued=3, accepted=2, rejected=1, paid=1, line_issued=2, line_accepted=1, line_paid=1))
        self.assertEqual(row['rejected'], {'busy': 1})
        self.assertEqual(row['train_research_cost'], [0, 25, 45, 0])
        self.assertEqual(row['paid_by_item'], {'train/archer': 1})
        self.assertEqual(row['result'], 'unresolved')

    def test_only_natural_endings_give_results(self):
        for status, ending, winners, a, b in [
                ('win', 'conquest', [1], 'win', 'loss'), ('win', 'resign', [2], 'loss', 'win'),
                ('draw', 'last_standing', [], 'draw', 'draw'), ('draw', 'time', [], 'unresolved', 'unresolved'),
                ('timeout', 'timeout', [], 'unresolved', 'unresolved')]:
            s, evidence = game()
            s.update(status=status, ending=ending, winners=winners)
            s['subject']['target'], s['opponent']['target'] = a, b
            self.assertEqual(metrics.measure(s, evidence, c.MODELS['warm'])['result'], a)
        s, evidence = game()
        s['subject']['target'] = 'win'
        with self.assertRaisesRegex(ValueError, 'terminal label'):
            metrics.measure(s, evidence, c.MODELS['warm'])

    def test_refuse_guessing_payment_changing_behavior_or_counting_illegal_advice(self):
        for edit in (lambda e: e['jobs'][0].update(paid=None),
                     lambda e: e['jobs'][1].update(paid=0),
                     lambda e: e['jobs'].pop(),
                     lambda e: e['decisions'][0].update(forced=True),
                     lambda e: e['decisions'][0].update(behavior=c.MODELS['cold']),
                     lambda e: e['decisions'][0].update(suggested=0),
                     lambda e: e['decisions'][0].update(mask=[True, False]),
                     lambda e: e['execution'][0]['receipts'][1].update(accepted=False)):
            s, evidence = game()
            edit(evidence)
            with self.assertRaises(ValueError):
                metrics.measure(s, evidence, c.MODELS['warm'])

    def test_suggestions_can_differ_without_a_change_in_accepted_orders_or_debits(self):
        plan = c.registration()
        row = metrics.measure(*game(), c.MODELS['warm'])
        rows = [dict(deepcopy(row), arm=j['subject'], pair=j['pair'], opponent=j['opponent'],
                     reverse=j['reverse']) for j in plan['jobs']]
        rows[0]['traces']['suggestions'] = digest('distinct')
        result = metrics.compare(plan, rows)
        diff = result['pairs'][0]['comparisons']['warm-cold']['different']
        self.assertEqual(diff, dict(suggestions=True, issued=False, accepted=False, paid=False))
        self.assertEqual(result['natural_and_unresolved']['warm']['unresolved'], 4)
        self.assertEqual(result['pairs_changed']['warm-cold']['suggestions'], 1)
        self.assertEqual(result['pairs_changed']['warm-cold']['paid'], 0)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            metrics.compare(plan, rows[:-1])
        with self.assertRaisesRegex(ValueError, 'paired row'):
            metrics.compare(plan, [rows[1], *rows[1:]])
        rows[0]['opening'] = digest('another opening')
        with self.assertRaisesRegex(ValueError, 'share the opening'):
            metrics.compare(plan, rows)


if __name__ == '__main__':
    unittest.main()
