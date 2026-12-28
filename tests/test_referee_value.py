"""aoe2.referee.v1 reader, input whitelist and scores on invented data. No PyTorch, match or fit."""
from copy import deepcopy
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from math import log
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools import referee_value as cli
from training.loop.protocol import digest, encode as dump
from training.referee_data import registry, schema, tasks
from training.referee_value import contract, evaluate, fixture, handoff, inputs, readiness, store, study

ROOT = Path(__file__).resolve().parents[1]
SIZES = dict(train=8, dev=3, calibration=3)
BASE = fixture.build(SIZES)
SMALL = fixture.build(dict(train=1, dev=1, calibration=1), minutes=1)


def load(folder, splits=contract.OPEN, **options):
    return contract.load(folder, splits, synthetic=True, **options)


def study_of(package, plan, out, **options):
    return study.Study(package, plan, out, synthetic=True, **options)


def stranger(sizes, split, change=lambda frame, strange: None):
    """The public fixture with one opening of `split` played by a policy no other opening uses."""
    head, frames, labels = fixture.build(sizes)
    alone = next(m['family'] for m in head['matches'] if m['split'] == split)
    head['controller']['versions'].append(dict(version='gamma', type='fixed'))
    for f in frames:
        strange = f['family'] == alone
        if strange:
            f['context']['players'][0]['controller']['version'] = 'gamma'
        change(f, strange)
    return head, frames, labels


def outlier(where):
    """Huge numbers in every free kind of input, for the strange opening or for one frame of a fitted one."""
    def change(f, strange):
        if f['split'] == 'train' and strange == (where == 'refused') and (strange or f['tick'] == 0):
            for p in f['players']:
                p['values'][fixture.NAMES.index('stock.food')] = 9.e6
                p['grid'][0][0][0] = 5000
    return change


class Case(unittest.TestCase):
    base = None

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.count = 0

    def package(self, change=None, base=BASE):
        """Publish a private copy of the public fixture after change(head, frames, labels)."""
        head, frames, labels = base if change is None else deepcopy(base)
        if change is not None:
            change(head, frames, labels)
        self.count += 1
        return fixture.write(self.tmp/f'p{self.count}', head, frames, labels)

    def refused(self, message, change, splits=contract.OPEN):
        with self.assertRaisesRegex(ValueError, message):
            load(self.package(change, SMALL), splits)


    def loaded(self):
        """A private copy of the unchanged fixture, read from disk once."""
        if Case.base is None:
            Case.base = load(self.package())
        x = Case.base.take(np.ones(len(Case.base), bool))
        x.own, x.shared = deepcopy(x.own), deepcopy(x.shared)
        return x


class Reader(Case):
    def test_public_fixture(self):
        x = load(self.package())
        self.assertEqual({r['split'] for r in x.meta}, set(contract.OPEN))
        self.assertTrue(x.manifest.synthetic)
        self.assertEqual(x.values.shape[1:], (2, len(fixture.NAMES)))
        self.assertEqual(x.grid.shape[1:], (2, 3, 12, 12))
        self.assertAlmostEqual(contract.weights(x.meta).sum(), 1.)

    def test_rejects_unknown_schema_and_subjects(self):
        self.refused('unknown package schema', lambda h, f, l: h.update(schema='aoe2.referee.unknown'))
        self.refused('unregistered feature schema', lambda h, f, l: h.update(schema='aoe2.referee.v4'))
        self.refused('unregistered feature schema', lambda h, f, l: h.update(schema='aoe2.referee.v2'))   # not a scene
        self.refused('grid layout', lambda h, f, l: h.update(grid_size=16))
        self.refused('registered schema', lambda h, f, l: h['feature_names'].__setitem__(1, h['feature_names'][0]))
        self.refused('unknown context', lambda h, f, l: f[0]['context']['map'].update(name='secret'))
        self.refused('each of two players', lambda h, f, l: f[0]['players'][0].update(hidden=1))
        self.refused('each of two players', lambda h, f, l: f[0]['players'].append(f[0]['players'][0]))
        self.refused('unknown manifest field', lambda h, f, l: h.pop('engine'))
        self.refused('unknown manifest field', lambda h, f, l: h.update(collector='x'))
        self.refused('unknown frame field', lambda h, f, l: f[0].update(status_code=200))
        self.refused('invalid label', lambda h, f, l: l[0].update(status_code=200))
        self.refused('input schema, window', lambda h, f, l: h.update(windows_s=[60, 300]))
        self.refused('context order', lambda h, f, l: f[0]['context']['players'].reverse())

    def test_only_registered_columns_engines_and_schemas(self):
        """No black list: any name but the registered one stops the package, harmless ones too."""
        for name in ('collector.status_code', 'stock.fodd', 'match_id', 'final_food', 'outcome'):
            self.refused('registered schema', lambda h, f, l: h['feature_names'].__setitem__(0, name))
        self.refused('registered schema', lambda h, f, l: h['grid_channels'].__setitem__(0, 'collector.status_code'))
        self.refused('unregistered feature schema', lambda h, f, l: h.update(feature_schema='synthetic.fixture.v2'))
        self.refused('another engine', lambda h, f, l: h['engine'].update(revision='0'*40))
        self.refused('other rules', lambda h, f, l: h['rule'].update(fingerprint='0'*64))
        self.refused('missing from the manifest', lambda h, f, l: h['controller']['versions'].pop())

    def test_formal_and_synthetic_entries_are_separate(self):
        folder = self.package(base=SMALL)
        for act in (contract.manifest, contract.load, lambda f: study.Study(f, study.load_plan(), self.tmp/'out')):
            with self.assertRaisesRegex(ValueError, 'fixture package is not accepted here'):
                act(folder)

        def disguise(h, f, l):
            h.update(purpose='data')
            for m in h['matches']:
                m['source'] = 'sim'
        fake = self.package(disguise, SMALL)
        with self.assertRaisesRegex(ValueError, 'unregistered feature schema'):
            contract.manifest(fake)
        with self.assertRaisesRegex(ValueError, 'data package is not accepted here'):
            contract.manifest(fake, synthetic=True)

    def test_swapped_rows_must_be_a_true_swap(self):
        i = fixture.NAMES.index('relative.asset.price')
        self.refused('disagrees with the two rows', lambda h, f, l: f[1]['players'][0]['values'].__setitem__(i, 7.))
        x = self.loaded()
        y = x.swapped()
        np.testing.assert_array_equal(x.values, y.values[:, ::-1])
        self.assertEqual([p[::-1] for p in x.own], y.own)

    def test_identity_and_outcome_names_are_never_inputs(self):
        words = {'match', 'family', 'split', 'seed', 'recording', 'hash', 'digest', 'outcome', 'winner', 'reason', 'label',
                 'final', 'future', 'side', 'seat', 'tick'}
        for profile in (schema.V1, fixture.PROFILE):
            for name in (*profile.names, *profile.channels):
                self.assertFalse(words.intersection(contract.words(name)), name)
            self.assertEqual({i for i, _ in profile.windows},
                             {i for i, n in enumerate(profile.names) if contract.window(n) is not None})
        with self.assertRaisesRegex(ValueError, 'forbidden'):
            contract.Fields(shared=('map.width', 'game.seed'))
        self.refused('match identity', lambda h, f, l: f[0]['context']['players'][0].update(civ=f[0]['family']))

    def test_trend_windows(self):
        self.assertEqual([contract.window(n) for n in ('stock.food', 'per_s_60.stock.food', 'per_s_300.relative.x', 'x_600_sec')],
                         [None, 60, 300, 600])
        for name in ('food_growth', 'food_rate_60s_300s', 'food_rate_120s'):
            with self.assertRaises(ValueError):
                contract.window(name)

        def early(h, f, l):
            f[0]['players'][0]['mask'][fixture.NAMES.index('per_s_60.asset.price')] = 1
        self.refused('more past than', early)

    def test_rejects_bad_numbers(self):
        for value, message in ((float('inf'), 'not a number'), (True, 'not finite'),
                               ('7', 'not finite'), (None, 'not finite'), (1e300, 'not finite')):
            def change(h, f, l):
                f[0]['players'][0]['values'][0] = value
                if value == float('inf'):
                    f[0]['players'][0]['values'][0] = 12345.5
                    f[0] = dump(f[0]).replace(b'12345.5', b'Infinity')
            with self.subTest(value=value), np.errstate(over='ignore'):
                self.refused(message, change)
        self.refused('feature row mask', lambda h, f, l: f[0]['players'][0]['mask'].__setitem__(0, 2))
        self.refused('grid rows', lambda h, f, l: f[0]['players'][0]['grid'][0].pop())

    def test_partition_and_evidence(self):
        def cross(h, f, l):
            h['matches'][0]['split'] = 'dev' if h['matches'][0]['split'] != 'dev' else 'train'
        self.refused('partition mismatch', cross)
        for split in ('dev', 'test'):
            self.refused('unknown game or partition',
                         lambda h, f, l: next(r for r in f if r['split'] == 'train').update(split=split))
        for k, what in (('recording', 'recording'), ('session', 'recorded session'), ('world', 'played game'),
                        ('match_id', 'game')):
            self.refused(f'the same {what} twice', lambda h, f, l: h['matches'][1].update({k: h['matches'][0][k]}))
        self.refused('one opening under two', lambda h, f, l: [m.update(opening=digest('same')) for m in h['matches']])
        self.refused('family list', lambda h, f, l: h.update(families=[]))
        self.refused('missing frames|records changed', lambda h, f, l: f.pop())
        self.refused('repeated or unordered frame', lambda h, f, l: f.insert(1, f[0]))
        folder = self.package(base=SMALL)
        raw = (folder/'manifest.json').read_bytes()
        with self.assertRaisesRegex(ValueError, 'manifest digest'):
            (folder/'manifest.json').write_bytes(raw.replace(b'"purpose":"fixture"', b'"purpose":"data"'))
            contract.manifest(folder, synthetic=True)
        folder = self.package(base=SMALL)
        with open(folder/'frames.jsonl.gz', 'ab') as f:
            f.write(b'\0')
        with self.assertRaisesRegex(ValueError, 'file digest mismatch'):
            load(folder)

    def test_labels(self):
        self.refused('contradictory', lambda h, f, l: l[0].update(outcome='win') or l[1].update(outcome='win'))
        self.refused('contradictory', lambda h, f, l: l[0].update(reason='score at time limit'))
        self.refused('missing label|each player', lambda h, f, l: l.pop(0))
        self.refused('duplicate label', lambda h, f, l: l[1].update(perspective=l[0]['perspective']))
        self.refused('another tick', lambda h, f, l: [r.update(end_tick=20) for r in l[:2]])

        def early(h, f, l):
            h['matches'][0]['end_tick'] = 20
            for r in l[:2]:
                r['end_tick'] = 20
        self.refused('after the result', early)

    def test_a_real_timeout_never_reaches_a_fit_as_a_win(self):
        """The label and reason say conquest. The engine evidence still says timeout without a winner."""
        def timeout(h, f, l):
            m, limit = h['matches'][0], fixture.LIMIT_S*fixture.HZ
            m['end_tick'] = limit
            for r in l[:2]:
                r.update(outcome='unresolved', reason='time_limit', end_tick=limit)
                r['evidence'].update(status='timeout', winners=[], engine_reason='timeout')

        def wrong(h, f, l):
            timeout(h, f, l)
            for r, outcome in zip(l, ('win', 'loss')):
                r.update(outcome=outcome, reason='conquest')

        def session(h, f, l):
            timeout(h, f, l)
            for r in l[:2]:
                r['evidence']['session'] = '0'*64
        good = load(self.package(timeout))
        match = good.manifest.raw['matches'][0]['match_id']
        self.assertEqual({int(t) for t, r in zip(good.target, good.meta) if r['match'] == match}, {-1})
        for change, message in ((wrong, 'contradictory label'), (session, 'another recording')):
            self.refused(message, change)
            run = study_of(self.package(change), study.fixture_plan(), self.tmp/'out')
            for act in (run.prepare, run.describe, run.fit):
                with self.assertRaisesRegex(ValueError, message):
                    act()
        self.assertFalse((self.tmp/'out').exists())

    def test_last_state_and_invalid_matches_are_dropped(self):
        def change(h, f, l):
            last = max(r['tick'] for r in f)
            train = [i for i, m in enumerate(h['matches']) if m['split'] == 'train']
            for i, status, winners, reason, outcome, label in (
                    (train[0], 'running', [], None, 'unresolved', 'recording_truncated'),
                    (train[1], 'win', [1], 'unknown', 'invalid', 'terminal_unverified')):
                for r in l[2*i:2*i+2]:
                    r['evidence'].update(status=status, winners=winners, engine_reason=reason)
                    r.update(outcome=outcome, reason=label)
                    if status == 'running':
                        r['end_tick'] = h['matches'][i]['end_tick'] = last
        x = load(self.package(change), ('train',))
        c = x.coverage['splits']['train']
        self.assertEqual(c['dropped'], dict(terminal=1, invalid=12))
        self.assertEqual(c['outcomes']['invalid'], 1)

    def test_unresolved_has_no_target_but_stays_in_coverage(self):
        x = load(self.package(), ('train',))
        c = x.coverage['splits']['train']
        self.assertEqual(c['outcomes']['unresolved'], 1)
        self.assertAlmostEqual(c['unresolved'], .5/8)
        self.assertTrue((x.target == -1).any())
        self.assertFalse((x.natural().target == -1).any())
        with self.assertRaisesRegex(ValueError, 'natural training frames'):
            inputs.fit_spec(x)
        with self.assertRaisesRegex(ValueError, 'natural outcome'):
            evaluate.losses(np.full((1, 3), 1/3), [-1])



class Sealed(Case):
    def setUp(self):
        super().setUp()
        self.study = registry.create(self.tmp/'registry')

    def holdout(self, name='sealed', **options):
        return fixture.write(self.tmp/name, *fixture.build(dict(test=3), minutes=1, seal=self.study.id, **options))

    def test_a_mixed_package_is_refused_from_its_manifest(self):
        mixed = fixture.write(self.tmp/'mixed', *fixture.build(dict(train=1, dev=1, calibration=1, test=1), minutes=1))
        with handoff.Watch(mixed) as watch:
            for splits in (contract.OPEN, ('train',), ('test',)):
                with self.assertRaisesRegex(ValueError, 'mixed package'):
                    load(mixed, splits)
            with self.assertRaisesRegex(ValueError, 'mixed package'):
                study_of(mixed, study.fixture_plan(), self.tmp/'out')
        self.assertEqual(watch.opened, [])

    def test_the_watch_sees_every_kind_of_open(self):
        folder = self.package(base=SMALL)
        with handoff.Watch(folder) as watch:
            load(folder)
        self.assertEqual(set(watch.opened), {'frames.jsonl.gz', 'labels.jsonl.gz'})
        with handoff.Watch(folder) as watch:
            (folder/'labels.jsonl.gz').read_bytes()
            with open(folder/'events.jsonl.gz', 'rb'):
                pass
            os.close(os.open(folder/'frames.jsonl.gz', os.O_RDONLY))
        self.assertEqual(watch.opened, ['labels.jsonl.gz', 'events.jsonl.gz', 'frames.jsonl.gz'])

    def test_no_row_is_opened_without_a_receipt(self):
        folder = self.holdout()
        m = contract.manifest(folder, synthetic=True)
        fields = dict(study=digest('s'), selected='linear-snapshot', package=digest('p'), synthetic=True, salt=m.salt,
                      games=registry.games(m.raw))
        forged = self.study.receipt(selection=digest('x'), **fields)
        with handoff.Watch(folder) as watch:
            for splits in (contract.OPEN, ('test',), ('train', 'test')):
                with self.assertRaisesRegex(ValueError, 'sealed'):
                    load(folder, splits)
            with self.assertRaisesRegex(ValueError, 'sealed'):
                load(folder, ('test',), registry=self.study)
            with self.assertRaisesRegex(ValueError, 'no holdout authorization'):
                load(folder, ('test',), registry=self.study, receipt=forged)
            with self.assertRaisesRegex(ValueError, 'sealed package'):
                study_of(folder, study.fixture_plan(), self.tmp/'out')
            receipt = self.study.authorize(selection=digest('one'), **fields)
            with self.assertRaisesRegex(ValueError, 'already spent'):
                self.study.authorize(selection=digest('two'), **fields)
        self.assertEqual(watch.opened, [])
        x = load(folder, ('test',), registry=self.study, receipt=receipt)
        self.assertEqual({r['split'] for r in x.meta}, {'test'})


class Inputs(Case):
    def test_identity_labels_and_time_do_not_reach_tensors(self):
        """Rewrite every identity and label. The tensors must not move by a bit."""
        def rename(h, f, l):
            for r in h['matches']:
                r.update({k: digest(r[k]) for k in ('match_id', 'recording', 'session', 'world', 'opening')})
                r['end_tick'] += 99 if r['end_tick'] < fixture.LIMIT_S*fixture.HZ else 0
            for r in f:
                r.update(match_id=digest(r['match_id']), sample_reason='event_before:battle', tick=r['tick']+3)
            for r in l:
                r.update(match_id=digest(r['match_id']))
                r['end_tick'] += 99 if r['reason'] == 'conquest' else 0
                r['evidence'].update({k: digest(r['evidence'][k]) for k in ('session', 'world')},
                                     winners=[3-k for k in r['evidence']['winners']])
                if r['outcome'] in ('win', 'loss'):
                    r['outcome'] = dict(win='loss', loss='win')[r['outcome']]
        a, b = self.loaded(), load(self.package(rename))
        spec = inputs.fit_spec(a.split('train').natural())
        self.assertEqual(digest(spec), digest(inputs.fit_spec(b.split('train').natural())))
        for view in inputs.VIEWS:
            x, y = inputs.encode(spec, a, view), inputs.encode(spec, b, view)
            self.assertEqual(set(x), {'values', 'mask', 'grid', 'grid_mask', 'shared', 'own'})
            for k in x:
                np.testing.assert_array_equal(x[k], y[k])

    def test_scaling_ignores_other_splits(self):
        def change(h, f, l):
            for r in f:
                if r['split'] != 'train':
                    r['players'][0]['values'][0] = 9999.
        a, b = (x.split('train').natural() for x in (self.loaded(), load(self.package(change))))
        self.assertEqual(digest(inputs.fit_spec(a)), digest(inputs.fit_spec(b)))

    def test_missing_is_not_zero(self):
        x = self.loaded()
        spec = inputs.fit_spec(x.split('train').natural())
        missing, zero = x.take(np.arange(len(x)) < 1), x.take(np.arange(len(x)) < 1)
        missing.mask[0, 0, 0], missing.values[0, 0, 0], zero.values[0, 0, 0] = 0, 0, 0
        a, b = inputs.encode(spec, missing, 'history'), inputs.encode(spec, zero, 'history')
        self.assertNotEqual((a['values'][0, 0, 0], a['mask'][0, 0, 0]), (b['values'][0, 0, 0], b['mask'][0, 0, 0]))
        missing.values[0, 0, 0] = 5.e6      # the placeholder is never read
        c = inputs.encode(spec, missing, 'history')
        for k in a:
            np.testing.assert_array_equal(a[k], c[k])

    def test_views_differ_only_in_trends(self):
        x = self.loaded()
        spec = inputs.fit_spec(x.split('train').natural())
        a, b = inputs.encode(spec, x, 'snapshot'), inputs.encode(spec, x, 'history')
        t = np.array(spec['trend'])
        self.assertEqual({k: v.shape for k, v in a.items()}, {k: v.shape for k, v in b.items()})
        np.testing.assert_array_equal(a['values'][:, :, ~t], b['values'][:, :, ~t])
        self.assertFalse(a['mask'][:, :, t].any() or a['values'][:, :, t].any())
        self.assertTrue(b['mask'][:, :, t].any())
        self.assertFalse(b['mask'][[r['tick'] == 0 for r in x.meta]][:, :, t].any())
        self.assertEqual(inputs.history_support(spec), [60, 300, 600])

    def test_excluded_features_reach_neither_view(self):
        x = self.loaded()
        train, j = x.split('train').natural(), x.manifest.names.index('stock.food')
        spec = inputs.fit_spec(train, ['stock.food'])
        x.values[:, :, j] = 1.e7
        for view in inputs.VIEWS:
            self.assertFalse(inputs.encode(spec, x, view)['mask'][:, :, j].any())
            self.assertFalse(any('stock.food' in r['unusual'] for r in inputs.novelty(spec, x, view)))
        with self.assertRaisesRegex(ValueError, 'not in the package'):
            inputs.fit_spec(train, ['absent'])

    def test_rare_context_is_not_a_family_fingerprint(self):
        alone = next(m['family'] for m in BASE[0]['matches'] if m['split'] == 'train')

        def change(h, f, l):
            for r in f:
                if r['family'] == alone:
                    r['context']['map']['width'] = 49
        x = load(self.package(change))
        spec = inputs.fit_spec(x.split('train').natural())
        self.assertEqual(dict(spec['vocab']['shared'])['map.width'], ['48'])
        new = inputs.novelty(spec, x, 'history')
        self.assertEqual([bool(r['unsupported']) for r in new],
                         [r['family'] == alone for r in x.meta])

    def test_out_of_range_numbers_are_named(self):
        x = self.loaded()
        spec = inputs.fit_spec(x.split('train').natural())
        self.assertFalse(any(r['unsupported'] for r in inputs.novelty(spec, x, 'history')))
        j = x.manifest.names.index('per_s_300.asset.price')
        i = next(i for i in range(len(x)) if x.mask[i, 0, j])
        x.values[i, 0, j] = 1.e6
        x.values[0, 0, x.manifest.names.index('stock.stone')] = 101.   # constant 100 in training
        self.assertIn('per_s_300.asset.price', inputs.novelty(spec, x, 'history')[i]['unusual'])
        self.assertNotIn('per_s_300.asset.price', inputs.novelty(spec, x, 'snapshot')[i]['unusual'])
        new = inputs.novelty(spec, x, 'snapshot')
        self.assertIn('stock.stone', new[0]['unusual'])
        # Sparse grids are normal: untouched training frames are never flagged.
        self.assertFalse(any(r['unusual'] for r, m in zip(new[1:], x.meta[1:]) if m['split'] == 'train'))


def rows(*families, frames=1):
    return [dict(family=f, match=f+'-m', split='dev', tick=0, hz=20) for f in families for _ in range(frames)]


class Scores(Case):
    def test_known_values(self):
        out = evaluate.losses([[.5, .25, .25]], [0])
        self.assertAlmostEqual(out['brier'][0], .375)
        self.assertAlmostEqual(out['log_loss'][0], log(2))
        np.testing.assert_allclose(evaluate.probabilities([[1000., 0., -1000.]]).sum(1), 1.)

    def test_families_not_frames_are_the_unit(self):
        meta = rows('a', frames=99)+rows('b')
        table = evaluate.by_family([1.]*99+[0.], meta)
        self.assertEqual({k: round(v, 9) for k, v in table.items()}, dict(a=1., b=0.))
        self.assertAlmostEqual(evaluate.interval(table)['mean'], .5)
        self.assertEqual(evaluate.interval(dict(a=1.)), dict(mean=1., families=1, low=None, high=None))
        self.assertEqual(evaluate.interval(table), evaluate.interval(table))

    def test_temperature(self):
        meta = rows(*map(str, range(10)))
        target = np.array([0]*7+[2]*3)
        logits = np.tile([8., -1000., 0.], (10, 1))
        t = evaluate.temperature(logits, target, meta)
        self.assertAlmostEqual(evaluate.probabilities(logits, t['temperature'])[0, 0], .7, places=3)
        self.assertLess(t['after'], t['before'])
        self.assertFalse(t['at_bound'])
        self.assertTrue(evaluate.temperature(logits, np.zeros(10, int), meta)['at_bound'])

    def test_reliability_reads_both_seats(self):
        out = evaluate.reliability([[.8, 0., .2]]*10, [0]*8+[2]*2, rows(*map(str, range(10))))
        self.assertTrue(all(v['ece'] < 1.e-9 for v in out.values()))
        self.assertAlmostEqual(sum(b['weight'] for b in out['win']['bins']), 1.)

    def test_contrast_needs_both_scores_and_the_same_openings(self):
        def report(a, b):
            return [dict(families=dict(log_loss=a, brier=b))]
        low, high = ({str(i): v+.01*i for i in range(20)} for v in (0., 1.))
        self.assertEqual(evaluate.contrast(report(low, low), report(high, high))['verdict'], 'better')
        self.assertEqual(evaluate.contrast(report(high, high), report(low, low))['verdict'], 'worse')
        self.assertEqual(evaluate.contrast(report(low, high), report(high, low))['verdict'], 'undetermined')
        with self.assertRaisesRegex(ValueError, 'different openings'):
            evaluate.contrast(report(low, low), report({'x': 1.}, {'x': 1.}))

    def test_strata_and_seat_bias(self):
        x = self.loaded()
        cuts = evaluate.bands(x.split('train').natural(), fixture.ANALYSIS)
        dev = x.split('dev').natural()
        report = evaluate.score(np.tile([1/3]*3, (len(dev), 1)), dev, cuts, draws=100)
        self.assertEqual(set(report['strata']), {'phase', 'map', 'opponent', 'seat', 'growth', 'collapse'})
        self.assertEqual(set(report['strata']['seat']), {'sorted-order', 'swapped-order'})
        self.assertIn('no-window', report['strata']['growth'])
        self.assertEqual(set(report['strata']['map']), {'48x48'})
        for groups in report['strata'].values():
            self.assertEqual(sum(g['frames'] for g in groups.values()), len(dev))
        flipped = evaluate.score(np.tile([1/3]*3, (len(dev), 1)), dev.swapped(), cuts, draws=100)
        self.assertAlmostEqual(report['first_seat_bias']['mean'], -flipped['first_seat_bias']['mean'])
        self.assertAlmostEqual(report['log_loss']['mean'], flipped['log_loss']['mean'])

    def test_prior_is_seat_neutral(self):
        p = inputs.prior(self.loaded().split('train').natural())
        self.assertAlmostEqual(sum(p), 1.)
        self.assertEqual(p[0], p[2])
        self.assertGreater(p[1], 0)


class Support(Case):
    """One rule decides who gets an answer, in training, comparison and prediction."""
    def test_unseen_policies_leave_no_frame_to_score(self):
        strange = fixture.write(self.tmp/'strange', *fixture.build(SIZES, policies=dict(dev=('gamma', 'delta'))))
        run = study_of(strange, study.fixture_plan(), self.tmp/'out')
        report = run.describe()
        self.assertEqual(report['holds'], [])
        self.assertEqual(report['warnings'], ['no-supported-prediction/dev', 'support-coverage/dev'])
        dev = report['support']['dev']
        self.assertEqual((dev['frames'], dev['refused'], dev['share'], dev['scorable']['share']), (72, 72, 0., 0.))
        self.assertEqual(dev['refused_by'], {'own.controller.version': 72})
        self.assertEqual({k: v['refused'] for k, v in dev['strata']['opponent'].items()},
                         {'fixed:delta vs fixed:gamma': 72})
        self.assertEqual(report['support']['calibration']['share'], 1.)

    def test_partial_support_is_counted_by_opening(self):
        x = self.loaded()
        spec = inputs.fit_spec(x.split('train').natural())
        dev = x.split('dev')
        lost = dev.meta[0]['family']
        for i, r in enumerate(dev.meta):
            if r['family'] == lost:
                dev.own[i] = [dict(dev.own[i][0], **{'controller.version': 'gamma'}), dev.own[i][1]]
        status, reasons = inputs.support(spec, dev, 'history')
        c = evaluate.coverage(dev, status, reasons, {})
        self.assertAlmostEqual(c['share'], 2/3)
        self.assertEqual(c['refused']+c['ok']+c['out_of_range'], c['frames'])
        plan = study.fixture_plan()
        self.assertEqual(study.unsupported('dev', c, plan), ['support-coverage/dev'])
        self.assertEqual(study.unsupported('dev', c, dict(plan, min_support=.6)), [])
        self.assertNotIn('gamma', inputs.scope(spec)['own.controller.version'])

    def test_a_training_frame_the_model_would_refuse_is_not_fitted(self):
        alone = next(m['family'] for m in BASE[0]['matches'] if m['split'] == 'train')

        def change(h, f, l):
            for r in f:
                if r['family'] == alone:
                    r['context']['map']['width'] = 49
        run = study_of(self.package(change), study.fixture_plan(), self.tmp/'out')
        train, _, reasons = run.prepare()
        self.assertNotIn(alone, {r['family'] for r in train.meta})
        self.assertEqual(reasons, ['support-coverage/train'])

    def test_calibration_counts_answered_openings_before_any_weight_is_read(self):
        folder = fixture.write(self.tmp/'thin', *stranger(SIZES, 'calibration'))
        need = dict(min_families=dict(train=2, dev=2, calibration=3, test=2), min_support=.6)
        run = study_of(folder, study.fixture_plan(**need), self.tmp/'out')
        report = run.describe()
        c = report['support']['calibration']
        self.assertEqual((c['frames'], c['refused'], c['matches']), (72, 24, 6))
        self.assertEqual([(p['families'], p['supported_families'], round(p['share'], 9)) for p in (c, c['scorable'])],
                         [(3, 2, round(2/3, 9))]*2)
        self.assertEqual((report['holds'], report['warnings']), ([], ['too-few-supported-openings/calibration']))
        with patch.object(study.Study, '_artifacts', side_effect=AssertionError('weights read')), \
                self.assertRaisesRegex(ValueError, '^calibration held: too-few-supported-openings/calibration$'):
            run.calibrate()
        # Two answered openings meet a minimum of two. Three complete ones meet three and miss four.
        self.assertEqual(study.unsupported('calibration', c, study.fixture_plan(min_support=.6)), [])
        whole = study_of(self.package(), study.fixture_plan(**need), self.tmp/'out').describe()
        self.assertEqual((whole['holds'], whole['warnings']), ([], []))
        four = study.fixture_plan(min_families=dict.fromkeys(contract.SPLITS, 4))
        for split in ('dev', 'calibration'):
            self.assertEqual(study.unsupported(split, whole['support'][split], four),
                             [f'too-few-supported-openings/{split}'])

    def test_only_answered_natural_fixed_minutes_add_an_opening(self):
        x, plan = self.loaded().split('calibration'), study.fixture_plan(min_families=dict.fromkeys(contract.SPLITS, 3))
        last = [r['family'] == x.meta[-1]['family'] for r in x.meta]

        def counted(examples, refused=()):
            status = ['unsupported' if i in refused else 'ok' for i in range(len(examples))]
            c = evaluate.coverage(examples, status, [['own.civ'] if s == 'unsupported' else [] for s in status], {})
            return c['supported_families'], c['scorable']['supported_families'], study.unsupported('calibration', c, plan)
        few = ['too-few-supported-openings/calibration']
        self.assertEqual(counted(x), (3, 3, []))
        # Both seat orders of an opening are one opening, in either row order.
        self.assertEqual(len({r['match'] for r in x.meta}), 6)
        self.assertEqual(counted(x.swapped()), (3, 3, []))
        self.assertEqual(counted(x.take(~np.array(last)))[:2], (2, 2))

        events = x.take(np.ones(len(x), bool))
        events.meta = [dict(r, reason='event_before:battle') if n else r for r, n in zip(x.meta, last)]
        self.assertEqual(counted(events), (3, 2, few))
        # The minute frames of the opening are refused and only its event frames are answered.
        half = [i for i, n in enumerate(last) if n][::2]
        mixed = x.take(np.ones(len(x), bool))
        mixed.meta = [dict(r, reason='event_after:battle') if n and i not in half else r
                      for i, (r, n) in enumerate(zip(x.meta, last))]
        self.assertEqual(counted(mixed, half)[:2], (3, 2))
        self.assertIn(*few, counted(mixed, half)[2])
        # A single answered fixed minute is enough for the count. The share still sees the rest.
        self.assertEqual(counted(x, [i for i, n in enumerate(last) if n][1:])[1:], (3, ['support-coverage/calibration']))

        endless = x.take(np.ones(len(x), bool))
        endless.target = np.where(last, -1, x.target)
        self.assertEqual(counted(endless), (3, 2, few))
        self.assertEqual(counted(x, range(len(x))),
                         (0, 0, ['no-supported-prediction/calibration', 'support-coverage/calibration']))

    def test_numbers_of_a_refused_opening_change_nothing(self):
        sizes, runs = dict(train=4, dev=3, calibration=3), {}
        for name, change in (('plain', lambda f, s: None), ('refused', outlier('refused')), ('fitted', outlier('fitted'))):
            folder = fixture.write(self.tmp/name, *stranger(sizes, 'train', change))
            runs[name] = study_of(folder, study.fixture_plan(min_support=.6), self.tmp/'out')
        frozen, shown = {}, {}
        for name, run in runs.items():
            train, spec, reasons = run.prepare()
            self.assertEqual((reasons, len(train), len({r['family'] for r in train.meta})), ([], 72, 3))
            self.assertTrue(np.isin(9.e6, run.data()['train'].values) == (name != 'plain'))
            parts = dict(train=train, **{s: run.data()[s] for s in ('dev', 'calibration')})
            frozen[name] = dict(spec=spec, prior=inputs.prior(train), cuts=evaluate.bands(train, run.plan['analysis']))
            shown[name] = {(s, v): (inputs.encode(spec, x, v), inputs.support(spec, x, v))
                           for s, x in parts.items() for v in inputs.VIEWS}
        self.assertEqual(digest(frozen['plain']), digest(frozen['refused']))
        for key, (x, judged) in shown['plain'].items():
            y, other = shown['refused'][key]
            self.assertEqual(judged, other)
            for k in x:
                np.testing.assert_array_equal(x[k], y[k])
        # The same numbers in one fitted frame do move the scale, the range and the inputs.
        a, b = (frozen[n]['spec'] for n in ('plain', 'fitted'))
        j = fixture.NAMES.index('stock.food')
        for part, i in (('values', j), ('grid', 0)):
            for k in ('mean', 'std', 'high'):
                self.assertGreater(b[part][k][i], a[part][k][i])
        self.assertEqual(a['vocab'], b['vocab'])
        self.assertGreater(np.abs(shown['plain']['dev', 'history'][0]['values']
                                  - shown['fitted']['dev', 'history'][0]['values'])[:, :, j].max(), .01)

    def test_a_number_only_refused_openings_show_was_never_seen(self):
        x = load(fixture.write(self.tmp/'p', *stranger(SIZES, 'train'))).split('train').natural()
        strange = np.array([p[0]['controller.version'] == 'gamma' for p in x.own])
        trend = [contract.window(n) == 600 for n in x.manifest.names]
        x.mask[np.ix_(~strange, [0, 1], trend)] = False
        self.assertTrue(x.mask[:, :, trend].any())
        self.assertEqual(inputs.history_support(inputs.fit_spec(x)), [60, 300])

    def test_the_vocabulary_rests_on_fitted_openings_only(self):
        """A shares one value with B and another with nobody. Refusing A leaves B alone with the shared one."""
        x = self.loaded().split('train').natural()
        a, b = sorted({r['family'] for r in x.meta})[:2]
        for i, r in enumerate(x.meta):
            if r['family'] in (a, b):
                x.own[i] = [dict(p, civ='shared', **({'controller.version': 'gamma'} if r['family'] == a else {}))
                            for p in x.own[i]]
        spec = inputs.fit_spec(x)
        self.assertEqual(inputs.scope(spec)['own.civ'], ['generic'])
        kept = [s != inputs.REFUSED for s in inputs.support(spec, x, 'history')[0]]
        self.assertEqual(kept, [r['family'] not in (a, b) for r in x.meta])
        self.assertEqual(digest(spec), digest(inputs.fit_spec(x.take(np.array(kept)))))

    def test_training_without_one_answer_is_held(self):
        widths = {}

        def change(h, f, l):
            for r in f:
                if r['split'] == 'train':
                    r['context']['map']['width'] = widths.setdefault(r['family'], 50+len(widths))
        run = study_of(self.package(change), study.fixture_plan(), self.tmp/'out')
        report = run.describe()
        self.assertEqual(report['support']['train']['refused'], report['support']['train']['frames'])
        self.assertLessEqual({'no-supported-prediction/train', 'support-coverage/train', 'no-observed-history/60s'},
                             set(report['holds']))
        json.dumps(report, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'fit held'):
            run.fit()
        self.assertFalse((self.tmp/'out').exists())

    def test_fixed_minutes_and_event_frames_are_counted_apart(self):
        x = self.loaded().split('dev')
        for r, reason in zip(x.meta, ('event_before:battle', 'event_after:age_up+event_before:battle',
                                      'event_after:battle+minute')):
            r['reason'] = reason
        self.assertEqual(evaluate.on_schedule(x)[:4].tolist(), [False, False, True, True])
        c = evaluate.coverage(x, ['ok']*len(x), [[]]*len(x), {})
        self.assertEqual({k: v['frames'] for k, v in c['strata']['sampling'].items()},
                         {'event_before': 1, 'event_after+event_before': 1, 'scheduled': len(x)-2})
        self.assertEqual(c['scorable']['frames'], c['natural']['frames']-int((x.target[:2] >= 0).sum()))


class Draws(Case):
    """A draw counts as learned only if its opening was really fitted."""
    @staticmethod
    def drawn(strange):
        """The public fixture, whose one drawn training opening may play a policy nobody else uses."""
        head, frames, labels = deepcopy(BASE)
        ends = {r['match_id']: r['outcome'] for r in labels}
        family = {m['family'] for m in head['matches'] if m['split'] == 'train' and ends[m['match_id']] == 'draw'}
        assert len(family) == 1
        if strange:
            head['controller']['versions'].append(dict(version='gamma', type='fixed'))
            for f in frames:
                if f['family'] in family:
                    f['context']['players'][0]['controller']['version'] = 'gamma'
        return head, frames, labels

    def test_only_a_fitted_draw_supports_the_draw_probability(self):
        found = {}
        for strange in (False, True):
            run = study_of(fixture.write(self.tmp/str(strange), *self.drawn(strange)),
                           study.fixture_plan(min_support=.6), self.tmp/'out')
            train, spec, reasons = run.prepare()
            self.assertEqual(reasons, [])
            found[strange] = run.binding(train), run.describe(), inputs.prior(train)
        for strange, (bound, report, prior) in found.items():
            coverage = bound['coverage']
            self.assertEqual(coverage['draw_families'], 1)      # recorded either way
            self.assertEqual(coverage['fitted']['draw_families'], int(not strange))
            self.assertIs(evaluate.draw_support(bound), not strange)
            self.assertEqual(any('draw' in w for w in report['warnings']), strange)
        self.assertEqual(found[True][0]['coverage']['fitted']['families'], 7)
        # The prior always came from the fitted frames and is unchanged.
        self.assertEqual(found[True][2], [(1-1/10)/2, 1/10, (1-1/10)/2])
        old = deepcopy(found[False][0])
        del old['coverage']['fitted']
        self.assertIsNone(evaluate.draw_support(old))       # an older model proves neither


class Formal(Case):
    """What a planned fit needs beyond a fit that could run."""
    def formal(self, package, folder='out', families=2, holds=(), **changes):
        """The same study as the formal entry would see it, with a finished collection."""
        run = study_of(package, study.fixture_plan(**changes), self.tmp/folder)
        run.data()      # read as the public package it is
        object.__setattr__(run.manifest, 'synthetic', False)
        # The invented profile is not registered, so nothing real could match it. Here this code can.
        self.enterContext(patch.object(readiness, 'current', lambda manifest: manifest.identity()))
        run.collection = dict(study='s', holds=list(holds), counts={}, heads=dict(q=dict(holds=['x'])), sealed_schedule=dict(
            engine=fixture.BUILD, salt=fixture.SALT, families=[f'opening-{i}' for i in range(families)], games=2*families, role='', controllers=[], diagnostic={}))
        return run

    def reasons(self, *args, **options):
        report = self.formal(*args, **options).describe()['formal']
        self.assertEqual(report['ready'], not report['reasons'])
        return report['reasons']

    def test_the_complete_case_is_ready_and_each_gap_is_named(self):
        package = self.package()
        self.assertEqual(self.reasons(package), [])
        self.assertEqual(self.reasons(package, holds=['missing-games/dev']), ['collection/missing-games/dev'])
        self.assertEqual(self.reasons(package, families=1), ['too-few-planned-openings/test'])
        run = self.formal(package)
        run.collection['purpose'] = 'reference-pilot'       # a diagnosis never fits, however large it is
        with self.assertRaisesRegex(ValueError, 'fit held: pilot-plan-never-fits$'):
            run.fit()
        run = self.formal(package)
        run.collection['sealed_schedule'] = None
        self.assertEqual(run.describe()['formal']['reasons'], ['no-frozen-sealed-schedule'])
        run.collection = None
        self.assertEqual(run.describe()['formal']['reasons'], ['no-collection-proof'])
        self.assertIn('synthetic-data', study_of(package, study.fixture_plan(), self.tmp/'out').describe()['formal']['reasons'])

    def test_a_package_that_no_sealed_export_could_match_is_not_fitted(self):
        run = self.formal(self.package())
        made = run.manifest.identity()
        self.assertIsNone(run.describe()['formal']['versions']['advice'])
        newer = dict(made['producer'], files={'fixture.py': digest('newer'), 'more.py': digest('more')})
        for change, schedule, advice in ((dict(producer=newer), {}, 'Collect the same recordings again'),
                                         (dict(engine=dict(made['engine'], build=digest('newer'))), {}, 'plan a new study'),
                                         ({}, dict(engine=digest('newer')), 'frozen for this very study'),
                                         ({}, dict(salt='newer'), 'frozen for this very study')):
            with self.subTest(change=change, schedule=schedule), \
                    patch.object(readiness, 'current', lambda manifest: dict(made, **change)), \
                    patch.dict(run.collection['sealed_schedule'], schedule):
                name = next(iter(change), 'schedule')
                report = run.describe()['formal']
                self.assertEqual((report['ready'], report['reasons']), (False, [f'outdated-package/{name}']))
                versions = report['versions']
                self.assertEqual((versions['outdated'], versions['model']), ([name], store.code_id()))
                self.assertEqual(versions['producer']['changed'], ['fixture.py', 'more.py']*(name == 'producer'))
                with self.assertRaisesRegex(ValueError, f'^fit held: outdated-package/{name}[.] .*{advice}'):
                    run.fit()
        self.assertFalse((self.tmp/'out').exists())

    def test_a_short_dev_or_calibration_split_stops_the_planned_fit(self):
        for split in ('dev', 'calibration'):
            folder = fixture.write(self.tmp/split, *stranger(SIZES, split))
            need = dict(min_families=dict(dict.fromkeys(contract.SPLITS, 2), **{split: 3}), min_support=.6)
            run = self.formal(folder, split+'-out', **need)
            report = run.describe()
            self.assertEqual((report['holds'], report['warnings']), ([], [f'too-few-supported-openings/{split}']))
            self.assertEqual(report['formal']['reasons'], [f'too-few-supported-openings/{split}'])
            with self.assertRaisesRegex(ValueError, f'^fit held: too-few-supported-openings/{split}$'):
                run.fit()
            self.assertFalse((self.tmp/(split+'-out')).exists())

    def test_the_report_counts_openings_policies_and_windows(self):
        run = self.formal(fixture.write(self.tmp/'p', *stranger(SIZES, 'dev')), min_support=.6)
        report = run.describe()['formal']
        self.assertEqual({s: (g['need'], g['families'], g['supported_families']) for s, g in report['gates'].items()},
                         dict(train=(2, 8, 8), dev=(2, 3, 2), calibration=(2, 3, 3)))
        self.assertEqual(report['policies']['dev'], dict(known=dict(alpha=3, beta=3), unknown=dict(gamma=1)))
        self.assertEqual(report['policies']['train']['unknown'], {})
        self.assertEqual(report['history_openings']['train'], {'60s': 8, '300s': 8, '600s': 8})
        # Another head's verdict is shown and changes nothing here.
        self.assertEqual((report['other_heads'], report['ready']), (dict(q=['x']), True))
        text = json.dumps(report, allow_nan=False)
        for word in ('"win"', '"loss"', 'win_rate', 'brier', 'log_loss'):
            self.assertNotIn(word, text)

    def test_default_minimums_are_unchanged(self):
        p = study.load_plan()
        self.assertEqual((p['min_families'], p['min_support'], p['max_unresolved']),
                         (dict(train=100, dev=40, calibration=40, test=40), .9, .1))

    def test_authorization_takes_exactly_the_frozen_sealed_games(self):
        jobs = [dict(seed=n, family=f'opening-{n}', salt='s', reverse=r) for n in (1, 2) for r in (False, True)]
        plan = dict(schema=tasks.SCHEDULE, games=4, jobs=[dict(task=digest(j), job=j, expected=j) for j in jobs])
        ledger = dict(sealed_schedule=plan)
        readiness.check_sealed(ledger, deepcopy(plan))
        for bad in (dict(plan, jobs=plan['jobs'][:3]), dict(plan, jobs=plan['jobs'][::-1]), dict(plan, games=5)):
            with self.assertRaisesRegex(ValueError, 'differ from the frozen schedule'):
                readiness.check_sealed(ledger, bad)
        with self.assertRaisesRegex(ValueError, 'names no schedule'):
            readiness.check_sealed(ledger, None)
        for none in (None, dict(sealed_schedule=None)):
            with self.assertRaisesRegex(ValueError, 'sealed schedule is needed'):
                readiness.check_sealed(none, plan)
        # The exported package holds the authorized recording of every task.
        receipt = dict(tasks=[[str(i), digest(j)] for i, j in enumerate(jobs)])
        matches = [dict(recording=str(i), family=j['family'], seed=j['seed']) for i, j in enumerate(jobs)]
        readiness.check_exported(ledger, receipt, matches)
        for bad, message in ((matches[:3], 'frozen schedule'), ([dict(matches[0], seed=2), *matches[1:]], 'another task')):
            with self.assertRaisesRegex(ValueError, message):
                readiness.check_exported(ledger, receipt, bad)


class Bound(Case):
    """Models and selections carry the frozen proof. Those from before it are named as such and never upgraded."""
    def test_an_older_model_or_comparison_is_refused_by_name(self):
        run = study_of(self.package(), study.fixture_plan(seeds=[0]), self.tmp/'out')
        train = run.training()[0]
        bound = run.binding(train)
        self.assertIsNone(bound['proof'])
        made = dict(architecture='linear', view='snapshot', seed=0, trained=dict(epochs=run.plan['epochs']))
        old = {k: v for k, v in bound.items() if k != 'proof'}
        other = dict(bound, proof=dict(study='a', collection='b', schedule='c'))
        for binding, message in ((old, 'older model without a frozen proof'), (other, 'model belongs to other data'),
                                 (bound, None)):
            path = run._folder('linear', 'snapshot', 0)/'model.json.gz'
            path.unlink(missing_ok=True)
            store.write(path, dict(made, binding=binding))
            if message is None:
                self.assertEqual(len(run._artifacts('linear', 'snapshot', 'model.json.gz')), 1)
                continue
            with self.assertRaisesRegex(ValueError, message):
                run._artifacts('linear', 'snapshot', 'model.json.gz')
        path = run.root/'compare.json.gz'
        for schema_name, proof, message in (('aoe2.referee.compare.v2', None, 'older comparison without a frozen proof'),
                                            (study.COMPARE, other['proof'], 'comparison belongs to another study')):
            path.unlink(missing_ok=True)
            store.write(path, dict(schema=schema_name, study=run.id, proof=proof, selected='linear-snapshot'))
            with self.assertRaisesRegex(ValueError, message):
                run._selection()

    def test_a_formal_stage_without_its_collection_is_refused(self):
        run = study_of(self.package(), study.fixture_plan(), self.tmp/'out')
        run.data()
        object.__setattr__(run.manifest, 'synthetic', False)
        with self.assertRaisesRegex(ValueError, 'formal stages need the collection'):
            run._artifacts('linear', 'snapshot', 'model.json.gz')


class Files(Case):
    def test_artifacts_are_immutable(self):
        path = self.tmp/'a.json.gz'
        store.write(path, dict(a=1))
        store.write(path, dict(a=1))
        with self.assertRaisesRegex(ValueError, 'digest'):
            store.write(path, dict(a=2))
        self.assertEqual(store.read(path), dict(a=1))

    def test_plan_holds_until_data_and_analysis_exist(self):
        run = study_of(self.package(), study.load_plan(), self.tmp/'out')
        reasons = run.describe()['holds']
        self.assertFalse(any('analysis' in r for r in reasons))
        self.assertIn('too-few-openings/train', reasons)
        self.assertIn('excluded-feature-missing/position.base.x', reasons)
        for analysis in (None, dict(growth='per_s_300.asset.price', collapse='per_s_60.absent')):
            plan = dict(study.load_plan(), analysis=analysis)
            self.assertIn('analysis-feature-missing/collapse',
                          study_of(self.package(), plan, self.tmp/'out').describe()['holds'])
        self.assertEqual(study_of(self.package(), study.fixture_plan(), self.tmp/'out').describe()['holds'], [])
        self.assertFalse((self.tmp/'out').exists())

    def test_command_line_guards_training(self):
        for stage in ('fit', 'acceptance'):
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                cli.main([stage, str(self.tmp/'none')])
            self.assertIn('--confirm-training', err.getvalue())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['inspect', str(self.package()), '--synthetic', '--out', str(self.tmp/'out')]), 1)
        with self.assertRaisesRegex(ValueError, 'not accepted here'):
            cli.main(['inspect', str(self.package()), '--out', str(self.tmp/'out')])

    def test_nothing_else_uses_the_referee(self):
        own = {ROOT/'tools'/'referee_value.py', ROOT/'tools'/'referee_sealed_host.py',
               *(ROOT/'training'/'referee_value').glob('*'), *(ROOT/'tests').glob('test_referee_*.py')}
        # Match only these existing offline operations. A new reference in the same file
        # must still fail, including a player importing the diagnostic CLI indirectly.
        offline = {
            'tools/loop_open_study.py': {'from training.referee_value import study as referee'},
            'tests/test_open_study.py': {
                "need = json.loads((ROOT/'training/referee_value/plan-v2.json').read_bytes())['min_families']"},
            'tests/test_open_migration.py': {'from training.referee_value import readiness'},
            'rolling/snapshot.py': {
                "plan = json.loads((Path(__file__).resolve().parents[1]/'training/referee_value/plan-v2.json').read_bytes())"},
            'tools/loop_open_transfer.py': {
                'from training.referee_value.study import load_plan',
                "referee=dict(found['heads']['referee'], device=load_plan()['device'], command='tools/referee_value.py'))"},
            'referee_trends/__init__.py': {
                "PLAN = Path(__file__).resolve().parents[1]/'training/referee_value/plan-v2.json'"},
            'referee_trends/trial.py': {'from training.referee_value import store'},
            'referee_trends/checkpoints.py': {'from training.referee_value import store'},
            'referee_trends/experiment.py': {
                'from training.referee_value import contract, evaluate, inputs',
                'from training.referee_value import learner, model',
                'from training.referee_value import learner',
                'from training.referee_value import model'},
            'referee_trends/synthetic.py': {
                'from training.referee_value import contract, evaluate, fixture, inputs, model'},
        }
        names = subprocess.run(['git', 'ls-files', '*.py', '*.per', '*.xs', '*.ipynb', '*.cjs'], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertGreater(len(names), 100)
        users = []
        for n in names:
            path = ROOT/n
            if path in own or not path.is_file():
                continue
            lines = {line.strip() for line in path.read_text(encoding='utf8', errors='replace').splitlines()
                     if re.search(r'referee[_-](value|trends)', line)}
            if lines - offline.get(n, set()):
                users.append(n)
        self.assertEqual(users, [])

    def test_reading_needs_neither_torch_nor_the_simulator(self):
        code = ('import sys, tools.referee_value; '
                'print(sorted({m.split(".")[0] for m in sys.modules} & {"torch", "sim"}))')
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), '[]')


if __name__ == '__main__':
    unittest.main()
