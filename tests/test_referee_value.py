"""aoe2.referee.v1 reader, input whitelist and scores on invented data. No PyTorch, match or fit."""
from copy import deepcopy
import io
from contextlib import redirect_stderr, redirect_stdout
from math import log
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import referee_value as cli
from training.loop.protocol import digest, encode as dump
from training.referee_value import contract, evaluate, fixture, inputs, store, study

ROOT = Path(__file__).resolve().parents[1]
SIZES = dict(train=8, dev=3, calibration=3, test=3)
BASE = fixture.build(SIZES)
SMALL = fixture.build(dict(train=1, dev=1, calibration=1, test=1), minutes=1)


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
            contract.load(self.package(change, SMALL), splits)


    def loaded(self):
        """A private copy of the unchanged fixture, read from disk once."""
        if Case.base is None:
            Case.base = contract.load(self.package())
        x = Case.base.take(np.ones(len(Case.base), bool))
        x.own, x.shared = deepcopy(x.own), deepcopy(x.shared)
        return x


class Reader(Case):
    def test_public_fixture(self):
        x = contract.load(self.package())
        self.assertEqual({r['split'] for r in x.meta}, set(contract.OPEN))
        self.assertTrue(x.manifest.synthetic)
        self.assertEqual(x.values.shape[1:], (2, len(fixture.NAMES)))
        self.assertEqual(x.grid.shape[1:], (2, 3, 12, 12))
        self.assertAlmostEqual(contract.weights(x.meta).sum(), 1.)

    def test_rejects_unknown_schema_and_subjects(self):
        self.refused('unknown package schema', lambda h, f, l: h.update(schema='aoe2.referee.v2'))
        self.refused('grid size', lambda h, f, l: h.update(grid_size=16))
        self.refused('unique names', lambda h, f, l: h['feature_names'].__setitem__(1, h['feature_names'][0]))
        self.refused('undeclared context category',
                     lambda h, f, l: f[0]['context']['map'].update(name='secret'))
        self.refused('whitelist', lambda h, f, l: f[0]['players'][0].update(hidden=1))
        self.refused('only 1v1', lambda h, f, l: f[0]['players'].append(f[0]['players'][0]))
        self.refused('manifest lacks engine', lambda h, f, l: h.pop('engine'))
        self.refused('trend windows', lambda h, f, l: h.update(windows_s=[60, 300]))
        self.refused('context order', lambda h, f, l: f[0]['context']['players'].reverse())

    def test_swapped_rows_must_be_a_true_swap(self):
        i = fixture.NAMES.index('relative.asset.price')
        self.refused('disagrees with the two rows', lambda h, f, l: f[1]['players'][0]['values'].__setitem__(i, 7.))
        x = self.loaded()
        y = x.swapped()
        np.testing.assert_array_equal(x.values, y.values[:, ::-1])
        self.assertEqual([p[::-1] for p in x.own], y.own)

    def test_identity_and_outcome_names_are_never_inputs(self):
        for name in ('match_id', 'family', 'split', 'seed', 'recording_hash', 'end_reason', 'final_food', 'outcome'):
            self.refused('identity or outcome', lambda h, f, l: h['feature_names'].__setitem__(0, name))
        with self.assertRaisesRegex(ValueError, 'forbidden'):
            contract.Fields(shared=('map.width', 'game.seed'))
        self.refused('match identity', lambda h, f, l: f[0]['context']['rules'].update(victory=f[0]['family']))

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
        for value, message in ((float('inf'), 'non-finite'), (True, 'numbers and categories'),
                               ('7', 'wrong shape or type'), (None, 'wrong shape or type'), (1e300, 'not finite')):
            def change(h, f, l):
                f[0]['players'][0]['values'][0] = value
                if value == float('inf'):
                    f[0]['players'][0]['values'][0] = 12345.5
                    f[0] = dump(f[0]).replace(b'12345.5', b'Infinity')
            with self.subTest(value=value), np.errstate(over='ignore'):
                self.refused(message, change)
        self.refused('must be 0 or 1', lambda h, f, l: f[0]['players'][0]['mask'].__setitem__(0, 2))
        self.refused('ragged|wrong shape', lambda h, f, l: f[0]['players'][0]['grid'][0].pop())

    def test_partition_and_evidence(self):
        def cross(h, f, l):
            h['matches'][0]['split'] = 'dev' if h['matches'][0]['split'] != 'dev' else 'train'
        self.refused('crosses splits', cross)
        self.refused('crosses splits', lambda h, f, l: next(r for r in f if r['split'] == 'train').update(split='dev'))
        self.refused('crosses splits', lambda h, f, l: next(r for r in f if r['split'] == 'train').update(split='test'))
        for k in ('recording', 'session', 'world', 'match_id'):
            self.refused('reused '+k, lambda h, f, l: h['matches'][1].update({k: h['matches'][0][k]}))
        self.refused('one opening under two', lambda h, f, l: [m.update(opening='same') for m in h['matches']])
        self.refused('family list', lambda h, f, l: h.update(families=[]))
        self.refused('missing or extra frames', lambda h, f, l: f.pop())
        self.refused('duplicate frame', lambda h, f, l: f.insert(1, f[0]))
        raw = (self.package(base=SMALL)/'manifest.json').read_bytes()
        with self.assertRaisesRegex(ValueError, 'manifest digest'):
            contract.parse_manifest(raw.replace(b'"purpose":"fixture"', b'"purpose":"data"'))
        folder = self.package(base=SMALL)
        with open(folder/'frames.jsonl.gz', 'ab') as f:
            f.write(b'\0')
        with self.assertRaisesRegex(ValueError, 'differs from the manifest'):
            contract.load(folder)

    def test_labels(self):
        self.refused('contradictory', lambda h, f, l: l[0].update(outcome='win') or l[1].update(outcome='win'))
        self.refused('clock or score', lambda h, f, l: l[0].update(reason='score at time limit'))
        self.refused('missing or extra labels', lambda h, f, l: l.pop(0))
        self.refused('duplicate label', lambda h, f, l: l[1].update(perspective=l[0]['perspective']))
        self.refused('after the end', lambda h, f, l: [r.update(end_tick=20) for r in l[:2]])

    def test_final_state_and_invalid_matches_are_dropped(self):
        def change(h, f, l):
            last = max(r['tick'] for r in f)
            train = {m['match_id'] for m in h['matches'] if m['split'] == 'train'}
            l = [r for r in l if r['match_id'] in train]
            for r in l[:2]:
                r['end_tick'] = last
            for r in l[2:4]:
                r.update(outcome='invalid', reason='engine-error')
        x = contract.load(self.package(change), ('train',))
        c = x.coverage['splits']['train']
        self.assertEqual(c['dropped'], dict(terminal=1, invalid=12))
        self.assertEqual(c['outcomes']['invalid'], 1)

    def test_unresolved_has_no_target_but_stays_in_coverage(self):
        x = contract.load(self.package(), ('train',))
        c = x.coverage['splits']['train']
        self.assertEqual(c['outcomes']['unresolved'], 1)
        self.assertAlmostEqual(c['unresolved'], .5/8)
        self.assertTrue((x.target == -1).any())
        self.assertFalse((x.natural().target == -1).any())
        with self.assertRaisesRegex(ValueError, 'natural training frames'):
            inputs.fit_spec(x)
        with self.assertRaisesRegex(ValueError, 'natural outcome'):
            evaluate.losses(np.full((1, 3), 1/3), [-1])

    def test_sealed_split_is_not_decoded_by_default(self):
        def poison(h, f, l):
            sealed = {m['match_id'] for m in h['matches'] if m['split'] == 'test'}
            for rows, extra in ((f, b'"split":"test",'), (l, b'')):
                for i, r in enumerate(rows):
                    if r['match_id'] in sealed:
                        rows[i] = b'{"match_id":"'+r['match_id'].encode()+b'",'+extra+b' NOT JSON'
        folder = self.package(poison, SMALL)
        x = contract.load(folder)
        self.assertEqual(x.coverage['undecoded_frames'], dict(test=4))
        self.assertNotIn('test', x.coverage['splits'])
        receipt = dict(package=x.manifest.id, selection='s')
        for bad in (None, {}, dict(receipt, package='other'), dict(receipt, selection='')):
            with self.assertRaisesRegex(ValueError, 'sealed'):
                contract.load(folder, ('test',), receipt=bad)
        with self.assertRaises(ValueError):   # proves the poisoned lines would have failed
            contract.load(folder, ('test',), receipt=receipt)


class Inputs(Case):
    def test_identity_labels_and_time_do_not_reach_tensors(self):
        """Rewrite every identity and label. The tensors must not move by a bit."""
        def rename(h, f, l):
            for r in h['matches']:
                r.update({k: 'm-'+r[k] for k in ('match_id', 'recording', 'session', 'world', 'opening')}, seed=5)
            for r in f:
                r.update(match_id='m-'+r['match_id'], sample_reason='event_before:battle', tick=r['tick']+3,
                         event='town-center-lost')
            for r in l:
                r.update(match_id='m-'+r['match_id'], end_tick=r['end_tick']+99, evidence=dict(winners=[1]))
                if r['outcome'] in ('win', 'loss'):
                    r['outcome'] = dict(win='loss', loss='win')[r['outcome']]
        a, b = self.loaded(), contract.load(self.package(rename))
        self.assertEqual(b.coverage['ignored']['frame'], ['event'])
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
        a, b = (x.split('train').natural() for x in (self.loaded(), contract.load(self.package(change))))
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
        x = contract.load(self.package(change))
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


class Files(Case):
    def test_artifacts_are_immutable(self):
        path = self.tmp/'a.json.gz'
        store.write(path, dict(a=1))
        store.write(path, dict(a=1))
        with self.assertRaisesRegex(ValueError, 'digest'):
            store.write(path, dict(a=2))
        self.assertEqual(store.read(path), dict(a=1))

    def test_plan_holds_until_data_and_analysis_exist(self):
        run = study.Study(self.package(), study.load_plan(), self.tmp/'out')
        reasons = run.describe()['holds']
        self.assertFalse(any('analysis' in r for r in reasons))
        self.assertIn('too-few-openings/train', reasons)
        self.assertIn('excluded-feature-missing/position.base.x', reasons)
        for analysis in (None, dict(growth='per_s_300.asset.price', collapse='per_s_60.absent')):
            plan = dict(study.load_plan(), analysis=analysis)
            self.assertIn('analysis-feature-missing/collapse',
                          study.Study(self.package(), plan, self.tmp/'out').describe()['holds'])
        self.assertEqual(study.Study(self.package(), study.fixture_plan(), self.tmp/'out').describe()['holds'], [])
        self.assertFalse((self.tmp/'out').exists())

    def test_command_line_guards_training(self):
        for stage in ('fit', 'acceptance'):
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                cli.main([stage, str(self.tmp/'none')])
            self.assertIn('--confirm-training', err.getvalue())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['inspect', str(self.package()), '--out', str(self.tmp/'out')]), 1)

    def test_nothing_else_uses_the_referee(self):
        own = {ROOT/'tools'/'referee_value.py', *(ROOT/'training'/'referee_value').glob('*'),
               *(ROOT/'tests').glob('test_referee_value*.py')}
        names = subprocess.run(['git', 'ls-files', '*.py', '*.per', '*.xs', '*.ipynb', '*.cjs'], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertGreater(len(names), 100)
        users = [n for n in names if ROOT/n not in own and (ROOT/n).is_file()
                 and re.search(rb'referee[_-]value', (ROOT/n).read_bytes())]
        self.assertEqual(users, [])

    def test_reading_needs_neither_torch_nor_the_simulator(self):
        code = ('import sys, tools.referee_value; '
                'print(sorted({m.split(".")[0] for m in sys.modules} & {"torch", "sim"}))')
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), '[]')


if __name__ == '__main__':
    unittest.main()
