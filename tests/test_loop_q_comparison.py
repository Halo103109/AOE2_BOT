"""Which interventions may teach Q. Hand-written receipts, then real public games on the pinned engine.

No optimizer runs. Passing the numeric admission here is software evidence only: the openings are
staged, the demonstrator is not a qualified teacher, and the engine never grants training rights.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import loop_comparison
from loop_cases import SIM, executed, micro, scenario
import test_loop_q_coverage as cover
import test_loop_q_integrity as integrity
from training.loop import archive, comparison, data, evaluation, shards
from training.loop import sim_evidence as bridge
from training.loop.branches import LEGACY_EXECUTION, intervene, q_support
from training.loop.experiment import Experiment
from training.loop.protocol import digest
from training.loop.rewards import terminal

ENGINE = os.environ.get('AOE2_SIM_EVIDENCE_ROOT')
TORCH = unittest.skipUnless(find_spec('torch'), 'install torch to test the offline learner')
BOOT = ("import sys; from pathlib import Path; engine, bot, out, part = sys.argv[1:]; "
        "sys.path[:0] = [engine, bot]; sys.path.append(bot+'/tests'); "
        "import loop_comparison; loop_comparison.record(Path(out), part)")
group, dataset = cover.group, cover.dataset


def verdict(rows):
    """Through the ordinary builder, so rows, audit and counts must all agree."""
    ds = dataset(rows, split=rows[0]['split'])
    found, stats = ds['audits'][0]['comparison'], data.validate(ds)
    assert [r['action'] for r in ds['rows']] == found['actions'] and stats['samples'] == len(found['actions'])
    assert stats[found['status']] == 1
    return found


def window(row, *turns, **change):
    """Receipts of several turns. A turn is (orders, bought) or (orders, bought, notes)."""
    turns = [(*t, [])[:3] for t in turns]
    rows = [[6*i, digest(['issued', o]), digest([[b, 'train', [0, 10, 0, 0]]] if b else []), n]
            for i, (o, b, n) in enumerate(turns)]
    paid = [[r[0], b] for r, (_, b, _) in zip(rows, turns) if b]
    n, bad = len(rows), sum('rejected-order' in t[2] for t in turns)
    return dict(executed(row), submitted=n, accepted=n-bad, rejected=bad, turns=rows,
                accepted_digest=digest(['accepted', n-bad] if n > bad else []), paid=len(paid), charged=len(paid),
                paid_digest=digest(paid), line_paid=len(paid), line_paid_digest=digest(paid), **change)


def legacy(ds):
    """The shape written before this rule: totals only, no verdict, one row for every ended sibling."""
    out = deepcopy(ds)
    out['rows'] = []
    for a, rows in zip(out['audits'], ds['groups'], strict=True):
        a.pop('comparison')
        for t in a['attempts']:
            t['execution'] = {k: v for k, v in t['execution'].items() if k not in ('charged', 'turns', 'ending')}
            t['execution']['schema'] = LEGACY_EXECUTION
        if a['censored']:
            continue
        mean = sum(r['score'] for r in rows)/len(rows)
        for r, t in zip(rows, a['attempts'], strict=True):
            out['rows'].append(dict(r, id=r['decision'], execution=t['execution'], relative_score=r['score']-mean,
                                    siblings=[v['action'] for v in rows]))
    del out['groups']
    for r, w in zip(out['rows'], data._weights(out['rows'], 'q'), strict=True):
        r['weight'] = w
    return out


def old_rule(ds):
    """The numeric gate before this change: any ended sibling counted, one contrast was enough."""
    stats, scores = data.validate(ds), {}
    for r in ds['rows']:
        scores.setdefault(r['start'], set()).add(r['score'])
    return (stats['families'] >= 8 and stats['censored'] <= .1*stats['episodes']
            and any(len(v) > 1 for v in scores.values()))


class RuleTests(unittest.TestCase):
    def rows(self, targets, *receipts, **kwargs):
        rows = group(targets, legal=len(targets), **kwargs)
        for r, turns in zip(rows, receipts):
            r['execution'] = window(r, *turns)
        return rows

    def test_different_payments_with_one_ending_are_a_comparison(self):
        for end in ('win', 'draw', 'loss'):
            found = verdict(group((end, end)))
            self.assertEqual((found['status'], found['turn'], found['actions'], found['refused']),
                             ('comparable', 0, [0, 1], {}))

    def test_names_orders_and_payments_are_told_apart(self):
        same = ('wait', None)
        cases = {
            'only the name differs': ([same], [same], {'1': 'no-executed-difference'}),
            'other orders, equal payment': ([('a', 'bow')], [('b', 'bow')], {'1': 'no-executed-difference'}),
            'other orders, nothing paid': ([('a', None)], [('b', None)], {'1': 'no-executed-difference'}),
            'rejected': ([same], [('b', None, ['rejected-order'])], {'1': 'rejected-order'}),
            'unknown price': ([same], [('b', 'bow', ['unpriced-order'])], {'1': 'unpriced-order'}),
            'refunded': ([same], [('b', 'bow', ['refunded-payment'])], {'1': 'refunded-payment'}),
            # The engine judges the first turn that differs, so a later payment cannot repair it.
            'late payment': ([('a', None), same], [('b', None), ('c', 'bow')], {'1': 'no-executed-difference'}),
        }
        for name, (first, second, refused) in cases.items():
            with self.subTest(name):
                found = verdict(self.rows(('win', 'loss'), first, second))
                self.assertEqual((found['status'], found['actions']), ('refused', []))
                self.assertEqual(found['refused'], {'0': 'no-comparable-alternative', **refused})
        later = verdict(self.rows(('win', 'loss'), [same, same], [same, ('b', 'bow')]))
        self.assertEqual((later['status'], later['turn']), ('comparable', 6))

    def test_a_repeat_adds_no_weight_and_is_not_chosen_by_its_score(self):
        rows = group(('loss', 'win', 'win'), legal=3)
        rows[2].update(final=rows[1]['final'], execution=dict(rows[1]['execution'], production=
                                                              rows[2]['execution']['production']))
        ds = dataset(rows)
        self.assertEqual(ds['audits'][0]['comparison']['refused'], {'2': 'duplicate-recording'})
        self.assertEqual([(r['action'], r['siblings'], r['relative_score'], r['weight']) for r in ds['rows']],
                         [(0, [0, 1], -.5, 1.), (1, [0, 1], .5, 1.)])
        self.assertEqual(ds['audits'][0]['count'], 3)  # the attempt itself stays on record
        for ends in (('win', 'loss', 'loss'), ('loss', 'win', 'win')):
            rows = group(ends, legal=3)
            rows[2]['execution'] = dict(executed(rows[2]), **{k: rows[1]['execution'][k] for k in (
                'turns', 'paid_digest', 'line_paid_digest')})
            self.assertEqual(verdict(rows)['actions'], [0, 1])

    def test_clock_endings_are_undecided(self):
        for reason in ('score', 'time', 'timeout', None, 'unknown'):
            rows = group(('win', 'loss'))
            rows[1]['execution']['ending'] = reason
            self.assertEqual(verdict(rows)['status'], 'undecided')
        self.assertEqual(verdict(group(('win', 'unresolved')))['status'], 'undecided')

    def test_missing_receipts_give_no_label(self):
        for change in (lambda r: r.pop('execution'),
                       lambda r: r.update(execution={k: v for k, v in dict(
                           r['execution'], schema=LEGACY_EXECUTION).items() if k not in ('charged', 'turns', 'ending')})):
            rows = group(('win', 'loss'))
            change(rows[1])
            self.assertEqual(verdict(rows)['status'], 'unverified')

    def test_a_refused_start_stays_in_the_conservative_bounds(self):
        repeated = group(('win', 'win'), opening=1, final=digest('told twice'))
        ds = dataset(group(('loss', 'win')), repeated, group(('win', 'unresolved'), opening=2))
        out = cover.q_report(ds)
        self.assertEqual([out[k] for k in ('starts', 'paired_starts', 'refused_starts', 'unresolved_starts')],
                         [3, 1, 1, 1])
        # The one scored start gains 1. The two others could each be anything from -1 to 1.
        bounds = out['menu_gain']['base']
        self.assertAlmostEqual(bounds['pessimistic']['delta'], -1/3)
        self.assertAlmostEqual(bounds['optimistic']['delta'], 1.)

    def test_forged_verdicts_and_receipts_are_refused(self):
        rows = group(('win', 'loss'))
        rows[1]['final'], rows[1]['target'], rows[1]['score'] = rows[0]['final'], 'win', 1.
        repeated, honest = dataset(rows), dataset(group(('win', 'loss')))
        good = honest['audits'][0]['comparison']
        edits = {
            'inconsistent-comparison': (repeated, lambda a: a.update(comparison=good)),
            'missing-comparison': (repeated, lambda a: a.pop('comparison')),
            'invalid-execution-evidence': (honest, lambda a: a['attempts'][0]['execution'].update(turns=[])),
        }
        for reason, (ds, change) in edits.items():
            altered = deepcopy(ds)
            change(altered['audits'][0])
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                data.validate(altered)
            self.assertEqual(evaluation.q_coverage(altered['audits'], 'dev')['unknown_reasons'], {reason: 1})
            self.assertEqual(q_support(dict(split='dev', salt=cover.SALT, chunks=[altered]))['unverified'], 1)
        for field, value in (('rejected', 1), ('paid', 0), ('ending', 3)):
            altered = deepcopy(honest)
            altered['audits'][0]['attempts'][0]['execution'][field] = value
            with self.subTest(field), self.assertRaisesRegex(ValueError, 'invalid-execution-evidence'):
                data.validate(altered)
        rows = group(('win', 'loss'))
        rows[1]['seat'] = 2
        with self.assertRaisesRegex(ValueError, 'attempt|sibling|alternative|expected one'):
            dataset(rows)
        rows = group(('win', 'loss'))
        rows[1]['parent'] = digest('another parent')
        with self.assertRaisesRegex(ValueError, 'incomparable'):
            dataset(rows)

    def test_holds_share_one_set_of_limits(self):
        full = dict(samples=16, families=8, comparable=8, refused=0, undecided=0, unverified=0,
                    contrasts=8, contrast_families=8)
        cases = {
            (): {}, ('unverified-comparison',): dict(unverified=1),
            ('too-few-openings',): dict(families=7, contrast_families=7),
            ('few-contrast-openings',): dict(contrast_families=7),
            ('no-branch-difference',): dict(contrasts=0, contrast_families=0),
            # A hundred repeated starts do not dilute one unresolved start in nine.
            ('unresolved-over-limit',): dict(undecided=1, refused=100)}
        for expected, change in cases.items():
            with self.subTest(expected):
                self.assertEqual(comparison.holds(dict(full, **change), 'train', min_families=8,
                                                  max_censored=.1), list(expected))
        dev = dict(full, families=1, contrasts=1, contrast_families=1)
        self.assertEqual(comparison.holds(dev, 'dev', min_families=8, max_censored=.1), [])

    def test_old_shards_stay_readable_but_unverified(self):
        rows = group(('win', 'loss'))
        old = legacy(dict(dataset(rows), groups=[rows]))
        stats = data.validate(old)
        self.assertEqual((stats['samples'], stats['comparable'], stats['unverified']), (2, 0, 1))
        with TemporaryDirectory() as tmp:
            current = cover.disk(tmp, [old])
            for chunk in current.index['chunks']:  # what the old writer stored
                chunk['stats'] = {k: v for k, v in chunk['stats'].items() if k not in comparison.COUNTS}
            again = shards.DiskData(tmp, current.index)
            self.assertEqual(data.validate(again), dict(stats, untriggered=0))
            self.assertEqual(q_support(again.index)['unverified'], 1)
        total = evaluation.q_coverage(old['audits'], 'dev')['total']
        self.assertEqual((total['labels'], total['legacy_labels'], total['unverified_groups']), (0, 2, 1))
        with self.assertRaisesRegex(ValueError, 'without proof'):
            cover.q_report(old)


@TORCH
class HeadReuseTests(unittest.TestCase):
    """A Q head that is already on disk cannot skip the admission its data would fail today."""
    def experiment(self, tmp, sets):
        return integrity.experiment(tmp, **sets)

    def sets(self, train):
        return dict(train=[[g] for g in train], dev=[[group(('win', 'loss'))]])

    def merge(self, sets):
        from training.loop import learner
        with TemporaryDirectory() as tmp:
            ex = self.experiment(tmp, sets)
            held = learner.InsufficientSupport('not this time')
            with patch.object(ex, '_head_data', side_effect=held, create=True), \
                    patch.object(ex, '_assess', create=True), \
                    patch.object(learner, 'combine', return_value=dict(merged=True)):
                return ex.fit_heads(tasks=('value',)), (ex.home/'imitation.json.gz').exists()

    def test_fit_heads_merges_only_a_supported_q(self):
        good = [group(('win', 'loss'), opening=i, split='train') for i in range(2)]
        keys, merged = self.merge(self.sets(good))
        self.assertEqual((set(keys['held']), merged), ({'value'}, True))
        repeated = [group(('win', 'win'), opening=i, split='train', final=digest(['told twice', i]))
                    for i in range(2)]
        keys, merged = self.merge(self.sets(repeated))
        self.assertEqual((set(keys['held']), merged), ({'value', 'q'}, False))
        self.assertIn('no labeled rows in train', keys['held']['q'])

    def test_a_final_candidate_asks_again(self):
        with TemporaryDirectory() as tmp:
            ex = self.experiment(tmp, self.sets([group(('win', 'loss'), split='train')]))
            model = dict(actor=1)
            archive.write(ex._round(1)/'fit'/'final.json.gz', dict(finished=True, model=model))
            archive.write(ex._round(1)/'reward-review'/'review.json.gz', dict(hold=[], candidate=digest(model)))
            with self.assertRaisesRegex(ValueError, 'too few independent openings in train'):
                ex._candidate()


@SIM
class ReceiptTests(unittest.TestCase):
    """Real receipts of the bundled simulator."""
    def test_payments_and_the_real_ending_are_recorded(self):
        run = micro(scenario(decisive=True), subject=dict(kind='base', scope='period', tactics=True), period=3)
        rows = intervene(run, 1, [10, 12, 13])
        self.assertEqual({r['execution']['ending'] for r in rows}, {'last_standing'})
        self.assertEqual([r['execution']['turns'][0][2] == comparison.NOTHING for r in rows], [True, False, False])
        self.assertEqual(comparison.compare(rows)['actions'], [10, 12, 13])

    def test_a_later_refund_is_seen(self):
        issued = [dict(actor=1, verb='train', item='archer')]
        rows = [dict(tick=9, issued=issued, receipts=[dict(accepted=True)])]
        job = dict(status='paid', cost=[0, 25, 45, 0], refund=None)
        before = comparison.turns(rows, [[job]], 9)
        after = comparison.turns(rows, [[dict(job, refund=dict(tick=30, amount=[0, 24, 0, 0]))]], 9)
        self.assertEqual((before[0][3], after[0][3], before[0][:3] == after[0][:3]), ([], ['refunded-payment'], True))


@unittest.skipUnless(ENGINE and find_spec('torch'), 'needs the pinned public AOE2_sim checkout and CPU torch')
class PinnedEngineTests(unittest.TestCase):
    """Real public openings, the real admission, and the engine's own opinion of each fork."""
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        cls.engine = bridge._engine(Path(ENGINE).resolve())
        cls.parts = {k: root/k for k in ('mixed', 'ends')}

        def play(part):
            return subprocess.run([sys.executable, '-I', '-S', '-B', '-c', BOOT, str(cls.engine),
                                   str(bridge.PROJECT), str(cls.parts[part]), part], cwd=cls.engine,
                                  capture_output=True, text=True, timeout=600)
        with ThreadPoolExecutor(2) as pool:
            for done in pool.map(play, cls.parts):
                if done.returncode:
                    raise RuntimeError(done.stderr)
        cls.facts = {k: json.loads((p/'facts.json').read_text(encoding='utf8')) for k, p in cls.parts.items()}
        cls.sets = {p.name.split('.')[0]: archive.read(p) for r in cls.parts.values() for p in r.glob('*.json.gz')}
        formal = json.loads((bridge.PROJECT/'experiments'/'learning'/'structured-v2.json').read_bytes())['learner']
        cls.formal = {k: v for k, v in formal.items() if k != 'tasks'} | formal['tasks']['q'] | dict(device='cpu')

    def games(self, names):
        """The summaries of exactly these openings, whatever a data set says about them."""
        families = {self.facts['ends']['families'][n] for n in names}
        part = 'mixed' if names == loop_comparison.PARTS['mixed']['names'] else 'ends'
        return [s for s in archive.read(self.parts[part]/'games'/'results.json.gz') if s['job']['family'] in families]

    def archive_of(self, root, names):
        """A complete archive in which only these openings were ever scheduled."""
        source, folder = self.parts['ends']/'games', Path(root)/'reference'/'train'
        games = self.games(names)
        index = archive.read(source/'datasets'/'q'/'index.json.gz')
        matches = {s['match'] for s in games}
        index = dict(index, chunks=[c for c in index['chunks'] if c['match'] in matches], results=digest(games))
        shutil.copytree(source/'datasets'/'q', folder/'datasets'/'q', ignore=shutil.ignore_patterns('index*'))
        archive.write(folder/'datasets'/'q'/'index.json.gz', index)
        archive.write(folder/'results.json.gz', games)
        return integrity.over(root, dict(train=games), salt=index['salt'], reference=index['reference'],
                              engine=index['engine'], learner=self.formal)

    def admit(self, ds, names=None):
        from training.loop.learner import Fit, prepare
        with patch('torch.optim.AdamW', side_effect=AssertionError('optimizer')):
            return prepare(ds, Fit(**self.formal), games=names and self.games(names))

    def refused(self, ds, message, names=None):
        from training.loop.learner import InsufficientSupport
        with self.assertRaisesRegex(InsufficientSupport, message):
            self.admit(ds, names)

    def recorded(self, part, ds):
        """Every recorded sibling row of this set, comparable or not."""
        rows = {}
        for path in (self.parts[part]/'games'/'games').glob('*/evidence.json.gz'):
            rows.update({g[0]['start']: g for g in archive.read(path)['branches']})
        return [rows[a['start']] for a in ds['audits']]

    def test_the_reported_counterexample_is_no_longer_admitted(self):
        ds = self.sets['mixed']
        old = legacy(dict(ds, groups=self.recorded('mixed', ds)))
        self.assertEqual((len(old['audits']), len(old['rows'])), (16, 48))
        self.assertTrue(old_rule(old))  # eight labeled openings, no censoring, one contrast
        self.refused(old, 'record it again')
        stats = data.validate(ds)
        same = sum(len({t['final'] for t in a['attempts']}) == 1 for a in ds['audits'])
        repeated = [len({t['final'] for t in a['attempts']}) < 3 for a in ds['audits']]
        self.assertGreaterEqual(same, 4)
        self.assertGreater(sum(repeated), same)
        self.assertEqual((stats['refused'], stats['comparable'], stats['unverified']), (same, 16-same, 0))
        self.assertLess(stats['samples'], 48)
        self.assertEqual((stats['families'], stats['censored'], stats['contrast_families']), (8, 0, 1))
        self.refused(ds, 'different branch outcomes')
        # The sharded data of the same games says the same.
        disk = shards.open_index(self.parts['mixed']/'games'/'datasets'/'q')
        self.assertEqual({k: v for k, v in data.validate(disk).items() if k != 'untriggered'}, stats)
        self.refused(disk, 'different branch outcomes')
        # So does the forecast, which reads the index alone.
        self.assertEqual(comparison.holds(q_support(disk.index), 'train', min_families=8, max_censored=.1),
                         ['few-contrast-openings'])

    def test_enough_real_contrasts_are_admitted(self):
        """Eight independent openings where the first payment decides. Data is ready, nothing is fitted."""
        races = loop_comparison.SETS['ends']['contrast']
        stats = self.admit(self.sets['contrast'], races)
        self.assertEqual((stats['source'], stats['families'], stats['contrast_families'], stats['undecided']),
                         ('sim-branch', 8, 8, 0))
        self.refused(self.sets['few'], 'too few independent openings')
        self.refused(self.sets['censored'], 'insufficient terminal coverage')
        self.assertEqual(data.validate(self.sets['censored'])['undecided'], 8)
        with TemporaryDirectory() as tmp:
            ex = self.archive_of(tmp, races)
            self.assertEqual({k: v for k, v in self.admit(ex._dataset('train', 'q')).items() if k != 'untriggered'},
                             stats)

    def test_eight_real_contrasts_of_another_engine_or_salt_are_refused(self):
        """One summary changes who it was, the digests are sealed again, and no recorded game changes."""
        races = loop_comparison.SETS['ends']['contrast']
        for name in ('engine', 'no_engine', 'salt', 'no_salt'):
            with self.subTest(name), TemporaryDirectory() as tmp:
                ex = self.archive_of(tmp, races)
                root = Path(tmp)/'reference'/'train'
                stats = self.admit(ex._dataset('train', 'q'))
                self.assertEqual((stats['contrast_families'], stats['samples']), (8, 16))
                changed = integrity.relabel(root, integrity.FOREIGN[name])
                ds = shards.open_index(root/'datasets'/'q')
                self.assertEqual(data.validate(ds), stats)
                before = integrity.files(tmp)
                with self.assertRaisesRegex(ValueError, 'results of other games'):
                    self.admit(ds)
                with patch.object(self, 'games', return_value=changed), \
                        self.assertRaisesRegex(ValueError, 'results of other games'):
                    self.admit(self.sets['contrast'], races)
                with self.assertRaises((ValueError, KeyError)):
                    ex._head_data('q')
                self.assertEqual(integrity.files(tmp), before)

    def test_a_censored_game_cannot_be_filed_as_untriggered(self):
        """Eight contrasts and four undecided openings. Only the index is changed, nothing recorded."""
        names = loop_comparison.PARTS['ends']['names']
        clocks = {self.facts['ends']['families'][n] for n in names if n.startswith('clock')}
        # The in-memory selection of the eight contrasts is the same omission in another shape.
        with self.assertRaisesRegex(ValueError, 'missing or repeated intervention audit'):
            self.admit(self.sets['contrast'], names)
        with self.assertRaisesRegex(ValueError, 'without its reference results'):
            self.admit(self.sets['contrast'])
        with TemporaryDirectory() as tmp:
            ex = self.archive_of(tmp, names)
            ds = ex._dataset('train', 'q')
            stats = data.validate(ds)
            self.assertEqual([stats[k] for k in ('episodes', 'comparable', 'refused', 'undecided', 'samples',
                                                 'contrast_families')], [24, 8, 8, 8, 16, 8])
            self.refused(ds, 'insufficient terminal coverage')
            path = ds.root/'index.json.gz'
            moved = [c for c in ds.index['chunks'] if c['family'] in clocks]
            self.assertEqual(len(moved), 4)
            path.unlink()
            archive.write(path, dict(
                ds.index, chunks=[c for c in ds.index['chunks'] if c['family'] not in clocks],
                untriggered=[{k: c[k] for k in ('family', 'match', 'seed', 'split', 'source')} for c in moved]))
            before = {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
            hidden = shards.open_index(path.parent)
            # Shards and counts are untouched, so the numbers alone would pass.
            self.assertEqual(data.validate(hidden)['undecided'], 0)
            self.assertEqual(comparison.holds(q_support(hidden.index), 'train', min_families=8, max_censored=.1), [])
            for load in (lambda: self.admit(hidden), lambda: ex._dataset('train', 'q'), lambda: ex._head_data('q'),
                         ex._q_support, lambda: ex.fit_heads(tasks=('q',))):
                with self.assertRaisesRegex(ValueError, 'branched game listed as untriggered'):
                    load()
            self.assertEqual({p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}, before)

    def test_equal_endings_after_different_payments_stay(self):
        ds = self.sets['mixed']
        equal = [a for a in ds['audits'] if a['comparison']['status'] == 'comparable'
                 and not comparison.separated(a)]
        self.assertTrue(equal)
        rows = [r for r in ds['rows'] if r['start'] == equal[0]['start']]
        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual({r['relative_score'] for r in rows}, {0.})
        self.assertEqual({r['score'] for r in rows}, {terminal('win')})

    def test_the_engine_agrees_with_every_verdict(self):
        """What BOT keeps, the pinned engine calls one fork. What BOT drops, it refuses to compare."""
        audits = {a['start']: a for ds in self.sets.values() for a in ds['audits']}
        cases = []
        for facts in self.facts.values():
            self.assertEqual(facts['engine'], bridge.ENGINE_KERNEL)
            for fork in facts['forks']:
                found = audits[fork['start']]['comparison']
                everyone = sorted(fork['items'], key=int)
                kept = [str(k) for k in found['actions']]
                cases.append((fork, found, everyone))
                if kept and kept != everyone:
                    cases.append((fork, found, kept))
                if found['status'] == 'comparable':
                    # Each dropped arm against the arm that stands for it.
                    cases += [(fork, found, [kept[0], k]) for k in found['refused']][:1]

        def ask(case):
            fork, _, arms = case
            return bridge.review(self.engine, dict(schema=bridge.REQUEST, salt=self.facts['mixed']['salt'],
                                                   fork=True, items=[fork['items'][k] for k in arms])).report
        with ThreadPoolExecutor(2) as pool:
            reports = list(pool.map(ask, cases))
        seen = set()
        for (fork, found, arms), report in zip(cases, reports, strict=True):
            codes = set(report['group_refusals'])
            with self.subTest(fork=fork['name'], arms=arms, codes=sorted(codes)):
                self.assertTrue(report['replay_verified'], report.get('reason'))
                self.assertFalse(report['training_eligible'])
                seen.add((found['status'], report['status']))
                finals = [report['items'][i]['identity']['match'] for i in range(len(arms))]
                self.assertEqual('match_duplicate' in codes, len(set(finals)) < len(finals))
                if found['status'] == 'undecided':
                    self.assertIn('fork_undecided', codes)
                elif arms == [str(k) for k in found['actions']]:
                    # The engine cannot see that BOT recomputes one fixed policy in both arms.
                    self.assertLessEqual(codes, {'fork_continuation_unverified'})
                    self.assertEqual(report['fork']['tick'], fork['items'][arms[0]]['tick']+found['turn'])
                elif found['status'] == 'refused':
                    self.assertTrue(codes & {'match_duplicate', 'fork_no_executed_difference', 'order_rejected'})
        self.assertLessEqual({('comparable', 'MATCH'), ('refused', 'REFUSED'), ('undecided', 'REFUSED')}, seen)


@unittest.skipUnless(ENGINE and find_spec('torch'), 'needs the pinned public AOE2_sim checkout and CPU torch')
class PinnedPartitionTests(integrity.FinalChecks, unittest.TestCase):
    """Real recordings of train, dev and test openings in front of the final stages."""
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.recorded = Path(folder.name).resolve()/'recorded'
        engine = bridge._engine(Path(ENGINE).resolve())
        done = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', BOOT, str(engine), str(bridge.PROJECT),
                               str(cls.recorded), 'partitions'], cwd=engine, capture_output=True, text=True,
                              timeout=600)
        if done.returncode:
            raise RuntimeError(done.stderr)

    def experiment(self, home, change=None):
        """A copy of the recorded archive. change edits one test summary, then the digests are sealed again."""
        shutil.copytree(self.recorded/'reference', home/'reference')
        if change:
            integrity.relabel(home/'reference'/'test', change)
        results = {s: archive.read(home/'reference'/s/'results.json.gz') for s in ('train', 'dev', 'test')}
        index = archive.read(home/'reference'/'test'/'datasets'/'q'/'index.json.gz')
        ex = integrity.over(home, results, **{k: index[k] for k in ('salt', 'reference', 'engine')})
        model = dict(phases=['q'], reference=index['reference'])
        return integrity.assessable(ex, model), model

    def test_real_independent_partitions_pass_every_final_stage(self):
        with TemporaryDirectory() as tmp:
            held = self.check_accepted(*self.experiment(Path(tmp)))
        self.assertEqual((held['q']['counts']['source'], held['q']['counts']['comparable']), ('sim-branch', 2))

    def test_a_dev_game_claimed_again_by_test_is_refused(self):
        dev = archive.read(self.recorded/'reference'/'dev'/'results.json.gz')
        with TemporaryDirectory() as tmp:
            ex, model = self.experiment(Path(tmp), lambda s: dict(s, hash=dev[0]['hash']))
            ex._dataset('test', 'q')  # sound alone
            self.check_refused(ex, model, 'contradictory terminal evidence')


if __name__ == '__main__':
    unittest.main()
