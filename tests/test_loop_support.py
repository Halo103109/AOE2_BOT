"""Hand-written archives only. No simulator, torch, fit or sampled game."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from loop_cases import ENGINE, REFERENCE, executed
from tools import loop_support
from training.loop import archive, comparison, games, shards
from training.loop.branches import execution_group
from training.loop.protocol import digest
from training.loop.rewards import bounds

DUEL = dict(name='duel', game=dict(teams=[1, 2], limit_s=3), lineup=['@', '?'])
LIMITS = dict(max_censored=.25, min_families=3)
PLAN = dict(name='support', salt='study', cases=[DUEL], teach='rule', known=['economy', 'pressure'],
            settings=dict(screen_probe=True),
            learner=dict(LIMITS, tasks=dict(clone={}, value={}, q={}, ppo={})))
OPENINGS = games.allocate(20, dict(train=4, dev=2, calibration=2, test=2), 'study')
FROZEN = dict(plan=PLAN, openings=OPENINGS, reference=REFERENCE, engine=ENGINE, pool=digest('pool'))
BRANCHED = dict(requested=None, tick=9, trigger='screen-switch', status='branched')


def order(j):
    return OPENINGS[j['split']].index(j['seed'])


def mixed(j):
    """Both endings against both opponents."""
    return 'win' if order(j) % 2 else 'loss'


def forks(j):
    return ('win', 'loss')


def summary(j, end, changes, probes):
    windows = {k: dict(complete=True, paid=dict(bows=1, screens=2, scouts=0)) for k in ('60', '120')}
    seen = dict(first_tick=9, intent=bool(changes), switchable=False, windows=windows)
    return dict(
        job=j, pool=FROZEN['pool'], engine=ENGINE, source='sim', match=digest(['match', j]),
        evidence=REFERENCE, hash=digest(['full-session', j, end]),
        status={'draw': 'draw', 'unresolved': 'timeout'}.get(end, 'win'),
        ending='timeout' if end == 'unresolved' else 'conquest',
        winners={'win': [j['seat']], 'loss': [j['against']]}.get(end, []), probes=probes,
        subject=dict(target=end, decisions=10, changes=changes, screen_response=seen),
        opponent=dict(target={'win': 'loss', 'loss': 'win'}.get(end, end)))


def index(task, split, results, ends, trials=None):
    chunks, empty = [], []
    for s in results:
        j = s['job']
        source = dict(family=j['family'], match=s['match'], seed=j['seed'], split=split, source='sim')
        base = dict(match=s['match'], family=j['family'])
        if task == 'q':
            if s['probes'][0]['status'] != 'branched':
                empty.append(source)
                continue
            targets = ends(j)
            lost = 'unresolved' in targets
            probe = s['probes'][0]
            attempts = [dict(action=k, target=e, stop=probe['tick']+31,
                             match=digest([s['match'], probe['tick'], [(j['seat'], k)]]),
                             final=digest([s['match'], 'branch', k, e]), order_digest=digest(['order', k]))
                        for k, e in enumerate(targets)]
            attempts = [dict(t, execution=executed(t)) for t in attempts]
            if trials:
                trials(split, s, attempts)
            audit = dict(base, censored=lost, attempts=attempts, start=probe['start'],
                         seat=j['seat'], tick=probe['tick'], split=split, seed=j['seed'],
                         source='sim-branch', continuation=digest([s['match'], 'continuation']),
                         legal=list(range(max(4, len(targets)))), count=len(attempts),
                         bounds={str(k): list(bounds(e)) for k, e in enumerate(targets)},
                         comparison=comparison.compare(attempts))
            probe.update(execution=execution_group(attempts, probe['tick']), comparison=audit['comparison'],
                         attempts=digest(attempts))
        else:
            lost = s['subject']['target'] == 'unresolved'
            audit = dict(base, target=s['subject']['target'], ending=s['ending'])
        # Unresolved trajectories stay in the value rows. Only a censored fork has none.
        rows = (0 if lost else len(audit['attempts'])) if task == 'q' else 2
        chunks.append(dict(source, key=digest([task, j]), groups=int(rows > 0), audits=[audit],
                           stats=dict(families=1, episodes=1, samples=rows, censored=int(lost),
                                      source='sim-branch' if task == 'q' else 'sim',
                                      **(comparison.counts([audit]) if task == 'q' else {}))))
    return dict(schema=shards.SCHEMA, task=task, reference=REFERENCE, engine=ENGINE, split=split,
                salt='study', behavior=None, chunks=chunks, untriggered=empty, results=digest(results))


class SupportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)/'study'
        archive.write(self.home/'protocol.json.gz', FROZEN)

    def fill(self, *, end=mixed, ends=forks, changes=lambda j: 3, probe=lambda j: BRANCHED,
             splits=loop_support.SPLITS, edit=None, trials=None):
        for split in splits:
            root = self.home/'reference'/split
            jobs = games.schedule([DUEL], OPENINGS[split], ['rule'], PLAN['known'], salt='study',
                                  split=split, stage='reference')
            results = []
            for j in jobs:
                p = dict(probe(j))
                if p['status'] == 'branched':
                    p.update(start=digest([digest(['match', j]), 'start']),
                             choices=list(range(len(ends(j)))))
                results.append(summary(j, end(j), changes(j), [p]))
            if split != 'calibration':
                index('q', split, results, ends, trials)  # also records each verdict in its probe
            archive.write(root/'results.json.gz', results)
            for task in ('value',) if split == 'calibration' else ('clone', 'value', 'q'):
                body = index(task, split, results, ends, trials)
                if edit:
                    edit(task, split, body)
                archive.write(root/'datasets'/task/'index.json.gz', body)

    def refreeze(self, task, **limits):
        tasks = dict(PLAN['learner']['tasks'], **{task: limits})
        path = self.home/'protocol.json.gz'
        path.unlink()
        archive.write(path, dict(FROZEN, plan=dict(PLAN, learner=dict(LIMITS, tasks=tasks))))

    def head(self, task):
        return loop_support.report(self.home)['heads'][task]

    def test_supported_heads(self):
        self.fill()
        out = loop_support.report(self.home)
        self.assertEqual((out['evidence'], out['fit_heads'], out['errors']),
                         ('complete', ['clone', 'value', 'q'], {}))
        self.assertEqual(json.loads(json.dumps(out)), out)
        take = out['heads']['clone']['splits']['train']['takeover']
        self.assertEqual((take['games'], take['decisions'], take['overrides'], take['override_families']),
                         (16, 160, 48, 4))
        self.assertEqual(take['paid_after_contact']['60'],
                         dict(complete_games=16, bows=16, screens=32, scouts=0))
        q = out['heads']['q']['splits']['train']['contrasts']
        self.assertEqual((q['starts'], q['different'], q['informative_families']), (16, 16, 4))

    def test_only_reference_results_and_indexes_are_opened(self):
        self.fill()
        for name in ('reference/test/results', 'validation/league/results', 'reference/train/counts',
                     'heads/value/model', 'reference/train/datasets/q/'+'0'*64):
            path = self.home/(name+'.json.gz')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'never open')
        before = {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                  for p in self.home.rglob('*')}
        opened = []

        def spy(path, *args):
            opened.append(path.relative_to(self.home).as_posix())
            return archive.read(path, *args)
        with patch.object(loop_support, 'read', spy):
            loop_support.report(self.home)
        expected = ['protocol.json.gz']
        for split, tasks in dict(train=('clone', 'value', 'q'), dev=('clone', 'value', 'q'),
                                 calibration=('value',)).items():
            expected += [f'reference/{split}/results.json.gz']
            expected += [f'reference/{split}/datasets/{t}/index.json.gz' for t in tasks]
        self.assertEqual(sorted(opened), sorted(expected))
        self.assertEqual(before, {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                                  for p in self.home.rglob('*')})

    def test_unfinished_stages_are_not_support(self):
        out = loop_support.report(self.home)
        self.assertEqual((out['evidence'], out['fit_heads']), ('incomplete', []))
        self.assertEqual(out['heads']['value']['missing'], ['train', 'dev', 'calibration'])
        self.fill(splits=('train', 'dev'))
        out = loop_support.report(self.home)
        value = out['heads']['value']
        self.assertEqual((out['fit_heads'], value['status'], value['missing']),
                         (['clone', 'q'], 'incomplete', ['calibration']))
        # A game list without its index says nothing about the dataset.
        (self.home/'reference/dev/datasets/q/index.json.gz').unlink()
        out = loop_support.report(self.home)
        self.assertEqual((out['files']['dev']['q'], out['fit_heads']), ('missing', ['clone']))

    def test_opponent_identity_does_not_support_value(self):
        self.fill(end=lambda j: 'win' if j['opponent'] == 'economy' else 'loss')
        head = self.head('value')
        # The frozen fit accepts two labels. Within each opponent there is only one.
        self.assertEqual((head['status'], head['blocked_by'], head['not_advised']),
                         ('not-advised', [], ['no-outcome-contrast/train']))
        out = head['splits']['train']['outcomes']
        self.assertEqual((out['constant_guess'], out['opponent_only_guess']), (.5, 1.))

    def test_side_only_difference_is_a_warning(self):
        self.fill(end=lambda j: 'win' if j['reverse'] else 'loss')
        head = self.head('value')
        self.assertEqual(head['status'], 'ready')
        self.assertIn('only-seat-or-side-differs/duel/economy/train', head['warnings'])

    def test_one_label_or_too_many_unresolved_block_value(self):
        self.fill(end=lambda j: 'win')
        self.assertEqual(self.head('value')['blocked_by'], ['no-outcome-separation/train'])

    def test_unresolved_limit_spares_clone(self):
        self.fill(end=lambda j: 'unresolved' if order(j) == 0 else 'win' if order(j) == 1 else 'loss')
        out = loop_support.report(self.home)
        # Exactly a quarter of the train games is allowed, half of the others is not.
        self.assertEqual(out['heads']['value']['blocked_by'],
                         ['unresolved-over-limit/dev', 'unresolved-over-limit/calibration'])
        train = out['heads']['value']['splits']['train']
        self.assertEqual((train['outcomes']['labels']['unresolved'], train['data']['unresolved']), (4, 4))
        self.assertEqual((train['data']['families'], train['outcomes']['resolved_families']), (4, 3))
        self.assertIn('clone', out['fit_heads'])

    def test_openings_without_an_ending_do_not_count_for_value(self):
        self.refreeze('value', min_families=4)
        self.fill(end=lambda j: 'unresolved' if j['split'] == 'train' and order(j) == 0 else mixed(j))
        head = self.head('value')
        self.assertEqual((head['blocked_by'], head['not_advised']), ([], ['few-resolved-openings/train']))

    def test_clone_needs_real_takeovers(self):
        self.fill(changes=lambda j: 0)
        head = self.head('clone')
        self.assertEqual((head['status'], head['blocked_by']),
                         ('held', ['no-actionable-demonstration/train']))
        self.assertEqual(head['warnings'], ['imitation-gate-will-hold/no-examples/override',
                                            'imitation-gate-will-hold/no-examples/screen_switch'])

    def test_same_endings_do_not_support_q(self):
        self.fill(ends=lambda j: ('win', 'win'))
        head = self.head('q')
        self.assertEqual(head['blocked_by'], ['no-branch-difference/train', 'no-branch-difference/dev'])
        self.assertEqual(head['splits']['train']['contrasts']['same'], 16)

    def test_few_contrasting_openings_block_q(self):
        # The fit refuses this too. It used to be advice only.
        self.fill(ends=lambda j: ('win', 'loss') if order(j) == 0 and j['opponent'] == 'economy'
                  else ('win', 'win'))
        head = self.head('q')
        self.assertEqual((head['status'], head['blocked_by'], head['warnings']),
                         ('held', ['few-contrast-openings/train'],
                          ['contrast-from-one-opponent/duel/economy']))
        self.assertEqual(head['splits']['train']['contrasts']['informative_families'], 1)

    def test_many_forks_of_one_opening_are_one_opening(self):
        self.fill(ends=lambda j: ('win', 'loss') if order(j) == 0 else ('win', 'win'))
        head = self.head('q')
        q = head['splits']['train']['contrasts']
        self.assertEqual((q['different'], q['informative_families']), (4, 1))
        self.assertEqual(head['blocked_by'], ['few-contrast-openings/train'])

    def test_openings_without_fork_labels_do_not_count_for_q(self):
        self.refreeze('q', min_families=4)
        self.fill(ends=lambda j: ('win', 'unresolved') if j['split'] == 'train' and order(j) == 0
                  else ('win', 'loss'))
        self.assertEqual(self.head('q')['blocked_by'], ['too-few-openings/train'])

    def test_unresolved_fork_is_never_a_contrast(self):
        self.fill(ends=lambda j: ('win', 'loss', 'unresolved'))
        head = self.head('q')
        self.assertIn('unresolved-over-limit/train', head['blocked_by'])
        q = head['splits']['train']['contrasts']
        self.assertEqual((q['unresolved'], q['different'], q['informative_families']), (16, 0, 0))

    def test_starts_without_payment_are_counted_apart(self):
        def probe(j):
            if j['opponent'] == 'economy':
                return dict(BRANCHED, status='no-payment-difference')
            return dict(requested=None, trigger='screen-switch', status='not-reached')
        self.fill(probe=probe)
        head = self.head('q')
        self.assertEqual(head['blocked_by'], ['no-intervention-opportunities/train',
                                              'no-intervention-opportunities/dev'])
        q = head['splits']['train']['contrasts']
        self.assertEqual((q['no_payment_difference'], q['starts'], q['probes']),
                         (8, 0, {'screen-switch': {'no-payment-difference': 8, 'not-reached': 8}}))

    def test_task_settings_override_the_shared_limits(self):
        self.refreeze('value', min_families=5)
        self.fill()
        self.assertEqual(self.head('value')['blocked_by'], ['too-few-openings/train'])
        self.assertEqual(self.head('clone')['status'], 'ready')

    def test_damaged_or_foreign_evidence_is_invalid(self):
        def drop(task, split, body):
            if (task, split) == ('q', 'train'):
                body['chunks'].pop()
            if (task, split) == ('value', 'dev'):
                body['chunks'][0]['audits'][0]['target'] = 'draw'
            if (task, split) == ('clone', 'dev'):
                body['reference'] = digest('other')
            if (task, split) == ('clone', 'train'):
                body['chunks'][0]['stats']['censored'] = 1
        self.fill(edit=drop)
        out = loop_support.report(self.home)
        self.assertEqual((out['evidence'], sorted(out['errors']), out['fit_heads']),
                         ('invalid', ['dev/clone', 'dev/value', 'train/clone', 'train/q'], []))
        path = self.home/'reference/train/results.json.gz'
        path.write_bytes(path.read_bytes()[:50])
        self.assertIn('train/results', loop_support.report(self.home)['errors'])

    def test_partial_schedule_is_invalid(self):
        self.fill()
        path = self.home/'reference/train/results.json.gz'
        results = archive.read(path)
        path.unlink()
        archive.write(path, results[:-1])
        self.assertIn('missing games', loop_support.report(self.home)['errors']['train/results'])

    def test_command_prints_json_and_flags_damage(self):
        def run():
            out = io.StringIO()
            with redirect_stdout(out):
                code = loop_support.main([str(self.home)])
            return code, json.loads(out.getvalue())
        code, out = run()
        self.assertEqual((code, out['evidence']), (0, 'incomplete'))
        self.fill()
        (self.home/'reference/dev/results.json.gz').write_bytes(b'broken')
        code, out = run()
        self.assertEqual((code, out['evidence']), (1, 'invalid'))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            loop_support.main([str(self.home/'absent')])


if __name__ == '__main__':
    unittest.main()
