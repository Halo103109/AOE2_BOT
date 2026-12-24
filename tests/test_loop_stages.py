"""PPO stage boundaries on hand-written trajectories. No match, optimizer or CUDA."""
from contextlib import ExitStack
from copy import deepcopy
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from loop_cases import SIM
from test_loop_credit import MASK, X, seat_state
from test_loop_pool import synthetic_summaries
from test_loop_study import fixture_plan
from training.loop import archive, data, stages, study
from training.loop.actions import ACTIONS_ID
from training.loop.experiment import Experiment
from training.loop.observation import FIELDS, HISTORY
from training.loop.predict import N, SCHEMA, STATE
from training.loop.protocol import OUTCOMES, digest

FOREIGN = '0.0.0+foreign'


def load_learner(stack):
    """The real module. Without torch only its numeric imports are replaced."""
    if find_spec('torch') is None:
        torch = ModuleType('torch')
        torch.__version__ = '2.8.0+cpu'
        torch.cuda = SimpleNamespace(is_available=lambda: False)
        networks, rich = ModuleType('networks'), ModuleType('rich')
        networks.Networks = rich.Structured = MagicMock()
        rich.vocabulary, rich.SCHEMA = None, 'ab.loop.structured.v2'
        stack.enter_context(patch.dict(sys.modules, {
            'torch': torch, 'training.loop.networks': networks, 'training.loop.rich': rich}))
        sys.modules.pop('training.loop.learner', None)
    return import_module('training.loop.learner')


def weights(reference, bias=0.):
    """A complete small-format model. bias marks a new actor."""
    tensors = {}
    for part, size in (('actor', N+1), ('reference', len(OUTCOMES)), ('intervention', N)):
        for layer, source, target in ((0, STATE+N, 8), (2, 8, size)):
            tensors[f'{part}.{layer}.weight'] = [[0.]*source for _ in range(target)]
            tensors[f'{part}.{layer}.bias'] = [bias if part == 'actor' else 0.]*target
    return dict(schema=SCHEMA, reference=reference, width=8, phases=['clone'], actions=ACTIONS_ID,
                input=digest([FIELDS, HISTORY]), temperature=1., tensors=tensors)


class Fake(Experiment):
    """Real archive, shards and checks. Games, optimizer steps and reviews are written by hand."""
    source, torch = 'sim', FOREIGN
    endings = ('win', 'loss')

    def __init__(self, *args, learner, **kwargs):
        super().__init__(*args, **kwargs)
        self.learner, self.calls, self.fit_error = learner, [], None
        self.clone = weights(self.study.reference)

    def _imitation_policy(self):
        return self.clone

    def _record(self, root, pool, jobs, *, tasks, **settings):
        self.calls.append('games')
        assert tasks == ('ppo',)
        actor = pool.entries['behavior']['controller']['sha256']
        rows = synthetic_summaries(pool, jobs)
        for i, (job, s) in enumerate(zip(jobs, rows, strict=True)):
            seat, target = job['seat'], self.endings[i % len(self.endings)]
            step = dict(hz=2, seat=seat, x=X, state=seat_state(), mask=MASK, expert=1, action=1, suggested=1,
                        probability=.5, outputs=dict(pi=[.5, .5]+[0.]*(N-2), critic=0.), behavior=actor,
                        permission='accepted', forced=False, match=s['match'], family=job['family'],
                        seed=job['seed'], split='train', source=self.source)
            ending = 'timeout' if target == 'unresolved' else 'conquest'
            game = SimpleNamespace(
                ending=ending,
                session=SimpleNamespace(done=True, tick=60), error=None, intervened=False, match=s['match'],
                players={seat: dict(kind='network', sha256=actor, sample=True)}, family=job['family'],
                seed=job['seed'], partition='train', source=self.source, label=lambda _, t=target: t,
                decisions=[dict(step, id=digest([s['match'], k]), tick=30*k, counter=k) for k in range(2)],
                _header=lambda: {}, snapshot=lambda: dict(sha256=digest('end')))
            other = dict(win='loss', loss='win', unresolved='unresolved')[target]
            s.update(source=self.source, status='timeout' if target == 'unresolved' else 'win', ending=ending,
                     winners=dict(win=[seat], loss=[job['against']], unresolved=[])[target], artifact=digest(job))
            s['subject']['target'], s['opponent']['target'] = target, other
            s['recording'] = archive.write(root/'games'/s['artifact']/'recording.json.gz', dict(
                ppo=[data.episode(game, seat, 'ppo', behavior=actor, **settings_only(settings))]))
        archive.write(root/'results.json.gz', rows)
        return rows

    def _fit(self, root, ds, *, step=0, initial=None, previous=None):
        self.calls.append('fit')
        if self.fit_error:
            raise self.fit_error
        cfg = self._settings('ppo', step)
        plan = dict(self.learner.protocol(ds, cfg, initial), torch=self.torch)
        if previous:
            plan['prior_update'] = digest(previous)
        model = weights(self.study.reference, step/8)
        model['phases'] = ['clone', 'ppo']
        curve, start = [], previous['updates'] if previous else 0
        for epoch in range(1, cfg.epochs+1):
            updates = start+epoch*((len(ds['rows'])+cfg.batch-1)//cfg.batch)
            curve.append(dict(epoch=epoch, updates=updates, loss=0., decision_kl=0.))
            state = dict(plan=plan, counts=data.validate(ds), epoch=epoch, updates=updates, curve=list(curve),
                         model=model, optimizer=[dict(step=float(updates))], finished=epoch == cfg.epochs,
                         kl_stop=False)
            archive.write(root/f'epoch-{epoch:06}.json.gz', state)
        archive.write(root/'final.json.gz', state)
        return state

    def _review_policy(self, step, initial, result):
        self.calls.append('review')
        root = self._round(step)/'reward-review'
        rows = [dict(step=step)]
        archive.write(root/'results.json.gz', rows)
        review = dict(update=step, candidate=digest(result['model']), behavior=digest(initial), hold=[],
                      curve=result['curve'], results=digest(rows), schedule=digest(self.study.audit_jobs(step)),
                      investigate=[])
        archive.write(root/'review.json.gz', review)
        return review


def settings_only(settings):
    return {k: settings[k] for k in ('lam', 'gamma')}


def replace(path, value):
    path.unlink()
    archive.write(path, value)


@SIM
class StageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = fixture_plan()
        plan['learner'].update(architecture='summary')
        plan['policy'].update(updates=4)
        cls.study = study.Study(plan)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.learner = load_learner(stack)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ex = Fake(self.study, folder.name, learner=self.learner)
        self.root = self.ex._round(1)
        self.final = self.root/'fit'/'final.json.gz'
        self.review = self.root/'reward-review'/'review.json.gz'

    def files(self):
        return {p.relative_to(self.ex.base).as_posix(): p.read_bytes()
                for p in self.ex.base.rglob('*') if p.is_file()}

    def run_to(self, stage, step=1):
        for f in (stages.sample, stages.fit_policy, stages.audit):
            result = f(self.ex, step)
            if f is stage:
                return result

    def refused(self, stage, message='', step=1):
        """An error neither starts later work nor writes anything."""
        self.ex.calls.clear()
        before = self.files()
        with self.assertRaisesRegex((ValueError, OSError, EOFError), message):
            stage(self.ex, step)
        self.assertEqual(self.ex.calls, [])
        self.assertEqual(self.files(), before)

    def test_each_stage_does_only_its_own_work_and_repeats_freely(self):
        for stage, call, status in ((stages.sample, 'games', 'ready'), (stages.fit_policy, 'fit', 'fitted')):
            first = stage(self.ex, 1)
            self.assertEqual((self.ex.calls, first['status'], first['reused']), ([call], status, False))
            self.ex.calls.clear()
            before = self.files()
            self.assertEqual(stage(self.ex, 1), dict(first, reused=True))
            self.assertEqual((self.ex.calls, self.files()), ([], before))
        review = stages.audit(self.ex, 1)
        self.assertEqual((self.ex.calls, review['candidate']), (['review'], first['candidate']))
        self.ex.calls.clear()
        before = self.files()
        self.assertEqual(stages.audit(self.ex, 1), review)
        self.run_to(stages.audit)
        self.assertEqual((self.ex.calls, self.files()), ([], before))

    def test_four_updates_keep_the_optimizer_lineage(self):
        for step in range(1, 5):
            review = self.run_to(stages.audit, step)
            self.assertEqual((review['update'], review['hold']), (step, []))
        final = archive.read(self.ex._round(4)/'fit'/'final.json.gz')
        self.assertEqual(final['plan']['prior_update'], digest(archive.read(self.ex._round(3)/'fit'/'final.json.gz')))

    def test_finished_foreign_fit_is_audited_without_cuda(self):
        plan = deepcopy(self.study.config)
        plan['learner'].update(device='cuda')
        with tempfile.TemporaryDirectory() as folder:
            self.ex = Fake(study.Study(plan), folder, learner=self.learner)
            self.run_to(stages.fit_policy)
            self.assertNotEqual(self.learner.torch.__version__, FOREIGN)
            self.ex.calls.clear()
            with patch.object(self.learner.torch.cuda, 'is_available', side_effect=AssertionError('CUDA query')), \
                    patch.object(self.learner, 'fit', side_effect=AssertionError('fit')):
                self.assertEqual(stages.fit_policy(self.ex, 1)['torch'], FOREIGN)
                stages.audit(self.ex, 1)
            self.assertEqual(self.ex.calls, ['review'])

    def test_unfinished_foreign_fit_keeps_the_strict_version_rule(self):
        self.run_to(stages.fit_policy)
        self.final.unlink()
        (self.root/'fit'/'epoch-000003.json.gz').unlink()
        self.refused(stages.audit, 'not finished')
        real = Experiment._fit.__get__(self.ex)
        with patch.object(self.ex, '_fit', real), patch.object(self.learner, '_ppo_check'):
            self.refused(stages.fit_policy, 'different fit protocol')

    def test_thin_evidence_is_a_repeatable_hold(self):
        for name, endings, error, calls in (
                ('unresolved', ('unresolved',), None, []),
                ('support', ('win', 'loss'), self.learner.InsufficientSupport('one opponent only'), ['fit'])):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                ex = self.ex = Fake(self.study, folder, learner=self.learner)
                ex.endings, ex.fit_error = endings, error
                self.assertEqual(stages.sample(ex, 1)['censored'] > 0, name == 'unresolved')
                ex.calls.clear()
                held = stages.fit_policy(ex, 1)
                self.assertEqual((held['status'], held['candidate'], ex.calls), ('held', None, calls))
                ex.calls.clear()
                before = self.files()
                review = stages.audit(ex, 1)
                self.assertEqual((review['hold'], review['decision']), (held['hold'], 'insufficient-evidence'))
                self.assertEqual(stages.fit_policy(ex, 1), dict(held, reused=True))
                self.assertTrue(stages.sample(ex, 1)['reused'])
                self.assertEqual((ex.calls, self.files()), ([], before))
                self.refused(stages.sample, 'previous update held', step=2)
                path = ex._round(1)/'reward-review'/'review.json.gz'
                replace(path, dict(review, results=digest('others')))
                self.refused(stages.audit, 'hold does not match')

    def test_other_fit_errors_are_not_evidence(self):
        stages.sample(self.ex, 1)
        self.ex.fit_error = ValueError('CUDA requested but unavailable')
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            stages.fit_policy(self.ex, 1)
        self.assertFalse(self.review.exists() or self.final.exists())
        self.ex.fit_error = None
        self.assertEqual(stages.fit_policy(self.ex, 1)['status'], 'fitted')

    def test_fixture_observations_never_become_a_fit_or_a_hold(self):
        self.ex.source, self.ex.endings = 'synthetic', ('unresolved',)
        stages.sample(self.ex, 1)
        self.refused(stages.fit_policy, 'simulator observations')

    def test_interrupted_sampling_continues(self):
        with patch('training.loop.shards.build', side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            stages.sample(self.ex, 1)
        self.refused(stages.fit_policy, 'sample this update')
        self.refused(stages.audit, 'sample this update')
        self.assertFalse(stages.sample(self.ex, 1)['reused'])

    def test_damaged_samples_stop_every_stage(self):
        self.run_to(stages.fit_policy)
        index = self.root/'datasets'/'ppo'/'index.json.gz'
        shard = next(p for p in index.parent.iterdir() if p != index)
        results = self.root/'results.json.gz'
        manifest, rows = archive.read(index), archive.read(results)
        short = dict(manifest, chunks=manifest['chunks'][1:])
        changes = dict(
            truncated=lambda: shard.write_bytes(shard.read_bytes()[:99]), lost=shard.unlink,
            results=lambda: replace(results, rows[1:]), chunk=lambda: replace(index, short),
            behavior=lambda: replace(index, dict(manifest, behavior=digest('other'))))
        for name, change in changes.items():
            saved = {p: p.read_bytes() for p in (index, shard, results)}
            with self.subTest(name):
                change()
                for stage in (stages.sample, stages.fit_policy, stages.audit):
                    self.refused(stage)
            for p, content in saved.items():
                p.write_bytes(content)
        index.unlink()
        self.refused(stages.sample, 'later stage')
        self.assertFalse(self.review.exists())

    def test_altered_fits_are_never_audited(self):
        self.run_to(stages.fit_policy)
        good = archive.read(self.final)
        last = self.root/'fit'/'epoch-000003.json.gz'

        def changed(edit):
            state = deepcopy(good)
            edit(state)
            return state

        edits = dict(
            data=lambda s: s['plan'].update(data=digest('other')), initial=lambda s: s['plan'].update(initial=None),
            settings=lambda s: s['plan']['settings'].update(lr=.5), extra=lambda s: s['plan'].update(note=1),
            torch=lambda s: s['plan'].update(torch=''), optimizer=lambda s: s['plan'].update(prior_update=digest(1)),
            counts=lambda s: s['counts'].update(samples=1), unfinished=lambda s: s.update(finished=False),
            stop=lambda s: s.update(kl_stop=True), shift=lambda s: s['curve'][-1].update(decision_kl=9.),
            updates=lambda s: s.update(updates=99), moments=lambda s: s['optimizer'][0].update(step=1.),
            curve=lambda s: s['curve'].pop(), phases=lambda s: s['model'].update(phases=['clone']),
            value=lambda s: s['model']['tensors']['reference.2.bias'].__setitem__(0, 1.),
            scale=lambda s: s['model'].update(temperature=2.))
        for name, edit in edits.items():
            with self.subTest(name):
                for path in (self.final, last):
                    replace(path, changed(edit))
                for stage in (stages.fit_policy, stages.audit):
                    self.refused(stage)
        for path in (self.final, last):
            replace(path, good)
        replace(last, changed(lambda s: s['optimizer'][0].update(moment=1.)))
        self.refused(stages.audit, 'digest')
        last.unlink()
        self.refused(stages.audit, 'last checkpoint')
        archive.write(last, good)
        self.final.write_bytes(self.final.read_bytes()[:99])
        self.refused(stages.audit)
        self.assertFalse(self.review.exists())

    def test_saved_review_must_match_this_fit(self):
        review = self.run_to(stages.audit)
        for key in ('candidate', 'behavior', 'schedule', 'results'):
            with self.subTest(key):
                replace(self.review, dict(review, **{key: digest('other')}))
                self.refused(stages.audit)
        replace(self.review, review)
        self.final.unlink()
        self.refused(stages.audit, 'not finished')
        self.refused(stages.fit_policy, 'review without')

    def test_earlier_gates_apply_to_every_stage(self):
        every = (stages.sample, stages.fit_policy, stages.audit)
        with patch.object(self.ex, '_imitation_policy', side_effect=ValueError('imitation held')):
            for stage in every:
                with self.assertRaisesRegex(ValueError, 'imitation held'):
                    stage(self.ex, 1)
        self.run_to(stages.fit_policy)
        for stage in every:
            for step in (0, 5, True, '1'):
                self.refused(stage, 'unplanned', step)
            self.refused(stage, 'not audited', 2)
        review = stages.audit(self.ex, 1)
        for change in (dict(hold=['regression/base']), dict(candidate=digest('other')), dict(update=2)):
            replace(self.review, dict(review, **change))
            for stage in every:
                self.refused(stage, 'held or changed', 2)
        replace(self.review, review)
        self.assertEqual(stages.sample(self.ex, 2)['behavior'], review['candidate'])


if __name__ == '__main__':
    unittest.main()
