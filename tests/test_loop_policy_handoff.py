"""Exchange of update 1 on hand-written trajectories. No match, optimizer, network or real study."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from loop_cases import SIM, complete, micro
from test_loop_pool import synthetic_summaries
from test_loop_stages import Fake, load_learner, replace, weights
from test_loop_study import fixture_plan
from training.loop import archive, data, policy_baseline, shards, stages, study, transfer
from training.loop.experiment import Experiment
from training.loop.protocol import digest


def tool(name):
    # AOE2_sim may have its own tools package, which comes first on the documented test path.
    spec = spec_from_file_location('tools.'+name, Path(__file__).resolve().parents[1]/'tools'/f'{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with patch.dict(sys.modules, {'tools.loop_handoff': tool('loop_handoff')}):
    handoff = tool('loop_policy_handoff')

TORCH = '2.8.0+cu126'
VERSIONS = dict(bot='a'*40, sim='b'*40, torch=TORCH)
RATES = dict(opportunities=4, top_accuracy=.9)
REPORT = dict(nontrivial_fraction=.5, nontrivial_accuracy=.9, always_base_accuracy=.2, override=RATES,
              screen_switch=RATES)


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def fit(ds, settings, *, initial, previous, resume, checkpoint, offsets):
    """What learner.fit returns and saves, with a visible actor change instead of training."""
    from training.loop import data, learner
    learner.prepare(ds, settings, initial)
    model = weights(initial['reference'], .125)
    model['phases'] = ['clone', 'ppo']
    curve = []
    for epoch in range(1, settings.epochs+1):
        updates = epoch*-(-len(ds['rows'])//settings.batch)
        curve.append(dict(epoch=epoch, updates=updates, loss=0., decision_kl=0.))
        state = dict(plan=dict(learner.protocol(ds, settings, initial), torch=TORCH), counts=data.validate(ds),
                     epoch=epoch, updates=updates, curve=list(curve), model=model,
                     optimizer=[dict(step=float(updates))], finished=epoch == settings.epochs, kl_stop=False)
        checkpoint(state)
    return state


class Exchange(Fake):
    """The real clone gate and the real fit wrapper around hand-written games, clone and optimizer."""
    _imitation_policy = Experiment._imitation_policy

    def _fit(self, *args, **kwargs):
        self.calls.append('fit')
        with patch.object(self.learner, 'fit', fit):
            return Experiment._fit(self, *args, **kwargs)

    def recorded(self, chunk):
        """The same opening with real decisions of a tiny scene behind it, as shards.build stores them."""
        ids = dict(reference=self.study.reference, engine=self.study.engine, salt=self.p['salt'])
        run = complete(micro(seed=chunk['seed'], family=chunk['family'], salt=ids['salt'], engine=ids['engine']))
        shard = data.dataset('clone', episodes=[data.episode(run, 1, 'clone')], split='train', **ids)
        key = archive.write(self.home/'reference'/'train'/'datasets'/'clone'/f'{digest(shard)}.json.gz', shard)
        return dict(chunk, split='train', match=run.match, key=key, audits=shard['audits'], stats=data.validate(shard))

    def imitate(self, recorded=False):
        """A finished clone and the reference data it was fitted and judged on."""
        for split in ('train', 'dev'):
            root = self.home/'reference'/split
            rows = synthetic_summaries(self.study.pool(), self.study.reference_jobs(split))
            archive.write(root/'results.json.gz', rows)
            archive.write(root/'games'/digest(split)/'evidence.json.gz', dict(raw=split))
            chunks = [dict(match=r['match'], family=r['job']['family'], seed=r['job']['seed'],
                           source=r['source'], key=digest(['clone', r['match']]), groups=1, audits=[],
                           stats=dict(samples=1)) for r in rows]
            if recorded and split == 'train':
                chunks = [self.recorded(c) for c in {c['seed']: c for c in chunks}.values()]
            archive.write(root/'datasets'/'clone'/'index.json.gz', dict(
                schema=shards.SCHEMA, task='clone', split=split, reference=self.study.reference,
                engine=self.study.engine, salt=self.p['salt'], behavior=None, untriggered=[], results=digest(rows),
                chunks=chunks))
        index = {s: digest(archive.read(self.home/'reference'/s/'datasets'/'clone'/'index.json.gz'))
                 for s in ('train', 'dev')}
        folder, learn = self.home/'heads'/'clone', self.p['learner']
        plan = dict(phase='clone', data=index['train'], torch='2.7.0', settings={
            k: v for k, v in learn.items() if k != 'tasks'} | learn['tasks']['clone'])
        archive.write(folder/'epoch-000001.json.gz', dict(plan=plan, epoch=1, finished=True, model=self.clone))
        archive.write(folder/'final.json.gz', dict(plan=plan, epoch=1, finished=True, model=self.clone))
        key = archive.write(folder/'model.json.gz', self.clone)
        report = dict(REPORT, model=key, dataset=index['dev'])
        archive.write(folder/'assessment.json.gz', report)
        archive.write(folder/'gate.json.gz', dict(model=key, assessment=digest(report), hold=[]))


@SIM
class PolicyHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = fixture_plan()
        plan['learner'].update(architecture='summary')
        plan['settings'].update(gamma=1, lam=1)
        cls.study = study.Study(plan)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.learner = load_learner(stack)
        # Temporary files need no durability, and hundreds of flushes would dominate the run.
        stack.enter_context(patch('os.fsync', lambda fd: None))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.local, self.remote = (self.machine(n) for n in ('local', 'colab'))
        self.bundle, self.back = self.tmp/'in.tar', self.tmp/'out.tar'

    def machine(self, name, plan=None):
        return Exchange(plan or self.study, self.tmp/name/'rl-loop', learner=self.learner)

    def sampled(self, *endings, **options):
        if endings:
            self.local.endings = endings
        self.local.imitate(**options)
        stages.sample(self.local, 1)

    def send(self):
        report = handoff.export(self.local.home, self.bundle, kind='policy-in', versions=VERSIONS)
        transfer.restore(self.bundle, self.remote.base, records=True, expected=report['manifest_sha256'])
        return report

    def finish(self):
        result = stages.fit_policy(self.remote, 1)
        report = handoff.export(self.remote.home, self.back, kind='policy-out', versions=VERSIONS)
        return result, report['manifest_sha256']

    def load(self, key, home=None, **versions):
        return handoff.import_policy(self.back, home or self.local.home, expected=key, versions=versions)

    def refused(self, message, call, *args, **kwargs):
        before = tree(self.tmp)
        # FileNotFoundError comes from a localized OS message on Windows.
        with (self.assertRaises(message) if isinstance(message, type) else
              self.assertRaisesRegex((ValueError, OSError), message)):
            call(*args, **kwargs)
        self.assertEqual(tree(self.tmp), before)
        self.assertEqual(list(self.tmp.rglob('.handoff-*')), [])

    def altered(self, path, change, message, call):
        """One temporary change of an artifact must stop call without any new file."""
        saved = path.read_bytes()
        try:
            change()
            self.refused(message, call)
        finally:
            path.unlink(missing_ok=True)
            path.write_bytes(saved)

    def test_input_is_minimal_and_sufficient(self):
        self.sampled()
        report = self.send()
        self.assertEqual(report['versions'], dict(VERSIONS, kind='policy-in'))
        ex, files, local = self.remote, tree(self.remote.base), tree(self.local.base)
        index = archive.read(self.local._round(1)/'datasets'/'ppo'/'index.json.gz')
        names = ['protocol', 'heads/clone/model', 'heads/clone/assessment', 'heads/clone/gate',
                 'reference/dev/results', 'reference/dev/datasets/clone/index', 'policy/update-00001/results',
                 'policy/update-00001/datasets/ppo/index',
                 *('policy/update-00001/datasets/ppo/'+c['key'] for c in index['chunks'])]
        seeds = {s for group in self.study.seeds.values() for s in group}
        self.assertEqual(set(files), {*(f'{ex.home.name}/{n}.json.gz' for n in names),
                                      *(f'openings/{s}.json.gz' for s in seeds)})
        self.assertEqual(files, {k: local[k] for k in files})
        # The frozen stage accepts the subset without playing anything.
        self.assertTrue(stages.sample(ex, 1)['reused'])
        self.assertEqual((ex.calls, tree(ex.base)), ([], files))

    def test_fit_returns_and_the_local_audit_continues(self):
        self.sampled()
        self.send()
        fitted, key = self.finish()
        self.assertEqual(fitted['status'], 'fitted')
        before = tree(self.local.base)
        report = self.load(key, **VERSIONS)
        after, prefix = tree(self.local.base), self.local.home.name+'/'
        self.assertEqual({k: after[k] for k in before}, before)
        self.assertEqual({k.removeprefix(prefix) for k in set(after)-set(before)}, set(report['added']))
        self.assertEqual([Path(n).name for n in report['added']],
                         [*(f'epoch-{i:06}.json.gz' for i in (1, 2, 3)), 'strata.json.gz', 'final.json.gz'])
        self.assertEqual((report['status'], report['candidate']), ('fitted', fitted['candidate']))
        strata = archive.read(self.local._round(1)/'fit'/'strata.json.gz')
        self.assertEqual(strata['adjustment'], 'other-families-rms')
        self.local.calls.clear()
        self.assertEqual(stages.fit_policy(self.local, 1), dict(fitted, reused=True))
        review = stages.audit(self.local, 1)
        self.assertEqual((self.local.calls, review['candidate']), (['review'], fitted['candidate']))
        # A repeated import after the audit changes nothing.
        final = tree(self.local.base)
        again = self.load(key)
        self.assertEqual((again['added'], again['reused'], tree(self.local.base)), ([], report['added'], final))

    def test_refusal_to_fit_returns_as_the_only_file(self):
        for name, endings in (('unresolved', ('unresolved',)), ('strata', ('win',))):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.tmp = Path(folder)
                self.local, self.remote = (self.machine(n) for n in ('local', 'colab'))
                self.bundle, self.back = self.tmp/'in.tar', self.tmp/'out.tar'
                self.sampled(*endings)
                self.send()
                held, key = self.finish()
                self.assertEqual(held['status'], 'held')
                report = self.load(key)
                self.assertEqual((report['status'], report['candidate'], report['added']),
                                 ('held', None, [handoff.REVIEW]))
                self.assertEqual(stages.audit(self.local, 1)['hold'], held['hold'])
                self.assertNotIn('review', self.local.calls)
                path = self.remote.home/handoff.REVIEW
                review = archive.read(path)

                def export():
                    handoff.export(self.remote.home, self.tmp/'x.tar', kind='policy-out', versions=VERSIONS)

                for key, value in dict(results=digest(0), behavior=digest(0), schedule=digest(0), hold=[],
                                       update=2).items():
                    self.altered(path, lambda k=key, v=value: replace(path, dict(review, **{k: v})),
                                 'hold does not match', export)
                archive.write(self.remote._round(1)/'fit'/'epoch-000001.json.gz', dict(epoch=1))
                self.refused('both a hold and a fit', export)

    def test_only_a_passed_clone_and_its_own_samples_are_sent(self):
        self.sampled()
        home, root = self.local.home, self.local._round(1)
        clone, samples = home/'heads'/'clone', root/'datasets'/'ppo'

        def export():
            handoff.export(home, self.bundle, kind='policy-in', versions=VERSIONS)

        gate, model = (archive.read(clone/f'{n}.json.gz') for n in ('gate', 'model'))
        index, results = archive.read(samples/'index.json.gz'), archive.read(root/'results.json.gz')
        dev = home/'reference'/'dev'/'results.json.gz'
        shard = samples/f'{index["chunks"][0]["key"]}.json.gz'
        outside = self.tmp/'outside.json.gz'
        archive.write(outside, archive.read(shard))

        def link():
            shard.unlink()
            shard.symlink_to(outside)

        cases = [(clone/'gate.json.gz', dict(gate, hold=['no-choice']), 'did not pass'),
                 (clone/'gate.json.gz', dict(gate, model=digest(0)), 'another clone'),
                 (clone/'model.json.gz', dict(model, temperature=2.), 'another clone'),
                 (dev, archive.read(dev)[1:], 'digest'),
                 (samples/'index.json.gz', dict(index, behavior=digest(0)), 'another policy or study'),
                 (samples/'index.json.gz', dict(index, reference=digest(0)), 'another policy or study'),
                 (samples/'index.json.gz', dict(index, chunks=index['chunks'][1:]), 'incomplete data set'),
                 (samples/'index.json.gz', dict(index, chunks=[dict(index['chunks'][0], key='../../x'),
                                                               *index['chunks'][1:]]), 'shard name'),
                 (root/'results.json.gz', results[1:], 'digest')]
        for path, value, message in cases:
            with self.subTest(path=path.name, message=message):
                self.altered(path, lambda p=path, v=value: replace(p, v), message, export)
        for message, change in ((FileNotFoundError, shard.unlink), ('ordinary', link),
                                ('digest', lambda: replace(shard, dict(archive.read(shard), salt='x'))),
                                (EOFError, lambda: shard.write_bytes(shard.read_bytes()[:99]))):
            with self.subTest(shard=message):
                self.altered(shard, change, message, export)
        final = clone/'final.json.gz'
        self.altered(final, lambda: replace(final, dict(archive.read(final), finished=False)),
                     'head from other', export)
        self.refused('outside the archive', handoff.export, home, home/'x.tar', kind='policy-in', versions=VERSIONS)
        export()

    def test_a_clone_with_a_frozen_control_is_sent_like_any_other(self):
        self.sampled(recorded=True)
        folder, ref = self.local.home/'heads'/'clone', self.local.home/'reference'
        train = shards.open_index(ref/'train'/'datasets'/'clone')
        control = policy_baseline.freeze(train, self.local.clone)
        self.assertTrue(control['table']['menus'])
        report = dict(archive.read(folder/'assessment.json.gz'), menu_comparison=dict(
            artifact=digest(control), **{k: control[k] for k in ('train', 'source_model', 'parameters')}))
        replace(folder/'assessment.json.gz', report)
        replace(folder/'gate.json.gz', dict(archive.read(folder/'gate.json.gz'), assessment=digest(report)))

        def export():
            return handoff.export(self.local.home, self.bundle, kind='policy-in', versions=VERSIONS)

        self.refused('menu-controls', export)
        archive.write(folder/'menu-controls.json.gz', dict(control, train=digest(0)))
        self.refused('digest', export)
        replace(folder/'menu-controls.json.gz', control)
        # Without the train decisions nobody can tell whether the control is legal.
        shard = ref/'train'/'datasets'/'clone'/(train.index['chunks'][0]['key']+'.json.gz')
        saved = shard.read_bytes()
        shard.unlink()
        with self.assertRaisesRegex(FileNotFoundError, shard.name):
            export()
        self.assertFalse(self.bundle.exists())
        shard.write_bytes(saved)
        self.send()
        # The PPO side needs the gated model only, exactly as before.
        self.assertEqual({p.name for p in (self.remote.home/'heads'/'clone').iterdir()},
                         {f'{n}.json.gz' for n in ('model', 'assessment', 'gate')})
        self.assertEqual(self.finish()[0]['status'], 'fitted')

    def test_a_stored_gate_is_not_trusted_alone(self):
        self.sampled()
        folder = self.local.home/'heads'/'clone'
        report = dict(archive.read(folder/'assessment.json.gz'), nontrivial_accuracy=.1)
        replace(folder/'assessment.json.gz', report)
        replace(folder/'gate.json.gz', dict(archive.read(folder/'gate.json.gz'), assessment=digest(report)))
        self.refused('did not pass', handoff.export, self.local.home, self.bundle, kind='policy-in', versions=VERSIONS)

    def test_fitted_updates_are_not_sent_again(self):
        self.sampled()
        stages.fit_policy(self.local, 1)
        self.refused('already has a fit', handoff.export, self.local.home, self.bundle, kind='policy-in',
                     versions=VERSIONS)

    def test_unfinished_or_altered_fits_are_not_returned(self):
        self.sampled()
        self.send()

        def export(**versions):
            handoff.export(self.remote.home, self.back, kind='policy-out', versions=dict(VERSIONS, **versions))

        self.refused('not finished', export)
        stages.fit_policy(self.remote, 1)
        self.refused('fitted with torch', export, torch='2.9.0')
        folder = self.remote._round(1)/'fit'
        final, last = folder/'final.json.gz', folder/'epoch-000003.json.gz'
        good = archive.read(final)
        edits = {
            'other data, settings or policy': dict(
                data=lambda s: s['plan'].update(data=digest(0)), initial=lambda s: s['plan'].update(initial=digest(0)),
                settings=lambda s: s['plan']['settings'].update(lr=.5),
                seed=lambda s: s['plan']['settings'].update(seed=self.study.config['learner']['seed']),
                lineage=lambda s: s['plan'].update(prior_update=digest(0)),
                counts=lambda s: s['counts'].update(samples=1)),
            'altered fit': dict(
                finished=lambda s: s.update(finished=False), stop=lambda s: s.update(kl_stop=True),
                shift=lambda s: s['curve'][-1].update(decision_kl=9.), updates=lambda s: s.update(updates=99),
                moments=lambda s: s['optimizer'][0].update(step=1.)),
            'training curve': dict(curve=lambda s: s['curve'].pop()),
            'unrelated weights': dict(
                phases=lambda s: s['model'].update(phases=['clone']),
                value=lambda s: s['model']['tensors']['reference.2.bias'].__setitem__(0, 1.))}
        for message, group in edits.items():
            for name, edit in group.items():
                with self.subTest(name):
                    state = deepcopy(good)
                    edit(state)
                    for path in (final, last):
                        replace(path, state)
                    self.refused(message, export)
        for path in (final, last):
            replace(path, good)
        first, strata = folder/'epoch-000001.json.gz', folder/'strata.json.gz'
        for path, value, message in (
                (final, None, 'not finished'), (first, None, 'missing or unexpected'),
                (strata, None, 'missing or unexpected'), (last, dict(good, note=1), 'digest'),
                (first, dict(archive.read(first), plan=dict(good['plan'], data=digest(0))), 'another fit'),
                (strata, dict(archive.read(strata), adjustment='ordinary-gae'), 'digest')):
            with self.subTest(path=path.name, message=message):
                self.altered(path, lambda p=path, v=value: p.unlink() if v is None else replace(p, v),
                             message, export)
        (folder/'.partial-x').write_bytes(b'')
        self.refused('unexpected', export)
        (folder/'.partial-x').unlink()
        export()

    def test_import_takes_only_the_matching_result(self):
        self.sampled()
        sent = self.send()['manifest_sha256']
        _, key = self.finish()
        self.refused('digest', self.load, '0'*64)
        self.refused('manifest digest', self.load, None)
        self.refused('versions', self.load, key, bot='c'*40)
        self.refused('versions', handoff.import_policy, self.bundle, self.local.home, expected=sent)
        raw = self.back.read_bytes()
        self.back.write_bytes(raw[:-600]+b'x'+raw[-599:])
        self.refused('damaged', self.load, key)
        self.back.write_bytes(raw)
        plan = deepcopy(self.study.config)
        plan['learner']['tasks']['ppo']['lr'] = .0002
        other = self.machine('other', study.Study(plan))
        other.freeze()
        self.refused('another study', self.load, key, other.home)
        # The same study elsewhere, but its games were played by another clone.
        twin = self.machine('twin')
        twin.clone = weights(self.study.reference, .5)
        twin.imitate()
        stages.sample(twin, 1)
        self.refused('other data', self.load, key, twin.home)
        opening = next((self.local.base/'openings').iterdir())
        self.altered(opening, lambda: replace(opening, dict(test_owner='another')), 'digest', lambda: self.load(key))
        extra = ['heads/clone/model', 'policy/update-00001/results', 'policy/update-00001/reward-review/results']
        for i, name in enumerate(extra):
            with self.subTest(name):
                stage = self.tmp/f'forged-{i}'/'rl-loop'
                transfer.restore(self.back, stage)
                archive.write(stage/self.local.home.name/f'{name}.json.gz', dict(extra=True))
                bundle = self.tmp/f'{i}.tar'
                forged = transfer.pack(stage, self.local.home.name, bundle, dict(VERSIONS, kind='policy-out'))
                self.refused('outside the declared', handoff.import_policy, bundle, self.local.home,
                             expected=forged['manifest_sha256'])
        self.load(key)

    def test_existing_work_is_never_replaced(self):
        self.sampled()
        self.send()
        _, key = self.finish()
        folder = self.local._round(1)/'fit'
        archive.write(folder/'epoch-000001.json.gz', dict(epoch=1))
        self.refused('digest', self.load, key)
        shutil.rmtree(folder)
        archive.write(folder/'epoch-000004.json.gz', dict(epoch=4))
        self.refused('other files', self.load, key)
        shutil.rmtree(folder)
        review = self.local.home/handoff.REVIEW
        archive.write(review, dict(candidate=None))
        self.refused('review of another', self.load, key)
        shutil.rmtree(review.parent)
        elsewhere = self.tmp/'elsewhere'
        elsewhere.mkdir()
        folder.symlink_to(elsewhere)
        self.refused('ordinary', self.load, key)
        folder.unlink()
        # A late writer wins, and the import can be repeated once that is resolved.
        link, target = os.link, folder/'strata.json.gz'

        def late(source, path):
            if Path(path) == target:
                target.write_bytes(b'another writer')
            link(source, path)

        with patch('os.link', late), self.assertRaises(OSError):
            self.load(key)
        self.assertEqual(target.read_bytes(), b'another writer')
        self.assertFalse((folder/'final.json.gz').exists())
        target.unlink()
        self.assertEqual([Path(n).name for n in self.load(key)['added']], ['strata.json.gz', 'final.json.gz'])
        self.assertEqual(tree(folder), tree(self.remote._round(1)/'fit'))

    def test_command_line(self):
        def run(*args):
            out = io.StringIO()
            with redirect_stdout(out):
                handoff.main([str(a) for a in args])
            return json.loads(out.getvalue())

        self.sampled()
        flags = [v for k in VERSIONS for v in ('--'+k, VERSIONS[k])]
        report = run('export', self.local.home, self.bundle, '--kind', 'policy-in', *flags)
        transfer.restore(self.bundle, self.remote.base, expected=report['manifest_sha256'])
        stages.fit_policy(self.remote, 1)
        report = run('export', self.remote.home, self.back, '--kind', 'policy-out', *flags)
        pin = ('--manifest-sha256', report['manifest_sha256'])
        self.assertEqual(run('import', self.back, self.local.home, *pin, *flags)['status'], 'fitted')
        with self.assertRaisesRegex(SystemExit, 'import refused'):
            run('import', self.back, self.local.home, '--manifest-sha256', '0'*64)


if __name__ == '__main__':
    unittest.main()
