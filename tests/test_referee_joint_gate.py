"""One study from its diagnosis to the sealed permit: every entry that starts something asks both checks.

The open package may be of this code or of an earlier exporter, and the study properly registered and proved or
not. Only one of the four combinations may start a fit of the referee, a permit or a sealed game. The commands,
the reports and the verdicts are the real ones, no verdict is replaced. Stand-ins are the world, where only the
clock runs, the numbers of the published comparison, the optimizers and the sealed game. The model plan is a
public one that asks for two openings instead of a hundred. Nothing is simulated, fitted or recorded as sealed.
"""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests import still_engine, test_open_study as base
from tests.loop_cases import SIM
from tests.test_referee_open_gate import Reached, optimizers, reached, tree
from tools import referee_sealed_host as host_cli, referee_value as value_cli
from training.loop import __main__ as loop_cli, archive, engines, study
from training.loop.protocol import digest, encode, load
from training.open_data import gate, sheet as sheets
from training.referee_data import collection, package, registry as studies, replay, schema, sealed_host, tasks
from training.referee_value import contract, store, study as referee

tool = base.tool
# PR88 before the merge: the same training/loop, so the same games, but another exporter.
EARLIER = '66c0c2be4d46535f5b5450a83aa0b6bddcaa5ff4'
APPROVAL = 'public rehearsal of the four combinations'
SHORT, LONG, LIMIT, STEP = 18, 630, 660, 60     # seconds. Trends of ten minutes need one long opening

EXPORT = '''
import json, sys
sys.path[:0] = sys.argv[1:4]
home, out, cache, plan, long = json.loads(sys.argv[4])
from sim.session import Session
from still_engine import _step
from training.loop.pool import build_id
from training.loop.protocol import digest, encode, load
from training.referee_data import batches, collection, replay, tasks


def step(self, orders=None, *, ticks=None):
    seed = self._world.seed
    return _step(%d if seed in long else %d, 'win', (1+(seed+1) %% 2,))(self, orders, ticks=ticks)


def isolated(engine, job, *, timeout, version):
    job = json.loads(encode(dict(job, version=version)))
    return json.loads(encode(tasks.engine_forms(job['games'], job['book']) if job['task'] == 'configs'
                             else batches.replay_batch(job)))


Session.step, replay.isolated, replay.checkout = step, isolated, lambda *a: None
replay.identities = lambda version: digest(build_id())
collection.collect(home, out, engine=out+'-engine', cache=cache, sealed_schedule=load(plan))
''' % (LONG, SHORT)


@contextmanager
def world(long):
    from sim.session import Session

    def step(self, orders=None, *, ticks=None):
        seed = self._world.seed
        return still_engine._step(LONG if seed in long else SHORT, 'win', (1+(seed+1) % 2,))(self, orders, ticks=ticks)
    with patch.object(Session, 'step', step):
        yield


class Joint(base.World):
    """One registered and proved study with an export of this code, one of the earlier code, and a selection on each."""
    def use(self, cells):
        super().use(1)
        self.sheet['matrix']['cells'][0].update(limit_s=LIMIT)
        self.sheet['common']['case']['game'].update(interval=STEP)
        self.sheet['common']['settings'].update(period=STEP)
        self.path.write_text(json.dumps(self.sheet), encoding='utf8')

    def setUp(self):
        super().setUp()
        self.enterContext(optimizers())
        # The loaders before both optimizers are the real ones. Only the checks that need torch are missing.
        learner = sys.modules['training.loop.learner']
        learner.prepare = learner.support_q = lambda *_, **__: None
        learner.Fit = lambda *args, **options: NS(args=args, **options)
        self.enterContext(patch.object(sys, 'path', list(sys.path)))
        self.enterContext(patch.object(sealed_host, 'isolated', self.worker))
        plan = referee.load_plan()
        self.model_plan = self.root/'qa-model-plan.json'
        self.model_plan.write_text(json.dumps(dict(plan, min_families=dict.fromkeys(plan['min_families'], 2))))
        self.enterContext(patch.object(referee.load_plan, '__defaults__', (self.model_plan,)))
        formal = sheets.formal(self.sheet, self.cells[0], sheets.PARENTS)
        self.long = study.assignments(formal)['train'][:1]
        self.enterContext(world(self.long))
        self.formal = self.root/'formal.json'
        self.formal.write_text(json.dumps(formal), encoding='utf8')
        self.asked = []
        self.prepare()

    def worker(self, engine, job, *, timeout, version, lock=None):
        """The engine still confirms its settings. The first sealed game is the sentinel."""
        if job['task'] == 'configs':
            return json.loads(encode(tasks.engine_forms(job['games'], job['book'])))
        self.assertFalse(lock.closed)
        self.asked.append(job)
        raise Reached

    # --- the one path up to a published comparison ---

    def prepare(self):
        self.call('freeze')
        self.assertEqual(self.finish(self.cells[0])['verdict']['parents']['status'], 'pass')
        self.home = Path(self.call('freeze', '--part', 'formal')['home'])
        self.data, self.opened = self.home.parent, self.home/'open'
        self.schedule = self.opened/tool.SEALED
        self.call('collect', '--part', 'formal')
        old = self.earlier_export()     # beside the export of this code, in a process of its own
        collection.collect(self.home, self.root/'new', engine=self.root/'engine', cache=self.root/'cache',
                           sealed_schedule=load(self.schedule))
        self.assertEqual(old.wait(), 0)
        self.registry, self.host = studies.create(self.root/'registry'), sealed_host.create_root(self.root/'sealed'/'host')
        for name in ('new', 'old'):
            self.publish(name)
        self.permit = self.approve('new')['permit']         # shown, nothing written

    def earlier_export(self):
        for name in ('code', 'helper'):
            (self.root/name).mkdir()
        made = subprocess.run(['git', 'archive', EARLIER, 'training', 'tools'], cwd=base.ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, check=False)
        if made.returncode:
            self.skipTest('the earlier exporter is not in this clone')
        subprocess.run(['tar', '-x', '-C', str(self.root/'code')], input=made.stdout, check=True)
        shutil.copy(still_engine.__file__, self.root/'helper')
        return subprocess.Popen([
            sys.executable, '-I', '-B', '-c', EXPORT, str(engines.package().parent), str(self.root/'code'),
            str(self.root/'helper'), json.dumps([*map(str, (self.home, self.root/'old', self.root/'old-cache', self.schedule)),
                                                 self.long])])

    def opened_study(self, name):
        return referee.Study(self.root/name/'package', referee.load_plan(), self.root/'fits', registry=self.registry,
                             collection=self.root/name, sources=self.home)

    def publish(self, name):
        """What calibrate and compare leave behind. The real Study._selection reads it, no model was fitted."""
        run = self.opened_study(name)
        bound = run.binding(run.training()[0])
        for architecture, view in referee.VARIANTS:
            for seed in run.plan['seeds']:
                store.write(run._folder(architecture, view, seed)/'calibrated.json.gz', dict(
                    binding=bound, architecture=architecture, view=view, seed=seed, stand_in='no model was fitted',
                    trained=dict(epochs=run.plan['epochs'])))
        store.write(run.root/'compare.json.gz', dict(
            schema=referee.COMPARE, study=run.id, proof=run.proof, selected='linear-snapshot', artifacts=run._frozen(),
            gate=dict(eligible=True, reasons=[])))

    # --- the real commands ---

    def referee_cli(self, stage, name, *more):
        with redirect_stdout(io.StringIO()) as text:
            code = value_cli.main([stage, str(self.root/name/'package'), *map(str, (
                '--collection', self.root/name, '--sources', self.home, '--plan', self.model_plan, '--out',
                self.root/'fits', '--registry', self.registry.root, *more))])
        return code, json.loads(text.getvalue().splitlines()[-1])

    def sealed_cli(self, command, name, *more):
        """The report of the host. A refusal is raised, so that all entries are compared alike."""
        with redirect_stdout(io.StringIO()) as text, redirect_stderr(io.StringIO()):
            host_cli.main([command, *map(str, (
                self.home, '--sealed-schedule', self.schedule, '--registry', self.registry.root, '--root', self.host.root,
                '--collection', self.root/name, '--out', self.root/'fits', '--plan', self.model_plan, *more))])
        report = json.loads(text.getvalue())
        if report['status'] in ('INVALID', 'BLOCKED', 'MISMATCH'):
            raise ValueError(report['reason'])
        return report

    def approve(self, name, *more):
        return self.sealed_cli('approve', name, '--approval', APPROVAL, *more)

    def record(self, name):
        return self.sealed_cli('record', name, '--engine', self.root/'engine', '--limit', 1, '--max-minutes', 5,
                               '--timeout', 60, '--min-free-mb', 1)

    def loop_cli(self, stage, *more):
        with redirect_stdout(io.StringIO()):
            loop_cli.main([stage, '--plan', str(self.formal), *self.shared, '--data-root', str(self.root/'data'), *more])

    def referee_entries(self, name):
        """Whatever would fit the referee or give its sealed games away. A shown permit counts as well."""
        return dict(fit=lambda: self.referee_cli('fit', name, '--confirm-training'), study=self.opened_study(name).fit,
                    show=lambda: self.approve(name), confirm=lambda: self.approve(name, '--confirm', self.permit))

    def direct_entries(self, run):
        """The two functions behind those commands, on a study that is already open."""
        return dict(study=run.fit, confirm=lambda: sealed_host.approve(
            self.home, load(self.schedule), registry=self.registry.root, root=self.host.root, run=run, approval=APPROVAL,
            confirm=self.permit))

    def seat_entries(self):
        return dict(reference=lambda: self.loop_cli('reference'), loop=lambda: self.loop_cli('fit', '--heads', 'value'),
                    tool=lambda: self.call('fit', '--heads', 'value', '--collection', str(self.root/'new')),
                    collect=lambda: self.call('collect', '--part', 'formal'))

    def everything(self):
        return {n: tree(self.root/n) for n in ('data', 'registry', 'sealed', 'fits', 'new', 'old')}

    def refused(self, reason, **calls):
        before = self.everything()
        with patch.object(archive, 'play', reached):
            for name, call in calls.items():
                with self.subTest(name, reason=reason), self.assertRaisesRegex((ValueError, OSError), reason):
                    call()
        self.assertEqual(self.everything(), before)

    @contextmanager
    def changed(self, path, content):
        """Another content for one file, or none, and afterwards the original again."""
        kept = path.read_bytes() if path.exists() else None
        path.unlink(missing_ok=True)
        if content is not None:
            path.write_bytes(content)
        try:
            yield
        finally:
            path.unlink(missing_ok=True)
            if kept is not None:
                path.write_bytes(kept)

    def damages(self):
        """(name, file, content) of a missing or wrong registration, selection, schedule and replay proof."""
        def packed(name, body):
            path = self.root/'packed'/f'{name}.json.gz'
            archive.write(path, body)
            return path.read_bytes()
        registration, selection = (self.opened/n for n in (gate.REGISTRATION, gate.SELECTION))
        cell = next(self.data.glob(self.cells[0]+'-*'))/'pilot'
        proofs = sorted((cell/'replayed-forks').iterdir())
        whole = proofs[0].read_bytes()
        parent = {k: v for k, v in archive.read(proofs[0]).items()}
        parent.update(role='parent', branches=False)
        later = collection.plan_sealed(self.home, 2, after=max(load(self.schedule)['seeds']))
        yield 'no registration', registration, None
        yield 'registration of another mode', registration, packed('mode', dict(archive.read(registration), mode='full'))
        yield 'no selection', selection, None
        yield 'selection of another mode', selection, packed('selection', dict(archive.read(selection), mode='full'))
        yield 'another sealed schedule', self.schedule, self.saved(later)
        yield 'no proof', proofs[0], None
        yield 'parent proof as fork proof', proofs[0], packed('parent', parent)
        yield 'proof of another game', proofs[0], proofs[1].read_bytes()
        yield 'truncated proof', proofs[0], whole[:len(whole)//2]
        yield 'other number of forks', proofs[0], packed('forks', dict(archive.read(proofs[0]), forks=1))

    def saved(self, body):
        path = self.root/'packed'/'schedule.json'
        path.parent.mkdir(exist_ok=True)
        collection.save(path, body)
        return path.read_bytes()


@SIM
class EarlierPackageTests(Joint):
    def test_a_proved_study_starts_nothing_on_an_earlier_package(self):
        old, new = (package.manifest(self.root/n/'package') for n in ('old', 'new'))
        self.assertEqual({k for k in new if old[k] != new[k]}, {'producer', 'package'})
        self.assertEqual((old['schema'], old['engine']['build']), (schema.V3.package, schema.V3.build))
        entries = self.referee_entries('old')
        self.refused('outdated-package/producer.*Collect the same recordings again', fit=entries['fit'], study=entries['study'])
        self.refused('open_package_of_another_version/producer', show=entries['show'], confirm=entries['confirm'])
        # Everything that only reads goes on, and the other heads do not depend on this exporter.
        before = tree(self.root/'old')
        code, report = self.referee_cli('inspect', 'old')
        self.assertEqual((code, report['formal']['reasons']), (1, ['outdated-package/producer']))
        found = collection.confirm(self.root/'old', self.home)
        self.assertEqual((found['holds'], found['package']), ([], old['package']))
        self.assertEqual(package.verify(self.root/'old'/'package')['package'], old['package'])
        self.assertGreater(len(contract.load(self.root/'old'/'package')), 0)
        self.assertEqual(self.opened_study('old')._selection()['selected'], 'linear-snapshot')
        heads = self.call('quality', '--collection', str(self.root/'old'))['admission']['heads']
        self.assertEqual((heads['referee']['reasons'], heads['value']['admitted']), (['outdated-package/producer'], True))
        self.assertEqual(tree(self.root/'old'), before)


@SIM
class UnprovedTests(Joint):
    WHY = ('never selected|not registered|another study|or none|sealed schedule|other-sealed-schedule|selection_of_another'
           '|registration.json.gz|selection.json.gz|selected no formal study yet')
    OLD = 'outdated-package/producer|open_package_of_another_version/producer'

    def test_no_package_starts_anything_for_an_unregistered_or_unproved_study(self):
        """What the study lacks and what the package lacks refuse alone, so neither check hides the other."""
        run, seats = self.opened_study('new'), self.seat_entries()
        for i, (name, path, content) in enumerate(self.damages()):
            with self.subTest(name), self.changed(path, content):
                self.refused(self.WHY, **self.direct_entries(run), **seats)
                if name in ('no registration', 'parent proof as fork proof'):       # also through every command
                    self.refused(self.WHY, **self.referee_entries('new'))
                    old = self.referee_entries('old')
                    self.refused(self.OLD, fit=old['fit'], confirm=old['confirm'])
        self.assertEqual(i, 9)
        self.assertEqual({p.name for p in self.registry.root.iterdir()}, {studies.HEAD})
        self.assertFalse((self.host.root/'games').exists())


@SIM
class StartTests(Joint):
    def test_the_current_and_proved_study_reaches_every_start(self):
        self.check_current_and_proved()
        self.check_lost_after_the_permit()

    def check_current_and_proved(self):
        """The proved study reaches every start, and all of them name one study."""
        verdict = self.call('quality', '--collection', str(self.root/'new'))['admission']
        self.assertEqual(verdict['admitted'], ['clone', 'value', 'referee'])        # no fork was played, so no Q
        self.refused('fit held: q: .*no-intervention-opportunities',
                     q=lambda: self.call('fit', '--heads', 'q', '--collection', str(self.root/'new')))
        before = tree(self.root/'data')
        for name in ('tool', 'loop'):       # the tool files the admission that the older command needs
            with self.subTest(name), self.assertRaises(Reached):
                self.seat_entries()[name]()
        made = {k for k in tree(self.root/'data') if k not in before}
        self.assertEqual(len([k for k in made if '/open/admission-' in k]), 1)
        self.assertFalse([k for k in made if 'model' in k or 'epoch' in k])
        self.assertEqual(self.referee_cli('inspect', 'new')[0], 0)
        fits = tree(self.root/'fits')
        for name in ('fit', 'study'):
            with self.subTest(name), self.assertRaises(Reached):
                self.referee_entries('new')[name]()
        run = self.opened_study('new')
        self.assertEqual(set(tree(self.root/'fits'))-set(fits), {f'{run.id}/plan.json.gz'})     # and no model
        # A permit binds the registered study, its schedule and the selection. Only then a game could start.
        self.refused('no_recording_permit', record=lambda: self.record('new'))
        self.assertEqual(self.approve('new', '--confirm', self.permit)['status'], 'APPROVED')
        _, body = self.registry.permit(digest(load(self.schedule)))
        registered = archive.read(self.opened/gate.REGISTRATION)
        self.assertEqual((body['proof'], body['study'], body['selection'], body['synthetic']),
                         (run.proof, run.id, digest(run._selection()), False))
        self.assertEqual((body['proof']['study'], body['schedule'], verdict['study'], verdict['registration']),
                         (registered['study'], registered['sealed'], registered['study'], digest(registered)))
        with self.assertRaises(Reached):
            self.record('new')
        first = load(self.schedule)['jobs'][0]
        self.assertEqual([j['job'] for j in self.asked], [first['job']])
        self.assertEqual([p.name for p in self.host.folder(first['task']).iterdir()], ['attempt-0001.json'])
        self.assertFalse((self.registry.root/'receipts').exists())

    def check_lost_after_the_permit(self):
        """A permit outlives no registration: neither the next game nor the final authorization starts without it."""
        run, plan = self.opened_study('new'), load(self.schedule)
        raw = collection.sealed_request(self.home, plan, {r['task']: dict(
            recording=f'/absent/{r["task"]}', sha256=digest(r['task']), identity=digest(r['expected']))
            for r in plan['jobs']}, self.registry.id)
        request = self.root/'request.json'
        request.write_bytes(encode(raw))
        self.refused('open_package_of_another_version/producer', record=lambda: self.record('old'))
        self.refused('fit held: referee: outdated-package/producer', old=lambda: self.opened_study('old').authorize(request))
        self.refused('sealed_schedule_incomplete', authorize=lambda: run.authorize(request))
        with self.changed(self.opened/gate.REGISTRATION, None):
            self.refused('formal_study_not_admitted: this formal study is not registered', record=lambda: self.record('new'),
                         show=lambda: self.approve('new'))
            self.refused('this formal study is not registered', authorize=lambda: run.authorize(request))
        self.assertEqual(len(self.asked), 1)
        self.assertEqual(replay.export(self.root/'engine', raw, self.root/'x', registry=self.registry.root)['reason'],
                         'sealed_test_partition')


if __name__ == '__main__':
    unittest.main()
