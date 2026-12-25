"""The sealed recording host on hand-written recordings. No real game is stepped and no sealed game exists.

The study, collection, registry, schedule and every file check are the real ones. Three things are stand-ins:
the engine worker, the published selection (no model is fitted) and the registry, a throwaway folder.
PublishedTests read their selections from published files with the real Study._selection. ProcessTests kill
real host processes with real workers, only the game inside is a stand-in.
The real engine is covered by `tools/referee_sealed_host.py qa`, for Dot only.
"""
import ast
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests import test_referee_collection as base
from tests.loop_cases import SIM
from tests.still_engine import still
from tools import referee_sealed_host as cli
from training.loop import archive
from training.loop.protocol import digest, encode, load, save, sealed
from training.referee_data import collection, joint, package, pilot, registry as studies, replay, schema, sealed_host, tasks
from training.referee_data.sealed_host import qa
from training.referee_value import contract, readiness, store, study as referee

ROOT = Path(__file__).resolve().parents[1]
FAMILIES, GAMES = 2, 4
HOUR = 3600
ISOLATED = sealed_host.isolated     # the real one, HostCase replaces it


class Engine:
    """Stands in for the isolated worker. It writes the recording file as the real one does."""
    def __init__(self, case):
        self.case, self.played, self.fail, self.change = case, [], {}, {}

    def __call__(self, engine, job, *, timeout, version, lock=None):
        if job['task'] == 'configs':
            return self.case.worker.isolated(engine, job, timeout=timeout, version=version)
        self.case.assertFalse(lock.closed)      # every game is played under the lock of its root
        job = json.loads(encode(job))       # what really crosses the process boundary
        task = digest(job['job'])
        self.played.append(task)
        self.job = job
        if task in self.fail:
            raise self.fail[task]
        settings = json.loads(job['settings'])
        snap = base.snapshot(self.case.frozen, job['job'], job['source'], **{
            'top': {k: v for k, v in settings.items() if v is not None}, **self.change.get(task, {})})
        archive.write(job['recording'], snap['body'])
        return tasks.declaration(snap)


class HostCase(base.Case):
    purpose = None

    def study(self, *args, **options):
        if self.purpose:
            options['body'] = base.protocol(dict(base.plan(), purpose=self.purpose))
        return super().study(*args, **options)

    def setUp(self):
        super().setUp()
        self.engine = Engine(self)
        self.enterContext(patch.object(sealed_host, 'isolated', self.engine))
        self.plan = collection.plan_sealed(self.home, FAMILIES)
        self.registry = studies.create(self.root/'registry')
        self.host = sealed_host.create_root(self.root/'sealed'/'host')
        self.places = dict(registry=self.registry.root, root=self.host.root)
        self.tasks = [r['task'] for r in self.plan['jobs']]

    def formal(self):
        self.collect(sealed_schedule=self.plan)
        self.run_ = self.opened()

    def opened(self, seeds=(0, 1, 2), eligible=True, folder='out', out='fits'):
        run = referee.Study(self.root/folder/'package', dict(referee.load_plan(), seeds=list(seeds)), self.root/out,
                            registry=self.registry, collection=self.root/folder, sources=self.home)
        # Stands in for a finished comparison of this very study. Nothing is fitted or written.
        run._selection = lambda: dict(study=run.id, proof=run.proof, selected='linear-snapshot',
                                      gate=dict(eligible=eligible, reasons=[]))
        return run

    def approve(self, run, **changes):
        ask = {**self.places, 'approval': 'hand-written test', **changes}
        shown = sealed_host.approve(self.home, self.plan, run=run, **ask)
        return sealed_host.approve(self.home, self.plan, run=run, confirm=shown['permit'], **ask)

    def record(self, limit=GAMES, run=None, **changes):
        return sealed_host.record(self.home, self.plan, **{**self.places, **dict(
            run=run or getattr(self, 'run_', None), engine=self.root/'engine', limit=limit, max_seconds=10*HOUR,
            timeout=HOUR, min_free=1), **changes})

    def refuse(self, reason, act):
        with self.assertRaises(ValueError) as caught:
            act()
        self.assertIn(reason, str(caught.exception))

    def file(self, task, name=sealed_host.RECORDING):
        return self.host.folder(task)/name


class FormalTests(HostCase):
    def setUp(self):
        super().setUp()
        self.formal()

    def test_the_whole_schedule_reaches_the_existing_authorization(self):
        self.refuse('no_recording_permit', self.record)
        permit = self.approve(self.run_)['permit']
        first = self.record(1)
        self.assertEqual((first['status'], first['counts']['recorded'], first['permit']), ('INCOMPLETE', 1, permit))
        self.refuse('sealed_schedule_incomplete', lambda: sealed_host.mapping(self.home, self.plan, **self.places))
        rest = self.record()
        self.assertEqual((rest['status'], rest['reused'], len(rest['recorded'])), ('COMPLETE', 1, 3))
        self.assertEqual(self.engine.played, self.tasks)        # schedule order, each once
        before = self.tree(self.host.root)
        idle = self.record()
        self.assertEqual((idle['recorded'], idle['reused'], self.tree(self.host.root)), ([], GAMES, before))
        self.assertEqual(len(self.engine.played), GAMES)
        for report in (first, rest, idle):
            self.assertTrue(qa.quiet(report), report)
        # From here on the ordinary export path.
        given = sealed_host.mapping(self.home, self.plan, **self.places)
        raw = collection.sealed_request(self.home, self.plan, given, self.registry.id)
        blocked = replay.export(self.root/'engine', raw, self.root/'x', registry=self.registry.root)
        self.assertEqual(blocked['reason'], 'sealed_test_partition')     # a permit is no receipt
        self.assertEqual(rest['receipts'], ['none'])
        request = self.root/'request.json'
        request.write_bytes(encode(raw))
        receipt = self.run_.authorize(request)
        self.assertEqual(sorted(t for _, t in receipt['tasks']), sorted(self.tasks))
        self.assertEqual(sealed_host.status(self.home, self.plan, **self.places)['receipts'], ['this-selection'])
        replay.authorized(replay.request(raw, self.root), self.registry.root)
        exported = replay._export(replay.request(raw, self.root), package.staging(self.root/'sealed-package'))
        self.assertEqual(exported['summary']['matches'], GAMES)
        # The games now belong to this selection for good.
        self.refuse('permit_of_another_selection', lambda: self.opened(seeds=(7,)).authorize(request))

    def test_a_collection_of_an_earlier_exporter_stays_valid_under_its_own_name(self):
        now = package.producer()
        old = dict(now, files=dict(now['files'], **{'registry.py': '0'*64}))
        with patch.object(package, 'producer', lambda: old):
            proof = self.collect('old', cache=self.root/'old-cache', sealed_schedule=self.plan)['proof']
        found = collection.confirm(self.root/'old', self.home)
        self.assertEqual((found['holds'], found['proof']), ([], proof))
        self.assertEqual(package.manifest(self.root/'old'/'package')['producer'], old)
        self.assertNotEqual(found['package'], self.run_.manifest.id)       # equal rows, another maker
        # Its measured games are no measurements of this code.
        fresh = self.collect('new', cache=self.root/'old-cache')
        self.assertEqual((fresh['budget']['reused'], fresh['summary']['package']), (0, self.run_.manifest.id))

    def test_what_the_worker_is_asked_to_play(self):
        self.approve(self.run_)
        self.record(1)
        job, row = self.engine.job, self.plan['jobs'][0]
        self.assertEqual((job['job'], job['pool'], job['engine'], job['period'], job['source']), (
            row['job'], self.frozen.pool, self.frozen.engine, 15, 'sim'))
        self.assertFalse({'tasks', 'probes', 'alternatives'} & set(job))
        done = load(self.file(row['task'], sealed_host.DONE))
        self.assertEqual(done['identity'], digest(row['expected']))
        self.assertEqual(done['sha256'], replay.load(self.file(row['task']), done['sha256'])['sha256'])

    def test_only_the_published_selection_for_this_schedule_is_approved(self):
        self.refuse('selection_failed_on_dev', lambda: self.approve(self.opened(eligible=False)))
        real = self.opened()
        del real._selection
        self.refuse('no_frozen_selection', lambda: self.approve(real))
        self.refuse('rehearsal_needs_a_pilot_plan', lambda: self.approve(None))
        self.refuse('name_the_written_approval', lambda: self.approve(self.run_, approval=' '))
        unread = referee.Study(self.root/'out'/'package', referee.load_plan(), self.root/'fits', registry=self.registry,
                               collection=self.root/'out')
        self.refuse('collection_held', lambda: self.approve(unread))
        self.plan = collection.plan_sealed(self.home, FAMILIES, after=max(self.plan['seeds']))
        self.refuse('selection_of_another_study_or_schedule', lambda: self.approve(self.run_))
        self.assertEqual({p.name for p in self.registry.root.iterdir()}, {studies.HEAD})
        self.assertFalse((self.host.root/'games').exists())

    def test_showing_or_misquoting_a_permit_writes_nothing(self):
        ask = dict(self.places, run=self.run_, approval='x')
        shown = sealed_host.approve(self.home, self.plan, **ask)
        self.assertEqual(shown['status'], 'APPROVAL_NEEDED')
        self.refuse('approved_another_permit', lambda: sealed_host.approve(self.home, self.plan, confirm='0'*64, **ask))
        # The digest covers the selection, the root and the approval text.
        self.refuse('approved_another_permit', lambda: sealed_host.approve(
            self.home, self.plan, confirm=shown['permit'], **dict(ask, approval='y')))
        self.refuse('approved_another_permit', lambda: sealed_host.approve(
            self.home, self.plan, confirm=shown['permit'], **dict(ask, run=self.opened(seeds=(7,)))))
        self.assertEqual({p.name for p in self.registry.root.iterdir()}, {studies.HEAD})
        self.refuse('no_recording_permit', self.record)

    def test_another_selection_root_or_registry_cannot_use_the_permit(self):
        self.approve(self.run_)
        self.assertEqual(self.approve(self.run_)['status'], 'APPROVED')      # the same one again
        other = self.opened(seeds=(7,))
        self.refuse('already spent', lambda: self.approve(other))
        self.refuse('permit_of_another_selection', lambda: self.record(run=other))
        self.refuse('permit_of_another_plan', lambda: sealed_host.record(
            self.home, self.plan, run=None, engine=self.root/'engine', limit=1, max_seconds=HOUR, timeout=HOUR, **self.places))
        second = sealed_host.create_root(self.root/'second')
        self.refuse('permit_for_another_host_root', lambda: self.record(root=second.root))
        shutil.copytree(self.host.root, self.root/'copied')
        self.refuse('copied_or_moved', lambda: self.record(root=self.root/'copied'))
        empty = studies.create(self.root/'empty')
        self.refuse('no_recording_permit', lambda: self.record(registry=empty.root))
        shutil.copytree(self.registry.root, self.root/'registry-copy')
        self.refuse('copied or moved', lambda: self.record(registry=self.root/'registry-copy'))
        (self.root/'plain').mkdir()
        self.refuse('no_sealed_host_root', lambda: self.record(root=self.root/'plain'))
        self.assertEqual(self.engine.played, [])

    def test_a_root_never_overlaps_ordinary_folders(self):
        for place in (self.home/'x', self.home.parent/'x', self.registry.root/'x', self.root/'fits'/'x', self.root/'out'/'x'):
            root = sealed_host.create_root(place).root
            self.refuse('sealed_host_root_not_separate', lambda: self.approve(self.run_, root=root))
            shutil.rmtree(root)
        with self.assertRaises(FileExistsError):
            sealed_host.create_root(self.host.root)
        self.approve(self.run_)
        self.refuse('sealed_host_root_not_separate', lambda: self.record(engine=self.host.root/'engine'))

    def test_a_forged_or_older_statement_is_no_permit(self):
        permit = self.approve(self.run_)['permit']
        path = self.registry.root/'sealed-permits'/f'{permit}.json'
        body = load(path)
        path.unlink()
        self.refuse('no_recording_permit', self.record)
        for bad, reason in ((dict(schema='aoe2.referee.holdout.v1', games=[]), 'older_or_unknown_permit'),
                            (dict(body, schema='aoe2.referee.sealed-permit.v0'), 'older_or_unknown_permit'),
                            (dict(body, selection='0'*64), 'damaged_permit')):
            path.write_bytes(encode(sealed(bad)))
            self.refuse(reason, self.record)
        path.write_bytes(b'{')
        self.refuse('damaged_permit', self.record)
        # A file of one's own beside the registry's claims proves nothing either.
        path.unlink()
        studies.publish(self.registry.root/'sealed-permits'/f'{digest(body)}.json', body)
        for claim in (self.registry.root/'claims').iterdir():
            claim.unlink()
        self.refuse('no_recording_permit', self.record)
        self.assertEqual(self.engine.played, [])

    def test_games_that_an_older_receipt_holds_are_not_approved(self):
        family = self.plan['families'][0]
        studies.publish(self.registry._claim_path('family', self.plan['salt']+'\0'+family), dict(
            kind='family', value=self.plan['salt']+'\0'+family, holder='0'*64))
        self.refuse('sealed_games_already_authorized', lambda: self.approve(self.run_))

    def test_an_older_receipt_for_a_recording_is_reported(self):
        self.approve(self.run_)
        sha = self.record(1)['recorded'][0]['sha256']
        old = dict(schema='aoe2.referee.holdout.v2')
        studies.publish(self.registry.root/'receipts'/f'{digest(old)}.json', old)
        studies.publish(self.registry._claim_path('recording', sha), dict(kind='recording', value=sha, holder=digest(old)))
        self.assertEqual(sealed_host.status(self.home, self.plan, **self.places)['receipts'], ['older'])

    def test_a_changed_or_foreign_schedule_records_nothing(self):
        self.approve(self.run_)
        good, rows = self.plan, self.plan['jobs']
        for change in (dict(jobs=rows[1:]), dict(jobs=[rows[1], *rows[1:]]), dict(jobs=[*rows, rows[0]]),
                       dict(jobs=[dict(rows[0], expected=rows[1]['expected']), *rows[1:]]), dict(pool='0'*64),
                       dict(engine='0'*64), dict(study='0'*64)):
            self.plan = dict(good, **change)
            with self.assertRaises(ValueError):
                self.record()
        self.plan = collection.plan_sealed(self.home, FAMILIES, after=max(good['seeds']))
        self.refuse('no_recording_permit', self.record)
        archive.write(self.home.parent/'openings'/f'{good["seeds"][0]}.json.gz', dict(seed=1))
        self.plan = good
        self.refuse('claimed_by_another_study', self.record)
        self.assertEqual(self.engine.played, [])

    def test_the_command_line_opens_the_real_model_study(self):
        plan_file, model_plan = self.root/'sealed.json', self.root/'model.json'
        save(plan_file, self.plan)
        model_plan.write_text(json.dumps(referee.load_plan()), encoding='utf8')

        def call(command, *more, study=True):
            with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
                code = cli.main([command, *([str(self.home), '--sealed-schedule', str(plan_file)] if study else []),
                                 *map(str, more)])
            return code, json.loads(out.getvalue())
        places = ('--registry', self.registry.root, '--root', self.host.root)
        models = ('--collection', self.root/'out', '--out', self.root/'fits', '--plan', model_plan)
        self.assertEqual(call('create-root', self.root/'new', study=False)[1]['status'], 'CREATED')
        code, report = call('preview')
        self.assertEqual((code, report['games'], len(report['jobs'])), (0, GAMES, GAMES))
        ask = ('approve', *places, *models, '--approval', 'test')
        # Without a published comparison there is nothing to approve.
        self.assertEqual(call(*ask), (3, dict(status='BLOCKED', reason='no_frozen_selection')))
        with patch.object(referee.Study, '_selection', lambda run: dict(study=run.id, selected='linear-snapshot',
                                                                        gate=dict(eligible=True, reasons=[]))):
            code, shown = call(*ask)
            self.assertEqual((code, shown['status']), (3, 'APPROVAL_NEEDED'))
            self.assertEqual(call(*ask, '--confirm', shown['permit'])[0], 0)
            play = ('record', *places, *models, '--engine', self.root/'engine', '--min-free-mb', 1, '--timeout', 60)
            code, report = call(*play, '--limit', 1, '--max-minutes', 5)
            self.assertEqual((code, report['counts']['recorded']), (3, 1))
            self.assertEqual(call('mapping', *places, '--output', self.root/'map.json')[1]['reason'],
                             'sealed_schedule_incomplete')
            self.assertEqual(call(*play, '--limit', 9, '--max-minutes', 5)[0], 0)
        self.assertEqual(call('status', *places)[1]['status'], 'COMPLETE')
        self.assertEqual(call('mapping', *places, '--output', self.root/'map.json')[0], 0)
        self.assertEqual(call('mapping', *places, '--output', self.root/'map.json')[0], 2)      # never replaced
        collection.sealed_request(self.home, self.plan, json.loads((self.root/'map.json').read_bytes()), self.registry.id)


class Published(HostCase):
    """Finished model studies. Only the numbers in their files are invented."""
    def published(self, seeds, folder='out'):
        """The files that calibrate and compare leave behind, read back by the real Study._selection."""
        run = self.opened(seeds=seeds, folder=folder)
        del run._selection
        bound = run.binding(run.training()[0])
        for (architecture, view), seed in ((v, s) for v in referee.VARIANTS for s in seeds):
            store.write(run._folder(architecture, view, seed)/'calibrated.json.gz', dict(
                binding=bound, architecture=architecture, view=view, seed=seed, stand_in='no model was fitted',
                trained=dict(epochs=run.plan['epochs'])))
        store.write(run.root/'compare.json.gz', dict(
            schema=referee.COMPARE, study=run.id, proof=run.proof, selected='linear-snapshot', artifacts=run._frozen(),
            gate=dict(eligible=True, reasons=[])))
        return run

    def request(self, name='request', **changed):
        """The sealed request over what the host declares, or over invented recordings of the planned games."""
        try:
            given = sealed_host.mapping(self.home, self.plan, **self.places)
        except replay.Refused:
            given = {r['task']: dict(recording=f'/absent/{r["task"]}', sha256=digest(['invented', r['task']]),
                                     identity=digest(r['expected'])) for r in self.plan['jobs']}
        raw = collection.sealed_request(self.home, self.plan, given, self.registry.id)
        path = self.root/f'{name}.json'
        path.write_bytes(encode(dict(raw, **{k: change(raw[k]) for k, change in changed.items()})))
        return path

    def closed(self, path):
        raw = json.loads(path.read_bytes())
        return replay.export(self.root/'engine', raw, self.root/'x', registry=self.registry.root).get('reason')

    def refuse_all(self, reason, *acts):
        """Each act is refused for this reason and leaves the registry byte for byte as it was."""
        before = self.tree(self.registry.root)
        for act in acts:
            self.refuse(reason, act)
            self.assertEqual(self.tree(self.registry.root), before)


class PublishedTests(Published):
    """Two finished model studies over one collection and one schedule."""
    def setUp(self):
        super().setUp()
        self.formal()
        self.a, self.b = self.published((0, 1, 2)), self.published((7,))
        self.assertNotEqual(self.a.id, self.b.id)
        self.assertEqual(self.a.proof, self.b.proof)

    def test_only_the_permitted_selection_may_spend_what_its_host_recorded(self):
        a, b, invented = self.a, self.b, self.request()
        self.refuse_all('no_recording_permit', lambda: a.authorize(invented), lambda: b.authorize(invented))
        self.approve(a)
        self.refuse_all('already spent', lambda: self.approve(b))
        self.refuse_all('permit_of_another_selection', lambda: self.record(run=b), lambda: b.authorize(invented))
        # The permit itself is no authorization, for nobody, and an unfinished host authorizes nothing.
        self.refuse_all('sealed_schedule_incomplete', lambda: a.authorize(invented))
        self.record(GAMES-1, run=a)
        self.refuse_all('sealed_schedule_incomplete', lambda: a.authorize(invented))
        self.assertEqual(self.record(run=a)['status'], 'COMPLETE')
        true = self.request('true')
        self.assertEqual(self.closed(true), 'sealed_test_partition')
        self.refuse_all('not_the_recordings_of_the_host', lambda: a.authorize(invented))
        self.refuse_all('permit_of_another_selection', lambda: b.authorize(true), lambda: b.authorize(invented))
        # Missing, repeated, additional, exchanged and wrongly named recordings.
        for i, (reason, change) in enumerate((
                ('sealed_schedule_incomplete', lambda x: x[1:]),
                ('duplicate_recording', lambda x: [*x, x[0]]),
                ('sealed_schedule_incomplete', lambda x: [*x, dict(x[0], sha256='1'*64, task='1'*64)]),
                ('not_the_recordings_of_the_host', lambda x: [dict(x[0], sha256='1'*64), *x[1:]]),
                ('not_the_recordings_of_the_host', lambda x: [
                    dict(x[0], sha256=x[1]['sha256']), dict(x[1], sha256=x[0]['sha256']), *x[2:]]))):
            bad = self.request(f'bad-{i}', items=change)
            self.refuse_all(reason, lambda: a.authorize(bad))
        self.assertFalse((self.registry.root/'receipts').exists())
        receipt = a.authorize(true)
        self.assertEqual((receipt['study'], receipt['selection'], receipt['permit']), (
            a.id, digest(a._selection()), self.registry.permit(digest(self.plan))[0]))
        after = self.tree(self.registry.root)
        self.assertEqual(a.authorize(true), receipt)        # once more, as after a stop
        self.assertEqual(self.tree(self.registry.root), after)
        self.refuse_all('permit_of_another_selection', lambda: b.authorize(true))
        replay.authorized(replay.request(json.loads(true.read_bytes()), self.root), self.registry.root)

    def test_a_stop_between_the_claims_and_the_receipt_is_continued(self):
        self.approve(self.a)
        self.record(run=self.a)
        true, publish = self.request(), studies.publish

        def stopped(path, body):
            if path.parent.name == 'receipts':
                raise KeyboardInterrupt
            return publish(path, body)
        with patch.object(studies, 'publish', stopped), self.assertRaises(KeyboardInterrupt):
            self.a.authorize(true)
        self.refuse_all('permit_of_another_selection', lambda: self.b.authorize(true))
        self.assertEqual(self.a.authorize(true)['study'], self.a.id)

    def test_the_host_root_itself_is_asked_again(self):
        self.approve(self.a)
        self.record(run=self.a)
        true, task = self.request(), self.tasks[0]

        def authorize():
            return self.a.authorize(true)
        with self.host.alone():
            self.refuse_all('another_recording_process_is_running', authorize)
        for name, change, reason in ((sealed_host.RECORDING, lambda b: b[:len(b)//2], 'sealed_recording_damaged'),
                                     (sealed_host.RECORDING, None, 'sealed_recording_damaged'),
                                     (sealed_host.DONE, None, 'sealed_schedule_incomplete')):
            path = self.file(task, name)
            whole = path.read_bytes()
            path.unlink()
            if change:
                path.write_bytes(change(whole))
            self.refuse_all(reason, authorize)
            path.unlink(missing_ok=True)
            path.write_bytes(whole)
        away = self.root/'away'
        self.host.root.rename(away)
        self.refuse_all('no_sealed_host_root', authorize)
        sealed_host.create_root(self.host.root)
        self.refuse_all('permit_for_another_host_root', authorize)
        shutil.rmtree(self.host.root)
        away.rename(self.host.root)
        self.assertEqual(authorize()['study'], self.a.id)

    def test_a_model_exchanged_after_the_permit_authorizes_nothing(self):
        self.approve(self.a)
        self.record(run=self.a)
        true, path = self.request(), self.a._folder('linear', 'snapshot', 0)/'calibrated.json.gz'
        other = dict(store.read(path), stand_in='another model')
        path.unlink()
        store.write(path, other)
        self.refuse_all('models changed after the selection', lambda: self.a.authorize(true))
        # Compared again, it is another selection, which has no permit.
        compared = self.a.root/'compare.json.gz'
        chosen = dict(store.read(compared), artifacts=self.a._frozen())
        compared.unlink()
        store.write(compared, chosen)
        self.refuse_all('permit_of_another_selection', lambda: self.a.authorize(true))

    def test_a_receipt_from_before_the_permits_opens_nothing(self):
        """What the earlier software issued to study B for invented recordings. Its bytes stay as they are."""
        raw = json.loads(self.request().read_bytes())
        body = replay.request(raw, self.root)
        old = self.registry.receipt(**self.b._receipt(self.b._selection(), replay.declared(body), replay.assignments(body),
                                                      '0'*64))
        old = {k: v for k, v in dict(old, schema=studies.UNPERMITTED).items() if k != 'permit'}
        self.registry._claim({('recording', r) for _, r in old['games']}
                             | {('family', old['salt']+'\0'+f) for f, _ in old['games']}, digest(old))
        studies.publish(self.registry._receipt_path(old), old)
        before = self.tree(self.registry.root)
        self.assertEqual(self.closed(self.root/'request.json'), 'older_receipt_without_recording_permit')
        with self.assertRaisesRegex(studies.Older, 'without_recording_permit'):
            self.registry.issued(old['games'])
        self.refuse('sealed_games_already_authorized', lambda: self.approve(self.a))
        self.refuse('no_recording_permit', lambda: self.b.authorize(self.root/'request.json'))
        self.assertEqual(self.tree(self.registry.root), before)


class VersionTests(Published):
    """A package of an earlier exporter, its re-export by this code, and what each of them may start."""
    REASON = 'open_package_of_another_version/producer: another version of the exporter wrote this package. Collect the same'

    def setUp(self):
        super().setUp()
        now = package.producer()
        self.maker = dict(now, files=dict(now['files'], **{'registry.py': '0'*64}))
        with patch.object(package, 'producer', lambda: self.maker):
            self.first = self.collect('old', sealed_schedule=self.plan)
        self.before = self.tree(self.root/'old')
        self.old = self.published((0, 1, 2), 'old')

    def unchecked(self):
        """The host as it was before it compared versions."""
        return patch.object(referee.Study, 'outdated', lambda run, schedule=None: [])

    def test_an_older_package_is_refused_before_it_reserves_anything(self):
        self.assertEqual(self.old._selection()['selected'], 'linear-snapshot')     # the selection itself is in order
        host = self.tree(self.host.root)
        with self.unchecked():
            shown = sealed_host.approve(self.home, self.plan, run=self.old, approval='x', **self.places)
        self.assertEqual(shown['status'], 'APPROVAL_NEEDED')
        self.refuse_all(self.REASON, *(lambda confirm=c: sealed_host.approve(
            self.home, self.plan, run=self.old, approval='x', confirm=confirm, **self.places)
            for c in (None, shown['permit'])))
        self.assertEqual({p.name for p in self.registry.root.iterdir()}, {studies.HEAD})
        with self.unchecked():      # what went wrong before: the permit was given and the schedule was gone
            self.assertEqual(self.approve(self.old)['status'], 'APPROVED')
        self.assertTrue(self.registry._claim_path('sealed-schedule', digest(self.plan)).is_file())
        self.refuse_all(self.REASON, lambda: self.record(run=self.old))
        self.assertEqual((self.engine.played, self.tree(self.host.root)), ([], host))

    def test_an_older_package_is_not_fitted_and_stays_readable(self):
        report = self.old.describe()['formal']
        self.assertIn('outdated-package/producer', report['reasons'])
        versions = report['versions']
        self.assertEqual((versions['outdated'], versions['producer']['changed']), (['producer'], ['registry.py']))
        fits = self.tree(self.root/'fits')
        self.refuse('fit held: ', self.old.fit)
        self.refuse('Collect the same recordings again', self.old.fit)
        self.assertEqual(self.tree(self.root/'fits'), fits)
        found = collection.confirm(self.root/'old', self.home)
        self.assertEqual((found['holds'], found['proof']), ([], self.first['proof']))
        self.assertEqual(package.verify(self.root/'old'/'package')['package'], self.first['summary']['package'])
        self.assertEqual(len(contract.load(self.root/'old'/'package')), self.first['summary']['frames'])
        self.assertEqual(self.tree(self.root/'old'), self.before)

    def test_only_the_export_by_this_code_reaches_the_final_evaluation(self):
        again = self.collect('new', sealed_schedule=self.plan)      # the same recordings, schedule and cache folder
        self.assertEqual((again['budget']['reused'], again['budget']['replayed']), (0, self.first['budget']['replayed']))
        old, new = (package.manifest(self.root/n/'package') for n in ('old', 'new'))
        self.assertEqual((old['producer'], new['producer']), (self.maker, package.producer()))
        self.assertEqual({k for k in new if old[k] != new[k]}, {'producer', 'package'})     # not one row differs
        self.assertEqual({k for k in again['proof'] if again['proof'][k] != self.first['proof'][k]}, {'collection'})
        self.assertEqual(self.tree(self.root/'old'), self.before)
        self.assertEqual(self.collect('more', sealed_schedule=self.plan)['budget']['reused'], self.first['budget']['replayed'])
        run = self.published((0, 1, 2), 'new')
        self.assertEqual((run.outdated(), run.outdated(self.plan)), ([], []))
        self.assertFalse([r for r in run.describe()['formal']['reasons'] if 'outdated' in r])
        self.refuse_all(self.REASON, lambda: self.approve(self.old))
        # The refusal reserved nothing, so the matching package takes the ordinary way to its end.
        self.approve(run)
        self.assertEqual(self.record(run=run)['status'], 'COMPLETE')
        raw = collection.sealed_request(self.home, self.plan, sealed_host.mapping(self.home, self.plan, **self.places),
                                        self.registry.id)
        request = self.root/'request.json'
        request.write_bytes(encode(raw))
        self.refuse_all('permit_of_another_selection', lambda: self.old.authorize(request))
        receipt = run.authorize(request)
        body = replay.request(raw, self.root)
        replay.authorized(body, self.registry.root)
        stage = package.staging(self.root/'sealed-package')
        replay._export(body, stage)
        sealed_package = package.publish(stage, self.root/'sealed-package')
        m = run._sealed(sealed_package)         # the unchanged check of the final evaluation, by manifest only
        self.assertEqual(studies.games(m.raw), receipt['games'])
        self.refuse('sealed package comes from another experiment', lambda: self.old._sealed(sealed_package))

    def test_another_loop_build_is_refused_with_its_own_advice(self):
        self.collect('new', sealed_schedule=self.plan)
        run = self.published((0, 1, 2), 'new')
        with patch.object(readiness, 'build', lambda profile: digest('changed loop')):
            self.refuse_all('open_package_of_another_version/engine: the games were played by another build',
                            lambda: self.approve(run))
            self.refuse('plan a new study', run.fit)
        self.assertEqual(self.approve(run)['status'], 'APPROVED')


STAND_IN = '''
"""In place of the pinned engine: hands out recordings that the test wrote. Waits while `hold` exists."""
from pathlib import Path
import time
from training.loop import archive
from training.loop.protocol import digest
from training.referee_data import replay, sealed_host, tasks

HERE = Path(__file__).parent


def play(job):
    (HERE/f'started-{digest(job["job"])}').touch()
    while (HERE/'hold').exists():
        time.sleep(.01)
    body = archive.read(HERE/f'{digest(job["job"])}.json.gz')
    return tasks.declaration(dict(sha256=archive.write(job['recording'], body), body=body))


sealed_host._play = play
replay.identities = lambda version: None
tasks.engine_forms = lambda games, book: dict(book=digest(book), stock=book['stock'], games=[{**tasks.MATCH, **g} for g in games])
'''


class ProcessTests(HostCase):
    """Real host and worker processes, real pipes, locks and signals."""
    purpose = 'reference-pilot'

    def setUp(self):
        super().setUp()
        self.approve(None)
        self.place = self.root/'engine'
        self.place.mkdir()
        (self.place/'stand_in.py').write_text(STAND_IN, encoding='utf8')
        for row in self.plan['jobs']:
            snap = base.snapshot(self.frozen, row['job'], 'synthetic', top=dict(book=base.BOOK))
            archive.write(self.place/f'{row["task"]}.json.gz', snap['body'])
        self.enterContext(patch.object(sealed_host, 'isolated', ISOLATED))
        self.enterContext(patch.object(sealed_host, 'BOOT', sealed_host.BOOT.replace(
            'sealed_host._worker', 'import stand_in; sealed_host._worker')))

    def attempts(self):
        return [len(list(self.host.folder(t).glob('attempt-*.json'))) for t in self.tasks]

    def test_a_killed_host_never_leaves_a_free_root_beside_its_worker(self):
        first = self.record(1)
        self.assertEqual(first['counts']['recorded'], 1, first)
        kept = self.tree(self.host.folder(self.tasks[0]))
        (self.place/'hold').touch()
        # A second host that did start would give up on its game after a few seconds and fail the test.
        seen = qa.crash(self.host.folder(self.tasks[1]), lambda: self.record(1, timeout=10, max_seconds=60))
        self.assertEqual(seen, dict(exit=-9, alive=True, told='another_recording_process_is_running', attempts=1, ended=True))
        (self.place/'hold').unlink()
        report = self.record()
        self.assertEqual((report['status'], report['reused'], self.attempts()), ('COMPLETE', 1, [1, 2, 1, 1]), report)
        self.assertEqual(self.tree(self.host.folder(self.tasks[0])), kept)
        for task in self.tasks:
            self.assertEqual(archive.read(self.file(task)), archive.read(self.place/f'{task}.json.gz'))
        idle = self.record()
        self.assertEqual((idle['recorded'], idle['reused'], self.attempts()), ([], GAMES, [1, 2, 1, 1]))

    def test_a_host_timeout_ends_the_worker_and_frees_the_root(self):
        (self.place/'hold').touch()
        report = self.record(1, timeout=3, max_seconds=60)
        self.assertEqual(report['stopped'], 'failed/host-timeout')
        self.assertTrue((self.place/f'started-{self.tasks[0]}').exists())
        self.assertFalse(self.file(self.tasks[0]).exists())
        with self.host.alone():
            pass


class RecordingTests(HostCase):
    """States, budgets and damage, on the cheaper public rehearsal path."""
    purpose = 'reference-pilot'

    def setUp(self):
        super().setUp()
        self.permit = self.approve(None)['permit']

    def states(self):
        return {t: r['state'] for t, r in self.host.survey(
            sealed_host.Schedule(self.home, self.plan), self.permit, True).items()}

    def test_rehearsed_games_never_become_sealed_ones(self):
        self.assertEqual(self.record()['status'], 'COMPLETE')
        given = sealed_host.mapping(self.home, self.plan, **self.places)
        self.refuse('sealed_identity_mismatch', lambda: collection.sealed_request(
            self.home, self.plan, given, self.registry.id))
        self.refuse('permit_of_another_plan', lambda: sealed_host.record(
            self.home, self.plan, run=NS(out=self.root/'fits', package=self.root/'c'/'package'), engine=self.root/'engine',
            limit=1, max_seconds=HOUR, timeout=HOUR, **self.places))

    def test_a_kill_leaves_an_interrupted_game_that_is_played_again(self):
        self.engine.fail = {self.tasks[1]: KeyboardInterrupt()}
        with self.assertRaises(KeyboardInterrupt):
            self.record()
        self.assertEqual(list(self.states().values()), ['recorded', 'interrupted', 'pending', 'pending'])
        self.engine.fail = {}
        report = self.record()
        self.assertEqual((report['status'], report['reused']), ('COMPLETE', 1))
        self.assertEqual(self.engine.played.count(self.tasks[0]), 1)
        self.assertEqual(len(list(self.host.folder(self.tasks[1]).glob('attempt-*.json'))), 2)

    def test_a_stop_before_the_record_accepts_only_the_identical_game(self):
        self.record(1)
        task = self.tasks[0]
        self.file(task, sealed_host.DONE).unlink()
        before = self.file(task).read_bytes()
        self.assertEqual(self.states()[task], 'interrupted')
        self.engine.change = {task: dict(course='another course')}
        report = self.record(1)
        self.assertEqual((report['stopped'], self.states()[task], self.file(task).read_bytes()), (
            'failed/error', 'failed', before))
        self.engine.change = {}
        self.assertEqual(self.record(1, retry=True)['recorded'][0]['task'], task)
        self.assertEqual(self.file(task).read_bytes(), before)

    def test_a_timeout_or_crash_is_a_failure_and_never_a_result(self):
        for error, kind in ((subprocess.TimeoutExpired('worker', HOUR), 'host-timeout'),
                            (replay.Refused('worker_failed: Traceback player 1 won', 'BLOCKED'), 'refused')):
            task = next(t for t, s in self.states().items() if s == 'pending')
            self.engine.fail = {task: error}
            report = self.record()
            self.assertEqual((report['stopped'], self.states()[task]), (f'failed/{kind}', 'failed'))
            self.assertNotIn('won', json.dumps(report))
            self.assertFalse(self.file(task, sealed_host.DONE).exists() or self.file(task).exists())
            self.assertEqual(load(self.file(task, 'failed-0001.json'))['kind'], kind)
        self.engine.fail = {}
        report = self.record()       # the others go on, a failed task waits for an explicit decision
        self.assertEqual((report['status'], report['counts']['failed'], report['counts']['recorded']), ('INCOMPLETE', 2, 2))
        self.refuse('sealed_schedule_incomplete', lambda: sealed_host.mapping(self.home, self.plan, **self.places))
        self.assertEqual(self.record(retry=True)['status'], 'COMPLETE')
        self.assertTrue(self.file(task, 'failed-0001.json').exists())    # history stays

    def test_a_game_of_another_task_or_setting_is_never_filed(self):
        a = self.tasks[0]
        other = next(r['job'] for r in self.plan['jobs'] if r['job']['reverse'] != self.plan['jobs'][0]['job']['reverse'])
        for change, field in ((dict(top=dict(reverse=other['reverse'])), 'reverse'), (dict(engine='0'*64), 'engine'),
                              (dict(game=dict(stock=[1, 1, 1, 1])), 'config.stock'), (dict(forced={'1': 1}), 'natural')):
            with self.subTest(field):
                shutil.rmtree(self.host.folder(a), ignore_errors=True)
                self.engine.change = {a: change}
                self.assertEqual(self.record(1)['stopped'], 'failed/error')
                self.assertIn(field, load(self.file(a, 'failed-0001.json'))['reason'])
                self.assertFalse(self.file(a, sealed_host.DONE).exists())

    def test_damaged_exchanged_or_unplanned_files_stop_everything(self):
        self.record()
        a, b = self.tasks[:2]
        whole = {t: self.file(t).read_bytes() for t in (a, b)}
        for content in (whole[a][:200], whole[b], None):
            self.file(a).unlink()
            if content is not None:
                self.file(a).write_bytes(content)
            report = sealed_host.status(self.home, self.plan, **self.places)
            self.assertEqual((report['counts']['damaged'], report['status']), (1, 'INCOMPLETE'))
            self.refuse('sealed_recording_damaged', self.record)
            self.refuse('sealed_schedule_incomplete', lambda: sealed_host.mapping(self.home, self.plan, **self.places))
            self.file(a).write_bytes(whole[a])
        done = self.file(a, sealed_host.DONE)
        kept = done.read_bytes()
        done.write_bytes(self.file(b, sealed_host.DONE).read_bytes())
        self.assertEqual(self.states()[a], 'damaged')
        done.write_bytes(kept)
        self.assertEqual(set(self.states().values()), {'recorded'})
        (self.host.root/'games'/('0'*64)).mkdir()
        self.refuse('unplanned_games', self.record)
        self.assertEqual(len(self.engine.played), GAMES)

    def test_budgets_are_explicit_and_stop_before_a_game(self):
        for bad in (dict(limit=0), dict(limit=True), dict(max_seconds=0), dict(min_free=0), dict(max_bytes=0)):
            self.refuse('invalid_budget', lambda: self.record(**bad))
        self.refuse('time_budget_below_one_game', lambda: self.record(max_seconds=HOUR-1))
        with patch.object(sealed_host.time, 'monotonic', side_effect=[0, 0, 2]):
            report = self.record(max_seconds=HOUR+1)
        self.assertEqual((report['stopped'], report['counts']['recorded']), ('time-budget', 1))
        self.assertEqual(self.record(min_free=2**62)['stopped'], 'disk-budget')
        self.assertEqual(self.record(max_bytes=1)['stopped'], 'disk-budget')
        self.assertEqual(len(self.engine.played), 1)

    def test_one_process_at_a_time(self):
        with self.host.alone():
            self.refuse('another_recording_process', self.record)

    def test_the_engine_starts_from_the_recorded_order_of_the_settings(self):
        turned = dict(reversed(base.BOOK.items()))
        first = {}
        for p, j in self.frozen.planned():
            if collection.outside(j['case']) is None:
                first.setdefault(p['split'], (p, j))
        for split, (p, j) in first.items():
            shutil.rmtree(self.home/'reference'/split/'games'/p['key'])
            base.record(self.home/'reference'/split, self.frozen, p, j, base.snapshot(self.frozen, j, top=dict(book=turned)))
            s = sealed_host.Schedule(self.home, self.plan)
            if split != list(first)[-1]:
                self.refuse('open_games_started_from_different_settings', lambda: sealed_host.authored(s))
        self.assertEqual(sealed_host.authored(s), json.dumps(dict(rules=None, book=turned)))
        # Equal values in another order are another start, so the permit no longer covers them.
        self.refuse('settings_changed_since_the_permit', self.record)

    def test_ordinary_work_never_opens_or_lists_the_root(self):
        self.record()
        cache = self.cache
        with qa.Untouched(self.host.root) as watch:
            qa.ordinary(self.home)
            self.collect(sealed_schedule=self.plan)
            collection.audit(self.home, cache=base.batches.Cache(cache))
            collection.confirm(self.root/'out', self.home)
            joint.report(self.home, self.root/'out')
            referee.Study(self.root/'out'/'package', referee.load_plan(), self.root/'fits', collection=self.root/'out',
                          sources=self.home).describe()
        self.assertEqual(watch.touched, [])
        with qa.Untouched(self.host.root) as watch:
            self.states()
        self.assertTrue(watch.touched)      # the watch itself works


class BoundaryTests(unittest.TestCase):
    def test_the_host_changes_no_package_or_model_identity(self):
        self.assertFalse([n for n in package.producer()['files'] if 'host' in n])
        folder = ROOT/'training/referee_data/sealed_host'
        self.assertNotIn(folder, {p.parent for f in ('referee_data', 'referee_value')
                                  for p in (ROOT/'training'/f).glob('*.py')})
        self.assertEqual(len(store.code_id()), 64)

    def test_the_build_of_this_checkout_is_known_without_the_simulator(self):
        self.assertEqual(readiness.build(schema.V3), schema.V3.build)
        # Games of v2 have the same engine, but this code has another training/loop and can record no more of them.
        self.assertNotEqual(readiness.build(schema.V2), schema.V2.build)
        self.assertNotEqual(readiness.build(schema.V1), schema.V3.build)
        with patch.object(readiness.siege, 'micro_id', lambda: '0'*64):
            self.assertNotEqual(readiness.build(schema.V3), schema.V3.build)

    def test_the_host_neither_trains_nor_authorizes(self):
        for path in (ROOT/'training/referee_data/sealed_host').glob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf8'))
            names = {f'{n.module or ""}.{a.name}' if isinstance(n, ast.ImportFrom) else a.name
                     for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
            self.assertFalse([n for n in names if n.split('.')[0] in ('torch', 'numpy') or 'learner' in n or 'rewards' in n])
            called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
            self.assertFalse(called & {'authorize', 'settle', 'export'})


@SIM
class ConstructionTests(unittest.TestCase):
    """The real pool, games.play and archive on a world where only the clock runs. No match is simulated."""
    def test_the_whole_rehearsal_with_a_still_clock(self):
        from training.loop import engines
        from training.loop.pool import build_id
        real, orders = replay.extract, set()
        version = 'v3' if engines.kernel() == schema.PIN_V2['kernel'] else 'v1'

        def isolated(engine, job, *, timeout, version, lock=None):
            if job['task'] == 'configs':
                return configs(engine, job, timeout=timeout, version=version)
            job = json.loads(encode(dict(job, version=version)))
            if job['task'] == 'play':
                orders.add(job['settings'])
            with still(end=75):
                return json.loads(encode(sealed_host._play(job) if job['task'] == 'play' else qa.work(job)))

        def configs(engine, job, *, timeout, version):
            return json.loads(encode(tasks.engine_forms(job['games'], job['book'])))
        seen = []

        def crash(folder, play):
            """No worker process exists here. ProcessTests really kill one."""
            studies.publish(folder/'attempt-0001.json', dict(number=1))
            return dict(exit=-9, alive=True, told='another_recording_process_is_running', attempts=1, ended=True)

        def extract(snapshot, **options):
            seen.append(options['family'])
            return real(snapshot, **options)
        with TemporaryDirectory() as folder, patch.object(sealed_host, 'isolated', isolated), \
                patch.object(qa, 'crash', crash), patch.object(replay, 'isolated', configs), patch.object(replay, 'extract', extract), \
                patch.object(engines, 'checkout', lambda directory, pin: directory), \
                patch.object(replay, 'identities', lambda version: digest(build_id())):
            report = qa.run(Path(folder).resolve()/'engine', Path(folder).resolve()/'qa', version=version)
        for row in report['checks']:
            with self.subTest(row['check']):
                self.assertTrue(row['ok'], row.get('detail'))
        self.assertEqual((report['status'], len(seen), len(orders)), ('PASSED', 4, 1))
        if version == 'v3':     # the authored order, which the sorted protocol no longer has
            settings = json.loads(orders.pop())
            self.assertEqual(json.dumps(settings), json.dumps(pilot.written_out()))
            self.assertNotEqual(json.dumps(settings), json.dumps(settings, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
