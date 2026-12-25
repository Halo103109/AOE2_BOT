"""The formal study on its way to another machine: whole evidence, the same verdict, the same gate.

One small sheet is diagnosed, registered, recorded, proved and collected by the real commands, in a world
where only the clock runs. Its games say nothing about play. Nothing is simulated, fitted or opened as sealed.
"""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import io
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests import test_loop_handoff as heads_case, test_open_study as base
from tests.loop_cases import SIM, siege_profile
from training.loop import archive, engines, transfer
from training.loop.protocol import digest, encode, load, save
from training.referee_data import collection

ROOT = Path(__file__).resolve().parents[1]
_spec = spec_from_file_location('loop_open_transfer', ROOT/'tools/loop_open_transfer.py')
tool = module_from_spec(_spec)
_spec.loader.exec_module(tool)
COMMIT = 'c'*40


def reopen(path, **changes):
    """A reservation that says something else and is sealed like a real one."""
    record = dict(archive.read(path), **changes)
    path.unlink()
    archive.write(path, record)


def train_opening(home):
    return home.parent/'openings'/f"{archive.read(home/'protocol.json.gz')['openings']['train'][0]}.json.gz"


def extended_plan(plan, **more):
    """The same diagnosis with an extended book and with openings that no sheet names."""
    start = dict(plan['profile'], add=[['house', 6, 5], ['villager', 1.5, 3.5]], **more)
    return dict(deepcopy(plan), name='derived-unit', salt='derived-unit', first_seed=7300000, opening=start)


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob('*') if p.is_file()}


@SIM
class RecordedTests(unittest.TestCase):
    """One world for all tests, which takes most of the time. Every test works on copies and leaves it as it was."""

    @classmethod
    def setUpClass(cls):
        w = cls.world = base.World('call')
        cls.addClassCleanup(w.doCleanups)
        w.setUp()
        cls.enterClassContext(patch.object(tool, 'commit', lambda: COMMIT))
        w.use(1)
        w.call('freeze')
        w.finish(w.cells[0])
        cls.cell = next((w.root/'data/training/rl-loop').glob(w.cells[0]+'-*'))
        cls.engine, cls.profile = Path(w.shared[1]), Path(w.shared[3])
        cls.prepare()

    @classmethod
    def collect(cls, home, name, **more):
        root = cls.world.root
        collection.collect(home, root/name, engine=root/'engine', cache=root/f'{name}-cache', **more)
        return root/name

    def setUp(self):
        temp = TemporaryDirectory(dir=self.world.root)
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def refused(self, reason, call, *args, **kwargs):
        with self.assertRaisesRegex(tool.DAMAGE, reason):
            call(*args, **kwargs)

    @classmethod
    def prepare(cls):
        w = cls.world
        cls.qa = cls.collect(cls.cell, 'qa')
        cls.home = Path(w.call('freeze', '--part', 'formal')['home'])
        w.call('collect', '--part', 'formal')
        cls.folder = cls.collect(cls.home, 'g', sealed_schedule=load(cls.home/'open'/base.tool.SEALED))
        cls.before = tree(cls.home.parent), tree(cls.folder)
        cls.sent = w.root/'sent'
        cls.report = tool.export(cls.home, cls.sent, folder=cls.folder, profile=cls.profile, heads=['value'])

    def tearDown(self):
        self.assertEqual((tree(self.home.parent), tree(self.folder)), self.before)

    def moved(self):
        place = self.tmp/'elsewhere'/'open'
        tool.restore(self.sent, place, seal=self.report['seal'])
        return place

    def damaged(self, change):
        """A copy of the sources with one change, to export from."""
        root = self.tmp/'copy'/'data'/'training'/'rl-loop'
        shutil.copytree(self.home.parent, root)
        shutil.copytree(self.folder, self.tmp/'copy'/'g')
        change(root/self.home.name, self.tmp/'copy'/'g')
        return lambda: tool.export(root/self.home.name, self.tmp/'out', folder=self.tmp/'copy'/'g', profile=self.profile,
                                   heads=['value'])

    def test_the_same_evidence_gives_the_same_verdict_and_the_same_gate_elsewhere(self):
        place = self.moved()
        found = tool.check(place, self.engine)
        self.assertEqual((found['status'], found['asked'], found['same_verdict']), ('READY', ['value'], True))
        here = self.world.call('quality', '--collection', str(self.folder))
        self.assertEqual(found['heads'], here['admission']['heads'])
        self.assertFalse(found['heads']['referee']['admitted'])     # its own gate, on its own registered device
        self.assertEqual(found['referee']['device'], 'cpu')
        self.assertEqual(tool.check(place, self.engine, heads=['value', 'q'])['status'], 'HELD')
        self.assertEqual(tool.check(place)['status'], 'HELD')       # without the engine nothing is ready
        # No byte names the machine of the sender, and nothing that a fit or a sealed stage makes came along.
        names = tree(place)
        self.assertFalse([n for n, raw in names.items() if str(self.world.root).encode() in raw])
        self.assertNotIn(str(self.world.root), json.dumps([archive.read(place/n) for n in names if n.endswith('.json.gz')]))
        self.assertFalse([n for n in names if 'admission-' in n or '/heads/' in n or '/test/' in n])
        home = Path(found['home'])
        for name in (n for n in tree(self.home) if not n.startswith('open/admission-')):
            self.assertEqual((home/name).read_bytes(), (self.home/name).read_bytes(), name)
        self.check_gate(place, home)

    def check_gate(self, place, home):
        """The ordinary command judges again there. The sender's yes is not enough and not needed."""
        def fit(*heads):
            with redirect_stdout(io.StringIO()):
                base.tool.main(['fit', '--sheet', str(self.world.path), '--data-root', str(place/'data'), '--engine',
                                str(self.engine), '--profile', str(place/'profile'), '--collection', str(place/'collection'),
                                '--heads', *heads])
        with patch.object(base.tool.Experiment, 'fit_heads', autospec=True, return_value={}) as started:
            self.refused('fit held: q', fit, 'value', 'q')
            started.assert_not_called()
            fit('value')
            started.assert_called_once()
            proofs = sorted((self.cell/'pilot/replayed-forks').iterdir())
            (home.parent/self.cell.name/'pilot/replayed-forks'/proofs[0].name).unlink()
            self.refused('selected no formal study yet', fit, 'value')
            started.assert_called_once()
        self.refused('selected no formal study yet', tool.check, place)

    def test_nothing_incomplete_or_foreign_is_exported(self):
        out = self.tmp/'out'

        def send(**more):
            return tool.export(self.home, out, **{**dict(folder=self.folder, profile=self.profile, heads=['value']), **more})
        self.refused('held: q: .*no-intervention-opportunities', send, heads=['value', 'q'])
        self.refused('name the heads to fit', send, heads=[])
        self.refused('needs its --profile', send, profile=None)
        self.refused('the output already exists', tool.export, self.home, self.sent, folder=self.folder)
        other = self.tmp/'profile'
        shutil.copytree(self.profile, other, ignore=lambda d, names: [n for n in names if not n.endswith('.json')])
        (other/'combined.json').write_text('{}')
        self.refused('another opening book', send, profile=other)
        shutil.copyfile(self.profile/'combined.json', other/'combined.json')
        (other/'match.rules.json').write_bytes(encode(dict(self.source(self.profile, 'match.rules.json'), label='other')))
        self.refused('other rules', send, profile=other)
        (other/'match.rules.json').unlink()
        self.refused('match.rules.json', send, profile=other)
        self.assertFalse(out.exists())

        def game(home):
            return next((home/'reference/dev/games').iterdir())

        def failed(home, g, **changes):
            self.fail_once(game(home), home, **changes)
            shutil.rmtree(g)
            self.collect(home, g.relative_to(self.world.root), sealed_schedule=load(home/'open'/base.tool.SEALED))

        def unplanned(home, g):
            shutil.copytree(game(home), home.parent/self.cell.name/'reference/dev/games'/('a'*64))
        cases = (
            ('do not support the ledger: dev/.* is missing', lambda home, g: shutil.rmtree(game(home))),
            ('selected no formal study yet', lambda home, g: shutil.rmtree(home.parent/self.cell.name)),
            ('registration.json.gz', lambda home, g: (home/'open/registration.json.gz').unlink()),
            ('sealed file: reference/test/results', lambda home, g: archive.write(
                home/'reference/test/results.json.gz', [])),
            ('unfinished, foreign or sealed', lambda home, g: (home/'notes.txt').write_text('mine')),
            ('not proven free of details', lambda home, g: failed(home, g, reason='no file in /workspace/run')),
            ('sealed file: reference/dev/games/aaaa', unplanned),
            ('a shard that no index lists', lambda home, g: archive.write(
                home/f'reference/dev/datasets/value/{digest(dict(mine=1))}.json.gz', dict(mine=1))),
            ('opening reservation differs', lambda home, g: reopen(train_opening(home), split='dev')),
            ('opening reservation differs', lambda home, g: reopen(train_opening(home.parent/self.cell.name), test_owner='x')),
            ('damaged opening reservation', lambda home, g: train_opening(home).write_bytes(b'no')),
            ('unexpected collection members|collection files', lambda home, g: (g/'receipt.json').write_text('{}')),
            ('unexpected package members', lambda home, g: (g/'package/labels.jsonl.gz').unlink()),
            ('other-sealed-schedule', lambda home, g: (g/collection.SEALED_PLAN).unlink()))
        for reason, change in cases:
            with self.subTest(reason):
                try:
                    self.refused(reason, self.damaged(change))
                    self.assertFalse(out.exists() or list(self.tmp.glob('.export-*')))
                finally:
                    shutil.rmtree(self.tmp/'copy')
        # An attempt that failed in plain words of the program is evidence like any other and travels unchanged.
        report = self.damaged(failed)()
        tool.restore(out, self.tmp/'place', seal=report['seal'])
        self.assertEqual(len([n for n in tree(self.tmp/'place') if '/failed-' in n]), 1)

    def fail_once(self, folder, home, error='ValueError', reason='no legal decision at tick 30'):
        """An earlier attempt of every kind stays in the evidence, so the collection knows of it as well."""
        record = dict(job=archive.read(folder/'summary.json.gz')['job'],
                      pool=archive.read(home/'protocol.json.gz')['pool'], error=error, reason=reason)
        archive.write(folder/f'failed-{digest(record)}.json.gz', record)

    def test_nothing_damaged_or_forged_is_restored(self):
        def attempt(reason, change, *, seal=None):
            copy, place = self.tmp/'copy', self.tmp/'place'
            shutil.copytree(self.sent, copy)
            with self.subTest(reason):
                found = change(copy)
                self.refused(reason, tool.restore, copy, place, seal=seal or found or self.report['seal'])
                self.assertEqual({p.name for p in self.tmp.iterdir()}, {'copy'})
            shutil.rmtree(copy)

        def resealed(**changes):
            """Someone edits the index and seals it again. The seal of that forgery is used, too."""
            def change(copy):
                index = load(copy/tool.INDEX)
                (copy/tool.INDEX).unlink()
                return save(copy/tool.INDEX, {**index, **{k: v(deepcopy(index[k])) for k, v in changes.items()}})
            return change
        attempt('digest mismatch', lambda c: None, seal='0'*64)
        attempt('digest mismatch', lambda c: resealed(heads=lambda v: ['q'])(c) and None)
        attempt('missing or additional files', lambda c: (c/'cell-1.tar').unlink())
        attempt('missing or additional files', lambda c: (c/'receipt.json').write_text('{}') and None)
        attempt('bundle damaged', lambda c: os.truncate(c/'study.tar', (c/'study.tar').stat().st_size//2))
        attempt('differs in training, use commit '+COMMIT, resealed(code=lambda v: dict(v, training='0'*64)))
        attempt('another verdict than at the sender', resealed(verdict=lambda v: '1'*64))
        attempt('registered for something else', resealed(registration=lambda v: dict(v, mode='full')))
        attempt('another study than the index names', resealed(engine=lambda v: dict(v, kernel='2'*64)))
        attempt('different versions', resealed(engine=lambda v: dict(v, revision='2'*40)))
        attempt("holds or lacks a file against its frozen study: .'carried/", resealed(carried=lambda v: {
            k: x for k, x in v.items() if k != 'collection/sealed-schedule.json'}))
        attempt('carried files are missing or damaged', resealed(carried=lambda v: dict(
            v, **{tool.SEALED: dict(v[tool.SEALED], sha256='3'*64)})))

        def fewer(copy):        # a study without its diagnosis is no selected study, whatever the index says
            for path in copy.glob('cell-1.tar*'):
                path.unlink()
            return resealed(parts=lambda v: v[:1])(copy)
        attempt('registered for something else', fewer)
        self.refused('needs a new place', tool.restore, self.sent, self.tmp, seal=self.report['seal'])

    def forge(self, copy, i=0, *, stage=None, **changes):
        """What somebody with these tools can send: any index and any bundle, each sealed properly again."""
        index = load(copy/tool.INDEX)
        part = index['parts'][i]
        if stage is not None:
            bundle, root = copy/part['file'], self.tmp/'forge'/transfer.ROOT
            versions = transfer.restore(bundle, root)['versions']
            for path in (bundle, bundle.with_name(bundle.name+'.manifest.json')):
                path.unlink()
            stage(root/part['folder'])
            made = transfer.pack(root, part['folder'], bundle, versions)
            part.update(manifest=made['manifest_sha256'], count=made['count'], bytes=made['bytes'])
            shutil.rmtree(root.parent)
        for k, change in changes.items():
            index[k] = change(index[k])
        (copy/tool.INDEX).unlink()
        return save(copy/tool.INDEX, index)

    def turned_away(self, reason, *, unpacked=False, sent=None, **forged):
        """Refused without a trace, also outside the new place, and mostly before the first write."""
        copy = self.tmp/'a/b/copy'
        shutil.copytree(sent or self.sent, copy)
        seal, before = self.forge(copy, **forged), tree(self.tmp)
        folders = {p for p in self.tmp.rglob('*') if p.is_dir()}
        with self.subTest(reason), patch.object(transfer, 'restore', side_effect=transfer.restore) as unpack:
            self.refused(reason, tool.restore, copy, self.tmp/'a/b/new/place', seal=seal)
            self.assertEqual(unpack.called, unpacked)
            self.assertEqual(tree(self.tmp), before)
            self.assertEqual({p for p in self.tmp.rglob('*') if p.is_dir()}, folders)
        shutil.rmtree(self.tmp/'a')

    def test_no_name_of_a_forged_index_leads_anywhere(self):
        key = self.home.name[-16:]
        cell = self.cell.name

        def first(name):
            return dict(folder=lambda v: name, parts=lambda v: [dict(v[0], folder=name), *v[1:]])

        def second(**changes):
            return dict(parts=lambda v: [v[0], dict(v[1], **changes)])
        plain = 'a part without a plain study folder'
        for name in (f'{self.tmp}/out-{key}', f'../../out-{key}', f'C:\\out-{key}', '..', f'.out-{key}', f'a/b-{key}', '', None):
            self.turned_away(plain, **first(name))
            self.turned_away(plain, **second(folder=name))
        self.turned_away(plain, **second(note='x'))
        self.turned_away('named twice', **second(folder=self.home.name.upper()[:-16]+key))
        self.turned_away('not the study of this index', folder=lambda v: cell)
        self.turned_away('not the study of this index', **first('open-reference-v1-'+'0'*16))
        self.turned_away('unknown bundle names', **second(file='../study.tar'))
        self.turned_away('that this sheet does not name', **first('other-'+key))
        self.turned_away('that this sheet does not name', **second(folder='other-'+cell[-16:]))
        index = load(self.sent/tool.INDEX)
        twice = [*index['parts'], dict(index['parts'][1], folder=cell[:-16]+'0'*16)]
        self.refused('that this sheet does not name', tool._roles, dict(index, parts=twice))
        self.turned_away('sheet that is not committed', registration=lambda v: dict(v, sheet='0'*64))
        self.turned_away('do not fit this kind', kind=lambda v: tool.QA)
        self.turned_away('unknown handoff', code=lambda v: dict(v, commit='main'))
        for name in ('../../canary', 'reference/test/results.json.gz', 'collection/package/extra'):
            self.turned_away('not those of such a handoff', carried=lambda v: dict(v, **{name: v[tool.SEALED]}))
        self.turned_away('not those of such a handoff', carried=lambda v: {k: x for k, x in v.items() if k != tool.SEALED})
        self.turned_away('cell-1.tar is another part', **second(count=1))
        self.turned_away('cell-1.tar is another part', **second(folder=cell[:-16]+'0'*16))

        def inner(copy_index):
            """The manifest beside a bundle names a place of its own, under a correct seal."""
            path = self.tmp/'a/b/copy/study.tar.manifest.json'
            body = dict(load(path), folder=f'{self.tmp}/out-{key}')
            path.unlink()
            return [dict(copy_index[0], manifest=save(path, body)), *copy_index[1:]]
        self.turned_away('unknown manifest', parts=inner)

    def test_a_forged_bundle_brings_no_foreign_file_and_no_other_reservation(self):
        """The canaries are written here. No sealed game exists in this test."""
        canary = dict(canary='public and made up')

        def add(*names):
            return lambda home: [archive.write(home/n, canary) for n in names]
        for name in ('reference/test/results.json.gz', 'reference/held/results.json.gz', 'heads/value/final.json.gz',
                     'validation/held.json.gz', 'carried/000999.json.gz', 'notes.json.gz', '../champions/ledger/00000000.json.gz',
                     '../openings/7.json.gz', f'reference/dev/games/{"a"*64}/summary.json.gz',
                     f'pilot/replayed/{"a"*64}.json.gz', f'reference/calibration/datasets/q/{"a"*64}.json.gz'):
            for i in (0, 1):
                self.turned_away('holds or lacks a file against its frozen study', i=i, stage=add(name))
        self.turned_away('holds or lacks a file', i=1, stage=add('open/registration.json.gz'))
        for i in (0, 1):
            for changes in (dict(split='dev'), dict(seed=7), dict(test_owner='0'*64), dict(note='x')):
                self.turned_away('opening reservation differs', unpacked=True, i=i,
                                 stage=lambda home: reopen(train_opening(home), **changes))
        self.turned_away('a shard that no index lists', unpacked=True, stage=add(
            f'reference/dev/datasets/value/{digest(canary)}.json.gz'))
        self.turned_away('not proven free of details', unpacked=True, i=1, stage=lambda home: self.fail_once(
            next((home/'reference/dev/games').iterdir()), home, reason='no space left on /data/run'))

        def other_plan(home):       # openings that the plan does not lead to, in a study named after them
            path = home/'protocol.json.gz'
            protocol = archive.read(path)
            protocol['openings']['train'].reverse()
            path.unlink()
            archive.write(path, protocol)
        self.refused('folder does not match its protocol', self.forge, self.copied(), stage=other_plan)
        shutil.rmtree(self.tmp/'forge')
        self.refused('openings differ from the frozen plan', tool._reservations, dict(
            archive.read(self.home/'protocol.json.gz'), openings={}))

    # --- the rules and the opening book that a study is built from ---

    def carry(self, sent, **files):
        """Sealed pieces that hold other bytes in one carried file, and the list of them that a forger would write."""
        made = {}

        def stage(home):
            scratch = self.tmp/'forge/files'
            names = {n: scratch/n for n in load(sent/tool.INDEX)['carried']}
            tool._unpack(home/'carried', names, load(sent/tool.INDEX)['carried'])
            for name, body in files.items():
                target = next(p for n, p in names.items() if n.startswith('profile/') and Path(n).stem == name)
                target.write_bytes(encode(body))
            made.update(tool._pieces(home/'carried', names))
        return dict(stage=stage, carried=lambda v: made)

    def source(self, folder, name):
        return json.loads((folder/name).read_bytes())

    def test_a_forged_bundle_brings_no_other_rules_or_opening_book(self):
        """Everything is sealed again and the frozen study is untouched. Only the files a fit is built from differ."""
        rules, book = (self.source(self.profile, n) for n in ('match.rules.json', 'combined.json'))
        stock = dict(book, stock=[v+1 for v in book['stock']])
        for reason, changes in (('other rules', dict(match=dict(rules, label='other'))), ('other rules', dict(match={})),
                                ('another opening book', dict(combined=stock)), ('another opening book', dict(combined={})),
                                ('another opening book', dict(combined=rules)), ('other rules', dict(match=book, combined=rules))):
            changes = {dict(match='match.rules').get(k, k): v for k, v in changes.items()}
            self.turned_away(reason, unpacked=True, **self.carry(self.sent, **changes))
        # The same content in another layout is the same profile, so the reason is never the new seal itself.
        copy = self.copied()
        seal = self.forge(copy, **self.carry(self.sent, combined=book))
        self.assertEqual(tool.restore(copy, self.tmp/'same', seal=seal)['status'], 'restored')

    def test_the_default_check_reads_the_profile_again(self):
        place = self.moved()
        self.assertEqual(tool.check(place)['status'], 'HELD')
        for name, reason in (('match.rules.json', 'other rules'), ('combined.json', 'another opening book')):
            path = place/'profile'/name
            raw = path.read_bytes()
            path.write_bytes(encode(dict(json.loads(raw), label='other')))
            for engine in (None, self.engine):
                self.refused(reason, tool.check, place, engine)
            path.unlink()
            self.refused('missing or additional profile files', tool.check, place)
            path.write_bytes(raw)
        (place/'profile/notes.json').write_text('{}')
        self.refused('missing or additional profile files', tool.check, place)
        (place/'profile/notes.json').unlink()
        self.assertEqual(tool.check(place, self.engine)['status'], 'READY')

    def test_a_profile_that_changes_during_the_export_stops_it(self):
        pack = transfer.pack
        for name in ('match.rules.json', 'combined.json'):
            for change in (lambda p, raw: p.write_bytes(raw+b' '), lambda p, raw: p.unlink(),
                           lambda p, raw: (p.unlink(), p.write_bytes(raw))):      # the same bytes in a new file, too
                profile = self.tmp/'profile'
                profile.mkdir()
                for n in ('match.rules.json', 'combined.json'):
                    shutil.copyfile(self.profile/n, profile/n)

                def packed(*args, **kwargs):
                    found = pack(*args, **kwargs)
                    if (profile/name).exists() and not changed:
                        changed.append(name)
                        change(profile/name, (profile/name).read_bytes())
                    return found
                changed = []
                with self.subTest(name), patch.object(transfer, 'pack', packed):
                    self.refused('the study changed while it was packed', tool.export, self.home, self.tmp/'out',
                                 folder=self.folder, profile=profile, heads=['value'])
                self.assertEqual(changed, [name])
                self.assertEqual({p.name for p in self.tmp.iterdir()}, {'profile'})
                shutil.rmtree(profile)

    def test_a_study_with_an_extended_book_carries_its_source(self):
        reference = base.tool.pilot.reference
        plan = extended_plan(archive.read(self.cell/'protocol.json.gz')['plan'])
        run = base.tool.Experiment(reference.build(plan, self.profile), self.tmp/'data'/transfer.ROOT)
        with redirect_stdout(io.StringIO()):
            base.tool.pilot.freeze(run)
            base.tool.pilot.collect(run, len(base.tool.pilot._jobs(run.study.frozen)))
        folder = self.collect(run.home, (self.tmp/'g').relative_to(self.world.root))
        got = tool.rehearse(run.home, self.tmp/'try', folder=folder, profile=self.profile, engine=self.engine)
        self.assertEqual((got['status'], got['kind'], got['engine_checked']), ('PASSED', tool.QA, True))
        self.assertIn('another opening book', got['refused']['other-opening-book'])
        sent, extended = self.tmp/'try/sent', archive.read(run.home/'protocol.json.gz')['book']
        self.turned_away('another opening book', unpacked=True, sent=sent, **self.carry(sent, combined=extended))
        other = self.tmp/'extended'
        shutil.copytree(self.profile, other, ignore=lambda d, names: [n for n in names if not n.endswith('.json')])
        (other/'combined.json').write_bytes(encode(extended))
        self.refused('another opening book', tool.export, run.home, self.tmp/'out', folder=folder, profile=other)
        self.assertFalse((self.tmp/'out').exists())

    def copied(self):
        return Path(shutil.copytree(self.sent, self.tmp/'copy'))

    def test_a_rehearsal_reports_and_leaves_the_sources_alone(self):
        got = tool.rehearse(self.home, self.tmp/'try', folder=self.folder, profile=self.profile, engine=self.engine)
        self.assertEqual((got['status'], got['kind'], got['engine_checked']), ('PASSED', tool.FORMAL, True))
        self.assertEqual(set(got['refused']), {'other-seal', 'missing-manifest', 'additional-file', 'truncated-bundle',
                                               'outside-folder', 'missing-game', 'changed-opening',
                                               'other-rules', 'other-opening-book'})
        self.assertEqual(load(self.tmp/'try/report.json'), got)

    def test_a_public_qa_study_moves_whole_and_never_fits(self):
        got = tool.rehearse(self.cell, self.tmp/'try', folder=self.qa)
        self.assertEqual((got['status'], got['kind'], got['admitted']), ('PASSED', tool.QA, []))
        self.assertTrue(all('qa-study-never-fits' in h['reasons'] and 'pilot-plan-never-fits' in h['reasons']
                            for h in got['heads'].values()))
        self.refused('never fits', tool.export, self.cell, self.tmp/'out', folder=self.qa, heads=['value'])
        self.turned_away('opening reservation differs', unpacked=True, sent=self.tmp/'try/sent',
                         stage=lambda home: reopen(train_opening(home), split='dev'))
        index = load(self.tmp/'try/sent'/tool.INDEX)
        self.refused('a qa study travels alone', tool._roles, dict(index, parts=index['parts']*2))
        self.assertEqual(tool.check(self.tmp/'try/moved', heads=['value'])['status'], 'HELD')


@SIM
class ProfileTests(unittest.TestCase):
    """The producer itself decides what is right here: the check has to agree with the study that the engine builds."""
    def setUp(self):
        if engines.kernel() in engines.UNDECLARED:
            self.skipTest('the sheet names AOE2_sim a4d23fc2')
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(patch.object(engines, 'checkout'))
        self.folder = siege_profile(Path(temp.name).resolve())
        self.rules, self.book = (json.loads((self.folder/n).read_bytes()) for n in ('match.rules.json', 'combined.json'))
        sheet = base.small()
        self.plan = base.sheets.cell(sheet, sheet['matrix']['cells'][0]['name'])

    def build(self, plan, rules, book):
        for name, body in (('match.rules.json', rules), ('combined.json', book)):
            (self.folder/name).write_bytes(encode(body))
        return json.loads(encode(base.tool.pilot.reference.build(plan, self.folder).frozen))

    def agreed(self, protocol, rules, book):
        """Whether these files are right for this frozen study, once both sides say the same."""
        try:
            built = digest(self.build(protocol['plan'], rules, book)) == digest(protocol)
        except ValueError:
            built = False
        try:
            tool._check_profile(protocol, tool._profile(self.folder))
            passed = True
        except ValueError:
            passed = False
        self.assertEqual(passed, built)
        return passed

    def test_only_the_source_files_of_the_frozen_study_pass(self):
        ground = dict(self.book, landscape=dict(self.book.get('landscape') or {}, safe_radius=6))
        there = dict(self.plan, profile=dict(self.plan['profile'], book=digest(ground)))
        for plan, book in ((self.plan, self.book), (extended_plan(self.plan), self.book),
                           (extended_plan(there), ground), (extended_plan(there, safe_radius=8), ground)):
            with self.subTest(opening=plan.get('opening')):
                protocol = self.build(plan, self.rules, book)
                self.assertTrue(self.agreed(protocol, self.rules, book))
                other = dict(book, stock=[v+1 for v in book['stock']])
                self.assertFalse(self.agreed(protocol, self.rules, other))
                self.assertFalse(self.agreed(protocol, dict(self.rules, label='other'), book))
                self.assertFalse(self.agreed(dict(protocol, book=other), self.rules, book))
                self.assertFalse(self.agreed(dict(protocol, profile=dict(protocol['profile'], book='0'*64)), self.rules, book))
                self.assertEqual(digest(protocol['book']) != digest(book), 'opening' in plan)
                if 'opening' not in plan:
                    continue
                self.assertFalse(self.agreed(protocol, self.rules, protocol['book']))    # extended already, not the source
                start = plan['opening']
                for change in (dict(add=start['add'][:1]), dict(book='0'*64), dict(rules='0'*64), dict(safe_radius=9)):
                    changed = dict(protocol, plan=dict(plan, opening=dict(start, **change)))    # it leads elsewhere now
                    self.assertFalse(self.agreed(changed, self.rules, book))


class EpochTests(unittest.TestCase):
    """Hand-written optimizer states. The learner alone decides whether it may continue from them."""
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        plan = dict(heads_case.PLAN, engine=dict(revision='b'*40))
        self.enterContext(patch.object(tool, 'commit', lambda: COMMIT))
        self.enterContext(patch.dict(heads_case.PROTOCOL, plan=plan))
        self.enterContext(patch.object(heads_case, 'STUDY', 'tiny-'+digest(heads_case.PROTOCOL)[:16]))
        self.home = heads_case.data_sets(self.tmp/'a'/transfer.ROOT)
        self.other = self.tmp/'b'/transfer.ROOT/self.home.name
        shutil.copytree(self.home.parent, self.other.parent)

    def epoch(self, home, i, task='value', torch=heads_case.TORCH, **changes):
        index = archive.read(home/f'reference/train/datasets/{task}/index.json.gz')
        settings = {k: v for k, v in heads_case.LEARNER.items() if k != 'tasks'} | heads_case.LEARNER['tasks'][task]
        archive.write(home/f'heads/{task}/epoch-{i:06}.json.gz', dict(dict(
            plan=dict(phase=task, data=digest(index), torch=torch, settings=settings), epoch=i, updates=3*i, finished=i == 2,
            curve=[dict(epoch=n) for n in range(1, i+1)], model=dict(tensors=dict(w=[.1*i])),
            optimizer=[dict(step=3*i, exp_avg=[-0., 1e-17*i], exp_avg_sq=[.25])]), **changes))

    def test_epochs_return_byte_for_byte_and_nothing_is_replaced(self):
        self.epoch(self.home, 1)
        made = tool.save_epochs(self.home, self.tmp/'one.tar', heads=['value'])
        self.assertEqual((made['epochs'], made['versions']['torch']), (dict(value=1), heads_case.TORCH))
        got = tool.load_epochs(self.tmp/'one.tar', self.other, expected=made['manifest_sha256'])
        self.assertEqual(got['added'], ['heads/value/epoch-000001.json.gz'])
        self.assertEqual(tree(self.other), tree(self.home))
        self.assertEqual(tool.load_epochs(self.tmp/'one.tar', self.other, expected=made['manifest_sha256'])['added'], [])
        self.epoch(self.other, 2)       # the other machine went on, so the older state must not come back
        with self.assertRaisesRegex(ValueError, 'further or another one'):
            tool.load_epochs(self.tmp/'one.tar', self.other, expected=made['manifest_sha256'])
        self.epoch(self.home, 2, updates=7)
        later = tool.save_epochs(self.home, self.tmp/'two.tar', heads=['value'])
        kept = tree(self.other)
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            tool.load_epochs(self.tmp/'two.tar', self.other, expected=later['manifest_sha256'])
        self.assertEqual(tree(self.other), kept)

    def test_a_gap_or_a_state_of_another_fit_is_refused(self):
        def attempt(reason, *epochs, heads=('value',)):
            for i, task, changes in epochs:
                self.epoch(self.home, i, task, **changes)
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                tool.save_epochs(self.home, self.tmp/'x.tar', heads=heads)
            self.assertFalse((self.tmp/'x.tar').exists())
            shutil.rmtree(self.home/'heads')
        attempt('missing epochs', (2, 'value', {}))
        attempt('not a state to continue from', (1, 'value', dict(optimizer=[])))
        attempt('not a state to continue from', (1, 'value', dict(curve=[])))
        attempt('not a state to continue from', (1, 'value', dict(finished=True)))
        attempt('epochs of another fit', (1, 'value', dict(plan=dict(phase='value', data='0'*64, torch='x', settings={}))))
        attempt('several torch builds', (1, 'value', {}), (2, 'value', dict(torch='2.9.0')))
        attempt('several torch builds', (1, 'value', {}), (1, 'clone', dict(torch='2.9.0')), heads=('value', 'clone'))

    @unittest.skipUnless(find_spec('torch'), 'torch unavailable')
    def test_the_learner_takes_the_moved_optimizer_state_unchanged(self):
        """The real restore and dump of the learner. No step is taken, so nothing is fitted."""
        import torch
        from training.loop import learner
        rows = [dict(step=3, exp_avg=[-.5, 2.**-40], exp_avg_sq=[.25, 0.]), dict(step=3, exp_avg=[[1.5]], exp_avg_sq=[[4.]])]
        self.epoch(self.home, 1, optimizer=rows)
        made = tool.save_epochs(self.home, self.tmp/'one.tar', heads=['value'])
        tool.load_epochs(self.tmp/'one.tar', self.other, expected=made['manifest_sha256'])
        state = archive.read(self.other/'heads/value/epoch-000001.json.gz')
        params = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(1, 1))]
        opt = torch.optim.AdamW(params, foreach=False)
        learner._restore_optimizer(opt, params, state['optimizer'], state['updates'])
        self.assertEqual(learner._dump_optimizer(opt, params), rows)
        with self.assertRaisesRegex(ValueError, 'bad AdamW counter'):
            learner._restore_optimizer(opt, params, state['optimizer'], state['updates']+1)


class PlainTests(unittest.TestCase):
    def test_only_named_open_files_may_travel(self):
        key = 'a'*64
        for name in ('protocol.json.gz', f'pilot/replayed-forks/{key}.json.gz', f'reference/dev/games/{key}/evidence.json.gz',
                     'reference/train/datasets/q/index.json.gz', 'open/registration.json.gz'):
            self.assertTrue(tool.TAKEN.fullmatch(name) and not tool.LEFT.fullmatch(name), name)
        for name in ('open/admission-0123456789abcdef.json.gz', 'heads/value/final.json.gz', 'open/sealed-schedule.json'):
            self.assertTrue(tool.LEFT.fullmatch(name) and not tool.TAKEN.fullmatch(name), name)
        for name in ('reference/test/results.json.gz', 'validation/held.json.gz', 'qualification/results.json.gz',
                     f'reference/dev/games/{key}/.partial-x', 'open/receipt.json.gz', '.env'):
            self.assertFalse(tool.TAKEN.fullmatch(name) or tool.LEFT.fullmatch(name), name)

    def test_a_failure_travels_only_in_plain_words(self):
        job = dict(seed=1)

        def harmless(reason, error='ValueError', **more):
            record = dict(dict(job=job, pool='p', error=error, reason=reason), **more)
            return tool._harmless(record, digest(record), job, 'p')
        for reason in ('', 'invalid job assignment', "'start'", 'need 3 of 4 games, got 1.5 (or 2)',
                       'other keys: [1, 2], {3}', 'digest mismatch.', 'at tick -30: no order'):
            self.assertTrue(harmless(reason), reason)
        for reason in ('/home/a/x', '/workspace/x', '/data/x', "open('/srv')", 'in /x', '/', 'a/b', '~', '~a', '$HOME', '%TEMP%',
                       'C:\\x', 'C:/x', 'C:x', '\\\\host\\share', 'a\\b', 'file:x', 'http://x', 'notes.txt', '.env', '..',
                       'me@host', 'laptop.local', '10.0.0.7', 'host:22', 'fe80::1', 'naïve', '\uff0fdata', 'a\nb', 'x'*513, 3, None):
            self.assertFalse(harmless(reason), reason)
        for error in ('OSError', 'FileNotFoundError', 'PermissionError', 'Custom', '/x', None):
            self.assertFalse(harmless('plain', error), error)
        self.assertFalse(harmless('plain', host='x'))
        self.assertFalse(harmless('plain', job=dict(seed=2)))
        self.assertFalse(harmless('plain', pool='q'))
        self.assertFalse(tool._harmless(dict(job=job, pool='p', error='ValueError', reason='x'), 'a'*64, job, 'p'))

    def test_the_commit_needs_committed_sources(self):
        with patch.object(tool.subprocess, 'check_output', side_effect=['?? tools/new.py\n']):
            with self.assertRaisesRegex(ValueError, 'uncommitted changes'):
                tool.commit()
        with patch.object(tool.subprocess, 'check_output', side_effect=['', COMMIT+'\n']) as git, \
                patch.dict(os.environ, GIT_DIR='/elsewhere'):
            self.assertEqual(tool.commit(), COMMIT)
        self.assertTrue(all('GIT_DIR' not in c.kwargs['env'] for c in git.call_args_list))


if __name__ == '__main__':
    unittest.main()
