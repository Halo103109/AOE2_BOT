"""A clone published by the real _fit_head travels heads-out -> import with its frozen control.

Tables that no training could have produced are refused on both machines, even fully resealed.

Public synthetic records and a hand-made completed checkpoint. No optimizer step, match or real study.
"""
from copy import deepcopy
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from loop_cases import fork, q_index
import test_loop_handoff as base
import test_loop_policy_diagnosis as fixture
from training.loop import archive, evaluation, policy_baseline, shards, transfer
from training.loop.protocol import digest

handoff, tree, replace = base.handoff, base.tree, base.replace
CLONE = 'heads/clone'
CONTROLS, REPORT, GATE = (f'{CLONE}/{n}.json.gz' for n in ('menu-controls', 'assessment', 'gate'))
MODERN = [f'{CLONE}/{n}.json.gz' for n in
          ('epoch-000001', 'final', 'model', 'menu-controls', 'assessment', 'gate')]


def study_plan():
    """The settings that completed_clone_fixture fits with, frozen as a study."""
    plan = deepcopy(fixture.PLAN)
    plan['learner'].update(device='cpu', architecture='structured', seed=7,
                           min_families=2, max_censored=.1)
    plan['learner']['tasks'] = dict(clone=dict(epochs=1), value={}, q={})
    return dict(fixture.FROZEN, plan=plan, profile=dict(rules=digest('rules')))


PROTOCOL = study_plan()
STUDY = f'{PROTOCOL["plan"]["name"]}-{digest(PROTOCOL)[:16]}'


def rebind(home, *, report=None, controls=None, drop_proof=False):
    """Reseal a clone so that only its provenance, never a plain digest, can be wrong."""
    value = archive.read(home/REPORT)
    if controls is not None:
        replace(home/CONTROLS, controls)
        value['menu_comparison'] = dict(value['menu_comparison'], artifact=digest(controls), **{
            k: controls[k] for k in ('train', 'source_model', 'parameters')})
    if drop_proof:
        del value['menu_comparison']
    value.update(report or {})
    replace(home/REPORT, value)
    replace(home/GATE, dict(archive.read(home/GATE), assessment=digest(value)))


def identity(root):
    """Content and file identity. A rewritten file differs even when its bytes do not."""
    return {p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in root.iterdir()}


TORCH = unittest.skipUnless(find_spec('torch'), 'CPU checkpoint fixture requires torch')


class Machines(unittest.TestCase):
    """Two machines around one published clone. Subclasses choose the recorded decisions."""
    scripts = dict(train=fixture.usual, dev=fixture.usual)

    @classmethod
    def setUpClass(cls):
        """Publish once. Tests edit copies, so the slow part is not repeated."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.first = Path(folder.name)
        root = cls.first/'local'/'rl-loop'
        home = root/STUDY
        archive.write(home/'protocol.json.gz', PROTOCOL)
        for seed in (s for group in PROTOCOL['openings'].values() for s in group):
            archive.write(root/'openings'/f'{seed}.json.gz', dict(seed=seed))
        audits, plain = dict(train=[], dev=[]), fixture.played

        def played(pool, job, *args):
            game = plain(pool, job, *args)
            audits[job['split']].append(fork(game['summary']))
            return game
        for split in ('train', 'dev'):
            with patch.object(fixture, 'played', played):
                fixture.DiagnosisTest.build(home/'reference'/split, split, cls.scripts[split])
        for split in ('train', 'dev', 'calibration'):  # hand-written data of the two other heads
            results = home/'reference'/split/'results.json.gz'
            if not results.exists():
                archive.write(results, [dict(split=split)])
            for task in ('value',) if split == 'calibration' else ('value', 'q'):
                part = home/'reference'/split/'datasets'/task
                recorded = archive.read(results)
                keys = [archive.write(part/f'{digest(s)}.json.gz', s) for s in (
                    dict(task=task, split=split, part=i) for i in range(len(recorded) if task == 'q' else 1))]
                archive.write(part/'index.json.gz', q_index(PROTOCOL, split, recorded, audits[split], keys)
                              if task == 'q' else dict(
                    task=task, split=split, reference=PROTOCOL['reference'], engine=PROTOCOL['engine'],
                    salt=PROTOCOL['plan']['salt'], results=digest(recorded),
                    chunks=[dict(key=key, audits=[]) for key in keys]))
        import torch
        cls.versions = dict(base.VERSIONS, torch=torch.__version__)
        report = handoff.export(home, cls.first/'in.tar', kind='heads-in', heads=handoff.HEADS,
                                versions=cls.versions)
        transfer.restore(cls.first/'in.tar', cls.first/'colab'/'rl-loop', records=True,
                         expected=report['manifest_sha256'])
        cls.publish(cls.first/'colab'/'rl-loop'/STUDY)

    @classmethod
    def experiment(cls, home):
        """The real Experiment over this folder, plus the completed checkpoint for its train data."""
        maker = fixture.DiagnosisTest('test_strata_and_teacher_intents')
        maker.home = home
        train, dev = (shards.open_index(home/'reference'/s/'datasets'/'clone') for s in ('train', 'dev'))
        ex, model, _, completed = maker.completed_clone_fixture(train, STUDY)
        return ex, model, completed, train, dev

    @classmethod
    def publish(cls, home):
        ex, _, completed, train, dev = cls.experiment(home)
        completed(home/CLONE, train)
        # The checkpoint is already complete, so the real _fit resumes it without an update.
        with patch('torch.optim.AdamW.step', side_effect=AssertionError('optimizer step')):
            ex._fit_head('clone', [train, dev])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        for name in ('local', 'colab'):
            shutil.copytree(self.first/name, self.tmp/name)
        # Temporary files need no durability.
        flush = patch('os.fsync', lambda fd: None)
        flush.start()
        self.addCleanup(flush.stop)
        self.home, self.remote = (self.tmp/n/'rl-loop'/STUDY for n in ('local', 'colab'))
        self.back = self.tmp/'out.tar'

    def export(self, heads=('clone',)):
        return handoff.export(self.remote, self.back, kind='heads-out', heads=heads,
                              versions=self.versions)['manifest_sha256']

    def load(self, key, bundle=None):
        return handoff.import_heads(bundle or self.back, self.home, expected=key, versions=self.versions)

    def forge(self, change, heads='clone'):
        """A well-formed bundle whose content the exporter would have refused."""
        root = self.tmp/'forged'/'rl-loop'
        shutil.rmtree(root.parent, ignore_errors=True)
        transfer.restore(self.back, root)
        change(root/STUDY)
        bundle = self.tmp/'forged.tar'
        for path in (bundle, bundle.with_name(bundle.name+'.manifest.json')):
            path.unlink(missing_ok=True)
        return transfer.pack(root, STUDY, bundle, dict(self.versions, kind='heads-out', heads=heads)
                             )['manifest_sha256'], bundle

    def refused(self, message, call, *args):
        before = tree(self.tmp)
        with self.assertRaisesRegex((ValueError, OSError), message):
            call(*args)
        self.assertEqual(tree(self.tmp), before)
        self.assertEqual([p for p in self.tmp.rglob('.handoff-*')], [])

    def value_and_q(self, home):
        """Hand-written results of the other heads around real, compatible networks."""
        import torch
        clone = archive.read(home/CLONE/'model.json.gz')
        for task, part in (('value', 'reference.'), ('q', 'intervention.')):
            folder = home/'heads'/task
            index = {s: archive.read(home/'reference'/s/'datasets'/task/'index.json.gz')
                     for s in handoff._splits(task)}
            model = dict(deepcopy(clone), phases=[task])
            name = next(k for k in model['tensors'] if k.startswith(part) and k.endswith('.bias'))
            model['tensors'][name] = (torch.tensor(model['tensors'][name])+.5).tolist()
            settings = {k: v for k, v in PROTOCOL['plan']['learner'].items() if k != 'tasks'}
            state = dict(plan=dict(phase=task, data=digest(index['train']), torch=self.versions['torch'],
                                   settings=settings), epoch=1, finished=True, model=model)
            for file in ('epoch-000001', 'final'):
                archive.write(folder/f'{file}.json.gz', state)
            if task == 'value':
                archive.write(folder/'baselines.json.gz', dict(train=digest(index['train'])))
                archive.write(folder/'calibration.json.gz', dict(original=digest(model), temperature=2.,
                                                                 set=digest(index['calibration'])))
                model = dict(model, temperature=2.)
            archive.write(folder/'assessment.json.gz', dict(
                model=archive.write(folder/'model.json.gz', model), dataset=digest(index['dev'])))

    def assess(self, home, model, path):
        """The real joint assessment and clone report. Only the V and Q reports are stubs."""
        ex, _, _, train, dev = self.experiment(home)

        def dataset(split, task):
            if task == 'clone':
                return dict(train=train, dev=dev)[split]
            return _Index(archive.read(home/'reference'/split/'datasets'/task/'index.json.gz'))

        with patch.object(ex, '_dataset', side_effect=dataset), \
                patch('training.loop.data.compatible'), patch.object(ex, '_separate'), \
                patch('training.loop.shards.dataset_id', side_effect=_dataset_id), \
                patch.object(ex, '_value_report', return_value='value-fixture'), \
                patch.object(evaluation, 'q_report', return_value='q-fixture'), \
                patch.object(policy_baseline, 'freeze', side_effect=AssertionError('refit controls')):
            return ex._assess(model, 'dev', path)

    def merge(self, home):
        from training.loop.learner import combine
        self.value_and_q(home)
        merged = combine(*(archive.read(home/'heads'/t/'model.json.gz') for t in handoff.HEADS))
        archive.write(home/'imitation.json.gz', merged)
        return merged, self.assess(home, merged, home/'heads'/'assessment.json.gz')


@TORCH
class CloneHandoffTest(Machines):
    def test_modern_clone_round_trip_and_read_only_use(self):
        before = tree(self.home)
        report = self.load(self.export())
        self.assertEqual((report['added'], report['reused']), (MODERN, []))
        self.assertEqual(tree(self.home/'heads'), tree(self.remote/'heads'))
        self.assertEqual({k: v for k, v in tree(self.home).items() if k in before}, before)
        self.assertTrue(all((self.home/n).stat().st_nlink == 1 for n in MODERN))
        # The receiving machine resumes and reads the control without a fit, a freeze or a write.
        after = tree(self.home)
        ex, model, _, train, dev = self.experiment(self.home)
        with patch.object(ex, '_fit', side_effect=AssertionError('fit')), \
                patch.object(policy_baseline, 'freeze', side_effect=AssertionError('refit controls')), \
                patch('training.loop.experiment.write', side_effect=AssertionError('write')), \
                patch.object(ex, '_dataset', return_value=train):
            self.assertEqual(ex._fit_head('clone', [train, dev]), digest(model))
            controls = ex._published_policy_controls(dev)
        self.assertEqual(controls, archive.read(self.remote/CONTROLS))
        published = archive.read(self.home/REPORT)
        self.assertEqual(evaluation.policy_report(model, dev, controls=controls), published)
        self.assertEqual(tree(self.home), after)
        again = self.load(handoff_key(self.back))
        self.assertEqual((again['added'], again['reused'], tree(self.home)), ([], MODERN, after))

    def test_legacy_five_file_clone_still_travels(self):
        rebind(self.remote, drop_proof=True)
        (self.remote/CONTROLS).unlink()
        report = self.load(self.export())
        self.assertEqual(report['added'], [n for n in MODERN if n != CONTROLS])
        self.assertEqual(tree(self.home/'heads'), tree(self.remote/'heads'))

    def test_three_modern_heads_with_their_joint_report(self):
        merged, joint = self.merge(self.remote)
        self.assertEqual(joint['clone']['menu_comparison']['artifact'], digest(archive.read(self.remote/CONTROLS)))
        key = self.export(handoff.HEADS)
        report = self.load(key)
        self.assertEqual(report['added'][:6], MODERN)
        self.assertEqual(report['added'][-2:], ['heads/assessment.json.gz', 'imitation.json.gz'])
        self.assertEqual(tree(self.home/'heads'), tree(self.remote/'heads'))
        self.assertEqual(self.assess(self.home, merged, self.home/'again.json.gz'), joint)
        self.assertEqual((self.home/'again.json.gz').read_bytes(),
                         (self.remote/'heads'/'assessment.json.gz').read_bytes())
        shutil.rmtree(self.home/'heads')
        for name in ('again.json.gz', 'imitation.json.gz'):
            (self.home/name).unlink()

        def joint_clone(**changes):
            def change(home):
                path = home/'heads'/'assessment.json.gz'
                replace(path, dict(joint, clone=dict(joint['clone'], **changes)))
            return change
        proof = joint['clone']['menu_comparison']
        for message, change in (
                ('missing its frozen', joint_clone(model=digest('other'))),
                ('missing its frozen', joint_clone(dataset=digest('other'))),
                ('missing frozen policy control lineage', joint_clone(menu_comparison=dict(status='unavailable'))),
                ('wrong frozen policy control proof', joint_clone(menu_comparison=dict(proof, artifact=digest(0)))),
                ('wrong frozen policy control proof', joint_clone(menu_comparison=dict(proof, train=digest(0))))):
            with self.subTest(message):
                self.refused(message, self.load, *self.forge(change, heads='clone,value,q'))

    def test_three_heads_around_a_legacy_clone(self):
        rebind(self.remote, drop_proof=True)
        (self.remote/CONTROLS).unlink()
        _, joint = self.merge(self.remote)
        self.assertEqual(joint['clone']['menu_comparison']['status'], 'unavailable')
        self.load(self.export(handoff.HEADS))
        self.assertEqual(tree(self.home/'heads'), tree(self.remote/'heads'))
        shutil.rmtree(self.home/'heads')
        (self.home/'imitation.json.gz').unlink()

        def named(home):
            replace(home/'heads'/'assessment.json.gz', dict(joint, clone=dict(
                joint['clone'], menu_comparison=dict(artifact=digest('nowhere')))))
        self.refused('unpublished policy control', self.load, *self.forge(named, heads='clone,value,q'))

    def edits(self):
        """Every broken publication, resealed as far as a forger could."""
        controls = archive.read(self.remote/CONTROLS)
        proof = archive.read(self.remote/REPORT)['menu_comparison']
        table = deepcopy(controls)
        table['table']['menus'][0]['action'] = 0
        other = digest('other')
        return [
            ('menu-controls', lambda h: (h/CONTROLS).unlink()),
            ('digest', lambda h: replace(h/CONTROLS, table)),
            ('gzip', lambda h: (h/CONTROLS).write_bytes(b'damaged')),
            ('unexpected', lambda h: archive.write(h/CLONE/'menu-controls-2.json.gz', controls)),
            ('unexpected', lambda h: rebind(h, drop_proof=True)),
            ('lineage', lambda h: rebind(h, report=dict(menu_comparison=None))),
            ('lineage', lambda h: rebind(h, report=dict(menu_comparison=dict(status='unavailable')))),
            ('control proof', lambda h: rebind(h, report=dict(menu_comparison=dict(proof, source_model=other)))),
            ('control proof', lambda h: rebind(h, report=dict(menu_comparison=dict(proof, parameters={})))),
            ('provenance', lambda h: rebind(h, controls=dict(controls, train=other))),
            ('provenance', lambda h: rebind(h, controls=dict(controls, source_model=other))),
            ('provenance', lambda h: rebind(h, controls=dict(controls, parameters=dict(
                controls['parameters'], min_families=1)))),
            ('provenance', lambda h: rebind(h, controls=dict(controls, families=controls['families'][1:]))),
            ('table', lambda h: rebind(h, controls=dict(controls, table={}))),
            ('does not belong', lambda h: rebind(h, report=dict(dataset=other))),
            ('another clone', lambda h: replace(h/GATE, dict(archive.read(h/GATE), assessment=other))),
            ('unfinished head', lambda h: (h/REPORT).unlink()),
        ]

    def test_broken_publications_are_not_exported(self):
        saved = tree(self.remote/CLONE)
        for i, (message, change) in enumerate(self.edits()):
            with self.subTest(i=i, message=message):
                change(self.remote)
                self.refused(message, self.export)
            shutil.rmtree(self.remote/CLONE)
            (self.remote/CLONE).mkdir()
            for name, content in saved.items():
                (self.remote/CLONE/name).write_bytes(content)
        path, outside = self.remote/CONTROLS, self.tmp/'outside.json.gz'
        path.rename(outside)
        path.symlink_to(outside)
        self.refused('ordinary', self.export)
        path.unlink()
        path.mkdir()
        self.refused('ordinary', self.export)
        path.rmdir()
        outside.rename(path)
        self.export()

    def test_broken_bundles_are_not_imported(self):
        key = self.export()
        for i, (message, change) in enumerate(self.edits()):
            with self.subTest(i=i, message=message):
                # A damaged record is already refused while unpacking.
                expected = 'unreadable record' if message == 'gzip' else message
                self.refused(expected, self.load, *self.forge(change))
                self.assertFalse((self.home/'heads').exists())
        self.load(key)

    def test_other_local_data_or_files_refuse_the_import(self):
        key = self.export()
        for split, message in (('train', 'other data'), ('dev', 'does not belong')):
            index = self.home/'reference'/split/'datasets'/'clone'/'index.json.gz'
            saved = index.read_bytes()
            replace(index, dict(archive.read(index), results=digest('other games')))
            self.refused(message, self.load, key)
            index.write_bytes(saved)
        controls = archive.read(self.remote/CONTROLS)
        archive.write(self.home/CONTROLS, dict(controls, table=dict(controls['table'], prior=[])))
        self.refused('digest', self.load, key)
        (self.home/CONTROLS).unlink()
        self.load(key)

    def test_interrupted_import_has_no_gate_and_can_be_repeated(self):
        key, link = self.export(), os.link
        for stop in MODERN[1:]:
            with self.subTest(stop):
                def broken(source, target):
                    if Path(target) == self.home/stop:
                        raise OSError('stopped')
                    link(source, target)
                with patch('os.link', broken), self.assertRaisesRegex(OSError, 'stopped'):
                    self.load(key)
                present = {n for n in MODERN if (self.home/n).exists()}
                self.assertEqual(present, set(MODERN[:MODERN.index(stop)]))
                self.assertNotIn(GATE, present)
                # An assessment never appears before the control it binds.
                self.assertTrue(REPORT not in present or CONTROLS in present)
                self.load(key)
                self.assertEqual(tree(self.home/'heads'), tree(self.remote/'heads'))
                shutil.rmtree(self.home/'heads')


def scouting(job):
    """The usual decisions, then one with a menu that the dev games never offer."""
    return [*fixture.USUAL, fixture.step(fixture.SCOUTS, [0, fixture.SCOUTS])]


@TORCH
class FrozenTableTest(Machines):
    scripts = dict(train=scouting, dev=fixture.usual)
    RARE = [0, fixture.SCOUTS]
    TYPICAL = (0, 6, 8, 10)  # of impossible(): both kinds of illegal action and repeated identity

    def setUp(self):
        super().setUp()
        self.controls = archive.read(self.remote/CONTROLS)
        train, dev = (shards.open_index(self.remote/'reference'/s/'datasets'/'clone') for s in ('train', 'dev'))
        offered = {s: {policy_baseline.option_key(r['state']['choices'], r['state']['tables']['options'])
                       for r in ds['rows'] if r['state']['choices'] == self.RARE}
                   for s, ds in (('train', train), ('dev', dev))}
        self.assertEqual(offered['dev'], set())
        self.rare, = offered['train']

    def row(self, table, name, key):
        return next(r for r in table[name] if key in (r.get('menu'), r.get('key')))

    def edited(self, change):
        controls = deepcopy(self.controls)
        change(controls['table'])
        self.assertNotEqual(digest(controls), digest(self.controls))  # 6.0 == 6
        return controls

    def impossible(self):
        """(message, edit) for tables that no training could have written."""
        bows, scouts, both = fixture.BOWS, fixture.SCOUTS, [0, fixture.BOWS]

        def put(name, key, /, **values):
            return lambda t: self.row(t, name, key).update(values)

        def repeat(name, key, action):
            return lambda t: t[name].append(dict(self.row(t, name, key), action=action))

        def drop(name, key):
            return lambda t: t[name].remove(self.row(t, name, key))

        def add(name, key, /, **values):
            return lambda t: t[name].append(dict(self.row(t, name, key), **values))
        illegal = 'illegal frozen control'
        return [
            (illegal, put('menus', both, action=999)),
            (illegal, put('menus', both, action=scouts)),  # offered elsewhere, not by this menu
            (illegal, put('menus', both, action=float(bows))),
            (illegal, put('menus', both, action=str(bows))),
            (illegal, put('menus', both, action=False)),
            (illegal, put('options', self.rare, action=999)),
            (illegal, put('options', self.rare, action=bows)),  # only the train data shows this one
            (illegal, put('options', self.rare, action=None)),
            # Both rows are legal alone. A dictionary would silently keep the last.
            ('repeated frozen control menu', repeat('menus', both, 0)),
            ('repeated frozen control menu', repeat('menus', both, bows)),
            ('repeated frozen control key', repeat('options', self.rare, 0)),
            ('repeated frozen control key', repeat('options', self.rare, scouts)),
            ('control menu', put('menus', both, menu=[0, 0, bows])),
            ('control menu', put('menus', both, menu=[bows, 0])),
            ('control menu', put('menus', both, menu=[0])),
            ('control menu', put('menus', both, menu=[False, bows])),
            ('control menu', put('menus', both, menu=None)),
            ('control option', put('options', self.rare, key='rare')),
            ('control row', put('options', self.rare, menu=both)),
            ('control row', lambda t: self.row(t, 'menus', both).pop('support')),
            ('control row', lambda t: t['menus'].append(None)),
            ('control prior', lambda t: t['prior'].append(0)),
            ('control prior', lambda t: t['prior'].append(True)),
            ('control prior', lambda t: t['prior'].append(99)),
            ('control support', put('options', self.rare, support='sufficient_support')),
            ('control support', put('options', self.rare, families=0)),
            ('control support', put('options', self.rare, families=True)),
            ('control support', put('menus', both, decisions=1)),
            ('support differs', put('menus', both, decisions=10**6)),
            ('support differs', put('options', self.rare, families=1)),
            ('menus are not those', drop('menus', both)),
            ('menus are not those', add('menus', both, menu=[0, bows, scouts])),
            ('options are not those', drop('options', self.rare)),
            ('options are not those', add('options', self.rare, key=digest('never offered'))),
            ('control table', lambda t: t.update(extra=[])),
            ('control table', lambda t: t.update(options={})),
        ]

    def test_option_seen_only_in_training_travels(self):
        rare = self.row(self.controls['table'], 'options', self.rare)
        self.assertEqual((rare['action'], rare['families'], rare['support']), (fixture.SCOUTS, 2, 'low_support'))
        key = self.export()
        # Admission rests on train alone, so unreadable dev decisions change nothing.
        for path in (self.home/'reference'/'dev'/'datasets'/'clone').iterdir():
            if path.name != 'index.json.gz':
                path.write_bytes(b'closed')
        with patch.object(policy_baseline, 'learn', side_effect=AssertionError('refit')), \
                patch.object(evaluation, 'policy_report', side_effect=AssertionError('scored')):
            self.assertEqual(self.load(key)['added'], MODERN)
        self.assertEqual(archive.read(self.home/CONTROLS), self.controls)

    def test_impossible_tables_are_refused_everywhere(self):
        key = self.export()
        saved = tree(self.remote/CLONE)
        ex, _, _, train, dev = self.experiment(self.remote)
        for i, (message, change) in enumerate(self.impossible()):
            with self.subTest(i=i, message=message):
                controls = self.edited(change)
                self.refused(message, self.load, *self.forge(lambda h: rebind(h, controls=controls)))
                self.assertFalse((self.home/'heads').exists())
                rebind(self.remote, controls=controls)
                self.refused(message, lambda: handoff.export(
                    self.remote, self.tmp/'again.tar', kind='heads-out', heads=['clone'], versions=self.versions))
                if i in self.TYPICAL:  # The same rules guard a table that already lies in a study.
                    with patch.object(ex, '_dataset', return_value=train), \
                            self.assertRaisesRegex(ValueError, message):
                        ex._published_policy_controls(dev)
            for name, content in saved.items():
                (self.remote/CLONE/name).write_bytes(content)
        self.assertEqual(self.load(key)['added'], MODERN)

    def test_refused_bundle_leaves_an_installed_clone_alone(self):
        self.load(self.export())
        before = identity(self.home/CLONE)
        for i in self.TYPICAL:
            message, change = self.impossible()[i]
            with self.subTest(message):
                forged = self.forge(lambda h, c=self.edited(change): rebind(h, controls=c))
                self.refused(message, self.load, *forged)
                self.assertEqual(identity(self.home/CLONE), before)

    def test_a_legal_but_different_action_is_not_authenticated(self):
        """The documented limit. A complete reseal is not a signature and nothing is learned again."""
        controls = self.edited(lambda t: self.row(t, 'options', self.rare).update(action=0))
        self.export()
        self.load(*self.forge(lambda h: rebind(h, controls=controls)))
        self.assertEqual(archive.read(self.home/CONTROLS), controls)

    def test_without_the_train_decisions_legality_is_never_assumed(self):
        key = self.export()
        folder = self.home/'reference'/'train'/'datasets'/'clone'
        shard = next(p for p in sorted(folder.iterdir()) if p.name != 'index.json.gz')
        saved, outside = shard.read_bytes(), self.tmp/'outside.json.gz'
        shard.unlink()
        self.refused(shard.name, self.load, key)
        outside.write_bytes(saved)
        shard.symlink_to(outside)
        self.refused('ordinary', self.load, key)
        shard.unlink()
        archive.write(shard, dict(archive.read(outside), rows=[]))
        self.refused('digest', self.load, key)
        shard.unlink()
        # A legacy clone has no table to check and never needed these files.
        rebind(self.remote, drop_proof=True)
        (self.remote/CONTROLS).unlink()
        self.back = self.tmp/'legacy.tar'
        self.assertEqual(self.load(self.export())['added'], [n for n in MODERN if n != CONTROLS])
        shutil.rmtree(self.home/'heads')
        shard.write_bytes(saved)
        self.assertEqual(self.load(key, self.tmp/'out.tar')['added'], MODERN)

    def test_gate_failure_is_unusable_until_the_same_bundle_adds_only_the_gate(self):
        key, link = self.export(), os.link

        def broken(source, target):
            if Path(target) == self.home/GATE:
                raise OSError('stopped')
            link(source, target)
        with patch('os.link', broken), self.assertRaisesRegex(OSError, 'stopped'):
            self.load(key)
        partial = identity(self.home/CLONE)
        self.assertEqual(set(partial), {Path(n).name for n in MODERN if n != GATE})
        ex, _, _, train, dev = self.experiment(self.home)
        with patch.object(ex, '_dataset', return_value=train), \
                self.assertRaisesRegex(ValueError, 'missing or non-ordinary clone gate'):
            ex._published_policy_controls(dev)
        with self.assertRaisesRegex(fixture.tool.Evidence, 'clone model: not finished'):
            fixture.tool.diagnose(self.home, model=True)
        self.refused('gate', lambda: handoff.export(
            self.home, self.tmp/'partial.tar', kind='heads-out', heads=['clone'], versions=self.versions))
        self.assertEqual(identity(self.home/CLONE), partial)
        report = self.load(key)
        self.assertEqual((report['added'], report['reused']), ([GATE], [n for n in MODERN if n != GATE]))
        complete = identity(self.home/CLONE)
        self.assertEqual({k: v for k, v in complete.items() if k in partial}, partial)
        self.assertEqual(self.load(key)['added'], [])
        self.assertEqual(identity(self.home/CLONE), complete)
        with patch.object(ex, '_dataset', return_value=train):
            self.assertEqual(ex._published_policy_controls(dev), self.controls)
        self.assertEqual(fixture.tool.diagnose(self.home, model=True)['model']['sha256'],
                         digest(archive.read(self.home/CLONE/'model.json.gz')))


class _Index(dict):
    """A hand-written index standing in for the V or Q data set."""


def _dataset_id(ds, original=shards.dataset_id):
    return digest(dict(ds)) if isinstance(ds, _Index) else original(ds)


def handoff_key(bundle):
    return transfer.verify(bundle)['manifest_sha256']


if __name__ == '__main__':
    unittest.main()
