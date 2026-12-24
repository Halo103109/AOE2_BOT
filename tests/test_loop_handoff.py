"""Hand-written archives for the head exchange. No fit, network or real study."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from loop_cases import SIM, fork, probe, q_index
from training.loop import archive, comparison, games, transfer
from training.loop.protocol import digest

# AOE2_sim has its own tools package, which comes first on the documented test path.
_spec = spec_from_file_location('loop_handoff', Path(__file__).resolve().parents[1]/'tools'/'loop_handoff.py')
handoff = module_from_spec(_spec)
_spec.loader.exec_module(handoff)

TORCH = '2.8.0+cu126'
VERSIONS = dict(bot='a'*40, sim='b'*40, torch=TORCH)
LEARNER = dict(width=8, batch=4, seed=3, min_families=2, max_censored=.1, tasks={t: dict(epochs=2, lr=.1) for t in (*handoff.HEADS, 'ppo')})
PLAN = dict(name='tiny', learner=LEARNER, salt='handoff', teach='rule', known=['base'], settings={},
            cases=[dict(name='duel', lineup=['@', '?'], game=dict(teams=[1, 2], limit_s=60))])
OPENINGS = games.allocate(20, dict(train=2, dev=1, calibration=1, test=1), PLAN['salt'])
SEEDS = sorted(s for seeds in OPENINGS.values() for s in seeds)
PROTOCOL = dict(plan=PLAN, openings=OPENINGS, engine=digest('engine'), reference=digest('population'),
                pool=digest('pool'), profile=dict(rules=digest('rules')))
STUDY = 'tiny-'+digest(PROTOCOL)[:16]
GAME = 'c'*64


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def replace(path, value):
    path.unlink()
    archive.write(path, value)


def games_of(split):
    """Every scheduled game of one partition with one recorded intervention, and its audits."""
    jobs = games.schedule(PLAN['cases'], OPENINGS[split], ['rule'], PLAN['known'], salt=PLAN['salt'],
                          split=split, stage='reference')
    results = [dict(job=j, pool=PROTOCOL['pool'], engine=PROTOCOL['engine'], source='sim', status='win',
                    ending='conquest',
                    winners=[j['seat']], match=digest(['match', j]), hash=digest(['whole game', j]),
                    evidence=digest(['evidence', j]), probes=[], subject=dict(target='win'),
                    opponent=dict(target='loss')) for j in jobs]
    return results, [fork(s) for s in results]


def data_sets(root):
    """The local side: complete references plus everything that has to stay there."""
    home = root/STUDY
    archive.write(home/'protocol.json.gz', PROTOCOL)
    for seed in (*SEEDS, 99):
        archive.write(root/'openings'/f'{seed}.json.gz', dict(seed=seed))
    archive.write(root/'champions'/'ledger'/'00000000.json.gz', dict(sequence=0))
    for split in ('train', 'dev', 'calibration', 'test'):
        parent = home/'reference'/split
        results, audits = games_of(split)
        archive.write(parent/'results.json.gz', results)
        archive.write(parent/'counts.json.gz', dict(split=split))
        for name in ('summary', 'recording', 'evidence'):
            archive.write(parent/'games'/GAME/f'{name}.json.gz', dict(raw=name))
        for task in ('value',) if split == 'calibration' else handoff.HEADS:
            folder = parent/'datasets'/task
            keys = [archive.write(folder/f'{digest(s)}.json.gz', s) for s in (dict(task=task, split=split, part=i)
                                                                             for i in range(len(results)))]
            archive.write(folder/'index.json.gz', q_index(PROTOCOL, split, results, audits, keys)
                          if task == 'q' else dict(
                task=task, split=split, reference=PROTOCOL['reference'], engine=PROTOCOL['engine'],
                salt=PLAN['salt'], results=digest(results), chunks=[dict(key=k, audits=[]) for k in keys]))
            stray = dict(unlisted=task)
            archive.write(folder/f'{digest(stray)}.json.gz', stray)
    return home


def fit(home, task, *, held=False, mark=0.):
    """What a finished or held head leaves behind."""
    folder = home/'heads'/task
    if held:
        archive.write(folder/'support.json.gz', dict(task=task, hold='no labeled rows in dev'))
        return
    index = {s: archive.read(home/'reference'/s/'datasets'/task/'index.json.gz') for s in handoff._splits(task)}
    settings = {k: v for k, v in LEARNER.items() if k != 'tasks'} | LEARNER['tasks'][task]
    model = dict(temperature=1., phases=[task], tensors={
        f'{p}.bias': [mark if p == part else 0.] for p, part in
        (('actor', 'actor' if task == 'clone' else ''), ('reference', 'reference' if task == 'value' else ''),
         ('intervention', 'intervention' if task == 'q' else ''))})
    for epoch in (1, 2):
        state = dict(plan=dict(phase=task, data=digest(index['train']), torch=TORCH, settings=dict(settings, norm=1.)),
                     epoch=epoch, finished=epoch == 2, model=dict(model))
        archive.write(folder/f'epoch-{epoch:06}.json.gz', state)
    archive.write(folder/'final.json.gz', state)
    if task == 'value':
        archive.write(folder/'baselines.json.gz', dict(train=digest(index['train'])))
        archive.write(folder/'calibration.json.gz', dict(original=digest(model), temperature=2.,
                                                         set=digest(index['calibration'])))
        model = dict(model, temperature=2.)
    key = archive.write(folder/'model.json.gz', model)
    report = dict(model=key, dataset=digest(index['dev']))
    archive.write(folder/'assessment.json.gz', report)
    if task == 'clone':
        archive.write(folder/'gate.json.gz', dict(model=key, assessment=digest(report), hold=[]))


def merge(home):
    parts = dict(actor='clone', reference='value', intervention='q')
    model = dict(tensors={f'{p}.bias': archive.read(home/'heads'/t/'model.json.gz')['tensors'][f'{p}.bias']
                          for p, t in parts.items()})
    archive.write(home/'heads'/'assessment.json.gz', dict(split='dev', model=archive.write(
        home/'imitation.json.gz', model)))


class HandoffTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp/'local'/'rl-loop'
        self.home = data_sets(self.root)
        self.remote = self.tmp/'colab'/'rl-loop'
        self.back = self.tmp/'out.tar'

    def send(self, heads=handoff.HEADS):
        bundle = self.tmp/'in.tar'
        report = handoff.export(self.home, bundle, kind='heads-in', heads=heads, versions=VERSIONS)
        transfer.restore(bundle, self.remote, records=True, expected=report['manifest_sha256'])
        return report

    def finish(self, heads=handoff.HEADS, *, held=(), mark=1.):
        """Fit remotely and export. Returns the manifest digest."""
        home = self.remote/STUDY
        for task in heads:
            fit(home, task, held=task in held, mark=mark)
        if len(heads) == 3 and not held:
            merge(home)
        return handoff.export(home, self.back, kind='heads-out', heads=heads, versions=VERSIONS)['manifest_sha256']

    def refused(self, message, call, *args, **kwargs):
        before = tree(self.tmp)
        # FileNotFoundError comes from a localized OS message on Windows.
        refusal = (self.assertRaises(message) if isinstance(message, type) else
                   self.assertRaisesRegex((ValueError, OSError), message))
        with refusal:
            call(*args, **kwargs)
        self.assertEqual(tree(self.tmp), before)
        self.assertEqual([p for p in self.tmp.rglob('.handoff-*')], [])

    def test_inputs_hold_exactly_the_listed_data(self):
        report = self.send(['q', 'clone'])
        self.assertEqual(report['versions'], dict(VERSIONS, kind='heads-in', heads='clone,q'))
        files = tree(self.remote)
        expected = {f'{STUDY}/protocol.json.gz', *(f'openings/{s}.json.gz' for s in SEEDS)}
        for split in ('train', 'dev'):
            expected.add(f'{STUDY}/reference/{split}/results.json.gz')
            for task in ('clone', 'q'):
                folder = f'{STUDY}/reference/{split}/datasets/{task}'
                expected |= {f'{folder}/index.json.gz', *(f'{folder}/{digest(dict(task=task, split=split, part=i))}'
                                                         '.json.gz' for i in range(2*len(OPENINGS[split])))}
        self.assertEqual(set(files), expected)
        local = tree(self.root)
        self.assertEqual(files, {k: local[k] for k in files})

    def test_only_value_takes_calibration(self):
        self.send(['value'])
        self.assertEqual({p.name for p in (self.remote/STUDY/'reference').iterdir()}, {'train', 'dev', 'calibration'})
        self.assertEqual({p.name for p in (self.remote/STUDY/'reference').rglob('datasets/*')}, {'value'})

    def test_round_trip_adds_heads_and_changes_nothing_else(self):
        self.send()
        key = self.finish()
        before = tree(self.root)
        report = handoff.import_heads(self.back, self.home, expected=key, versions=VERSIONS)
        after = tree(self.root)
        self.assertEqual({k: after[k] for k in before}, before)
        new = {k.removeprefix(STUDY+'/') for k in set(after)-set(before)}
        self.assertEqual((new, report['reused']), (set(report['added']), []))
        self.assertEqual(new, {n for n in (k.removeprefix(STUDY+'/') for k in tree(self.remote))
                               if n.startswith('heads/') or n == 'imitation.json.gz'})
        self.assertEqual(report['added'].index('heads/clone/gate.json.gz'),
                         max(i for i, n in enumerate(report['added']) if 'clone' in n))
        again = handoff.import_heads(self.back, self.home, expected=key)
        self.assertEqual((again['added'], again['reused'], tree(self.root)), ([], report['added'], after))
        self.assertTrue(all((self.home/n).stat().st_nlink == 1 for n in new))

    def test_heads_can_return_separately_and_held(self):
        self.send()
        key = self.finish(['clone', 'q'], held=['q'])
        report = handoff.import_heads(self.back, self.home, expected=key)
        self.assertIn('heads/q/support.json.gz', report['added'])
        self.assertFalse((self.home/'imitation.json.gz').exists())
        self.back = self.tmp/'value.tar'
        handoff.import_heads(self.back, self.home, expected=self.finish(['value']))
        self.assertTrue((self.home/'heads'/'value'/'model.json.gz').exists())

    def test_staging_links_instead_of_copying(self):
        original, seen = transfer.pack, []

        def pack(root, *args, **kwargs):
            seen.extend(p.stat().st_nlink for p in root.rglob('*.json.gz'))
            return original(root, *args, **kwargs)

        with patch.object(transfer, 'pack', pack):
            self.send()
        self.assertEqual(set(seen), {2})
        with patch('os.link', side_effect=OSError(95, 'Operation not supported')):
            self.refused('not supported', handoff.export, self.home, self.back, kind='heads-in',
                         heads=['clone'], versions=VERSIONS)

    def test_damaged_or_linked_inputs_are_not_exported(self):
        folder = self.home/'reference'/'train'/'datasets'/'clone'
        index = archive.read(folder/'index.json.gz')
        shard = folder/f'{index["chunks"][0]["key"]}.json.gz'
        outside = self.tmp/'outside.json.gz'
        archive.write(outside, dict(private=True))

        def export():
            handoff.export(self.home, self.back, kind='heads-in', heads=['clone'], versions=VERSIONS)

        def link():
            shard.unlink()
            shard.symlink_to(outside)

        results = self.home/'reference'/'dev'/'results.json.gz'
        for message, path, change in (
                ('unreadable', shard, lambda: shard.write_bytes(shard.read_bytes()[:40])),
                (FileNotFoundError, shard, shard.unlink), ('ordinary', shard, link),
                ('unreadable', shard, lambda: replace(shard, dict(other=1))),
                ('digest', results, lambda: replace(results, [])),
                ('another study', folder/'index.json.gz',
                 lambda: replace(folder/'index.json.gz', dict(index, engine=digest('new')))),
                ('shard name', folder/'index.json.gz',
                 lambda: replace(folder/'index.json.gz', dict(index, chunks=[dict(key='../../x')]))),
                (FileNotFoundError, self.root/'openings'/f'{SEEDS[0]}.json.gz',
                 (self.root/'openings'/f'{SEEDS[0]}.json.gz').unlink)):
            with self.subTest(message=message, path=path.name):
                saved = path.read_bytes()
                try:
                    change()
                    self.refused(message, export)
                finally:
                    path.unlink(missing_ok=True)
                    path.write_bytes(saved)
        self.refused('outside the archive', handoff.export, self.home, self.root/'x.tar', kind='heads-in',
                     heads=['clone'], versions=VERSIONS)
        for heads in ([], ['clone', 'clone'], ['ppo']):
            self.refused('invalid heads', handoff.export, self.home, self.back, kind='heads-in', heads=heads,
                         versions=VERSIONS)
        export()

    def test_a_q_head_travels_only_with_comparable_support(self):
        """Both machines apply the admission of the fit to the data the head names."""
        path, games_path, original = self.train_q()
        results = archive.read(games_path)

        def recorded(edit):
            """The same games, had every one of them recorded this kind of intervention."""
            index = deepcopy(original)
            played = deepcopy(results)
            for chunk, game in zip(index['chunks'], played, strict=True):
                a, = chunk['audits']
                edit(a)
                game['probes'] = [probe(a)]
                counts = comparison.counts([a])
                chunk['stats'].update(samples=2 if 'comparison' not in a else 0, **counts)
                chunk['groups'] = int('comparison' not in a)
            return dict(index, results=digest(played)), played

        def repeated(a):
            a['attempts'] = [dict(t, final=a['attempts'][0]['final'], target='win') for t in a['attempts']]
            a.update(bounds={k: [1., 1.] for k in a['bounds']}, comparison=comparison.compare(a['attempts']))

        def legacy(a):
            a['attempts'] = [{k: v for k, v in t.items() if k != 'execution'} for t in a['attempts']]
            del a['comparison']
        for reason, edit in (('no-labeled-rows/train', repeated), ('unverified-comparison/train', legacy)):
            with self.subTest(reason):
                index, played = recorded(edit)
                replace(path, index)
                replace(games_path, played)
                fit(self.home, 'q')
                self.refused(reason, handoff.export, self.home, self.back, kind='heads-out', heads=['q'],
                             versions=VERSIONS)
            shutil.rmtree(self.home/'heads')
        replace(path, original)
        replace(games_path, results)
        fit(self.home, 'q')
        handoff.export(self.home, self.back, kind='heads-out', heads=['q'], versions=VERSIONS)

    def train_q(self):
        root = self.home/'reference'/'train'
        path = root/'datasets'/'q'/'index.json.gz'
        return path, root/'results.json.gz', archive.read(path)

    def test_a_q_index_that_hides_recorded_games_never_travels(self):
        """The results stay as recorded. Only the index lies, and it is sealed like a real one."""
        path, games_path, original = self.train_q()
        first, *rest = original['chunks']
        source = {k: first[k] for k in ('family', 'match', 'seed', 'split', 'source')}
        flipped = deepcopy(first)
        flipped['audits'][0]['attempts'][0]['target'] = 'draw'
        flipped['audits'][0]['bounds']['0'] = [.5, .5]
        flipped['audits'][0]['comparison'] = comparison.compare(flipped['audits'][0]['attempts'])
        cases = {
            'branched game listed as untriggered': dict(original, chunks=rest, untriggered=[source]),
            'incomplete index': dict(original, chunks=rest),
            'index disagrees with its games': dict(original, chunks=[dict(first, audits=[], groups=0), *rest]),
            'attempts differ from their recorded probe': dict(original, chunks=[flipped, *rest])}
        good = self.tmp/'good.tar'
        fit(self.home, 'q', mark=1.)
        key = handoff.export(self.home, good, kind='heads-out', heads=['q'], versions=VERSIONS)['manifest_sha256']
        shutil.rmtree(self.home/'heads')
        for message, index in cases.items():
            with self.subTest(message):
                replace(path, index)
                self.refused(message, handoff.export, self.home, self.back, kind='heads-in', heads=['q'],
                             versions=VERSIONS)
                fit(self.home, 'q')
                self.refused(message, handoff.export, self.home, self.back, kind='heads-out', heads=['q'],
                             versions=VERSIONS)
                shutil.rmtree(self.home/'heads')
                # The other heads do not read this index.
                handoff.export(self.home, self.tmp/f'{len(message)}.tar', kind='heads-in', heads=['clone', 'value'],
                               versions=VERSIONS)
        # A head whose bundle was fine is not imported beside a changed index, nor without the games.
        self.refused('head from other data', handoff.import_heads, good, self.home, expected=key)
        replace(path, original)
        saved = games_path.read_bytes()
        games_path.unlink()
        self.refused(FileNotFoundError, handoff.import_heads, good, self.home, expected=key)
        games_path.write_bytes(saved)
        self.assertTrue(handoff.import_heads(good, self.home, expected=key)['added'])

    def test_q_results_of_another_engine_or_salt_never_travel(self):
        """One summary changes who it was. Results, index and head are sealed again around it."""
        path, games_path, original = self.train_q()
        first, *rest = archive.read(games_path)
        for name, summary in dict(engine=dict(first, engine=digest('another engine')),
                                  salt=dict(first, job=dict(first['job'], salt='another study'))).items():
            with self.subTest(name):
                results = [summary, *rest]
                replace(games_path, results)
                replace(path, dict(original, results=digest(results)))
                fit(self.home, 'q')
                for kind in handoff.KINDS:
                    self.refused('mismatched game', handoff.export, self.home, self.back, kind=kind, heads=['q'],
                                 versions=VERSIONS)
                shutil.rmtree(self.home/'heads')

    def test_import_checks_the_local_q_data_behind_a_matching_head(self):
        """Both machines hold the same misfiled index, so every digest agrees."""
        path, _, original = self.train_q()
        first, *rest = original['chunks']
        replace(path, dict(original, chunks=rest, untriggered=[
            {k: first[k] for k in ('family', 'match', 'seed', 'split', 'source')}]))
        fit(self.home, 'q')
        with patch.object(handoff, '_q_index', lambda *a: (dict(chunks=[], split='train', salt=''), [])):
            key = handoff.export(self.home, self.back, kind='heads-out', heads=['q'],
                                 versions=VERSIONS)['manifest_sha256']
        shutil.rmtree(self.home/'heads')
        self.refused('listed as untriggered', handoff.import_heads, self.back, self.home, expected=key)

    def test_unfinished_or_inconsistent_heads_are_not_exported(self):
        self.send()
        home = self.remote/STUDY
        for task in handoff.HEADS:
            fit(home, task)

        def export(heads=handoff.HEADS, versions=VERSIONS):
            handoff.export(home, self.back, kind='heads-out', heads=heads, versions=versions)

        self.refused('imitation', export)
        merge(home)
        self.refused('fitted with torch', export, versions=dict(VERSIONS, torch='2.9.0'))
        value, clone = home/'heads'/'value', home/'heads'/'clone'
        final = archive.read(value/'final.json.gz')
        edits = [(value/'epoch-000001.json.gz', None, 'missing or unexpected'),
                 (value/'final.json.gz', None, 'unfinished head'),
                 (value/'final.json.gz', dict(final, finished=False), 'other data or settings'),
                 (value/'final.json.gz', dict(final, plan=dict(final['plan'], data=digest(0))), 'other data or settings'),
                 (value/'final.json.gz', dict(final, plan=dict(final['plan'], settings={})), 'other data or settings'),
                 (value/'final.json.gz', dict(final, note=1), 'digest'),
                 (value/'calibration.json.gz', dict(original=0, set=0, temperature=1.), 'calibration'),
                 (value/'model.json.gz', final['model'], 'does not belong'),
                 (clone/'gate.json.gz', dict(model=0, assessment=0), 'another clone'),
                 (home/'imitation.json.gz', dict(tensors={'actor.bias': [9.]}), 'other heads')]
        for path, value_, message in edits:
            with self.subTest(path=path.name, message=message):
                saved = path.read_bytes()
                path.unlink()
                if value_ is not None:
                    archive.write(path, value_)
                self.refused(message, export)
                path.unlink(missing_ok=True)
                path.write_bytes(saved)
        (clone/'.partial-x').write_bytes(b'')
        self.refused('unexpected', export)
        (clone/'.partial-x').unlink()
        export()

    def test_import_refuses_wrong_bundles_without_a_change(self):
        report = self.send()
        key = self.finish()

        def load(bundle=self.back, expected=key, home=self.home, **versions):
            handoff.import_heads(bundle, home, expected=expected, versions=versions)

        self.refused('digest', load, expected='0'*64)
        self.refused('manifest digest', load, expected=None)
        self.refused('versions', load, bot='c'*40)
        self.refused('versions', load, bundle=self.tmp/'in.tar', expected=report['manifest_sha256'])
        raw = self.back.read_bytes()
        self.back.write_bytes(raw[:-600]+b'x'+raw[-599:])
        self.refused('damaged', load)
        self.back.write_bytes(raw)
        other = dict(PROTOCOL, salt='other')
        foreign = self.root/f'tiny-{digest(other)[:16]}'
        archive.write(foreign/'protocol.json.gz', other)
        self.refused('another study', load, home=foreign)
        index = self.home/'reference'/'train'/'datasets'/'clone'/'index.json.gz'
        saved = index.read_bytes()
        replace(index, dict(archive.read(index), chunks=[]))
        self.refused('other data', load)
        index.write_bytes(saved)
        opening = self.root/'openings'/f'{SEEDS[0]}.json.gz'
        saved = opening.read_bytes()
        replace(opening, dict(seed=SEEDS[0], test_owner='another'))
        self.refused('digest', load)
        opening.write_bytes(saved)
        load()

    def test_import_refuses_undeclared_files(self):
        self.send()
        self.finish(['clone'])
        extra = [f'{STUDY}/heads/value/final.json.gz', f'{STUDY}/reference/train/results.json.gz',
                 f'{STUDY}/validation/held.json.gz', 'openings/99.json.gz', 'champions/ledger/00000000.json.gz']
        for name in extra:
            with self.subTest(name):
                stage = self.tmp/'forged'/'rl-loop'
                shutil.rmtree(stage.parent, ignore_errors=True)
                transfer.restore(self.back, stage)
                archive.write(stage/name, dict(extra=True))
                bundle = self.tmp/f'{extra.index(name)}.tar'
                key = transfer.pack(stage, STUDY, bundle, dict(VERSIONS, kind='heads-out', heads='clone')
                                    )['manifest_sha256']
                self.refused('outside the declared', handoff.import_heads, bundle, self.home, expected=key)

    def test_existing_content_is_never_replaced(self):
        self.send()
        key = self.finish()

        def load():
            handoff.import_heads(self.back, self.home, expected=key)

        fit(self.home, 'q', mark=5.)
        self.refused('digest', load)
        shutil.rmtree(self.home/'heads')
        archive.write(self.home/'heads'/'clone'/'epoch-000003.json.gz', dict(epoch=3))
        self.refused('other files', load)
        shutil.rmtree(self.home/'heads')
        (self.home/'imitation.json.gz').write_bytes(b'damaged')
        self.refused('gzip', load)
        (self.home/'imitation.json.gz').unlink()
        elsewhere = self.tmp/'elsewhere'
        elsewhere.mkdir()
        (self.home/'heads').symlink_to(elsewhere)
        self.refused('ordinary', load)
        self.assertEqual(list(elsewhere.iterdir()), [])
        (self.home/'heads').unlink()
        load()

    def test_race_and_interruption(self):
        self.send()
        key = self.finish()
        link, target = os.link, self.home/'heads'/'q'/'final.json.gz'

        def late(source, path):
            if Path(path) == target:
                archive_link(source, path)
            link(source, path)

        def archive_link(source, path):
            Path(path).write_bytes(content)

        content = b'another writer'
        with patch('os.link', late), self.assertRaises(OSError):
            handoff.import_heads(self.back, self.home, expected=key)
        self.assertEqual(target.read_bytes(), content)
        self.assertFalse((self.home/'imitation.json.gz').exists())
        target.unlink()
        report = handoff.import_heads(self.back, self.home, expected=key)
        self.assertTrue(report['reused'] and report['added'][0] == 'heads/q/final.json.gz')
        self.assertEqual(tree(self.home/'heads'), tree(self.remote/STUDY/'heads'))

    def test_command_line(self):
        def run(*args):
            out = io.StringIO()
            with redirect_stdout(out):
                handoff.main([str(a) for a in args])
            return json.loads(out.getvalue())

        flags = [v for k in VERSIONS for v in ('--'+k, VERSIONS[k])]
        report = run('export', self.home, self.tmp/'in.tar', '--kind', 'heads-in', '--heads', *handoff.HEADS, *flags)
        transfer.restore(self.tmp/'in.tar', self.remote, expected=report['manifest_sha256'])
        for task in handoff.HEADS:
            fit(self.remote/STUDY, task)
        merge(self.remote/STUDY)
        report = run('export', self.remote/STUDY, self.back, '--kind', 'heads-out', '--heads', *handoff.HEADS, *flags)
        pin = ('--manifest-sha256', report['manifest_sha256'])
        self.assertTrue(run('import', self.back, self.home, *pin, *flags)['added'])
        with self.assertRaisesRegex(SystemExit, 'import refused'):
            run('import', self.back, self.home, '--manifest-sha256', '0'*64)


@SIM
class ArchiveTest(unittest.TestCase):
    def test_experiment_reads_its_data_without_the_games(self):
        """The frozen loader accepts the subset. Uses the three-second protocol fixture."""
        from test_loop_study import FixturesOnly, fixture_plan
        from training.loop import data, study
        with tempfile.TemporaryDirectory() as folder:
            tmp, plan = Path(folder), study.Study(fixture_plan())
            local = FixturesOnly(plan, tmp/'local'/'rl-loop')
            local.reference()
            handoff.export(local.home, tmp/'in.tar', kind='heads-in', heads=handoff.HEADS, versions=VERSIONS)
            transfer.restore(tmp/'in.tar', tmp/'colab'/'rl-loop')
            remote = FixturesOnly(plan, tmp/'colab'/'rl-loop')
            before = tree(remote.base)
            remote.freeze()
            self.assertEqual(tree(remote.base), before)
            self.assertFalse(any('games' in name or 'evidence' in name for name in before))
            for task in handoff.HEADS:
                for split in handoff._splits(task):
                    ds, original = (ex._dataset(split, task) for ex in (remote, local))
                    self.assertEqual(ds.index, original.index)
                    if ds.index['chunks']:
                        self.assertEqual(data.validate(ds), data.validate(original))


if __name__ == '__main__':
    unittest.main()
