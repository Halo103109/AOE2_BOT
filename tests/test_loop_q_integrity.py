"""An index that hides recorded games is refused wherever Q data is used. Hand-written games, no fit."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from loop_cases import ENGINE, REFERENCE, played, q_audit
import test_loop_q_coverage as cover
from training.loop import archive, comparison, data, evaluation, integrity, shards
from training.loop.branches import q_support
from training.loop.experiment import Experiment
from training.loop.protocol import digest

group, dataset = cover.group, cover.dataset
LEARNER = dict(device='cpu', epochs=1, batch=8, seed=1)
TORCH = unittest.skipUnless(find_spec('torch'), 'the fit boundary needs torch')


def over(base, results, *, salt=cover.SALT, reference=REFERENCE, engine=ENGINE, learner=LEARNER):
    """The real Experiment over archives whose scheduled games are exactly these."""
    pool = SimpleNamespace(identity=next(iter(results.values()))[0]['pool'], engine=engine)
    ex = Experiment.__new__(Experiment)
    ex.home = Path(base)
    ex.p = dict(salt=salt, settings={}, policy=dict(updates=1), learner=dict(learner, tasks=dict(q={}, value={}, clone={})))
    ex.study = SimpleNamespace(reference=reference, engine=engine, pool=lambda: pool,
                               reference_jobs=lambda split: [s['job'] for s in results[split]])
    ex.freeze = lambda: None
    return ex


def chunk(root, ds):
    a = ds['audits'][0]
    return dict({k: a[k] for k in ('family', 'match', 'seed', 'split')},
                source='sim' if a['source'] == 'sim-branch' else 'synthetic', key=archive.write(root/f'{digest(ds)}.json.gz', ds),
                groups=len({r['start'] for r in ds['rows']}), stats=data.validate(ds), audits=ds['audits'])


def experiment(base, **splits):
    """Each split is a list of games, each game a list of sibling groups. Heads are already fitted."""
    results = {}
    for split, recorded in splits.items():
        root = Path(base)/'reference'/split
        sets = [dataset(*groups, split=split) for groups in recorded]
        results[split] = [s for ds in sets for s in played(ds)]
        archive.write(root/'results.json.gz', results[split])
        archive.write(root/'datasets'/'q'/'index.json.gz', dict(
            schema=shards.SCHEMA, task='q', reference=REFERENCE, engine=ENGINE, salt=cover.SALT, split=split,
            behavior=None, chunks=[chunk(root/'datasets'/'q', ds) for ds in sets], untriggered=[],
            results=digest(results[split])))
    ex = over(base, results)
    index = {s: shards.dataset_id(ex._dataset(s, 'q')) for s in splits}
    for task in ('clone', 'value', 'q'):
        model = dict(task=task)
        archive.write(ex.home/'heads'/task/'model.json.gz', model)
        archive.write(ex.home/'heads'/task/'assessment.json.gz', dict(model=digest(model), dataset=index['dev']))
        archive.write(ex.home/'heads'/task/'final.json.gz', dict(
            finished=True, model=model, plan=dict(data=index['train'])))
    return ex


def replace(path, value):
    path.unlink()
    archive.write(path, value)


def files(root):
    return {p: p.read_bytes() for p in Path(root).rglob('*') if p.is_file()}


def source(c):
    return {k: c[k] for k in ('family', 'match', 'seed', 'split', 'source')}


# Each takes the honest index and its folder. Shards are rebuilt, so every digest is right.
def moved(index, root):
    *rest, last = index['chunks']
    return dict(index, chunks=rest, untriggered=[source(last)])


def dropped_game(index, root):
    return dict(index, chunks=index['chunks'][:-1])


def repeated_game(index, root):
    return dict(index, chunks=[*index['chunks'][:-1], index['chunks'][0]])


def listed_twice(index, root):
    return dict(index, untriggered=[source(index['chunks'][-1])])


def dropped_group(index, root):
    *rest, last = index['chunks']
    shard = archive.read(root/f'{last["key"]}.json.gz')
    kept = shard['audits'][0]
    rows = [r for r in shard['rows'] if r['start'] == kept['start']]
    for r, w in zip(rows, data._weights(rows, 'q'), strict=True):
        r['weight'] = w
    return dict(index, chunks=[*rest, chunk(root, dict(shard, audits=[kept], rows=rows))])


def other_partition(index, root):
    *rest, last = index['chunks']
    return dict(index, chunks=[*rest, dict(last, split='calibration')])


def changed_ending(index, root):
    """Another action wins now, in the shard as well as in the index."""
    first, *rest = index['chunks']
    opening = cover.SPLIT_FAMILIES[index['split']].index(first['family'])
    forged = [group(('loss', 'win'), opening=opening, start=i, split=index['split']) for i in range(2)]
    return dict(index, chunks=[chunk(root, dataset(*forged, split=index['split'])), *rest])


TAMPERED = {f.__name__: f for f in (moved, dropped_game, repeated_game, listed_twice, dropped_group,
                                    other_partition, changed_ending)}
REASONS = dict(moved='listed as untriggered', dropped_game='incomplete', repeated_game='incomplete',
               listed_twice='incomplete', dropped_group='disagrees with its games', other_partition='incomplete',
               changed_ending='attempts differ')


def other_job(**change):
    return lambda s: dict(s, job=dict(s['job'], **change))


def without(name, job=False):
    def change(s):
        body = {k: v for k, v in (s['job'] if job else s).items() if k != name}
        return dict(s, job=body) if job else body
    return change


# Each changes who one game says it was, and nothing it recorded.
FOREIGN = dict(engine=lambda s: dict(s, engine=digest('another engine')), no_engine=without('engine'),
               salt=other_job(salt='another study'), no_salt=without('salt', job=True),
               split=other_job(split='calibration'), no_split=without('split', job=True), no_job=without('job'))


def relabel(root, change):
    """One summary is changed. The results and the index digest over them are sealed again."""
    path, index = root/'results.json.gz', root/'datasets'/'q'/'index.json.gz'
    first, *rest = archive.read(path)
    results = [change(first), *rest]
    replace(path, results)
    replace(index, dict(archive.read(index), results=digest(results)))
    return results


def assessable(ex, model):
    """What the final stage needs beside Q data. The Q data stands in for the other two heads."""
    load = ex._dataset
    ex._dataset = lambda split, task: load(split, 'q')
    ex.study.config, ex.study.id = ex.p, digest('study')
    ex.study.limits = SimpleNamespace(draws=100, min_families=2)
    ex.study.population = lambda split: dict(split=split)
    ex.study.seeds = {s: [j['seed'] for j in ex.study.reference_jobs(s)] for s in ('train', 'dev', 'test')}
    ex.study.incumbent, ex.study.league_jobs = None, lambda: []
    ex.p.update(max_ece=.1, known=[])
    ex.registry = SimpleNamespace(promote=Mock(return_value='promoted'))
    ex._candidate = lambda: model
    ex._reference = lambda split: None  # the games are already recorded
    ex._qualified = lambda: dict(records=[dict(strong=True)])
    ex._published_policy_controls = lambda ds: None
    ex._value_report = Mock(return_value=dict(beats_both=False))
    archive.write(ex.home/'heads'/'value'/'baselines.json.gz', dict(train=shards.dataset_id(ex._dataset('train', 'value'))))
    return ex


def released(ex, model, held):
    """A finished league and gate around this assessment, so that promote reaches the registry."""
    root, review = ex.home/'validation', dict(schedule=digest([]), results=digest([]))
    archive.write(root/'league'/'results.json.gz', [])
    archive.write(root/'league'/'review.json.gz', review)
    archive.write(root/'gate.json.gz', dict(eligible=True, league=digest(review), assessment=digest(held),
                                            model=digest(model)))


def recorded(split):
    """Contrasts first, one undecided opening last. Two starts in every game."""
    openings = [('win', 'loss')]*3+[('win', 'unresolved')]
    return [[group(ends, opening=i, start=s, split=split) for s in range(2)] for i, ends in enumerate(openings)]


class ArchiveCase(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.ex = experiment(self.home, train=recorded('train'), dev=recorded('dev'))

    def index(self, split):
        return self.home/'reference'/split/'datasets'/'q'/'index.json.gz'

    def refused(self, message, call):
        before = files(self.home)
        with self.assertRaisesRegex(ValueError, message):
            call()
        self.assertEqual(files(self.home), before)

    @staticmethod
    def report(ds, **options):
        spec = dict(phases=['q'], reference=REFERENCE)
        with patch.object(evaluation, 'Frozen', cover.Scripted):
            return evaluation.q_report(spec, ds, draws=100, **options)


class IndexTests(ArchiveCase):
    def test_the_whole_archive_is_accepted(self):
        for split in ('train', 'dev'):
            ds = self.ex._dataset(split, 'q')
            self.assertEqual([data.validate(ds)[k] for k in ('comparable', 'undecided')], [6, 2])
        self.assertEqual(self.report(ds)['unresolved_starts'], 2)

    def test_every_loader_refuses_a_changed_index(self):
        for name, change in TAMPERED.items():
            for split in ('train', 'dev'):
                path = self.index(split)
                honest = path.read_bytes()
                replace(path, change(archive.read(path), path.parent))
                with self.subTest(name, split=split):
                    self.refused(REASONS[name], lambda: self.ex._dataset(split, 'q'))
                    ds = shards.open_index(path.parent)
                    self.refused(REASONS[name], lambda: integrity.admit(ds))
                    if split == 'dev' and name not in ('repeated_game', 'listed_twice', 'other_partition'):
                        data.validate(ds)  # a self-consistent archive, readable for diagnosis only
                        self.refused(REASONS[name], lambda: self.report(ds))
                path.write_bytes(honest)

    def test_missing_or_other_results_are_no_evidence(self):
        ds, path = self.ex._dataset('dev', 'q'), self.home/'reference'/'dev'/'results.json.gz'
        saved, results = path.read_bytes(), archive.read(path)
        path.unlink()
        self.refused('without its reference results', lambda: self.report(ds))
        for changed in (results[:-1], [dict(results[0], probes=[]), *results[1:]]):
            archive.write(path, changed)
            self.refused('digest', lambda: self.report(ds))
            path.unlink()
        path.write_bytes(saved)
        self.report(ds)

    def test_memory_sets_need_the_games_they_came_from(self):
        chosen = recorded('dev')
        whole = dataset(*(g for groups in chosen for g in groups))
        best = dataset(*(g for groups in chosen[:3] for g in groups))
        self.refused('without its reference results', lambda: self.report(whole))
        self.assertEqual(self.report(whole, games=played(whole))['unresolved_starts'], 2)
        self.refused('missing or repeated', lambda: self.report(best, games=played(whole)))
        self.refused('other games', lambda: self.report(whole, games=played(best)))

    def test_one_recording_cannot_serve_two_partitions(self):
        parts = []
        for split in ('train', 'dev'):
            ds = self.ex._dataset(split, 'q')
            parts.append((ds.index, archive.read(self.home/'reference'/split/'results.json.gz')))
        integrity.separate(*parts)
        alias = deepcopy(parts[1][1])
        alias[0]['hash'] = parts[0][1][0]['hash']
        with self.assertRaisesRegex(ValueError, 'different-opening-for-one-recording'):
            integrity.separate(parts[0], (parts[1][0], alias))

    def test_a_probe_without_its_attempts_proves_nothing(self):
        a = q_audit(family=cover.SPLIT_FAMILIES['dev'][0], seed=cover.SEEDS[cover.SPLIT_FAMILIES['dev'][0]],
                    split='dev', match=digest('game'))
        game, = played(dict(audits=[a], engine=ENGINE, salt=cover.SALT))
        integrity.check_audits(game, [a], 'dev', cover.SALT)
        del game['probes'][0]['attempts']
        with self.assertRaisesRegex(ValueError, 'attempts differ'):
            integrity.check_audits(game, [a], 'dev', cover.SALT)


class SourceTests(ArchiveCase):
    """A game of another engine, partition or salt is refused in an archive as it is in memory."""
    def test_archives_and_memory_refuse_the_same_games(self):
        whole = dataset(*(g for groups in recorded('dev') for g in groups))
        for name, change in FOREIGN.items():
            with self.subTest(name), TemporaryDirectory() as tmp:
                ex = experiment(tmp, train=recorded('train'), dev=recorded('dev'))
                for split in ('train', 'dev'):
                    root = Path(tmp)/'reference'/split
                    honest = data.validate(shards.open_index(root/'datasets'/'q'))
                    results = relabel(root, change)
                    ds = shards.open_index(root/'datasets'/'q')
                    self.assertEqual(data.validate(ds), honest)  # shards, probes and endings are untouched
                    before = files(tmp)
                    with self.assertRaisesRegex(ValueError, 'results of other games'):
                        integrity.admit(ds)
                    with self.assertRaises((ValueError, KeyError)):  # the frozen schedule refuses it first
                        ex._dataset(split, 'q')
                    self.assertEqual(files(tmp), before)
                self.refused('results of other games', lambda: self.report(ds))
                self.refused('results of other games', lambda: self.report(whole, games=results))
        self.report(self.ex._dataset('dev', 'q'))
        self.report(whole, games=played(whole))

    @TORCH
    def test_no_fit_or_resume_reads_them(self):
        from training.loop import learner
        self.ex.p['learner']['tasks']['q'] = dict(max_censored=.25)
        root, settings = self.home/'reference'/'train', self.ex._settings('q')
        counts = dict(data.validate(shards.open_index(root/'datasets'/'q')), source='sim-branch')
        saved = files(root)
        with patch.object(learner, 'validate_data', return_value=counts), \
                patch('torch.optim.AdamW', side_effect=AssertionError('optimizer')):
            learner.prepare(shards.open_index(root/'datasets'/'q'), settings)
            for name, change in FOREIGN.items():
                relabel(root, change)
                ds = shards.open_index(root/'datasets'/'q')
                with self.subTest(name):
                    for call in (lambda: learner.prepare(ds, settings), lambda: learner.fit(ds, settings),
                                 lambda: learner.fit(ds, settings, resume=dict(finished=True))):
                        self.refused('results of other games', call)
                for path, body in saved.items():
                    path.write_bytes(body)


class FinalChecks:
    """The last stages over one archive with all three partitions. Also run on real recordings."""
    MODEL = dict(phases=['q'], reference=REFERENCE)

    def scored(self):
        return (patch.object(evaluation, 'Frozen', cover.Scripted),
                patch.object(evaluation, 'policy_report', return_value='pi'))

    def check_accepted(self, ex, model):
        frozen, policy = self.scored()
        with frozen, policy:
            test = ex._dataset('test', 'q')
            alone = evaluation.q_report(model, test, draws=100)
            held = ex.assess()
        self.assertEqual((held['split'], held['q']), ('test', alone))
        self.assertGreater(held['q']['counts']['samples'], 0)
        self.assertEqual(ex._held(model), held)
        self.assertEqual(ex.challenge(), dict(eligible=False, reasons=['reference-calibration']))
        released(ex, model, held)
        self.assertEqual(ex.promote('test'), 'promoted')
        return held

    def check_refused(self, ex, model, message):
        """Neither a first assessment nor a stored one survives, and nothing is written or scored."""
        root, test = ex.home/'validation', ex._dataset('test', 'q')
        frozen, policy = self.scored()

        def refuses(call):
            before = files(ex.home)
            with self.assertRaisesRegex(ValueError, message):
                call()
            self.assertEqual(files(ex.home), before)
        with frozen as scorer, policy as clone:
            refuses(lambda: evaluation.q_report(model, test, draws=100))
            archive.write(root/'nomination.json.gz', dict(study=ex.study.id, model=digest(model),
                                                          opens=ex.study.seeds['test']))
            refuses(ex.assess)
            clone.assert_not_called()
            ex._value_report.assert_not_called()
        held = dict(model=digest(model), split='test', q=dict(
            dataset=shards.dataset_id(test), counts=data.validate(test)))
        archive.write(root/'held.json.gz', held)
        released(ex, model, held)
        for reuse in (lambda: ex._held(model), ex.challenge, lambda: ex.promote('test')):
            refuses(reuse)
        ex.registry.promote.assert_not_called()


class FinalTests(FinalChecks, unittest.TestCase):
    """Hand-written evidence. The real engine cannot give two openings one recording."""
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    def experiment(self, **shares):
        """Three partitions. The named ones hold one identical finished branch, same seat, stop and result."""
        games = {s: recorded(s) for s in ('train', 'dev', 'test')}
        for split in shares.get('same', ()):
            cover.shared(games[split][0][0], digest('one finished branch'))
        return assessable(experiment(self.home, **games), self.MODEL)

    @staticmethod
    def part(ex, split):
        ds = ex._dataset(split, 'q')
        return ds.index, integrity.recorded_games(ds)

    def test_three_independent_partitions_pass_every_final_stage(self):
        self.check_accepted(self.experiment(), self.MODEL)

    def test_dev_and_test_cannot_share_a_recording(self):
        ex = self.experiment(same=('dev', 'test'))
        train, dev, test = (self.part(ex, s) for s in ('train', 'dev', 'test'))
        # Every partition is sound alone, and training knows neither.
        integrity.separate(train, dev)
        integrity.separate(train, test)
        self.check_refused(ex, self.MODEL, 'different-opening-for-one-recording')

    def test_train_and_test_cannot_share_a_recording(self):
        ex = self.experiment(same=('train', 'test'))
        integrity.separate(self.part(ex, 'train'), self.part(ex, 'dev'))
        self.check_refused(ex, self.MODEL, 'different-opening-for-one-recording')

    def test_a_final_report_needs_the_other_partitions(self):
        ex = self.experiment()
        test = ex._dataset('test', 'q')
        whole = dataset(*(g for groups in recorded('test') for g in groups), split='test')
        frozen, _ = self.scored()
        with frozen:
            with self.assertRaisesRegex(ValueError, 'without its train and dev'):
                evaluation.q_report(self.MODEL, whole, draws=100, games=played(whole))
            for split in ('train', 'dev'):
                path = self.home/'reference'/split/'datasets'/'q'/'index.json.gz'
                saved = path.read_bytes()
                replace(path, moved(archive.read(path), path.parent))
                with self.assertRaisesRegex(ValueError, 'listed as untriggered'):
                    evaluation.q_report(self.MODEL, test, draws=100)
                replace(path, dict(archive.read(path), reference=digest('another study')))
                with self.assertRaisesRegex(ValueError, 'different studies'):
                    evaluation.q_report(self.MODEL, test, draws=100)
                path.unlink()
                with self.assertRaisesRegex(ValueError, 'without its train and dev'):
                    evaluation.q_report(self.MODEL, test, draws=100)
                path.write_bytes(saved)
            evaluation.q_report(self.MODEL, test, draws=100)

    @TORCH
    def test_earlier_stages_never_open_the_test_data(self):
        """The test files are unreadable and share a recording with dev. No earlier stage may notice."""
        ex = self.experiment(same=('dev', 'test'))
        ex.p['learner']['tasks']['q'] = dict(max_censored=.25)
        sealed = self.home/'reference'/'test'
        for path in files(sealed):
            path.write_bytes(b'never open')
        opened, read = [], archive.gzip.open

        def spy(path, *args, **kwargs):
            opened.append(Path(path))
            return read(path, *args, **kwargs)
        model = dict(actor=1)
        archive.write(ex._round(1)/'fit'/'final.json.gz', dict(finished=True, model=model))
        archive.write(ex._round(1)/'reward-review'/'review.json.gz', dict(hold=[], candidate=digest(model)))
        frozen, policy = self.scored()
        with frozen, policy, patch.object(archive.gzip, 'open', spy), \
                patch('training.loop.learner.combine', return_value=model):
            ex._q_support()
            self.assertEqual(Experiment._candidate(ex), model)
            evaluation.q_report(self.MODEL, ex._dataset('dev', 'q'), draws=100)
            ex._assess(self.MODEL, 'dev', self.home/'dev.json.gz')
            integrity.admit(ex._dataset('train', 'q'))
        self.assertTrue(opened)
        self.assertFalse([p for p in opened if p.is_relative_to(sealed)])


@TORCH
class GateTests(ArchiveCase):
    """The same archive in front of the fit, a reused head, the candidate and the release."""
    def setUp(self):
        super().setUp()
        self.ex.p['learner']['tasks']['q'] = dict(max_censored=.25)

    def candidate(self):
        model = dict(actor=1)
        root = self.ex._round(1)
        archive.write(root/'fit'/'final.json.gz', dict(finished=True, model=model))
        archive.write(root/'reward-review'/'review.json.gz', dict(hold=[], candidate=digest(model)))

    def test_no_gate_accepts_a_changed_index(self):
        from training.loop import learner
        self.candidate()
        self.ex._q_support()
        held = learner.InsufficientSupport('not this time')
        original = self.ex._head_data

        def merge():
            with patch.object(self.ex, '_head_data', side_effect=held), patch.object(archive, 'write') as write, \
                    patch('training.loop.experiment.write', write):
                self.ex.fit_heads(tasks=('value',))
        for split in ('train', 'dev'):
            path = self.index(split)
            honest = path.read_bytes()
            for name in ('moved', 'dropped_game', 'dropped_group', 'changed_ending'):
                replace(path, TAMPERED[name](archive.read(path), path.parent))
                with self.subTest(name, split=split):
                    for gate in (self.ex._q_support, self.ex._candidate, merge, lambda: original('q'),
                                 lambda: self.ex.fit_heads(tasks=('q',))):
                        self.refused(REASONS[name], gate)
                path.write_bytes(honest)

    def test_prepare_and_resume_ask_for_the_games(self):
        from training.loop import learner
        path = self.index('train')
        settings = self.ex._settings('q')
        honest = shards.open_index(path.parent)
        counts = dict(data.validate(honest), source='sim-branch')
        with patch.object(learner, 'validate_data', return_value=counts), \
                patch('torch.optim.AdamW', side_effect=AssertionError('optimizer')):
            learner.prepare(honest, settings)
            replace(path, moved(archive.read(path), path.parent))
            hidden = shards.open_index(path.parent)
            self.assertEqual(comparison.holds(q_support(hidden.index), 'train', min_families=2, max_censored=0), [])
            for call in (lambda: learner.prepare(hidden, settings), lambda: learner.fit(hidden, settings),
                         lambda: learner.fit(hidden, settings, resume=dict(finished=True))):
                self.refused('listed as untriggered', call)

    def test_a_reused_head_belongs_to_this_data(self):
        root = self.home/'heads'/'q'
        for name, change in (('final', dict(plan=dict(data=digest('other')))), ('final', dict(finished=False)),
                             ('assessment', dict(dataset=digest('other'))), ('model', dict(task='other'))):
            path = root/f'{name}.json.gz'
            saved = path.read_bytes()
            replace(path, dict(archive.read(path), **change))
            with self.subTest(name, change=change):
                self.refused('Q head from other data', self.ex._q_support)
            path.write_bytes(saved)
        self.ex._q_support()

    def test_release_reads_the_test_data_again(self):
        with TemporaryDirectory() as tmp:
            self.release(experiment(tmp, **{s: recorded(s) for s in ('train', 'dev', 'test')}))

    def release(self, ex):
        ds = ex._dataset('test', 'q')
        model = dict(final=True)
        counts = data.validate(ds)
        held = dict(model=digest(model), split='test', q=dict(dataset=shards.dataset_id(ds), counts=counts))
        path = ex.home/'validation'/'held.json.gz'
        with patch.object(ex, '_dataset', side_effect=ex._dataset) as load:
            archive.write(path, held)
            self.assertEqual(ex._held(model), held)
            self.assertCountEqual([c.args for c in load.call_args_list], [(s, 'q') for s in ('train', 'dev', 'test')])
            for change in (dict(dataset=digest('other')), dict(counts=dict(counts, undecided=0)), dict(counts={})):
                replace(path, dict(held, q=dict(held['q'], **change)))
                with self.assertRaisesRegex(ValueError, 'assessment of other Q data'):
                    ex._held(model)
            with self.assertRaisesRegex(ValueError, 'wrong assessment'):
                ex._held(dict(final=False))


if __name__ == '__main__':
    unittest.main()
