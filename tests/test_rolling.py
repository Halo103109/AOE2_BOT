"""Public, invented archives and a checkpoint protocol double. No simulator, torch or training."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import gzip
import io
import json
from math import exp
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from continuity.source import Prefix
from rolling import __main__ as cli, fit, snapshot
from rolling.store import Limits, Store
from tests import test_continuity as toy
from training.loop import archive, data, evaluation, shards
from training.loop.evaluation import policy_report, value_report
from training.loop.protocol import digest, encode, sealed, unseal
from training.open_data import gate, migration, proofs, sheet
from training.open_parallel import guard, safeio
from training.referee_data import schema


def tiny(root):
    return Store(root, limits=Limits(1, worker_gib=.001, reserve_gib=0, disk_gib=0))


def approved(home, **sizes):
    return {s: [n, digest(Prefix(home, snapshot.ROLES[s], n).review())] for s, n in sizes.items()}


def settled(f, job):
    """A toy win/loss by side. No clocks, decisions or actions are generated."""
    summary, evidence, stored = toy_game(f, job)
    own, other = ('loss', 'win') if job['reverse'] else ('win', 'loss')
    summary.update(ending='conquest', status='win', winners=[job['against'] if job['reverse'] else job['seat']])
    summary['subject']['target'], summary['opponent']['target'] = own, other
    for head in ('value', 'clone'):
        for rows, audit in stored.get(head, []):
            audit.update(target=own, ending='conquest')
            for row in rows:
                row['target'] = own
    summary['recording'] = digest(stored)
    return summary, evidence, stored


toy_game = toy.toy_game


def add_fork_proof(home, families=8, index=0):
    part = Prefix(home, 'target', families)
    job = part.jobs[index]
    _, summary, evidence, _ = part.game(job)
    proof = proofs.expected(part.frozen.body, part.order, job, summary, proofs.FORKS, evidence)
    assert proof['forks'] == 0
    archive.write(home/'pilot/replayed-forks'/(digest(job)+'.json.gz'), proof)
    return home/'pilot/replayed'/(digest(job)+'.json.gz')


def extend(home, split, stop):
    part = Prefix(home, snapshot.ROLES[split], stop)
    for j in part.jobs[32:]:
        summary, ev, stored = settled(part.frozen, j)
        folder = home/part.root/'games'/summary['artifact']
        for name, obj in [('summary', summary), ('evidence', ev), ('recording', stored)]:
            archive.write(folder/(name+'.json.gz'), obj)
        proof = proofs.expected(part.frozen.body, part.order, j, summary, proofs.PARENT, ev)
        archive.write(home/'pilot/replayed'/(digest(j)+'.json.gz'), proof)


class Archives(toy.ToyArchives):
    def setUp(self):
        super().setUp()
        self.dest = self.root/'private'
        self.dest.mkdir()
        self.store = self.enterContext(tiny(self.dest).open(source=self.new))


class CommandTests(toy.ToyArchives):
    def test_snapshot_verify_and_refuse_before_torch(self):
        root = self.root/'cli'
        root.mkdir()
        opts = ['--store', str(root), '--worker-gib', '.001', '--reserve-gib', '0', '--disk-gib', '0']

        def invoke(*args):
            with io.TextIOWrapper(io.BytesIO()) as out, redirect_stdout(out):
                self.assertEqual(cli.main([*opts, *args]), 0)
                return unseal(json.loads(out.buffer.getvalue()))

        keys = approved(self.new, train=1, dev=1)
        doc = invoke('snapshot', str(self.new), '--train', '1', keys['train'][1], '--dev', '1', keys['dev'][1])
        self.assertEqual(invoke('verify', doc['snapshot']), doc)
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main([*opts, 'fit', doc['snapshot'], 'clone', '--device', 'cpu']), 3)
            self.assertIn('too-few-openings/train', err.getvalue())
        self.assertFalse((root/'models').exists())


class SnapshotTests(Archives):
    families = 2

    def test_new_files_and_proofs_cannot_change_an_older_snapshot(self):
        journal = self.new.parent.parent/'rl-loop-parallel'/self.new.name/'events.jsonl'
        journal.parent.mkdir(parents=True)
        journal.write_bytes(b'{}\n')
        specs = approved(self.new, train=1, dev=1)
        original = {p: safeio.stamp(p.stat()) for p in self.new.parent.rglob('*')}
        one = snapshot.create(self.store, self.new, specs)
        self.assertEqual(original, {p: safeio.stamp(p.stat()) for p in self.new.parent.rglob('*')})
        self.assertEqual(digest(one), digest(snapshot.create(self.store, self.new, specs)))
        self.assertEqual(len(one['reviews']['train']['parents']), 4)
        self.assertEqual(one['coverage']['train']['data']['unresolved'], 4)
        self.assertIn('unresolved-over-limit/dev', one['heads']['value']['reasons'])
        self.assertIn('missing/calibration', one['heads']['value']['reasons'])
        self.assertFalse(any('/calibration/' in n or 'events' in n for n in one['files']))
        copied = self.dest/'inputs'
        before = {p: safeio.stamp(p.stat()) for p in copied.rglob('*') if p.is_file()}
        with journal.open('ab') as f:
            f.write(b'{"event":"published"}\n')
        part = Prefix(self.new, 'target', 1)
        j = part.jobs[0]
        _, s, e, _ = part.game(j)
        archive.write(self.new/'pilot/replayed-forks'/(digest(j)+'.json.gz'),
                      proofs.expected(part.frozen.body, part.order, j, s, proofs.FORKS, e))
        two = snapshot.create(self.store, self.new, approved(self.new, train=2, dev=1))
        self.assertNotEqual(digest(one), digest(two))
        snapshot.check_extension(one, two, 'clone')
        review = two['reviews']['train']
        row = review['parents'][0]
        for record, field in [(review, 'schedule'), (review, 'split'), (row['proofs'], proofs.PARENT),
                              (row, 'recording'), (row, 'evidence'), (row, 'summary'), (row, 'trajectory')]:
            with self.subTest(field=field), patch.dict(record, {field: digest('replacement')}):
                with self.assertRaises(ValueError):
                    snapshot.check_extension(one, two, 'clone')
        for kind in ('/replayed/', '/recording.', '/summary.', '/evidence.'):
            name = next(p for p in one['members']['train'] if kind in p)
            with self.subTest(file=kind), patch.dict(two['files'][name], sha256=digest('recompressed')):
                with self.assertRaisesRegex(ValueError, 'input bytes'):
                    snapshot.check_extension(one, two, 'clone')
        self.assertEqual(before, {p: safeio.stamp(p.stat()) for p in before})
        self.new.parent.rename(self.root/'offline')
        for doc in (one, two):
            fresh, _ = snapshot.verify(self.store, digest(doc))
            self.assertEqual(doc, fresh)
        # Recompression changes bytes while retaining the inner JSON and its seal.
        path = next(copied.rglob('summary.json.gz'))
        path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()), mtime=123))
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            snapshot.verify(self.store, digest(two))

    def test_incomplete_wrong_proof_version_acceptance_and_leakage(self):
        specs = approved(self.new, train=1, dev=1)
        for home, keys, why in [(self.old, specs, 'registration.schema'),
                                (self.new, dict(specs, train=[1, digest('unsigned')]), 'acceptance'),
                                (self.new, dict(specs, test=[1, digest('forbidden')]), 'need train')]:
            with self.assertRaisesRegex(ValueError, why):
                snapshot.create(self.store, home, keys)
        part = Prefix(self.new, 'target', 1)
        j = part.jobs[-1]
        row = part.game(j)[0]
        path = self.new/part.root/'games'/row['artifact']/'recording.json.gz'
        aside = path.with_suffix('.aside')
        path.rename(aside)
        with self.assertRaises(FileNotFoundError):
            snapshot.create(self.store, self.new, specs)
        aside.rename(path)
        proof = self.new/'pilot/replayed'/(digest(j)+'.json.gz')
        proof.rename(aside)
        with self.assertRaisesRegex(ValueError, 'missing replay'):
            snapshot.create(self.store, self.new, specs)
        other = self.new/'pilot/replayed'/(digest(part.jobs[0])+'.json.gz')
        proof.write_bytes(other.read_bytes())
        with self.assertRaisesRegex(ValueError, 'replay.parent'):
            snapshot.create(self.store, self.new, specs)
        aside.replace(proof)
        self.assertFalse((self.dest/'snapshots').exists())
        doc = snapshot.create(self.store, self.new, specs)
        _, parts = snapshot.verify(self.store, digest(doc))
        for field in ('seed', 'family', 'job', 'trajectory', 'hash', 'recording'):
            with self.subTest(field=field), patch.dict(parts['dev'].records[0], {field: row[field]}):
                with self.assertRaisesRegex(ValueError, 'leakage'):
                    snapshot.independent(parts)
        with self.assertRaisesRegex(ValueError, 'no admission'):
            gate._admitted(None, None, self.new, doc['study'], {'clone'})
        self.assertFalse(doc['formal_admission'])

    def test_resealed_manifest_and_unsafe_data_paths(self):
        doc = snapshot.create(self.store, self.new, approved(self.new, train=1, dev=1))
        doc['heads']['clone']['ready'] = True
        fake = digest(doc)
        self.store.save(self.dest/'snapshots'/(fake+'.json.gz'), doc)
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            snapshot.verify(self.store, fake)
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            with tiny(self.new/'open').open(source=self.new):
                self.fail()
        dest = self.dest/'models'
        dest.symlink_to(self.new, target_is_directory=True)
        with self.assertRaises(OSError):
            self.store.folder('models', 'clone')
        self.assertFalse((self.new/'clone').exists())


class StoreTests(unittest.TestCase):
    def test_exclusive_resource_pause_and_atomic_interruption(self):
        with TemporaryDirectory() as root:
            store = tiny(root)
            with patch.object(guard, 'cpu_slots', return_value=0), self.assertRaisesRegex(guard.Paused, 'low-cpu'):
                with store.open(source='/fixture/study'):
                    self.fail()
            self.assertFalse(safeio.children(root))
            with store.open(source='/fixture/study'):
                with self.assertRaisesRegex(guard.Paused, 'store-busy'):
                    with tiny(root).open():
                        self.fail()
                path = Path(root)/'state.gz'
                store.save(path, 1)
                stamp = store.stamp(path)
                with patch.object(os, 'replace', side_effect=OSError('simulated crash')), self.assertRaises(OSError):
                    store.save(path, 2, previous=stamp)
                self.assertEqual((store.stamp(path), store.load(path)), (stamp, 1))
                with self.assertRaises(ValueError):
                    store.save(path, 2)
                with patch.object(guard, 'memory', return_value=0), self.assertRaisesRegex(guard.Paused, 'memory'):
                    store.room(start=True)
                with patch('rolling.store.os.statvfs', return_value=NS(f_frsize=4096, f_bavail=0)), \
                        self.assertRaisesRegex(guard.Paused, 'disk'):
                    store.save(path, 3, previous=stamp)
            self.assertEqual(archive.read(path), 1)

    def test_cli_returns_pause_before_work(self):
        with TemporaryDirectory() as root, redirect_stderr(io.StringIO()) as err, \
                patch.object(guard, 'cpu_slots', return_value=0):
            self.assertEqual(cli.main(['--store', root, 'verify', digest('not opened')]), 75)
            self.assertIn('PAUSED', err.getvalue())


class Double:
    """Scripted callbacks with a counter instead of a model. No gradients or optimizer."""
    Fit = NS
    Structured = NS(restore=lambda model: model)
    torch = NS(optim=NS(AdamW=lambda *a, **kw: None))

    def __init__(self):
        self.calls = []

    @staticmethod
    def _parts(model, head):
        return []

    @staticmethod
    def _restore_optimizer(opt, params, rows, updates):
        if rows != [updates]:
            raise ValueError('bad optimizer')

    @staticmethod
    def prepare(ds, cfg, initial):
        return data.validate(ds, for_fit=True)

    @staticmethod
    def protocol(ds, cfg, initial):
        return dict(data=shards.dataset_id(ds), settings=vars(cfg), phase=ds['task'],
                    initial=digest(initial) if initial else None)

    @staticmethod
    def _fresh_start(*args):
        return dict(schema='toy', features='toy', layout={}, vocab={}, tensors={}, temperature=1.)

    @staticmethod
    def _resume_identity(*args):
        state = args[-1]
        return state['epoch'], state['updates'], state['curve']

    def fit(self, ds, cfg, *, initial, resume, checkpoint):
        self.calls.append((ds['task'], initial, resume))
        curve = resume['curve'][:] if resume else []
        if resume:
            self._restore_optimizer(None, [], resume['optimizer'], len(curve))
        counts = self.prepare(ds, cfg, initial)
        for i in range(len(curve)+1, cfg.epochs+1):
            curve.append(dict(epoch=i, updates=i, decision_kl=None, grad_norm_max=1., loss=0.))
            state = dict(plan=self.protocol(ds, cfg, initial), counts=counts, epoch=i, updates=i,
                         model=dict(self._fresh_start(), head=ds['task'], step=i, phases=[ds['task']],
                                    reference=ds['reference']), optimizer=[i],
                         curve=curve[:], finished=i == cfg.epochs, kl_stop=False)
            checkpoint(state)
        return state


class Constant:
    """Native evaluation, including the temperature grid, on constant public predictions."""
    def __init__(self, model):
        self.temperature = model['temperature']

    def value_logits(self, batch):
        return [None]*len(batch)

    def value_probabilities(self, logits, temperature):
        p = exp(-.7)
        return [[p, .5-p, p, .5-p] for _ in logits]

    def many(self, batch):
        values = self.value_probabilities(self.value_logits(batch), self.temperature)
        return [dict(v=v, pi=[.25, .75]+[0.]*(len(row['mask'])-2)) for row, v in zip(batch, values)]


def scored(model, ds, *args):
    """Keep the #206 callback interface, returning full native report metadata."""
    with patch.object(evaluation, 'Frozen', Constant):
        return value_report(model, ds, *args) if args else policy_report(model, ds)


def controls(ds):
    return dict(schema='ab.loop.baseline.v1', train=shards.dataset_id(ds), reference=ds['reference'],
                engine=ds['engine'], salt=ds['salt'], features=list(evaluation.LINEAR), l2=.01, steps=100,
                prior=[.5, 0., .5, 0.], linear=[[0.]*4 for _ in range(len(evaluation.LINEAR)+1)])


def falsify(path):
    saved = archive.read(path)
    score = saved['score']
    temp = 2. if score['calibration']['temperature'] != 2. else 1.
    score['calibration'].update(temperature=temp, after=-1.)
    score['model']['temperature'] = temp
    score['evaluation'].update(model=digest(score['model']), beats_both=True)
    path.write_bytes(gzip.compress(encode(sealed(saved))))


class ScoreFixture(unittest.TestCase):
    def setUp(self):
        store = tiny(self.enterContext(TemporaryDirectory()))
        self.store = self.enterContext(store.open(source='/fixture/study'))
        self.root = store.folder('models', 'value', '008')
        self.key = digest('public score')
        self.path = self.root/('score-'+self.key+'.json.gz')
        self.receipt = self.root/('receipt-'+self.key+'.json.gz')
        plan = sheet.load(migration.TARGET)
        plan['common']['profile'] = toy.PROFILE
        with patch.object(toy.collection, 'PUBLIC_RULES', toy.PROFILE['rules']):
            frozen, _ = toy.control(plan, schema.V4)
        self.datasets = []
        for split in ('train', 'dev', 'calibration'):
            rows = [settled(frozen, job)[2]['value'][0] for job in frozen.jobs(split)[:4]]
            self.datasets.append(data.dataset('value', episodes=rows, split=split, salt=frozen.salt,
                                              reference=frozen.body['reference'], engine=frozen.engine))
        self.state = dict(plan=dict(data=shards.dataset_id(self.datasets[0]), phase='value'), curve=[],
                          model=dict(reference=frozen.body['reference'], phases=['value'], temperature=1.),
                          finished=True)
        self.enterContext(patch.object(evaluation, 'Frozen', Constant))
        self.baseline = self.enterContext(patch.object(evaluation, 'baselines', side_effect=controls))
        self.report = self.enterContext(patch.object(evaluation, 'value_report', wraps=evaluation.value_report))
        self.check = self.enterContext(patch.object(evaluation, 'check_cached_temperature',
                                                    wraps=evaluation.check_cached_temperature))

    def score(self, key=None):
        return fit._score(self.store, self.root, key or self.key, self.state, 'value', self.datasets, lambda: None)


class Scores(ScoreFixture):
    def test_single_resealed_score_must_be_recomputed(self):
        good = self.score()
        self.assertAlmostEqual(good['calibration']['after'], .7)
        self.assertEqual(good['calibration']['temperature'], 1.)
        self.assertIs(good['evaluation']['beats_both'], False)
        falsify(self.path)
        self.assertEqual(self.score(), good)
        self.assertEqual(self.report.call_count, 2)
        self.assertEqual(self.score(), good)
        self.assertEqual(self.report.call_count, 2)
        self.check.assert_called_once_with(self.state['model'], self.datasets[2], 1.)
        self.baseline.assert_called_once()

    def test_orphan_after_interruption_and_bad_receipts(self):
        publish = self.store.save

        def interrupt(path, *args, **kw):
            if path == self.receipt:
                raise RuntimeError('interrupted after scoring')
            return publish(path, *args, **kw)

        with patch.object(self.store, 'save', side_effect=interrupt), self.assertRaisesRegex(RuntimeError, 'after'):
            self.score()
        self.assertTrue(self.path.is_file())
        self.assertFalse(self.receipt.exists())
        expected = digest(archive.read(self.path))
        good = self.score()
        self.assertEqual((good['score'], self.report.call_count), (expected, 2))
        receipt = archive.read(self.receipt)
        self.assertEqual(receipt['score'], expected)
        self.assertEqual(receipt['checkpoint'], digest(self.state))
        for field in ('snapshot', 'model', 'checkpoint', 'train', 'dev', 'calibration', 'baseline', 'score'):
            with self.subTest(field=field):
                calls = self.report.call_count
                wrong = dict(receipt, **{field: digest('other')})
                self.store.save(self.receipt, wrong, previous=self.store.stamp(self.receipt))
                self.assertEqual(self.score(), good)
                self.assertEqual(self.report.call_count, calls+1)
                self.assertEqual(archive.read(self.receipt), receipt)
        for path in (self.path, self.receipt):
            calls = self.report.call_count
            path.write_bytes(b'truncated')
            self.assertEqual(self.score(), good)
            self.assertEqual(self.report.call_count, calls+1)
        self.check.assert_not_called()
        self.assertEqual(self.score(), good)
        self.check.assert_called_once()
        self.baseline.assert_called_once()

    def test_native_rejection_reselects_but_resource_pause_does_not(self):
        good = self.score()
        self.check.side_effect = guard.Paused('timeout')
        with self.assertRaises(guard.Paused):
            self.score()
        self.report.assert_called_once()
        self.check.side_effect = ValueError('bad probabilities')
        self.assertEqual(self.score(), good)
        self.assertEqual(self.report.call_count, 2)
        self.baseline.assert_called_once()

    def test_valid_looking_reseal_and_legitimate_new_grid_selection(self):
        good = self.score()
        # These metadata and metrics pass the local range and consistency
        # checks. Only the independent receipt distinguishes the edited file.
        saved = archive.read(self.path)
        score = saved['score']
        score['calibration'].update(temperature=2., after=.695)
        score['model']['temperature'] = 2.
        score['evaluation']['model'] = digest(score['model'])
        self.store.save(self.path, saved, previous=self.store.stamp(self.path))
        self.assertEqual(self.score(), good)
        self.assertEqual(self.report.call_count, 2)

        class DifferentGrid(Constant):
            def value_probabilities(self, logits, temperature):
                if temperature == 2.:
                    return [[.5, 0., .5, 0.] for _ in logits]
                return super().value_probabilities(logits, temperature)

        self.path.rename(self.path.with_suffix('.aside'))
        with patch.object(evaluation, 'Frozen', DifferentGrid):
            selected = self.score()
            self.assertEqual(selected['calibration']['temperature'], 2.)
            self.assertLess(selected['calibration']['after'], good['calibration']['after'])
            self.assertNotEqual(selected['score'], good['score'])
            self.assertEqual(self.score(), selected)
        self.assertEqual(self.report.call_count, 3)
        self.check.assert_called_once_with(self.state['model'], self.datasets[2], 2.)
        self.baseline.assert_called_once()

    def test_invalid_fresh_score_never_gets_a_receipt(self):
        good = self.score()
        saved = archive.read(self.path)
        self.receipt.rename(self.receipt.with_suffix('.aside'))
        scale, report = (saved['score'][k] for k in ('calibration', 'evaluation'))
        for record, change in [
                (scale, dict(after=-1.)), (scale, dict(before=float('inf'))), (scale, dict(temperature=True)),
                (scale, dict(temperature=1.01)), (scale, dict(invalid_temperatures=[1.])),
                (scale, dict(boundary='upper')), (scale, dict(selected_from=[1.])), (scale, dict(families=99)),
                (scale, dict(set=digest('different'))), (scale, dict(original=digest('other model'))),
                (report['counts'], dict(samples=0)), (report['scores']['v'], dict(log_loss=-.1)),
                (report['gain']['prior_brier'], dict(delta=float('nan'))), (report, dict(beats_both=True)),
                (report, dict(model=digest('other'))), (report, dict(dataset=digest('other'))),
                (report, dict(baseline=digest('other')))]:
            with self.subTest(change=change), patch.dict(record, change), \
                    patch.object(fit.learning, '_score', return_value=saved['score']):
                with self.assertRaises(ValueError):
                    self.score()
                self.assertFalse(self.receipt.exists())
        self.assertEqual(self.score(), good)
        self.assertEqual(self.report.call_count, 2)
        self.baseline.assert_called_once()

    def test_replaced_baseline_or_unrelated_training_set_cannot_be_used(self):
        self.score()
        with patch.dict(self.state['plan'], data=digest('another dataset')), \
                self.assertRaisesRegex(ValueError, 'scoring checkpoint'):
            self.score()
        path = self.root/'baselines.json.gz'
        baseline = archive.read(path)
        for change in (dict(train=digest('other')), dict(prior=[.25]*4)):
            self.store.save(path, dict(baseline, **change), previous=self.store.stamp(path))
            with self.assertRaises(ValueError):
                self.score()
        self.baseline.assert_called_once()
        self.report.assert_called_once()


class Heads(Archives):
    families = 8

    def setUp(self):
        self.enterContext(patch.object(toy, 'toy_game', settled))
        self.enterContext(patch.object(evaluation, 'Frozen', Constant))
        super().setUp()

    def test_added_proof_and_dev_are_evaluation_only(self):
        fake = Double()
        self.enterContext(patch('training.loop.learner', fake, create=True))
        report = self.enterContext(patch.object(evaluation, 'policy_report', side_effect=scored))

        def freeze(dev=8):
            return digest(snapshot.create(self.store, self.new, approved(self.new, train=8, dev=dev)))

        def run(key):
            return fit.run(self.store, key, 'clone', device='cpu')

        first = freeze()
        result = run(first)
        parent = add_fork_proof(self.new)
        second = freeze()
        self.assertNotEqual(first, second)
        root = self.dest/'models/clone/008'
        stamps = {p: self.store.stamp(p) for p in [*root.glob('*.gz'), self.dest/'snapshots'/(first+'.json.gz')]}
        for key in (first, second):
            doc, _ = snapshot.verify(self.store, key)
            row = doc['reviews']['train']['parents'][0]
            self.assertEqual(proofs.FORKS in row['proofs'], key == second)
        added = run(second)
        self.assertEqual(added['evaluation'], result['evaluation'])
        extend(self.new, 'dev', 9)
        larger = run(freeze(dev=9))
        self.assertNotEqual(larger['evaluation']['dataset'], result['evaluation']['dataset'])
        for r in (added, larger):
            self.assertEqual((r['training_snapshot'], r['new_updates'], r['checkpoint']),
                             (first, 0, result['checkpoint']))
        # The forks-only archive verifies independently but has lost a previously required proof.
        parent.rename(parent.with_suffix('.aside'))
        missing = freeze()
        snapshot.verify(self.store, missing)
        with self.assertRaisesRegex(ValueError, 'proof'):
            run(missing)
        self.assertEqual(stamps, {p: self.store.stamp(p) for p in stamps})
        self.assertEqual((len(fake.calls), report.call_count), (1, 3))

    def test_only_new_families_receive_the_next_updates(self):
        base = approved(self.new, train=8, dev=8)
        fake = Double()
        self.enterContext(patch('training.loop.learner', fake, create=True))
        with patch.object(snapshot, 'code', return_value=snapshot.PR206_CODE):
            first = snapshot.create(self.store, self.new, base)
            a = fit.run(self.store, digest(first), 'clone', device='cpu')
        add_fork_proof(self.new)
        extend(self.new, 'train', 16)
        second = snapshot.create(self.store, self.new, dict(base, **approved(self.new, train=16)))

        self.assertNotEqual(first['code'], second['code'])
        b = fit.run(self.store, digest(second), 'clone', device='cpu')
        self.assertEqual((a['interval'], b['interval']), ([0, 8], [8, 16]))
        self.assertEqual(b['new_updates'], 6)
        for end, start in [('008', 0), ('016', 8)]:
            state = archive.read(self.dest/'models/clone'/end/'checkpoint.json.gz')
            self.assertEqual(state['state']['counts']['episodes'], 32)
            self.assertEqual(state['binding']['first'], start)
        self.assertEqual(state['binding']['previous'], a['checkpoint'])
        self.assertEqual(digest(fake.calls[1][1]), a['model'])
        self.assertIsNone(fake.calls[1][2])
        add_fork_proof(self.new, families=16, index=32)
        third = snapshot.create(self.store, self.new, dict(base, **approved(self.new, train=16)))
        c = fit.run(self.store, digest(third), 'clone', device='cpu')
        self.assertEqual((c['new_updates'], c['training_snapshot'], c['checkpoint']),
                         (0, digest(second), b['checkpoint']))
        self.assertEqual(len(fake.calls), 2)

    def test_independent_heads_checkpoint_pause_resume_noop_and_calibration(self):
        base = approved(self.new, train=8, dev=8)
        a = snapshot.create(self.store, self.new, base)
        self.assertTrue(a['heads']['clone']['ready'])
        self.assertEqual(a['heads']['value']['reasons'], ['missing/calibration'])
        self.assertFalse(a['heads']['q']['ready'] or a['heads']['referee']['ready'])
        add_fork_proof(self.new)
        b = snapshot.create(self.store, self.new, dict(base, **approved(self.new, train=8, calibration=8)))
        self.assertTrue(b['heads']['value']['ready'])
        ai, bi = map(digest, (a, b))
        # Reuse only this test's reverified disk fixtures across the many learner fault injections.
        docs = {k: snapshot.verify(self.store, k) for k in (ai, bi)}
        self.enterContext(patch.object(snapshot, 'verify', side_effect=lambda store, k: docs[k]))
        fake = Double()
        self.enterContext(patch('training.loop.learner', fake, create=True))
        policy = self.enterContext(patch.object(evaluation, 'policy_report', side_effect=scored))
        baseline = self.enterContext(patch.object(evaluation, 'baselines', side_effect=controls))
        calibration = self.enterContext(patch.object(evaluation, 'calibrate', wraps=evaluation.calibrate))

        def run(key=ai, head='clone', device='cpu', **kw):
            return fit.run(self.store, key, head, device=device, **kw)

        with self.assertRaisesRegex(ValueError, 'missing/calibration'):
            run(head='value')
        pause = run(max_epochs=2)
        path = self.dest/'models/clone/008/checkpoint.json.gz'
        durable = archive.read(path)
        self.assertEqual((pause['status'], pause['new_updates']), ('INCOMPLETE', 2))
        self.assertFalse(policy.called)
        with self.assertRaisesRegex(ValueError, 'finish the original'):
            run(bi)
        with self.assertRaisesRegex(ValueError, 'fit identity'):
            run(ai, device='cuda')
        saved = path.read_bytes()
        wrong = deepcopy(durable)
        wrong['state']['finished'] = True
        path.write_bytes(gzip.compress(encode(sealed(wrong))))
        with self.assertRaisesRegex(ValueError, 'completion'):
            run()
        path.write_bytes(saved)
        final = run()
        self.assertTrue(final['resumed'])
        self.assertEqual((final['previous_updates'], final['new_updates'], final['updates']), (2, 4, 6))
        self.assertEqual(fake.calls[-1][2], durable['state'])
        complete = path.read_bytes()
        path.write_bytes(saved)
        with self.assertRaisesRegex(ValueError, 'rollback'):
            run()
        path.write_bytes(complete)
        before = safeio.stamp(path.stat())
        self.assertEqual(run()['new_updates'], 0)
        self.assertEqual(policy.call_count, 1)
        self.assertEqual(run(bi)['new_updates'], 0)
        self.assertEqual(safeio.stamp(path.stat()), before)
        self.assertEqual(len(fake.calls), 2)
        self.assertFalse(calibration.called)
        with patch.object(fit.evaluation, 'value_report', side_effect=RuntimeError('score interrupted')), \
                self.assertRaisesRegex(RuntimeError, 'score interrupted'):
            run(bi, 'value')
        retry = run(bi, 'value')
        self.assertEqual((retry['updates'], retry['new_updates']), (8, 0))
        value = self.dest/'models/value/008'
        stamps = {p: self.store.stamp(p) for p in value.glob('*.gz') if not p.name.startswith(('score-', 'receipt-'))}
        falsify(value/('score-'+bi+'.json.gz'))
        self.assertEqual(run(bi, 'value'), retry)
        self.assertEqual(stamps, {p: self.store.stamp(p) for p in stamps})
        self.assertEqual(calibration.call_count, 3)
        baseline.assert_called_once()
        self.assertEqual(calibration.call_args.args[1]['split'], 'calibration')
        self.assertTrue((value/'checkpoint.json.gz').is_file())
        path.write_bytes(b'invalid')
        with self.assertRaises(OSError):
            run()
        self.assertEqual(len(fake.calls), 3)

    def test_value_legacy_proof_holdouts_and_new_interval(self):
        fake = Double()
        self.enterContext(patch('training.loop.learner', fake, create=True))
        baseline = self.enterContext(patch.object(evaluation, 'baselines', side_effect=controls))
        calibrate = self.enterContext(patch.object(evaluation, 'calibrate', wraps=evaluation.calibrate))
        root = self.dest/'models/value/008'
        path, receipt = root/'baselines.json.gz', root/'baselines-receipt.json.gz'
        specs = approved(self.new, train=8, dev=8, calibration=8)

        def run(**extend_specs):
            specs.update(approved(self.new, **extend_specs))
            key = digest(snapshot.create(self.store, self.new, specs))
            return fit.run(self.store, key, 'value', device='cpu')

        with patch.object(snapshot, 'code', return_value=snapshot.PR208_CODE):
            first = run()
        ref = self.store.load(path)
        self.assertEqual(first['evaluation']['baseline'], digest(ref))
        # Recreate #208's exact two-field receipt, with its original score pair.
        original, = root.glob('baseline-fit-*.json.gz')
        original.rename(self.dest/'aside')
        self.store.save(receipt, dict(train=ref['train'], baseline=digest(ref)), previous=self.store.stamp(receipt))
        stamps = {p: self.store.stamp(p) for p in root.glob('*.gz') if p not in (path, receipt)}
        add_fork_proof(self.new)
        proof = run(train=8)
        self.assertEqual(first['evaluation'], proof['evaluation'])
        self.assertEqual(self.store.load(path), ref)
        self.assertTrue(original.is_file())
        # Lose both legacy paths. The next legitimate evaluation key must
        # recover the committed copy even though it has no score of its own.
        for p in (path, receipt):
            p.rename(self.dest/p.name)
        for split in ('dev', 'calibration'):
            extend(self.new, split, 9)
        held = run(dev=9, calibration=9)
        self.assertNotEqual(held['evaluation']['dataset'], first['evaluation']['dataset'])
        self.assertNotEqual(held['calibration']['set'], first['calibration']['set'])
        self.assertEqual(len({r['snapshot'] for r in (first, proof, held)}), 3)
        for result in (proof, held):
            self.assertEqual((result['new_updates'], result['training_snapshot'], result['checkpoint']),
                             (0, first['snapshot'], first['checkpoint']))
            self.assertEqual(result['evaluation']['baseline'], digest(ref))
        self.assertEqual(self.store.load(path), ref)
        self.assertEqual((len(fake.calls), baseline.call_count, calibrate.call_count), (1, 1, 3))
        extend(self.new, 'train', 16)
        new = run(train=16)
        self.assertEqual(new['interval'], [8, 16])
        self.assertGreater(new['new_updates'], 0)
        self.assertNotEqual(new['evaluation']['baseline'], digest(ref))
        marker = self.store.load(root.parent/'016/baselines-receipt.json.gz')
        checkpoint = self.store.load(root.parent/'016/checkpoint.json.gz')
        self.assertEqual(marker['fit'], digest(checkpoint['binding']))
        self.assertEqual(marker['train'], checkpoint['state']['plan']['data'])
        self.assertEqual(checkpoint['binding']['previous'], first['checkpoint'])
        self.assertEqual((len(fake.calls), baseline.call_count, calibrate.call_count), (2, 2, 4))
        self.assertEqual(stamps, {p: self.store.stamp(p) for p in stamps})

    def test_pr206_score_requires_original_verified_snapshot_and_matching_control(self):
        fake = Double()
        self.enterContext(patch('training.loop.learner', fake, create=True))
        baseline = self.enterContext(patch.object(evaluation, 'baselines', side_effect=controls))
        with patch.object(snapshot, 'code', return_value=snapshot.PR206_CODE):
            key = digest(snapshot.create(self.store, self.new, approved(self.new, train=8, dev=8, calibration=8)))
            first = fit.run(self.store, key, 'value', device='cpu')
        root = self.dest/'models/value/008'
        original, = root.glob('baseline-fit-*.json.gz')
        for path in (original, root/'baselines-receipt.json.gz', root/('receipt-'+key+'.json.gz')):
            path.rename(self.dest/path.name)
        entity = root/'baselines.json.gz'
        ref = self.store.load(entity)
        self.store.save(entity, dict(ref, prior=[.25]*4), previous=self.store.stamp(entity))
        stamps = {p: self.store.stamp(p) for p in root.glob('*.gz')}
        with self.assertRaisesRegex(ValueError, 'baseline recovery required'):
            fit.run(self.store, key, 'value', device='cpu')
        self.assertEqual(stamps, {p: self.store.stamp(p) for p in stamps})
        self.store.save(entity, ref, previous=self.store.stamp(entity))
        migrated = fit.run(self.store, key, 'value', device='cpu')
        self.assertEqual((migrated['new_updates'], migrated['score']), (0, first['score']))
        self.assertTrue(original.is_file())
        self.assertEqual((len(fake.calls), baseline.call_count), (1, 1))


class Baselines(ScoreFixture):
    def setUp(self):
        super().setUp()
        self.entity = self.root/'baselines.json.gz'
        self.marker = self.root/'baselines-receipt.json.gz'
        self.other = digest('another snapshot')

    def original(self):
        path, = self.root.glob('baseline-fit-*.json.gz')
        return path

    def replace(self, path, body):
        self.store.save(path, body, previous=self.store.stamp(path))

    def blocked(self, key=None):
        before = {p: self.store.stamp(p) for p in self.root.iterdir()}
        calls = self.baseline.call_count, self.report.call_count
        with self.assertRaisesRegex(ValueError, 'baseline recovery required'):
            self.score(key)
        self.assertEqual((self.baseline.call_count, self.report.call_count), calls)
        self.assertEqual({p: self.store.stamp(p) for p in self.root.iterdir()}, before)

    def test_atomic_publication_boundaries(self):
        # Stop before each real directory-relative rename. All preceding writes
        # went through Store._publish, including both transitions of the receipt.
        rename = os.replace
        for stop in range(1, 7):
            with self.subTest(stop=stop):
                self.root = self.store.folder('crash', str(stop), '008')
                names = []
                calls = self.baseline.call_count

                def interrupt(src, dst, **kw):
                    names.append(dst)
                    if len(names) == stop:
                        raise OSError('power loss')
                    return rename(src, dst, **kw)

                with patch.object(os, 'replace', side_effect=interrupt), self.assertRaisesRegex(OSError, 'power'):
                    self.score()
                self.assertEqual(self.baseline.call_count-calls, int(stop > 1))
                self.assertEqual(names[0], self.marker.name)
                if stop >= 2:
                    self.assertTrue(names[1].startswith('baseline-fit-'))
                    status = self.store.load(self.root/self.marker.name)['status']
                    self.assertEqual(status, 'started' if stop <= 3 else 'fitted')
                self.assertEqual(names[2:], [self.marker.name, self.entity.name,
                                             self.path.name, self.receipt.name][:max(0, stop-2)])
                self.assertEqual((self.root/self.entity.name).exists(), stop > 4)
                if stop == 2:
                    self.blocked()
                    self.blocked(self.other)
                    continue
                recovered = self.score()
                self.assertEqual(recovered, self.score())
                self.assertEqual(recovered['evaluation']['baseline'], digest(controls(self.datasets[0])))
                self.assertEqual(self.baseline.call_count-calls, 1)

    def test_unreceipted_legacy_entity_is_never_signed(self):
        ref = controls(self.datasets[0])
        self.store.save(self.entity, ref)
        self.blocked()
        self.replace(self.entity, dict(ref, prior=[.25]*4))
        self.blocked(self.other)
        self.assertFalse(self.marker.exists())
        self.baseline.assert_not_called()

    def test_uncertain_attempt_cannot_be_completed_with_an_orphan(self):
        self.baseline.side_effect = guard.Paused('timeout')
        with self.assertRaises(guard.Paused):
            self.score()
        self.assertEqual(self.store.load(self.marker)['status'], 'started')
        self.assertFalse(self.entity.exists())
        self.baseline.side_effect = controls
        self.blocked(self.other)
        self.store.save(self.entity, controls(self.datasets[0]))
        self.blocked()
        self.baseline.assert_called_once()

    def test_bound_original_recovers_both_files_even_for_another_snapshot(self):
        first = self.score()
        paths = self.path, self.receipt, self.original()
        stamps = [self.store.stamp(p) for p in paths]
        ref = self.store.load(self.entity)
        for path in (self.entity, self.marker):
            path.rename(self.store.root/path.name)
        second = self.score(self.other)
        self.assertEqual(first['evaluation'], second['evaluation'])
        self.assertNotEqual(first['score'], second['score'])
        self.assertEqual(self.store.load(self.entity), ref)
        self.assertEqual(self.store.load(self.marker)['baseline'], digest(ref))
        self.assertEqual(self.score(), first)
        self.assertEqual(self.score(self.other), second)
        self.assertEqual([self.store.stamp(p) for p in paths], stamps)
        self.baseline.assert_called_once()
        self.assertEqual(self.report.call_count, 2)

    def test_missing_all_baselines_even_one_historical_artifact_prevents_fit(self):
        self.score()
        for path in (self.original(), self.entity, self.marker):
            path.rename(self.store.root/path.name)
        self.blocked(self.other)
        for path in (self.path, self.receipt):
            aside = self.store.root/path.name
            path.rename(aside)
            self.blocked(self.other)
            aside.rename(path)
        self.receipt.write_bytes(b'bad')
        self.path.write_bytes(b'bad')
        self.blocked(self.other)
        self.baseline.assert_called_once()

    def test_replaced_fit_or_receipt_never_repairs_itself_from_the_entity(self):
        self.score()
        original = self.original()
        record = self.store.load(original)
        marker = self.store.load(self.marker)
        self.assertEqual(marker, record['receipt'])
        self.assertEqual(marker['model'], digest(self.state['model']))
        self.assertEqual(marker['checkpoint'], digest(self.state))
        for field in ('model', 'plan', 'checkpoint', 'interval', 'train', 'protocol', 'baseline', 'status'):
            with self.subTest(field=field):
                self.replace(self.marker, dict(marker, **{field: digest('wrong')}))
                self.blocked(self.other)
        self.marker.write_bytes(b'truncated')
        self.blocked()
        self.replace(self.marker, marker)
        with patch.dict(self.state['model'], width=42):
            self.blocked(self.other)
        wrong = dict(record['result'], prior=[.25]*4)
        self.replace(original, dict(receipt=dict(marker, baseline=digest(wrong)), result=wrong))
        self.blocked()
        original.write_bytes(b'truncated')
        self.blocked()
        self.replace(original, record)
        self.marker.rename(self.store.root/self.marker.name)
        self.replace(self.entity, wrong)
        self.blocked(self.other)
        self.assertFalse(self.marker.exists())
        self.baseline.assert_called_once()

    def test_legacy_migration_needs_verified_score_for_a_missing_receipt(self):
        with patch.object(snapshot, 'code', return_value=snapshot.PR208_CODE):
            good = self.score()
        for p in (self.original(), self.marker):
            p.rename(self.store.root/p.name)
        receipt = self.store.load(self.receipt)
        for field in ('snapshot', 'checkpoint', 'model', 'code', 'head', 'train', 'calibration', 'dev',
                      'baseline', 'score'):
            with self.subTest(field=field):
                self.replace(self.receipt, dict(receipt, **{field: digest('wrong')}))
                self.blocked(self.other)
        self.replace(self.receipt, receipt)
        before = self.store.stamp(self.path), self.store.stamp(self.receipt)
        wrong = dict(self.store.load(self.entity), prior=[.25]*4)
        self.replace(self.entity, wrong)
        self.blocked(self.other)
        self.replace(self.entity, controls(self.datasets[0]))
        self.assertEqual(self.score(self.other)['evaluation'], good['evaluation'])
        self.assertEqual(before, (self.store.stamp(self.path), self.store.stamp(self.receipt)))
        self.assertEqual(self.store.load(self.marker)['status'], 'fitted')
        self.baseline.assert_called_once()

    def test_multiple_consistent_legacy_keys_and_lost_original_copy(self):
        with patch.object(snapshot, 'code', return_value=snapshot.PR208_CODE):
            first = self.score()
            second = self.score(self.other)
        self.assertNotEqual(first['score'], second['score'])
        original = self.original()
        original.rename(self.store.root/'original')
        marker = dict(train=self.state['plan']['data'], baseline=first['evaluation']['baseline'])
        self.replace(self.marker, marker)
        stamps = {p: self.store.stamp(p) for p in self.root.iterdir()}
        third = self.score(digest('third'))
        self.assertEqual(first['evaluation'], third['evaluation'])
        self.assertEqual(self.store.load(original), self.store.load(self.store.root/'original'))
        self.assertEqual(stamps, {p: self.store.stamp(p) for p in stamps})
        self.baseline.assert_called_once()

    def test_conflicting_complete_scores_cannot_be_resolved_by_current_key(self):
        first = self.score()
        # A second genuine evaluation using a different control, as after an
        # accidental refit. Only its completed score pair enters the interval.
        other = self.store.folder('second', 'value', '008')
        with patch.object(self, 'root', other), patch.object(evaluation, 'baselines',
                side_effect=lambda ds: dict(controls(ds), prior=[.25]*4)):
            second = self.score(self.other)
        self.assertNotEqual(first['evaluation']['baseline'], second['evaluation']['baseline'])
        for p in other.glob('*-'+self.other+'.json.gz'):
            p.rename(self.root/p.name)
        self.blocked()
        self.blocked(self.other)
        self.original().rename(self.store.root/'aside')
        self.replace(self.marker, dict(train=self.state['plan']['data'], baseline=first['evaluation']['baseline']))
        self.blocked(digest('third'))
