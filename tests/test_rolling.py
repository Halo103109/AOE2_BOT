"""Public, invented archives and a checkpoint protocol double. No simulator, torch or training."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import gzip
import io
import json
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
from training.loop import archive, data, shards
from training.loop.protocol import digest, encode, sealed, unseal
from training.open_data import gate, proofs
from training.open_parallel import guard, safeio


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
                         model=dict(self._fresh_start(), head=ds['task'], step=i), optimizer=[i],
                         curve=curve[:], finished=i == cfg.epochs, kl_stop=False)
            checkpoint(state)
        return state


def scored(model, ds, *args):
    return dict(model=digest(model), dataset=shards.dataset_id(ds), baseline=digest(args[0]) if args else None)


class Heads(Archives):
    families = 8

    def setUp(self):
        self.enterContext(patch.object(toy, 'toy_game', settled))
        super().setUp()

    def test_only_new_families_receive_the_next_updates(self):
        base = approved(self.new, train=8, dev=8)
        first = snapshot.create(self.store, self.new, base)
        part = Prefix(self.new, 'target', 16)
        for j in part.jobs[32:]:
            summary, ev, stored = settled(part.frozen, j)
            folder = self.new/part.root/'games'/summary['artifact']
            for name, obj in [('summary', summary), ('evidence', ev), ('recording', stored)]:
                archive.write(folder/(name+'.json.gz'), obj)
            proof = proofs.expected(part.frozen.body, part.order, j, summary, proofs.PARENT, ev)
            archive.write(self.new/'pilot/replayed'/(digest(j)+'.json.gz'), proof)
        second = snapshot.create(self.store, self.new, dict(base, **approved(self.new, train=16)))

        fake = Double()
        self.enterContext(patch('training.loop.learner', fake, create=True))
        self.enterContext(patch.object(fit.evaluation, 'policy_report', side_effect=scored))
        a = fit.run(self.store, digest(first), 'clone', device='cpu')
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

    def test_independent_heads_checkpoint_pause_resume_noop_and_calibration(self):
        base = approved(self.new, train=8, dev=8)
        a = snapshot.create(self.store, self.new, base)
        self.assertTrue(a['heads']['clone']['ready'])
        self.assertEqual(a['heads']['value']['reasons'], ['missing/calibration'])
        self.assertFalse(a['heads']['q']['ready'] or a['heads']['referee']['ready'])
        b = snapshot.create(self.store, self.new, dict(base, **approved(self.new, calibration=8)))
        self.assertTrue(b['heads']['value']['ready'])
        ai, bi = map(digest, (a, b))
        # Reuse only this test's reverified disk fixtures across the many learner fault injections.
        docs = {k: snapshot.verify(self.store, k) for k in (ai, bi)}
        self.enterContext(patch.object(snapshot, 'verify', side_effect=lambda store, k: docs[k]))
        fake = Double()
        self.enterContext(patch('training.loop.learner', fake, create=True))
        policy = self.enterContext(patch.object(fit.evaluation, 'policy_report', side_effect=scored))
        self.enterContext(patch.object(fit.evaluation, 'value_report', side_effect=scored))
        baseline = self.enterContext(patch.object(fit.evaluation, 'baselines',
                                                  side_effect=lambda ds: dict(train=shards.dataset_id(ds))))

        def scale(model, ds):
            return model, dict(original=digest(model), set=shards.dataset_id(ds), temperature=1.)

        calibration = self.enterContext(patch.object(fit.evaluation, 'calibrate', side_effect=scale))

        def run(key=ai, head='clone', device='cpu', **kw):
            return fit.run(self.store, key, head, device=device, **kw)

        with self.assertRaisesRegex(ValueError, 'missing/calibration'):
            run(head='value')
        pause = run(max_epochs=2)
        path = self.dest/'models/clone/008/checkpoint.json.gz'
        durable = archive.read(path)
        self.assertEqual((pause['status'], pause['new_updates']), ('INCOMPLETE', 2))
        self.assertFalse(policy.called)
        for key, device in ((bi, 'cpu'), (ai, 'cuda')):
            with self.assertRaises(ValueError):
                run(key, device=device)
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
        baseline.assert_called_once()
        self.assertEqual(calibration.call_args.args[1]['split'], 'calibration')
        self.assertTrue((self.dest/'models/value/008/checkpoint.json.gz').is_file())
        path.write_bytes(b'invalid')
        with self.assertRaises(OSError):
            run()
        self.assertEqual(len(fake.calls), 3)
