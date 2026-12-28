"""Linux lock, atomic publication and CLI restart with a scripted learner, no actual fit."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from rolling.store import Store
from tests import test_continuity as toy, value_adapt_cpu
from tests.test_rolling import Double, tiny
from training import loop
from training.loop import archive, data
from training.loop.protocol import digest, unseal
from training.open_parallel import guard
from value_adapt import __main__ as cli, archive as portable, run
from continuity import learning


class Recovery(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.dest = root/'private'
        self.dest.mkdir()
        specs = [k for role in ('history', 'target', 'evaluate', 'calibrate')
                 for k in ('--'+role, '8', digest(role))]
        self.opts = ['adapt', 'value', '--store', str(self.dest), '--device', 'cpu', *specs,
                     '--old', str(root/'old'/'study'), '--new', str(root/'new'/'study'),
                     '--checkpoint', str(root/'pre.json'), digest('pre')]
        self.double = model = Double()
        model.prepare = lambda *a: {'samples': 1}
        cfg = NS(epochs=3, batch=256, lr=.0004)
        train = dict(task='value', rows=[1], reference='fixture')
        initial = dict(warm=model._fresh_start(), cold=None)
        plans = {name: model.protocol(train, cfg, start) for name, start in initial.items()}
        self.binding = dict(plans=plans, counts=dict(train=model.prepare()), history=digest('old'))
        self.study = NS(binding=self.binding, key=digest(self.binding), check=lambda: None,
                        initial=initial, cfg=cfg, train=train)
        stack.enter_context(patch.object(loop, 'learner', model, create=True))
        stack.enter_context(patch.object(run, 'Study', return_value=self.study))
        stack.enter_context(patch.object(run, 'Store', tiny))
        self.score = stack.enter_context(patch.object(run, '_score', return_value={}))
        self.warm = self.dest/'warm'/'checkpoint.json.gz'

    def invoke(self, *extra, expected=0, why=None):
        with io.TextIOWrapper(io.BytesIO()) as out, redirect_stdout(out), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(self.opts+list(extra)), expected, err.getvalue())
            raw = out.buffer.getvalue()
            if why:
                self.assertIn(why, err.getvalue())
                self.assertFalse(raw)
                if expected == 75:
                    self.assertEqual(json.loads(err.getvalue())['status'], 'PAUSED')
                return
            self.assertTrue(raw.strip(), f'no sealed progress, stderr={err.getvalue()}')
            result = unseal(json.loads(raw))
            if expected == 75:
                self.assertEqual(result['status'], 'INCOMPLETE')
            return result

    def test_exit_75_requires_sealed_progress_and_preserves_guard_reason(self):
        probe = value_adapt_cpu.CPU()
        probe.store = self.dest
        args = [*self.opts, '--max-epochs', '1']
        # Use the actual Store with its production limits. A preflight refusal must
        # reach neither the approved inputs nor the learner, even with an epoch cap.
        fs = NS(f_frsize=4096, f_bavail=5_225_668_608//4096, f_files=10000, f_favail=9000)
        with (patch.object(run, 'Store', Store), patch.object(os, 'statvfs', return_value=fs),
              patch.object(guard, 'cpu_slots', return_value=1), patch.object(guard, 'memory', return_value=8 << 30)):
            parsed = cli.parser().parse_args(args)
            with self.assertRaisesRegex(AssertionError, 'preflight PAUSED low-disk.*5225668608'):
                value_adapt_cpu.preflight(parsed)
            self.invoke('--max-epochs', '1', expected=75, why='low-disk')
            with self.assertRaisesRegex(AssertionError, 'INCOMPLETE.*PAUSED.*low-disk.*5225668608'):
                probe.invoke(cli, args, 75)
            run.Study.assert_not_called()
            self.assertFalse(self.double.calls)
            self.assertFalse(list(self.dest.iterdir()))
            with patch.object(cli, 'main', return_value=75):
                with self.assertRaisesRegex(AssertionError, 'INCOMPLETE.*stderr=<empty>'):
                    probe.invoke(cli, args, 75)
            fs.f_bavail = (6 << 30)//fs.f_frsize
            value_adapt_cpu.preflight(parsed)
            first = probe.invoke(cli, args, 75)
        self.assertEqual((first['status'], first['new_updates']), ('INCOMPLETE', 1))
        self.assertEqual(archive.read(self.warm)['state']['epoch'], 1)
        self.assertEqual(len(self.double.calls), 1)

    def test_total_budget_crosses_arms_then_no_steps(self):
        first = self.invoke('--max-epochs', '3', expected=75)
        self.assertEqual(first['arms']['warm']['epoch'], 3)
        self.assertEqual(first['arms']['cold']['epoch'], 0)
        self.assertFalse((self.dest/'cold').exists())
        self.assertFalse(self.score.called)
        second = self.invoke('--max-epochs', '1', expected=75)
        self.assertEqual(second['new_updates'], 1)
        self.assertTrue(second['arms']['warm']['reused'])
        self.assertFalse(self.score.called)
        final = self.invoke()
        self.assertEqual(final['new_updates'], 2)
        self.assertTrue(final['arms']['cold']['resumed'])
        self.assertEqual(self.invoke()['new_updates'], 0)
        self.assertEqual([(initial is not None, resume['epoch'] if resume else 0)
                          for _, initial, resume in self.double.calls], [(True, 0), (False, 0), (False, 1)])

    def test_repair_only_missing_latest_receipt_even_after_arm_switch(self):
        save = Store.save
        def crash(store, path, *args, **kwargs):
            if path.name == 'epoch-2.json.gz':
                raise OSError('receipt interrupted')
            return save(store, path, *args, **kwargs)

        with patch.object(Store, 'save', crash):
            self.invoke(expected=3, why='receipt interrupted')
        self.assertEqual(archive.read(self.warm)['state']['epoch'], 2)
        second = self.invoke('--max-epochs', '2', expected=75)
        self.assertEqual(second['new_updates'], 2)
        self.assertEqual(second['arms']['warm']['previous_updates'], 2)
        self.assertEqual(second['arms']['cold']['epoch'], 1)
        self.assertEqual(self.double.calls[1][2]['epoch'], 2)
        (self.warm.parent/'epoch-1.json.gz').unlink()
        self.invoke(expected=3, why='missing epoch receipt')
        self.assertEqual(len(self.double.calls), 3)

    def test_refuse_wrong_experiment_corruption_rollback_and_orphan(self):
        self.invoke('--max-epochs', '1', expected=75)
        prior = self.warm.read_bytes()
        with patch.dict(self.binding, history=digest('different')):
            self.invoke(expected=3, why='digest mismatch')
        self.warm.write_bytes(prior[:31])
        self.invoke(expected=3, why='BLOCKED')
        self.warm.write_bytes(prior)
        self.invoke('--max-epochs', '1', expected=75)
        saved = archive.read(self.warm)
        self.warm.write_bytes(prior)
        self.invoke(expected=3, why='unexpected warm epoch files')
        self.warm.unlink()
        saved['state']['optimizer'] = [99]
        archive.write(self.warm, saved)
        self.invoke(expected=3, why='bad optimizer')
        self.warm.unlink()
        self.invoke(expected=3, why='missing warm checkpoint')
        self.assertEqual(len(self.double.calls), 2)
        self.assertFalse(self.score.called)

    def test_process_loss_after_atomic_checkpoint_in_each_arm(self):
        # A new process must find the last committed epoch without inheriting
        # its predecessor's learner, memory, receipts or directory lock.
        context = multiprocessing.get_context('fork')
        save = Store.save

        def worker(arm):
            def publish(store, path, body, **kw):
                save(store, path, body, **kw)
                if path.name == 'checkpoint.json.gz' and path.parent.name == arm and body['state']['epoch'] == 2:
                    os._exit(75)  # crash between the fsynced checkpoint and its epoch receipt
            with patch.object(Store, 'save', publish):
                cli.main(self.opts)

        for arm in ('warm', 'cold'):
            child = context.Process(target=worker, args=(arm,))
            child.start()
            child.join(20)
            if child.is_alive():
                child.terminate()
                child.join()
            self.assertEqual(child.exitcode, 75)
            root = self.dest/arm
            self.assertEqual(archive.read(root/'checkpoint.json.gz')['state']['epoch'], 2)
            self.assertFalse((root/'epoch-2.json.gz').exists())
        done = self.invoke()
        self.assertTrue(done['arms']['warm']['reused'])
        self.assertEqual(done['arms']['cold']['previous_updates'], 2)
        self.assertEqual(done['new_updates'], 1)
        self.assertEqual(len(self.double.calls), 1)
        self.assertEqual(self.invoke()['new_updates'], 0)
        self.assertEqual(len(self.double.calls), 1)

    def test_exclusive_private_scope_and_atomic_replace(self):
        self.invoke('--max-epochs', '0', expected=3, why='positive')
        with run.private(cli.parser().parse_args(self.opts)):
            self.invoke(expected=75, why='store-busy')
        self.invoke('--max-epochs', '1', expected=75)
        before = self.warm.read_bytes()
        with patch.object(os, 'replace', side_effect=OSError('atomic fault')):
            self.invoke(expected=3, why='atomic fault')
        self.assertEqual(self.warm.read_bytes(), before)
        self.assertFalse(list(self.warm.parent.glob('.pending-*')))
        self.invoke('--store', str(self.dest.parent/'old'), expected=3, why='overlaps study')
        self.invoke('--store', str(Path.cwd()), expected=3, why='unsafe private')
        (self.dest/'unrelated').write_bytes(b'x')
        self.invoke(expected=3, why='not a private')


class PortableIndex(toy.ToyArchives):
    def test_verify_indexes_without_the_source_files(self):
        inputs, indices, binding = {}, {}, dict(counts={})
        for role, name in dict(history='history_train', target='target_train',
                               evaluate='dev', calibrate='calibration').items():
            prefix = self.accepted(role)
            inputs[role] = learning._binding(prefix)
            ds = prefix.dataset('value')
            indices[role] = ds.index
            binding[name] = digest(ds.index)
            binding['counts']['history' if role == 'history' else ds['split']] = data.validate(ds)
            if role == 'evaluate':
                rows = list(ds['rows'])
        doc = dict(binding=dict(binding, inputs=inputs), indices=indices, rows=rows)
        self.old.rename(self.root/'old-offline')
        self.new.rename(self.root/'new-offline')
        portable._indices(doc)
        with patch.dict(inputs['history'], acceptance=digest('different')), self.assertRaisesRegex(
                ValueError, 'history acceptance'):
            portable._indices(doc)
        with patch.dict(inputs['target']['origin']['learner'], batch=128), self.assertRaisesRegex(
                ValueError, 'registered budget'):
            portable._indices(doc)
        with patch.dict(indices['calibrate']['chunks'][0], proofs={}), self.assertRaisesRegex(
                ValueError, 'calibrate dataset'):
            portable._indices(doc)
        for altered in (rows[::-1], rows[:-1], [dict(rows[0], weight=2.), *rows[1:]]):
            with patch.dict(doc, rows=altered), self.assertRaisesRegex(ValueError, 'archived dev'):
                portable._indices(doc)
