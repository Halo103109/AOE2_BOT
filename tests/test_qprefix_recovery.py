"""Fault injection on disposable rolling stores. No engine, optimizer or real examples."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qprefix import plan, recovery
from rolling.store import Store
from tests.qprefix_cases import invoke
from tests.test_qprefix import Double
from training import loop
from training.loop.protocol import digest
from training.open_parallel import guard


class Recovery(unittest.TestCase):
    def setUp(self):
        self.fake = Double()
        self.enterContext(patch.object(loop, 'learner', self.fake, create=True))
        # The command tests validate genuine toy summaries. Only the recovery
        # unit tests substitute two batches of counters to force a short tail.
        self.fake.prepare = lambda ds, cfg, *, games: dict(samples=len(ds['rows']))
        home = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.enterContext(Store(home).open(source=home.parent/'fixture-source'/'study'))
        self.root = home/'qprefix'
        self.path = self.root/'checkpoint.json.gz'
        self.train = dict(split='train', task='q', reference=digest('fixture'), rows=[{}]*257)
        self.cfg = Double.Fit(**plan.proposal()['budget']['learner'])
        self.plan = self.fake.protocol(self.train, self.cfg, None)
        self.audit = dict(snapshot=digest('snapshot'), **plan.RESEARCH)
        self.parts = {k: SimpleNamespace(summaries=[k], inputs=SimpleNamespace(check=lambda: None))
                      for k in plan.SPLITS}

    def advance(self, **kwargs):
        return recovery.run(self.store, self.audit, self.parts, self.train, self.cfg, self.plan, **kwargs)

    def replace(self, path, body):
        self.store.save(path, body, previous=self.store.stamp(path))

    def interrupt(self, epoch):
        publish = self.store.save

        def fail(path, *args, **kwargs):
            if path.name == f'epoch-{epoch}.json.gz':
                raise guard.Paused('low-disk')
            publish(path, *args, **kwargs)

        with patch.object(self.store, 'save', side_effect=fail), self.assertRaises(guard.Paused):
            self.advance()
        self.assertEqual(self.store.load(self.path)['state']['epoch'], epoch)
        self.assertFalse((self.root/f'epoch-{epoch}.json.gz').exists())

    def test_reconcile_one_unreceipted_epoch_and_do_not_repeat_updates(self):
        self.interrupt(3)
        self.assertEqual(self.fake.updates, list(range(1, 7)))
        state, ids, before = self.advance(max_epochs=1)
        self.assertEqual((state['epoch'], len(ids), before), (4, 4, 6))
        done, history, before = self.advance(checkpoint=ids[-1])
        self.assertEqual((done['finished'], history[:4], before), (True, ids, 8))
        with patch.object(self.fake, 'fit', side_effect=AssertionError('already fit')):
            self.assertEqual(self.advance(checkpoint=ids[-1]), (done, history, 16))
        self.assertEqual(self.fake.updates, list(range(1, 17)))

    def test_recover_final_receipt_before_rescoring_without_learner(self):
        self.interrupt(8)
        with patch.object(self.fake, 'fit', side_effect=AssertionError('already fit')):
            state, history, before = self.advance()
        self.assertTrue(state['finished'])
        self.assertEqual((len(history), before), (8, 16))
        self.assertEqual(digest(self.store.load(self.root/'epoch-8.json.gz')), history[-1])

    def test_invalid_orphan_optimizer_cannot_be_acknowledged(self):
        self.interrupt(2)
        payload = self.store.load(self.path)
        payload['state']['optimizer'] = [0]
        self.replace(self.path, payload)
        with self.assertRaisesRegex(ValueError, 'optimizer'):
            self.advance()
        self.assertFalse((self.root/'epoch-2.json.gz').exists())
        self.assertEqual(self.fake.updates, [1, 2, 3, 4])

    def test_orphan_requires_original_device_and_nonzero_gradients_before_receipt(self):
        self.interrupt(1)
        original = self.store.load(self.path)
        cfg = Double.Fit(**plan.proposal(device='cuda')['budget']['learner'])
        changed = self.fake.protocol(self.train, cfg, None)
        with self.assertRaisesRegex(ValueError, 'Q fit identity'):
            recovery.run(self.store, self.audit, self.parts, self.train, cfg, changed)
        state = original['state']
        for norm in (0., -1.):
            state['curve'][0]['grad_norm_max'] = norm
            self.replace(self.path, original)
            with self.assertRaisesRegex(ValueError, 'invalid Q curve'):
                self.advance()
        self.assertFalse((self.root/'epoch-1.json.gz').exists())
        self.assertEqual(self.fake.updates, [1, 2])

    def test_rollback_missing_checkpoint_or_missing_receipt_blocks(self):
        self.advance(max_epochs=2)
        earlier = self.store.load(self.path)
        _, history, _ = self.advance(max_epochs=1)
        self.replace(self.path, earlier)
        with self.assertRaisesRegex(ValueError, 'rollback'):
            self.advance()
        (self.root/'epoch-3.json.gz').rename(self.root/'.pending-third')
        with self.assertRaisesRegex(ValueError, 'not in Q history'):
            self.advance(checkpoint=history[-1])
        (self.root/'epoch-1.json.gz').rename(self.root/'.pending-first')
        with self.assertRaisesRegex(ValueError, 'missing epoch-1'):
            self.advance()
        self.path.rename(self.root/'.pending-state')
        with self.assertRaisesRegex(ValueError, 'missing Q checkpoint'):
            self.advance()
        self.assertEqual(len(self.fake.calls), 2)

    def test_resealed_historical_receipt_cannot_change_its_checkpoint(self):
        self.advance(max_epochs=3)
        path = self.root/'epoch-1.json.gz'
        self.replace(path, dict(self.store.load(path), checkpoint=digest('other')))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.advance()
        self.assertEqual(len(self.fake.calls), 1)

    def test_one_epoch_at_a_time_matches_one_uninterrupted_call(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        with Store(home).open(source=home.parent/'fixture-source'/'study') as fresh:
            complete = recovery.run(fresh, self.audit, self.parts, self.train, self.cfg, self.plan)
        self.fake.updates.clear()
        pin = None
        for i in range(1, 9):
            state, history, before = self.advance(max_epochs=1, checkpoint=pin)
            self.assertEqual((state['epoch'], before, len(history)), (i, 2*(i-1), i))
            pin = history[-1]
        self.assertEqual((state, history), complete[:2])
        self.assertEqual(self.fake.updates, list(range(1, 17)))

    def test_default_disk_reserve_pauses_before_an_audit(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        low = SimpleNamespace(f_bavail=4*1024**2, f_frsize=1024)
        with patch('rolling.store.os.statvfs', return_value=low):
            code, reason = invoke('audit', '--store', str(home), '--snapshot', self.audit['snapshot'])
        self.assertEqual((code, reason['status']), (75, 'PAUSED'))
        self.assertIn('low-disk', reason['reason'])
        self.assertFalse(list(home.iterdir()))

    def test_bad_state_even_with_valid_outer_seal_blocks_before_new_updates(self):
        self.advance()
        original = self.store.load(self.path)
        state = original['state']
        for key, value in [('epoch', 7), ('updates', 15), ('finished', False), ('kl_stop', True),
                           ('optimizer', [15]), ('counts', {}), ('curve', []), ('prior', []),
                           ('plan', dict(self.plan, torch='changed')),
                           ('model', dict(state['model'], vocab={'intervention': ['dev-only-2']}))]:
            self.replace(self.path, dict(original, state=dict(state, **{key: value})))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.advance()
        self.assertEqual(len(self.fake.calls), 1)
        self.assertEqual(self.fake.updates, list(range(1, 17)))

    def test_binding_resources_and_pin_are_not_reset_switches(self):
        for opts in [dict(max_epochs=0), dict(max_epochs=9), dict(checkpoint='bad'), dict(checkpoint='f'*64)]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.advance(**opts)
        self.assertFalse(self.fake.calls)
        self.advance(max_epochs=2)
        for obj, field in [(self.plan, 'torch'), (self.audit, 'snapshot'), (self.audit, 'code')]:
            with patch.dict(obj, {field: digest('different')}), self.assertRaisesRegex(ValueError, 'fit identity'):
                self.advance()
        with patch.object(self.parts['dev'].inputs, 'check', side_effect=ValueError('changed inputs')):
            with self.assertRaisesRegex(ValueError, 'changed inputs'):
                self.advance()
        self.assertEqual(len(self.fake.calls), 1)
        self.assertEqual(self.store.load(self.path)['state']['epoch'], 2)
