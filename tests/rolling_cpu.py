"""Opt-in Dot acceptance only. Runs real CPU gradients on invented single-decision archives."""
import json
from math import isfinite
from unittest.mock import patch

from continuity import learning
from rolling import fit, snapshot
from tests import test_continuity as toy
from tests.test_rolling import Archives, add_fork_proof, approved, falsify, settled
from training.loop import archive, evaluation
from training.loop.protocol import digest


class CPU(Archives):
    families = 8

    def setUp(self):
        self.enterContext(patch.object(toy, 'toy_game', settled))
        super().setUp()

    def test_resume(self):
        import torch
        from torch.optim.optimizer import register_optimizer_step_post_hook
        from training.loop import learner

        torch.set_num_threads(1)
        specs = approved(self.new, train=8, dev=8, calibration=8)
        key = digest(snapshot.create(self.store, self.new, specs))
        _, parts = snapshot.verify(self.store, key)
        added = None
        for head in ('clone', 'value'):
            with self.subTest(head=head):
                steps, optimizers = [], []

                def observe(opt, args, kwargs):
                    optimizers.append(type(opt).__name__)
                    if isinstance(opt, torch.optim.AdamW):
                        grads = [p.grad for g in opt.param_groups for p in g['params'] if p.grad is not None]
                        self.assertEqual({g.device.type for g in grads}, {'cpu'})
                        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
                        steps.append(max(float(g.abs().max()) for g in grads))

                path = self.dest/'models'/head/'008/checkpoint.json.gz'
                with register_optimizer_step_post_hook(observe), \
                        patch.object(evaluation, 'calibrate', wraps=evaluation.calibrate) as calibrate, \
                        patch.object(evaluation, 'value_report', wraps=evaluation.value_report) as report, \
                        patch.object(evaluation, 'check_cached_temperature',
                                     wraps=evaluation.check_cached_temperature) as check:
                    first = fit.run(self.store, key, head, device='cpu', max_epochs=2)
                    partial = archive.read(path)['state']
                    self.assertFalse(partial['finished'])
                    self.assertEqual(partial['epoch'], 2)
                    self.assertEqual(first['new_updates'], len(steps))
                    self.assertEqual(first['status'], 'INCOMPLETE')
                    resumed = fit.run(self.store, key, head, device='cpu')
                    self.assertTrue(resumed['resumed'])
                    self.assertEqual(resumed['previous_updates'], partial['updates'])
                    self.assertEqual(len(steps), partial['updates']+resumed['new_updates'])
                    self.assertGreater(resumed['new_updates'], 0)
                    stamp, total = self.store.stamp(path), len(optimizers)
                    reused = fit.run(self.store, key, head, device='cpu')
                    self.assertTrue(reused['reused'])
                    self.assertEqual(reused['new_updates'], 0)
                    self.assertEqual(len(steps), resumed['updates'])
                    self.assertEqual(reused['score'], resumed['score'])
                    self.assertTrue(all(isfinite(v) and v > 0 for v in steps))
                    if added is None:
                        add_fork_proof(self.new)
                        updated = dict(specs, **approved(self.new, train=8))
                        added = digest(snapshot.create(self.store, self.new, updated))
                        self.assertNotEqual(added, key)
                    rescored = fit.run(self.store, added, head, device='cpu')
                    self.assertEqual((rescored['training_snapshot'], rescored['new_updates']), (key, 0))
                    self.assertEqual(rescored['checkpoint'], resumed['checkpoint'])
                    self.assertNotEqual(rescored['score'], resumed['score'])
                    self.assertEqual(rescored['evaluation'], resumed['evaluation'])
                    if head == 'value':
                        falsify(path.parent/('score-'+added+'.json.gz'))
                        repaired = fit.run(self.store, added, head, device='cpu')
                        self.assertEqual(repaired, rescored)
                        self.assertEqual(fit.run(self.store, added, head, device='cpu'), repaired)
                        self.assertEqual((calibrate.call_count, report.call_count, check.call_count), (3, 3, 2))
                    else:
                        self.assertFalse(calibrate.called or report.called or check.called)
                    self.assertEqual((self.store.stamp(path), len(optimizers)), (stamp, total))

                # A separate uninterrupted control must reproduce model, AdamW, counts and curve.
                ds = learning.support(parts['train'], head)
                cfg = learning.settings(parts['train'], head, device='cpu')
                control = learner.fit(ds, cfg)
                actual = archive.read(path)['state']
                self.assertTrue(actual['model']['tensors'] == control['model']['tensors'])
                self.assertTrue(actual['optimizer'] and actual['optimizer'] == control['optimizer'])
                self.assertEqual(digest(control), digest(actual))
                if head == 'value':
                    model, scale = evaluation.calibrate(control['model'], learning.support(parts['calibration'], head))
                    self.assertEqual(scale, repaired['calibration'])
                    ref = archive.read(path.parent/'baselines.json.gz')
                    expected = evaluation.value_report(model, learning.support(parts['dev'], head), ref)
                    self.assertEqual(expected, repaired['evaluation'])
                print(json.dumps(dict(head=head, torch=str(torch.__version__), snapshot=key,
                                      with_proof=added, proof_updates=rescored['new_updates'],
                                      model=digest(actual['model']), optimizer=digest(actual['optimizer']),
                                      calibration=rescored['calibration'], evaluations=report.call_count,
                                      partial=digest(partial), completed=digest(control),
                                      resumed_updates=resumed['new_updates'], max_abs_grad=steps),
                                 allow_nan=False))
