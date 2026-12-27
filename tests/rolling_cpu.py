"""Opt-in Dot acceptance only. Runs real CPU gradients on invented single-decision archives."""
import json
from unittest.mock import patch

from continuity import learning
from rolling import fit, snapshot
from tests import test_continuity as toy
from tests.test_rolling import Archives, approved, settled
from training.loop import archive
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
        for head in ('clone', 'value'):
            with self.subTest(head=head):
                steps = []

                def observe(opt, args, kwargs):
                    if isinstance(opt, torch.optim.AdamW):
                        grads = [p.grad for g in opt.param_groups for p in g['params'] if p.grad is not None]
                        self.assertEqual({g.device.type for g in grads}, {'cpu'})
                        steps.append(max(float(g.abs().max()) for g in grads))

                path = self.dest/'models'/head/'008/checkpoint.json.gz'
                with register_optimizer_step_post_hook(observe):
                    first = fit.run(self.store, key, head, device='cpu', max_epochs=2)
                    partial = archive.read(path)['state']
                    self.assertFalse(partial['finished'])
                    self.assertEqual(first['new_updates'], len(steps))
                    self.assertEqual(first['status'], 'INCOMPLETE')
                    resumed = fit.run(self.store, key, head, device='cpu')
                    self.assertTrue(resumed['resumed'])
                    self.assertEqual(resumed['previous_updates'], partial['updates'])
                    self.assertEqual(len(steps), partial['updates']+resumed['new_updates'])
                    self.assertGreater(resumed['new_updates'], 0)
                    reused = fit.run(self.store, key, head, device='cpu')
                    self.assertTrue(reused['reused'])
                    self.assertEqual(reused['new_updates'], 0)
                    self.assertEqual(len(steps), resumed['updates'])
                    self.assertEqual(reused['score'], resumed['score'])
                    self.assertTrue(all(v > 0 for v in steps))

                # A separate uninterrupted control must reproduce model, AdamW, counts and curve.
                ds = learning.support(parts['train'], head)
                cfg = learning.settings(parts['train'], head, device='cpu')
                control = learner.fit(ds, cfg)
                self.assertEqual(digest(control), digest(archive.read(path)['state']))
                print(json.dumps(dict(head=head, torch=str(torch.__version__), snapshot=key,
                                      partial=digest(partial), completed=digest(control),
                                      resumed_updates=resumed['new_updates'], max_abs_grad=steps),
                                 allow_nan=False))
