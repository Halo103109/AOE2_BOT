"""Opt-in native Q acceptance for the coordinator. Only public, one-decision fixtures."""
import json
from math import isfinite
from random import Random
from unittest.mock import patch

from tests.qprefix_cases import Archives, invoke, sparse
from training.loop.protocol import digest, sealed


class DeviceFit(Archives):
    def setUp(self):
        super().setUp()

        self.populate('train', 12, cases=sparse)
        self.populate('dev', 6, cases=sparse)

    def approved_args(self, device):
        args = [*self.freeze(12, 6), '--device', device]
        code, audit = invoke('audit', *args)
        self.assertEqual((code, audit['status']), (0, 'RESEARCH_READY'))
        self.assertEqual(audit['budget']['learner']['device'], device)
        return [*args, '--audit', digest(audit)]

    def exercise(self, device):
        import torch
        from torch.optim.optimizer import register_optimizer_step_post_hook
        from training.loop import learner

        torch.set_num_threads(1)
        args = self.approved_args(device)
        gradients, steps, restarts = [], [], []
        original = learner.fit
        forward = learner.Structured.forward
        probe, batches, expected = {}, [], []

        def order(rows):
            return digest([(r['start'], r['seat'], r['action']) for r in rows])

        def vector(tensors):
            return torch.cat([t.detach().reshape(-1) for t in tensors]).cpu()

        def observe(net, rows, phase=None):
            out = forward(net, rows, phase)
            self.assertEqual({out[k].device.type for k in ('q', 'q_logits')}, {device})
            if phase == 'q':
                if not batches:
                    probe.update({k: out[k].detach().cpu() for k in ('q', 'q_logits')})
                    probe['initial'] = vector(net.intervention.parameters())
                batches.append(order(rows))
            return out

        def watch(opt, args, kwargs):
            self.assertIsInstance(opt, torch.optim.AdamW)
            self.assertIs(opt.defaults['foreach'], False)
            params = [p for group in opt.param_groups for p in group['params']]
            self.assertEqual({p.device.type for p in params}, {device})
            self.assertTrue(all(p.grad is not None and p.grad.device == p.device for p in params))
            self.assertTrue(all(opt.state[p][k].device == p.device for p in params for k in ('exp_avg', 'exp_avg_sq')))
            grad = vector(p.grad for p in params)
            if not gradients:
                probe.update(gradient=grad, delta=vector(params)-probe['initial'])
                self.assertGreater(probe['delta'].norm().item(), 0)
            gradients.append(grad.abs().max().item())
            counters = {v['step'].item() for v in opt.state.values()}
            self.assertEqual(counters, {len(gradients)})
            steps.append(int(counters.pop()))

        def check(ds, cfg, **kwargs):
            self.assertEqual((ds['task'], ds['split'], len(ds['rows'])), ('q', 'train', 24))
            self.assertEqual((cfg.device, cfg.seed, cfg.batch, cfg.lr), (device, 2311, 256, .0004))
            resume = kwargs['resume']
            restarts.append(resume['updates'] if resume else 0)
            if resume:
                self.assertEqual(resume['epoch'], 2)
                self.assertEqual({v['step'] for v in resume['optimizer']}, {2})
                self.assertEqual(digest(resume['model']), paused['fit']['model'])
            else:
                # This fixture fits in a single shuffle buffer and a single minibatch.
                for epoch in range(1, cfg.epochs+1):
                    rows = list(ds['rows'])
                    Random(digest([cfg.seed, 'q', epoch])).shuffle(rows)
                    expected.append(order(rows))
            state = original(ds, cfg, **kwargs)
            words = state['model']['vocab']['intervention']
            self.assertIn('train-only-2', words)
            self.assertFalse(any(w.startswith('dev-only-') for w in words))
            return state

        with patch.object(learner.Structured, 'forward', observe), register_optimizer_step_post_hook(watch), \
                patch.object(learner, 'fit', side_effect=check) as fit:
            code, paused = invoke('fit', *args, '--max-epochs', '2')
            self.assertEqual(code, 75, paused.get('reason'))
            self.assertEqual((paused['status'], paused['updates'], len(gradients)), ('INCOMPLETE', 2, 2))
            self.assertNotIn('dev', paused)
            code, result = invoke('fit', *args, '--checkpoint', paused['checkpoint'])
            self.assertEqual(code, 0, result.get('reason'))
            self.assertEqual((result['resumed'], result['previous_updates'], result['new_updates']), (True, 2, 6))
            self.assertEqual(result['fit']['checkpoints'][:2], paused['fit']['checkpoints'])
            for body in (paused, result):
                plan = body['fit']['plan']
                self.assertEqual((plan['settings']['device'], plan['torch']), (device, str(torch.__version__)))
                self.assertTrue(all(row['grad_norm_max'] > 0 for row in body['fit']['curve']))
            self.assertEqual(steps, list(range(1, 9)))
            self.assertEqual(batches, expected)
            self.assertEqual(len(gradients), 8)
            self.assertTrue(all(isfinite(v) and v > 0 for v in gradients))
            self.assertEqual(result['fit']['updates'], len(gradients))
            self.assertEqual(result['dev']['informative_families'], 4)
            self.assertFalse(result['formal_admission'] or result['deployment'])
            with patch.object(learner, 'fit', side_effect=AssertionError('duplicate fit')):
                code, cached = invoke('fit', *args, '--checkpoint', result['checkpoint'])
                self.assertEqual(code, 0, cached.get('reason'))
                self.assertEqual((cached['reused'], cached['new_updates']), (True, 0))
                for key in ('fit', 'dev', 'scores', 'checkpoint'):
                    self.assertEqual(cached[key], result[key])
                code, checked = invoke('verify', *args, '--report', digest(result), stdin=sealed(result))
                self.assertEqual((code, checked['status']), (0, 'SCORES_VERIFIED'))
                self.assertEqual((checked['dev'], checked['new_updates']), (digest(result['dev']), 0))
            self.assertEqual((fit.call_count, restarts, len(gradients)), (2, [0, 2], 8))
        print(json.dumps(dict(fixture='public-toy-q', device=device, torch=str(torch.__version__), formal_admission=False,
                              audit=result['audit'], result=digest(result), gradient_max=gradients, batches=batches,
                              steps=steps, starts=restarts, checkpoint=result['checkpoint'],
                              cached_updates=cached['new_updates'], verify_updates=checked['new_updates'],
                              curve=result['fit']['curve']), allow_nan=False))
        return batches, probe


class CPU(DeviceFit):
    def test_fit(self):
        self.exercise('cpu')

    def test_cuda_unavailable(self):
        import torch
        from training.loop import learner

        args = self.approved_args('cuda')
        with patch.object(torch.cuda, 'is_available', return_value=False), \
                patch.object(learner, 'fit', side_effect=AssertionError('unexpected fallback')):
            code, error = invoke('fit', *args)
        self.assertEqual((code, error['status']), (3, 'BLOCKED'))
        self.assertIn('CUDA requested but unavailable', error['reason'])
        self.assertFalse((self.dest/'qprefix').exists())
