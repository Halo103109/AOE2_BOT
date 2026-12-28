"""Opt-in CPU acceptance for the coordinator. Only invented, one-decision Q forks."""
import json
from math import isfinite
from unittest.mock import patch

from tests.qprefix_cases import Archives, invoke
from training.loop.protocol import digest, sealed


class CPU(Archives):
    def test_fit(self):
        import torch
        from torch.optim.optimizer import register_optimizer_step_post_hook
        from training.loop import learner

        torch.set_num_threads(1)

        def sparse(split, slot):
            n = 8 if split == 'train' else 4
            return 'different' if slot < 8*n and slot % 8 == 0 else None

        self.populate('train', 12, cases=sparse)
        self.populate('dev', 6, cases=sparse)
        args = self.freeze(12, 6)
        code, audit = invoke('audit', *args)
        self.assertEqual((code, audit['status']), (0, 'RESEARCH_READY'))
        args.extend(['--audit', digest(audit)])
        gradients, steps, restarts = [], [], []
        original = learner.fit

        def watch(opt, args, kwargs):
            self.assertIsInstance(opt, torch.optim.AdamW)
            grads = [p.grad for group in opt.param_groups for p in group['params'] if p.grad is not None]
            self.assertEqual({g.device.type for g in grads}, {'cpu'})
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
            gradients.append(max(g.abs().max().item() for g in grads))
            counters = {v['step'].item() for v in opt.state.values()}
            self.assertEqual(counters, {len(gradients)})
            steps.append(int(counters.pop()))

        def check(ds, cfg, **kwargs):
            self.assertEqual((ds['task'], ds['split'], len(ds['rows'])), ('q', 'train', 24))
            resume = kwargs['resume']
            restarts.append(resume['updates'] if resume else 0)
            if resume:
                self.assertEqual(resume['epoch'], 2)
                self.assertEqual({v['step'] for v in resume['optimizer']}, {2})
                self.assertEqual(digest(resume['model']), paused['fit']['model'])
            state = original(ds, cfg, **kwargs)
            words = state['model']['vocab']['intervention']
            self.assertIn('train-only-2', words)
            self.assertFalse(any(w.startswith('dev-only-') for w in words))
            return state

        with register_optimizer_step_post_hook(watch), patch.object(learner, 'fit', side_effect=check) as fit:
            code, paused = invoke('fit', *args, '--max-epochs', '2')
            self.assertEqual(code, 75, paused.get('reason'))
            self.assertEqual((paused['status'], paused['updates'], len(gradients)), ('INCOMPLETE', 2, 2))
            self.assertNotIn('dev', paused)
            code, result = invoke('fit', *args, '--checkpoint', paused['checkpoint'])
            self.assertEqual(code, 0, result.get('reason'))
            self.assertEqual((result['resumed'], result['previous_updates'], result['new_updates']), (True, 2, 6))
            self.assertEqual(result['fit']['checkpoints'][:2], paused['fit']['checkpoints'])
            self.assertEqual(steps, list(range(1, 9)))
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
        print(json.dumps(dict(fixture='public-toy-q', torch=str(torch.__version__), formal_admission=False,
                              audit=digest(audit), result=digest(result), gradient_max=gradients,
                              steps=steps, starts=restarts, checkpoint=result['checkpoint'],
                              cached_updates=cached['new_updates'], verify_updates=checked['new_updates'],
                              curve=result['fit']['curve']), allow_nan=False))
