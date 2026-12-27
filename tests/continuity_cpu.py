"""Opt-in Dot acceptance on public toy archives. Only test_fit runs real PyTorch."""
from contextlib import redirect_stdout
import json
from math import isfinite

from continuity import __main__ as cli, learning
from training.loop.protocol import digest, unseal
from tests.test_continuity import ToyArchives


class CPU(ToyArchives):
    families = 8
    splits = ('train', 'dev')

    def test_inputs(self):
        old, new, dev = map(self.accepted, ('history', 'target', 'evaluate'))
        learning.aligned(old, new, dev, None)
        for prefix in (old, new, dev):
            rows = learning.support(prefix, 'clone')['rows']
            self.assertEqual(len(rows), 32)
            self.assertTrue(all(sum(r['mask']) == 2 and r['expert'] == 1 for r in rows))
            with self.assertRaisesRegex(ValueError, 'max_censored'):
                learning.support(prefix, 'value')

    def test_fit(self):
        from torch.optim.optimizer import register_optimizer_step_post_hook
        from training.loop import learner

        gradients = []

        def observe(optimizer, args, kwargs):
            params = [p for group in optimizer.param_groups for p in group['params']]
            self.assertEqual({p.device.type for p in params}, {'cpu'})
            grads = [p.grad for p in params if p.grad is not None]
            self.assertEqual({g.device.type for g in grads}, {'cpu'})
            gradients.append(max(g.abs().max().item() for g in grads))

        def invoke(command, *args):
            path = self.root/(command+'.json')
            with path.open('x') as output, redirect_stdout(output):
                self.assertEqual(cli.main([command, 'clone', '--device', 'cpu', *args]), 0)
            body = unseal(json.loads(path.read_bytes()))
            self.assertFalse(body['formal_admission'])
            self.assertEqual(body['device'], 'cpu')
            return path, body

        old, new, dev = map(self.accepted, ('history', 'target', 'evaluate'))

        def approved(prefix):
            return ['--'+prefix.role, str(self.families), digest(dict(prefix.origin, parents=prefix.records))]

        history = ['--old', str(self.old), *approved(old)]
        with register_optimizer_step_post_hook(observe):
            path, pre = invoke('pretrain', *history)
            state = pre['checkpoint']
            self.assertEqual(pre['history']['origin']['learner']['device'], 'cuda')
            self.assertEqual(state['plan']['settings']['device'], 'cpu')
            self.assertEqual(state['updates'], len(gradients))
            train = learning.support(old, 'clone')
            cfg = learning.settings(old, 'clone', device='cpu')
            self.assertIs(learner.fit(train, cfg, resume=state), state)
            self.assertEqual(state['updates'], len(gradients))
            _, result = invoke('adapt', *history, '--checkpoint', str(path), digest(pre),
                               '--new', str(self.new), *approved(new), *approved(dev))

        warm, cold = result['adapted'], result['target_only']
        self.assertEqual(result['pretraining'], digest(pre))
        self.assertEqual(warm['fit'], dict(cold['fit'], initial=result['transfer']['initial']))
        self.assertIsNone(cold['fit']['initial'])
        self.assertEqual(cold['fit']['settings']['device'], 'cpu')
        self.assertEqual(cold['fit']['data'], result['target_train'])
        self.assertEqual(warm['curve'][-1]['updates'], cold['curve'][-1]['updates'])
        self.assertEqual(len(gradients), state['updates'] + 2*cold['curve'][-1]['updates'])
        self.assertTrue(gradients and all(isfinite(g) and g > 0 for g in gradients))
        curves = {k: v['curve'] for k, v in [('history', state), ('adapted', warm), ('target_only', cold)]}
        for curve in curves.values():
            self.assertTrue(all(isfinite(r['loss']) and r['grad_norm_max'] > 0 for r in curve))
        print(json.dumps(dict(fixture='public-toy-clone', formal_admission=False, device=pre['device'],
                              torch=state['plan']['torch'], pretrain=digest(pre), adapt=digest(result),
                              max_abs_grad_per_step=gradients, curves=curves), allow_nan=False))
