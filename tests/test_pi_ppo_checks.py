"""Offline regression cases for the public device checks. No Torch, simulator or fit."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from pi_ppo import __main__ as cli, plan, update
from pi_ppo.cycle import Cycle
from tests import pi_ppo_checks as checks
from training.loop import archive, predict, shards, stages, strata
from training.loop.protocol import digest


class Forward(unittest.TestCase):
    def test_full_distribution_and_scalar(self):
        mask = [True, False, True, True]
        cpu = dict(pi=[.5, 0., .3, .2], logits=[1., -float('inf'), .5, 0.], critic=.2)
        close = dict(cpu, pi=[.5, 0., .300001, .199999], critic=.200001)
        self.assertAlmostEqual(checks.compare(cpu, close, mask)['pi'], 1.e-6)
        for wrong in (dict(pi=[.5, 0., .299, .201]),  # same chosen mass and sum, different unchosen mass
                      dict(pi=[.5, 1.e-8, .3, .2]), dict(pi=[.5, 0., .5]),
                      dict(critic=.201), dict(critic=float('nan')),
                      dict(logits=[1., 0., .5, 0.]), dict(logits=[1., -float('inf'), .55, 0.])):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                checks.compare(cpu, dict(cpu, **wrong), mask)
        forced = dict(pi=[1., 0.], logits=[0., -float('inf')], critic=0.)
        checks.compare(forced, forced, [True, False])
        with self.assertRaises(ValueError):
            checks.compare(forced, dict(forced, critic=.1), [True, False])

    def test_no_device_or_weight_substitution(self):
        spec = dict(reference='fixture', tensors={'bias': [0.]})
        rows = [dict(id='a', mask=[True, True], distribution=[.5, .5], probability=.5),
                dict(id='b', mask=[True], distribution=[1.], probability=1.)]
        for r in rows:
            r.update(behavior=digest(spec), action=0, value=0.)
        learn = MagicMock()

        def restore(_):
            def move(device):
                model = MagicMock()
                p = MagicMock(dtype=learn.torch.float32)
                p.device.type = device
                model.parameters.return_value = [p]
                model.export.return_value = spec
                z, v = MagicMock(), MagicMock()
                z.device.type = v.device.type = device
                z.dtype = v.dtype = learn.torch.float32
                z.shape, v.shape = (2, 2), (2,)
                z.tolist.return_value = [[0., 0.], [0., -float('inf')]]
                z.softmax.return_value.tolist.return_value = [[.5, .5], [1., 0.]]
                v.tolist.return_value = [0., 0.]
                model.outputs.return_value = dict(logits=z, critic=v)
                if device == 'cuda':
                    if fault == 'device':
                        z.device.type = 'cpu'
                    if fault == 'weights':
                        model.export.return_value = dict(tensors={'bias': [1.e-8]})
                return SimpleNamespace(eval=lambda: model)
            return SimpleNamespace(to=move)

        def native(observer, data, device, size, *, origin):
            calls.append((device, origin, size))
            observer.outputs(data[::-1] if device == 'cuda' and fault == 'order' else data, 'ppo')
            return 0.

        learn.Structured.restore.side_effect = restore
        learn._ppo_check.side_effect = native
        calls = []
        fault = None
        with patch.object(checks, 'emit'):
            checks.forward(learn, spec, rows, 2, origin=True)
            self.assertEqual(calls, [('cpu', True, 2), ('cuda', True, 2)])
            for wrong in (dict(action=-1), dict(probability=.2), dict(behavior='other')):
                with patch.dict(rows[0], wrong), self.assertRaisesRegex(ValueError, 'source actor'):
                    checks.forward(learn, spec, rows, 2, origin=True)
            for fault in ('device', 'weights', 'order'):
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    checks.forward(learn, spec, rows, 2, origin=False)


class Update(unittest.TestCase):
    def test_step_requires_gradient_and_both_moments_on_the_requested_device(self):
        # Exercise the observation hooks with one scalar double. No Torch or optimizer.
        cfg = SimpleNamespace(device='cuda', lr=.0001)
        learn = MagicMock()
        torch = learn.torch
        learn._dump_optimizer.return_value = [dict(step=1)]
        actor, score, p = MagicMock(), MagicMock(), MagicMock()
        actor.named_parameters.return_value = [('actor.compare.2.bias', p)]
        actor.compare[2].register_forward_hook.side_effect = lambda hook: (
            hook(None, None, score) or MagicMock())
        p.device.type = 'cuda'
        p.dtype = p.grad.dtype = torch.float32
        state = dict(step=MagicMock(), exp_avg=MagicMock(), exp_avg_sq=MagicMock())
        group = dict(params=[p], foreach=False, lr=cfg.lr, eps=1.e-8)
        opt = SimpleNamespace(param_groups=[group], state={})

        def exercise(fault):
            def step(opt):
                opt.state[p] = state

            torch.optim.AdamW.step = step
            opt.state.clear()
            state['step'].item.return_value = 2 if fault == 'step' else 1
            p.grad.device.type = 'cpu' if fault == 'grad' else 'cuda'
            for name in ('exp_avg', 'exp_avg_sq'):
                state[name].device = 'cpu' if fault == name else p.device
                state[name].shape, state[name].dtype = p.shape, p.dtype
            with checks.trace(learn, cfg) as records:
                learn.Structured.objective(SimpleNamespace(actor=actor), 'ppo', [dict(id='x')])
                torch.nn.utils.clip_grad_norm_([p], 1.)
                torch.optim.AdamW.step(opt)
            return records

        self.assertEqual(len(exercise(None)), 1)
        for fault in ('grad', 'step', 'exp_avg', 'exp_avg_sq'):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                exercise(fault)

    def test_proof_needs_real_steps_gradient_policy_movement_and_consistent_kl(self):
        change = dict(device='cuda', positions=4, changed=1, max_abs=.0002, mean_abs=.00005,
                      threshold=1.e-6, origin_kl=0., decision_kl=.001)
        fit = dict(status='fitted', hold=[], updates=6, policy_change=change,
                   curve=[dict(grad_norm_max=.3, decision_kl=.001)])
        checks.check_update(fit, 'cuda', 4, 6, .02)
        for wrong in (dict(device='cpu'), dict(positions=3), dict(changed=0),
                      dict(max_abs=1.e-6), dict(threshold=1.e-7),
                      dict(origin_kl=.01), dict(decision_kl=.01), dict(decision_kl=float('nan'))):
            with self.subTest(wrong=wrong), patch.dict(change, wrong), self.assertRaises(ValueError):
                checks.check_update(fit, 'cuda', 4, 6, .02)
        for wrong in (dict(updates=5), dict(hold=['no-policy-update']),
                      dict(curve=[dict(grad_norm_max=0., decision_kl=.001)])):
            with self.subTest(wrong=wrong), patch.dict(fit, wrong), self.assertRaises(ValueError):
                checks.check_update(fit, 'cuda', 4, 6, .02)
        with self.assertRaises(ValueError):
            checks.check_update(fit, 'cuda', 4, 6, .0009)

    def test_common_bias_roundoff_counterexample(self):
        # Uniform policy, unit advantage, ratio one. Same seven derivatives,
        # same chosen slot. Change only the summation order for the shared bias.
        def f32(x):
            return struct.unpack('<f', struct.pack('<f', x))[0]

        def reduce(order):
            g = 0.
            for i in order:
                g = f32(g+f32((1/7)-(i == 0)))
            return g

        a, b = reduce(range(7)), reduce([1, 2, 0, 3, 4, 5, 6])
        self.assertEqual((a, b), (-2.**-25, 2.**-25))
        # Closed-form first AdamW update at zero, not an optimizer call.
        x, y = [f32(-1.e-4*g/(abs(g)+1.e-8)) for g in (a, b)]
        self.assertAlmostEqual(abs(x-y), .00014975167869124562, places=12)
        failed = []
        for n in [7, 1]*4:
            mask = [i < n for i in range(40)]
            u, v = [[d if ok else -float('inf') for ok in mask] for d in (x, y)]
            self.assertEqual(predict.softmax(u, mask), predict.softmax(v, mask))
            failed.extend(i != j and abs(i-j) > 1.e-4*(1+abs(j)) for i, j in zip(u, v, strict=True))
        self.assertEqual((sum(failed), len(failed)), (32, 320))


class Identity218(unittest.TestCase):
    def test_original_source_and_protocol_remain_bound(self):
        cfg = plan.protocol('cuda', 128, 2)
        self.assertEqual(cfg['adapter'], '04feb1c8dffc5ebc9184b002e5115254eede8dc39055cdf8006ee5250a29df44')
        self.assertEqual(digest(cfg), '6de257c4afbf104662d867a0e71f4ac50deb68000cfbe1d6af24c228d3168b4d')
        cfg['torch'] = '2.14.1+cu130'
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive.write(root/'pi-ppo.json.gz', cfg)
            with patch.object(archive, 'write', side_effect=AssertionError('read only')):
                self.assertEqual(cli._prepare(root, cfg, False), cfg)
                for field in ('torch', 'adapter', 'warm', 'profile', 'engine', 'learner', 'workers'):
                    with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'digest'):
                        cli._prepare(root, dict(cfg, **{field: 'changed'}), False)

    def test_fit_only_reads_sample_and_refuses_drift(self):
        # Handwritten receipt, no model, no valid training samples or actual fit.
        warm = dict(tensors={})
        cfg = dict(plan.protocol('cuda', 128, 2), warm=digest(warm), torch='fixture')
        study = SimpleNamespace(engine=cfg['engine'], reference=cfg['reference'], book={}, rules={},
                                pool=lambda _: SimpleNamespace(engine=cfg['engine']))
        jobs = next(plan.schedules(cfg, 1))['train']
        stats = dict(source='sim')
        receipt = dict(**plan.FLAGS, round=1, status='ready', protocol=digest(cfg), prior=None,
                       behavior=digest(warm), schedule=digest(jobs), stream=1, data='fixture',
                       stats=stats, receipts=[], outcomes={})
        ds = MagicMock(index=dict(chunks=[]))
        with TemporaryDirectory() as tmp, patch('pi_ppo.parents.collect', return_value=([], [])) as collect, \
                patch.object(stages, '_samples', return_value=(ds, stats)), \
                patch.object(strata, 'report', return_value={}), \
                patch.object(shards, 'dataset_id', return_value='fixture'), \
                patch.object(shards, 'build', side_effect=AssertionError('rebuilt shards')), \
                patch.object(update, 'fit', return_value=(None, ['fixture'])) as fit:
            root = Path(tmp)
            path = root/'round-000001/sample.json.gz'
            sample = archive.write(path, receipt)
            original = path.read_bytes()
            self.assertEqual(Cycle(root, study, warm, cfg, None).execute('fit', 1)['sample'], sample)
            self.assertTrue(fit.call_args.kwargs['create'])
            self.assertFalse(collect.call_args.kwargs['create'])
            self.assertEqual(path.read_bytes(), original)
            fit.reset_mock()
            with self.assertRaisesRegex(ValueError, 'digest'):
                Cycle(root, study, warm, dict(cfg, adapter='other'), None).execute('fit', 1)
            fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
