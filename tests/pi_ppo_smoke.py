"""Opt-in only. Tiny real AOE2_sim trajectories, actual PPO steps, no accepted weights or long games."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pi_ppo import plan, update
from pi_ppo.__main__ import Budget, Limits, runtime
from pi_ppo.cycle import Cycle, _policy_holds
from tests import pi_ppo_checks as checks
from training.loop import archive, engines, games, league, predict, shards
from training.loop.protocol import digest
from training.loop.runner import Binding, Runner
from training.referee_data import schema

BOTTOM = digest('public QA knight')
REFERENCE = digest('public QA scenario, no adaptation')


class Knight:
    """A fixed bottom order for a visible adjacent enemy. All production decisions belong to the actor."""
    def __call__(self, view):
        from sim.model import Order
        target = next((u for u in view.visible if u.owner not in (0, view.owner)), None)
        return tuple(Order(u.id, 'attack', target=target.id) for u in view.own
                     if u.kind == 'knight' and target)


class Tiny:
    reference = REFERENCE
    rules = book = None
    limits = league.Limits(draws=100)

    def __init__(self, engine):
        self.engine = engine

    def pool(self, actors):
        entries = {k: dict(controller=dict(kind='base', bottom=BOTTOM)) for k in plan.contract.OPPONENTS}
        models = {}
        for name, model in actors.items():
            key = digest(model)
            entries[name] = dict(controller=dict(kind='network', sha256=key, bottom=BOTTOM, scope='period'))
            models[key] = predict.Frozen(model)
        return SimpleNamespace(engine=self.engine, entries=entries, identity=digest(entries), models=models)


def setup(pool, job, *, sample, period, stream, source, **kwargs):
    """Swap owners on the public last-standing scene. No forced actions or supplied labels."""
    from tests.loop_cases import scenario
    config = scenario(limit=12, decisive=job['case']['name'] == 'tiny')
    if job['reverse']:
        for u in config['units']:
            u['owner'] = 3-u['owner']
        config['slots'][0]['stock'], config['slots'][1]['stock'] = [0]*4, config['slots'][0]['stock']
    players = {i: dict(pool.entries[name]['controller']) for i, name in enumerate(job['actors'], 1)}
    if sample:
        players[job['seat']].update(sample=True, stream=stream)
    bindings = {key: Binding(key, lambda net=net: net) for key, net in pool.models.items()}
    bindings[BOTTOM] = Binding(BOTTOM, Knight)
    run = Runner(config, players, bindings=bindings, mode='scenario', interval=3, source=source,
                 family=job['family'], salt=job['salt'], period=period, seed=job['seed'], engine=pool.engine)
    return run, bindings


class PublicSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools import loop_reference
        from training.loop import pool
        runtime(DEVICE)
        engines.checkout(ENGINE, schema.PIN_V4)
        loop_reference.use_engine(ENGINE)
        engines.running(schema.PIN_V4)
        from training.loop import learner
        cls.learn = learner
        if CHECK != 'legacy':
            checks.environment(learner.torch)
        cls.study = Tiny(digest(pool.build_id()))
        # An untrained, test-only actor exercises the native lineage check.
        # Neither this model nor its reference can pass plan.load().
        net = learner.Structured(8, [], seed=23)
        with learner.torch.no_grad():
            net.actor.baseline.weight.zero_()
            net.actor.baseline.bias.zero_()
        cls.warm = net.export(REFERENCE, phases=['clone'])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        cfg = plan.protocol(DEVICE, 3, 1)
        cfg.update(warm=digest(self.warm), reference=REFERENCE, engine=self.study.engine,
                   first=4211000, salt='pi-ppo-tiny-only', cases=[
                       dict(name='tiny', lineup=['@', '?'], game=dict(teams=[1, 2]))])
        cfg['learner'].update(width=8, epochs=2)
        self.ex = Cycle(root, self.study, self.warm, cfg, Budget(root, Limits(workers=1)))
        self.home = root/'round-000001'
        self.enterContext(patch.object(games, 'setup', setup))

    def test_timeout_is_held(self):
        self.ex.p['cases'][0]['name'] = 'clock'
        with patch.object(self.learn, 'fit', side_effect=AssertionError('fit on timeout')):
            sample = self.ex.execute('sample', 1)
            self.assertEqual((sample['stats']['censored'], sample['stats']['samples']), (8, 0))
            self.assertEqual(self.ex.execute('run', 1)['status'], 'held')
            self.assertFalse((self.home/'fit/final.json.gz').exists())

    def replay_first(self, root, actors, subject):
        # Exact CPU replay from the sealed specification, on the producing runtime.
        # This is stronger than comparing recomputed floating point predictions.
        summary = next(s for s in archive.read(root/'results.json.gz') if s['job']['subject'] == subject)
        run = archive.restore_at(root, self.study.pool(actors), summary)
        self.assertTrue(run.session.done)
        self.assertEqual(run.ending, summary['ending'])
        self.assertEqual(digest(games._outcomes(run, summary['job']['seat'])), digest(summary['subject']))

    def test_real_update_and_recovery(self):
        torch = self.learn.torch
        sample = self.ex.execute('sample', 1)
        self.replay_first(self.home, dict(behavior=self.warm), 'behavior')
        ds = shards.open_index(self.home/'datasets/ppo')
        self.assertEqual(sample['data'], shards.dataset_id(ds))
        self.assertEqual({a['target'] for a in ds['audits']}, {'win', 'loss'})
        self.assertEqual({a['ending'] for a in ds['audits']}, {'last_standing'})
        rows = list(ds['rows'])
        free = [r for r in rows if sum(r['mask']) > 1]
        self.assertTrue(free)
        cfg = self.ex._settings('ppo', 1)
        if CHECK in ('forward', 'diagnose'):
            checks.forward(self.learn, self.warm, rows, cfg.batch, origin=True)
        else:
            actor = self.learn.Structured.restore(self.warm)
            for device in dict.fromkeys(('cpu', DEVICE)):
                kl = self.learn._ppo_check(actor.to(device), rows, device, 3, origin=True)
                self.assertLess(kl, 1e-5)
        row = free[0]
        other = next(i for i, ok in enumerate(row['mask']) if ok and i != row['action'])
        wrong = list(row['distribution'])
        wrong[other] += .1  # keep the sampled probability unchanged
        for changed in (dict(probability=row['probability']/2), dict(distribution=wrong),
                        dict(value=row['value']+.1)):
            with self.assertRaisesRegex(ValueError, 'sampling probabilities or critic'):
                update._score(self.warm, [dict(row, **changed)], cfg, origin=True)
        if CHECK == 'forward':
            return

        # The last compare bias adds one constant to every legal logit. Even
        # with nonzero total gradient and a changed critic, this must hold.
        shifted = deepcopy(self.warm)
        shifted['tensors']['actor.compare.2.bias'][0] += .5
        shifted['tensors']['actor.baseline.bias'][0] += .5
        self.assertNotEqual(update.parameters(self.warm)['policy'], update.parameters(shifted)['policy'])
        unchanged = dict(model=shifted, curve=[dict(grad_norm_max=1., decision_kl=0.)], kl_stop=False)
        change = update.policy_change(self.warm, unchanged, rows, cfg)
        self.assertEqual(change['changed'], 0)
        self.assertIn('no-policy-update', _policy_holds(unchanged, change))

        write, step = archive.write, torch.optim.AdamW.step
        norms = []

        def interrupt(path, record):
            key = write(path, record)
            if path.name == 'epoch-000001.json.gz':
                raise KeyboardInterrupt
            return key

        def observe(opt, *args, **kwargs):
            params = [p for group in opt.param_groups for p in group['params'] if p.grad is not None]
            self.assertTrue(params and all(p.device.type == p.grad.device.type == DEVICE for p in params))
            norms.append(max(float(p.grad.abs().max()) for p in params))
            return step(opt, *args, **kwargs)

        tracing = (patch.object(torch.optim.AdamW, 'step', observe) if CHECK == 'legacy'
                   else checks.trace(self.learn, cfg))
        with tracing as observed, patch.object(archive, 'play', side_effect=AssertionError('duplicate parent')):
            with patch.object(archive, 'write', interrupt), self.assertRaises(KeyboardInterrupt):
                self.ex.execute('fit', 1)
            fit = self.ex.execute('fit', 1)
        if CHECK != 'legacy':
            self.assertEqual([s['size'] for s in observed], [3, 3, 2]*2)
            norms = [max(g.abs().max().item() for g in s['clipped'].values()) for s in observed]
        self.assertEqual(len(norms), 2*((len(rows)+2)//3))
        self.assertGreater(max(norms), 0.)
        self.assertEqual(fit['updates'], len(norms))
        change = fit['policy_change']
        self.assertEqual((change['device'], change['positions']), (DEVICE, len(free)))
        self.assertGreater(change['changed'], 0)
        self.assertGreater(change['max_abs'], change['threshold'])
        self.assertGreater(change['mean_abs'], 0.)
        self.assertLess(change['origin_kl'], 1.e-5)
        self.assertAlmostEqual(change['decision_kl'], fit['curve'][-1]['decision_kl'], delta=1.e-6)
        self.assertNotIn('no-policy-update', fit['hold'])
        self.assertTrue(all(fit['before'][k] != fit['after'][k] for k in ('actor', 'policy', 'critic')))
        state = archive.read(self.home/'fit/final.json.gz', fit['checkpoint'])
        self.assertTrue(all(v['step'] == len(norms) for v in state['optimizer']))
        if CHECK != 'legacy':
            checks.check_trace(observed, self.warm, state)
            checks.check_update(fit, DEVICE, len(free), len(norms), cfg.max_kl)
            checks.emit(device=DEVICE, updates=len(norms), grad_max=max(norms), policy_change=change,
                        resumed_after=fit['curve'][0]['updates'], batch_sizes=[s['size'] for s in observed])
            checks.forward(self.learn, state['model'], rows, cfg.batch, origin=False)
        if CHECK != 'update':
            # Original #218 independent-fit test. Keep the strict failure, even in diagnostic mode.
            cpu_cfg = replace(cfg, device='cpu')
            cpu_trace = checks.trace(self.learn, cpu_cfg) if CHECK == 'diagnose' else nullcontext()
            with cpu_trace as cpu_steps:
                cpu = self.learn.fit(ds, cpu_cfg, initial=self.warm)
            if DEVICE == 'cpu':
                self.assertEqual(digest(state), digest(cpu))
            else:
                self.assertEqual(state['updates'], cpu['updates'])
                outputs = [self.learn.Structured.restore(x['model']).outputs(rows, 'ppo') for x in (state, cpu)]
                for out in outputs:
                    out['pi'] = out['logits'].softmax(-1)
                if CHECK == 'diagnose':
                    checks.check_trace(cpu_steps, self.warm, cpu)
                    checks.steps(self.learn, cfg, observed, cpu_steps)
                    checks.independent(self.learn, outputs, rows, state, cpu)
                for name in ('critic', 'logits', 'pi'):
                    torch.testing.assert_close(outputs[0][name], outputs[1][name], atol=1e-4, rtol=1e-4)
        review = self.ex.execute('audit', 1)
        self.replay_first(self.home/'dev', dict(behavior=self.warm, candidate=state['model']), 'candidate')
        self.assertEqual(review['policy_change'], change)
        self.assertEqual(review['paired']['n'], 4)
        self.assertEqual(review['candidate'], fit['candidate'])
        self.assertIs(review['formal_admission'], False)
        with patch.object(archive, 'play', side_effect=AssertionError('duplicate game')), \
                patch.object(self.learn, 'fit', side_effect=AssertionError('duplicate update')):
            self.assertEqual(self.ex.execute('audit', 1), review)
            report = self.ex.execute('run', 1)
            with patch.object(archive, 'write', side_effect=AssertionError('verify wrote to archive')):
                self.assertEqual(self.ex.execute('verify', 1), report)
        print(dict(software_only=True, device=DEVICE, grad_max=max(norms), exact_cpu_replays=2, check=CHECK,
                   cuda_device=torch.cuda.get_device_name() if DEVICE == 'cuda' else None,
                   cpu_comparison='exact-checkpoint' if DEVICE == 'cpu' else
                   'same-weights-only' if CHECK == 'update' else 'numeric-atol-rtol-1e-4', **fit))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True, type=Path)
    parser.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    parser.add_argument('--check', choices=('legacy', 'forward', 'update', 'diagnose'), default='legacy',
                        help='default: original #218 strict test. Other checks require CUDA.')
    args = parser.parse_args()
    ENGINE, DEVICE, CHECK = args.engine, args.device, args.check
    if CHECK != 'legacy' and DEVICE != 'cuda':
        parser.error('--check forward/update/diagnose requires --device cuda')
    selected = ['PublicSmoke.test_real_update_and_recovery'] if CHECK == 'forward' else []
    unittest.main(argv=['pi_ppo_smoke', *selected], verbosity=2)
