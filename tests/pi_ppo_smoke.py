"""Opt-in only. Tiny real AOE2_sim trajectories, actual PPO steps, no accepted weights or long games."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pi_ppo import plan
from pi_ppo.__main__ import Budget, Limits, runtime
from pi_ppo.cycle import Cycle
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

    def test_real_update_and_recovery(self):
        torch = self.learn.torch
        sample = self.ex.execute('sample', 1)
        ds = shards.open_index(self.home/'datasets/ppo')
        self.assertEqual(sample['data'], shards.dataset_id(ds))
        self.assertEqual({a['target'] for a in ds['audits']}, {'win', 'loss'})
        self.assertEqual({a['ending'] for a in ds['audits']}, {'last_standing'})
        rows = list(ds['rows'])
        self.assertTrue(any(sum(r['mask']) > 1 for r in rows))
        actor = self.learn.Structured.restore(self.warm)
        for device in {'cpu', DEVICE}:
            kl = self.learn._ppo_check(actor.to(device), rows, device, 3, origin=True)
            self.assertLess(kl, 1e-5)
        with self.assertRaisesRegex(ValueError, 'sampling probabilities'):
            self.learn._ppo_check(actor, [dict(rows[0], probability=rows[0]['probability']/2)], device, 3,
                                   origin=True)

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

        with patch.object(torch.optim.AdamW, 'step', observe), \
                patch.object(archive, 'play', side_effect=AssertionError('duplicate parent')):
            with patch.object(archive, 'write', interrupt), self.assertRaises(KeyboardInterrupt):
                self.ex.execute('fit', 1)
            fit = self.ex.execute('fit', 1)
        self.assertEqual(len(norms), 2*((len(rows)+2)//3))
        self.assertGreater(max(norms), 0.)
        self.assertEqual(fit['updates'], len(norms))
        self.assertTrue(all(fit['before'][k] != fit['after'][k] for k in ('actor', 'policy', 'critic')))
        state = archive.read(self.home/'fit/final.json.gz', fit['checkpoint'])
        self.assertTrue(all(v['step'] == len(norms) for v in state['optimizer']))
        # Compare the interrupted update against uninterrupted CPU, always on the very same shards.
        cpu = self.learn.fit(ds, replace(self.ex._settings('ppo', 1), device='cpu'), initial=self.warm)
        if DEVICE == 'cpu':
            self.assertEqual(digest(state), digest(cpu))
        else:
            self.assertEqual(state['updates'], cpu['updates'])
            outputs = [self.learn.Structured.restore(x['model']).outputs(rows, 'ppo') for x in (state, cpu)]
            for name in ('critic', 'logits'):
                torch.testing.assert_close(outputs[0][name], outputs[1][name], atol=1e-4, rtol=1e-4)
        review = self.ex.execute('audit', 1)
        self.assertEqual(review['paired']['n'], 4)
        self.assertEqual(review['candidate'], fit['candidate'])
        self.assertIs(review['formal_admission'], False)
        with patch.object(archive, 'play', side_effect=AssertionError('duplicate game')), \
                patch.object(self.learn, 'fit', side_effect=AssertionError('duplicate update')):
            self.assertEqual(self.ex.execute('audit', 1), review)
            self.ex.execute('run', 1)
        print(dict(software_only=True, device=DEVICE, grad_max=max(norms), **fit))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True, type=Path)
    parser.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    args = parser.parse_args()
    ENGINE, DEVICE = args.engine, args.device
    unittest.main(argv=['pi_ppo_smoke'], verbosity=2)
