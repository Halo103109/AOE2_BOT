"""Public contract and rejection tests. No game, optimizer, GPU or accepted data."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from pi_match import contract
from pi_ppo_4628 import __main__ as cli, bridge, probe, registration as reg
from training.loop import archive, engines, representation, rewards, stages
from training.loop.protocol import digest, unseal
from training.loop.splits import partition
from training.referee_data import schema

try:
    from pi_ppo import plan, __main__ as producer
except ModuleNotFoundError as exc:
    if exc.name != 'pi_ppo':
        raise
    plan = None


class Registration(unittest.TestCase):
    def test_public_cli_without_ppo_has_no_runtime(self):
        with patch.dict(sys.modules, pi_ppo=None), redirect_stdout(StringIO()) as log:
            self.assertEqual(cli.main(['plan']), 0)
        result = unseal(json.loads(log.getvalue()))
        self.assertEqual(result['runtime']['status'], 'BLOCKED')
        cfg = result['registration']
        self.assertNotIn('warm', cfg)
        self.assertEqual(cfg['history']['warm'], contract.MODELS['warm'])
        self.assertEqual(cfg['history']['simulator'], schema.PIN_V4)
        self.assertEqual(engines.settings(cfg['simulator']), reg.PIN)
        for field in ('engine', 'reference', 'study', 'simulator'):
            self.assertNotEqual(cfg[field], cfg['history'][field])
        self.assertEqual(cfg['terminal'], dict(win=1, draw=0, loss=-1, unresolved=None))
        self.assertEqual((cfg['interface']['length'], cfg['interface']['slots']), (152, 40))
        self.assertFalse(cfg['settings']['tactics'] or cfg['settings'].get('extras'))
        self.assertEqual(cfg['profile'], contract.ORDERED_PROFILE)
        self.assertEqual(contract.target()['engine'], schema.PIN_V4)

    def test_wrong_build_or_reward_is_blocked(self):
        with patch.dict(reg.PIN, kernel='0'*64), self.assertRaisesRegex(ValueError, 'unregistered'):
            reg.target()
        with patch.object(rewards, 'terminal', return_value=.5), self.assertRaisesRegex(ValueError, 'reward'):
            reg.reward()
        with patch.object(engines, 'checkout', side_effect=ValueError('wrong revision')) as check, \
                patch('tools.loop_reference.use_engine') as load, redirect_stdout(StringIO()) as log:
            self.assertEqual(cli.main(['check', '--engine', 'old', '--profile', 'unused']), 3)
            check.assert_called_once_with(Path('old'), reg.PIN)
            load.assert_not_called()
        self.assertEqual(unseal(json.loads(log.getvalue()))['status'], 'BLOCKED')

    def test_explicit_order_and_control_are_independent_checks(self):
        study = SimpleNamespace(rules={}, book={}, id=reg.STUDY, engine=reg.ENGINE,
                                reference=reg.REFERENCE, pool=lambda: None)
        with patch.object(engines, 'checkout'), patch.object(engines, 'running'), \
                patch('tools.loop_reference.use_engine'), patch.object(probe, 'python_backend'), \
                patch.object(probe.pool, 'build_id', return_value=reg.SOURCES), \
                patch('tools.loop_reference.build', return_value=study), \
                patch.object(probe, 'fixture', return_value={'mask': [True]*41}) as control:
            with self.assertRaisesRegex(ValueError, 'key order'):
                probe.check(None, None)
            control.assert_not_called()
            with patch.object(contract, 'ordered_profile', return_value=reg.ORDERED):
                with self.assertRaisesRegex(ValueError, 'menu or execution'):
                    probe.check(None, None)
                study.reference = contract.REFERENCE
                with self.assertRaisesRegex(ValueError, 'reference'):
                    probe.check(None, None)

    def test_disjoint_even_if_legacy_ppo_is_extended(self):
        seeds = reg.openings(3)
        first = reg.openings(1)
        used = set(seeds['train'] + seeds['dev'])
        self.assertEqual(len(used), 30)
        self.assertTrue(used.isdisjoint(contract.exclusions() | {contract.SEED, contract.SMOKE_SEED, reg.QA_SEED}))
        self.assertLess(max(used), reg.LEGACY_FIRST)
        for name, group in seeds.items():
            self.assertEqual(first[name], group[:len(first[name])])
            self.assertEqual({partition(f'opening-{n}', reg.SALT) for n in group}, {name})
        with patch.object(reg, 'LEGACY_FIRST', reg.FIRST+10), self.assertRaisesRegex(ValueError, '#218'):
            reg.openings(1)
        with patch.object(contract, 'SMOKE_SEED', reg.FIRST), self.assertRaisesRegex(ValueError, 'overlap'):
            reg.openings(1)

    def test_no_loose_weight_or_nested_output(self):
        study = SimpleNamespace(id=reg.STUDY, engine=reg.ENGINE, reference=reg.REFERENCE)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'old.json'
            path.write_text('{"phases":["clone"]}')
            with self.assertRaisesRegex(ValueError, 'adaptation JSON'):
                bridge.bind(study, path, {})
            archive.write(root/'pi-ppo.json.gz', {'legacy': True})
            for out in (root/'child', root/'rl-loop'/'study', path):
                with self.assertRaisesRegex(ValueError, 'separate'):
                    bridge.output(out, path)
            self.assertEqual(archive.read(root/'pi-ppo.json.gz'), {'legacy': True})


class Transfer(unittest.TestCase):
    def setUp(self):
        self.source = dict(width=64, phases=['clone'], reference=contract.REFERENCE, temperature=1.,
                           features=representation.SCHEMA_ID, layout=representation.schema(),
                           tensors={'actor.baseline.bias': [0.], 'actor.baseline.weight': [[0.]],
                                    'actor.compare.weight': [2.], 'reference.bias': [7.]},
                           vocab=dict(actor=['bow'], reference=['old'], intervention=['old']))

    def test_only_actor_is_copied_and_original_is_unchanged(self):
        before = deepcopy(self.source)
        factory = MagicMock()
        weights = bridge._actor(before)
        factory.restore.return_value.actor.state_dict.return_value = weights
        words = dict(actor=['bow'], reference=[], intervention=[])
        factory.return_value.export.return_value = dict(before, reference=reg.REFERENCE, vocab=words,
                                                       tensors=dict(weights, **{'reference.bias': [9.]}))
        with patch.dict(contract.MODELS, warm=digest(before)), \
                patch.dict(sys.modules, {'training.loop.rich': SimpleNamespace(Structured=factory)}):
            new = bridge.initialize(self.source)
            factory.assert_called_once_with(64, words, seed=reg.INIT_SEED)
            factory.return_value.actor.load_state_dict.assert_called_once_with(weights, strict=True)
            factory.return_value.export.assert_called_once_with(reg.REFERENCE, phases=['clone'])
            self.assertNotEqual(digest(new), contract.MODELS['warm'])
            self.assertEqual(self.source, before)
            new['tensors']['actor.compare.weight'] = [0.]
            with self.assertRaisesRegex(ValueError, 'transfer'):
                bridge.initialize(self.source)

    def test_relabelled_policy_changed_layout_and_nonzero_critic_fail_before_torch(self):
        for bad in (dict(self.source, reference=reg.REFERENCE), dict(self.source, layout={}),
                    dict(self.source, phases=['clone', 'ppo']),
                    dict(self.source, tensors=dict(self.source['tensors'], **{'actor.baseline.bias': [1.]}))):
            with patch.dict(contract.MODELS, warm=digest(bad)), self.assertRaises(ValueError):
                bridge.initialize(bad)

    def test_one_legacy_field_stops_native_ppo_shard_admission(self):
        cfg = reg.registration()
        actor = digest('new behavior')
        ex = SimpleNamespace(study=SimpleNamespace(reference=cfg['reference']), p=cfg)
        batch = dict(task='ppo', split='train', behavior=actor, engine=cfg['engine'],
                     reference=cfg['reference'], salt=cfg['salt'])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = SimpleNamespace(index=root/'index.json.gz', root=root, behavior=actor,
                                pool=SimpleNamespace(engine=cfg['engine']))
            c.index.touch()
            results = archive.write(root/'results.json.gz', [])

            class Index(dict):
                index = dict(results=results)

            for key, value in [('engine', schema.V4.build), ('reference', contract.REFERENCE),
                               ('behavior', contract.MODELS['warm']), ('salt', 'ab-research-ppo-211-v1')]:
                foreign = Index(batch, **{key: value})
                with self.subTest(field=key), patch.object(stages.shards, 'open_index', return_value=foreign):
                    with self.assertRaisesRegex(ValueError, 'another policy or study'):
                        stages._samples(ex, c)


@unittest.skipUnless(plan, 'requires the separate #218 producer')
class Integration(unittest.TestCase):
    def test_original_schedule_and_producer_are_preserved(self):
        original = plan.protocol('cpu', 128, 1)
        old = list(plan.schedules(original, 1))
        cfg = bridge.protocol(plan, 'cpu', 128, 1)
        jobs = bridge.schedules(plan, cfg, 2, reg.openings(2))
        self.assertEqual(original, plan.protocol('cpu', 128, 1))
        self.assertEqual(old, list(plan.schedules(original, 1)))
        self.assertEqual(cfg['verification'], original['verification'])
        self.assertEqual(cfg['adapter'], original['adapter'])
        self.assertNotEqual(cfg['salt'], original['salt'])
        self.assertNotIn('reuse_214', cfg)
        for attempt in jobs:
            for a, b in zip(attempt['dev'][::2], attempt['dev'][1::2], strict=True):
                self.assertEqual((a['subject'], b['subject']), ('behavior', 'candidate'))
                self.assertEqual(a['pair'], b['pair'])
        with self.assertRaisesRegex(ValueError, 'opening allocation'):
            bridge.schedules(plan, original, 1, reg.openings(1))

    def test_archive_and_first_behavior_reject_cross_version_reuse(self):
        old = plan.protocol('cpu', 128, 1)
        cfg = dict(bridge.protocol(plan, 'cpu', 128, 1), warm=digest('new behavior'))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            producer._prepare(root, old, True)
            marker = root/'pi-ppo.json.gz'
            before = marker.read_bytes()
            with self.assertRaisesRegex(ValueError, 'digest'):
                producer._prepare(root, cfg, True)
            self.assertEqual(marker.read_bytes(), before)
            self.assertEqual(producer._prepare(root, old, False), old)
            study = SimpleNamespace(engine=reg.ENGINE, reference=reg.REFERENCE)
            with self.assertRaisesRegex(ValueError, 'unbound'):
                producer.Cycle(root, study, {'reference': contract.REFERENCE}, cfg, None)
