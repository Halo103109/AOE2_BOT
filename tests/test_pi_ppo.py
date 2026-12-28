"""Software QA only. No simulator, optimizer step, real adaptation or CUDA."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pi_match import contract
from pi_ppo import __main__ as cli, parents, plan, update
from pi_ppo.cycle import Cycle, _audit
from training.loop import archive, data, league, rewards
from training.loop.protocol import digest, unseal
from training.loop.splits import partition
from training.open_parallel import guard
from test_loop_credit import ACTOR, played, recorded
from test_loop_pool import synthetic_summaries
from test_loop_stages import load_learner


class Contract(unittest.TestCase):
    def test_schedule_prefix_and_exclusions(self):
        config = plan.protocol('cuda', 128, 3)
        self.assertEqual(config['warm'], contract.MODELS['warm'])
        self.assertIs(config['formal_admission'], False)
        self.assertEqual(config['learner']['min_families'], 8)
        self.assertEqual(config['learner']['max_censored'], .1)
        self.assertEqual(config['critic'], 'actor.baseline/zero')
        attempts = list(plan.schedules(config, 3))
        self.assertEqual(attempts[:1], list(plan.schedules(config, 1)))
        blocked = contract.exclusions() | {contract.SEED, contract.SMOKE_SEED}
        for attempt in attempts:
            for name, n in [('train', 8), ('dev', 2)]:
                jobs = attempt[name]
                seeds = {j['seed'] for j in jobs}
                self.assertEqual((len(jobs), len(seeds)), (8, n))
                self.assertTrue(blocked.isdisjoint(seeds))
                blocked.update(seeds)
                self.assertTrue(all(j['split'] == partition(j['family'], config['salt']) == name
                                    for j in jobs))
            cells = {}
            for j in attempt['dev']:
                cells.setdefault(j['pair'], []).append(j['subject'])
            self.assertEqual(list(cells.values()), [['behavior', 'candidate']]*4)
        with patch.object(contract, 'exclusions', return_value={attempts[0]['train'][0]['seed']}):
            with self.assertRaisesRegex(ValueError, 'reserved'):
                list(plan.schedules(config, 1))

    def test_zero_gpu_before_reading_any_input_or_writing(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), set_num_threads=lambda _: None)
        with patch.dict(sys.modules, torch=torch), patch.dict(cli.os.environ), patch.object(plan, 'load') as load:
            with redirect_stdout(StringIO()) as output:
                status = cli.main(['run', '--device', 'cuda', '--result', '-', '--engine', 'unused',
                                   '--profile', 'unused', '--out', 'unused'])
            self.assertEqual(status, 3)
            report = unseal(json.loads(output.getvalue()))
            self.assertEqual(report['status'], 'blocked')
            self.assertIn('CUDA requested but unavailable', report['reason'])
            load.assert_not_called()

    def test_wrong_adaptation_and_config_or_redirected_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root/'model.json'
            bad.write_text('{"phases":["clone"]}')
            with self.assertRaisesRegex(ValueError, 'adaptation JSON'):
                plan.load(None, None, bad)
            with self.assertRaisesRegex(ValueError, 'empty or bound'):
                cli._prepare(root, {}, True)
            out = root/'out'
            out.mkdir()
            cli._prepare(out, {'batch': 5}, True)
            with self.assertRaisesRegex(ValueError, 'digest'):
                cli._prepare(out, {'batch': 6}, True)
            (out/'round-000001').symlink_to(root)
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                cli._prepare(out, {'batch': 5}, True)

    def test_workers_respect_cpu_memory_disk(self):
        for key in ('cpu', 'memory', 'disk'):
            with self.subTest(key), patch.object(guard, 'cpu_slots', return_value=0 if key == 'cpu' else 4), \
                    patch.object(guard, 'memory', return_value=guard.GIB*(1 if key == 'memory' else 8)), \
                    patch('os.statvfs', return_value=SimpleNamespace(
                        f_frsize=guard.GIB, f_bavail=4 if key == 'disk' else 20, f_files=0)), \
                    patch.object(parents, '_one') as one:
                with self.assertRaisesRegex(guard.Paused, 'low-'+key):
                    parents._dispatch(None, None, [{}], {}, cli.Budget('.', cli.Limits(1)))
                one.assert_not_called()


class Evidence(unittest.TestCase):
    def test_draw_and_row_must_match_the_same_decision(self):
        game = played('win', [.3])
        d, = game.decisions
        d['id'] = digest([d['match'], 1, d['tick'], 0])
        options = dict(stream=1, lam=.95, gamma=1.)
        pi = d['outputs']['pi']
        rng = Random(digest([game.seed, 1, 0, options['stream']]))
        d['action'] = d['suggested'] = rng.choices(range(len(pi)), pi)[0]
        rows, audit = data.episode(game, 1, 'ppo', behavior=ACTOR)
        job = dict(seat=1, seed=game.seed, family=game.family, split=game.partition)
        summary = dict(job=job, source='synthetic', match=game.match, subject=dict(target='win'),
                       ending=game.ending)
        doc = dict(decisions=[d], snapshot=game.snapshot())
        args = doc, summary, game.players[1], options
        parents._trajectory(dict(ppo=[(rows, audit)]), *args)
        for change in [dict(id='other'), dict(value=.4), dict(action=1-d['action']), dict(x=[])]:
            with self.assertRaisesRegex(ValueError, 'differs from its decision'):
                parents._trajectory(dict(ppo=[([dict(rows[0], **change)], audit)]), *args)
        d['action'] = 1-d['action']
        with self.assertRaisesRegex(ValueError, 'policy draw'):
            parents._trajectory(dict(ppo=[(rows, audit)]), *args)

    def test_menu_and_receipts_are_different(self):
        command = dict(actor=1, verb='train', item='archer')
        trace = dict(seat=1, tick=0, issued=[command], permission='accepted', action=1,
                     suggested=1, mask=[True, True])
        receipt = dict(actor=1, verb='train', accepted=False, reason='resources')
        row = dict(trace, decision='d', receipts=[receipt])
        decision = dict(trace, id='d', forced=False)
        doc = dict(execution=[row], decisions=[decision])
        summary = dict(job=dict(seat=1), subject=dict(decisions=1, accepted_trace=digest([])))
        counts = parents.execution(doc, summary)
        self.assertEqual(counts, dict(accepted=0, rejected=dict(resources=1), refused_lines=1))
        summary['subject']['accepted_trace'] = digest([[0, command]])
        with self.assertRaisesRegex(ValueError, 'accepted orders'):
            parents.execution(doc, summary)
        receipt['accepted'] = True
        self.assertEqual(parents.execution(doc, summary)['accepted'], 1)
        for change in [dict(action=-1), dict(mask=[True, False]), dict(forced=True),
                       dict(permission='invalid-action'), dict(suggested=0)]:
            with self.assertRaisesRegex(ValueError, 'illegal'):
                parents.execution(dict(doc, decisions=[dict(decision, **change)]), summary)
        with self.assertRaises(ValueError):
            parents.execution(dict(doc, execution=[dict(row, receipts=[])]), summary)

    def test_synthetic_is_never_training_input(self):
        ds = recorded('ppo', 1)
        self.assertEqual(data.validate(ds)['censored'], 1)
        with self.assertRaisesRegex(ValueError, 'source'):
            data.validate(ds, for_fit=True)
        rows, audit = data.episode(played('unresolved', [.3]), 1, 'ppo', behavior=ACTOR)
        self.assertEqual((rows, audit['target']), ([], 'unresolved'))
        for field, bad in [('reward', 2.), ('behavior', digest('wrong')), ('action', 2), ('probability', .01)]:
            altered = deepcopy(ds)
            altered['rows'][0][field] = bad
            with self.assertRaises(ValueError):
                data.validate(altered)
        with ExitStack() as stack:
            learner = load_learner(stack)
            with self.assertRaisesRegex(learner.InsufficientSupport, 'constant advantage'):
                learner._normalized([dict(weight=1, advantage=1)]*8)

    def test_rejected_line_is_a_batch_hold(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            learner = load_learner(stack)
            ds = recorded('ppo', 0)
            c = SimpleNamespace(final=Path(tmp)/'fit/final.json.gz', previous=None,
                                outcomes=dict(hold=[]), refused=1, initial={}, step=1)
            ex = SimpleNamespace(_settings=lambda *_: learner.Fit(epochs=1, batch=4, seed=1))
            with patch.object(learner, 'fit', side_effect=AssertionError('must not optimize')):
                self.assertEqual(update.fit(ex, c, ds, data.validate(ds), create=True),
                                 (None, ['rejected-policy-line']))

    def test_development_comparison_and_frozen_reward(self):
        cfg = plan.protocol('cpu', 8, 1)
        jobs = next(plan.schedules(cfg, 1))['dev']
        pool = SimpleNamespace(engine=cfg['engine'], identity=digest('test'))
        rows = synthetic_summaries(pool, jobs)
        result = dict(kl_stop=False, curve=[dict(grad_norm_max=1.)])
        review = _audit(rows, league.Limits(), result, dict(policy='a'), dict(policy='b'))
        self.assertEqual(review['paired']['n'], 4)
        self.assertEqual(set(review['paired']['reward']['cases']), set(rewards.CASES))
        self.assertEqual(review['hold'], [])
        result['kl_stop'] = True
        self.assertIn('policy-shift', _audit(rows, league.Limits(), result, dict(policy='a'),
                                             dict(policy='b'))['hold'])


class Recovery(unittest.TestCase):
    """Synthetic stage doubles exercise orchestration, never fit the hand-written fixtures."""
    def test_orphan_epoch_receipt_is_bound_to_samples(self):
        with TemporaryDirectory() as tmp, patch.object(update, '_validate') as validate:
            root = Path(tmp)
            c = SimpleNamespace(final=root/'final.json.gz', sample=digest('original'))
            state = dict(epoch=1, finished=False, curve=[{'updates': 1}])
            archive.write(root/'epoch-000001.json.gz', state)
            cfg = SimpleNamespace(epochs=2)
            with self.assertRaises(FileNotFoundError):
                update._epochs(c, None, cfg, None, {}, create=False)
            self.assertEqual(update._epochs(c, None, cfg, None, {}, create=True)[0], state)
            validate.assert_called_with(c, None, cfg, None, state, {})
            c.sample = digest('replacement')
            with self.assertRaisesRegex(ValueError, 'digest'):
                update._epochs(c, None, cfg, None, {}, create=True)
            (root/'epoch-000001.json.gz').unlink()
            with self.assertRaisesRegex(ValueError, 'missing PPO checkpoint'):
                update._epochs(c, None, cfg, None, {}, create=True)

    def test_only_audited_actor_and_optimizer_survive_a_retry(self):
        config = plan.protocol('cpu', 32, 1)
        warm = dict(tensors={})
        config['warm'] = digest(warm)
        pool = SimpleNamespace(engine=config['engine'], identity=digest('test'))
        study = SimpleNamespace(engine=config['engine'], reference=config['reference'], book={}, rules={},
                                limits=league.Limits(draws=100), pool=lambda actors: pool)
        history = []

        def sample(c, *, create):
            c.sample = digest(c.jobs)
            history.append((c.initial, c.previous))
            return None, None, None

        def simulate(ex, c, *args, **kwargs):
            if c.step == 2:
                return None, ['constant advantage']
            model = dict(tensors={'actor.compare.test': [c.step]})
            return dict(model=model, updates=c.step, plan={}, optimizer=[c.step], kl_stop=False,
                        curve=[dict(grad_norm_max=1.)]), []

        def dev(root, pool, jobs, *args, **kwargs):
            return synthetic_summaries(pool, jobs), []

        with TemporaryDirectory() as tmp:
            cycle = Cycle(Path(tmp), study, warm, config, None)
            with patch.object(cycle, '_sample', side_effect=sample), patch.object(update, 'fit', simulate), \
                    patch.object(parents, 'collect', dev):
                result = cycle.execute('run', 3)
                self.assertEqual(result['status'], 'complete')
                self.assertEqual(history[0], (warm, None))
                self.assertEqual(history[1], history[2])
                self.assertEqual(history[2][1]['optimizer'], [1])
                self.assertEqual(history[2][0], history[2][1]['model'])
                self.assertEqual([r['updates'] for r in result['rounds']], [1, 1, 3])
                self.assertEqual(result, cycle.execute('run', 3))

    def test_hold_retry_and_prefix_recheck(self):
        config = plan.protocol('cpu', 32, 1)
        warm = dict(tensors={})
        config['warm'] = digest(warm)
        study = SimpleNamespace(engine=config['engine'], reference=config['reference'], book={}, rules={},
                                pool=lambda actors: actors)
        calls = []

        def sample(c, *, create):
            calls.append((c.step, c.behavior, c.previous, c.jobs[0]['seed']))
            c.sample = digest(c.jobs)
            return None, None, None

        with TemporaryDirectory() as tmp:
            cycle = Cycle(Path(tmp), study, warm, config, None)
            with patch.object(cycle, '_sample', side_effect=sample), \
                    patch.object(update, 'fit', return_value=(None, ['no-outcome-contrast'])) as fit:
                first = cycle.execute('run', 2)
                self.assertEqual(first['status'], 'held')
                self.assertEqual([r['decision'] for r in first['rounds']], ['retry-new-seeds']*2)
                self.assertNotEqual(calls[0][-1], calls[1][-1])
                self.assertEqual([v[1:3] for v in calls], [(digest(warm), None)]*2)
                self.assertEqual(first, cycle.execute('run', 2))
                self.assertFalse(fit.call_args.kwargs['create'])
                path = Path(tmp)/'round-000001/dev/review.json.gz'
                changed = dict(archive.read(path), decision='continue')
                path.unlink()
                archive.write(path, changed)
                with self.assertRaisesRegex(ValueError, 'digest'):
                    cycle.execute('run', 2)


if __name__ == '__main__':
    unittest.main()
