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
from unittest.mock import MagicMock, patch

from pi_match import contract
from pi_ppo import __main__ as cli, parents, plan, update
from pi_ppo.cycle import Cycle, _audit, _policy_holds
from training.loop import archive, data, identity, league, predict, rewards, shards, stages, strata
from training.loop.protocol import digest, sealed, unseal
from training.loop.splits import partition
from training.open_parallel import guard
from test_loop_credit import ACTOR, MASK, X, played, recorded, seat_state
from test_loop_pool import synthetic_summaries
from test_loop_stages import load_learner, weights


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


class CompleteReceipt(unittest.TestCase):
    """Handwritten archive with a real read-only CPU scorer. No game or training inputs."""
    def setUp(self):
        self.job = next(plan.schedules(plan.protocol('cpu', 8, 1), 1))['dev'][0]
        self.options = dict(tasks=[], period=15)
        self.model = predict.Frozen(weights(digest('test')))
        self.players = {'1': dict(kind='network', sha256=self.model.sha256), '2': dict(kind='base')}
        entries = {name: dict(controller=self.players[str(i)]) for i, name in enumerate(self.job['actors'], 1)}
        self.pool = SimpleNamespace(engine=digest('engine'), entries=entries, identity=digest(entries),
                                    models={self.model.sha256: self.model})
        self.header = dict(players=self.players, source='sim', period=15, engine=self.pool.engine,
                           family=self.job['family'], salt=self.job['salt'], specification='{}',
                           version=identity.VERSION)
        match = identity.match(self.header)
        self.rows = []
        for i, tick in enumerate((0, 30)):
            for seat in (1, 2):
                self.rows.append(dict(id=digest([match, seat, tick, i]), match=match, tick=tick, counter=i,
                                      seat=seat, source='sim', family=self.job['family'], split='dev',
                                      seed=self.job['seed'], forced=False, x=X, state=seat_state(), mask=MASK,
                                      issued=[], permission='accepted', suggested=0, action=0, probability=1.,
                                      behavior=self.model.sha256 if seat == 1 else 'base',
                                      outputs=self.model.infer(X, MASK) if seat == 1 else None))
        self.tape = self.frames()

    def frames(self):
        return [dict(ticks=n, forced={}, decisions=digest([r for r in self.rows if r['tick'] == t]))
                for t, n in [(0, 3), (3, 27), (30, 3)]]

    def check(self):
        # Recompute every outer seal including the complete receipt, independently of _check.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = parents._folder(root, self.pool, self.job, self.options)
            archive.write(root/'schedule.json.gz', dict(pool=self.pool.identity, engine=self.pool.engine,
                          entries=self.pool.entries, jobs=[self.job], settings=self.options))
            execution = [dict(d, decision=d['id'], receipts=[]) for d in self.rows]
            match = identity.match(self.header)
            snapshot = sealed(dict(self.header, branch=match, tape=self.tape, execution=digest([execution, []]),
                                   session=digest('session')))
            doc = dict(snapshot=snapshot, execution=execution, decisions=self.rows, jobs=[], probes=[], branches=[])
            summary = dict(job=self.job, artifact=folder.name, pool=self.pool.identity, engine=self.pool.engine,
                           source='sim', match=match, hash=snapshot['body']['session'], diagnostics={}, probes=[],
                           subject=dict(decisions=2, accepted_trace=digest([])), opponent=dict(decisions=2),
                           recording=archive.write(folder/'recording.json.gz', {}),
                           evidence=archive.write(folder/'evidence.json.gz', doc))
            starts = [[d['seat'], d['state'], d['mask'], d['x']] for d in self.rows if d['tick'] == 0]
            archive.write(folder/'summary.json.gz', summary)
            archive.write(folder/'receipt.json.gz', dict(summary=digest(summary), snapshot=snapshot['sha256'],
                          opening=digest(['{}', starts]), accepted=0, rejected={}, refused_lines=0))
            return parents._check(root, self.pool, self.job, self.options)

    def test_all_seats_empty_frames_and_order_are_bound_even_with_receipt(self):
        self.check()
        for index in range(len(self.tape)):
            with self.subTest(index=index), patch.dict(self.tape[index], decisions=digest('wrong')):
                with self.assertRaisesRegex(ValueError, 'recorded tape'):
                    self.check()
        with patch.dict(self.rows[-1], x=[]), self.assertRaisesRegex(ValueError, 'recorded tape'):
            self.check()
        self.rows[-2:] = reversed(self.rows[-2:])
        with self.assertRaisesRegex(ValueError, 'recorded tape'):
            self.check()
        self.rows.append(dict(self.rows[-1], tick=33))
        self.tape = self.frames()
        with self.assertRaisesRegex(ValueError, 'recorded tape'):
            self.check()

    def test_resealed_greedy_distribution_and_argmax_must_match_model(self):
        row = self.rows[2]
        outputs = row['outputs']
        for delta, critic, reason in [(1.e-6, 0., None), (.1, 0., 'distribution'),
                                      (0., .2, 'critic'), (-1.e-6, 0., 'greedy')]:
            with self.subTest(delta=delta, critic=critic):
                outputs['pi'][:2] = [.5+delta, .5-delta]
                outputs['critic'] = critic
                row['action'] = row['suggested'] = int(delta < 0)
                self.tape = self.frames()
                if reason:
                    with self.assertRaisesRegex(ValueError, reason):
                        self.check()
                else:
                    self.check()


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
        review = _audit(rows, league.Limits(), result, dict(changed=1))
        self.assertEqual(review['paired']['n'], 4)
        self.assertEqual(set(review['paired']['reward']['cases']), set(rewards.CASES))
        self.assertEqual(review['hold'], [])
        self.assertIn('no-policy-update', _audit(rows, league.Limits(), result, dict(changed=0))['hold'])
        result['kl_stop'] = True
        self.assertIn('policy-shift', _audit(rows, league.Limits(), result, dict(changed=1))['hold'])


class ProbabilityGate(unittest.TestCase):
    """Use the public softmax on known logits. Only the Torch forwards and native KL are doubles."""
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        learner = load_learner(stack)
        self.cfg = learner.Fit(epochs=1, seed=1, batch=3)
        self.rows = [dict(id='only', mask=[True]), dict(id='a', mask=[True, False, True]),
                     dict(id='b', mask=[True, True])]
        self.initial = dict(tensors={'actor.compare.bias': [0.], 'actor.baseline.bias': [0.]})
        self.result = dict(kl_stop=False, curve=[dict(grad_norm_max=1., decision_kl=0.)], updates=1)

        def restore(spec):
            bias = spec['tensors']['actor.compare.bias'][0]
            step = spec['tensors'].get('actor.compare.step', [0.])[0]
            raw = [[bias], [1.+bias, 5., bias+step], [2.+bias, bias]]
            pi = [predict.softmax(z, r['mask'])+[0.]*(3-len(z)) for z, r in zip(raw, self.rows, strict=True)]
            model, logits, critic = MagicMock(), MagicMock(), MagicMock()
            logits.device.type = critic.device.type = 'cpu'
            logits.softmax.return_value.tolist.return_value = pi
            model.to.return_value.eval.return_value.outputs.return_value = dict(logits=logits, critic=critic)
            return model

        def check(observer, rows, device, batch, *, origin):
            self.assertIs(rows, self.rows)
            self.assertEqual((device, batch), ('cpu', 3))
            observer.outputs(rows, 'ppo')
            return 0.

        stack.enter_context(patch.object(learner.Structured, 'restore', side_effect=restore))
        self.check = stack.enter_context(patch.object(learner, '_ppo_check', side_effect=check))

    def compare(self, **tensors):
        self.result['model'] = dict(tensors=dict(self.initial['tensors'], **tensors))
        return update.policy_change(self.initial, self.result, self.rows, self.cfg)

    def test_common_shift_critic_and_unused_weight_cannot_pass(self):
        for key in ('actor.compare.bias', 'actor.baseline.bias', 'actor.compare.inactive'):
            with self.subTest(key):
                change = self.compare(**{key: [.5]})
                if key != 'actor.baseline.bias':
                    self.assertNotEqual(update.parameters(self.initial)['policy'],
                                        update.parameters(self.result['model'])['policy'])
                self.assertEqual((change['changed'], change['max_abs']), (0, 0.))
                self.assertEqual(_policy_holds(self.result, change), ['no-policy-update'])

    def test_noise_and_singletons_excluded_but_same_top_choice_can_pass(self):
        self.assertEqual(self.compare(**{'actor.compare.step': [1.e-7]})['changed'], 0)
        change = self.compare(**{'actor.compare.step': [.1]})
        self.assertEqual((change['positions'], change['changed']), (2, 1))
        self.assertGreater(change['max_abs'], change['threshold'])
        self.assertEqual(change['mean_abs'], change['max_abs']/2)
        self.assertEqual(_policy_holds(self.result, change), [])
        self.assertEqual([c.kwargs['origin'] for c in self.check.call_args_list], [True, False]*2)
        self.result['curve'][0].update(grad_norm_max=0.)
        self.assertIn('no-policy-update', _policy_holds(self.result, change))
        self.result['curve'][0].update(decision_kl=.01)
        with self.assertRaisesRegex(ValueError, 'policy KL'):
            self.compare()


class Recovery(unittest.TestCase):
    """Synthetic stage doubles exercise orchestration, never fit the hand-written fixtures."""
    def test_original_fit_is_rechecked_without_writing_replaying_or_refitting(self):
        warm = dict(tensors={})
        model = dict(tensors={'actor.compare.2.bias': [.5]})
        config = dict(plan.protocol('cpu', 8, 1), warm=digest(warm), torch='fixture')
        old = dict(config, adapter=plan.ADAPTER_214)
        del old['verification']
        pool = SimpleNamespace(engine=config['engine'], identity=digest('test'))
        study = SimpleNamespace(engine=config['engine'], reference=config['reference'], book={}, rules={},
                                limits=league.Limits(draws=100), pool=lambda actors: pool)
        jobs = next(plan.schedules(config, 1))
        dev = synthetic_summaries(pool, jobs['dev'])
        result = dict(model=model, updates=1, kl_stop=False, curve=[dict(grad_norm_max=1.)], plan={})
        stats = dict(source='sim')
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            home = root/'round-000001'
            archive.write(root/'pi-ppo.json.gz', old)
            sample = archive.write(home/'sample.json.gz', dict(
                **plan.FLAGS, round=1, status='ready', protocol=digest(old), prior=None, behavior=digest(warm),
                schedule=digest(jobs['train']), stream=1, data='fixture', stats=stats, receipts=[], outcomes={}))
            fit = archive.write(home/'fit.json.gz', dict(
                **plan.FLAGS, round=1, sample=sample, behavior=digest(warm), hold=[], reward=rewards.REWARD,
                before=update.parameters(warm), after=update.parameters(model), status='fitted',
                checkpoint=digest(result), candidate=digest(model), updates=1, curve=result['curve'], plan={}))
            archive.write(home/'dev/review.json.gz', dict(
                **plan.FLAGS, round=1, fit=fit, behavior=digest(warm), candidate=digest(model), reward=rewards.REWARD,
                schedule=digest(jobs['dev']), results=digest(dev), receipts=[], status='complete',
                **_audit(dev, study.limits, result, dict(changed=1))))
            for wrong in (dict(config, torch='other'), dict(config, engine='other')):
                with self.assertRaisesRegex(ValueError, 'digest'):
                    cli._prepare(root, wrong, False, reuse=True, verify=True)
            cfg = cli._prepare(root, config, False, reuse=True, verify=True)
            cycle = Cycle(root, study, warm, cfg, None)
            ds = MagicMock(index=dict(chunks=[]))
            stack.enter_context(patch.object(stages, '_samples', return_value=(ds, stats)))
            stack.enter_context(patch.object(strata, 'report', return_value={}))
            stack.enter_context(patch.object(shards, 'dataset_id', return_value='fixture'))
            stack.enter_context(patch.object(cycle, '_settings', return_value=None))
            stack.enter_context(patch.object(update, 'policy_change', return_value=dict(changed=0)))
            fitting = stack.enter_context(patch.object(update, 'fit', side_effect=lambda *a, **kw: (result, [])))
            collect = stack.enter_context(patch.object(parents, 'collect', side_effect=[([], []), (dev, [])]*2))
            with patch.object(archive, 'write', side_effect=AssertionError('read only')):
                report = cycle.execute('verify', 1)
            self.assertEqual(report['rounds'][0]['hold'], ['no-policy-update'])
            self.assertEqual(report['next_behavior'], digest(warm))
            self.assertEqual(cli._prepare(root, config, True, reuse=True), cfg)
            self.assertEqual(cycle.execute('run', 1), report)
            self.assertTrue(all(not c.kwargs['create'] for c in collect.call_args_list + fitting.call_args_list))
            self.assertEqual(archive.read(home/'dev/review.json.gz')['status'], 'complete')
            self.assertEqual(archive.read(home/'dev/review-217.json.gz')['status'], 'held')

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
            return dict(rows=[]), None, None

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
                    patch.object(cycle, '_settings', return_value=None), \
                    patch.object(update, 'policy_change', return_value=dict(changed=1)), \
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
