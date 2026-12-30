"""No engine, optimizer step, GPU, game data or accepted weights."""
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from functools import partial
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from land_ppo import __main__ as cli, collect, cycle, domain, evidence, plan, store
from pi_match import contract
from pi_parallel.store import _locked
from pi_ppo import parents, update
from pi_ppo.cycle import _audit
from pi_ppo_4628 import registration as abi
from training.loop import archive, data, engines, games, league, pool, strata
from training.loop.protocol import digest, unseal
from training.loop.splits import partition
from training.open_parallel import guard

import land_ppo_fixture as fixture
from test_loop_credit import ACTOR, played
from test_loop_pool import synthetic_summaries
from test_loop_stages import load_learner


class Schedule(unittest.TestCase):
    def test_cli_budget_and_identity(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(cli.main(['plan', '--rounds', '2']), 0)
        report = unseal(json.loads(output.getvalue()))
        p = report['registration']
        self.assertEqual(p['schema'], 'ab.land-ppo.v1')
        self.assertEqual(p['simulator'], abi.PIN)
        self.assertEqual(p['engine'], abi.ENGINE)
        self.assertEqual(p['cases'][0]['game'], dict(teams=[1, 2], terrain='open', ages=[1, 1],
                         stock=[200, 200, 100, 150], spacing=36, hz=2, interval=3, limit_s=5400, cap=200))
        self.assertEqual(report['budget']['max_games'], 40)
        self.assertEqual(p['opponents'], ['rule', 'pressure'])
        self.assertEqual([p['bindings'][k]['entry'] for k in p['opponents']],
                         [pool.builtin()[k] for k in p['opponents']])
        self.assertEqual((p['workers'], p['threads'], p['learner']['device']), (4, 1, 'cuda'))
        self.assertEqual((p['learner']['max_kl'], p['learner']['min_families'], p['learner']['max_censored']),
                         (.02, 8, .1))
        self.assertEqual((p['settings']['period'], p['settings']['lam'], p['actor_temperature']), (15, .95, 1))
        self.assertEqual(p['terminal'], dict(win=1, draw=0, loss=-1, unresolved=None))
        self.assertEqual(p['initialization']['source_actor'], contract.MODELS['warm'])
        self.assertFalse(p['initialization']['resume_optimizer'])
        for key, value in plan.FLAGS.items():
            self.assertIs(report[key], value)
        other = plan.protocol(['economy', 'range-pressure'])
        self.assertEqual(len({abi.REFERENCE, contract.REFERENCE, p['reference'], other['reference']}), 4)
        self.assertEqual(len({abi.STUDY, contract.STUDY, p['study'], other['study']}), 4)
        for kwargs in [dict(opponents=['pressure']*2), dict(opponents=['rule', 'official']),
                       dict(workers=5), dict(device='auto')]:
            with self.assertRaises(ValueError):
                plan.protocol(**kwargs)

    def test_disjoint_balanced_prefix(self):
        p = plan.protocol()
        all_jobs = plan.schedules(p, 3)
        self.assertEqual(plan.schedules(p, 1), all_jobs[:1])
        seen = set()
        for a in all_jobs:
            train, dev = a['train'], a['dev']
            self.assertEqual(Counter((j['opponent'], j['reverse']) for j in train),
                             {(n, r): 3 for n in p['opponents'] for r in (False, True)})
            self.assertEqual(len({j['seed'] for j in train}), 12)
            self.assertEqual(len({j['seed'] for j in dev}), 2)
            self.assertEqual(len({j['pair'] for j in dev}), 4)
            for first, second in zip(dev[::2], dev[1::2], strict=True):
                self.assertEqual((first['pair'], first['subject'], second['subject']),
                                 (second['pair'], 'behavior', 'candidate'))
            for split in ('train', 'dev'):
                for j in a[split]:
                    self.assertEqual(j['split'], partition(j['family'], p['salt']))
                    self.assertEqual(j['split'], split)
                    self.assertNotIn(j['family'], seen)
                seen.update(j['family'] for j in a[split])
        self.assertEqual(len(seen), 42)
        allocate = games.allocate

        def duplicated(first, sizes, salt):
            seeds = allocate(first, sizes, salt)
            if salt == plan.SALT:
                seeds['dev'][0] = seeds['train'][0]
            return seeds

        with patch.object(games, 'allocate', duplicated), \
                self.assertRaisesRegex(ValueError, 'duplicate'):
            plan.schedules(p, 1)
        for n in (0, True, 1025):
            with self.assertRaises(ValueError):
                plan.schedules(p, n)

    def test_pins_before_import_and_no_fallback(self):
        with patch.object(engines, 'checkout', side_effect=ValueError('revision')) as check, \
                patch('tools.loop_reference.use_engine') as load, self.assertRaisesRegex(ValueError, 'revision'):
            domain.bind(plan.protocol(), Path('engine'), None)
        check.assert_called_once_with(Path('engine'), abi.PIN)
        load.assert_not_called()
        with patch.object(cli.producer, 'runtime', side_effect=ValueError('no CUDA')) as rt, \
                patch.object(domain, 'bind') as bind, redirect_stdout(StringIO()) as output:
            self.assertEqual(cli.main(['bind', '--engine', 'unused', '--result', 'unused']), 3)
            self.assertEqual(unseal(json.loads(output.getvalue()))['status'], 'blocked')
            rt.assert_called_once_with('cuda')
            bind.assert_not_called()


class Gates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = plan.protocol(device='cpu')
        cls.jobs = plan.schedules(cls.p, 1)[0]['train']

    def batch(self, unresolved, *, contrast=True, refused=False, paid=True):
        rows = synthetic_summaries(NS(identity='fixture', engine=self.p['engine']), self.jobs)
        details, episodes = [], []
        for i, s in enumerate(rows):
            j = s['job']
            win = bool(i & (2 if contrast else 1))
            label = 'unresolved' if i < unresolved else 'win' if win else 'loss'
            s.update(status='win', winners=[1 if win else 2], ending='score' if i < unresolved else 'conquest')
            s['subject']['target'] = label
            s['opponent']['target'] = dict(win='loss', loss='win', unresolved='unresolved')[label]
            run = played(label, [0.], number=i, family=j['family'], seed=j['seed'])
            episodes.append(data.episode(run, 1, 'ppo', behavior=ACTOR))
            economy = {k: dict(effective=True) for k in ('subject', 'opponent')}
            details.append(dict(family=j['family'], outcome=label, policy_paid_decisions=int(paid), economy=economy,
                                policy_lines=dict(issued=1, accepted=int(not refused))))
        ds = data.dataset('ppo', episodes=episodes, reference=self.p['reference'], engine=self.p['engine'],
                          salt=self.p['salt'], split='train', behavior=ACTOR)
        stats = data.validate(ds)
        holds = evidence.support(strata.report(rows), stats, details, self.p['learner'])
        return ds, stats, holds

    def test_one_censored_has_eleven_labels_but_two_fail(self):
        ds, stats, holds = self.batch(1)
        self.assertEqual((stats['families'], stats['censored'], len(ds['rows']), holds), (11, 1, 11, []))
        self.assertNotIn(self.jobs[0]['family'], {r['family'] for r in ds['rows']})
        with self.assertRaisesRegex(ValueError, 'source'):
            data.validate(ds, for_fit=True)
        with ExitStack() as stack:
            learner = load_learner(stack)
            root = Path(stack.enter_context(TemporaryDirectory()))
            ex = NS(_settings=lambda *_: learner.Fit(**self.p['learner']))
            with patch.object(learner, 'fit', side_effect=AssertionError('optimizer forbidden')):
                for kwargs, reason in [(dict(unresolved=2), 'insufficient-terminal-coverage'),
                                       (dict(unresolved=5), 'too-few-openings'),
                                       (dict(unresolved=0, contrast=False), 'no-outcome-contrast'),
                                       (dict(unresolved=0, refused=True), 'rejected-policy-line'),
                                       (dict(unresolved=0, paid=False), 'no-executed-policy-payment'),
                                       (dict(unresolved=12), 'too-few-openings/land-dark-1v1/rule')]:
                    ds, stats, holds = self.batch(**kwargs)
                    c = NS(step=1, initial={}, previous=None, outcomes=dict(hold=holds),
                           refused=0, final=root/'fit/final.json.gz')
                    result, reasons = update.fit(ex, c, ds, stats, create=True)
                    self.assertIsNone(result)
                    self.assertIn(reason, reasons)
                    self.assertFalse(c.final.parent.exists())

    def test_bad_probabilities_stale_behavior_and_duplicate_openings(self):
        ds, _, _ = self.batch(1)
        for edit in [dict(behavior=digest('stale')), dict(probability=0.), dict(distribution=[1.]*40)]:
            with patch.dict(ds['rows'][0], edit), self.assertRaises(ValueError):
                data.validate(ds)
        with patch.dict(ds, behavior=digest('old')), self.assertRaisesRegex(ValueError, 'stale'):
            data.validate(ds)
        with patch.dict(ds['audits'][0], seed=ds['audits'][1]['seed']), self.assertRaisesRegex(ValueError, 'leaks'):
            data.validate(ds)

    def test_payment_completion_and_first_combat(self):
        a = fixture.actors(self.p)
        opts = dict(fixture.PUBLIC, period=15, stream=1, tasks=['ppo'])
        s, doc, inputs = fixture.parent(a, self.jobs[0], opts)
        audit = inputs['ppo'][0][1]
        evidence.episodes([audit], [s])
        for change in (dict(stop=5), dict(continuation=digest('foreign')), dict(source='synthetic')):
            with patch.dict(audit, change), self.assertRaisesRegex(ValueError, 'unbound episode'):
                evidence.episodes([audit], [s])
        s.update(cpu_ns=10**9)
        details = evidence.check(doc, s, a, opts)
        self.assertEqual(details['first_combat_s'], 2.)
        self.assertEqual(details['ages']['1']['offered'], {'base': 1, 'archer_full': 1})
        self.assertEqual(details['ages']['1']['completed'], 1)
        self.assertEqual(details['policy_paid_decisions'], 1)
        self.assertEqual(evidence.efficiency([details])['total']['paid_labeled_per_cpu_hour'], 3600)
        for item, edit in [(doc['jobs'][0], dict(paid=None)), (doc['jobs'][0], dict(completed=6)),
                           (doc['standard']['events'][0], dict(cost=[0]*4)), (s, dict(ending='score')),
                           (s, dict(actor=digest('old'))), (doc, dict(global_frames=[]))]:
            with patch.dict(item, edit), self.assertRaises(ValueError):
                evidence.check(doc, s, a, opts)

    def test_paired_regression_and_kl_hold_keep_last_optimizer(self):
        jobs = plan.schedules(self.p, 1)[0]['dev']
        rows = synthetic_summaries(fixture.actors(self.p), jobs)
        old = dict(model='prior', optimizer=['old'], updates=2)
        result = dict(model='proposed', optimizer=['trial'], updates=4, finished=True, kl_stop=False,
                      curve=[dict(grad_norm_max=.1)], plan=dict(prior_update=digest(old)))
        fit = dict(hold=[], candidate=digest(result['model']), checkpoint=digest(result))

        def review():
            return _audit(rows, league.Limits(draws=100), result, dict(changed=2))

        self.assertEqual(review()['paired']['n'], 4)
        self.assertIs(cycle.advance(old, result, dict(hold=[]), fit, review()), result)
        with patch.dict(result, kl_stop=True):
            self.assertIn('policy-shift', review()['hold'])
            self.assertIs(cycle.advance(old, result, dict(hold=[]), fit, review()), old)
        with patch.dict(fit, checkpoint=digest('other')), self.assertRaisesRegex(ValueError, 'unverified'):
            cycle.advance(old, result, dict(hold=[]), fit, review())
        for s in rows:
            if s['job']['subject'] == 'behavior':
                s['subject']['target'] = 'win'
        self.assertIn('possible-regression', review()['hold'])
        self.assertIs(cycle.advance(old, result, dict(hold=[]), fit, review()), old)


class Restart(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.p = dict(plan.protocol(device='cpu', workers=1), warm=fixture.KEY)
        self.actors = fixture.actors(self.p)
        study = NS(**fixture.PUBLIC, engine=self.p['engine'], id=self.p['study'], reference=self.p['reference'],
                   limits=league.Limits(), pool=lambda _: self.actors)
        budget = cli.Budget(self.root, cli.Limits(workers=1))
        self.ex = cycle.Cycle(self.root, study, fixture.WARM, self.p, budget)

    def test_registered_budget_chain_and_mixed_archive(self):
        attempts = plan.schedules(self.p, 2)
        first = store.register(self.root, self.p, attempts[:1], create=True)
        path = self.root/'registration/000001.json.gz'
        original = path.read_bytes()
        store.register(self.root, self.p, attempts, create=True)
        self.assertEqual(original, path.read_bytes())
        self.assertEqual(archive.read(self.root/'registration/000002.json.gz')['previous'], first)
        for key in ('study', 'reference', 'warm', 'salt', 'engine', 'actor_temperature'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'digest'):
                store.register(self.root, dict(self.p, **{key: 'changed'}), attempts, create=True)
        changed = deepcopy(attempts)
        changed[0]['dev'][1]['reverse'] = True
        with self.assertRaisesRegex(ValueError, 'digest'):
            store.register(self.root, self.p, changed, create=True)
        with self.assertRaisesRegex(ValueError, 'shrinking'):
            store.register(self.root, self.p, attempts[:1], create=True)

    def test_exclusive_output(self):
        for name in ('pi-ppo.json.gz', 'protocol.json.gz', 'g-run.json.gz', '.git', 'pi-ppo-resume.json.gz'):
            parent = self.root/name.split('.')[0] if name != '.git' else self.root/'checkout'
            parent.mkdir()
            (parent/name).touch()
            with self.assertRaises(ValueError):
                store.output(parent/'missing'/'out', create=True)
            self.assertFalse((parent/'missing').exists())
        for out in (self.root, self.root/'input', self.root/'input'/'sub', Path.cwd()/'out'):
            with self.assertRaises(ValueError):
                store.output(out, self.root/'input')
        with _locked(self.root, 'busy'), self.assertRaisesRegex(ValueError, 'busy'):
            store.output(self.root/'new', create=True)
        alias = self.root/'alias'
        alias.symlink_to(self.root/'input')
        with self.assertRaises(ValueError):
            store.output(alias, create=True)

    def test_native_queue_refuses_low_memory_before_spawn(self):
        jobs = plan.schedules(self.p, 1)[0]['train']
        budget = cli.Budget(self.root, cli.Limits())
        queue = collect.Dispatch(self.root, self.actors, jobs, {}, budget, set())
        with patch.object(guard, 'memory', return_value=0), patch.object(guard, 'cpu_slots', return_value=2), \
                patch.object(queue, '_start', side_effect=AssertionError('unexpected worker')), \
                self.assertRaisesRegex(guard.Paused, 'low-memory'):
            queue.run()
        self.assertEqual(archive.read(queue.attempt/'run.json.gz')['todo'], list(range(1, 13)))

    def test_interrupted_game_reuses_bound_tape_and_only_writes_missing_parts(self):
        job = plan.schedules(self.p, 1)[0]['train'][0]
        opts = dict(fixture.PUBLIC, period=15, stream=1, tasks=['ppo'], gamma=1, lam=.95)
        a = self.actors
        archive.write(self.root/'schedule.json.gz', dict(jobs=[job], entries=a.entries, settings=opts,
                                                         engine=a.engine, pool=a.identity))
        folder = parents._folder(self.root, a, job, opts)
        s, doc, inputs = fixture.parent(a, job, opts)
        archive.write(folder/'evidence.json.gz', doc)
        calls = []

        def recorded(actors, job, options, expected):
            self.assertEqual(expected, doc['snapshot']['body']['tape'])
            calls.append(job['seed'])
            return dict(s), doc, inputs

        with patch.object(collect, '_play', recorded), patch.object(archive, 'write', wraps=archive.write) as writes:
            result = collect._publish(self.root, a, job, opts)
            self.assertTrue(result['recovery'])
            self.assertEqual([c.args[0].name for c in writes.call_args_list], list(collect.PARTS[1:]))
            with self.assertRaisesRegex(ValueError, 'already published'):
                collect._publish(self.root, a, job, opts)
            self.assertEqual(calls, [job['seed']])
        _, receipt = parents._check(self.root, a, job, opts)
        self.assertEqual(digest(receipt), result['receipt'])

    def test_two_zero_contrast_rounds_resume_without_publication_or_update(self):
        learner = load_learner(self.enterContext(ExitStack()))
        self.enterContext(patch.object(learner, 'fit', side_effect=AssertionError('optimizer forbidden')))
        self.enterContext(patch.object(parents, '_one', side_effect=AssertionError('no simulator')))
        self.enterContext(patch.object(collect, '_play', side_effect=AssertionError('no simulator')))
        done = []

        original = collect.Dispatch.run

        def published(i, job, qualification):
            self.assertEqual(qualification['position'], i)
            self.assertNotIn(job['seed'], done)
            done.append(job['seed'])
            if len(done) == 4:
                raise KeyboardInterrupt

        def handwrite(dispatch):
            dispatch.worker = partial(fixture.worker, dispatch.root, self.p, dispatch.opts)
            dispatch.publish = published
            original(dispatch)

        # Keep this fixture independent of the test volume's free capacity.
        self.enterContext(patch.object(self.ex.budget, 'room', return_value=True))
        self.enterContext(patch('pi_parallel.runner.POLL', .01))
        with patch.object(collect.Dispatch, 'run', handwrite):
            with self.assertRaises(KeyboardInterrupt):
                self.ex.execute('run', 1)
            first = self.ex.execute('run', 1)
            self.assertEqual(first['status'], 'held')
            report = self.ex.execute('run', 3)
        self.assertEqual(first['rounds'], report['rounds'][:1])
        self.assertEqual((len(done), report['status'], report['updates']), (24, 'stopped', 0))
        self.assertEqual(report['next_behavior'], fixture.KEY)
        self.assertIsNone(report['next_checkpoint'])
        self.assertFalse((self.root/'round-000003').exists())
        self.assertEqual([r['contrast_misses'] for r in report['rounds']], [1, 2])
        self.assertEqual(report['rounds'][1]['decision'], 'stop-no-outcome-contrast')
        self.assertFalse(list(self.root.glob('round-*/fit/final.json.gz')))
        with patch.object(archive, 'write', side_effect=AssertionError('duplicate publication')), \
                patch.object(collect.Dispatch, 'run', side_effect=AssertionError('recollection')):
            for action in ('run', 'verify'):
                self.assertEqual(report, self.ex.execute(action, 3))
            with self.assertRaisesRegex(ValueError, 'stopped study'):
                self.ex.execute('run', 4)
            (self.root/'round-000002/review.json.gz').rename(self.root/'round-000002/damaged')
            with self.assertRaisesRegex(ValueError, 'gap in review chain'):
                self.ex.execute('run', 3)


if __name__ == '__main__':
    unittest.main()
