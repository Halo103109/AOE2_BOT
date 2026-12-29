"""Public handwritten frames and optional CPU forwards. No session, fit, scripts or real checkpoints."""
from contextlib import redirect_stdout
from dataclasses import dataclass
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from four_net import __main__ as cli, collect, curriculum, evidence, opponents, plan, runtime
from joint_review import sources, visible
from pi_match import contract
from pi_ppo import parents
from tests.test_joint_review import PROFILE, pins, sample
from training.loop import actions, archive, identity, observation, representation, trace
from training.loop.protocol import digest, sealed, unseal
from training.loop.splits import partition


def registration(**extra):
    return plan.protocol(dict(plan.read(plan.DEFAULT), **extra))


def invoke(*args):
    with redirect_stdout(StringIO()) as out:
        code = cli.main(list(map(str, args)))
    return code, unseal(json.loads(out.getvalue()))


class Registration(unittest.TestCase):
    def test_default_only_plans_and_missing_approvals_block_before_torch(self):
        with patch.object(collect, 'play', side_effect=AssertionError), patch.object(runtime.producer, 'runtime') as rt:
            code, report = invoke('plan')
            self.assertEqual((code, report['status']), (0, 'PLAN_ONLY'))
            p = report['manifest']
            self.assertEqual(digest(p), report['plan'])
            self.assertEqual(p['joint']['blocked_heads'], ['g', 'q', 'v'])
            self.assertEqual(p['scripts']['official']['version'], '188329')
            self.assertEqual(p['missing_hosts'], ['official'])
            self.assertFalse(p['automatic_progression'])
            self.assertEqual(p['terminal']['unresolved'], None)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'inputs'
                path.write_text('{}')
                out = Path(tmp)/'study'
                code, error = invoke('sample', '--inputs', path, '--manifest', digest(p), '--out', out)
                self.assertEqual((code, error['status']), (3, 'BLOCKED'))
                self.assertIn('host approval', error['reason'])
                self.assertFalse(out.exists())
            rt.assert_not_called()

    def test_pin_changes_and_disjoint_schedules(self):
        p = registration()
        self.assertEqual(p, registration())
        self.assertEqual(p['profile'], contract.ORDERED_PROFILE)
        self.assertEqual(p['warm'], contract.MODELS['warm'])
        self.assertEqual(p['budget']['games'], dict(train=8, dev=8, test=4))
        full = registration(heads=pins(), workers=2, families=32)
        self.assertEqual(full['joint']['blocked_heads'], [])
        self.assertNotEqual(digest(p), digest(full))
        seen = set()
        for stage in plan.STAGES:
            salt, seeds, jobs = plan.schedule(p, stage, 0, 32)
            for split, group in jobs.items():
                self.assertTrue(seen.isdisjoint(seeds[split]))
                seen.update(seeds[split])
                for j in group:
                    self.assertEqual(partition(j['family'], salt), split)
                    self.assertIn(j['seed'], seeds[split])
                    self.assertEqual(j['seat'], 2 if split == 'test' else 1)
            self.assertEqual(len(jobs['test']), 64*len({j['opponent'] for j in jobs['test']}))
        self.assertTrue(seen.isdisjoint(sum(plan.schedule(p, 'self', 3, 256)[1].values(), [])))

    def test_closed_configuration_and_budget(self):
        for change in [dict(heads={'q': ['x']*4}), dict(workers=5), dict(families=0), dict(families=257),
                       dict(cohort=True), dict(batch=True), dict(stage='teachers'), dict(stage='pressure'),
                       dict(stage='self', prior=digest('x')), dict(hosts={'pressure': digest('x')}),
                       dict(reward='use-g'), dict(controller='use-q')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                registration(**change)
        self.assertEqual(runtime.observers(registration(), {})[0], (None, None))
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            runtime.observers(registration(), dict(q_report=Path('unregistered')))

    def test_bound_manifest_cannot_resume_with_changed_budget(self):
        with TemporaryDirectory() as tmp:
            root, p = Path(tmp), registration()
            cli.producer._prepare(root, p, True)
            cli.producer._prepare(root, p, False)
            with self.assertRaisesRegex(ValueError, 'digest'):
                cli.producer._prepare(root, registration(batch=64), True)


class Teacher(unittest.TestCase):
    def test_only_independently_pinned_host_with_exact_runtime(self):
        info = dict(name='official', engine=digest('engine'), package=digest('package'),
                    seats={'2': dict(xs=True)}, difficulty='extreme')
        receipt = dict(schema='ab.loop.host.v1', binding=digest(info), engine=info['engine'], identity=info,
                       runtime=info['engine'], package=info['package'], scopes=['castle-push'], difficulty='extreme',
                       per='passed', xs='passed', unsupported=[], fallbacks=[],
                       observation_audit=digest('obs'), command_trace=digest('cmd'), real_comparison=digest('de'))
        def check(r, pin=None):
            return opponents.approved(info, Path('unused'), sealed(r), pin or digest(r))
        self.assertEqual(check(receipt).receipt, receipt)
        with self.assertRaises(ValueError):
            check(receipt, digest('unapproved'))
        for change in [dict(identity=dict(info, name='pressure')), dict(difficulty='hardest'), dict(xs='absent'),
                       dict(engine=digest('other')), dict(runtime=digest('other')), dict(scopes=['other']),
                       dict(package=digest('other')), dict(fallbacks=['governor']), dict(unsupported=['site'])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(dict(receipt, **change))

    def test_script_receives_only_own_actual_receipts_once(self):
        agent = Mock(awaiting=6)
        agent.acknowledge.side_effect = lambda *args: setattr(agent, 'awaiting', None)
        report = dict(passes=1, helpers=0, approximate=[], program=digest('p'), default_reads=0,
                      trace=digest('trace'), steps=5, xs_calls=1, blocked=0)
        machine = Mock(agent=agent)
        machine.report.return_value = report
        session = Mock()
        session.receipts.return_value = ['local-ack']
        run = NS(agents={2: (machine, None)}, session=session)
        proof = dict(scans=0, acknowledged=0, steps=0, xs_calls=0, blocked=0, program=digest('p'))
        collect.settle(run, 2, 6, proof)
        session.receipts.assert_called_once_with(2)
        agent.acknowledge.assert_called_once_with(6, ['local-ack'])
        self.assertEqual((proof['scans'], proof['steps'], proof['acknowledged']), (1, 5, 1))
        with self.assertRaisesRegex(ValueError, 'did not scan'):
            collect.settle(run, 2, 6, proof)
        agent.awaiting = 12
        report.update(passes=2, approximate=['shortcut'])
        with self.assertRaisesRegex(ValueError, 'fallback'):
            collect.settle(run, 2, 12, proof)


class Forecasts(unittest.TestCase):
    def test_advice_does_not_override_draw_or_see_the_other_seat(self):
        _, _, s, doc = sample()
        other, own = doc['decisions']
        actor = NS(sha256=digest('actor'))
        own.update(behavior=actor.sha256)
        job = dict(seat=1, seed=1, split='dev', family=own['family'])
        pi = [1.]+[0.]*39
        q = [0. if k == 0 else 1. if k in (6, 7) else None for k in range(40)]
        def audit():
            return evidence.advice(doc['decisions'], job, s['match'], actor, 'v', 'q')
        with patch.object(visible, 'forward', return_value=(pi, [.2, .3, .4, .1], q)) as forward:
            first, = audit()
            self.assertEqual((first['pi'], first['action'], first['support']), (0, 6, 'unmeasured'))
            self.assertIsNone(first['q'][1])
            other['state'] = {'referee': 'secret'}
            self.assertEqual(audit(), [first])
            self.assertEqual(set(forward.call_args.args[0]), {'state', 'mask'})
            for change in [dict(behavior='other'), dict(seed=0), dict(state=dict(own['state'], global_view=True)),
                           dict(mask=[True]*40), dict(id=digest('bad')), dict(action=7)]:
                with self.subTest(change=change), patch.dict(own, change), self.assertRaises(ValueError):
                    audit()
            self.assertEqual(forward.call_count, 2)

    @unittest.skipUnless(find_spec('torch'), 'optional CPU Torch')
    def test_real_frozen_policy_value_and_q_no_random_heads(self):
        from training.loop.rich import Structured
        models = []
        for i, phase in enumerate(('clone', 'value', 'q')):
            spec = Structured(64, [], seed=i).export(contract.REFERENCE, phases=[phase])
            models.append(sources.frozen(spec, phase, digest(spec)))
            with self.assertRaises(ValueError):
                sources.frozen(spec, phase, digest('unapproved'))
        actor = evidence.Policy(models[0])
        _, _, _, doc = sample()
        row = doc['decisions'][1]
        calls = []
        def hook(net, args, kwargs):
            self.assertEqual(set(args[0][0]), {'state', 'mask'})
            calls.append(kwargs['phase'])
        for model in models:
            model.net.register_forward_pre_hook(hook, with_kwargs=True)
        z = actor.infer(row['x'], row['mask'], state=row['state'])
        self.assertEqual(set(z), {'pi', 'critic'})
        result = visible.decision(dict(state=row['state'], mask=row['mask']), actor, *models[1:])
        self.assertEqual(result['distribution'], digest(z['pi']))
        self.assertEqual(calls, ['ppo', 'clone', 'value', 'q'])
        self.assertEqual(len(result['v']), 4)
        self.assertEqual([i for i, score in enumerate(result['q']) if score is not None], [0, 6, 7])
        with self.assertRaises(ValueError):
            actor.infer(row['x'], row['mask'], state=dict(row['state'], truth=1))


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = registration(families=40, hosts={'official': digest('approval')})
        cls.candidate = digest('frozen')
        cls.plan['bindings'] = dict(official=digest('verified'))

    def results(self, p):
        return [dict(job=j, source='sim', status='win', winners=[2], ending='conquest', engine=p['engine'],
                     actor=self.candidate, opponent_id=p['bindings'][j['opponent']], subject=dict(target='win'))
                for j in p['jobs']['test']]

    def test_exactly_95_and_timeout_never_count_as_wins(self):
        p, rows = self.plan, self.results(self.plan)
        for r in rows[:4]:
            r.update(ending='score', subject=dict(target='unresolved'))
        a = curriculum.evaluate(p, rows, self.candidate)
        self.assertEqual(a, curriculum.evaluate(p, rows, self.candidate))
        self.assertEqual(a['hold'], ['official/threshold'])
        stats = a['by_opponent']['official']
        self.assertEqual((stats['families'], stats['games'], stats['counts']['timeout']), (40, 80, 4))
        self.assertEqual(stats['win_rate'], .95)
        self.assertLess(stats['ci95'][0], .95)
        rows[3] = self.results(p)[3]
        self.assertEqual(curriculum.evaluate(p, rows, self.candidate)['status'], 'REVIEW_ONLY')
        rows[0].update(status='failure')
        self.assertEqual(curriculum.evaluate(p, rows, self.candidate)['hold'], ['official/execution-failure'])

    def test_both_teachers_individually_and_old_stage(self):
        p = registration(stage='teachers', families=40, prior=digest('prior'),
                         hosts={k: digest([k, 'approval']) for k in plan.SCRIPT})
        p['bindings'] = {k: digest(k) for k in plan.SCRIPT}
        rows = self.results(p)
        for name in plan.SCRIPT:
            bad = [r for r in rows if r['job']['opponent'] == name][:4 if name == 'official' else 8]
            for r in bad:
                r.update(winners=[1], subject=dict(target='loss'))
        report = curriculum.evaluate(p, rows, self.candidate)
        self.assertCountEqual(report['hold'], [k+'/threshold' for k in plan.SCRIPT])

    def test_unpaired_foreign_or_relabelled_rows_rejected(self):
        p = self.plan
        for change in [dict(actor=p['warm']), dict(source='synthetic'), dict(engine=digest('other')),
                       dict(opponent_id=digest('fake')), dict(job=p['jobs']['train'][0])]:
            rows = self.results(p)
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                curriculum.evaluate(p, rows, self.candidate)
        with self.assertRaises(ValueError):
            curriculum.evaluate(p, rows[1:], self.candidate)

    def test_small_slate_and_failures(self):
        p = registration(hosts={'official': digest('approval')})
        p['bindings'] = self.plan['bindings']
        rows = self.results(p)
        self.assertEqual(curriculum.evaluate(p, rows, self.candidate)['hold'], ['official/small-sample'])
        rows[0].update(status='draw', ending='conquest', subject=dict(target='draw'), winners=[])
        rows[1].update(status='timeout', ending='timeout', subject=dict(target='unresolved'), winners=[])
        rows[2].update(status='failure', error='ScriptError')
        result = collect.Failed(rows[:3], 1).details
        self.assertEqual(result['pending'], 1)
        self.assertEqual(result['counts'], dict(win=0, loss=0, draw=1, timeout=1, failure=1))

    def test_prior_evaluation_chain_and_opponent_pin(self):
        p = self.plan
        model = dict(phases=['clone', 'ppo'], reference=p['reference'], fixture=True)
        candidate = digest(model)
        rows = [dict(s, actor=candidate) for s in self.results(p)]
        state = dict(model=model, finished=True, kl_stop=False, plan=dict(initial=p['warm'], phase='ppo'))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = archive.write(root/'pi-ppo.json.gz', p)
            checkpoint = archive.write(root/'fit/final.json.gz', state)
            fit = archive.write(root/'fit.json.gz', dict(checkpoint=checkpoint, candidate=candidate,
                                                        behavior=p['warm'], hold=[]))
            review = archive.write(root/'dev/review.json.gz', dict(protocol=protocol, fit=fit,
                                                                   candidate=candidate, hold=[]))
            archive.write(root/'test/results.json.gz', rows)
            report = curriculum.evaluate(p, rows, candidate)
            pin = archive.write(root/'evaluation.json.gz', dict(report, review=review))
            current = registration(stage='teachers', prior=pin, hosts=dict(official=digest('approval'),
                                   immortal=digest('I'), rehoboam=digest('R')))
            current['bindings'] = dict(p['bindings'], immortal=digest('i'), rehoboam=digest('r'))
            self.assertEqual(curriculum.prior(root, pin, 'official', current)[0], model)
            for expected, stage, target in [(digest('other'), 'official', current), (pin, 'teachers', current),
                    (pin, 'official', dict(current, bindings=dict(official=digest('fake')))),
                    (pin, 'official', dict(current, seeds=p['seeds']))]:
                with self.assertRaises(ValueError):
                    curriculum.prior(root, expected, stage, target)

    def test_self_play_keeps_history_and_retests_old_stages(self):
        p = registration(stage='self', prior=digest('teacher pass'), history=digest('official pass'),
                         hosts={k: digest([k, 'approval']) for k in plan.SCRIPT})
        p['bindings'] = {k: digest(k) for k in plan.SCRIPT}
        p['history_model'] = digest('history')
        self.assertEqual({j['opponent'] for j in p['jobs']['train']}, {'history'})
        rows = self.results(dict(p, bindings=dict(p['bindings'], history=p['history_model'])))
        result = curriculum.evaluate(p, rows, self.candidate)
        self.assertEqual(set(result['by_opponent']), {'history', *plan.SCRIPT})
        self.assertIsNone(result['by_opponent']['history']['strict_percent'])
        self.assertEqual(result['status'], 'held')


@dataclass
class Receipt:
    actor: int
    verb: str
    accepted: bool
    reason: str


def parent_fixture(p):
    """Hands a real Ledger two receipts and one engine-style queued event, without starting a game."""
    job = p['jobs']['dev'][0]
    actor, foe, program = map(digest, ('actor', 'external', 'program'))
    entries = dict(behavior=dict(controller=dict(kind='network', sha256=actor), strategy='balanced'),
                   official=dict(controller=dict(kind='external', sha256=foe), strategy='balanced'))
    output = dict(pi=[1. if k == 6 else 0. for k in range(40)], critic=.25)
    model = NS(sha256=actor, infer=lambda *args, **kw: output)
    host = NS(receipt=dict(identity=dict(seats={'2': dict(program=program)})))
    actors = NS(engine=p['engine'], entries=entries, models={actor: model}, identity=digest('pool'), hosts={foe: host})
    profile = json.loads(PROFILE)
    options = dict(tasks=[], period=15, stream=0, source='sim', **profile)
    spec = dict(mode='match', seed=job['seed'], reverse=job['reverse'], interval=3, **profile,
                config=dict(job['case']['game'], strategies=['balanced', 'balanced']))
    body = dict(version=identity.VERSION, action_schema=actions.ACTIONS_ID, observation=observation.SCHEMA,
                structured=representation.SCHEMA_ID, period=15, source='sim', players={
                    str(i): entries[k]['controller'] for i, k in enumerate(job['actors'], 1)},
                specification=json.dumps(spec), family=job['family'], salt=job['salt'], engine=p['engine'])
    match = identity.match(body)
    row = sample()[3]['decisions'][1]
    buy = dict(actor=3, verb='train', item='archer')
    refuse = dict(actor=4, verb='train', item='archer')
    move = dict(actor=7, verb='move')
    row.update(id=digest([match, 1, 0, 0]), family=job['family'], seed=job['seed'], match=match, probability=1.,
               issued=[buy, refuse], behavior=actor, outputs=output, waiting=False)
    ledger, view = trace.Ledger([]), NS(tick=0, own=[])
    common = dict(overridden=[], override_causes=[], rally=None)
    ledger.submit(1, row['id'], view, dict(row, **common),
                  [Receipt(3, 'train', True, ''), Receipt(4, 'train', False, 'resources')])
    ledger.submit(2, None, view, dict(suggested=None, action=None, issued=[move], **common),
                  [Receipt(7, 'move', True, '')])
    cost = [0, 25, 45, 0]
    ledger.observe(ledger.rows, [dict(event='queued', tick=0, actor=3, item='archer', cost=cost)], [])
    body.update(branch=match, session=digest('session'), execution=digest([ledger.rows, ledger.jobs]),
                tape=[dict(ticks=6, forced={}, decisions=digest([row]))])
    doc = dict(snapshot=sealed(body), decisions=[row], execution=ledger.rows, jobs=ledger.jobs,
               script=dict(seat=2, program=program, trace=digest('script-trace'), steps=5, acknowledged=1, scans=1))
    s = dict(job=job, source='sim', status='win', winners=[1], ending='conquest', engine=p['engine'],
             subject=dict(target='win', decisions=1, accepted_trace=digest([[0, buy]]),
                          paid_trace=digest([[0, 3, 'archer', 'train', cost]])),
             opponent=dict(target='loss', decisions=0, accepted_trace=digest([[0, move]]), paid_trace=digest([])),
             pool=actors.identity, actor=actor, opponent_id=foe, match=match, hash=body['session'],
             seconds=3, recording=digest({}), evidence=digest(doc))
    return s, doc, actors, options


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = registration()

    def test_no_external_menu_and_no_payment_for_refusal(self):
        s, doc, actors, options = parent_fixture(self.plan)
        rec = evidence.check(doc, s, {}, actors, options)
        self.assertEqual(rec['subject'], dict(issued=2, accepted=1, rejected=dict(resources=1),
                                               gross_paid=1, cancelled=0))
        self.assertEqual(rec['refused_lines'], 1)
        for part, change in [(doc['jobs'][1], dict(paid=0)), (doc['jobs'][0], dict(cost=None)),
                             (doc['script'], dict(program=digest('other'))), (doc['script'], dict(scans=0)),
                             (s, dict(actor=digest('other'))), (doc['decisions'][0], dict(action=1))]:
            with self.subTest(change=change), patch.dict(part, change), self.assertRaises((TypeError, ValueError)):
                body = dict(doc['snapshot']['body'], execution=digest([doc['execution'], doc['jobs']]))
                evidence.check(dict(doc, snapshot=sealed(body)), s, {}, actors, options)

    def test_completed_position_rechecked_without_dispatch(self):
        s, doc, actors, opts = parent_fixture(self.plan)
        with TemporaryDirectory() as tmp, patch.object(collect, 'dispatch') as dispatch, \
                patch.object(visible, 'forward', return_value=(doc['decisions'][0]['outputs']['pi'], None, None)):
            root = Path(tmp)
            folder = parents._folder(root, actors, s['job'], opts)
            s.update(artifact=folder.name)
            for name, body in [('summary', s), ('evidence', doc), ('recording', {})]:
                archive.write(folder/(name+'.json.gz'), body)
            args = root, actors, [s['job']], opts, Mock(), (None, None)
            first = collect.collect(*args, create=True)
            self.assertEqual(collect.collect(*args, create=False), first)
            self.assertEqual(collect.collect(*args, create=True), first)
            dispatch.assert_not_called()
            with self.assertRaises(ValueError):
                collect.collect(root, actors, [s['job']], dict(opts, stream=1), Mock(), (None, None), create=False)

    def test_prior_failure_cannot_be_replaced_by_another_seed(self):
        s, _, actors, opts = parent_fixture(self.plan)
        with TemporaryDirectory() as tmp, patch.object(collect, 'dispatch') as dispatch:
            root = Path(tmp)
            folder = parents._folder(root, actors, s['job'], opts)
            archive.write(folder/'failure.json.gz', dict(job=s['job'], pool=actors.identity,
                                                         status='failure', error='ScriptError'))
            with self.assertRaises(collect.Failed) as err:
                collect.collect(root, actors, self.plan['jobs']['dev'], opts, Mock(), (None, None), create=True)
            self.assertEqual(err.exception.details['pending'], 7)
            self.assertEqual(err.exception.details['counts']['failure'], 1)
            dispatch.assert_not_called()


class Stages(unittest.TestCase):
    def test_development_and_explicit_frozen_evaluation_use_separate_pools(self):
        # No simulation or optimizer call. Exercise the actual stage orchestration
        # over empty readers with a pre-verified native sample and fit receipt.
        p = registration(hosts={'official': digest('approval')})
        p['bindings'] = dict(official=digest('opponent'))
        warm, newer = dict(initial=True), dict(candidate=True)
        p['warm'] = digest(warm)
        actor = digest(newer)
        study = NS(engine=p['engine'], reference=p['reference'], rules={}, book={}, limits=None)
        ex = runtime.Experiment(p, study, warm, None, {}, (None, None))
        ds = NS(index=dict(chunks=[]))
        pools = []
        def participants(**models):
            pools.append(sorted(models))
            return NS(engine=p['engine'])
        ex.actors = participants
        def collect_records(root, pool, jobs, opts, budget, heads, *, create):
            split = jobs[0]['split']
            self.assertTrue(all(j['split'] == split for j in jobs))
            self.assertEqual(opts['tasks'], ['ppo'] if split == 'train' else [])
            if split == 'test':
                self.assertEqual(pools[-1], ['candidate'])
                return [dict(job=j, source='sim', engine=p['engine'], actor=actor, opponent_id=digest('opponent'),
                             status='win', ending='conquest', winners=[2], subject=dict(target='win')) for j in jobs], []
            return [], []
        fit = dict(status='fitted', candidate=actor, hold=[], policy_change=dict(changed=1))
        with TemporaryDirectory() as tmp, patch.object(collect, 'collect', side_effect=collect_records), \
                patch.object(runtime.stages, '_samples', return_value=(ds, dict(source='sim'))), \
                patch.object(runtime.shards, 'dataset_id', return_value='index'), \
                patch.object(runtime.strata, 'report', return_value={}), \
                patch.object(runtime.cycle.Cycle, '_fit', return_value=(dict(model=newer), fit)) as native, \
                patch.object(runtime.cycle, '_audit', return_value=dict(hold=[])):
            root = Path(tmp)
            (root/'datasets/ppo').mkdir(parents=True)
            (root/'datasets/ppo/index.json.gz').touch()
            self.assertEqual(ex.execute('sample', root, Mock(), None)['status'], 'sampled')
            native.assert_not_called()
            self.assertEqual(ex.execute('audit', root, Mock(), None)['status'], 'audited')
            self.assertNotIn(['candidate'], pools)
            with self.assertRaisesRegex(ValueError, 'frozen candidate'):
                ex.execute('evaluate', root, Mock(), p['warm'])
            self.assertNotIn(['candidate'], pools)
            report = ex.execute('evaluate', root, Mock(), actor)
            self.assertEqual(report['hold'], ['official/small-sample'])
            with patch.object(archive, 'write', side_effect=AssertionError):
                self.assertEqual(ex.execute('verify', root, Mock(), None), report)
            self.assertFalse(any(call.kwargs['create'] for call in native.call_args_list))

    def test_guard_stops_before_short_fixture(self):
        with patch.object(cli.Budget, 'room', side_effect=cli.guard.Paused('low-memory')), \
                patch.object(runtime, 'fixture') as run:
            code, report = invoke('fixture', '--engine', 'unused')
            self.assertEqual((code, report['status'], report['reason']), (3, 'BLOCKED', 'low-memory'))
            run.assert_not_called()
