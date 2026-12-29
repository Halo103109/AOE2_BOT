"""Public handwritten frames and optional CPU forwards. No session, fit, scripts or real checkpoints."""
from contextlib import redirect_stdout
from copy import deepcopy
import multiprocessing
import os
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from four_net import __main__ as cli, collect, curriculum, evidence, opponents, plan, referee, runtime, standard, terminal
from joint_review import sources, visible
from pi_match import contract
from pi_ppo import parents
from tests.test_joint_review import PROFILE, pins, sample
from training.loop import actions, archive, identity, observation, representation, trace
from training.loop.protocol import digest, sealed, unseal
from training.loop.splits import partition
from training.referee_data import replay, schema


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
        with self.assertRaisesRegex(ValueError, 'four verified'):
            runtime.observers(registration(), {})
        models, status = runtime.observers(registration(), {}, pi_only=True)
        self.assertEqual(models, (None, None, None))
        self.assertEqual(status['mode'], 'pi-only-research')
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
    candidate = digest('frozen')

    @classmethod
    def setUpClass(cls):
        cls.plan = registration(families=40, hosts={'official': digest('approval')})
        cls.plan['bindings'] = dict(official=digest('verified'))

    @classmethod
    def results(cls, p):
        return [dict(job=j, source='sim', status='win', winners=[2], ending='conquest', engine=p['engine'],
                     actor=cls.candidate, opponent_id=p['bindings'][j['opponent']], subject=dict(target='win'))
                for j in p['jobs']['test']]

    def test_exactly_95_and_timeout_never_count_as_wins(self):
        p, rows = self.plan, self.results(self.plan)
        for r in rows[:4]:
            r.update(ending='score', subject=dict(target='unresolved'))
        a = curriculum.statistics(p, rows, self.candidate)
        self.assertEqual(a, curriculum.statistics(p, rows, self.candidate))
        self.assertEqual(a['hold'], ['official/threshold'])
        stats = a['by_opponent']['official']
        self.assertEqual((stats['families'], stats['games'], stats['counts']['timeout']), (40, 80, 4))
        self.assertEqual(stats['win_rate'], .95)
        self.assertLess(stats['ci95'][0], .95)
        rows[3] = self.results(p)[3]
        self.assertFalse(curriculum.statistics(p, rows, self.candidate)['hold'])
        with self.assertRaisesRegex(ValueError, 'four verified'):
            curriculum.evaluate(p, rows, self.candidate)
        rows[0].update(status='failure')
        self.assertEqual(curriculum.statistics(p, rows, self.candidate)['hold'], ['official/execution-failure'])

    def test_both_teachers_individually_and_old_stage(self):
        p = registration(stage='teachers', families=40, prior=digest('prior'),
                         hosts={k: digest([k, 'approval']) for k in plan.SCRIPT})
        p['bindings'] = {k: digest(k) for k in plan.SCRIPT}
        rows = self.results(p)
        for name in plan.SCRIPT:
            bad = [r for r in rows if r['job']['opponent'] == name][:4 if name == 'official' else 8]
            for r in bad:
                r.update(winners=[1], subject=dict(target='loss'))
        report = curriculum.statistics(p, rows, self.candidate)
        self.assertCountEqual(report['hold'], [k+'/threshold' for k in plan.SCRIPT])

    def test_unpaired_foreign_or_relabelled_rows_rejected(self):
        p = self.plan
        rows = self.results(p)
        rows[-1] = rows[0]
        with self.assertRaisesRegex(ValueError, 'slate'):
            curriculum.statistics(p, rows, self.candidate)
        for change in [dict(actor=p['warm']), dict(source='synthetic'), dict(engine=digest('other')),
                       dict(opponent_id=digest('fake')), dict(job=p['jobs']['train'][0])]:
            rows = self.results(p)
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                curriculum.statistics(p, rows, self.candidate)
        with self.assertRaises(ValueError):
            curriculum.statistics(p, rows[1:], self.candidate)

    def test_small_slate_and_failures(self):
        p = registration(hosts={'official': digest('approval')})
        p['bindings'] = self.plan['bindings']
        rows = self.results(p)
        self.assertEqual(curriculum.statistics(p, rows, self.candidate)['hold'], ['official/small-sample'])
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
            report = dict(curriculum.statistics(p, rows, candidate), candidate=candidate,
                          protocol=protocol, results=digest(rows), status='REVIEW_ONLY', promotion=True)
            pin = archive.write(root/'evaluation.json.gz', dict(report, review=review))
            current = registration(stage='teachers', prior=pin, hosts=dict(official=digest('approval'),
                                   immortal=digest('I'), rehoboam=digest('R')))
            current['bindings'] = dict(p['bindings'], immortal=digest('i'), rehoboam=digest('r'))
            with self.assertRaisesRegex(ValueError, 'diagnostic'):
                curriculum.prior(root, pin, 'official', current)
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
        result = curriculum.statistics(p, rows, self.candidate)
        self.assertEqual(set(result['by_opponent']), {'history', *plan.SCRIPT})
        self.assertIsNone(result['by_opponent']['history']['strict_percent'])
        self.assertIn('history/small-sample', result['hold'])
        self.assertNotIn('status', result)


@dataclass
class Receipt:
    actor: int
    verb: str
    accepted: bool
    reason: str


def parent_fixture(p, limit_s=None):
    """Hands a real Ledger two receipts and one engine-style queued event, without starting a game."""
    job = deepcopy(p['jobs']['dev'][0])
    if limit_s is not None:
        job['case']['game']['limit_s'] = limit_s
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
    last = dict(ticks=6, state=digest('world'))
    body.update(branch=match, session=digest('session'), execution=digest([ledger.rows, ledger.jobs]),
                tape=[dict(ticks=6, frame=digest(last), forced={}, decisions=digest([row]))])
    doc = dict(snapshot=sealed(body), decisions=[row], execution=ledger.rows, jobs=ledger.jobs,
               script=dict(seat=2, program=program, trace=digest('script-trace'), steps=5, acknowledged=1, scans=1))
    game = job['case']['game']
    players = [dict(side=i, civ='generic', age=3, stock=game['stock'], population_cap=60, techs=[],
                    controller=dict(type=c['kind'], version=replay.controller_version(c, 'balanced')))
               for i, c in enumerate(body['players'].values(), 1)]
    context = dict(map=dict(width=48, height=48), players=players,
                   rules=dict(hz=2, limit_s=game['limit_s'], victory='conquest', at_time_limit='timeout',
                              fingerprint=schema.PIN_V4['rules']))
    doc.update(terminal=dict(snapshot=doc['snapshot']['sha256'], session=body['session'], world=last['state'],
                             match=match, tick=6, context=context, frame=last,
                             end=dict(status='win', winners=[1], reason='conquest')), global_frames=[])
    doc['snapshot'] = terminal.attach(doc['snapshot'], doc['terminal'], [])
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
                body = dict(terminal.native(doc)['body'], execution=digest([doc['execution'], doc['jobs']]))
                changed = dict(doc, snapshot=sealed(body))
                changed['terminal'] = dict(doc['terminal'], snapshot=changed['snapshot']['sha256'])
                changed['snapshot'] = terminal.attach(changed['snapshot'], changed['terminal'], [])
                evidence.check(changed, dict(s, evidence=digest(changed)), {}, actors, options)

    def test_resealed_summary_cannot_change_a_fixed_trajectory(self):
        s, doc, actors, opts = parent_fixture(self.plan)
        for status, cause, winners, a, b in [
            ('win', 'score', [1], 'unresolved', 'unresolved'), ('timeout', 'timeout', [], 'unresolved', 'unresolved'),
            ('win', 'conquest', [2], 'loss', 'win'), ('win', 'conquest', [1], 'win', 'draw'),
            ('win', 'resign', [1], 'win', 'loss'), ('draw', 'conquest', [], 'draw', 'draw')]:
            bad = dict(s, status=status, ending=cause, winners=winners, subject=dict(s['subject'], target=a),
                       opponent=dict(s['opponent'], target=b))
            with self.subTest(cause=cause, winners=winners), self.assertRaises(ValueError):
                evidence.check(doc, unseal(sealed(bad)), {}, actors, opts)
        changed = deepcopy(doc)
        changed['terminal']['end']['winners'] = [2]
        bad = dict(s, winners=[2], subject=dict(s['subject'], target='loss'),
                   opponent=dict(s['opponent'], target='win'), evidence=digest(changed))
        with self.assertRaisesRegex(ValueError, 'final tape'):
            evidence.check(changed, bad, {}, actors, opts)
        for change in [dict(tick=5), dict(session=digest('another')), dict(frame=dict(ticks=6)),
                       dict(world=''), dict(snapshot=digest('older'))]:
            changed = dict(doc, terminal=dict(doc['terminal'], **change))
            with self.assertRaises(ValueError):
                evidence.check(changed, dict(s, evidence=digest(changed)), {}, actors, opts)

    def test_clock_must_reach_the_registered_limit(self):
        s, doc, actors, opts = parent_fixture(self.plan)
        s.update(status='timeout', winners=[], ending='timeout')
        s['subject']['target'] = s['opponent']['target'] = 'unresolved'
        native = terminal.native(doc)
        final = doc['terminal']
        final.update(end=dict(status='timeout', reason='timeout', winners=[]))
        doc['snapshot'] = terminal.attach(native, final, [])
        with self.assertRaisesRegex(ValueError, 'clock ending'):
            evidence.check(doc, dict(s, evidence=digest(doc)), {}, actors, opts)
        s, doc, actors, opts = parent_fixture(self.plan, limit_s=3)
        native = terminal.native(doc)
        for status, reason, display, winners in [('timeout', 'timeout', 'timeout', []),
                                                  ('win', 'score', 'score', [1]), ('draw', 'time', 'draw', [])]:
            s.update(status=status, winners=winners, ending=reason)
            s['subject']['target'] = s['opponent']['target'] = 'unresolved'
            final = doc['terminal']
            final['context']['rules']['at_time_limit'] = display
            final.update(end=dict(status=status, reason=reason, winners=winners))
            doc['snapshot'] = terminal.attach(native, final, [])
            result = evidence.check(doc, dict(s, evidence=digest(doc)), {}, actors, opts)
            self.assertEqual(result['result'], 'unresolved')
            self.assertEqual(curriculum.counts([s])['timeout'], 1)

    def test_nonstandard_parent_still_reads_three_original_files(self):
        s, doc, actors, opts = parent_fixture(self.plan)
        with TemporaryDirectory() as tmp:
            folder = parents._folder(Path(tmp), actors, s['job'], opts)
            s['artifact'] = folder.name
            archive.write(folder/'evidence.json.gz', doc)
            archive.write(folder/'recording.json.gz', {})
            archive.write(folder/'summary.json.gz', s)
            with patch.object(archive, 'write', side_effect=AssertionError):
                row, _, receipt = collect._read(folder, s['job'], actors, opts, digest(s))
            self.assertEqual(receipt['summary'], digest(row))

    def test_missing_game_or_duplicate_is_never_resumed_as_complete(self):
        s, doc, actors, opts = parent_fixture(self.plan)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = parents._folder(root, actors, s['job'], opts)
            archive.write(folder/'receipt.json.gz', dict(summary=digest(s)))
            for create in (True, False):
                with self.assertRaisesRegex(ValueError, 'lost completed'):
                    collect.collect(root, actors, [s['job']], opts, Mock(), None, create=create)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                collect.collect(root, actors, [s['job']]*2, opts, Mock(), None, create=True)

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
            with self.assertRaisesRegex(ValueError, 'four verified'):
                ex.execute('evaluate', root, Mock(), actor)
            self.assertNotIn(['candidate'], pools)
            with patch.object(archive, 'write', side_effect=AssertionError):
                self.assertEqual(ex.execute('verify', root, Mock(), None)['status'], 'audited')
            (root/'test').mkdir()
            with self.assertRaisesRegex(ValueError, 'incomplete independent'):
                ex.execute('verify', root, Mock(), None)
            self.assertFalse(any(call.kwargs['create'] for call in native.call_args_list))

    def test_guard_stops_before_short_fixture(self):
        with patch.object(cli.Budget, 'room', side_effect=cli.guard.Paused('low-memory')), \
                patch.object(runtime, 'fixture') as run:
            code, report = invoke('fixture', '--engine', 'unused')
            self.assertEqual((code, report['status'], report['reason']), (3, 'BLOCKED', 'low-memory'))
            run.assert_not_called()


def _import_in_child(factory, pipe):
    """No engine required. The payload must unpickle before this function can run."""
    from tools import teacher_audit, teacher_library
    with pipe:
        pipe.send((os.getppid(), os.getpid(), factory.identity, teacher_library.__file__, teacher_audit.__file__))


class Spawn(unittest.TestCase):
    def test_factory_import_with_conflicting_top_level_tools(self):
        ctx = multiprocessing.get_context('spawn')
        with TemporaryDirectory() as folder:
            Path(folder, 'tools.py').write_text("raise ImportError('foreign tools imported')\n")
            sys.path.insert(0, folder)
            try:
                for n in (1, 2):
                    workers = []
                    for i in range(n):
                        reader, writer = ctx.Pipe(False)
                        factory = opponents.Factory(None, dict(name='public-fixture', ordinal=i))
                        child = ctx.Process(target=_import_in_child, args=(factory, writer))
                        child.start()
                        writer.close()
                        workers.append((child, reader, factory))
                    for child, reader, factory in workers:
                        child.join(30)
                        self.assertEqual(child.exitcode, 0)
                        with reader:
                            parent, pid, identity, library, audit = reader.recv()
                        self.assertEqual((parent, pid, identity), (os.getpid(), child.pid, factory.identity))
                        for path in (library, audit):
                            self.assertEqual(Path(path).resolve().parent, plan.ROOT/'tools')
            finally:
                sys.path.pop(0)


class Boundaries(unittest.TestCase):
    def test_missing_blocked_or_foreign_heads_never_admit_summary_wins(self):
        p = registration(families=32, hosts=dict(official=digest('approval')))
        p['bindings'] = dict(official=digest('verified'))
        rows = Scoring.results(p)
        self.assertEqual(len(rows), 64)
        self.assertFalse(curriculum.statistics(p, rows, Scoring.candidate)['hold'])
        with self.assertRaises(ValueError):
            curriculum.evaluate(p, rows, Scoring.candidate)
        p = registration(families=32, heads=pins(), hosts=p['config']['hosts'])
        curriculum.domain(p)
        for change in [dict(domain='standard'), dict(engine=digest('other')), dict(promotion=True),
                       dict(profile=digest('other')), dict(roles=dict(plan.ROLES, q='control'))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                curriculum.domain(dict(p, **change))
        for role in ('pi', 'v', 'q', 'g', 'new_game_g'):
            status = dict(mode='four-net', pi='VERIFIED', v='VISIBLE_ESTIMATE', q='READ_ONLY', g='POST_HOC_ONLY',
                          new_game_g='AWAITING_FRAMES', reward_from_g=False, review=digest('review'),
                          models={k: v['model'] for k, v in p['joint']['pins'].items()})
            status[role] = 'BLOCKED'
            with self.subTest(role=role), self.assertRaises(ValueError):
                curriculum.evaluate(dict(p, heads=status), rows, Scoring.candidate)
        with self.assertRaises(ValueError):
            runtime.observers(p, {}, pi_only=True)

    def test_public_invalid_weights_and_no_loose_archive(self):
        p = registration(heads=pins())
        synthetic = dict(view='history', architecture='shared', binding=dict(synthetic=True))
        with self.assertRaisesRegex(ValueError, 'invalid G identity'):
            referee.Referee(synthetic, dict(model=digest(synthetic)), {})
        for phase in ('value', 'q'):
            wrong = dict(schema='ab.loop.structured.v2', width=64, reference=digest('other'),
                         phases=[phase], tensors={})
            with self.assertRaises(ValueError):
                sources.frozen(wrong, phase, digest(wrong))
        with TemporaryDirectory() as folder:
            path = Path(folder)/'untrained.json'
            path.write_text('{"schema":"ab.loop.structured.v2","tensors":{}}')
            with self.assertRaises((ValueError, KeyError, OSError)):
                sources.value(path, p['joint'], None)
            with self.assertRaises((ValueError, KeyError, OSError)):
                sources.policy(path, p['joint']['pins']['pi'])

    def global_rows(self):
        p = registration()
        s, doc, _, _ = parent_fixture(p)
        job = s['job'] = p['jobs']['test'][0]
        body = terminal.native(doc)['body']
        spec = dict(json.loads(body['specification']), seed=job['seed'], reverse=job['reverse'])
        body.update(family=job['family'], salt=job['salt'], specification=json.dumps(spec))
        body['players']['1'], body['players']['2'] = body['players']['2'], body['players']['1']
        players = doc['terminal']['context']['players']
        players[0]['controller'], players[1]['controller'] = players[1]['controller'], players[0]['controller']
        s['subject'], s['opponent'] = s['opponent'], s['subject']
        s['match'] = body['branch'] = identity.match(identity.header(body))
        raw = sealed(body)
        doc['terminal'].update(snapshot=raw['sha256'], match=s['match'])
        n = len(schema.V4.names)
        grid = [[[0]*schema.GRID for _ in range(schema.GRID)] for _ in schema.V4.channels]
        players = [dict(side=k, values=[0.]*n, mask=[0]*n, grid=grid, grid_mask=grid) for k in (1, 2)]
        frame = dict(match_id=s['match'], family=s['job']['family'], split='test', tick=0, hz=2,
                     sample_reason='opening', players=players, context=doc['terminal']['context'])
        doc['global_frames'] = [frame]
        doc['snapshot'] = terminal.attach(raw, doc['terminal'], [frame])
        return s, doc, frame

    def test_global_rows_are_post_hoc_only_and_bound_to_test_game(self):
        s, doc, frame = self.global_rows()
        players = frame['players']
        terminal.check_frames(doc, s)
        if find_spec('numpy'):
            batch = referee.examples(doc, s)
            self.assertEqual(batch.target.tolist(), [-1])
            self.assertEqual(batch.meta[0]['sides'], (1, 2))
        for changed in [[], [frame, frame], [dict(frame, tick=6)], [dict(frame, split='dev')],
                        [dict(frame, match_id=digest('old'))], [dict(frame, players=players[::-1])],
                        [dict(frame, label='win')]]:
            with self.assertRaises(ValueError):
                terminal.check_frames(dict(doc, global_frames=changed), s)


    def g_inputs(self):
        s, doc, _ = self.global_rows()
        batch = referee.examples(doc, s)
        def scale(n):
            return dict(mean=[0.]*n, std=[1.]*n, seen=[True]*n, low=[0.]*n, high=[1.]*n)
        n, c = len(schema.V4.names), len(schema.V4.channels)
        vocab = dict(shared=[[k, [v]] for k, v in batch.shared[0].items()],
                     own=[[k, sorted({p[k] for p in batch.own[0]})] for k in batch.own[0][0]])
        spec = dict(names=list(schema.V4.names), channels=list(schema.V4.channels), excluded=[False]*n,
                    trend=[False]*n, grid_trend=[False]*c, values=scale(n), grid=scale(c), vocab=vocab)
        return batch, spec

    @unittest.skipUnless(find_spec('numpy'), 'optional NumPy')
    def test_unknown_controller_and_old_dev_cannot_get_a_new_forecast(self):
        batch, spec = self.g_inputs()
        batch.own[0][1]['controller.version'] = digest('unseen')
        rows, support, probs = referee.predict_frames(batch, spec, None, 1.)
        self.assertIsNone(probs)
        self.assertEqual(support, ['unsupported'])
        self.assertIsNone(rows[0]['probs'])
        batch.meta[0]['split'] = 'dev'
        with self.assertRaisesRegex(ValueError, 'unlabeled'):
            referee.predict_frames(batch, spec, None, 1.)

    @unittest.skipUnless(find_spec('torch') and find_spec('numpy'), 'optional CPU Torch and NumPy')
    def test_untrained_g_forward_does_not_grant_artifact_acceptance(self):
        from training.referee_value import inputs, model
        batch, spec = self.g_inputs()
        net = model.Referee(inputs.sizes(spec), architecture='shared', width=8, seed=23).eval()
        rows, support, probs = referee.predict_frames(batch, spec, net, 1.)
        self.assertEqual(support, ['ok'])
        self.assertEqual(rows[0]['probs'], probs.tolist()[0])
        self.assertAlmostEqual(sum(rows[0]['probs']), 1.)
        loose = model.export(net, view='history', width=8, seed=23, spec=spec,
                             binding=dict(synthetic=True), trained={})
        with self.assertRaises(ValueError):
            referee.Referee(loose, dict(model=digest(loose)), {})


class StandardLand(unittest.TestCase):
    def test_no_implicit_standard_or_castle_transfer(self):
        code, result = invoke('standard-check')
        self.assertEqual((code, result['status']), (3, 'BLOCKED'))
        p = result['manifest']
        self.assertFalse(p['original_game'] or p['promotion'])
        self.assertIn('hosts.official', p['missing'])
        self.assertIn('calibration', p['missing'])
        self.assertEqual(p['cases'][0]['game']['ages'], [1, 1])
        self.assertEqual(p['cases'][0]['game']['cap'], 200)
        self.assertEqual(p['scripts']['official']['scope'], 'standard-land-1v1')
        self.assertTrue(set(sum(p['seeds'].values(), [])).isdisjoint(sum(registration()['seeds'].values(), [])))
        cfg = plan.read(standard.DEFAULT)
        for change in [dict(case=registration()['cases'][0]), dict(profile=contract.ORDERED_PROFILE),
                       dict(reference=contract.REFERENCE), dict(heads=dict(pi=contract.MODELS['warm'])),
                       dict(hosts=dict(proxy=digest('proxy')))]:
            with self.assertRaises(ValueError):
                standard.registration(dict(cfg, **change))

    def test_branch_observed_and_paid_completed_behavior_required(self):
        game = plan.read(standard.DEFAULT)['case']['game']
        programs = dict(program=digest('primary'), hardest_control=digest('control'))
        identity = dict(seats={'1': programs})
        def scan(level, program):
            branch = dict(site=digest('site'), test='difficulty-extreme', tick=2,
                          observed=level, taken=level == 'extreme')
            return dict(program=program, seat=1, opening=digest('position'), branch=branch, trace=digest(level),
                        scans=10, acknowledged=10, helpers=[], approximations=[])
        issued = [dict(actor=1, verb='gather'), dict(actor=2, verb='train', item='villager')]
        job = dict(owner=1, actor=2, tick=0, item='villager', verb='train', accepted=True, paid=0,
                   completed=50, cancelled=None, cost=[50, 0, 0, 0], produced='villager')
        probe = dict(seat=1, opening=digest('position'), extreme=scan('extreme', programs['program']),
                     hardest=scan('hardest', programs['hardest_control']),
                     jobs=[job], totals=dict(delivered=[10, 0, 0, 0]),
                     execution=[dict(tick=0, seat=1, issued=issued, receipts=[dict(x, accepted=True) for x in issued])])
        self.assertEqual(standard.behavior(probe, identity, 1, game)['produced'], ['villager'])
        for part, change in [(probe['hardest']['branch'], dict(taken=True)),
                             (probe['extreme']['branch'], dict(observed='hardest')),
                             (probe['hardest'], dict(trace=probe['extreme']['trace'])),
                             (probe['totals'], dict(delivered=[0]*4)), (job, dict(paid=None)),
                             (job, dict(cancelled=10)), (job, dict(completed=None)),
                             (probe['execution'][0]['receipts'][0], dict(accepted=False))]:
            with self.subTest(change=change), patch.dict(part, change), self.assertRaises(ValueError):
                standard.behavior(probe, identity, 1, game)
