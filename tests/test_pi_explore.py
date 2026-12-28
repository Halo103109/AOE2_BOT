"""Hand-written decisions, receipts and terminal summaries. Never step a game or fit a model."""
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from math import inf, log
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from pi_explore import __main__ as cli, audit, evidence, fit, plan, policy, trial
from pi_ppo import __main__ as producer, parents, update
from pi_ppo_4628 import bridge, registration as reg
from training.loop import archive, league, predict, runner
from training.loop.representation import TABLES
from training.loop.protocol import digest, unseal
from training.loop.splits import partition
from training.open_parallel.guard import Paused

from test_loop_credit import MASK, X, seat_state
from test_loop_pool import synthetic_summaries
from test_loop_stages import load_learner


def registration():
    return plan.protocol('cpu', 8, 1)


class Contract(unittest.TestCase):
    def test_plan_pins_the_budget_and_crosses_every_foe(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(cli.main(['plan', '--workers', '1', '--batch', '8']), 0)
        config = unseal(json.loads(out.getvalue()))['registration']
        self.assertEqual(config, registration())
        self.assertEqual(config['engine'], reg.ENGINE)
        self.assertEqual(config['terminal'], dict(win=1, loss=-1, draw=0, unresolved=None))
        self.assertFalse(config['formal_admission'] or config['champion_registration'])
        self.assertEqual(config['attempts'], 1)
        self.assertEqual(config['evaluation']['shared_clock'], 600)
        train, dev = (config['openings'][k] for k in ('train', 'dev'))
        self.assertEqual(len(set(train+dev)), 12)
        self.assertEqual(train, [2810000, 2810001, 2810005, 2810008, 2810010, 2810012, 2810013, 2810015])
        self.assertEqual(dev, [2810339, 2810449, 2810498, 2811268])
        self.assertEqual(config['gates']['run'], 'sample')
        self.assertTrue(all(plan.FIRST <= k < reg.FIRST for k in train+dev))
        for name, temp in [('control', 1.), ('explore', 2.)]:
            arm = config['arms'][name]
            self.assertEqual(arm['actor_temperature'], temp)
            self.assertEqual([j['seed'] for j in arm['jobs']], train)
            self.assertEqual(Counter((j['opponent'], j['reverse']) for j in arm['jobs']),
                             {(foe, side): 2 for foe in config['opponents'] for side in (True, False)})
            for job in arm['jobs'] + config['audit']:
                self.assertEqual(job['split'], partition(job['family'], arm['salt']))
        self.assertEqual(len(config['audit']), 48)
        self.assertEqual({(j['seed'], j['opponent'], j['reverse'], j['subject']) for j in config['audit']},
                         {(s, f, m, a) for s in dev for f in config['opponents'] for m in (True, False)
                          for a in ('control', 'warm', 'explore')})

    def test_no_bypass_of_registration_paths_or_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = registration()
            producer._prepare(root, cfg, True)
            archive.write(root/'evaluation.json.gz', {})
            self.assertEqual(bridge.output(root), root)
            for k in ('schema', 'arms', 'audit', 'exploration', 'learner'):
                with self.subTest(key=k), self.assertRaisesRegex(ValueError, 'digest'):
                    producer._prepare(root, dict(cfg, **{k: 'changed'}), True)
            with self.assertRaisesRegex(ValueError, 'separate'):
                bridge.output(root/'new', create=True)
            self.assertFalse((root/'new').exists())
            with patch.object(producer, 'runtime', return_value='fixture'), \
                    patch.object(cli.probe, 'check', return_value=(None, None)), \
                    patch.object(bridge, 'bind', return_value=({}, cfg)), \
                    patch.object(cli.Budget, 'room', side_effect=Paused('low-memory')), \
                    patch.object(trial, 'execute') as run, redirect_stdout(StringIO()):
                rc = cli.main(['run', '--engine', 'e', '--profile', 'p', '--result', 'r', '--out', tmp])
                self.assertEqual(rc, 3)
                run.assert_not_called()
        for batch, workers in ((257, 1), (8, 0), (8, 5)):
            with self.assertRaises(ValueError):
                plan.protocol('cpu', batch, workers)


class Sampling(unittest.TestCase):
    def test_masked_high_confidence_and_native_seeded_draws(self):
        class Vector(list):
            def __truediv__(self, value):
                return [v/value for v in self]

        mask = [i in (0, 4) for i in range(predict.N)]
        raw = dict(logits=Vector([8. if i == 0 else 0. if ok else -inf for i, ok in enumerate(mask)]),
                   critic=-.7)
        view, menu = NS(owner=1), NS(mask=mask, options=[0, 4])

        def draw(temp, sample):
            z = policy.ActorTemperature(temp)(NS(name='actor'), None, raw)
            self.assertEqual(z['critic'], -.7)
            pi = predict.softmax(z['logits'], mask)
            model = NS(infer=lambda *a, **kw: dict(pi=pi, critic=z['critic']))
            cfg = dict(kind='network', sample=sample, stream=1)
            return [runner._choice(cfg, model, X, view, menu, i, 2810000, None) for i in range(512)]

        base, hot = draw(1, True), draw(2, True)
        self.assertEqual(hot, draw(2, True))
        self.assertEqual([sum(a == 4 for a, _, _ in arm) for arm in (base, hot)], [0, 8])
        for a, p, out in hot:
            self.assertIn(a, (0, 4))
            self.assertEqual(p, out['pi'][a])
            self.assertEqual(out['pi'][1], 0)
        self.assertEqual({(a, p) for t in (1., 2.) for a, p, _ in draw(t, False)}, {(0, 1.)})
        for temp in (0, -1, inf, float('nan'), True):
            with self.assertRaises(ValueError):
                policy.ActorTemperature(temp)

    def test_ratio_kl_and_singleton(self):
        p, q = [.8, .2]+[0.]*(predict.N-2), [.7, .3]+[0.]*(predict.N-2)
        unit = [1.]+[0.]*(predict.N-1)
        rows = [dict(id='a', action=1, mask=MASK, probability=.2, distribution=p),
                dict(id='b', action=0, mask=[bool(v) for v in unit], probability=1., distribution=unit)]
        start = [('a', p, 1.), ('b', unit, 1.)]
        end = [('a', q, 1.5), ('b', unit, 1.)]
        kl = .8*log(.8/.7)+.2*log(.2/.3)
        cfg = NS(max_kl=.02, clip=.2, device='cpu')

        def check():
            return policy.comparison(rows, (start, 0.), (end, kl), cfg, [dict(decision_kl=kl)], True)
        result = check()
        self.assertEqual(result['positions'], 1)
        self.assertEqual(result['final_ratio']['outside_clip'], 1)
        self.assertEqual(result['top_changes'], 0)
        for bad in (dict(probability=.3), dict(mask=MASK[:-1]), dict(mask=[True]*predict.N),
                    dict(distribution=[.79, .2, .01]+p[3:])):
            with patch.dict(rows[0], bad), self.assertRaises(ValueError):
                check()
        for group, value in ((start, .999), (end, 1.)):
            old = group[0]
            group[0] = (*old[:2], value)
            with self.assertRaisesRegex(ValueError, 'ratio'):
                check()
            group[0] = old
        with patch.object(cfg, 'max_kl', 1.), self.assertRaisesRegex(ValueError, 'KL'):
            check()

    def test_non_top_wait_receives_a_later_charge_and_a_refusal(self):
        order = dict(actor=4, verb='train', item='archer')
        cost = [0, 25, 45, 0]
        seat = seat_state()
        seat['choices'][1] = 6
        columns, tags = seat['tables']['options'][1]
        flag = TABLES['options'].columns.index('waiting_for_site')
        columns[flag] = 1.
        tags[:2] = ['archer_full', 'base']
        info = dict(seat=1, action=6, permission='accepted', mask=[i in (0, 6) for i in range(predict.N)],
                    tick=0, issued=[], suggested=6, waiting=True, mandate='archer_full')
        d = dict(info, id='choice', forced=False, probability=.2, state=seat, counter=0,
                 outputs=dict(pi=[.8]+[0.]*5+[.2]+[0.]*(predict.N-7)))
        doc = dict(decisions=[d], execution=[dict(info, decision='choice', receipts=[], jobs=[])], jobs=[])
        job = dict(seat=1, family='one', opponent='pressure', reverse=False, subject='behavior')
        s = dict(job=job, seconds=15, economy=None, ending='timeout', status='timeout', winners=[],
                 subject=dict(decisions=1, target='unresolved'))
        for i, accepted in enumerate((True, False, True)):
            tick = 3+i*3
            rec = dict(actor=4, verb='train', accepted=accepted, reason=None if accepted else 'stock')
            doc['execution'].append(dict(seat=1, decision='choice', suggested=None, action=6, tick=tick,
                                         permission='period', waiting=False,
                                         issued=[order], receipts=[rec], jobs=[i]))
            doc['jobs'].append(dict(rec, id=i, item='archer', order=0, tick=tick, decision='choice', owner=1,
                                    paid=tick if accepted else None, cost=cost if accepted else None, completed=None))
        s['subject'].update(accepted_trace=digest([[t, order] for t in (3, 9)]),
                            paid_trace=digest([[t, 4, 'archer', 'train', cost] for t in (3, 9)]))
        receipt = parents.execution(doc, s)
        with patch.object(evidence.proof, 'evidence', return_value=({}, doc)):
            report = evidence.diagnostics(None, None, [s], [receipt], sample=True, budget=Mock())
            self.assertEqual(report['non_top_rate'], 1)
            self.assertEqual(report['games'][0]['refused_lines'], 1)
            g = report['games'][0]
            self.assertEqual(g['non_top_lines'], dict(issued=3, accepted=2, paid=2, completed=0))
            self.assertEqual(g['non_top_paid_counters'], [0])
            self.assertEqual(g['policy_lines'], g['non_top_lines'])
            self.assertEqual(g['non_top_accepted_decisions'], 1)
            self.assertEqual(g['non_top_extra_payments'], 1)
            self.assertEqual(g['non_top_waiting_paid'], 1)
            self.assertEqual(report['support']['non_top_paid_decisions'], dict(count=1, families=1))
            self.assertEqual(report['non_top_actions'], {'6': 1})
            with self.assertRaisesRegex(ValueError, 'propensity'):
                evidence.diagnostics(None, None, [s], [receipt], sample=False, budget=Mock())
        for bad in (dict(paid=None), dict(actor=5), dict(decision='other'), dict(cost=[0]*4)):
            with patch.dict(doc['jobs'][0], bad), self.assertRaises(ValueError):
                evidence.payments(doc, s, set())
        columns[flag] = 0.
        with self.assertRaisesRegex(ValueError, 'waiting'):
            evidence.payments(doc, s, {'choice'})

        # The same payments on a base mandate must never unlock exploration.
        for record in (d, doc['execution'][0]):
            record.update(action=0, suggested=0, waiting=False, mandate='delegate')
        seat['tables']['options'][0][1][:2] = ['base', 'base']
        for row, j in zip(doc['execution'][1:], doc['jobs'], strict=True):
            row.update(action=None, permission='delegate', decision=None)
            j['decision'] = None
        delegated = evidence.payments(doc, s, {'choice'})
        self.assertEqual(delegated['delegated_lines']['paid'], 2)
        self.assertEqual(delegated['non_top_delegated'], 1)
        self.assertEqual(delegated['non_top_lines']['paid'], 0)
        self.assertEqual(delegated['non_top_waiting'], 0)

    def test_greedy_gate_compares_three_actors_on_the_same_row(self):
        rows = [dict(x=X, state=i, mask=MASK, family='shared') for i in range(3)]
        # Only the third position differs from both controls.
        models = dict(warm=[0, 1, 0], control=[1, 0, 0], explore=[1, 1, 1])

        def actor(choices):
            def infer(x, mask, state):
                return dict(pi=[float(i == choices[state]) for i in range(predict.N)])
            return NS(infer=infer)

        with patch.object(predict, 'Frozen', actor):
            self.assertEqual(policy.greedy_comparison(models, rows, Mock()),
                             dict(positions=3, vs_warm=2, vs_control=2, vs_both=1, changed_families=1))


@unittest.skipUnless(find_spec('torch'), 'optional CPU forward check')
class Forward(unittest.TestCase):
    def test_structured_scorer_objective_and_native_kl_use_one_distribution(self):
        import torch
        from training.loop import learner, rich
        torch.set_num_threads(1)
        state = seat_state()
        state['tables']['options'][1][0][0] = 1.
        spec = rich.Structured(8, [], seed=0).export(digest('fixture'), phases=['clone'], temperature=3.)
        key = digest(spec)
        raw, hot = rich.StructuredScorer(spec), rich.StructuredScorer(spec)
        policy.ActorTemperature(2.).attach(hot.net)
        base, sampled = (m.infer(X, MASK, state=state) for m in (raw, hot))
        self.assertEqual({k: v for k, v in base.items() if k != 'pi'},
                         {k: v for k, v in sampled.items() if k != 'pi'})
        self.assertNotEqual(base['pi'], sampled['pi'])
        self.assertEqual(predict.policy_choice(base, MASK), predict.policy_choice(sampled, MASK))
        self.assertEqual(sampled['pi'][2:], [0.]*(predict.N-2))
        self.assertEqual(digest(spec), key)
        r = dict(id='fixture', state=state, x=X, mask=MASK, action=1, value=sampled['critic'], weight=1.,
                 distribution=sampled['pi'], probability=sampled['pi'][1], advantage=1., **{'return': 0.})
        cfg = learner.Fit(epochs=1, batch=2, seed=7, width=8)
        origin = policy.score(spec, [r], cfg, 2., origin=True)
        same = policy.score(spec, [r], cfg, 2., origin=False)
        change = policy.comparison([r], origin, same, cfg, [dict(decision_kl=same[1])], False)
        self.assertLess(change['max_origin_ratio_error'], 1.e-6)
        self.assertLess(change['decision_kl'], 1.e-6)
        self.assertEqual(change['changed'], 0)
        with torch.no_grad():
            h = -sum(v*log(v) for v in sampled['pi'] if v)
            loss = hot.net.objective('ppo', [r], entropy=.01, critic=.5)
            self.assertAlmostEqual(loss.item(), -1-.01*h+.5*sampled['critic']**2, places=5)
        with self.assertRaisesRegex(ValueError, 'ratio|behavior'):
            policy.score(spec, [r], cfg, 1., origin=True)
        with self.assertRaisesRegex(ValueError, 'behavior'):
            policy.score(spec, [dict(r, value=10.)], cfg, 2., origin=True)


def matrix(config):
    pool = NS(identity=digest('pool'), engine=reg.ENGINE)
    rows = synthetic_summaries(pool, config['audit'])
    for row in rows:
        job = row['job']
        # Charge and acceptance traces can differ despite identical outcomes.
        row['hash'] = digest(job['subject'])
        row['subject'].update(accepted_trace=row['hash'], paid_trace=digest('same'))
        row.update(seconds=720, economy=dict(second=600, workers=25, income=100+int(job['subject']=='explore'),
                                             military=4, losses=0, completed=1))
    return rows


def candidates():
    results = {name: dict(model=dict(name=name), curve=[dict(grad_norm_max=.1)], kl_stop=False)
               for name in plan.ARMS}
    fits = {k: dict(hold=[], candidate=digest(v['model']), policy_change=dict(changed=1))
            for k, v in results.items()}
    return fits, results


def sample_fixture(name, paid=2, changes=2):
    n = paid if name == 'explore' else 0
    games = [dict(family=str(i), choices=[0, int(i < changes and name == 'explore')],
                  non_top_paid_counters=[1] if i < n else []) for i in range(8)]
    coverage = dict(non_top_rate=n/16, non_top=n, multi=16, mean_entropy=.2 if name == 'explore' else .1,
                    mean_top=.9, games=games, support=dict(non_top_paid_decisions=dict(count=n)),
                    starts=[dict(top=0, mass=.9, selected=0, legal=2)]*8)
    return dict(coverage=coverage, behavior=digest('fixture'), stream=1, outcomes=dict(hold=[], unresolved=0),
                receipts=[dict(opening=digest(i), refused_lines=0) for i in range(8)])


class Balance(unittest.TestCase):
    def test_natural_and_censored_counts_and_balanced_clock(self):
        config, (fits, results) = registration(), candidates()
        rows = matrix(config)
        limits = league.Limits(draws=100)
        rows[2].update(status='draw', winners=[], ending='time')
        rows[2]['subject']['target'] = 'unresolved'
        rows[2]['economy'] = None
        rows[5].update(status='draw', winners=[], ending='conquest')
        rows[5]['subject']['target'] = 'draw'
        rows[-1]['economy']['second'] = 601
        report = audit.summarize(config, rows, fits, results, limits)
        self.assertEqual((report['families'], report['pairs']), (4, 16))
        self.assertFalse(report['strength_established'])
        self.assertEqual(report['by_opponent']['explore']['pressure'], dict(win=0, draw=1, loss=6, unresolved=1))
        direct = report['comparisons']['explore-control']
        self.assertEqual(direct['economy']['complete_families'], 2)
        self.assertEqual(direct['economy']['delta']['income'], 1)
        paired = direct['paired']
        self.assertEqual(paired['effect']['accepted_changed'], 16)
        self.assertEqual(paired['effect']['production_changed'], 0)
        self.assertEqual(paired['outcomes']['pessimistic']['families'], 4)
        self.assertEqual(paired['outcomes']['pessimistic']['delta'], .5/16)
        self.assertEqual(paired['outcomes']['optimistic']['delta'], 1.5/16)
        for bad in (rows[:-1], rows+[rows[-1]], [rows[0], *rows[:-1]]):
            with self.assertRaises(ValueError):
                audit.summarize(config, bad, fits, results, limits)
        rows[2]['subject']['target'] = 'draw'
        with self.assertRaisesRegex(ValueError, 'terminal'):
            audit.summarize(config, rows, fits, results, limits)

    def test_incomplete_or_poor_fit_never_selects_a_favorable_subset(self):
        fits, results = candidates()
        fits['explore']['hold'] = ['policy-shift']
        config = registration()
        def sample(*args):
            return (), sample_fixture(args[-2])

        with TemporaryDirectory() as tmp, patch.object(trial, '_sample', sample), \
                patch.object(fit, 'fit', side_effect=[(results[n], fits[n]) for n in plan.ARMS]), \
                patch.object(parents, 'collect') as collect:
            args = Path(tmp), None, None, config, None
            trial.execute(*args, 'sample')
            report = trial.execute(*args, 'fit')
            self.assertEqual(report['hold'], ['explore/policy-shift'])
            collect.assert_not_called()

    def test_entropy_delegation_one_family_and_identical_draws_stop_before_fit(self):
        config = registration()
        for paid, changes, count, why in [(0, 0, 0, 'no-non-top-decision'),
                                           (0, 0, 8, 'no-non-delegated-non-top-payment'),
                                           (2, 1, 2, 'too-few-changed-paid-families'),
                                           (8, 0, 8, 'too-few-changed-paid-families')]:
            def sample(*args):
                name = args[-2]
                item = sample_fixture(name, paid, changes)
                if name == 'explore':
                    item['coverage']['non_top'] = count
                return (), item

            with self.subTest(why=why), TemporaryDirectory() as tmp, patch.object(trial, '_sample', sample), \
                    patch.object(fit, 'fit') as optimize, patch.object(parents, 'collect') as collect:
                args = Path(tmp), None, None, config, None
                for stage in ('run', 'fit', 'audit', 'verify'):
                    report = trial.execute(*args, stage)
                    self.assertEqual(report['status'], 'held')
                    self.assertEqual(report['hold'], ['explore/'+why])
                optimize.assert_not_called()
                collect.assert_not_called()
                self.assertFalse((Path(tmp)/'fitting.json.gz').exists())

    def test_distinct_model_hashes_but_same_greedy_decisions_stop_before_audit(self):
        fits, results = candidates()
        row = dict(x=X, state=seat_state(), mask=MASK, family='opening')

        def sample(*args):
            return (None, None, dict(rows=[row]), None), sample_fixture(args[-2])

        def actor(spec):
            p = .7 if spec['name'] == 'explore' else .8
            return NS(infer=lambda *a, **kw: dict(pi=[p, 1-p]+[0.]*(predict.N-2)))

        with TemporaryDirectory() as tmp, patch.object(trial, '_sample', sample), \
                patch.object(predict, 'Frozen', actor), patch.object(parents, 'collect') as collect, \
                patch.object(fit, 'fit', side_effect=[(results[n], fits[n]) for n in plan.ARMS]*3):
            args = Path(tmp), None, dict(name='warm'), registration(), Mock()
            self.assertEqual(trial.execute(*args, 'run')['stage'], 'sample')
            with self.assertRaisesRegex(ValueError, 'fit both arms first'):
                trial.execute(*args, 'audit')
            for stage in ('fit', 'audit', 'verify'):
                report = trial.execute(*args, stage)
                self.assertEqual(report['greedy']['vs_both'], 0)
                self.assertEqual(report['hold'], ['explore/no-distinct-greedy-choice'])
            collect.assert_not_called()


class Recovery(unittest.TestCase):
    def test_incomplete_epoch_chain_rechecks_kl_and_restores_the_bound_state(self):
        from test_loop_stages import weights
        with ExitStack() as stack:
            learner = load_learner(stack)
            cfg = learner.Fit(epochs=3, batch=2, seed=17, width=8)
            root = Path(stack.enter_context(TemporaryDirectory()))
            initial = weights(reg.REFERENCE)
            c = NS(initial=initial, previous=None, behavior=digest(initial), temperature=2., step=1,
                   outcomes=dict(hold=[]), refused=0, sample=digest('explore-sample'),
                   fit=root/'fit.json.gz', final=root/'fit/final.json.gz')
            ex = NS(_settings=lambda *args: cfg, budget=Mock())
            p = [.5, .5]+[0.]*(predict.N-2)
            rows = [dict(id=i, advantage=i, weight=1., action=1, mask=MASK, probability=.5, distribution=p)
                    for i in (-1, 1)]
            ds = dict(reference=reg.REFERENCE, task='ppo', rows=rows)
            stats = dict(samples=2)
            state = dict(plan=learner.protocol(ds, cfg, initial), counts=stats, epoch=1, updates=1,
                         optimizer=[dict(step=1)], curve=[dict(epoch=1, updates=1, decision_kl=.01)],
                         model=dict(initial, phases=['clone', 'ppo']), sample=c.sample, actor_temperature=2.,
                         finished=False, kl_stop=False)
            key = archive.write(c.final.parent/'epoch-000001.json.gz', state)
            seal = archive.write(c.final.parent/'saved-000001.json.gz',
                                 dict(previous=None, state=key, epoch=1, sample=c.sample))
            scored = [(r['id'], p, 1.) for r in rows]
            stack.enter_context(patch.object(learner, 'prepare', return_value=stats))
            stack.enter_context(patch.object(update, '_validate'))
            score = stack.enter_context(patch.object(fit, 'score', return_value=(scored, 0.)))
            resume = stack.enter_context(patch.object(fit, '_optimize', side_effect=InterruptedError))
            with self.assertRaisesRegex(ValueError, 'KL mismatch'):
                fit.fit(ex, c, ds, stats, create=True)
            resume.assert_not_called()
            score.side_effect = [(scored, 0.), (scored, .01)]
            with self.assertRaises(InterruptedError):
                fit.fit(ex, c, ds, stats, create=True)
            self.assertEqual(resume.call_args.args[-2:], (state, seal))
            self.assertFalse(c.final.exists() or c.fit.exists())

    def test_final_epoch_orphan_and_cross_sampler_rejection(self):
        """Hand-written finished state, real native epoch receipts, no optimizer."""
        from test_loop_stages import weights
        with ExitStack() as stack:
            learner = load_learner(stack)
            cfg = learner.Fit(epochs=1, batch=2, seed=17, width=8)
            root = Path(stack.enter_context(TemporaryDirectory()))
            initial = weights(reg.REFERENCE)
            c = NS(initial=initial, previous=None, behavior=digest(initial), temperature=2., step=1,
                   outcomes=dict(hold=[]), refused=0, sample=digest('explore-sample'),
                   fit=root/'fit.json.gz', final=root/'fit/final.json.gz')
            ex = NS(_settings=lambda *args: cfg, budget=Mock())
            ds = dict(reference=reg.REFERENCE, task='ppo', rows=[dict(advantage=a, weight=1.) for a in (1., -1.)])
            stats = dict(samples=2)
            model = dict(initial, phases=['clone', 'ppo'])
            state = dict(plan=learner.protocol(ds, cfg, initial), counts=stats, model=model, epoch=1, updates=1,
                         optimizer=[dict(step=1)], curve=[dict(epoch=1, updates=1, decision_kl=.01, grad_norm_max=.1)],
                         actor_temperature=2., sample=c.sample, finished=True, kl_stop=False)
            archive.write(c.final.parent/'epoch-000001.json.gz', state)
            mark = c.final.parent/'saved-000001.json.gz'
            stack.enter_context(patch.object(learner, 'prepare', return_value=stats))
            stack.enter_context(patch.object(update, '_validate'))
            stack.enter_context(patch.object(fit, 'score'))
            stack.enter_context(patch.object(fit, 'comparison', return_value=dict(changed=1)))
            optimize = stack.enter_context(patch.object(fit, '_optimize'))
            with self.assertRaises(FileNotFoundError):
                fit.fit(ex, c, ds, stats, create=False)
            with patch.object(c, 'sample', digest('control')), self.assertRaisesRegex(ValueError, 'sampler'):
                fit.fit(ex, c, ds, stats, create=True)
            self.assertFalse(mark.exists())
            result, report = fit.fit(ex, c, ds, stats, create=True)
            self.assertEqual(archive.read(mark)['sample'], c.sample)
            self.assertEqual(result, state)
            self.assertEqual(report['status'], 'fitted')
            with patch.object(archive, 'write', side_effect=AssertionError('verify wrote')):
                self.assertEqual(fit.fit(ex, c, ds, stats, create=False), (result, report))
            optimize.assert_not_called()

    def test_resume_both_arms_and_read_only_final(self):
        cfg, (fits, results) = registration(), candidates()
        warm = dict(reference=reg.REFERENCE)
        cfg.update(warm=digest(warm))
        study = NS(engine=reg.ENGINE, reference=reg.REFERENCE, limits=league.Limits(draws=100),
                   rules={}, book={}, pool=lambda _: NS(models={digest(warm): NS(net=Mock())}))
        rows = matrix(cfg)
        openings = sample_fixture('control')['receipts']
        counts = []

        class Dataset(dict):
            index = dict(results=digest([]))

        def sample(ex, c, *, create):
            path = c.root/'sample.json.gz'
            if create and not path.exists():
                counts.append(c.temperature)
                archive.write(c.root/'results.json.gz', [])
                archive.write(path, dict(behavior=c.behavior, stream=1, receipts=openings,
                                         outcomes=dict(hold=[], unresolved=0)))
                if c.temperature == 2.:
                    raise InterruptedError
            item = archive.read(path)
            c.sample = digest(item)
            return Dataset(rows=[]), {}, item

        def complete(ex, c, ds, stats, *, create):
            key = ex.p['arm']
            return results[key], fits[key]

        def dev(root, pool, jobs, options, budget, *, create):
            self.assertEqual(options['tasks'], [])
            self.assertNotIn('stream', options)
            if create:
                counts.append('dev')
            return rows, [dict(refused_lines=0)]*len(rows)
        def coverage(root, *args, **kwargs):
            return sample_fixture(root.name)['coverage']

        with TemporaryDirectory() as tmp, patch.object(trial.cycle.Cycle, '_sample', sample), \
                patch.object(evidence, 'diagnostics', coverage), patch.object(fit, 'fit', complete), \
                patch.object(trial, 'greedy_comparison', return_value=dict(vs_both=1)), \
                patch.object(parents, 'collect', dev):
            root = Path(tmp)
            producer._prepare(root, cfg, True)
            args = root, study, warm, cfg, Mock()
            with self.assertRaises(InterruptedError):
                trial.execute(*args, 'run')
            self.assertFalse((root/'sampling.json.gz').exists())
            sampled = trial.execute(*args, 'run')
            self.assertEqual(sampled['stage'], 'sample')
            self.assertEqual(sampled['coverage_delta']['changed_paid_families'], 2)
            self.assertFalse((root/'fitting.json.gz').exists())
            with patch.object(archive, 'write', side_effect=AssertionError('verify wrote')):
                self.assertEqual(trial.execute(*args, 'verify'), sampled)
            fitted = trial.execute(*args, 'fit')
            self.assertEqual(fitted['status'], 'fitted')
            with patch.object(archive, 'write', side_effect=AssertionError('verify wrote')):
                self.assertEqual(trial.execute(*args, 'verify'), fitted)
            self.assertEqual(counts, [1., 2.])
            first = trial.execute(*args, 'audit')
            self.assertEqual(bridge.output(root), root)
            with patch.object(archive, 'write', side_effect=AssertionError('wrote during verify')):
                self.assertEqual(trial.execute(*args, 'verify'), first)
            self.assertEqual(trial.execute(*args, 'run'), sampled)
            self.assertEqual(counts, [1., 2., 'dev'])
            with patch.dict(openings[0], opening=digest('tampered')), self.assertRaises(ValueError):
                evidence.training_comparison(dict(control=dict(receipts=openings),
                                                  explore=dict(receipts=[dict(opening=digest(0))])))


if __name__ == '__main__':
    unittest.main()
