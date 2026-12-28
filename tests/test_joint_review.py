"""Public one-tick fixtures. No simulator, fitting, archive discovery, or real model."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from joint_review import __main__ as cli, plan, referee, sources, visible
from pi_match import contract as c
from pi_ppo_4628 import registration as newer
from tests.loop_cases import executed
from tests.test_pi_audit import _seat
from tests.test_referee_trends import observations
from training.loop import actions, observation, predict, representation as rep, rewards
from training.loop.protocol import digest, sealed, unseal
from training.referee_data import schema


# Public rules and explicit siege-course-v4 book in engine order. The surrounding
# one-tick traces are synthetic and have no prefix acceptance or model credentials.
PROFILE = Path(__file__).with_name('joint_review_profile.json').read_text(encoding='utf8')


def pins():
    return dict(v=list(map(digest, ['archive', 'vr', 'v'])),
                q=list(map(digest, ['snapshot', 'audit', 'qr', 'q'])),
                g=list(map(digest, ['gr', 'g'])), calibration=digest('cal'))


def invoke(*args):
    with io.TextIOWrapper(io.BytesIO()) as out, redirect_stdout(out), redirect_stderr(io.StringIO()) as err:
        code = cli.main(list(args))
        raw = out.buffer.getvalue()
        return code, json.loads(raw if raw else err.getvalue())


def sample():
    job, game, evidence = observations([0])
    job.update(opponent='pressure', reverse=False)
    job['case']['game']['hz'] = 2
    body = evidence['snapshot']['body']
    body['specification'] = PROFILE
    for r in evidence['decisions']:
        x, state, mask = _seat(0, None, [0, 6, 7])
        # Combine the menu and the per-seat observations from the existing toy tapes.
        x[-len(observation.FIELDS):] = r['x'][-len(observation.FIELDS):]
        x[-3] = -1.
        for table in ('history', 'context'):
            state['tables'][table][0][0] = r['state']['tables'][table][0][0]
        r.update(state=state, mask=mask, x=x, forced=False, match=game['match'], split='dev', source='sim',
                 family=job['family'], seed=1, suggested=6, action=6, expert=6, permission='accepted',
                 selected=list(actions.ACTIONS[6]), waiting=True,
                 blocked={str(i): 'disabled' for i, ok in enumerate(mask) if not ok})
    body['tape'][0]['decisions'] = digest(evidence['decisions'])
    record = dict(match=game['match'], proofs={'forks': digest('verified')})
    return record, job, game, evidence


def siblings(r, *, unresolved=False, same=False):
    arms = []
    for a in (0, 6):
        match = digest([r['match'], r['tick'], [[r['seat'], a]]])
        target = ('unresolved' if unresolved else 'win') if a else 'loss'
        arm = {k: r[k] for k in ('seat', 'tick', 'family', 'seed', 'split', 'mask', 'state', 'x', 'expert',
                                 'suggested')}
        arm.update(parent=r['match'], continuation=r['match'], start=digest('start'), match=match,
                   action=a, stop=30, order_digest=digest(['order', a]), final=digest(['final', a]),
                   source='sim-branch', target=target, score=rewards.terminal(target))
        arm['execution'] = executed(arm, paid='same' if same else None)
        arms.append(arm)
    return arms


def synthetic_dev():
    record, job, game, ev = sample()
    group = siblings(ev['decisions'][1])
    ev['probes'] = [dict(status='branched')]
    return SimpleNamespace(records=[record], jobs=[job], settings={'period': 15}, inputs=Mock(),
                           game=lambda j: (record, game, ev, {'q': [group]}))


def parent_set(specifications):
    """One distinct hand-written decision per parent, without branch receipts."""
    parents, jobs, records = {}, [], []
    for i, text in enumerate(specifications):
        record, job, game, ev = sample()
        job.update(index=i, family='opening-'+str(i//4+1), opponent=c.OPPONENTS[(i//2) % 2], reverse=bool(i % 2))
        match = game['match'] = record['match'] = digest(['fixture', i])
        for row, event in zip(ev['decisions'], ev['execution'], strict=True):
            row.update(match=match, family=job['family'], id=digest([match, row['seat'], 0, 0]))
            event['decision'] = row['id']
        body = ev['snapshot']['body']
        body.update(specification=text, execution=digest([ev['execution'], []]))
        body['tape'][0]['decisions'] = digest(ev['decisions'])
        ev['probes'] = []
        jobs.append(job)
        records.append(record)
        parents[i] = record, game, ev, {'q': []}
    return SimpleNamespace(records=records, jobs=jobs, settings={'period': 15}, inputs=Mock(),
                           game=lambda j: parents[j['index']])


def reordered(field, section):
    spec = json.loads(PROFILE)
    spec[field][section] = dict(reversed(spec[field][section].items()))
    return json.dumps(spec)


PI = [.1]+[0.]*5+[.3, .6]+[0.]*(predict.N-8)
V = [.4, .2, .2, .2]
Q = [.2]+[None]*5+[.8, .95]+[None]*(predict.N-8)
RECEIPT = [[0, .2], [6, .8], [7, .95]]


class Registration(unittest.TestCase):
    def test_plan_seal_across_hash_seeds(self):
        seals = []
        for seed in ('0', '232'):
            run = subprocess.run([sys.executable, '-B', '-m', 'joint_review', 'plan'],
                                 env=dict(os.environ, PYTHONHASHSEED=seed), capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            doc = json.loads(run.stdout)
            self.assertEqual(unseal(doc)['profile_order'], c.ORDERED_PROFILE)
            seals.append(doc['sha256'])
        self.assertEqual(seals[0], seals[1])

    def test_public_and_partial_plan(self):
        code, public = invoke('plan')
        self.assertEqual(code, 0)
        body = unseal(public)
        self.assertEqual(body['engine'], schema.V4.build)
        self.assertNotEqual(body['engine'], newer.ENGINE)
        self.assertEqual(body['arms']['pi+q']['missing'], ['q'])
        self.assertEqual(body['referee']['status'], 'BLOCKED')
        self.assertEqual(body['followup']['jobs'], 64)
        self.assertTrue(c.exclusions().isdisjoint(body['followup']['seeds']))
        all_heads = plan.registration(**pins())
        self.assertEqual(set(all_heads['pins']), {'pi', 'v', 'q', 'g'})
        self.assertEqual(all_heads['arms']['pi+v+q']['same_menu'], 'DIAGNOSTIC_ONLY')
        self.assertEqual(all_heads['arms']['pi+v+q']['intervention'], 'BLOCKED')
        self.assertNotIn('g', ''.join(all_heads['arms']))
        self.assertEqual(all_heads, plan.registration(**pins()))

    def test_no_self_approval_or_missing_files(self):
        args = ['check', '--study', 'missing', '--pi', 'missing', '--plan']
        with patch.object(sources, 'reviewed', side_effect=AssertionError('opened study')):
            self.assertEqual(invoke(*args, digest('other'))[0], 3)
            q = pins()['q']
            self.assertEqual(invoke(*args, digest(plan.registration(q=q)), '--q', *q)[0], 3)
            self.assertEqual(invoke(*args, digest(plan.registration()), '--v-archive', 'other')[0], 3)
        with self.assertRaises(ValueError):
            plan.registration(g=pins()['g'])
        with self.assertRaises(ValueError):
            plan.registration(q=[digest('same')]*4)
        with TemporaryDirectory() as temp:
            path = Path(temp)/'fake.json'
            path.write_text(json.dumps(sealed({'head': 'clone'})))
            with self.assertRaisesRegex(ValueError, 'adaptation'):
                sources.policy(path, plan.registration()['pins']['pi'])

    def test_origin_precedes_any_inference(self):
        p = plan.registration()
        origin = dict(schema='ab.continuity.prefix.v1', version='v4', role='evaluate', split='dev',
                      interface=sources.interface(), code=schema.V4.sources,
                      **{k: p[k] for k in ('engine', 'study', 'producer', 'reference', 'profile',
                                            'families', 'simulator')})
        dev = SimpleNamespace(origin=origin, jobs=list(range(32)), records=list(range(32)), review=Mock(),
                              frozen=SimpleNamespace(plan=c.target()))
        with patch.object(sources, 'Prefix', return_value=dev):
            self.assertIs(sources.reviewed(p, 'open'), dev)
            dev.review.assert_called_once_with(c.ACCEPTANCE['evaluate'])
            for key, other in [('role', 'target'), ('engine', newer.ENGINE), ('simulator', newer.PIN),
                               ('reference', newer.REFERENCE), ('profile', {}), ('interface', {}),
                               ('families', origin['families'][::-1])]:
                with self.subTest(key=key), patch.dict(origin, {key: other}), self.assertRaises(ValueError):
                    sources.reviewed(p, 'open')

    def test_exact_model_phase_layout_and_reference(self):
        model = dict(schema='ab.loop.structured.v2', phases=['q'], width=64, features=rep.SCHEMA_ID,
                     layout=rep.schema(), reference=c.REFERENCE, temperature=1.)
        with patch.object(predict, 'Frozen', return_value='ok') as loader:
            self.assertEqual(sources.frozen(model, 'q', digest(model)), 'ok')
            for bad in [dict(phases=['clone', 'q']), dict(phases=['value']), dict(schema='ab.loop.heads.v1'),
                        dict(layout={}), dict(reference=newer.REFERENCE), dict(temperature=True)]:
                spec = dict(model, **bad)
                with self.assertRaises(ValueError):
                    sources.frozen(spec, 'q', digest(spec))
            with self.assertRaises(ValueError):
                sources.frozen(model, 'q', digest('other'))
            loader.assert_called_once_with(model)

    def test_q_checkpoint_must_match_final_receipt_without_repair(self):
        from qprefix.plan import RESEARCH
        binding = dict(schema='ab.qprefix.fit.v1', audit=digest('audit'), snapshot=digest('snap'),
                       plan={'phase': 'q'}, **RESEARCH)
        state = dict(plan=binding['plan'], model={'weights': 1}, epoch=1, updates=2, prior=[],
                     finished=True, kl_stop=False, curve=[dict(updates=2)])
        receipt = dict(epoch=1, updates=2, fit=digest(binding), finished=True, checkpoint=digest(state))
        fit = dict(plan=state['plan'], curve=state['curve'], epochs=1, updates=2, model=digest(state['model']),
                   checkpoints=[digest(receipt)])
        result = dict(binding, fit=fit)
        files = {'checkpoint.json.gz': sealed(dict(binding=binding, state=state)), 'epoch-1.json.gz': sealed(receipt)}
        store = SimpleNamespace(root=Path('fixture'), load=lambda p, k=None: unseal(files[p.name], k))
        self.assertEqual(sources._checkpoint(store, result), state['model'])
        files['checkpoint.json.gz'] = sealed(dict(binding=binding, state=dict(state, model={})))
        with self.assertRaises(ValueError):
            sources._checkpoint(store, result)
        files['checkpoint.json.gz'] = sealed(dict(binding=binding, state=state))
        del files['epoch-1.json.gz']
        with self.assertRaises(KeyError):
            sources._checkpoint(store, result)

    def test_v_warm_report_dev_and_calibration_pins(self):
        from value_adapt import archive
        p = plan.registration(**pins())
        pin = p['pins']['v']
        dev = SimpleNamespace(origin={'split': 'dev'}, dataset=Mock(return_value={'rows': ['fixture']}))
        inputs = {k: dict(acceptance=v) for k, v in p['prefixes'].items()}
        inputs['evaluate']['origin'] = dev.origin
        warm = dict(fit=dict(phase='value', data=digest('target')), model=dict(temperature=.5),
                    calibration=dict(temperature=.5), evaluation=dict(model=pin['model'], scores={'v': {}},
                    dataset=digest(dev.dataset('value'))))
        report = dict(schema='ab.continuity.adapt.v2', inputs=inputs, head='value', formal_admission=False,
                      adapted=warm, target_train=digest('target'))
        pin['report'] = digest(report)
        with patch.object(archive, 'verify', return_value=report) as verify, \
                patch.object(sources, 'frozen', return_value='v') as frozen:
            self.assertEqual(sources.value('fixture', p, dev), ('v', {}))
            verify.assert_called_once_with('fixture', pin['archive'], emit_report=True)
            for obj, field, bad in [(inputs['calibrate'], 'acceptance', digest('wrong')),
                                    (warm['evaluation'], 'dataset', digest('other dev')),
                                    (warm['evaluation'], 'model', digest('cold')),
                                    (warm['calibration'], 'temperature', 1.), (report, 'head', 'clone')]:
                with patch.dict(obj, {field: bad}), self.assertRaises(ValueError):
                    pin['report'] = digest(report)
                    sources.value('fixture', p, dev)
            frozen.assert_called_once_with(warm['model'], 'value', pin['model'])

    def test_g_missing_journal_cannot_create_a_run(self):
        from training.referee_value import store
        with TemporaryDirectory() as root, patch.object(store, 'write', side_effect=AssertionError('write')):
            with self.assertRaisesRegex(ValueError, 'incomplete G'):
                referee._artifact(Path(root), {}, {})
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_wrong_q_report_cannot_open_store(self):
        with TemporaryDirectory() as temp, patch('rolling.store.Store.open', side_effect=AssertionError('open')):
            path = Path(temp)/'scores.json'
            p = plan.registration(q=pins()['q'])
            pin = p['pins']['q']
            body = dict(schema='ab.qprefix.result.v2', audit=pin['audit'], snapshot=pin['snapshot'],
                        fit=dict(model=pin['model']))
            for changes in [dict(schema='ab.qprefix.progress.v1'), dict(audit=digest('unverified')),
                            dict(snapshot=digest('other')), dict(fit=dict(model=digest('other')))]:
                bad = sealed(dict(body, **changes))
                path.write_text(json.dumps(bad))
                pin['report'] = bad['sha256']
                with self.assertRaises(ValueError):
                    sources.action_value('missing', path, p, None)


class ProfileOrder(unittest.TestCase):
    def test_registered_profile_and_32_parents(self):
        spec = json.loads(PROFILE)
        self.assertEqual({k: digest(v) for k, v in spec.items()}, c.target()['profile'])
        self.assertEqual(c.ordered_profile(**spec), c.ORDERED_PROFILE)
        dev = parent_set([PROFILE]*32)
        with patch.object(visible, 'forward', return_value=(PI, None, None)) as forward:
            report, rows = visible.evaluate(dev, 'pi')
        self.assertEqual(report['profile_order'], c.ORDERED_PROFILE)
        self.assertEqual(report['parent_source'], 'synthetic-fixture')
        self.assertIsNone(report['prefix'])
        self.assertEqual((report['total']['parents'], report['total']['families']), (32, 8))
        self.assertEqual([r['match'] for r in rows], [r['match'] for r in dev.records])
        self.assertEqual(forward.call_count, 32)

    def test_unverified_archive_cannot_become_a_fixture(self):
        dev = object.__new__(sources.Prefix)
        dev.__dict__.update(vars(parent_set([PROFILE])), origin={'role': 'evaluate'})
        with self.assertRaisesRegex(ValueError, 'unverified dev prefix'):
            visible.preflight(dev)

    def blocked(self, texts, reason):
        dev = parent_set(texts)
        with patch.object(visible, 'forward', side_effect=AssertionError('premature inference')), \
                patch.object(visible, 'summary', side_effect=AssertionError('premature report')), \
                self.assertRaisesRegex(ValueError, reason):
            visible.evaluate(dev, None)

    def test_equal_content_does_not_authorize_mixed_or_uniform_reordering(self):
        for field, section in [('rules', 'techs'), ('book', 'depots')]:
            with self.subTest(field=field):
                wrong = reordered(field, section)
                self.assertEqual(digest(json.loads(wrong)), digest(json.loads(PROFILE)))
                self.assertNotEqual(c.ordered_profile(**json.loads(wrong)), c.ORDERED_PROFILE)
                self.blocked([PROFILE]*31+[wrong], 'unregistered profile order')
                self.blocked([wrong]*32, 'unregistered profile order')

    def test_missing_empty_unknown_and_ambiguous_documents(self):
        for field in ('rules', 'book'):
            spec = json.loads(PROFILE)
            del spec[field]
            with self.subTest(field=field):
                self.blocked([json.dumps(spec)], 'unverifiable profile')
                for bad in (None, {}, []):
                    self.blocked([json.dumps(dict(spec, **{field: bad}))], 'empty profile')
                self.blocked([json.dumps(dict(spec, **{field: {'unknown': 1}}))], 'unregistered profile content')
        for raw in (None, '', '{', '[]', PROFILE.replace('{', '{"rules":{},', 1)):
            self.blocked([raw], 'unverifiable profile')
        self.blocked([], 'missing reviewed parents')

    def test_check_stops_before_model_access_and_emits_no_seal(self):
        dev = parent_set([PROFILE]*31+[reordered('book', 'depots')])
        with patch.object(sources, 'reviewed', return_value=dev), \
                patch.object(sources, 'policy', side_effect=AssertionError('opened model')), \
                patch.object(referee, 'forecasts', side_effect=AssertionError('opened G')):
            code, error = invoke('check', '--plan', digest(plan.registration()), '--study', 'fixture', '--pi', 'pi')
        self.assertEqual((code, error['status'], error['reason']), (3, 'BLOCKED', 'unregistered profile order'))
        self.assertNotIn('sha256', error)

    def test_recheck_profile_when_read_for_scoring(self):
        dev = synthetic_dev()
        evaluate = visible.preflight(dev)
        dev.game(dev.jobs[0])[2]['snapshot']['body']['specification'] = reordered('rules', 'techs')
        with self.assertRaisesRegex(ValueError, 'unregistered profile order'):
            evaluate(None, None, None, None)

    @unittest.skipUnless(find_spec('torch'), 'optional existing CPU Torch')
    def test_native_cpu_preflight_and_read_only_forward(self):
        import torch
        from training.loop.rich import Structured

        calls = []

        def observe(net, args, kwargs):
            calls.append(kwargs['phase'])
            self.assertEqual(next(net.parameters()).device.type, 'cpu')
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(set(args[0][0]), {'state', 'mask'})

        models = []
        for seed, phase in enumerate(('clone', 'value', 'q'), 1):
            spec = Structured(64, [], seed=seed).export(c.REFERENCE, phases=[phase])
            model = sources.frozen(spec, phase, digest(spec))
            model.net.register_forward_pre_hook(observe, with_kwargs=True)
            models.append(model)
        # No branches on this fixture. Q still scores the legal menu.
        receipt = dict(scores=[], dev={})
        wrong = reordered('book', 'depots')
        for texts in ([PROFILE, wrong], [wrong]*32, ['{}'], ['{"rules":{},"book":{}}']):
            with self.assertRaisesRegex(ValueError, 'profile'):
                visible.evaluate(parent_set(texts), *models, receipt)
            self.assertEqual(calls, [])
        dev = parent_set([PROFILE])
        report, rows = visible.evaluate(dev, *models, receipt)
        self.assertEqual(calls, ['clone', 'value', 'q'])
        self.assertEqual(report['profile_order'], c.ORDERED_PROFILE)
        self.assertEqual(len(rows[0]['v']), 4)
        self.assertEqual([i for i, score in enumerate(rows[0]['q']) if score is not None], [0, 6, 7])
        self.assertEqual(visible.evaluate(dev, *models, receipt), (report, rows))
        for model in models:
            self.assertEqual(digest(model.net.export(c.REFERENCE, phases=model.phases)), model.sha256)


class Decisions(unittest.TestCase):
    def setUp(self):
        self.record, self.job, self.game, self.ev = sample()
        self.other, self.mine = self.ev['decisions']
        self.view = self.project(self.mine)

    def project(self, r):
        return visible.project(r, None, self.record['match'], 1, 0)

    def test_bound_to_one_seat_and_menu(self):
        self.assertEqual(set(self.view), {'mask', 'state'})
        with self.assertRaises(ValueError):
            self.project(self.other)
        for key, value in [('seat', 2), ('tick', 1), ('match', digest('x')), ('split', 'train'),
                           ('counter', True), ('mask', self.mine['mask']+[False]), ('id', digest('bad'))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.project(dict(self.mine, **{key: value}))
        for change in ('truth', 'order', 'mask', 'bool', 'extra'):
            r = deepcopy(self.mine)
            if change == 'truth':
                r['state']['world'] = [1]
            elif change == 'order':
                r['state']['tables']['options'].reverse()
            elif change == 'mask':
                r['mask'][6] = False
            elif change == 'bool':
                r['state']['choices'][0] = False
            else:
                r['mask'][7], r['mask'][10] = False, True
                r['state']['choices'][-1] = 10
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.project(r)

    def test_policy_and_output_checks(self):
        for k, bad in [(0, [0., 1.]+[0.]*(predict.N-2)), (0, [0.]*predict.N),
                       (1, [1., 0., 0.]), (1, [float('nan')]*4),
                       (2, [.1]*predict.N), (2, [None]*predict.N), (2, Q[:-1])]:
            pred = [PI, V, Q]
            pred[k] = bad
            with patch.object(visible, 'forward', return_value=pred), self.assertRaises(ValueError):
                visible.decision(self.view, 'pi', 'v', 'q')

    def test_actor_only_cannot_observe_other_seat_or_invent_heads(self):
        dev = synthetic_dev()
        _, _, evidence, _ = dev.game(dev.jobs[0])
        with patch.object(visible, 'forward', return_value=(PI, None, None)) as forward:
            report, rows = visible.evaluate(dev, 'pi')
            # The opponent's private features change without altering public terrain.
            other = evidence['decisions'][0]
            other['state']['map'][rep.CHANNELS.index('own_workers')][0] = .5
            self.assertEqual(visible.evaluate(dev, 'pi'), (report, rows))
            self.assertEqual(forward.call_count, 2)
            for call in forward.call_args_list:
                self.assertEqual(call.args, (self.view, 'pi', None, None))
        self.assertIsNone(report['total']['value'])
        self.assertIsNone(report['total']['q_pair_accuracy'])
        self.assertTrue(all(a['estimate'] is None for a in report['probes'][0]['probe']['menu']))

    def test_untried_refused_and_unknown_are_never_labels(self):
        with patch.object(visible, 'forward', return_value=(PI, V, Q)):
            point = visible.decision(self.view, 'pi', 'v', 'q')
        self.assertEqual(point['pi'], 7)
        group = siblings(self.mine)
        probe = visible.intervention(self.mine, point, group, True, RECEIPT)
        self.assertEqual([m['outcome_score'] for m in probe['menu']], [0., 1., None])
        self.assertEqual(probe['menu'][2]['support'], 'untried')
        self.assertEqual(probe['pi_minus_base'], [0., 1.])
        for case, proved, status in [({}, False, 'unproved'), ({'same': True}, True, 'refused'),
                                     ({'unresolved': True}, True, 'undecided')]:
            probe = visible.intervention(self.mine, point, siblings(self.mine, **case),
                                         proved, RECEIPT if not case else None)
            self.assertEqual(probe['status'], status)
            self.assertTrue(all(a['outcome_score'] is None for a in probe['menu']))
            self.assertEqual(probe['pi_minus_base'], [-1., 1.])
        for receipt in (None, RECEIPT[::-1], RECEIPT[:2], RECEIPT[:2]+[[7, .5]]):
            with self.assertRaises(ValueError):
                visible.intervention(self.mine, point, group, True, receipt)
        with self.assertRaises(ValueError):
            visible.intervention(self.other, point, group, True, RECEIPT)

    def test_g_exact_tick_orientation_censoring_and_pairing(self):
        seat = dict(match='a', seat=1, tick=30, hz=2, family='one', target='win', v=V)
        g = dict(match='a', tick=30, hz=2, sides=[2, 1], target='loss', split='dev',
                 family='one', probs=[.1, .1, .8])
        score = referee.compare([seat], [g])
        self.assertLess(score['g_minus_conditional_v']['brier']['delta'], 0)
        self.assertEqual(score, referee.compare([seat], [dict(g, sides=[1, 2], target='win', probs=[.8, .1, .1])]))
        self.assertEqual(referee.compare([seat], [dict(g, tick=31)])['matched'], 0)
        self.assertIsNone(referee.compare([dict(seat, v=[0., 0., 0., 1.])], [g])['g_minus_conditional_v'])
        for bad in (dict(family='other'), dict(target='win'), dict(target='unresolved'), dict(split='test'),
                    dict(match='other'), dict(sides=[True, 2])):
            with self.assertRaises(ValueError):
                referee.compare([seat], [dict(g, **bad)])
        with self.assertRaises(ValueError):
            referee.compare([seat], [g, g])

    def global_examples(self):
        import numpy as np
        from training.referee_value import contract

        # One supported win, one timeout and a natural result with an unseen context.
        meta = [dict(family='f', match=str(i), sides=(1, 2), tick=0, hz=2, split='dev') for i in range(3)]
        manifest = SimpleNamespace(id=digest('fixture'), names=['food'], channels=['terrain'])
        grid = np.zeros((3, 2, 1, 12, 12))
        x = np.zeros((3, 2, 1))
        whole = contract.Examples(manifest, contract.Fields(), x, x == 0, grid, grid == 0,
                                  [{'map': k} for k in ('a', 'a', 'b')], [[{}, {}]]*3,
                                  np.array([0, -1, 2]), meta, {})
        scale = dict(mean=[0.], std=[1.], low=[0.], high=[1.], seen=[True])
        spec = dict(names=manifest.names, channels=manifest.channels, excluded=[False], trend=[False],
                    grid_trend=[False], values=scale, grid=scale, vocab=dict(shared=[['map', ['a']]], own=[]))
        return whole, spec

    @unittest.skipUnless(find_spec('torch') and find_spec('numpy'), 'optional existing CPU Torch and NumPy')
    def test_native_g_cpu_forecast(self):
        from referee_trends import audit, experiment, trial
        from training.referee_value import contract, evaluate, inputs, model

        whole, spec = self.global_examples()
        dev = whole.take([True, False, False])
        binding = dict(package=digest('package'), data=digest('data'), code=digest('code'),
                       identity={}, synthetic=True)
        net = model.Referee(inputs.sizes(spec), architecture='shared', width=8, seed=9)
        artifact = model.export(net, view='history', width=8, seed=9, spec=spec, binding=binding, trained={})
        before = digest(artifact)
        probs = evaluate.probabilities(model.logits(net, inputs.encode(spec, dev, 'history')))
        errors = {name: {'f': float(v[0])} for name, v in evaluate.losses(probs, dev.target).items()}
        report = dict(data=dict(dev=contract.content_id(dev)), scores=dict(metrics=dict(history=dict(families=errors))))
        p = plan.registration(**pins())
        with patch.object(audit, 'review', return_value=dict(study=p['study'])), \
                patch.object(trial, 'prepare', return_value=dict(status='EVIDENCE_READY', source={})), \
                patch.object(referee, '_artifact', return_value=(artifact, report)), \
                patch.object(experiment, '_load', return_value=whole):
            rows, counts = referee.forecasts(None, None, None, p)
        self.assertEqual([r['probs'] for r in rows], probs.tolist())
        self.assertEqual((counts['scheduled'], counts['supported_natural'], counts['unresolved']), (3, 1, 1))
        self.assertEqual(digest(artifact), before)

    @unittest.skipUnless(find_spec('numpy'), 'existing NumPy required for the native G encoder')
    def test_referee_dev_support_and_prediction_recheck(self):
        import numpy as np
        from referee_trends import audit, experiment, trial
        from training import referee_value
        from training.referee_value import contract

        whole, spec = self.global_examples()
        scores = dict(brier={'f': 2/3}, log_loss={'f': float(np.log(3))})
        report = dict(data=dict(dev=contract.content_id(whole.take([True, False, False]))),
                      scores=dict(metrics=dict(history=dict(families=scores))))
        artifact = dict(spec=spec, temperature=1.)
        spy = Mock()
        spy.logits.return_value = np.zeros((1, 3))
        p = plan.registration(**pins())
        with patch.object(referee_value, 'model', spy, create=True), \
                patch.object(audit, 'review', return_value=dict(study=p['study'])), \
                patch.object(trial, 'prepare', return_value=dict(status='EVIDENCE_READY', source={})), \
                patch.object(referee, '_artifact', return_value=(artifact, report)), \
                patch.object(experiment, '_load', return_value=whole):
            rows, counts = referee.forecasts(None, None, None, p)
            self.assertEqual((counts['supported_natural'], counts['unresolved'], counts['support']['unsupported']),
                             (1, 1, 1))
            self.assertEqual(rows[0]['probs'], [1/3]*3)
            self.assertEqual(set(spy.logits.call_args.args[1]),
                             {'values', 'mask', 'grid', 'grid_mask', 'shared', 'own'})
            with patch.dict(scores['brier'], f=0.), self.assertRaisesRegex(ValueError, 'G error'):
                referee.forecasts(None, None, None, p)
            whole.target[0] = 2
            with self.assertRaisesRegex(ValueError, 'frame or label'):
                referee.forecasts(None, None, None, p)

    def test_repeatable_command_and_global_isolation(self):
        dev = synthetic_dev()
        approved = pins()
        p = plan.registration(**approved)
        cli_args = ['check', '--study', 'synthetic', '--pi', 'pi', '--plan', digest(p),
                    '--v-archive', 'v', '--q-store', 'q', '--q-report', 'qr', '--g-run', 'g', '--g-cache', 'gc']
        for name, values in approved.items():
            cli_args.extend(['--'+name, *([values] if isinstance(values, str) else values)])
        order = []
        def forward(view, actor, value, q):
            self.assertEqual(set(view), {'state', 'mask'})
            self.assertEqual((actor, value, q), ('pi', 'v', 'q'))
            order.append('visible')
            return PI, V, Q

        hidden = dict(match=dev.records[0]['match'], family='opening-1', split='dev',
                      tick=0, hz=2, sides=[1, 2], target='win', probs=[.8, .1, .1])

        def forecasts(*args):
            order.append('post')
            return [hidden], {}

        scores = [dict(start=digest('start'), seat=1, menu=RECEIPT)]
        torch = SimpleNamespace(__version__='fixture', set_num_threads=Mock())
        expected = dict(n=1, families=1, brier=.48, log_loss=.916290731874155)
        with patch.dict(sys.modules, torch=torch), patch.object(sources, 'reviewed', return_value=dev), \
                patch.object(sources, 'policy', return_value='pi'), \
                patch.object(sources, 'value', return_value=('v', expected)), \
                patch.object(sources, 'action_value', return_value=('q', dict(scores=scores, dev={}))), \
                patch.object(visible, 'forward', side_effect=forward), patch.object(referee, 'forecasts', forecasts):
            code, a = invoke(*cli_args)
            self.assertEqual(code, 0, a)
            self.assertIsNone(unseal(a)['dev'])
            self.assertEqual(invoke(*cli_args), (code, a))
            hidden['probs'] = [.1, .1, .8]
            _, b = invoke(*cli_args)
            self.assertEqual(unseal(a)['visible'], unseal(b)['visible'])
            self.assertNotEqual(unseal(a)['referee'], unseal(b)['referee'])
            self.assertEqual(order, ['visible', 'post']*3)
            self.assertEqual(unseal(a)['visible']['total']['q_pair_accuracy']['delta'], 1.)
            with patch.dict(expected, brier=.01):
                self.assertEqual(invoke(*cli_args)[0], 3)
                self.assertEqual(order[-1], 'visible')
            scores[0]['seat'] = 2
            self.assertEqual(invoke(*cli_args)[0], 3)

    def test_native_call_boundary_without_numerical_dependencies(self):
        actor, value, q = Mock(), Mock(), Mock()
        logits = Mock()
        logits.softmax.return_value = [SimpleNamespace(tolist=lambda: PI)]
        actor.net.return_value = dict(logits=logits)
        value.value_probabilities.return_value = [V]
        q.net.return_value = dict(q=[SimpleNamespace(tolist=lambda: [s or 0. for s in Q])])
        with patch.dict(sys.modules, torch=SimpleNamespace(inference_mode=nullcontext)):
            result = visible.decision(self.view, actor, value, q)
        self.assertEqual((result['pi'], result['v'], result['q']), (7, V, Q))
        actor.net.assert_called_once_with([self.view], phase='clone')
        value.value_logits.assert_called_once_with([self.view])
        q.net.assert_called_once_with([self.view], phase='q')

    @unittest.skipUnless(find_spec('torch'), 'optional existing CPU Torch')
    def test_native_forward_is_one_phase_at_a_time(self):
        from training.loop.rich import Structured
        net = Structured(8, [], seed=8)
        actor, v, q = [predict.Frozen(net.export(c.REFERENCE, phases=[name])) for name in ('clone', 'value', 'q')]
        expected = actor.infer(self.mine['x'], **self.view)
        with patch.object(actor.net.reference, 'forward', side_effect=AssertionError('untrained V')), \
                patch.object(v.net.intervention, 'forward', side_effect=AssertionError('untrained Q')), \
                patch.object(q.net.actor, 'forward', side_effect=AssertionError('untrained actor')):
            self.assertEqual(visible.forward(self.view, actor, v, q), (expected['pi'], expected['v'], expected['q']))


if __name__ == '__main__':
    unittest.main()
