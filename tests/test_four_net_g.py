"""Handwritten fixtures, including one synthetic CPU update. No games or script execution."""
from copy import deepcopy
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from four_net import collect, curriculum, evidence, plan, referee, runtime, terminal
from tests.test_four_net import parent_fixture, registration
from tests.test_joint_review import PROFILE, pins
from training.loop import archive, identity, pool
from training.loop.protocol import digest, sealed, unseal
from training.referee_data import replay, sampling, schema

NUMPY = find_spec('numpy')
TORCH = NUMPY and find_spec('torch')


def config():
    return dict(candidate=digest('fixture-policy'), opponent='official', binding=digest('fixture-host'),
                host=digest('fixture-approval'), families=dict(train=2, dev=2, calibration=2, test=2),
                cohort=0, fit=dict(epochs=1, batch=128, seed=17), transfer=None)


class Preflight(unittest.TestCase):
    def test_full_slate_and_strategy_in_version(self):
        p = registration(stage='teachers', prior=digest('prior'), hosts={})
        p['bindings'] = {k: digest(k) for k in ('official', 'immortal', 'rehoboam')}
        entries = referee.registered(p, digest('model'))
        versions = [replay.controller_version(e['controller'], e['strategy']) for e in entries.values()]
        spec = dict(vocab=dict(own=[['controller.type', ['external', 'network']],
                                   ['controller.version', versions]]))
        checks = referee.preflight(spec, entries, p['jobs']['test'])
        self.assertEqual(checks['candidate']['version'], versions[-1])
        self.assertEqual(set(checks), set(entries))
        with patch.dict(entries['candidate']['controller'], sha256=digest('new-policy')), \
                self.assertRaisesRegex(ValueError, 'candidate/controller.version'):
            referee.preflight(spec, entries, p['jobs']['test'])
        entries['rehoboam']['strategy'] = 'rush'
        with self.assertRaisesRegex(ValueError, 'rehoboam/controller.version'):
            referee.preflight(spec, entries, p['jobs']['test'])
        entries['rehoboam'] = pool.builtin()['pressure']
        with self.assertRaisesRegex(ValueError, 'no proxy'):
            referee.preflight(spec, entries, p['jobs']['test'])

    @unittest.skipUnless(TORCH, 'optional CPU Torch')
    def test_old_g_stops_before_replay_and_before_test_allocation(self):
        from training.loop.rich import Structured, StructuredScorer
        from training.referee_value import model, inputs
        from tests.test_four_net import Boundaries
        _, spec = Boundaries().g_inputs()
        spec['vocab']['own'] = [['controller.type', ['fixed']], ['controller.version', [digest('fixed')]]]
        net = model.Referee(inputs.sizes(spec), architecture='shared', width=8)
        tag = digest('calibration')
        binding = dict(synthetic=False, identity={}, **{k: digest(k) for k in ('package', 'data', 'code')})
        raw = model.export(net, view='history', width=8, seed=0, spec=spec,
                           binding=binding, trained=dict(updates=1))
        raw['calibration'] = dict(data=tag, temperature=1.)
        heads = pins()
        v, q = [StructuredScorer(Structured(8, [], seed=i).export(digest('ref'), phases=[phase]))
                for i, phase in enumerate(('value', 'q'))]
        heads['g'][-1], heads['v'][-1], heads['q'][-1] = digest(raw), v.sha256, q.sha256
        p = registration(heads=heads, hosts=dict(official=digest('approval')))
        p['bindings'] = dict(official=digest('approved-script'))
        g = referee.Referee(raw, p['joint']['pins']['g'], dict(data=tag, status='PREFIX_ONLY'))
        p['heads'] = dict(mode='four-net', pi='VERIFIED', v='VISIBLE_ESTIMATE', q='READ_ONLY',
                          g='POST_HOC_ONLY', new_game_g='AWAITING_FRAMES', reward_from_g=False,
                          models={k: v['model'] for k, v in p['joint']['pins'].items()},
                          review=digest('review'), calibration=g.calibration)
        candidate = digest('audited')
        actor = evidence.Policy(NS(net=net.eval(), sha256=candidate, phases={'clone', 'ppo'}))
        actors = NS(entries=referee.registered(p, candidate), models={candidate: actor}, engine=p['engine'])
        with TemporaryDirectory() as tmp, patch.object(collect, 'collect') as collect_call, \
                patch.object(collect, 'dispatch') as dispatch, patch.object(collect, 'play') as play:
            root = Path(tmp)/'unallocated'
            ex = runtime.Experiment(dict(p, vocabulary=digest('vocab')), None, None, None, {}, (v, q, g))
            with self.assertRaisesRegex(ValueError, 'G unsupported before dispatch.*candidate/controller.type'):
                ex.execute('evaluate', root, object(), candidate)
            with self.assertRaisesRegex(ValueError, 'official/controller.version.*candidate/controller.version'):
                curriculum.evaluate(p, root, candidate, heads=(v, q, g), actors=actors, budget=object(),
                                    options=dict(tasks=[], stream=0, source='sim'), create=True)
            self.assertFalse(root.exists())
            collect_call.assert_not_called()
            dispatch.assert_not_called()
            play.assert_not_called()


def frames(context, job, key, count):
    """Sample at exact minutes. All values and masks are fabricated in memory."""
    n = schema.GRID
    zero, one = [[0]*n for _ in range(n)], [[1]*n for _ in range(n)]
    planes = [one if name == 'terrain.land_fraction' else zero for name in schema.V4.channels]
    past = []
    for minute in range(count):
        tick = minute*120
        values = {s: [dict({'clock.elapsed': tick/2, 'clock.remaining': 5400-tick/2,
                            'population.cap': job['case']['game']['cap'],
                            'population.used': 10+s*minute, 'asset.price': 20+s*minute}).get(k, 0)
                      for k in schema.NAMES] for s in (1, 2)}
        players = []
        for seat in (1, 2):
            v, mask = sampling.features(values[seat], values[3-seat], past, seat, 3-seat, tick, 2)
            players.append(dict(side=seat, values=v, mask=mask, grid=planes, grid_mask=[one]*len(planes)))
        yield dict(tick=tick, hz=2, family=job['family'], split=job['split'], players=players,
                   match_id=key, context=context, sample_reason='minute' if minute else 'opening')
        past.append((tick, values))


def handwritten(p, job, count=1):
    """Rebind the public one-step receipt to the correct real reader layout, including sides."""
    s, doc, _, _ = parent_fixture(BASE)
    body = terminal.native(doc)['body']
    body['players'] = {str(i): p['entries'][name]['controller'] for i, name in enumerate(job['actors'], 1)}
    spec = dict(json.loads(body['specification']), seed=job['seed'], reverse=job['reverse'])
    body.update(specification=json.dumps(spec), family=job['family'], salt=job['salt'])
    key = body['branch'] = identity.match(identity.header(body))
    for row in doc['execution']:
        row['seat'] = 3-row['seat']
    doc['execution'].reverse()
    for row in doc['jobs']:
        row['owner'] = 2
    row, = doc['decisions']
    row.update(seat=2, id=digest([key, 2, 0, 0]), split=job['split'], seed=job['seed'], match=key,
               family=job['family'], behavior=p['config']['candidate'])
    doc['execution'][1]['decision'] = row['id']
    for order in doc['jobs']:
        order['decision'] = row['id']
    doc['execution'].extend(dict(tick=i*120, seat=s, issued=[], receipts=[], jobs=[], suggested=None, decision=None)
                            for i in range(1, count) for s in (1, 2))
    doc['script'].update(seat=1, scans=count, acknowledged=count)
    last = dict(ticks=6, state=digest(['world', key]))
    body.update(execution=digest([doc['execution'], doc['jobs']]), session=digest(['session', key]),
                tape=[dict(ticks=6 if i == count-1 else 120, forced={}, decisions=digest([row] if not i else []),
                           frame=digest(last if i == count-1 else [key, i])) for i in range(count)])
    end = doc['terminal']
    raw = sealed(body)
    end.update(match=key, session=body['session'], world=last['state'], tick=120*(count-1)+6, frame=last,
               snapshot=raw['sha256'])
    for player, cid in zip(end['context']['players'], p['controllers']):
        player['controller'] = cid
    s['subject']['target'], s['opponent']['target'] = 'loss', 'win'
    doc['global_frames'] = list(frames(end['context'], job, key, count))
    doc['snapshot'] = terminal.attach(raw, end, doc['global_frames'])
    opts = dict(tasks=[], stream=0, source='sim', period=15, economy_s=600, **json.loads(PROFILE))
    s.update(job=job, actor=p['config']['candidate'], opponent_id=p['config']['binding'], match=key,
             pool=p['pool'], hash=body['session'], seconds=end['tick']/2, evidence=digest(doc),
             artifact=digest(dict(pool=p['pool'], job=job, options=opts)))
    return s, doc


def batch(root, p, receipt, frozen=None, *, mixed=False):
    from four_net import g_data
    jobs = g_data._jobs(p, frozen is not None)
    schedule = dict(registration=digest(p), pool=p['pool'], jobs=digest(jobs), frozen=frozen, receipt=receipt)
    archive.write(root/'g-schedule.json.gz', schedule)
    keys = []
    for job in jobs:
        s, doc = handwritten(p, job, 11 if job == p['jobs'][job['split']][0] else 1)
        if mixed and job['split'] == 'calibration' and job['reverse']:
            snapshot = terminal.native(doc)
            doc['terminal']['end'].update(status='draw', winners=[])
            doc['snapshot'] = terminal.attach(snapshot, doc['terminal'], doc['global_frames'])
            s.update(status='draw', winners=[], evidence=digest(doc))
            s['subject']['target'] = s['opponent']['target'] = 'draw'
        folder = root/'games'/s['artifact']
        archive.write(folder/'evidence.json.gz', doc)
        archive.write(folder/'recording.json.gz', {})
        keys.append([s['artifact'], archive.write(folder/'summary.json.gz', s)])
    return archive.write(root/'g-index.json.gz', dict(schedule=schedule, games=keys))


def setUpModule():
    global BASE
    BASE = registration()


@unittest.skipUnless(NUMPY, 'optional NumPy')
class IndependentStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from four_net import g_data
        identity = dict(plan.catalog()['official'], name='official', difficulty='extreme',
                        seats={k: dict(program=digest('program'), xs=True) for k in ('1', '2')},
                        profile=BASE['profile'], case=digest(BASE['cases'][0]), auto_gather=False,
                        allow_approximate=False, mode='sim-per-xs', original_game=False, engine=BASE['engine'])
        cls.receipt = dict(schema='ab.loop.host.v1', identity=identity, binding=digest(identity),
                           difficulty='extreme', package=identity['package'], scopes=['castle-push'],
                           engine=BASE['engine'], runtime=BASE['engine'], per='passed', xs='passed',
                           observation_audit=digest('obs'), command_trace=digest('trace'), real_comparison=digest('de'),
                           unsupported=[], fallbacks=[])
        cls.config = dict(config(), binding=digest(identity), host=digest(cls.receipt))
        cls.p = g_data.register(cls.config)

    def test_all_archive_ancestors_and_mixed_roots(self):
        from four_net import g_archive as ga
        from pi_ppo_4628.bridge import output
        with TemporaryDirectory() as tmp:
            for marker in (ga.RUN, ga.FROZEN, ga.SCHEDULE, ga.INDEX):
                parent = Path(tmp)/marker
                parent.mkdir()
                (parent/marker).symlink_to(parent/'absent')
                for owner in (ga.RUN, ga.SCHEDULE, 'pi-ppo.json.gz'):
                    with self.subTest(marker=marker, owner=owner), self.assertRaises(ValueError):
                        output(parent/'missing'/'nested', create=True, resume=owner)
                    self.assertFalse((parent/'missing').exists())
            shared = Path(tmp)/'mixed'
            archive.write(shared/ga.RUN, {})
            archive.write(shared/ga.SCHEDULE, {})
            for owner in (ga.RUN, ga.SCHEDULE, 'pi-ppo.json.gz'):
                with self.assertRaises(ValueError):
                    output(shared, create=True, resume=owner)

    def test_capture_protects_actual_inputs_and_recovers_exact_schedule(self):
        import os
        import sys
        from four_net import g_archive as ga, g_data, opponents
        from pi_match import contract
        with TemporaryDirectory() as tmp, patch.object(collect, 'dispatch', side_effect=RuntimeError('stop')) as call:
            home, p = Path(tmp), self.p
            engine, game, profile, weights = [home/n for n in ('engine', 'game', 'profile', 'weights')]
            for path in (engine, game, profile, weights):
                path.mkdir()
            sim = engine/'sim'
            sim.mkdir()
            study = NS(id=contract.STUDY, reference=p['reference'], **json.loads(PROFILE))
            actor = evidence.Policy(NS(sha256=self.config['candidate'], phases={'clone'}, net=NS(training=False)))
            actors = object.__new__(pool.Pool)
            actors.engine, actors.identity, actors.entries = p['engine'], p['pool'], p['entries']
            actors.models = {actor.sha256: actor}
            factory = opponents.Factory(game, self.receipt['identity'])
            actors.hosts = {self.config['binding']: pool.Host(self.receipt, factory)}

            def run(out):
                g_data.collect_open(self.config, digest(p), out, actors, study, input_roots=(profile, weights))

            with patch.dict(sys.modules, {'sim.session': NS()}), patch.object(ga.engines, 'package', return_value=sim):
                for dest in (home, engine, engine/'g-output', sim, sim/'missing'/'nested',
                             game, game/'out', profile, profile/'out', weights, weights/'out'):
                    with self.subTest(dest=dest), patch.object(os, 'mkdir', side_effect=AssertionError), \
                            patch.object(archive, 'write', side_effect=AssertionError), self.assertRaises(ValueError):
                        run(dest)
                self.assertEqual(list(engine.iterdir()), [sim])
                self.assertFalse(any(any(path.iterdir()) for path in (sim, game, profile, weights)))
                call.assert_not_called()
                out = home/'out'
                with self.assertRaisesRegex(RuntimeError, 'stop'):
                    run(out)
                twin = out/'.partial-abcdefgh'
                os.link(out/ga.SCHEDULE, twin)
                with self.assertRaisesRegex(RuntimeError, 'stop'):
                    run(out)
            bad = home/'foreign'
            archive.write(bad/ga.SCHEDULE, dict(registration=digest('other')))
            with patch.object(os, 'mkdir', side_effect=AssertionError), self.assertRaisesRegex(ValueError, 'digest'):
                run(bad)
            self.assertEqual(call.call_count, 2)
            (out/'.partial-bad').touch()
            with self.assertRaises(ValueError):
                run(out)
            self.assertTrue(twin.samefile(out/ga.SCHEDULE))
            self.assertEqual(call.call_count, 2)

    @unittest.skipUnless(TORCH, 'optional CPU Torch')
    def test_one_synthetic_adamw_update_restore_and_temperature(self):
        import math
        import os
        import torch
        from four_net import g_study
        from training.referee_value import learner, store
        from referee_trends import checkpoints
        with TemporaryDirectory() as tmp, patch.object(collect, 'dispatch', side_effect=AssertionError), \
                patch.object(collect, 'play', side_effect=AssertionError):
            samples, out = Path(tmp)/'open', Path(tmp)/'run'
            pin = batch(samples, self.p, self.receipt, mixed=True)
            def reopen():
                return g_study.Study(self.config, digest(self.p), samples, pin, fixture=True)
            first = reopen()
            result = first.step(out, first.key)
            tip = result['tip']
            path = out/'g-step-001.json.gz'
            state = store.read(path, tip)['state']
            self.assertEqual((state['epoch'], state['updates'], len(state['curve'])), (1, 1, 1))
            self.assertTrue(state['plan']['binding']['synthetic'])
            self.assertTrue(math.isfinite(state['curve'][0]) and state['curve'][0] > 0)
            progress = checkpoints._progress('history', state, None)
            norm = progress['weighted_rms_grad_norm']
            self.assertTrue(math.isfinite(norm) and norm > 0)
            self.assertNotEqual(progress['before'], progress['after'])
            twin = out/'.partial-abc12345'
            os.link(path, twin)
            resumed = reopen()
            self.assertEqual(resumed.resume(out, tip)['updates'], 0)
            with resumed._restore(out, tip) as (_, restored, _, net, _):
                self.assertTrue(all(t.device.type == 'cpu' and torch.isfinite(t).all() for t in net.parameters()))
                self.assertEqual(g_study._weights(net), state['model']['tensors'])
                opt = g_study._optimizer(net, resumed.p['learner'], restored)
                self.assertEqual(learner._dump(opt, net.parameters()), state['optimizer'])
                self.assertEqual(restored, state)
            with self.assertRaisesRegex(ValueError, 'budget exhausted'):
                resumed.step(out, tip)
            frozen = resumed.freeze(out, tip)['frozen']
            bundle = store.read(out/g_study.FROZEN, frozen)
            self.assertEqual(digest(first._final(state, tip)), frozen)
            cal = bundle['model']['calibration']
            self.assertEqual(cal['data'], resumed.run['data']['calibration'])
            self.assertTrue(all(math.isfinite(cal[k]) and cal[k] > 0 for k in ('temperature', 'before', 'after')))
            self.assertFalse(cal['at_bound'])
            self.assertLess(cal['after'], cal['before'])
            self.assertTrue(twin.samefile(path))
            self.assertFalse(bundle['report']['promotion'] or bundle['report']['reward'])

    def test_registration_split_exclusion_and_approval(self):
        from four_net import g_data
        p = self.p
        self.assertEqual(p['windows'], [60, 300, 600])
        self.assertFalse(p['promotion'] or p['reward'] or p['training_eligible'])
        self.assertEqual(len(set(sum(p['seeds'].values(), []))), 8)
        self.assertTrue(set(sum(BASE['seeds'].values(), [])).isdisjoint(sum(p['seeds'].values(), [])))
        for cfg in (dict(self.config, candidate=digest('new')), dict(self.config, cohort=1),
                    dict(self.config, transfer={'g': [digest('a'), digest('b')]}),
                    dict(self.config, families=dict(train=2, dev=2, test=2)), dict(self.config, opponent='pressure')):
            with self.assertRaises(ValueError):
                g_data.checked(cfg, digest(p))
        with patch.object(collect, 'dispatch') as dispatch, self.assertRaises(ValueError):
            g_data.collect_open(self.config, digest('unapproved'), None, None, None)
        dispatch.assert_not_called()

    def test_cli_registration_and_no_implicit_collection(self):
        from four_net import g_study
        with TemporaryDirectory() as tmp, patch.object(collect, 'dispatch') as dispatch:
            root = Path(tmp)
            path = root/'config.json'
            path.write_text(json.dumps(self.config))
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(g_study.main(['register', '--config', str(path)]), 0)
            registration_id = unseal(json.loads(out.getvalue()))['registration']
            self.assertEqual(registration_id, digest(self.p))
            with redirect_stdout(StringIO()) as out:
                code = g_study.main(['check', '--config', str(path), '--registration', registration_id,
                                     '--samples', str(root/'absent'), '--evidence', digest('approval')])
            self.assertEqual(code, 3)
            self.assertFalse((root/'absent').exists())
            dispatch.assert_not_called()

    def test_reuse_requires_all_open_jobs_and_pinned_pair(self):
        from four_net import g_data
        from four_net.opponents import Factory
        from pi_match import contract
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'approved'
            pin = batch(root, self.p, self.receipt)
            expanded = dict(self.config, families=dict(self.config['families'], train=3),
                            reuse=dict(registration=digest(self.p), evidence=pin))
            p = g_data.register(expanded)
            old = g_data._reuse(p, self.config, root)
            self.assertEqual(len(old), 12)
            self.assertEqual(len(set(map(digest, g_data._jobs(p, False)))-old.keys()), 2)
            self.assertTrue(old.keys().isdisjoint(map(digest, p['jobs']['test'])))
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                g_data._reuse(g_data.register(dict(expanded, candidate=digest('new'))), self.config, root)
            with self.assertRaisesRegex(ValueError, 'approval'):
                g_data._host(p, dict(self.receipt, difficulty='hardest'))
            # Feed the published records through the host path and stop at dispatch.
            actor = evidence.Policy(NS(sha256=p['config']['candidate'], phases={'clone'}, net=NS(training=False)))
            actor.infer = lambda *a, **kw: dict(pi=[float(k == 6) for k in range(40)], critic=.25)
            actors = object.__new__(pool.Pool)
            actors.engine, actors.identity, actors.entries = p['engine'], p['pool'], p['entries']
            actors.models = {actor.sha256: actor}
            actors.hosts = {p['config']['binding']: pool.Host(self.receipt, Factory(Path('unused'),
                                                                                self.receipt['identity']))}
            study = NS(id=contract.STUDY, reference=p['reference'], **json.loads(PROFILE))
            with patch.object(collect, 'dispatch', side_effect=RuntimeError('stop before spawn')) as dispatch, \
                    self.assertRaisesRegex(RuntimeError, 'stop before spawn'):
                g_data.collect_open(expanded, digest(p), Path(tmp)/'next', actors, study, reuse=(self.config, root))
            self.assertEqual(dispatch.call_args.args[2], p['jobs']['train'][-2:])

    def test_two_seat_history_and_changed_measurements(self):
        from four_net import g_data
        job = self.p['jobs']['train'][0]
        s, doc = handwritten(self.p, job, 11)
        g_data._game(self.p, job, s, doc, self.receipt)
        frame = doc['global_frames'][-1]
        index = schema.V4.names.index('per_s_600.population.used')
        self.assertNotEqual(*[r['values'][index] for r in frame['players']])
        with patch.dict(frame['players'][1], {'values': frame['players'][0]['values']}), self.assertRaises(ValueError):
            g_data._frames(self.p, job, doc)
        with patch.dict(frame, split='test'), self.assertRaises(ValueError):
            g_data._frames(self.p, job, doc)
        with patch.dict(frame['context']['players'][0], controller={'type': 'external', 'version': digest('other')}), \
                self.assertRaisesRegex(ValueError, 'version'):
            g_data._frames(self.p, job, doc)
        with self.assertRaisesRegex(ValueError, 'registration'):
            g_data._game(self.p, self.p['jobs']['test'][0], s, doc, self.receipt)

    @unittest.skipUnless(TORCH, 'optional CPU Torch')
    def test_transfer_leaves_vocabulary_dependent_layers_fresh(self):
        from four_net import g_data, g_study
        from tests.test_four_net import Boundaries
        from training.referee_value import inputs, model
        _, spec = Boundaries().g_inputs()
        transfer = {k: pins()[k] for k in ('g', 'calibration')}
        p = g_data.register(dict(self.config, transfer=transfer))
        old = model.Referee(inputs.sizes(spec), architecture='shared', width=8, seed=89)
        fresh = g_study._initial(self.p, spec, None)
        with patch.object(referee, 'load', return_value=NS(net=old)) as loader:
            migrated = g_study._initial(p, spec, {})
        loader.assert_called_once()
        weights = g_study._weights(migrated)
        for k, v in weights.items():
            source = fresh if k.startswith(('player.0.', 'head.0.')) else old
            self.assertEqual(v, g_study._weights(source)[k])

    @unittest.skipUnless(TORCH, 'optional CPU Torch')
    def test_native_study_pins_resume_freeze_and_read_only_forward(self):
        from four_net import g_data, g_study
        from training.referee_value import inputs, store
        import torch
        with TemporaryDirectory() as tmp, patch.object(collect, 'dispatch') as dispatch, \
                patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError), \
                patch.object(g_study, '_epoch', side_effect=AssertionError):
            root = Path(tmp)
            samples, out = root/'open', root/'study'
            pin = batch(samples, self.p, self.receipt)
            with self.assertRaisesRegex(ValueError, 'digest'):
                g_study.Study(self.config, digest(self.p), samples, digest('foreign'))
            experiment = g_study.Study(self.config, digest(self.p), samples, pin)
            checked = experiment.check()
            self.assertIn('too-few-supported-openings/train', checked['protocol']['hold'])
            self.assertEqual(inputs.history_support(experiment.spec), [60, 300, 600])
            self.assertEqual(set(experiment.parts), set(g_data.OPEN))
            with self.assertRaises(ValueError):
                g_study._prepare(self.p, dict(experiment.parts, test=experiment.parts['dev']))
            with self.assertRaises(ValueError):
                g_study._prepare(self.p, dict(experiment.parts, train=experiment.parts['dev']))
            with self.assertRaises(ValueError):
                experiment.load(out, digest('missing'))
            with self.assertRaisesRegex(ValueError, 'unfinished'):
                experiment.freeze(out, checked['run'])
            with self.assertRaises(ValueError):
                experiment.collect_test(out, digest('missing'), root/'test', None, None)
            dispatch.assert_not_called()
            tip = handwritten_checkpoint(out, experiment)
            self.assertEqual(experiment.resume(out, tip)['updates'], 0)
            with self.assertRaisesRegex(ValueError, 'tip mismatch'):
                experiment.resume(out, digest('wrong'))
            with patch.dict(experiment.parts['train'].meta[0], split='test'), self.assertRaisesRegex(
                    ValueError, 'changed G study inputs'):
                experiment.step(out, tip)
            report = experiment.freeze(out, tip)
            self.assertFalse(report['promotion'])
            with self.assertRaisesRegex(ValueError, 'already frozen'):
                experiment.step(out, tip)
            frozen = report['frozen']
            g = experiment.load(out, frozen)
            self.assertFalse(g.net.training or any(t.requires_grad for t in g.net.parameters()))
            s, doc = handwritten(self.p, self.p['jobs']['test'][0])
            row, = g.score(doc, s)['rows']
            self.assertAlmostEqual(sum(row['probs']), 1.)
            with self.assertRaisesRegex(ValueError, 'outside'):
                g.score(doc, dict(s, job=self.p['jobs']['dev'][0]))
            with patch.dict(g.spec, vocab={}), self.assertRaisesRegex(ValueError, 'changed frozen'):
                g.score(doc, s)
            with self.assertRaisesRegex(ValueError, 'digest'):
                experiment.load(out, digest('unapproved'))
            test = root/'test'
            test_pin = batch(test, self.p, self.receipt, frozen)
            scored = experiment.test(out, frozen, test, test_pin)
            self.assertEqual(scored['test']['scores']['frames'], 14)
            self.assertFalse(scored['reward'] or scored['promotion'])
            with self.assertRaisesRegex(ValueError, 'selection'):
                g_data._load(self.p, test, test_pin)
            with self.assertRaisesRegex(ValueError, 'selection'):
                experiment.test(out, frozen, samples, pin)
            raw = store.read(out/g_study.FROZEN, frozen)['model']
            for change in [dict(calibration=None), dict(temperature=2.)]:
                bad = dict(raw, **change)
                with self.assertRaisesRegex(ValueError, 'invalid G identity'):
                    referee.Referee(bad, dict(model=digest(bad), report=g.report), g.calibration)


def handwritten_checkpoint(out, experiment):
    """Fabricated AdamW counters and tensors for the reader only. No forward gradients or fit."""
    import torch
    from training.referee_value import learner, model, store
    run, spec = experiment.run, experiment.spec
    net = deepcopy(experiment.initial)
    with torch.no_grad():
        net.head[2].weight.zero_()
        net.head[2].bias.zero_()
    n = run['rows']['train']
    fit = run['fits']['history']['settings']
    trained = dict(epochs=1, updates=1, rows=n, initial=run['initial'])
    artifact = model.export(net, view='history', width=8, seed=17, spec=spec, binding=run['binding'], trained=trained)
    optimizer = [dict(step=1., exp_avg=torch.zeros_like(t).tolist(), exp_avg_sq=torch.ones_like(t).tolist())
                 for t in net.parameters()]
    budget = dict(schema=learner.CHECKPOINT, settings=fit, binding=run['binding'], spec=digest(spec),
                  torch=run['runtime']['torch'], rows=n)
    state = dict(plan=budget, epoch=1, updates=1, initial=run['initial'], curve=[1.],
                 optimizer=optimizer, model=artifact)
    return store.write(out/'g-step-001.json.gz', dict(run=experiment.key, previous=experiment.key, state=state))
