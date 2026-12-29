"""Handwritten standard producer and passive G measurements. No simulator or official assets."""
from copy import deepcopy
import gzip
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from four_net import collect, evidence, g_data, g_standard as land, opponents, plan, runtime
from four_net import publication, standard, standard_domain, terminal
from pi_ppo import parents
from tests import test_standard_domain as public
from tests.test_four_net_g import frames
from training.loop import archive, data, identity, pool
from training.loop.protocol import digest, sealed
from training.referee_data import replay, schema


def fixture():
    cfg, receipt, cal = public.registration()
    warm = dict(reference=cfg['reference'], phases=['clone'], temperature=1., weights='untrained',
                vocab=dict(actor=['toy']))
    candidate = dict(reference=cfg['reference'], phases=['clone', 'ppo'], temperature=1., weights='fixture')
    cfg['heads'] = cal['heads'] = dict(pi=digest(warm))
    cfg['calibration'] = digest(cal)
    base = standard.registration(cfg)
    binding = receipt['binding']
    host = opponents.approved(receipt['identity'], Path('unused'), sealed(receipt), digest(receipt))
    hosts = dict(official=host)
    checks = standard.calibration(base, hosts, sealed(cal))
    with patch.object(standard_domain, 'initialize', return_value=warm), \
            patch.object(runtime.producer, 'runtime', return_value='public-fixture-only'):
        ex = standard_domain.bind(base, hosts, public.PUBLIC, dict(pi=None), checks, **public.SETTINGS)
    spec = ex.p
    authority = {k: spec['settings'][k] for k in ('scope', 'reserve', 'tactics', 'siege')}

    def actors(**models):
        entries, policies = {}, {}
        for name, weights in models.items():
            key = digest(weights)
            entries[name] = pool.entry('learned', 'checkpoint', sha256=key, **authority)
            def export(reference, *, phases, temperature, payload=weights):
                return dict(payload, reference=reference, phases=sorted(phases), temperature=temperature)
            policy = evidence.Policy(NS(net=NS(training=False, export=export), sha256=key, phases=set(weights['phases'])))
            policy.infer = lambda *args, **kwargs: dict(pi=[float(k == 6) for k in range(40)], critic=.25)
            policies[key] = policy
        entries['official'] = pool.entry('official', 'verified-script', sha256=binding)
        key = digest(dict(entries=entries, engine=spec['engine'], receipts={binding: digest(receipt)}))
        return NS(identity=key, engine=spec['engine'], entries=entries, models=policies,
                  hosts={binding: host}, trusted={digest(receipt)})

    ex.actors = actors
    config = dict(land=cfg, manifest=digest(spec), binding=binding, candidate=digest(candidate),
                  parents={digest(j): digest(['placeholder', j]) for jobs in spec['jobs'].values() for j in jobs},
                  families=dict(calibration=2, test=2), fit=dict(epochs=1, batch=128, seed=17))
    return config, ex, candidate


def written(actors, job, opts, count=1):
    """Actual menu/ledger format with invented observations at real 3-second boundaries."""
    receipt = next(iter(actors.hosts.values())).receipt
    template = dict(job, actors=['behavior', 'official'], subject='behavior')
    s, doc, _, _, _ = public.parent(template, receipt)
    body = terminal.native(doc)['body']
    actor = dict(actors.entries[job['subject']]['controller'])
    if opts['tasks']:
        actor.update(sample=True, stream=1)
    body['players']['1'] = actor
    key = body['branch'] = identity.match(identity.header(body))
    row, = doc['decisions']
    row.update(match=key, id=digest([key, 1, 0, 0]), behavior=actor['sha256'])
    doc['execution'][0]['decision'] = doc['jobs'][0]['decision'] = row['id']
    steps = 20*(count-1)+1
    script = doc['script']
    for i in range(1, steps):
        doc['execution'].extend(dict(tick=6*i, seat=s, issued=[], receipts=[], jobs=[], decision=None,
                                     suggested=None) for s in (1, 2))
        script['history'].append(dict(tick=6*i, commands=digest([[], []]), trace=digest([key, i])))
    script.update(scans=steps, acknowledged=steps, trace=script['history'][-1]['trace'])
    last = dict(ticks=6, state=digest(['world', key]))
    body.update(session=digest(['session', key]), execution=digest([doc['execution'], doc['jobs']]),
                tape=[dict(ticks=6, forced={}, decisions=digest([] if i else [row]),
                           frame=digest(last if i == steps-1 else [key, i])) for i in range(steps)])
    native = sealed(body)
    final = doc['terminal']
    final.update(snapshot=native['sha256'], match=key, session=body['session'], world=last['state'],
                 tick=6*steps, frame=last)
    final['context']['players'][0]['controller']['version'] = replay.controller_version(actor, 'balanced')
    doc['snapshot'] = terminal.attach(native, final, [])
    recording = {}
    if opts['tasks']:
        run = NS(session=NS(done=True, tick=final['tick']), error=None, intervened=False, match=key,
                 players={1: actor}, label=lambda seat: 'win', decisions=[row], family=job['family'],
                 seed=job['seed'], partition=job['split'], source='sim', ending='conquest',
                 _header=lambda: identity.header(body), snapshot=lambda: native)
        recording['ppo'] = [data.episode(run, 1, 'ppo', behavior=actor['sha256'], gamma=opts['gamma'], lam=opts['lam'])]
    s.update(job=job, match=key, pool=actors.identity, actor=actor['sha256'], seconds=steps*3,
             hash=body['session'], evidence=digest(doc), recording=digest(recording),
             artifact=parents._folder(Path('.'), actors, job, opts).name)
    return s, doc, recording


def tapped(original, job, count):
    s, doc, recording = deepcopy(original)
    final = doc['terminal']
    raw = list(frames(final['context'], job, s['match'], count))
    doc.update(snapshot=terminal.attach(terminal.native(doc), final, raw), global_frames=raw)
    return dict(s, job=job, evidence=digest(doc)), doc, recording


class StandardG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the exact combined Git identity on clean acceptance runs.
        cls.bot = plan.bot()
        if cls.bot['dirty']:
            cls.bot = dict(dirty=False, adapter=digest('public-code'), commit='b'*40)
        with patch.object(plan, 'bot', return_value=cls.bot):
            cfg, ex, candidate = fixture()
            base = land.register(cfg)
            temp = land.Adapter(base, digest(base), ex, candidate, ())
            cls.originals = {}
            for jobs in ex.p['jobs'].values():
                for job in jobs:
                    actors, opts = temp._settings(job)
                    original = written(actors, job, opts, 11 if job == jobs[0] else 1)
                    cfg['parents'][digest(job)] = digest(original[0])
                    cls.originals[digest(job)] = original
            cls.cfg, cls.ex, cls.candidate = cfg, ex, candidate
            cls.p = land.register(cfg)
            cls.host = land.Adapter(cls.p, digest(cls.p), ex, candidate, ())

    def test_standard_identity_versions_and_reservations(self):
        p = self.p
        self.assertEqual(p['cases'], [public.CONFIG['case']])
        self.assertEqual(p['profile'], public.ORDER)
        self.assertEqual([p['study'], p['reference']], [self.ex.study.id, self.ex.study.reference])
        self.assertEqual(self.ex.p['heads']['critic'], 'actor.baseline')
        self.assertEqual([self.ex.p['heads'][k] for k in ('v', 'q', 'g')], ['UNBOUND']*3)
        self.assertFalse(p['reward'] or p['promotion'] or p['training_eligible'])
        self.assertEqual([len(p['jobs'][s]) for s in (*g_data.OPEN, 'test')], [16, 8, 4, 4])
        self.assertEqual(p['gaps'], dict(replay=dict(train=8, dev=8), new=dict(train=8, calibration=4),
                                         after_freeze=dict(test=4)))
        by_family = {}
        for split, jobs in p['jobs'].items():
            for j in jobs:
                self.assertEqual(by_family.setdefault(j['family'], split), split)
                self.assertIn(j['seed'], self.ex.p['seeds'][split])
                self.assertEqual(j['actors'], [j['subject'], 'official'])
        self.assertEqual(len(by_family), 14)
        versions = {p['versions'][digest(j)][0]['version'] for j in p['jobs']['train']}
        self.assertEqual(len(versions), 3)
        self.assertEqual(p['controllers'][0]['type'], 'network')
        self.assertEqual(p['controllers'][1]['type'], 'external')
        with patch.object(plan, 'bot', return_value=self.bot), patch.object(collect, 'play', side_effect=AssertionError):
            for key in ('study', 'profile', 'reference'):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    land.register(dict(self.cfg, land=dict(self.cfg['land'], **{key: digest('other')})))
            with self.assertRaises(ValueError):
                land.register(dict(self.cfg, parents={}))
            with self.assertRaises(ValueError):
                land.Adapter(p, digest(p), self.ex, dict(self.candidate, weights='different'), ())
            for k, wrong in (('bot', dict(self.bot, commit='a'*40)), ('engine', digest('old')),
                             ('simulator', dict(p['simulator'], revision='f'*40)), ('profile', digest('reordered'))):
                # Even a fresh manifest pin must agree with the G registration.
                with self.subTest(field=k), patch.dict(self.ex.p, {k: wrong}), self.assertRaises(ValueError):
                    stale = dict(p, config=dict(p['config'], manifest=digest(self.ex.p)))
                    land.Adapter(stale, digest(stale), self.ex, self.candidate, ())
            model = self.host.greedy.models[self.cfg['candidate']]
            with patch.object(model.net, 'export', return_value={}), self.assertRaisesRegex(ValueError, 'policy'):
                self.host._check()

    def test_replay_to_frame_consumer_and_tampering(self):
        job = self.p['jobs']['train'][0]
        original = self.originals[digest(job)]
        self.assertEqual(original[1]['global_frames'], [])
        tape = terminal.native(original[1])['body']['tape']
        with patch.object(collect, 'play', return_value=tapped(original, dict(job, stage='independent'), 11)) as play:
            item = self.host._produce(job, tape)
        self.assertEqual(play.call_args.kwargs['expected'], tape)
        self.assertEqual(play.call_args.args[2]['tasks'], ['ppo'])
        s, doc, record = self.host._consume(job, item)
        self.assertEqual(record['end_tick'], 1206)
        self.assertEqual(item['parent'], digest(original[0]))
        self.assertEqual(s['actor'], self.cfg['land']['heads']['pi'])
        self.assertEqual(s['opponent_id'], self.cfg['binding'])
        self.assertEqual([f['tick'] for f in doc['global_frames']], list(range(0, 1201, 120)))
        for w in (60, 300, 600):
            col = schema.V4.names.index(f'per_s_{w}.population.used')
            for i, f in enumerate(doc['global_frames']):
                for seat, row in enumerate(f['players'], 1):
                    self.assertEqual(row['mask'][col], int(i*60 >= w))
                    self.assertAlmostEqual(row['values'][col], round(seat/60, 6) if i*60 >= w else 0)
        changes = {
            'version': lambda x: x.update(schema='old'),
            'identity': lambda x: x['summary'].update(actor=digest('foreign')),
            'opponent': lambda x: x['summary'].update(opponent_id=digest('foreign')),
            'family': lambda x: x['summary']['job'].update(family='wrong'),
            'seed': lambda x: x['summary']['job'].update(seed=9),
            'partition': lambda x: x['document']['global_frames'][0].update(split='test'),
            'missing': lambda x: x['document']['global_frames'].pop(),
            'time': lambda x: x['document']['global_frames'][1].update(tick=121),
            'frequency': lambda x: x['document']['global_frames'][1].update(hz=1),
            'seat': lambda x: x['document']['global_frames'][0]['players'].reverse(),
            'trend': lambda x: x['document']['global_frames'][-1]['players'][1]['values'].__setitem__(col, 0),
            'mask': lambda x: x['document']['global_frames'][0]['players'][1]['mask'].__setitem__(col, 1),
            'controller': lambda x: x['document']['terminal']['context']['players'][0]['controller'].update(
                version=digest('different policy')),
            'script': lambda x: x['document']['terminal']['context']['players'][1]['controller'].update(
                version=digest('different script')),
            'terminal': lambda x: x['document']['terminal']['end'].update(winners=[2]),
        }
        for name, change in changes.items():
            bad = deepcopy(item)
            raw = terminal.native(bad['document'])
            change(bad)
            d = bad['document']
            d['snapshot'] = terminal.attach(raw, d['terminal'], d['global_frames'])
            bad['summary']['evidence'] = digest(d)
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.host._consume(job, bad)

    def publish_first(self, source):
        """Run the real standard CLI, fork, pipe, validation, proof export and pinned import for one fixture."""
        job = self.ex.p['jobs']['train'][0]
        key = digest(job)
        s, doc, recording = self.originals[key]
        tape = terminal.native(doc)['body']['tape']
        self.assertEqual(doc['global_frames'], [])
        inputs, config, proof = [source.parent/name for name in ('inputs', 'config', 'proof')]
        inputs.write_text('{}')
        config.write_text(json.dumps(self.cfg['land']))
        args = ['standard-sample', '--config', config, '--inputs', inputs, '--out', source,
                '--manifest', self.cfg['manifest']]

        def handwritten(actors, actual, options, *, expected=None):
            self.assertEqual(actual, job)
            self.assertEqual(expected, tape if (source/'round/games'/s['artifact']/'summary.json.gz').exists() else None)
            return written(actors, actual, options, 11)

        ctx = multiprocessing.get_context('fork')
        with patch.object(standard, 'load', return_value=self.ex), patch.object(collect, 'play', handwritten), \
                patch.object(collect.multiprocessing, 'get_context', return_value=ctx), \
                patch.object(land.Budget, 'room', return_value=True), \
                patch.object(evidence.visible, 'forward', return_value=(doc['decisions'][0]['outputs']['pi'], None, None)):
            code, fresh = public.invoke(*args, '--max-new-games', 1)
            self.assertEqual((code, fresh['reason']), (3, 'new-game-budget-reached'))
            self.assertEqual(fresh['replay_proofs'], {})
            code, checked = public.invoke(*args, '--max-replay-games', 1)
            self.assertEqual((code, checked['reason']), (3, 'new-game-budget-reached'))
            self.assertEqual(checked['game_budget']['replay']['used'], 1)
            receipt = checked['replay_proofs'][s['artifact']]
            self.assertEqual(receipt['manifest'], digest(self.ex.p))
            self.assertEqual(receipt['profile'], public.ORDER)
            self.assertEqual(receipt['schedule'], digest(archive.read(source/'round/schedule.json.gz')))
            self.assertEqual(receipt['summary'], self.cfg['parents'][key])
            for name, value in (('summary', s), ('recording', recording), ('evidence', doc)):
                path = source/'round/games'/s['artifact']/(name+'.json.gz')
                self.assertEqual(digest(archive.read(path, receipt[name])), digest(value))
            proof.write_text(json.dumps(sealed(checked)))
            with patch.object(collect, 'dispatch', side_effect=AssertionError), \
                    patch.object(archive, 'write', side_effect=AssertionError):
                code, reused = public.invoke(*args, '--replay-report', proof, '--replay-pin', digest(checked))
                self.assertEqual((code, reused['reason']), (3, 'new-game-budget-reached'))
                self.assertEqual(reused['game_budget']['replay']['reused'], 1)
        return key, sealed(checked)

    def test_completed_publication_required_even_with_pinned_replay_proof(self):
        with TemporaryDirectory() as tmp:
            source, root = Path(tmp)/'ppo', Path(tmp)/'g'
            key, proof = self.publish_first(source)
            s, doc, _ = self.originals[key]
            job, manifest = s['job'], self.cfg['manifest']
            actors, opts = self.host._settings(job)
            folder = source/'round/games'/s['artifact']
            marker = folder/publication.INTENT
            intent = archive.read(marker)
            self.assertEqual(intent['manifest'], manifest)
            self.assertTrue(s['synthetic'])
            self.assertFalse(s['training_eligible'] or s['promotion'])
            row, _, _ = collect._read(folder, job, actors, opts, manifest=manifest)
            self.assertEqual(row, s)
            self.assertEqual(self.host._parent(source, job), terminal.native(doc)['body']['tape'])
            with self.assertRaisesRegex(ValueError, 'manifest'):
                collect._read(folder, job, actors, opts)

            # Only the intent changes. Even the foreign manifest has a valid seal.
            changes = dict(manifest=digest('another approved run'), job=digest('another job'),
                           controllers=intent['controllers'][::-1], profile=digest('reordered'))
            faults = {k: dict(intent, **{k: v}) for k, v in changes.items()}
            for part in publication.PARTS:
                faults[part] = dict(intent, hashes=dict(intent['hashes'], **{part: digest('wrong file')}))
            faults.update(corrupt=None, linked=intent, missing=None)
            for fault, changed in faults.items():
                with self.subTest(fault=fault), patch.object(collect, 'dispatch', side_effect=AssertionError), \
                        patch.object(collect, 'play', side_effect=AssertionError), \
                        patch.object(archive, 'write', side_effect=AssertionError):
                    if fault == 'missing':
                        marker.unlink()
                    elif fault == 'corrupt':
                        marker.write_bytes(b'broken')
                    else:
                        marker.write_bytes(gzip.compress(json.dumps(sealed(changed)).encode()))
                        self.assertEqual(archive.read(marker), changed)
                        if fault == 'linked':
                            (source.parent/'foreign').hardlink_to(marker)
                    before = {p: (p.stat().st_ino, p.read_bytes()) for p in folder.iterdir()}
                    error = gzip.BadGzipFile if fault == 'corrupt' else ValueError
                    with self.assertRaises(error):
                        collect._read(folder, job, actors, opts, manifest=manifest)
                    with self.assertRaises(error):
                        self.host._parent(source, job)
                    with self.assertRaises(error):
                        self.host.collect_open(root, source=source, max_new_games=12, max_replay_games=16)
                    self.assertFalse(root.exists())
                    usage = {}
                    with self.assertRaises(error):
                        self.ex.execute('sample', source/'round', Mock(), None, max_new_games=1,
                                        max_replay_games=1, replay_report=proof, replay_pin=proof['sha256'],
                                        accounting=usage)
                    self.assertFalse(usage['replay_proofs'] or usage['game_budget']['replay']['reused'])
                    self.assertEqual([usage['game_budget'][k]['used'] for k in ('new', 'replay')], [0, 0])
                    self.assertEqual({p: (p.stat().st_ino, p.read_bytes()) for p in folder.iterdir()}, before)

    def test_producer_proof_passive_replay_and_immutable_open_reader(self):
        p, host = self.p, self.host
        with TemporaryDirectory() as tmp, patch.object(collect, 'play', side_effect=AssertionError) as play:
            source, root = Path(tmp)/'ppo', Path(tmp)/'g'
            first, _ = self.publish_first(source)
            blocked = host.collect_open(root, source=source, max_new_games=100)
            self.assertEqual(blocked['needed'], dict(new=12, replay=16))
            self.assertIn(first, blocked['missing']['replay'])
            self.assertEqual(blocked['status'], 'BLOCKED')
            self.assertEqual(host.collect_open(root, max_replay_games=100)['used'], dict(new=0, replay=0))
            self.assertFalse(root.exists())
            play.assert_not_called()
            for s, doc, recording in self.originals.values():
                if digest(s['job']) == first:
                    continue  # G must read the untouched worker originals.
                folder = source/'round'
                if s['job']['split'] == 'dev':
                    folder = folder/'dev'
                folder = folder/'games'/s['artifact']
                actors, opts = host._settings(s['job'])
                public.publish_synthetic(folder, actors, opts, self.cfg['manifest'], s, doc, recording)
            jobs = iter(sorted(g_data._jobs(p, False), key=lambda j: digest(j) not in self.originals))

            def capture(actors, tapped_job, opts, *, expected):
                job = next(jobs)
                self.assertEqual(tapped_job, dict(job, stage='independent'))
                count = 11 if job == p['jobs'][job['split']][0] else 1
                if digest(job) in self.originals:
                    original = self.originals[digest(job)]
                    self.assertEqual(expected, terminal.native(original[1])['body']['tape'])
                else:
                    self.assertIsNone(expected)
                    self.assertEqual(opts['tasks'], [])
                    original = written(actors, job, opts, count)
                return tapped(original, tapped_job, count)

            play.side_effect = capture
            with patch.object(land.Budget, 'room', return_value=True):
                result = host.collect_open(root, source=source, max_new_games=12, max_replay_games=16)
            self.assertEqual(result['used'], result['limits'])
            self.assertEqual(result['remaining'], dict(new=0, replay=0))
            play.side_effect = AssertionError
            cached = host.collect_open(root)
            self.assertEqual(cached['used'], dict(new=0, replay=0))
            self.assertEqual(cached['evidence'], result['evidence'])
            with patch.dict(host.p['config'], manifest=digest('different BOT')), self.assertRaises(ValueError):
                host.collect_open(root)
            item = archive.read(root/'games'/(first+'.json.gz'))
            original, doc, recording = self.originals[first]
            self.assertEqual(item['parent'], digest(original))
            self.assertEqual(item['summary']['job'], original['job'])
            self.assertEqual(digest(item['recording']), digest(recording))
            self.assertEqual(terminal.native(item['document']), terminal.native(doc))
            self.assertEqual(item['document']['terminal']['end'], dict(status='win', winners=[1], reason='conquest'))
            players = terminal.native(doc)['body']['players']
            self.assertEqual([players[str(i)]['sha256'] for i in (1, 2)],
                             [self.cfg['land']['heads']['pi'], self.cfg['binding']])
            for i, frame in enumerate(item['document']['global_frames']):
                self.assertEqual((frame['tick'], frame['hz']), (120*i, 2))
                self.assertEqual([a['controller'] for a in frame['context']['players']], p['versions'][first])
                for seat, row in enumerate(frame['players'], 1):
                    self.assertEqual(row['values'][schema.NAMES.index('population.used')], 10+seat*i)
                    for w in (60, 300, 600):
                        self.assertEqual(row['mask'][schema.V4.names.index(f'per_s_{w}.population.used')], int(i*60 >= w))
            opened, _ = host.load(p, root, result['evidence'])
            self.assertEqual(set(opened), set(g_data.OPEN))
            self.assertTrue(all((d.target == 0).all() for d in opened.values()))
            parts, spec, _, _ = land.g_study._prepare(p, opened, land._preflight)
            self.assertEqual(len(parts['train']), 26)
            self.assertEqual(len(dict(spec['vocab']['own'])['controller.version']), 4)
            with self.assertRaises(ValueError):
                host.load(p, root, result['evidence'], frozen=digest('other'))
            with self.assertRaises(ValueError):
                host.load(p, root, digest('stale'))
            self.assertEqual(play.call_count, 28)

    def test_separate_test_selection_and_forbidden_early_read(self):
        host, p = self.host, self.p
        frozen = digest('independent-approval-fixture')
        with TemporaryDirectory() as tmp, patch.object(collect, 'play', side_effect=AssertionError):
            root = Path(tmp)/'test'
            jobs = p['jobs']['test']
            schedule = host._schedule(jobs, frozen)
            archive.write(root/land.SCHEDULE, schedule)
            pins = {}
            for job in jobs:
                actors, options = host._settings(job)
                original = written(actors, job, options)
                s, doc, recording = tapped(original, job, 1)
                item = dict(schema=land.MEASUREMENT, registration=host.key, parent=None,
                            document=doc, summary=s, recording=recording)
                key = digest(job)
                pins[key] = archive.write(root/'games'/(key+'.json.gz'), item)
            pin = archive.write(root/land.INDEX, dict(schedule=schedule, games=pins))
            for selection in (None, digest('unrelated')):
                with self.assertRaises(ValueError):
                    host.load(p, root, pin, frozen=selection)
            data, seen = host.load(p, root, pin, frozen=frozen)
            self.assertEqual(set(data), {'test'})
            self.assertEqual(len(data['test']), 4)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                host.load(p, root, pin, frozen=frozen, exclude=seen)
