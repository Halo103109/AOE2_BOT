"""Handwritten traces and public rules. No simulator sessions, optimizer, game assets or real weights."""
from contextlib import contextmanager
from copy import deepcopy
import errno
import gzip
from hashlib import sha256
from importlib.util import find_spec
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from four_net import collect, curriculum, evidence, opponents, plan, runtime, standard, standard_domain, terminal
from four_net import publication, standard_evidence as facts
from four_net.rechecks import GameBudget
from pi_match import contract
from pi_ppo import parents
from tests.test_four_net import Receipt, invoke, parent_fixture
from tests.test_joint_review import PROFILE
from training.loop import archive, data, identity, pool, trace
from training.loop.protocol import digest, sealed
from training.open_parallel import guard
from training.referee_data import replay

CONFIG = plan.read(standard.DEFAULT)
GAME = CONFIG['case']['game']
PUBLIC = dict(rules=json.loads(PROFILE)['rules'], book=dict(stock=GAME['stock'], start=['toy']))
ORDER = contract.ordered_profile(**PUBLIC)
WARM = dict(vocab=dict(actor=['toy']))
PI = digest(WARM)
COST = [50, 0, 0, 0]
SETTINGS = dict(device='cpu', workers=1, batch=128)


def orders(seat):
    worker, tc = (seat << 32)+1, (seat << 32)+2
    return [dict(verb='gather', actor=worker), dict(verb='train', actor=tc, item='villager')]


def ledger():
    log, events, players = trace.Ledger([]), [], {}
    for seat in (1, 2):
        gather, train = orders(seat)
        issued = [gather, train]
        log.submit(seat, None, NS(tick=0, own=[]),
                   dict(issued=issued, suggested=None, overridden=[], override_causes=[], rally=None),
                   [Receipt(o['actor'], o['verb'], True, '') for o in issued])
        events.append(dict(event='queued', tick=0, actor=train['actor'], item='villager', cost=COST))
        players[str(seat)] = dict(stock=[160, 200, 100, 150], totals=dict(delivered=[10, 0, 0, 0], spent=COST))
    for seat in (1, 2):
        gather, train = orders(seat)
        events.extend([dict(event='delivery', tick=4, actor=gather['actor'], amount=10, resource='food'),
                       dict(event='trained', tick=5, actor=train['actor'], target=train['actor']+1,
                            owner=seat, kind_name='villager')])
    log.observe(log.rows, events, [])
    return log, dict(players=players, events=events)


def probe(seat, info, seed):
    log, raw = ledger()
    position = digest(['public-opening', seed, seat])
    record = dict(seat=seat, opening=position, seed=seed, reverse=False)
    branches = {}
    for level, key in [('extreme', 'program'), ('hardest', 'hardest_control')]:
        branch = dict(site=digest('site'), test='difficulty-extreme', observed=level,
                      taken=level == 'extreme', tick=0)
        branches[level] = dict(record, program=info['seats'][str(seat)][key], branch=branch,
                               scans=1, acknowledged=1, default_reads=0, helpers=[], approximations=[],
                               trace=digest(level))
    control = deepcopy(log.rows[seat-1])
    control['issued'].pop()
    control['receipts'].pop()
    control['jobs'] = []
    branches['hardest']['execution'] = list(log.rows)
    branches['hardest']['execution'][seat-1] = control
    for key, row in [('extreme', log.rows[seat-1]), ('hardest', control)]:
        branches[key]['history'] = [dict(tick=0, trace=branches[key]['trace'],
                                         commands=digest([row['issued'], row['receipts']]))]
    return dict(record, **branches, standard=raw, stop=6, execution=log.rows, jobs=log.jobs,
                totals=raw['players'][str(seat)]['totals'])


def registration():
    p = standard.registration(dict(CONFIG, profile=ORDER, heads=dict(pi=PI)))
    seats = {str(s): dict(program=digest(['extreme', s]), hardest_control=digest(['hardest', s]), xs=True)
             for s in (1, 2)}
    info = dict(name='official', scope=standard.SCOPE, seats=seats, engine=p['engine'], profile=ORDER,
                case=digest(CONFIG['case']), auto_gather=False, allow_approximate=False, difficulty='extreme',
                package=p['scripts']['official']['package'], mode='sim-per-xs', original_game=False)
    key = digest(info)
    spec = standard_domain.protocol(p, {'official': key}, **SETTINGS)
    probes = {str(s): probe(s, info, p['seeds']['calibration'][0]) for s in (1, 2)}
    de = dict(passed=True, difficulty='extreme', package=info['package'], original_game=True,
              case=info['case'], recording=digest('public-test-only'), differences=['unmeasured fixture'])
    host = dict(schema='ab.loop.host.v1', identity=info, binding=key, scopes=[standard.SCOPE], engine=p['engine'],
                runtime=p['engine'], package=info['package'], difficulty='extreme', per='passed', xs='passed',
                unsupported=[], fallbacks=[], observation_audit=digest('obs'),
                command_trace=digest(probes), real_comparison=digest(de))
    common = dict(profile=ORDER, reference=spec['reference'], study=spec['study'], heads=dict(pi=PI))
    cal = dict(common, domain=standard.SCOPE, case=info['case'], engine=p['engine'], split='calibration',
               status='passed', seeds=p['seeds']['calibration'], hosts=dict(official=dict(binding=key, de=de,
                                                                                         probes=probes)))
    cfg = dict(CONFIG, **common, calibration=digest(cal), hosts=dict(official=digest(host)))
    return cfg, host, cal


class Research(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.host, cls.cal = registration()
        cls.p = standard.registration(cls.cfg)

    def test_canonical_registration_and_disjoint_schedule(self):
        p = self.p
        self.assertEqual(p['missing'], [])
        self.assertFalse(p['promotion'] or p['automatic_progression'] or p['original_game'])
        spec = standard_domain.protocol(p, {'official': self.host['binding']}, **SETTINGS)
        self.assertEqual(spec['study'], self.cfg['study'])
        self.assertNotEqual(spec['reference'], contract.REFERENCE)
        self.assertEqual(spec['budget']['games'], dict(train=8, dev=8))
        self.assertEqual(spec['learner']['min_families'], 8)
        self.assertEqual(spec['limits']['min_families'], 32)
        self.assertEqual(spec['strict_percent'], dict(official=95, immortal=90, rehoboam=90))
        self.assertEqual(spec['terminal'], dict(win=1, draw=0, loss=-1, unresolved=None))
        self.assertNotIn('test', spec['jobs'])
        self.assertEqual(len(set(sum(p['seeds'].values(), []))), sum(map(len, p['seeds'].values())))
        for split, jobs in spec['jobs'].items():
            self.assertEqual({j['reverse'] for j in jobs}, {True, False})
            self.assertEqual({j['seed'] for j in jobs}, set(p['seeds'][split]))
            self.assertTrue(all(j['case']['game'] == GAME and j['opponent'] == 'official' for j in jobs))
        with self.assertRaises(ValueError):
            standard_domain.protocol(p, {'pressure': digest('other')}, **SETTINGS)
        for change in (dict(case=contract.target()['cases'][0]), dict(study=contract.STUDY),
                       dict(reference=contract.REFERENCE), dict(profile=contract.ORDERED_PROFILE),
                       dict(heads=dict(pi=contract.MODELS['warm'])), dict(teachers=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                standard.registration(dict(self.cfg, **change))

    def test_research_binding_without_q_g_and_no_implicit_four_head_admission(self):
        with TemporaryDirectory() as tmp, patch.object(standard, '_profile', return_value=(ORDER, PUBLIC)), \
                patch.object(opponents, 'identity', return_value=self.host['identity']), \
                patch.object(plan, 'bot', return_value=dict(dirty=False)), \
                patch.object(runtime.producer, 'runtime', return_value='test-only'), \
                patch.object(standard_domain, 'initialize', return_value=WARM), \
                patch.object(collect, 'play', side_effect=AssertionError):
            root = Path(tmp)
            paths = {k: str(root/k) for k in ('engine', 'profile', 'game', 'official', 'pi', 'calibration')}
            def write(name, obj):
                path = root/name
                path.write_text(json.dumps(obj))
                return path
            write('official', sealed(self.host))
            write('calibration', sealed(self.cal))
            inputs = write('inputs', paths)
            code, inspected = invoke('standard-inspect', '--inputs', inputs)
            self.assertEqual((code, inspected['status']), (0, 'INSPECTED_ONLY'))
            for k in ('reference', 'study', 'heads', 'profile'):
                self.assertEqual(inspected[k], self.cfg[k])
            cfg = write('config', self.cfg)
            args = ['--inputs', inputs, '--config', cfg]
            code, bound = invoke('standard-bind', *args)
            self.assertEqual((code, bound['status']), (0, 'BOUND'), bound.get('reason'))
            spec = bound['manifest']
            self.assertEqual(bound['manifest_sha256'], digest(spec))
            self.assertEqual(spec['heads']['critic'], 'actor.baseline')
            self.assertEqual([spec['heads'][k] for k in ('v', 'q', 'g')], ['UNBOUND']*3)
            self.assertFalse(spec['heads']['reward_from_g'])
            out = root/'out'
            for cmd in ('sample', 'fit', 'audit', 'verify'):
                cap = ['--max-new-games', 1] if cmd in ('sample', 'audit') else []
                code, report = invoke('standard-'+cmd, *args, '--out', out, '--manifest', digest('bad'), *cap)
                self.assertEqual((code, report['reason']), (3, 'standard manifest identity mismatch'))
                self.assertFalse(out.exists())
            code, report = invoke('standard-sample', *args, '--out', root/'profile',
                                  '--manifest', bound['manifest_sha256'], '--max-new-games', 1)
            self.assertEqual(code, 3)
            self.assertFalse((root/'profile').exists())
            with patch.object(runtime.Experiment, 'execute', return_value=dict(status='stub')) as stage, \
                    patch('four_net.__main__.Budget.room'):
                for cmd in ('sample', 'fit', 'audit', 'verify'):
                    cap = ['--max-new-games', 1] if cmd in ('sample', 'audit') else []
                    code, report = invoke('standard-'+cmd, *args, '--out', out,
                                          '--manifest', bound['manifest_sha256'], *cap)
                    self.assertEqual((code, report['status']), (0, 'stub'), report.get('reason'))
                    self.assertEqual(stage.call_args.args[:2], (cmd, out/'round'))
                    self.assertEqual(stage.call_args.kwargs['max_new_games'], 1 if cap else None)
                self.assertEqual(archive.read(out/'pi-ppo.json.gz'), spec)
            for name in ('game', 'official', 'calibration', 'pi'):
                partial = {k: v for k, v in paths.items() if k != name}
                code, reason = invoke('standard-check', '--inputs', write('partial', partial), '--config', cfg)
                self.assertEqual((code, reason['status']), (3, 'BLOCKED'))
            full = dict(self.cfg, heads={k: digest(k) for k in plan.ROLES})
            cal = dict(self.cal, heads=full['heads'])
            write('calibration', sealed(cal))
            full['calibration'] = digest(cal)
            code, report = invoke('standard-check', '--inputs', inputs, '--config', write('four', full))
            self.assertEqual((code, report['reason']), (3, 'independent-standard-heads-and-evaluation-required'))

    def test_unchanged_control_and_unbound_evidence_block_even_with_new_seals(self):
        sample = self.cal['hosts']['official']['probes']['2']
        info = self.host['identity']
        self.assertEqual(standard._contrast(sample, info, 2, self.p)['first_difference'], 0)
        identical = deepcopy(sample)
        control = identical['hardest']
        control['execution'] = identical['execution']
        control['history'][0]['commands'] = identical['extreme']['history'][0]['commands']
        with self.assertRaisesRegex(ValueError, 'no effective difficulty contrast'):
            standard._contrast(identical, info, 2, self.p)
        for obj, change in [(sample['hardest'], dict(execution=sample['execution'])),
                            (sample['hardest'], dict(acknowledged=0)), (sample['extreme'], dict(default_reads=1)),
                            (sample['extreme']['branch'], dict(taken=False)), (sample['hardest'], dict(reverse=True)),
                            (sample, dict(seed=self.p['seeds']['train'][0])),
                            (sample, dict(stop=4)), (sample['jobs'][1], dict(paid=None)),
                            (sample['jobs'][1], dict(cancelled=5)), (sample['jobs'][1], dict(completed=None)),
                            (sample['standard']['players']['2'], dict(stock=[200]*4))]:
            with self.subTest(change=change), patch.dict(obj, change), self.assertRaises(ValueError):
                standard._contrast(sample, info, 2, self.p)
        for target, change in [(self.cal, dict(domain='castle-push')), (self.cal, dict(split='train')),
                               (self.cal['hosts']['official']['de'], dict(original_game=False)),
                               (self.cal['hosts']['official']['de'], dict(difficulty='hardest'))]:
            with patch.dict(target, change), self.assertRaises(ValueError):
                cfg = dict(self.cfg, calibration=digest(self.cal))
                host = dict(self.host, real_comparison=digest(self.cal['hosts']['official']['de']))
                standard.calibration(dict(self.p, requested=cfg), {'official': NS(receipt=host)}, sealed(self.cal))

    def test_profile_preflight_checks_native_start_castle_book_and_original_order(self):
        modules = {'sim.match': NS(openings=lambda book=None: book or PUBLIC['book']),
                   'sim.rules': NS(Rules=NS(from_dict=lambda rules: NS(fingerprint=digest(rules))))}
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch.object(standard.engines, 'checkout'), patch.object(standard.engines, 'running'), \
                patch('tools.loop_reference.use_engine'), patch('pi_ppo_4628.probe.python_backend'), \
                patch.object(pool, 'build_id', return_value=standard.schema.V4.sources):
            paths = dict(engine=Path(tmp), profile=Path(tmp))
            (Path(tmp)/'match.rules.json').write_text(json.dumps(PUBLIC['rules']))
            book = Path(tmp)/'combined.json'
            book.write_text(json.dumps(PUBLIC['book']))
            self.assertEqual(standard._profile(self.p, paths), (ORDER, PUBLIC))
            for changed in (dict(reversed(list(PUBLIC['book'].items()))), json.loads(PROFILE)['book'],
                            dict(PUBLIC['book'], stock=[0]*4), dict(PUBLIC['book'], start=['other'])):
                book.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, 'wrong standard profile'):
                    standard._profile(self.p, paths)

    def test_wrong_weights_and_reference_before_native_model(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'loose.json'
            path.write_text(json.dumps(WARM))
            with self.assertRaisesRegex(ValueError, 'adaptation JSON'):
                standard_domain.initialize(path, {})
        with patch.object(plan, 'bot', return_value=dict(dirty=False)), \
                patch.object(runtime.producer, 'runtime', side_effect=AssertionError):
            p = dict(self.p, requested=dict(self.cfg, reference=digest('other')))
            with self.assertRaisesRegex(ValueError, 'study or reference'):
                standard_domain.bind(p, {'official': NS(receipt=self.host)}, PUBLIC, {}, {}, **SETTINGS)

    @unittest.skipUnless(find_spec('torch'), 'optional read-only CPU tensor transfer')
    def test_only_the_actor_and_its_vocabulary_transfer(self):
        from training.loop.rich import Structured
        source = Structured(8, ['toy']).export(contract.REFERENCE, phases=['clone'])
        source['tensors'].update({'actor.baseline.bias': [0.], 'actor.baseline.weight': [[0.]*8]})
        spec = dict(learner=dict(width=8), initialization=dict(fresh_seed=1), reference=digest('standard'))
        with patch.dict(contract.MODELS, warm=digest(source)), \
                patch.object(contract, 'accepted', return_value=dict(warm=source)):
            result = standard_domain.initialize(standard.DEFAULT, spec)
        self.assertEqual(result['reference'], spec['reference'])
        self.assertEqual(result['vocab'], dict(actor=['toy'], reference=[], intervention=[]))
        for key, value in source['tensors'].items():
            if key.startswith('actor.'):
                self.assertEqual(result['tensors'][key], value)

    def test_loader_compiles_both_seats_and_rejects_changed_package_before_start(self):
        # Instrument the loader boundary with a tiny public byte string. No VM or session.
        files = {'ai/toy.per': b'public fixture'}
        package = digest({k: sha256(v).hexdigest() for k, v in files.items()})
        scripts = dict(official=dict(self.p['scripts']['official'], package=package))
        def load(source, entry, game, seat, *, defines, per_root, xs_root):
            self.assertEqual(game, GAME)
            self.assertTrue({'dark-age-start', 'low-resources-start', 'random-map', 'arabia-map'} <= set(defines))
            return NS(defines=[*defines, f'up-player-{seat}'], rules=[1], includes=[], files={},
                      digest=digest([seat, defines]))
        modules = {'sim.match': NS(Match=dict), 'sim.per.host_scenario': NS(load_for_match=load),
                   'sim.per.host_services': NS(Services=object), 'sim.per.sources': NS(MappingSource=dict),
                   'sim.per.host': NS(inspect=lambda *args, **kwargs: dict(gaps=[]))}
        with patch.dict(sys.modules, modules), patch.object(opponents.teachers, 'packages',
                return_value={'official': (files, 'ai/toy.per')}) as read:
            info = opponents.identity(dict(self.p, scripts=scripts), 'official', Path('unused'))
            self.assertEqual(read.call_count, 4)
            for seat in ('1', '2'):
                item = info['seats'][seat]
                self.assertIn('difficulty-extreme', item['defines'])
                self.assertNotEqual(item['program'], item['hardest_control'])
            files['ai/toy.per'] = b'changed'
            with self.assertRaisesRegex(ValueError, 'wrong official build'):
                opponents.Factory(Path('unused'), info)(seat=2, settings=GAME, seed=1,
                                                         reverse=False, rules={}, book={})


def parent(job, host, *, outcome='win'):
    """One handwritten frame, bound to the native menu, ledger, tape and terminal readers."""
    s, doc, actors, _ = parent_fixture(dict(engine=host['engine'], jobs=dict(dev=[job])))
    sample = job['split'] == 'train'
    options = dict(PUBLIC, tasks=['ppo'] if sample else [], period=15, source='sim', economy_s=600,
                   stream=int(sample))
    if sample:
        options.update(gamma=1, lam=.95)
    model = actors.models[s['actor']]
    model.sha256 = PI
    actors.models = {PI: model}
    key = host['binding']
    actors.entries = dict(behavior=pool.entry('learned', 'checkpoint', sha256=PI),
                          official=pool.entry('official', 'verified-script', sha256=key))
    actors.hosts = {key: opponents.approved(host['identity'], Path('unused'), sealed(host), digest(host))}
    actors.trusted = {digest(host)}
    original = terminal.native(doc)['body']
    header = identity.header(original)
    spec = json.loads(header['specification'])
    header.update(specification=json.dumps(dict(spec, **PUBLIC)), players={
        '1': dict(actors.entries['behavior']['controller']), '2': actors.entries['official']['controller']})
    if sample:
        header['players']['1'].update(sample=True, stream=1)
    match = identity.match(header)
    row, = doc['decisions']
    row.update(match=match, id=digest([match, 1, 0, 0]), behavior=PI, issued=orders(1), split=job['split'])
    log, raw = ledger()
    log.rows[0].update({k: row[k] for k in ('action', 'suggested', 'mask', 'permission')})
    log.rows[0]['decision'] = log.jobs[0]['decision'] = row['id']
    final = doc['terminal']
    final.update(standard=digest(raw), match=match)
    for player in final['context']['players']:
        seat = player['side']
        cfg = header['players'][str(seat)]
        player.update(age=1, population_cap=200,
                      controller=dict(type=cfg['kind'], version=replay.controller_version(cfg, 'balanced')))
    if outcome == 'unresolved':
        final['tick'] = GAME['limit_s']*GAME['hz']
        final['frame']['ticks'] = final['tick']
        final['context']['rules']['at_time_limit'] = 'score'
        final['end']['reason'] = 'score'
    elif outcome == 'loss':
        final['end']['winners'] = [2]
    elif outcome == 'draw':
        final['end'].update(status='draw', winners=[])
    snap = sealed(dict(header, branch=match, session=final['session'], execution=digest([log.rows, log.jobs]),
                       tape=[dict(ticks=final['tick'], frame=digest(final['frame']), forced={}, decisions=digest([row]))]))
    final['snapshot'] = snap['sha256']
    doc.update(standard=raw, execution=log.rows, jobs=log.jobs, snapshot=terminal.attach(snap, final, []))
    doc['script'].update(program=host['identity']['seats']['2']['program'], history=[
        dict(tick=0, trace=doc['script']['trace'], commands=digest([orders(2), log.rows[1]['receipts']]))])
    s.update(synthetic=True, training_eligible=False, promotion=False,
             actor=PI, opponent_id=key, match=match, evidence=digest(doc), status=final['end']['status'],
             seconds=final['tick']/GAME['hz'], ending=final['end']['reason'], winners=final['end']['winners'])
    for seat, side in enumerate(('subject', 'opponent'), 1):
        target = outcome if seat == 1 else {'win': 'loss', 'loss': 'win'}.get(outcome, outcome)
        s[side].update(accepted_trace=digest([[0, order] for order in orders(seat)]),
                       paid_trace=digest([[0, orders(seat)[1]['actor'], 'villager', 'train', COST]]),
                       target=target, produced={'villager': 1}, delivered=[10, 0, 0, 0], income=10)
    inputs = {}
    if sample:
        run = NS(session=NS(done=True, tick=final['tick']), error=None, intervened=False, match=match,
                 players={1: header['players']['1']}, label=lambda seat: outcome, decisions=[row],
                 family=job['family'], seed=job['seed'], partition=job['split'], source='sim', ending=s['ending'],
                 _header=lambda: header, snapshot=lambda: snap)
        inputs['ppo'] = [data.episode(run, 1, 'ppo', behavior=PI)]
    s['recording'] = digest(inputs)
    return s, doc, inputs, actors, options


def publish_synthetic(folder, actors, options, manifest, summary, doc, recording):
    """Create a fresh handwritten fixture in worker publication order. Never retrofit an archive."""
    folder.mkdir(parents=True)
    parts = dict(summary=summary, evidence=doc, recording=recording)
    hashes = {name: digest(value) for name, value in parts.items()}
    intent = publication.intent(folder, actors, summary['job'], options, hashes, manifest)
    archive.write(folder/publication.INTENT, intent)
    for name in publication.PARTS:
        archive.write(folder/(name+'.json.gz'), parts[name])


class ProofAndRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, cls.host, _ = registration()
        cls.p = standard_domain.protocol(standard.registration(cfg), {'official': cls.host['binding']}, **SETTINGS)
        cls.p['warm'] = PI
        cls.jobs = cls.p['jobs']['train']

    def test_actual_ppo_episode_credit_and_unresolved_denominator(self):
        rows = []
        for outcome, score in [('win', 1), ('draw', 0), ('loss', -1), ('unresolved', None)]:
            s, doc, inputs, actors, options = parent(self.jobs[len(rows)], self.host, outcome=outcome)
            rec = evidence.check(doc, s, inputs, actors, options)
            self.assertEqual(rec['result'], outcome)
            self.assertFalse(facts.holds([rec]))
            self.assertEqual(rec['economy']['opponent']['produced'], dict(villager=1))
            ds = data.dataset('ppo', episodes=inputs['ppo'], reference=self.p['reference'], engine=s['engine'],
                              salt=self.p['salt'], split='train', behavior=PI)
            self.assertEqual(ds['audits'][0]['target'], outcome)
            if score is None:
                self.assertEqual(ds['rows'], [])
            else:
                point, = ds['rows']
                self.assertEqual((point['reward'], point['value'], point['return']), (score, .25, score))
            rows.append(s)
        self.assertEqual(curriculum.counts(rows), dict(win=1, draw=1, loss=1, timeout=1, failure=0))

    def test_economy_and_profile_tampering_even_with_new_digests(self):
        s, doc, inputs, actors, opts = parent(self.jobs[0], self.host)
        raw = doc['standard']
        for obj, change in [(raw['events'][0], dict(cost=[0]*4)), (raw['events'][3], dict(kind_name='knight')),
                            (raw['events'][2], dict(amount=0)), (raw['events'][2], dict(tick=7)),
                            (raw['players']['2'], dict(stock=GAME['stock'])),
                            (doc['jobs'][0], dict(cancelled=1)), (doc['jobs'][0], dict(completed=None)),
                            (doc['jobs'][0], dict(paid=1)), (doc['jobs'][0], dict(produced='wrong'))]:
            with self.subTest(change=change), patch.dict(obj, change), self.assertRaises(ValueError):
                facts.economy(raw, doc['jobs'], doc['execution'], 1, 6, GAME['stock'])
                facts.economy(raw, doc['jobs'], doc['execution'], 2, 6, GAME['stock'])
        with patch.dict(doc['script']['history'][0], commands=digest('other')), self.assertRaises(ValueError):
            evidence.check(doc, dict(s, evidence=digest(doc)), inputs, actors, opts)
        body = doc['snapshot']['body']
        spec = json.loads(body['specification'])
        spec['book'] = dict(reversed(list(spec['book'].items())))
        with patch.dict(body, specification=json.dumps(spec)), self.assertRaisesRegex(ValueError, 'profile order'):
            facts.profile(body, s['job'], actors, opts)
        with patch.dict(actors.entries['official'], origin='sim-proxy'), self.assertRaisesRegex(ValueError, 'script'):
            facts.profile(body, s['job'], actors, opts)
        with patch.dict(s, winners=[2]), self.assertRaises(ValueError):
            evidence.check(doc, s, inputs, actors, opts)
        doc['execution'][1]['receipts'][0]['accepted'] = False
        proof = facts.economy(raw, doc['jobs'], doc['execution'], 2, 6, GAME['stock'])
        self.assertEqual(facts.holds([dict(economy=dict(subject=dict(effective=True), opponent=proof))]),
                         ['ineffective-economy/opponent'])

    @contextmanager
    def workers(self, *, bad=None):
        """Linux fork inherits the handwritten play boundary. Use actual dispatch, _one, pipes and archives."""
        def play(actors, job, options, *, expected=None):
            outcome = 'loss' if job['reverse'] else 'win'
            s, doc, inputs, _, _ = parent(job, self.host, outcome=outcome)
            if expected is not None:
                self.assertEqual(terminal.native(doc)['body']['tape'], expected)
            if bad and job == bad[0]:
                bad[1](s, doc, inputs)
            return s, doc, inputs

        ctx = multiprocessing.get_context('fork')
        with patch.object(collect.multiprocessing, 'get_context', return_value=ctx), \
                patch.object(collect, 'play', play):
            yield NS(room=lambda *a, **kw: True, limits=NS(workers=1))

    def publish(self, root, actors, jobs, options):
        for j in jobs:
            folder = parents._folder(root, actors, j, options)
            outcome = 'loss' if j['reverse'] else 'win'
            s, doc, inputs, _, _ = parent(j, self.host, outcome=outcome)
            s['artifact'] = folder.name
            publish_synthetic(folder, actors, options, digest(self.p), s, doc, inputs)

    def interrupt(self, root, part, *, invalid=False, disk=False):
        """Die in the worker AFTER a real immutable write, before the next one or pipe reply."""
        job = self.jobs[0]
        _, doc, _, actors, opts = parent(job, self.host)
        folder = parents._folder(root, actors, job, opts)
        path = (folder/'quarantine' if invalid else folder)/(part+'.json.gz')
        write, pid = archive.write, os.getpid()

        def stop(file, value):
            key = write(file, value)
            if file == path and os.getpid() != pid:
                if disk:
                    raise OSError(errno.ENOSPC, 'fixture disk full')
                os._exit(71)
            return key

        bad = (job, lambda s, *_: s.update(evidence=digest('invalid'))) if invalid else None
        usage = GameBudget(1, 0, manifest=digest(self.p))
        with self.workers(bad=bad) as budget, patch.object(archive, 'write', stop), \
                self.assertRaises(collect.Failed if invalid else guard.Paused) as caught:
            collect.collect(root, actors, [job], opts, budget, (None,)*3, create=True, allowance=usage)
        self.assertEqual(usage.used, dict(new=1, replay=0))
        if not invalid:
            self.assertEqual(caught.exception.why, 'low-disk' if disk else 'interrupted-game-publication')
        self.assertTrue(path.exists())
        self.assertFalse((folder/'summary.json.gz').exists() or (folder/'failure.json.gz').exists())
        self.assertFalse((root/'results.json.gz').exists() or (folder/'receipt.json.gz').exists())
        return folder, actors, opts, doc['decisions'][0]['outputs']['pi']

    def test_interrupted_publication_needs_bound_replay_and_preserves_originals(self):
        job = self.jobs[0]
        for part in ('publication', 'evidence', 'recording'):
            with self.subTest(part=part), TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder, actors, opts, view = self.interrupt(root, part, disk=part == 'recording')
                saved = {p: (p.stat().st_ino, p.read_bytes()) for p in folder.iterdir()}
                intent = archive.read(folder/publication.INTENT)
                self.assertEqual((intent['job'], intent['seed'], intent['profile']), (digest(job), job['seed'], ORDER))
                self.assertEqual(intent['controllers'], [PI, self.host['binding']])
                new = int(part == 'publication')
                replay = 1-new
                with patch.object(collect, 'dispatch', side_effect=AssertionError), \
                        patch.object(archive, 'write', side_effect=AssertionError):
                    slate = collect.inventory(root, actors, [job], opts, Mock(), create=True, manifest=digest(self.p))
                    self.assertFalse(slate.cached or slate.pending)
                    self.assertEqual(slate.recoveries[folder.name]['receipt'], digest(intent))
                    with self.assertRaisesRegex(ValueError, 'missing scheduled'):
                        collect.collect(root, actors, [job], opts, Mock(), None, create=False,
                                        allowance=GameBudget(0, 1, manifest=digest(self.p)))
                    with self.assertRaisesRegex(ValueError, 'foreign interrupted'):
                        collect.collect(root, actors, [job], opts, Mock(), None, create=True,
                                        allowance=GameBudget(1, 1, manifest=digest('other')))
                    for usage in (GameBudget(0, 0, manifest=digest(self.p)),
                                  GameBudget(replay, new, manifest=digest(self.p))):
                        with self.assertRaisesRegex(guard.Paused, ('new' if new else 'replay')+'-game-budget'):
                            collect.collect(root, actors, [job], opts, Mock(), None, create=True, allowance=usage)
                        self.assertEqual(usage.used, dict(new=0, replay=0))
                        self.assertEqual(usage.required, replay)
                usage = GameBudget(new, replay, manifest=digest(self.p))
                with self.workers() as budget, patch.object(evidence.visible, 'forward', return_value=(view, None, None)):
                    rows, receipts = collect.collect(root, actors, [job], opts, budget, (None,)*3,
                                                     create=True, allowance=usage)
                self.assertEqual(usage.used, dict(new=new, replay=replay))
                self.assertEqual(usage.proofs, {})
                self.assertEqual(rows[0]['job'], job)
                self.assertEqual(receipts[0]['summary'], intent['hashes']['summary'])
                self.assertEqual(archive.read(root/'results.json.gz'), rows)
                for path, original in saved.items():
                    self.assertEqual((path.stat().st_ino, path.read_bytes()), original)

    def test_partial_quarantine_is_a_failure_never_a_recovery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, actors, opts, _ = self.interrupt(root, 'evidence', invalid=True)
            fail = archive.read(folder/publication.ISOLATED)
            doc = archive.read(folder/'quarantine/evidence.json.gz', fail['quarantine']['evidence'])
            self.assertEqual(fail['phase'], 'validation')
            with patch.object(collect, 'dispatch', side_effect=AssertionError), \
                    patch.object(archive, 'write', side_effect=AssertionError), self.assertRaises(collect.Failed) as exc:
                collect.collect(root, actors, self.jobs[:1], opts, Mock(), None, create=True,
                                allowance=GameBudget(3, 3, manifest=digest(self.p)))
            failure, = exc.exception.details['failures']
            self.assertEqual(failure['phase'], 'interrupted-quarantine')
            self.assertEqual(failure['quarantine'], {'evidence': digest(doc)})
            self.assertEqual(exc.exception.details['counts']['failure'], 1)

    def test_conflicting_or_unbound_prefix_never_dispatches(self):
        job = self.jobs[0]
        for fault in ('intent', 'evidence', 'recording', 'receipt', 'order'):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder, actors, opts, _ = self.interrupt(root, 'recording')
                if fault == 'order':
                    opts = dict(opts, book=dict(reversed(list(opts['book'].items()))))
                elif fault == 'intent':
                    path = folder/publication.INTENT
                    other = dict(archive.read(path), seed=self.jobs[1]['seed'])
                    path.write_bytes(gzip.compress(json.dumps(sealed(other)).encode()))
                elif fault == 'receipt':
                    archive.write(folder/'receipt.json.gz', {})
                else:
                    (folder/(fault+'.json.gz')).write_bytes(b'corrupt')
                with patch.object(collect, 'dispatch', side_effect=AssertionError), \
                        patch.object(archive, 'write', side_effect=AssertionError), \
                        self.assertRaisesRegex(ValueError, 'quarantined game publication'):
                    collect.collect(root, actors, [job], opts, Mock(), None, create=True,
                                    allowance=GameBudget(1, 1, manifest=digest(self.p)))

    def test_divergent_recovery_quarantines_without_filling_the_gap(self):
        job = self.jobs[0]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, actors, opts, _ = self.interrupt(root, 'evidence')
            original = (folder/'evidence.json.gz').read_bytes()
            usage = GameBudget(1, 1, manifest=digest(self.p))
            with self.workers(bad=(job, lambda s, *_: s.update(economy={}))) as budget, self.assertRaises(collect.Failed):
                collect.collect(root, actors, [job], opts, budget, None, create=True, allowance=usage)
            self.assertEqual(usage.used, dict(new=0, replay=1))
            self.assertEqual((folder/'evidence.json.gz').read_bytes(), original)
            self.assertFalse((folder/'recording.json.gz').exists() or (folder/'summary.json.gz').exists())
            with patch.object(collect, 'dispatch', side_effect=AssertionError), self.assertRaises(collect.Failed):
                collect.collect(root, actors, [job], opts, Mock(), None, create=True,
                                allowance=GameBudget(1, 1, manifest=digest(self.p)))

    def test_worker_quarantines_before_publication_and_stops_original_batch(self):
        _, _, _, actors, opts = parent(self.jobs[0], self.host)
        bad = self.jobs[2]

        def corrupt(s, doc, inputs):
            # All command receipts are still accepted and even the outer hashes match.
            native = terminal.native(doc)
            doc['standard']['events'][4]['amount'] = 0
            doc['terminal']['standard'] = digest(doc['standard'])
            doc['snapshot'] = terminal.attach(native, doc['terminal'], [])
            s['evidence'] = digest(doc)

        with TemporaryDirectory() as tmp, self.workers(bad=(bad, corrupt)) as budget:
            root = Path(tmp)
            replies = []
            usage = GameBudget(8, 0, manifest=digest(self.p))
            with self.assertRaises(collect.Failed) as exc:
                collect.collect(root, actors, self.jobs, opts, budget, (None,)*3, create=True,
                                allowance=usage, acknowledgements=replies)
            self.assertEqual(usage.used, dict(new=3, replay=0))
            self.assertEqual([r['status'] for r in replies], ['published', 'published', 'failure'])
            self.assertTrue(all(r['parent'] == os.getpid() != r['pid'] for r in replies))
            detail = exc.exception.details
            self.assertEqual(detail['counts'], dict(win=1, loss=1, draw=0, timeout=0, failure=1))
            self.assertEqual(detail['pending'], 5)
            folder = parents._folder(root, actors, bad, opts)
            failure = archive.read(folder/'failure.json.gz', replies[-1]['failure'])
            self.assertEqual((failure['error'], failure['phase']), ('ValueError', 'validation'))
            self.assertEqual(failure['reason'], 'invalid delivery')
            self.assertEqual(failure['job'], bad)
            for name in ('summary', 'evidence', 'recording'):
                path = name+'.json.gz'
                self.assertFalse((folder/path).exists())
                obj = archive.read(folder/'quarantine'/path, failure['quarantine'][name])
                if name == 'evidence':
                    self.assertEqual(obj['standard']['events'][4]['amount'], 0)
            self.assertFalse((folder/'receipt.json.gz').exists() or (root/'results.json.gz').exists())
            self.assertEqual(len(list((root/'games').iterdir())), 3)
            study = NS(engine=actors.engine, reference=self.p['reference'], **PUBLIC)
            ex = runtime.Experiment(dict(self.p, warm=PI), study, WARM, None, {}, (None,)*3)
            with patch.object(ex, 'actors', return_value=actors), \
                    patch.object(runtime.cycle.Cycle, '_fit', side_effect=AssertionError):
                for action in ('sample', 'fit'):
                    with self.assertRaises(collect.Failed) as retry:
                        ex.execute(action, root, budget, None, max_replay_games=8)
                    self.assertEqual(retry.exception.details, detail)
            self.assertFalse((root/'datasets').exists())

    def test_worker_rejects_resealed_scan_payment_production_terminal_and_target(self):
        job = self.jobs[0]
        _, _, _, actors, opts = parent(job, self.host)

        def corrupt(s, doc, inputs):
            native = terminal.native(doc)
            if fault == 'scan':
                doc['script']['history'].clear()
            elif fault == 'payment':
                doc['standard']['events'][1]['cost'] = [0]*4
            elif fault == 'production':
                doc['standard']['events'][-1]['kind_name'] = 'knight'
            elif fault == 'terminal':
                doc['terminal']['end']['reason'] = 'time'
            elif fault == 'target':
                inputs['ppo'][0][0][0]['reward'] = -1
                s['recording'] = digest(inputs)
            doc['terminal']['standard'] = digest(doc['standard'])
            doc['snapshot'] = terminal.attach(native, doc['terminal'], [])
            if fault != 'digest':
                s['evidence'] = digest(doc)
            else:
                s['evidence'] = digest('foreign')

        for fault in ('scan', 'payment', 'production', 'terminal', 'target', 'digest'):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp, self.workers(bad=(job, corrupt)) as budget:
                root = Path(tmp)
                with self.assertRaises(collect.Failed) as exc:
                    collect.collect(root, actors, [job], opts, budget, (None,)*3, create=True,
                                    allowance=GameBudget(1, 0, manifest=digest(self.p)))
                self.assertEqual(exc.exception.details['counts']['failure'], 1)
                folder = parents._folder(root, actors, job, opts)
                self.assertEqual(archive.read(folder/'failure.json.gz')['phase'], 'validation')
                self.assertFalse((folder/'summary.json.gz').exists())

    def test_existing_failure_counts_completed_and_never_replays(self):
        _, _, _, actors, opts = parent(self.jobs[0], self.host)
        with TemporaryDirectory() as tmp, patch.object(collect, 'dispatch', side_effect=AssertionError):
            root = Path(tmp)
            self.publish(root, actors, self.jobs[:2], opts)
            folder = parents._folder(root, actors, self.jobs[2], opts)
            archive.write(folder/'failure.json.gz', dict(job=self.jobs[2], pool=actors.identity,
                                                         status='failure', error='ScriptError'))
            with self.assertRaises(collect.Failed) as exc:
                collect.collect(root, actors, self.jobs, opts, Mock(), None, create=True,
                                allowance=GameBudget(0, 0, manifest=digest(self.p)))
            result = exc.exception.details
            self.assertEqual(result['counts'], dict(win=1, loss=1, draw=0, timeout=0, failure=1))
            self.assertEqual(result['pending'], len(self.jobs)-3)
            self.assertFalse((root/'results.json.gz').exists())
            archive.write(folder/'summary.json.gz', {})
            with self.assertRaisesRegex(ValueError, 'conflicting'):
                collect.collect(root, actors, self.jobs, opts, Mock(), None, create=True,
                                allowance=GameBudget(0, 0, manifest=digest(self.p)))

    def test_partial_stop_and_resumption_publish_only_complete_native_shards(self):
        s, doc, _, actors, opts = parent(self.jobs[0], self.host)
        view = doc['decisions'][0]['outputs']['pi']
        study = NS(engine=s['engine'], reference=self.p['reference'], **PUBLIC)
        ex = runtime.Experiment(dict(self.p, warm=PI), study, WARM, None, {}, (None, None, None))
        with TemporaryDirectory() as tmp, patch.object(ex, 'actors', return_value=actors), \
                patch.object(evidence.visible, 'forward', return_value=(view, None, None)), \
                self.workers() as budget, \
                patch.object(runtime.cycle.Cycle, '_fit', return_value=(None, dict(status='held', hold=['fixture']))) as fit:
            root = Path(tmp)
            with self.assertRaisesRegex(guard.Paused, 'budget') as pause:
                ex.execute('sample', root, budget, None, max_new_games=2)
            self.assertEqual(pause.exception.details['pending'], 6)
            self.assertFalse((root/'sample.json.gz').exists() or (root/'results.json.gz').exists())
            usage = {}
            for cap in (0, 1):
                with self.assertRaisesRegex(guard.Paused, 'replay-game-budget'):
                    ex.execute('sample', root, budget, None, max_new_games=6, max_replay_games=cap,
                               accounting=usage)
                self.assertEqual(usage['game_budget']['replay'], dict(limit=cap, required=2,
                                 used=0, remaining=cap, reused=0))
                self.assertEqual(usage['game_budget']['new']['used'], 0)
            report = ex.execute('sample', root, budget, None, max_new_games=6, max_replay_games=2)
            fit.assert_not_called()
            self.assertEqual(report['stats']['families'], 8)
            self.assertEqual(report['counts'], dict(win=4, loss=4, timeout=0, draw=0, failure=0))
            self.assertEqual(report['game_budget']['new'], dict(limit=6, used=6, remaining=0))
            self.assertEqual(report['game_budget']['replay']['used'], 2)
            self.assertEqual(len(report['replay_proofs']), 2)
            folder = parents._folder(root, actors, self.jobs[0], opts)
            point, = archive.read(folder/'advice.json.gz')
            self.assertEqual((point['critic'], point['v'], point['q']), (.25, None, None))
            prior = sealed(dict(report, manifest_sha256=digest(ex.p), promotion=False))
            with self.assertRaisesRegex(guard.Paused, 'replay-game-budget'):
                ex.execute('fit', root, budget, None, max_replay_games=7)
            fit.assert_not_called()
            report = ex.execute('fit', root, budget, None, max_replay_games=7,
                                replay_report=prior, replay_pin=prior['sha256'])
            self.assertEqual(report['game_budget']['replay'], dict(limit=7, used=6, remaining=1,
                             required=6, reused=2))
            self.assertEqual(len(report['replay_proofs']), 8)
            self.assertEqual(report['status'], 'held')
            context, ds, stats = fit.call_args.args
            self.assertEqual((context.behavior, ds['reference'], stats['samples']), (PI, self.p['reference'], 8))
            self.assertTrue(fit.call_args.kwargs['create'])
            with self.assertRaisesRegex(ValueError, 'cannot evaluate'):
                ex.execute('evaluate', root, Mock(), 'anything')

    def test_cli_no_implicit_start_and_independent_pin_for_read_only_reuse(self):
        job = self.jobs[0]
        _, doc, _, actors, opts = parent(job, self.host)
        p = dict(self.p, warm=PI, jobs=dict(train=[job], dev=[]))
        study = NS(engine=actors.engine, reference=p['reference'], **PUBLIC)
        ex = runtime.Experiment(p, study, WARM, None, {}, (None,)*3)
        view = doc['decisions'][0]['outputs']['pi']
        with TemporaryDirectory() as tmp, patch.object(standard, 'load', return_value=ex), \
                patch.object(ex, 'actors', return_value=actors), self.workers(), \
                patch('four_net.__main__.Budget.room', return_value=True), \
                patch.object(evidence.visible, 'forward', return_value=(view, None, None)), \
                patch.object(runtime.cycle.Cycle, '_fit', side_effect=AssertionError):
            root = Path(tmp)
            inputs, out, report = root/'inputs', root/'out', root/'previous'
            inputs.write_text('{}')
            args = ['standard-sample', '--inputs', inputs, '--out', out, '--manifest', digest(p)]
            for suffix in ([], ['--max-replay-games', 1], ['--max-replay-games', -1]):
                code, result = invoke(*args, *suffix)
                self.assertEqual(code, 3)
                self.assertFalse(out.exists())
            code, fresh = invoke(*args, '--max-new-games', 1)
            self.assertEqual(code, 0, fresh.get('reason'))
            self.assertEqual(fresh['replay_proofs'], {})
            self.assertEqual(fresh['game_budget']['new']['used'], 1)
            folder = parents._folder(out/'round', actors, job, opts)
            # A local seal, including a genuine publication receipt, grants no credit.
            archive.write(folder/'replay.json.gz', archive.read(folder/'receipt.json.gz'))
            code, blocked = invoke(*args)
            self.assertEqual((code, blocked['reason']), (3, 'replay-game-budget-reached'))
            self.assertEqual(blocked['game_budget']['replay']['used'], 0)
            code, checked = invoke(*args, '--max-replay-games', 1)
            self.assertEqual(code, 0, checked.get('reason'))
            self.assertEqual(set(checked['replay_proofs']), {folder.name})
            self.assertEqual(checked['game_budget']['replay']['used'], 1)
            report.write_text(json.dumps(sealed(checked)))
            reuse = ['--replay-report', report, '--replay-pin', digest(checked)]
            with patch.object(archive, 'write', side_effect=AssertionError):
                code, reused = invoke(*args, *reuse)
                self.assertEqual(code, 0, reused.get('reason'))
                self.assertEqual(reused['game_budget']['replay'], dict(limit=0, required=0,
                                 used=0, remaining=0, reused=1))
            for field in ('summary', 'evidence', 'recording', 'manifest', 'profile', 'schedule', 'version'):
                changed = deepcopy(checked)
                changed['replay_proofs'][folder.name][field] = digest('changed')
                report.write_text(json.dumps(sealed(changed)))
                for key in (digest(checked), digest(changed)):
                    code, rejected = invoke(*args, '--max-replay-games', 1, *reuse[:-1], key)
                    self.assertEqual(code, 3, field)
                    self.assertFalse(rejected.get('replay_proofs'))
            report.write_text(json.dumps(sealed(checked)))
            (folder/'recording.json.gz').write_bytes(b'broken')
            code, corrupt = invoke(*args, '--max-replay-games', 1, *reuse)
            self.assertEqual(code, 3)
            self.assertEqual(corrupt['game_budget']['replay']['used'], 0)

    def test_startup_counts_both_phases_and_rechecks_dynamic_stage(self):
        train, dev = self.jobs[:1], self.p['jobs']['dev'][:1]
        _, doc, _, actors, opts = parent(train[0], self.host)
        greedy = parent(dev[0], self.host)[4]
        p = dict(self.p, warm=PI, jobs=dict(train=train, dev=dev))
        study = NS(engine=actors.engine, reference=p['reference'], limits=None, **PUBLIC)
        ex = runtime.Experiment(p, study, WARM, None, {}, (None,)*3)
        checkpoint = dict(model=dict(fixture=True))
        fit = dict(candidate=digest(checkpoint['model']), checkpoint=digest(checkpoint), hold=[], policy_change={})
        view = doc['decisions'][0]['outputs']['pi']
        with TemporaryDirectory() as tmp, patch.object(ex, 'actors', return_value=actors), \
                patch.object(evidence.visible, 'forward', return_value=(view, None, None)), \
                self.workers() as budget, patch.object(runtime.cycle.Cycle, '_fit', return_value=(checkpoint, fit)) as check, \
                patch.object(runtime.cycle, '_audit', return_value=dict(hold=[])):
            root = Path(tmp)
            ex.execute('sample', root, budget, None, max_new_games=1)
            archive.write(root/'fit.json.gz', fit)
            archive.write(root/'fit/final.json.gz', checkpoint)
            audit = ex.execute('audit', root, budget, None, max_new_games=1, max_replay_games=1)
            self.assertEqual(audit['status'], 'audited')
            self.assertEqual(len(audit['replay_proofs']), 1)
            self.assertEqual(audit['game_budget']['new']['used'], 1)
            usage = {}
            check.reset_mock()
            with self.assertRaisesRegex(guard.Paused, 'replay-game-budget'):
                ex.execute('verify', root, budget, None, max_replay_games=1, accounting=usage)
            self.assertEqual(usage['game_budget']['replay'], dict(limit=1, used=0, remaining=1,
                             required=2, reused=0))
            check.assert_not_called()
            previous = sealed(dict(audit, manifest_sha256=digest(p), promotion=False))
            with patch.object(archive, 'write', side_effect=AssertionError):
                verified = ex.execute('verify', root, budget, None, max_replay_games=1,
                                      replay_report=previous, replay_pin=previous['sha256'])
            self.assertEqual(verified['game_budget']['replay'], dict(limit=1, required=1,
                             used=1, remaining=0, reused=1))
            self.assertEqual(len(verified['replay_proofs']), 2)
            self.assertFalse(check.call_args.kwargs['create'])
            train_slate = collect.inventory(root, actors, train, opts, budget, create=False, manifest=digest(p))
            dev_slate = collect.inventory(root/'dev', actors, dev, greedy, budget, create=False, manifest=digest(p))
            with self.assertRaisesRegex(ValueError, 'inventory manifest'):
                GameBudget(0, 2, manifest=digest('other')).preflight(train_slate, dev_slate)
            allowance = GameBudget(0, 2, manifest=digest(p))
            allowance.preflight(train_slate, dev_slate)
            dev_slate.cached.clear()
            with self.assertRaisesRegex(ValueError, 'changed games'):
                allowance.stage(dev_slate)
            empty = GameBudget(1, 0, manifest=digest(p))
            empty.preflight(dev_slate)
            with patch.dict(dev_slate.schedule, pool=digest('different candidate')), \
                    self.assertRaisesRegex(ValueError, 'changed games'):
                empty.stage(dev_slate)

            # A foreign dev receipt must block even the first train replay.
            check.reset_mock()
            marker = parents._folder(root/'dev', actors, dev[0], greedy)/publication.INTENT
            foreign = dict(archive.read(marker), manifest=digest('other'))
            marker.write_bytes(gzip.compress(json.dumps(sealed(foreign)).encode()))
            usage = {}
            with patch.object(collect, 'dispatch', side_effect=AssertionError), \
                    patch.object(archive, 'write', side_effect=AssertionError), \
                    self.assertRaisesRegex(ValueError, 'changed game publication'):
                ex.execute('verify', root, budget, None, max_replay_games=2, accounting=usage)
            self.assertEqual(usage['game_budget']['replay']['used'], 0)
            self.assertFalse(usage['replay_proofs'])
            check.assert_not_called()

    def test_divergence_charges_attempt_without_issuing_credit_or_starting_pending(self):
        job = self.jobs[0]
        _, doc, _, actors, opts = parent(job, self.host)
        view = doc['decisions'][0]['outputs']['pi']
        with TemporaryDirectory() as tmp, patch.object(evidence.visible, 'forward', return_value=(view, None, None)):
            root = Path(tmp)
            with self.workers() as budget, self.assertRaises(collect.BudgetReached):
                collect.collect(root, actors, self.jobs, opts, budget, (None,)*3, create=True,
                                allowance=GameBudget(1, 0, manifest=digest(self.p)))
            usage = GameBudget(4, 2, manifest=digest(self.p))
            with self.workers(bad=(job, lambda s, *_: s.update(economy={}))) as budget, \
                    self.assertRaisesRegex(ValueError, 'failed replay'):
                collect.collect(root, actors, self.jobs, opts, budget, (None,)*3, create=True, allowance=usage)
            self.assertEqual(usage.used, dict(new=0, replay=1))
            self.assertEqual(usage.proofs, {})
            self.assertEqual(len(list((root/'games').iterdir())), 1)
