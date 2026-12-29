"""Handwritten traces and public rules. No simulator sessions, optimizer, game assets or real weights."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from four_net import collect, curriculum, evidence, opponents, plan, runtime, standard, standard_domain, terminal
from four_net import standard_evidence as facts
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
    s.update(actor=PI, opponent_id=key, match=match, evidence=digest(doc), status=final['end']['status'],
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


class ProofAndRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, cls.host, _ = registration()
        cls.p = standard_domain.protocol(standard.registration(cfg), {'official': cls.host['binding']}, **SETTINGS)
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

    def publish(self, root, actors, jobs, options, budget, *, cached=False):
        """Only the disk boundary is faked. Cached rows are read without playing any match."""
        replies = {}
        for j in jobs:
            folder = parents._folder(root, actors, j, options)
            if cached:
                s = archive.read(folder/'summary.json.gz')
            else:
                outcome = 'loss' if j['reverse'] else 'win'
                s, doc, inputs, _, _ = parent(j, self.host, outcome=outcome)
                s['artifact'] = folder.name
                archive.write(folder/'evidence.json.gz', doc)
                archive.write(folder/'recording.json.gz', inputs)
                archive.write(folder/'summary.json.gz', s)
            replies[folder.name] = dict(status='verified' if cached else 'published', summary=digest(s))
        return replies

    def test_existing_failure_counts_completed_and_never_replays(self):
        _, _, _, actors, opts = parent(self.jobs[0], self.host)
        with TemporaryDirectory() as tmp, patch.object(collect, 'dispatch', side_effect=AssertionError):
            root = Path(tmp)
            self.publish(root, actors, self.jobs[:2], opts, None)
            folder = parents._folder(root, actors, self.jobs[2], opts)
            archive.write(folder/'failure.json.gz', dict(job=self.jobs[2], pool=actors.identity,
                                                         status='failure', error='ScriptError'))
            with self.assertRaises(collect.Failed) as exc:
                collect.collect(root, actors, self.jobs, opts, Mock(), None, create=True)
            result = exc.exception.details
            self.assertEqual(result['counts'], dict(win=1, loss=1, draw=0, timeout=0, failure=1))
            self.assertEqual(result['pending'], len(self.jobs)-3)
            self.assertFalse((root/'results.json.gz').exists())
            archive.write(folder/'summary.json.gz', {})
            with self.assertRaisesRegex(ValueError, 'conflicting'):
                collect.collect(root, actors, self.jobs, opts, Mock(), None, create=True)

    def test_partial_stop_and_resumption_publish_only_complete_native_shards(self):
        s, doc, _, actors, opts = parent(self.jobs[0], self.host)
        view = doc['decisions'][0]['outputs']['pi']
        study = NS(engine=s['engine'], reference=self.p['reference'], **PUBLIC)
        ex = runtime.Experiment(dict(self.p, warm=PI), study, WARM, None, {}, (None, None, None))
        with TemporaryDirectory() as tmp, patch.object(ex, 'actors', return_value=actors), \
                patch.object(evidence.visible, 'forward', return_value=(view, None, None)), \
                patch.object(collect, 'dispatch', side_effect=self.publish) as dispatch, \
                patch.object(runtime.cycle.Cycle, '_fit', return_value=(None, dict(status='held', hold=['fixture']))) as fit:
            root = Path(tmp)
            with self.assertRaisesRegex(guard.Paused, 'budget') as pause:
                ex.execute('sample', root, Mock(), None, max_new_games=2)
            self.assertEqual(pause.exception.details['pending'], 6)
            self.assertFalse((root/'sample.json.gz').exists() or (root/'results.json.gz').exists())
            report = ex.execute('sample', root, Mock(), None, max_new_games=6)
            fit.assert_not_called()
            self.assertEqual(report['stats']['families'], 8)
            self.assertEqual(report['counts'], dict(win=4, loss=4, timeout=0, draw=0, failure=0))
            self.assertEqual([(call.args[2], call.kwargs.get('cached', False)) for call in dispatch.call_args_list],
                             [(self.jobs[:2], False), (self.jobs[:2], True), (self.jobs[2:], False)])
            folder = parents._folder(root, actors, self.jobs[0], opts)
            point, = archive.read(folder/'advice.json.gz')
            self.assertEqual((point['critic'], point['v'], point['q']), (.25, None, None))
            report = ex.execute('fit', root, Mock(), None)
            self.assertEqual(report['status'], 'held')
            context, ds, stats = fit.call_args.args
            self.assertEqual((context.behavior, ds['reference'], stats['samples']), (PI, self.p['reference'], 8))
            self.assertTrue(fit.call_args.kwargs['create'])
            with self.assertRaisesRegex(ValueError, 'cannot evaluate'):
                ex.execute('evaluate', root, Mock(), 'anything')
