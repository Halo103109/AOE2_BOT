"""Public, hand-written software fixtures only. No engine, torch, games or fits."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from continuity import __main__ as cli, bridge, learning, source
from training.loop import archive, data, identity, pool, predict, representation as rep, rewards, study
from training.loop.protocol import digest, save, sealed
from training.open_data import decision, gate, migration, proofs, sheet
from training.referee_data import collection, schema, tasks


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = bridge.plan()
        cls.key = digest(cls.plan)

    def test_preregistered_independent_full_mirrors(self):
        p = self.plan
        self.assertFalse(p['training_eligible'])
        self.assertEqual(p['change'], 'behavior')
        self.assertEqual(len(p['pairs']), 16)
        used = set()
        for s in (sheet.load(), sheet.load(migration.TARGET)):
            used.update(migration.seeds(migration.allocation(s)))
        for i in range(4):
            jobs = [item['job'] for item in p['pairs'] if item['cell'] == i]
            self.assertEqual({(j['opponent'], j['reverse']) for j in jobs},
                             {(n, r) for n in ('pressure', 'range-pressure') for r in (False, True)})
            self.assertTrue(all(j['seed'] not in used and j['split'] == 'train' for j in jobs))
            used.add(jobs[0]['seed'])

    def reports(self, arm):
        out = []
        for i, pair in enumerate(self.plan['pairs'], 1):
            r = dict(job=digest(pair['job']), engine=bridge.ARMS[arm][1].build,
                     coverage=dict(natural=True, paid=1, forks=2, unknown=False),
                     channels={k: digest([k, i]) for k in self.plan['channels']})
            r['index'] = {k: [digest([k, i])] for k in bridge.INDEXED}
            r['channels'].update({k: digest(v) for k, v in r['index'].items()})
            r.update({k: digest([arm, i, k]) for k in
                      ('summary', 'snapshot', 'match', 'memory', 'evidence', 'recording')})
            out.append(dict(schema='ab.continuity.arm.v1', plan=self.key, arm=arm, position=i,
                            training_eligible=False, result=r))
        return out

    def setUp(self):
        self.enterContext(patch.object(bridge, 'plan', return_value=self.plan))
        self.old, self.new = self.reports('old'), self.reports('new')

    def test_sample_never_promotes_any_row(self):
        report = bridge.compare(self.old, self.new, self.key)
        self.assertEqual(report['status'], 'SAMPLE_MATCH')
        self.assertFalse(report['training_eligible'])
        self.assertNotIn('equivalent_sources', report)
        self.assertEqual(report['collection'], 'separate-domains')
        self.assertEqual(bridge.collection_policy('performance-only', report['status']),
                         'review-independent-continuation')
        self.assertEqual(bridge.collection_policy('performance-only', 'DIFFERENT'), 'separate-domains')
        for k in self.plan['channels']:
            new = deepcopy(self.new)
            row = new[-1]['result']
            if k in bridge.INDEXED:
                row['index'][k].append(digest(False))
                row['channels'][k] = digest(row['index'][k])
            else:
                row['channels'][k] = digest(False)
            result = bridge.compare(self.old, new, self.key)
            self.assertEqual(result['status'], 'DIFFERENT')
            self.assertEqual(result['pairs'][-1]['differences'], [k])
            self.assertEqual(result['pairs'][-1]['first_difference'], {k: 1} if k in bridge.INDEXED else {})

    def test_uncovered_cannot_match(self):
        for k, v in dict(natural=False, paid=0, forks=0, unknown=True).items():
            new = deepcopy(self.new)
            new[0]['result']['coverage'][k] = v
            self.assertEqual(bridge.compare(self.old, new, self.key)['status'], 'BLOCKED')

    def test_incomplete_substituted_wrong_version_or_reordered_reports(self):
        for new in (self.old, self.new[:-1], self.new[::-1], self.new+self.new[-1:]):
            with self.assertRaises(ValueError):
                bridge.compare(self.old, new, self.key)
        with self.assertRaisesRegex(ValueError, 'preregistration'):
            bridge.compare(self.old, self.new, digest('other'))
        for field in ('job', 'engine', 'snapshot'):
            wrong = deepcopy(self.new)
            wrong[0]['result'][field] = self.old[1 if field == 'job' else 0]['result'][field]
            with self.assertRaises(ValueError):
                bridge.compare(self.old, wrong, self.key)
        self.new[0]['result']['index']['decisions'] = []
        with self.assertRaisesRegex(ValueError, 'index.decisions'):
            bridge.compare(self.old, self.new, self.key)

    def test_projection_compares_values_not_engine_pointers(self):
        def native(engine):
            match = digest(engine)
            key = digest([match, 1, 0, 0])
            decision_row = dict(match=match, id=key, tick=0, counter=0, seat=1, x=[1.], state={},
                                mask=[True], blocked={}, action=0)
            snapshot = sealed(dict(engine=engine, branch=match, specification='same', session='end',
                                   tape=[dict(ticks=1, frame='frame', decisions=digest([decision_row]))]))
            evidence = dict(snapshot=snapshot, decisions=[decision_row], branches=[], probes=[],
                            execution=[dict(decision=key, replaced=[dict(by=key)], receipts=[True])],
                            jobs=[dict(accepted=True, paid=0, cost=[50, 0, 0, 0], decision=key)])
            return dict(match=match, ending='conquest', engine=engine), evidence, {}

        old = bridge.trace(*native('old'), 'recovered')
        new = native('new')
        self.assertEqual(bridge.trace(*new, 'recovered'), old)
        self.assertEqual(old['coverage']['paid'], 1)
        new[1]['jobs'][0]['cost'][0] += 1
        new[1]['decisions'][0]['mask'][0] = False
        new[1]['execution'][0]['receipts'][0] = 1
        self.assertEqual(bridge.differences(old, bridge.trace(*new, 'wrong'), bridge.CHANNELS),
                         ['menus', 'decisions', 'execution', 'production', 'recovery'])


RULES, BOOK = {'fixture': 'never a real profile'}, {'stock': [0]*4}
PROFILE = dict(rules=digest(RULES), book=digest(BOOK))


def control(s, version):
    cells = {c['name']: None for c in s['matrix']['cells']}
    cells[next(iter(cells))] = dict(parents=dict(status='pass'), q=dict(status='pass'))
    step = decision.decide(s, cells)
    p = sheet.formal(s, step['cell'], step['mode'])
    entries = pool.builtin()
    for name in ('base', 'rule'):
        entries[name]['controller'].update({k: p['settings'][k] for k in ('tactics', 'scope', 'reserve', 'siege')})
    profile = dict(PROFILE, source='explicit')
    engine = version.build

    def policy(name):
        return digest(dict(engine=engine, controller=entries[name]['controller'], strategy=entries[name]['strategy']))

    reference = digest(dict(engine=engine, cases=p['cases'], authority=p['settings'], subject=policy('rule'),
                            opponents=list(map(policy, p['known'])), seats={}, profile=profile))
    raw = dict(engine=engine, reference=reference, entries=entries, sensors=rep.inventory(),
               plan=p, rules=RULES, book=BOOK, profile=profile, reward=rewards.REWARD, incumbent=None,
               openings=study.assignments(p), pool=digest(dict(engine=engine, entries=entries, receipts={})))
    return collection.Frozen(raw), step


def toy_game(f, j):
    """Single nontrivial choice with deliberately unregistered rules."""
    settings = f.settings(j['split'])
    spec = f.expected(j)
    game = {k: spec[k] for k in ('mode', 'config', 'seed', 'reverse', 'interval')}
    h = dict(source.interface(), players=spec['players'], engine=f.engine, family=j['family'], salt=f.salt,
             period=15, source='sim', specification=json.dumps(dict(game, book=BOOK, rules=RULES)))
    match = identity.match(h)
    seat = j['seat']
    base = dict(seed=j['seed'], match=match, seat=seat, family=j['family'], split=j['split'], source='sim')
    tables = {k: [] for k in rep.TABLES}
    for k in ('history', 'options', 'context'):
        tables[k] = [rep.row(k, [0]*len(rep.TABLES[k].columns), ['']*len(rep.TABLES[k].tags))]
    option = deepcopy(tables['options'][0])
    option[1][0] = 'fixture-order'
    tables['options'].append(option)
    state = dict(schema=rep.SCHEMA_ID, choices=[0, 1], tables=tables, map=[[0.]*(rep.GRID**2)]*len(rep.CHANNELS))
    values = dict(base, tick=0, x=[0.]*(predict.STATE-1)+[1.], state=state,
                  mask=[True, True]+[False]*(predict.N-2), id=digest([match, seat, 0, 0]))
    rows = [dict(values, forced=False, counter=0, action=1, hz=2, blocked={}, expert=1, suggested=1)]
    snap = sealed(dict(h, branch=match, session=digest([match, 'end']), memory=digest('memory'),
                       execution=digest([[], []]), tape=[dict(ticks=6, frame=digest(j), forced={},
                                                             decisions=digest(rows))]))
    teacher = digest(h['players'][str(seat)])
    audit = dict(base, target='unresolved', ending='timeout', count=1, continuation=match, stop=6,
                 receipt=snap['sha256'], controller=teacher)
    row = dict(values, target='unresolved')
    stored = dict(value=[[[row], audit]])
    probes = []
    if 'clone' in settings['tasks']:
        stored.update(clone=[[[dict(row, expert=1, teacher=teacher)], dict(audit, teacher=teacher)]], q=[])
        probes = [dict(requested=t, status='not-reached') for t in settings['probes']]
    evidence = dict(snapshot=snap, decisions=rows, execution=[], jobs=[], probes=probes, branches=[])
    summary = dict(job=j, pool=f.pool, engine=f.engine, match=match, source='sim', hash=snap['body']['session'],
                   status='timeout', ending='timeout', seconds=3, winners=[], probes=probes, diagnostics={},
                   subject=dict(target='unresolved'), opponent=dict(target='unresolved'),
                   recording=digest(stored), evidence=digest(evidence),
                   artifact=digest(dict(pool=f.pool, job=j, options=settings)))
    return summary, evidence, stored


class ToyArchives(unittest.TestCase):
    families = 1
    splits = sheet.SPLITS

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        # Only substitute public toy profile pins. Native schedules, legacy
        # registration, migration checks, proofs and dataset validators run.
        old, new = sheet.load(), sheet.load(migration.TARGET)
        for s in (old, new):
            s['common']['profile'] = PROFILE
        self.enterContext(patch.object(collection, 'PUBLIC_RULES', PROFILE['rules']))
        self.enterContext(patch.object(sheet, 'load', lambda path: old if path == sheet.DEFAULT else new))
        self.enterContext(patch.multiple(migration, SOURCE_ID=digest(old), TARGET_ID=digest(new)))
        # Hundreds of disposable files for the eight-family case need no durability.
        with patch('os.fsync', lambda fd: None):
            self.old = self.write(old, schema.V2, ['train'])
            self.new = self.write(new, schema.V4, self.splits)

    def write(self, s, v, splits):
        f, step = control(s, v)
        home = self.root/s['name']/f.name
        archive.write(home/'protocol.json.gz', f.body)
        order = dict(source.pilot._order(f.body, sheet.jobs(f.plan)), code=v.sources)
        archive.write(home/'pilot/order.json.gz', order)
        seeds = migration.allocation(s)[f.plan['name']]['referee']
        schedule = collection._describe_sealed(f, seeds)
        reg = dict(study=f.id, sheet=digest(s), decision=step, mode=step['mode'], cell=step['cell'],
                   sealed=save(home/'open/sealed-schedule.json', schedule), schema='ab.loop.open-registration.v1')
        if v is schema.V4:
            selected = gate.selection(s, f.id, step, v.sources)
            preflight = json.loads((Path(__file__).parents[1]/'docs/rl-open-migration-preflight.json').read_bytes())
            marker = dict(preflight, status='registered', previous=dict(studies={'open-reference-v1': self.earlier}),
                          producer=dict(revision='a'*40, sources=migration.producer_sources()),
                          studies={digest(f.plan): f.id})
            archive.write(home.parent/migration.MARKER, marker)
            reg.update(schema=source.formal.REGISTRATION, migration=marker,
                       selection=archive.write(home/'open/selection.json.gz', selected))
        else:
            self.earlier = dict(version=f.version, study=f.id, code=v.sources, order=digest(order),
                                registration=digest(reg), sealed=reg['sealed'])
        archive.write(home/'open/registration.json.gz', reg)
        for split in splits:
            jobs = f.jobs(split)
            r = home/'reference'/split
            archive.write(r/'schedule.json.gz', dict(jobs=jobs, settings=f.settings(split), engine=f.engine,
                                                      pool=f.pool, entries=f.entries))
            for j in jobs[:4*self.families]:
                summary, ev, stored = toy_game(f, j)
                folder = r/'games'/summary['artifact']
                for name, obj in [('summary', summary), ('evidence', ev), ('recording', stored)]:
                    archive.write(folder/(name+'.json.gz'), obj)
                proof = proofs.expected(f.body, order, j, summary, proofs.PARENT, ev)
                archive.write(home/'pilot/replayed'/(digest(j)+'.json.gz'), proof)
        return home

    def accepted(self, role):
        p = source.Prefix(self.old if role == 'history' else self.new, role, self.families)
        report = p.review()
        self.assertEqual(len(report['parents']), 4*self.families)
        with self.assertRaisesRegex(ValueError, 'unapproved'):
            p.dataset('clone')
        p.review(digest(report))
        return p


class ArchiveTests(ToyArchives):
    def test_native_both_formats_read_only_holdouts_and_strict_domains(self):
        def before():
            return {p: (p.stat().st_ino, p.stat().st_mtime_ns, p.stat().st_size)
                    for p in self.root.rglob('*') if p.is_file()}
        saved = before()
        old, new, dev, cal = map(self.accepted, source.ROLES)
        learning.aligned(old, new, dev, cal)
        train = old.dataset('clone')
        self.assertEqual(data.validate(train, for_fit=True)['censored'], 4)
        self.assertTrue(all(r['target'] == 'unresolved' for r in train['rows']))
        self.assertEqual(data.compatible(new.dataset('value'), dev.dataset('value'),
                                         cal.dataset('value'))['families'], 3)
        with self.assertRaisesRegex(ValueError, 'reference conditions changed'):
            data.compatible(train, new.dataset('clone'))
        with self.assertRaisesRegex(ValueError, 'training partition|training data'):
            data.validate(dev.dataset('value'), for_fit=True)
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            cal.dataset('clone')
        for k in ('seed', 'family', 'trajectory', 'hash'):
            with patch.dict(new.records[0], {k: old.records[0][k]}), self.assertRaisesRegex(ValueError, k):
                learning.aligned(old, new, dev, cal)
        self.assertEqual(before(), saved)

    def test_device_does_not_relax_support_or_acceptance(self):
        def spec(role):
            home = self.old if role == 'history' else self.new
            return ['--'+role, '1', digest(source.Prefix(home, role, 1).review())]

        common = ['value', '--device', 'cpu', '--old', str(self.old), *spec('history')]
        path = self.root/'unused.json'
        target = ['--new', str(self.new), *spec('target'), *spec('evaluate'), *spec('calibrate'),
                  '--checkpoint', str(path), save(path, {})]
        for command, args, role in [('pretrain', common, 'history'), ('adapt', common+target, 'target')]:
            with patch.object(learning, command, wraps=getattr(learning, command)) as call, \
                    redirect_stderr(StringIO()) as errors:
                self.assertEqual(cli.main([command, *args]), 3)
            self.assertEqual(call.call_args.kwargs, {'device': 'cpu'})
            self.assertIn(role+'.families=1 < min_families=8', errors.getvalue())
        with redirect_stderr(StringIO()) as errors:
            self.assertEqual(cli.main(['pretrain', 'clone', '--device', 'cpu', '--old', str(self.old),
                                       '--history', '1', digest('wrong')]), 3)
        self.assertIn('history acceptance digest', errors.getvalue())

    def test_prefix_must_be_complete_authorized_and_proved(self):
        p = source.Prefix(self.old, 'history', 1)
        with self.assertRaisesRegex(ValueError, 'acceptance digest'):
            p.review(digest('wrong'))
        with self.assertRaises(FileNotFoundError):
            source.Prefix(self.old, 'history', 2).review()
        proof = next((self.old/'pilot/replayed').iterdir())
        proof.rename(proof.with_suffix('.other'))
        with self.assertRaisesRegex(ValueError, 'missing replay'):
            source.Prefix(self.old, 'history', 1).review()

    def test_no_sealed_reads_no_pilots_no_alias(self):
        for role in ('test', 'sealed', 'league', 'qualification', 'dev', 'pilot'):
            with self.assertRaisesRegex(ValueError, 'unknown use'):
                source.Prefix(self.old, role, 1)
        pilot = self.root/'fake'
        archive.write(pilot/'protocol.json.gz', dict(plan={'purpose': study.PILOT}))
        with self.assertRaisesRegex(ValueError, 'PILOT'):
            source.Prefix(pilot, 'history', 1)
        with self.assertRaisesRegex(ValueError, 'registration.schema'):
            source.Prefix(self.old, 'evaluate', 1)
        marker = self.new.parent/migration.MARKER
        target = marker.with_suffix('.original')
        marker.rename(target)
        marker.symlink_to(target)
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            source.Prefix(self.new, 'target', 1)

    def test_resealed_wrong_cause_decision_and_schema(self):
        p = source.Prefix(self.old, 'history', 1)
        j = p.jobs[0]
        for change, error in [('action_schema', 'action_schema'), ('structured', 'structured'),
                              ('id', 'decisions.id'), ('label', 'label')]:
            s, e, rows = toy_game(p.frozen, j)
            if change == 'label':
                s['subject']['target'] = 'win'
            elif change == 'id':
                e['decisions'][0]['id'] = digest('forged')
            else:
                e['snapshot'] = sealed(dict(e['snapshot']['body'], **{change: digest('wrong')}))
            s['evidence'] = digest(e)
            with self.assertRaisesRegex(ValueError, error):
                source.check_game(p.frozen, j, s, e, rows, p.settings)

    def test_shadow_family_is_atomic_and_never_formal(self):
        p = self.accepted('history')
        seed = p.jobs[0]['seed']
        self.enterContext(patch.object(bridge, 'plan', return_value={}))
        case = NS(entries=p.frozen.entries, rules=RULES, book=BOOK, pool=lambda: None, frozen=p.frozen.body)
        self.enterContext(patch.object(bridge, '_build', return_value=case))

        def shadow(_, f, j, options, **kwargs):
            s, e, rows = toy_game(f, j)
            return bridge.trace(s, e, rows, e['snapshot']['body']['memory'])

        self.enterContext(patch.object(bridge, '_measure', side_effect=shadow))
        report = bridge.recheck(p, seed, None, None, digest({}))
        self.assertEqual((report['status'], report['equivalent_sources']), ('BLOCKED', []))
        self.assertEqual(report['records'][0]['gaps'], ['paid'])
        with self.assertRaisesRegex(ValueError, 'accepted historical'):
            bridge.recheck(p, seed+1, None, None, digest({}))
        with patch.object(bridge, 'gaps', return_value=[]):
            report = bridge.recheck(p, seed, None, None, digest({}))
            self.assertEqual(report['equivalent_sources'], p.records)
            self.assertFalse(report['training_eligible'])

            def differs(*args, **kwargs):
                result = shadow(*args, **kwargs)
                if args[2]['reverse']:
                    result['channels']['observations'] = digest('other')
                return result

            with patch.object(bridge, '_measure', side_effect=differs):
                report = bridge.recheck(p, seed, None, None, digest({}))
                self.assertEqual(report['equivalent_sources'], [])


class TransferTests(unittest.TestCase):
    def model(self, words, old):
        return dict(schema=learning.STRUCTURED, features=rep.SCHEMA_ID, layout=rep.schema(),
                    width=64, phases=['clone'] if old else [], temperature=1.,
                    reference=digest(old), vocab={'actor': words},
                    tensors={'actor.encode.symbols.weight': [[0], [1]]+[[w, old] for w in words],
                             'actor.encode.temporal.bias': [old], 'actor.compare.0.bias': [old],
                             'actor.baseline.bias': [old], 'reference.encode.other': [old]})

    def test_embedding_by_token_only_and_no_head_or_lineage_rewrite(self):
        old = self.model(['a', 'b'], True)
        fresh = self.model(['b', 'c'], False)
        before = digest([old, fresh])
        # Only torch's tensor shape validation is replaced. No model is allocated.
        with patch.object(predict, 'validate') as check:
            result, log = learning.transplant(old, fresh, 'clone')
        self.assertEqual(check.call_count, 3)
        self.assertEqual(log['shared_tokens'], 1)
        expected = deepcopy(fresh)
        expected['tensors']['actor.encode.temporal.bias'] = [True]
        expected['tensors']['actor.encode.symbols.weight'][2] = ['b', True]
        self.assertEqual(result, expected)
        self.assertEqual(digest([old, fresh]), before)

    def test_block_named_incompatible_fields_before_torch(self):
        old, new = self.model([], True), self.model([], False)
        for name, wrong in dict(schema='other', features='old', width=32, layout={}, phases=['ppo'],
                                temperature=2., reference=new['reference']).items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                learning.transplant(dict(old, **{name: wrong}), new, 'clone')
        with self.assertRaisesRegex(ValueError, 'phases'):
            learning.transplant(old, new, 'q')

    def test_24_target_parents_are_not_eight_openings(self):
        s = sheet.load(migration.TARGET)
        p = migration.plans(s)[-1]
        families = {j['family'] for j in sheet.jobs(p)[:24]}
        part = NS(records=[{}], role='target', origin=dict(learner=p['learner'], families=families))
        with self.assertRaisesRegex(ValueError, r'target.families=6 < min_families=8'):
            learning.support(part, 'clone')

    def test_device_is_explicit_and_fit_only(self):
        for command in ('pretrain', 'adapt'):
            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as error:
                cli.main([command, 'clone', '--device', 'auto', '--old', 'old', '--history', '8', digest('h')])
            self.assertEqual(error.exception.code, 2)
            self.assertIn('--device: invalid choice', errors.getvalue())
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(['plan', '--device', 'cpu'])
        with patch('training.loop.learner', NS(Fit=NS), create=True):
            for path in (sheet.DEFAULT, migration.TARGET):
                part = NS(origin=dict(learner=migration.plans(sheet.load(path))[-1]['learner']))
                before = digest(part.origin)
                for head in source.HEADS:
                    default = learning.settings(part, head)
                    self.assertEqual(default.device, 'cuda')
                    self.assertEqual(learning.settings(part, head, device='cuda'), default)
                    cpu = learning.settings(part, head, device='cpu')
                    self.assertEqual(vars(cpu), dict(vars(default), device='cpu'))
                self.assertEqual(digest(part.origin), before)

    def test_phase_isolation_and_cold_control_without_torch(self):
        # Call routing and protocol comparisons only. See continuity_cpu for real gradients.
        config = migration.plans(sheet.load())[-1]['learner']
        parts = [NS(role=r, origin=dict(role=r, learner=config), records=[r],
                    inputs=NS(check=lambda: None)) for r in source.ROLES]
        calls = []
        model = dict(vocab=[])

        def protocol(ds, cfg, initial):
            return dict(data=digest(ds), settings=vars(cfg).copy(), initial=initial)

        def fake_fit(ds, cfg, *, initial):
            calls.append((ds, cfg, initial))
            return dict(plan=protocol(ds, cfg, initial), model=model, curve=[], finished=True, kl_stop=False)

        resume = Mock(return_value=(config['tasks']['value']['epochs'], 0, []))
        learner = NS(Fit=NS, fit=fake_fit, protocol=protocol, prepare=lambda *a: None, Structured=None,
                     _fresh_start=lambda *a: model, _resume_identity=resume)
        self.enterContext(patch('training.loop.learner', learner, create=True))
        self.enterContext(patch.object(learning, 'aligned'))
        old, train = {'rows': ['history']}, {'rows': ['target']}
        datasets = {'target': train, 'history': old}
        self.enterContext(patch.object(learning, 'support', side_effect=lambda p, h: datasets.get(p.role, p.role)))
        self.enterContext(patch.object(learning.shards, 'dataset_id', side_effect=digest))
        compatible = self.enterContext(patch.object(data, 'compatible'))
        self.enterContext(patch.object(learning, 'transplant', return_value=('fresh+encoder', {})))
        baselines = self.enterContext(patch.object(learning.evaluation, 'baselines', return_value='target prior'))
        scale = self.enterContext(patch.object(learning.evaluation, 'calibrate', return_value=('scaled', {})))
        report = self.enterContext(patch.object(learning.evaluation, 'value_report', return_value={}))
        artifact = learning.pretrain(parts[0], 'value', device='cpu')
        out = learning.adapt(*parts, 'value', artifact, device='cpu')
        for body in (artifact, out):
            self.assertFalse(body['formal_admission'])
            self.assertEqual(body['device'], 'cpu')
        self.assertEqual(artifact['history']['origin']['learner']['device'], 'cuda')
        self.assertEqual([(ds, init) for ds, _, init in calls],
                         [(old, None), (train, 'fresh+encoder'), (train, None)])
        self.assertEqual([cfg.device for _, cfg, _ in calls], ['cpu']*3)
        self.assertIs(calls[1][1], calls[2][1])
        self.assertEqual(out['adapted']['fit']['settings'], out['target_only']['fit']['settings'])
        self.assertEqual(resume.call_args.args[1], calls[0][1])
        self.assertEqual(resume.call_args.args[3], artifact['checkpoint']['plan'])
        compatible.assert_called_once_with(train, 'evaluate', 'calibrate')
        baselines.assert_called_once_with(train)
        self.assertEqual([c.args for c in scale.call_args_list], [(model, 'calibrate')]*2)
        self.assertEqual([c.args for c in report.call_args_list], [('scaled', 'evaluate', 'target prior')]*2)

        with self.assertRaisesRegex(ValueError, 'pretraining provenance'):
            learning.adapt(*parts, 'value', artifact)
        artifact['checkpoint']['plan']['settings']['device'] = 'cuda'
        with self.assertRaisesRegex(ValueError, 'pretraining protocol'):
            learning.adapt(*parts, 'value', artifact, device='cpu')
        resume.assert_called_once()
        self.assertEqual(len(calls), 3)
        with patch.object(learner, 'fit', return_value=artifact['checkpoint']), \
                self.assertRaisesRegex(ValueError, 'exported fit protocol'):
            learning.pretrain(parts[0], 'value', device='cpu')
