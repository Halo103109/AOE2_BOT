"""Software-only scheduling tests. The exporter receives short handwritten tapes in temporary folders."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from referee_trends import ROLES, dispatch, gaps, measure, measured, paired
from tests.test_referee_trends import cache_result, invoke, observations
from tools import referee_export
from training import open_parallel
from training.loop import archive
from training.loop.protocol import digest, sealed
from training.referee_data import batches, replay, schema
from training.referee_value import fixture

GIB = 1 << 30


class Limits(unittest.TestCase):
    def test_cpu_quota_memory_disk_and_inode_caps(self):
        self.assertEqual(measure.capacity(4, 8, 12*GIB, 8*GIB, None), 4)
        self.assertEqual(measure.capacity(4, 3, 12*GIB, 8*GIB, None), 2)
        self.assertEqual(measure.capacity(4, 6, 3*GIB, 8*GIB, 2000), 1)
        self.assertEqual(measure.capacity(4, 6, 9*GIB, 6*GIB, 2000), 2)
        self.assertEqual(measure.capacity(4, 6, 9*GIB, 9*GIB, 1056), 1)
        for fields in [(0, 9, 9, 3000), (3, 2, 9, 3000), (3, 9, 5, 3000), (3, 9, 9, 1000)]:
            with self.assertRaisesRegex(ValueError, 'low-'):
                measure.capacity(4, fields[0], fields[1]*GIB, fields[2]*GIB, fields[3])

    def test_parallel_bound_and_failure_stops_dispatch(self):
        opened = []
        def start(i):
            opened.append(i)
            return NS(finished=lambda: len(opened) >= 4, finish=lambda: dict(status='BLOCKED' if i == 2 else 'VERIFIED'))
        report = dict(attempts=[], peak_workers=0)
        measure.drain(range(96), NS(start=start, slots=lambda active: 4), report)
        self.assertEqual(opened, [0, 1, 2, 3])
        self.assertEqual((report['peak_workers'], len(report['attempts'])), (4, 4))

    def test_all_workers_reaped_after_resource_stop(self):
        stopped = []
        def slots(active):
            if len(active) == 3:
                raise ValueError('low-memory')
            return 4
        def start(i):
            return NS(finished=lambda: False, stop=lambda: stopped.append(i))
        with self.assertRaisesRegex(ValueError, 'low-memory'):
            measure.drain(range(10), NS(start=start, slots=slots), dict(attempts=[], peak_workers=0))
        self.assertCountEqual(stopped, range(3))


class PublicCoordinator(unittest.TestCase):
    """Use the real CLI, audit-to-request projection, export parser, batch cache, package and publication.

    Replace the Linux archive review with a hand-made equivalent, and the simulator with the public
    cache_result function. No subprocess or engine can run, even on failure.
    """
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = batches.Cache(self.root/'cache', 'v4')
        self.study = self.root/'data'/'example'
        self.accepted = {s: digest('public-'+s) for s in ROLES}
        self.args = ['measure', str(self.study), '--cache', str(self.cache.root)]
        for s in ROLES:
            self.args.extend(['--'+s, self.accepted[s]])
        self.engine = ['--engine', str(self.root/'no-engine')]
        self.called, self.requests = [], []
        self.reject, self.damage = False, False
        self.parts, self.samples, self.pinned = {}, {}, {}
        self.absent = {('train', 2), ('dev', 7), ('calibration', 32)}
        self.make_inputs()
        self.enterContext(patch.object(measure, 'review', self.review))
        self.enterContext(patch.object(dispatch.Host, 'slots', lambda h, active: h.args.workers))
        self.enterContext(patch.object(dispatch.subprocess, 'Popen', self.worker))
        self.running = self.enterContext(patch.object(dispatch, '_running', return_value=False))
        self.enterContext(patch.object(dispatch, '_kill', lambda proc: proc.wait()))
        self.enterContext(patch.object(replay, 'checkout', return_value=self.root))
        self.enterContext(patch.object(replay, 'isolated', self.isolated))
        self.enterContext(patch.object(replay, 'identities', return_value=schema.V4.build))
        self.enterContext(patch.object(replay, 'extract', self.example))
        self.enterContext(redirect_stderr(io.StringIO()))
        if sys.platform != 'linux':
            # Only the test's disposable directories use these stand-ins for flock and dir_fd.
            def enter(host):
                if host.writing:
                    host.root.mkdir(exist_ok=True)
                host.lock = -1
                return host
            def folder(p):
                p.mkdir(exist_ok=True)
                return p
            self.enterContext(patch.object(dispatch.Host, '__enter__', enter))
            self.enterContext(patch.object(dispatch, '_folder', folder))
            self.enterContext(patch.object(dispatch, '_save', archive.write))
            self.enterContext(patch.object(dispatch, '_load', archive.read))
            self.enterContext(patch.object(open_parallel, 'guard', NS(THREADS=()), create=True))
            self.enterContext(patch.object(open_parallel, 'safeio', NS(read=Path.read_bytes), create=True))

    def make_inputs(self):
        frozen = NS(id=digest('public'), version='v4', salt=fixture.SALT, engine=schema.V4.build,
                    rules=schema.V4.rule['fingerprint'], entries={k: dict(controller=dict(kind='base'), strategy=k)
                                                               for k in ('rule', 'pressure')})
        def read(path, expected):
            doc = self.pinned[path]
            self.assertEqual(digest(doc), expected)
            return doc
        samples = []
        for inactive in (None, 600):
            job, summary, evidence = observations([0, 300, 540, 600], inactive_from=inactive)
            samples.append((paired.parent(job, summary, evidence, hz=2, period=15), evidence))
        for s in ROLES:
            self.parts[s] = NS(split=s, frozen=frozen, home=self.study, records=[], parents=[],
                               inputs=NS(check=lambda: None, archive=read))
        for s, _, family in fixture.openings(dict.fromkeys(ROLES, 8)):
            part = self.parts[s]
            for i in range(4):
                match = digest([family, i])
                game, evidence = samples[i % 2]
                parent = replace(game, job=dict(game.job, family=family))
                body = dict(evidence['snapshot']['body'], session=digest([match, 'session']), branch=match)
                doc = dict(snapshot=sealed(body))
                key = doc['snapshot']['sha256']
                record = dict(artifact=digest([match, 'archive']), split=s, match=match, snapshot=key,
                              family=family, seed=int(family.split('-')[1]), hash=body['session'], evidence=digest(doc))
                path = self.study/'reference'/s/'games'/record['artifact']/'evidence.json.gz'
                self.pinned[path] = doc
                part.records.append(record)
                part.parents.append(parent)
                self.samples[key] = (parent, record, frozen)
        first = next(iter(self.samples))
        coverage = measured.Coverage()
        parent, record, frozen = self.samples[first]
        coverage.add(parent, record, self.rows(first), frozen)
        self.template = coverage.report()

    def rows(self, key):
        result = cache_result(*self.samples[key])
        m = result['match']
        m.update(world=digest(['world', key]), opening=digest(m['family']))
        for label in result['labels']:
            label['evidence']['world'] = m['world']
        return result

    def review(self, args, accepted):
        self.assertEqual(accepted, self.accepted)
        tickets = []
        doc = dict(evidence_checked=True, reservation_checked=True, version=schema.V4.package,
                   engine=schema.PIN_V4['revision'], build=schema.V4.build, feature_schema=schema.FEATURE_SCHEMA,
                   study=digest('public'), prefixes=accepted, splits={}, cache_requested=True,
                   cache_found=args.cache.exists(), diagnostic_code=digest('example'), gaps=gaps(dict.fromkeys(ROLES, 8)))
        for s, part in self.parts.items():
            missing = []
            for i, r in enumerate(part.records, 1):
                k = r['snapshot']
                identity = self.cache.identity(dict(sha256=k, family=r['family']), salt=fixture.SALT, fixture=False)
                path = self.cache.path(identity)
                if (s, i) in self.absent:
                    if not path.exists():
                        missing.append(i)
                        continue
                    body = archive.read(path)
                    self.assertEqual(body['identity'], identity)
                    checked = measured.Coverage()
                    checked.add(part.parents[i-1], r, body['result'], part.frozen)
                    content, match = digest(body), body['result']['match']
                else:  # previously checked rows need only their ticket and match identity
                    content = digest(['prior', k])
                    match = dict(recording=k, family=r['family'], seed=r['seed'], source='sim', intervened=False,
                                 split=s, match_id=r['match'], session=r['hash'], opening=digest(r['family']),
                                 world=digest(['world', k]))
                tickets.append(NS(path=path, match=match, content=content))
            facts = dict(self.template, measured_parents=32-len(missing), missing_positions=missing,
                         files_digest=digest([s, missing]))
            doc['splits'][s] = dict(parents=32, families=8, natural_families=8, outcomes=dict(decided=32, invalid=0),
                                    unresolved_share=0., global_measurements=facts, paired=paired.coverage(part.parents))
        return measure.Review(args.cache, accepted, doc, self.parts, tickets)

    def isolated(self, engine, job, **kw):
        self.assertEqual((kw['version'], job['task'], len(job['items'])), ('v4', 'measure', 1))
        return batches.replay_batch(dict(job, version='v4'))

    def example(self, snapshot, **kw):
        self.assertFalse(kw['fixture'])
        k = snapshot['sha256']
        self.called.append(k)
        if self.reject:
            raise replay.Refused('public failure')
        return self.rows(k)

    def worker(self, cmd, **kw):
        self.assertEqual(cmd[cmd.index('export')-1], str(dispatch.EXPORT))
        raw = json.loads(Path(cmd[cmd.index('--request')+1]).read_bytes())
        self.assertEqual(set(raw), {'schema', 'version', 'salt', 'items', 'fixture'})
        self.assertEqual((raw['version'], raw['fixture'], raw['salt']), ('v4', False, fixture.SALT))
        item, = raw['items']
        self.assertEqual(item['recording'], 'snapshot.json.gz')
        self.requests.append(item['sha256'])
        proc = NS(pid=2000001, returncode=None, poll=lambda: proc.returncode, wait=lambda: proc.returncode)
        def invoke_native(token):
            self.assertEqual(token, b'1')
            self.assertTrue((kw['cwd'].parent/'start.json.gz').exists())
            with redirect_stdout(io.StringIO()) as out:
                proc.returncode = referee_export.main(cmd[cmd.index('export'):])
            Path(kw['stdout'].name).write_bytes(out.getvalue().encode())
            if self.damage:
                (kw['cwd']/'package'/'frames.jsonl.gz').chmod(0o600)
                (kw['cwd']/'package'/'frames.jsonl.gz').write_bytes(b'damaged')
        proc.stdin = io.BytesIO()
        proc.stdin.write = invoke_native
        return proc

    def test_plan_benchmark_repeat_fill_then_no_op(self):
        code, plan = invoke(*self.args)
        self.assertEqual((code, plan['status'], plan['validated'], plan['missing']), (3, 'BLOCKED', 93, 3))
        self.assertFalse(self.cache.root.exists())
        self.assertEqual(plan['missing_positions'], dict(train=[2], dev=[7], calibration=[32]))
        for coverage in plan['observation_coverage'].values():
            self.assertEqual((coverage['paired_decisions'], coverage['single_seat_decisions'],
                              coverage['seat_rows']), (112, 16, 240))
            self.assertEqual(coverage['rows_by_seat'], {'1': 128, '2': 112})
            self.assertEqual(coverage['asymmetric_parents'][0]['position'], 2)
        args = [*self.args, '--benchmark', *self.engine]
        code, one = invoke(*args)
        self.assertEqual((code, one.get('missing'), one['parents_replayed']), (3, 2, 1), one)
        self.assertEqual((one['verified_steps'], one['new_replay_steps'], one['remaining_steps']), (4, 4, 8))
        self.assertEqual(one['attempts'][0]['verified_ticks'], 1202)
        self.assertEqual(invoke(*args)[1]['parents_replayed'], 0)
        code, done = invoke(*self.args, '--fill', '--workers', '4', *self.engine)
        self.assertEqual((code, done['status'], done['missing']), (0, 'EVIDENCE_READY', 0), done)
        self.assertEqual(done['observation_coverage'], plan['observation_coverage'])
        self.assertEqual((len(self.requests), len(set(self.called))), (3, 3))
        self.assertEqual(self.called, [self.parts[s].records[i-1]['snapshot'] for s, i in
                                       [('train', 2), ('dev', 7), ('calibration', 32)]])
        self.assertFalse(done['training_eligible'] or done['formal_admission'] or done['real_fit'])
        self.assertEqual(invoke(*self.args, '--fill', *self.engine)[1]['attempts'], [])
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(len(list(self.cache.root.rglob('end.json.gz'))), 3)

    def test_failed_worker_then_resume_and_missing_published_refused(self):
        self.reject = True
        code, failed = invoke(*self.args, '--fill', *self.engine)
        self.assertEqual((code, len(self.called), failed['missing']), (3, 1, 3), failed)
        self.assertIn('public failure', failed['attempts'][0]['error'])
        self.reject = False
        self.assertEqual(invoke(*self.args, '--benchmark', *self.engine)[1]['missing'], 2)
        self.assertEqual(self.called[0], self.called[1])
        next((self.cache.root/'games').iterdir()).unlink()
        code, blocked = invoke(*self.args, '--fill', *self.engine)
        self.assertEqual(code, 3)
        self.assertIn('disappeared', blocked['reason'])
        self.assertEqual(len(self.called), 2)

    def test_package_corruption_keeps_staged_cache_for_verified_restart(self):
        self.damage = True
        args = [*self.args, '--benchmark', *self.engine]
        code, bad = invoke(*args)
        self.assertEqual(code, 3, bad)
        self.assertIn('digest', bad['attempts'][0]['error'])
        self.assertFalse(any((self.cache.root/'games').iterdir()))
        self.damage = False
        code, resumed = invoke(*args)
        self.assertEqual((code, resumed['missing'], resumed['parents_replayed']), (3, 2, 0), resumed)
        self.assertTrue(resumed['attempts'][0]['staged_cache'])
        self.assertEqual((bad['parents_replayed'], resumed['verified_steps'], resumed['new_replay_steps']), (1, 4, 0))
        self.assertEqual(len(self.called), 1)

    def test_interrupted_process_group_and_staged_tampering_block(self):
        self.damage = True
        args = [*self.args, '--benchmark', *self.engine]
        _, failed = invoke(*args)
        self.assertEqual(failed['attempts'][0]['status'], 'BLOCKED')
        self.damage = False
        end = next(self.cache.root.rglob('end.json.gz'))
        end.unlink()  # abrupt death after the native worker wrote its stage
        self.running.return_value = True
        self.assertIn('still active', invoke(*args)[1]['reason'])
        self.assertFalse(end.exists())
        self.running.return_value = False
        stage = next(self.cache.root.glob('.g-open-v1/*/staging/games/*.json.gz'))
        body = archive.read(stage)
        body['result']['match']['end_tick'] += 1
        stage.unlink()
        archive.write(stage, body)
        code, changed = invoke(*args)
        self.assertEqual(code, 3)
        self.assertIn('parent identity', changed['reason'])
        self.assertEqual(archive.read(end)['status'], 'INTERRUPTED')
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(any((self.cache.root/'games').iterdir()))

    def test_ineligible_results_and_changed_snapshot_block_before_launch(self):
        original = self.review
        def no_natural(args, approved):
            view = original(args, approved)
            view.report['splits']['dev']['natural_families'] = 7
            return view
        with patch.object(measure, 'review', no_natural):
            code, held = invoke(*self.args, '--fill', *self.engine)
            self.assertEqual(code, 3)
            self.assertIn('ineligible', held['reason'])
        with patch.object(measure.Parent, 'snapshot', side_effect=ValueError('changed snapshot')):
            self.assertIn('changed snapshot', invoke(*self.args, '--fill', *self.engine)[1]['reason'])
        self.assertFalse(self.requests)

    def test_irrecoverable_history_and_interrupt_return_blocked(self):
        self.template['windows_s'][300]['anchor_not_saved'] = 1
        args = [*self.args, '--fill', *self.engine]
        code, held = invoke(*args)
        self.assertEqual(code, 3)
        self.assertIn('unsaved-global-anchor', held['reason'])
        self.template['windows_s'][300]['anchor_not_saved'] = 0
        with patch.object(dispatch.Host, 'start', side_effect=KeyboardInterrupt):
            code, interrupted = invoke(*args)
            self.assertEqual((code, interrupted['status'], interrupted['evidence']), (3, 'BLOCKED', None))
            self.assertIn('interrupted', interrupted['reason'])
        self.assertFalse(self.requests)

    def test_new_missing_parent_cannot_expand_the_initial_request(self):
        invoke(*self.args, '--benchmark', *self.engine)
        self.absent.add(('train', 1))
        code, held = invoke(*self.args, '--fill', *self.engine)
        self.assertEqual(code, 3)
        self.assertIn('disappeared', held['reason'])
        self.assertEqual(len(self.called), 1)

    def test_invalid_requests_do_not_dispatch(self):
        for extra in [self.engine, ['--benchmark'], ['--workers', '2'], ['--fill', '--timeout', '0', *self.engine]]:
            self.assertEqual(invoke(*self.args, *extra)[0], 3)
        for extra in [['--workers', '5'], ['--request', 'foreign'], ['--benchmark', '--fill']]:
            with self.assertRaises(SystemExit):
                invoke(*self.args, *extra)
        self.assertEqual(invoke(*self.args, '--dev', self.accepted['train'])[0], 3)
        self.assertFalse(self.called or self.requests)

    def test_duplicate_snapshot_and_wrong_partition_refused(self):
        part = self.parts['dev']
        with patch.dict(part.records[6], snapshot=self.parts['train'].records[1]['snapshot']):
            self.assertEqual(invoke(*self.args, '--fill', *self.engine)[0], 3)
        with patch.dict(part.records[6], split='test'):
            self.assertEqual(invoke(*self.args, '--fill', *self.engine)[0], 3)
        self.assertFalse(self.requests)
