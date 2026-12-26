"""Offline counterexamples for the four-parent audit. These records are never bench evidence."""
from contextlib import redirect_stderr
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import io
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest

from tests.loop_cases import executed
from training.loop import archive, branches, comparison, protocol, study
from training.loop.protocol import digest
from training.open_parallel import coordinator, source

# The pinned engine also has a tools package.
_spec = spec_from_file_location('loop_open_four', source.OWN/'tools/loop_open_four.py')
audit = module_from_spec(_spec)
_spec.loader.exec_module(audit)

KEYS = [digest(p) for p in audit.POSITIONS]
PROBES = {(p, i): dict(start=digest([p, i]), tick=60*(i+1), choices=[3, 0, 2])
          for p in audit.POSITIONS for i in range(2)}


def records(kind):
    """A ledger with out-of-order completions. Replay already knows the menus at dispatch."""
    limits = vars(coordinator.Limits(1)) | dict(workers=4, ahead=4, cpus=6)
    rows = [dict(event='start', kind=kind, upto=4, limits=limits, branch_parallel=True, branch_parallel_requested=True)]
    receipts = {p: dict(parent=5., total=12.5, branches={(i, j): 1.25 for i in range(2) for j in range(3)},
                        files={'summary': KEYS[p-1]}) for p in audit.POSITIONS}

    def emit(event, p, **fields):
        job = KEYS[p-1]
        rows.append(dict(event=event, position=p, kind=kind, attempt=f'{kind}-{p:04d}-{job[:16]}-1') | fields)

    def parent(p):
        emit('started', p, job=KEYS[p-1], branch_parallel=True, **(dict(probes=2) if kind == source.FORKS else {}))
        emit('parent_started', p, kind=kind+'_parent', pid=100+p, job=KEYS[p-1], parent_run='run-1')

    def release(p):
        emit('parent_staged', p, kind=kind+'_parent', parent_run='run-1', exit=0, processor_seconds=4, status='ok',
             peak=900, threads=1, branched_count=2 if kind == source.GAME else 0)

    def child(p, i, j, start):
        fields = dict(kind=kind+'_branch', probe_idx=i, choice_idx=j, action=PROBES[p, i]['choices'][j],
                      branch_run='run-1')
        if start:
            emit('branch_started', p, **fields, pid=200+len(rows), job=KEYS[p-1])
        else:
            emit('branch_staged', p, **fields, exit=0, processor_seconds=1, seconds=1.25, peak=850, threads=1)

    if kind == source.GAME:
        for p in audit.POSITIONS:
            parent(p)
        for i in range(2):
            for p in audit.POSITIONS:
                emit('probe_ready', p, probe_idx=i, **PROBES[p, i])
        release(4)
        child(1, 0, 0, True)
        for p in (2, 3, 1):
            release(p)
    for p in audit.POSITIONS:
        if kind == source.FORKS:
            parent(p)
        for i in range(2):
            for j in range(3):
                if kind == source.FORKS or (p, i, j) != (1, 0, 0):
                    child(p, i, j, True)
            for j in (2, 0, 1):
                child(p, i, j, False)
        if kind == source.FORKS:
            release(p)
        emit('staged', p, files=receipts[p]['files'], seconds=12.5, branch_parallel=True)
        emit('published', p, files=receipts[p]['files'])
    parents = 4 if kind == source.GAME else 1
    stats = dict(kind=kind, jobs_started=4, jobs_completed=4, branch_jobs_started=24, branch_jobs_completed=24,
                 parent_jobs_reused=0, branch_jobs_reused=0, branch_jobs_lost=0, branch_lost=[], stopped=None,
                 published=list(audit.POSITIONS), waiting=[], lost=[], outside=[], degraded=False,
                 workers=4, requested_workers=4, branch_parallel=True, branch_parallel_requested=True,
                 unverified=[], repaired=[], reused=[], degraded_events=0, degradation_reasons=[],
                 proofs=dict(landed=[], pending=[]),
                 processor_seconds=40, parent_processor_seconds=16, branch_processor_seconds=24,
                 phase_cpu=dict(parent=16, branch=24, helper=0, coordinator=1, total=41),
                 worker_seconds=50, parent_worker_seconds=20, branch_worker_seconds=30,
                 observed_workers=4, observed_parent_workers=parents, observed_branch_workers=3,
                 peak=dict(threads=1, one=900, workers=4, parent_workers=parents, branch_workers=3),
                 phases=dict(branch_overlap=1))
    rows.append(dict(event='end', **stats))
    return [dict(r, run='collection-99') for r in rows], stats, receipts


class EventTests(unittest.TestCase):
    def test_replay_does_not_require_four_simultaneous_parents(self):
        for kind, peak in ((source.GAME, 4), (source.FORKS, 1)):
            rows, stats, receipts = records(kind)
            out, _ = audit.stage(rows, kind, KEYS, PROBES, stats, receipts)
            self.assertEqual((out['parents'], out['branches'], out['peak'], out['active_at_exit']), (4, 24, 4, 0))
            self.assertEqual((out['parent_peak'], out['branch_peak']), (peak, 3))

    def test_reject_bad_histories_despite_success_totals(self):
        for event, change in (
                ('parent_started', dict(pid=104)), ('parent_started', dict(job=KEYS[2])),
                ('probe_ready', dict(tick=61)), ('parent_staged', dict(exit=-9)),
                ('parent_staged', dict(branched_count=0)), ('parent_staged', dict(processor_seconds=4.01)),
                ('branch_staged', dict(seconds=1.251)), ('branch_staged', dict(processor_seconds=1.02)),
                ('branch_staged', dict(threads=2)), ('staged', dict(seconds=12.499)), ('published', dict(files={})),
                ('branch_started', dict(choice_idx=False)), ('parent_staged', dict(exit=False)),
                ('branch_started', dict(choice_idx=1)), ('branch_staged', dict(event='branch_lost')),
                ('branch_staged', dict(exit=75)), ('published', dict(run='other')),
                ('staged', dict(event='published')), ('end', dict(observed_workers=2))):
            rows, stats, receipts = records(source.GAME)
            next(r for r in rows if r['event'] == event).update(change)
            with self.subTest(event=event, change=change), self.assertRaises(ValueError):
                audit.stage(rows, source.GAME, KEYS, PROBES, stats, receipts)

    def test_reject_matching_but_false_reports(self):
        for change in (dict(requested_workers=3), dict(degraded=True), dict(degraded_events=1),
                       dict(degradation_reasons=['memory']), dict(unverified=[3]), dict(parent_jobs_reused=1),
                       dict(branch_jobs_completed=23), dict(worker_seconds=49.999), dict(parent_worker_seconds=19),
                       dict(branch_worker_seconds=31), dict(processor_seconds=41), dict(parent_processor_seconds=15),
                       dict(phase_cpu=dict(parent=16, branch=24, helper=1, coordinator=1, total=42)),
                       dict(phase_cpu=dict(parent=16, branch=24, helper=0, coordinator=1, total=40))):
            rows, stats, receipts = records(source.FORKS)
            stats.update(change)
            rows[-1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.stage(rows, source.FORKS, KEYS, PROBES, stats, receipts)

    def test_independent_rounding_of_wait4_samples(self):
        rows, stats, receipts = records(source.GAME)
        for r in [r for r in rows if r['event'] == 'parent_staged'][:2]:
            r['processor_seconds'] = 4.001
        for r in [r for r in rows if r['event'] == 'branch_staged'][:10]:
            r['processor_seconds'] = .999
        audit.stage(rows, source.GAME, KEYS, PROBES, stats, receipts)

    def test_top_level_bench_is_also_required(self):
        arms = {name: dict(processor_seconds=42, parallel=records(kind)[1])
                for name, kind in [('collect', source.GAME), ('replay', source.FORKS)]}
        arms['freeze'] = dict(processor_seconds=1.)
        original = {k: dict(processor_seconds=2.) for k in arms}
        report = dict(schema=audit.benchmark.SCHEMA, plan='plan', status='PASS', workers=4, games=4,
                      requested_workers=4, observed_branch_workers=3, observed_workers=4, workers_seen=4,
                      degraded=False, branch_parallel=True, arms=dict(original=original, parallel=arms))
        audit.check_bench(report, 'plan')
        for change in (dict(degraded=True), dict(requested_workers=2), dict(unverified=[1]),
                       dict(workers_seen=3), dict(observed_branch_workers=4)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.check_bench(dict(report, **change), 'plan')
        arms['collect']['processor_seconds'] = 40.99
        with self.assertRaisesRegex(ValueError, 'whole command'):
            audit.check_bench(report, 'plan')
        arms['collect']['processor_seconds'] = 42
        original['replay']['processor_seconds'] = False
        with self.assertRaisesRegex(ValueError, 'worker time'):
            audit.check_bench(report, 'plan')

    def test_refuse_a_run_with_relaxed_limits(self):
        for field in ('cpus', 'worker', 'reserve', 'disk'):
            rows, stats, receipts = records(source.FORKS)
            rows[0]['limits'][field] = 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'resource limits'):
                audit.stage(rows, source.FORKS, KEYS, PROBES, stats, receipts)

    def test_reject_fifth_concurrent_worker_missing_exit_and_duplicate_publication(self):
        for event in ('parent_staged', 'branch_staged', 'published'):
            rows, stats, receipts = records(source.GAME)
            index = next(i for i, r in enumerate(rows) if r['event'] == event)
            if event == 'parent_staged':
                rows[index], rows[index+1] = rows[index+1], rows[index]
            elif event == 'branch_staged':
                rows.pop(index)
            else:
                rows.insert(index, rows[index])
            with self.subTest(event=event), self.assertRaises(ValueError):
                audit.stage(rows, source.GAME, KEYS, PROBES, stats, receipts)

    def test_disk_event_and_live_process_evidence_are_all_required(self):
        rows, stats, receipts = records(source.GAME)
        events, parents = audit.stage(rows, source.GAME, KEYS, PROBES, stats, receipts)
        samples = [dict(start=t, end=t+1, workers=[
            dict(pid=pid, group=pid, state='R', parent=99, cpu=t, born=p) for p, pid in parents.items()])
                   for t in (11, 15)]
        ready, done = [5, 6, 10, 8], [25, 21, 24, 20]

        def check(e=events, s=samples, r=ready):
            return audit.overlap(e.copy(), parents, s, r, done, 99)

        self.assertTrue(check())
        self.assertFalse(check(r=[5, 6, 20, 8]))  # equal nanoseconds cannot establish precedence
        self.assertFalse(check(e=dict(events, first_probes=[1, 2, 3, events['first_parent_staged']+1])))
        self.assertFalse(check(e=dict(events, first_branch=(2, 0, 0))))
        self.assertFalse(check(s=samples[:1]))
        for field, other in (('born', 55), ('parent', 88), ('state', 'Z'), ('pid', 101)):
            wrong = deepcopy(samples)
            wrong[1]['workers'][1][field] = other
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(s=wrong)
        samples[1]['workers'][1]['cpu'] = samples[0]['workers'][1]['cpu']
        self.assertFalse(check())

    def test_linux_stat_fields(self):
        me = audit._stat(os.getpid())
        self.assertEqual((me['parent'], me['group']), (os.getppid(), os.getpgrp()))
        self.assertGreater(me['born'], 0)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.desk = audit.ledger.Desk(self.root/'parallel/base', 'study')

    def attempt(self, kind, p):
        """Use the actual ledger writers, without starting a game or a coordinator."""
        task = dict(parent=77, binding=dict(study='local'), source=dict(changed=False))
        job = KEYS[p-1]
        probes = [dict(probe_idx=i, start_sha256=digest([p, i]), tick=60*(i+1), tape_frames=i+4,
                       choices=[3, 0, 2]) for i in range(2)]
        replay = kind == source.FORKS
        inputs = dict(source_files={'summary': digest(p)}, schedule_desc=digest(0)) if replay else {}
        extra = dict(inputs, probe_plan=probes) if replay else {}
        folder = self.desk.new(kind, p, job, task, branch_parallel=True, **extra).folder
        extra = dict(inputs, probe_count=2) if replay else {}
        parent = self.desk.new_parent_run(folder, kind+'_parent', p, job, task, **extra)
        done = dict(status='ok', desc=digest([p, kind]), **extra)
        audit.ledger.dump(parent/'result.json', dict(kind=kind+'_parent', job=job, parent=done, seconds=5.))
        checks = {}
        for i, probe in enumerate(probes):
            extra = inputs if replay else dict(probe_root='root', probe_file=str(i), probe_desc=digest(i),
                                               preview_digest=digest([i]))
            if not replay:
                probe.update(path=str(i), desc=digest(i), probe_root='root', preview_digest=digest([i]))
            for j, action in enumerate(probe['choices']):
                branch = self.desk.new_branch_run(folder, kind+'_branch', p, job, i, j, task, action=action,
                                                   start_sha256=probe['start_sha256'], tick=probe['tick'],
                                                   tape_frames=probe['tape_frames'], **extra)
                meta = dict(action=action, probe_idx=i, choice_idx=j)
                audit.ledger.dump(branch/'result.json', dict(kind=kind+'_branch', job=job, branch=meta, seconds=1.25))
                checks[i, j] = probe, meta
        files = {'proof' if replay else 'game': digest(p)}
        audit.ledger.dump(folder/'result.json', dict(job=job, kind=kind, files=files, probes=2, branches=6,
                                                    branch_parallel=True, seconds=12.5))
        return folder, dict(task, position=p, job=job), kind, dict(inputs, probes=probes), done, checks, files

    def test_every_task_and_result_is_required_even_if_entire_scan_is_empty(self):
        with self.assertRaisesRegex(ValueError, 'missing or unexpected attempt'):
            audit.inventory(self.root, self.desk.folder, KEYS)
        for kind in (source.GAME, source.FORKS):
            for p in audit.POSITIONS:
                self.attempt(kind, p)
        audit.inventory(self.root, self.desk.folder, KEYS)
        for kind in (source.GAME, source.FORKS):
            folder = next((self.desk.folder/'attempts').glob(kind+'-0004-*'))
            for missing in ('parent/run-1/result.json', 'parent/run-1/task.json',
                            'branches/p001-c002/run-1/result.json', 'task.json'):
                path = folder/missing
                initial = path.read_bytes()
                path.unlink()
                with self.subTest(kind=kind, missing=missing), self.assertRaisesRegex(ValueError, 'scan'):
                    audit.inventory(self.root, self.desk.folder, KEYS)
                path.write_bytes(initial)
        stray = self.root/'original/parent/run-1/result.json'
        stray.parent.mkdir(parents=True)
        stray.touch()
        with self.assertRaisesRegex(ValueError, 'extra result'):
            audit.inventory(self.root, self.desk.folder, KEYS)
        stray.unlink()
        (folder/'parent/run-2').mkdir()
        with self.assertRaisesRegex(ValueError, 'repeated worker'):
            audit.inventory(self.root, self.desk.folder, KEYS)

    def test_task_and_result_must_agree_with_checked_documents(self):
        for kind in (source.GAME, source.FORKS):
            args = self.attempt(kind, 1)
            self.assertEqual(audit.check_attempt(*args)['total'], 12.5)
            for name, change in (
                    ('parent/run-1/result.json', dict(parent=dict(args[4], desc='wrong'))),
                    ('parent/run-1/result.json', dict(job=KEYS[1])), ('parent/run-1/result.json', dict(seconds=True)),
                    ('parent/run-1/result.json', dict(seconds=4.99)), ('parent/run-1/task.json', dict(parent=78)),
                    ('parent/run-1/task.json', dict(source_files={})), ('task.json', dict(binding={})),
                    ('branches/p000-c001/run-1/task.json', dict(choice_idx=2)),
                    ('branches/p001-c002/run-1/result.json', dict(kind='other')),
                    ('result.json', dict(branches=5)), ('result.json', dict(files={}))):
                path = args[0]/name
                original = audit.ledger.load(path)
                audit.ledger.dump(path, dict(original, **change))
                with self.subTest(kind=kind, file=name, change=change), self.assertRaises(ValueError):
                    audit.check_attempt(*args)
                audit.ledger.dump(path, original)

    def test_resealed_parent_must_still_match_the_recording_and_proof(self):
        prod = source.Source()
        code = dict(prod.proofs._here(), sim=digest('fixture'))
        job = dict(seat=1, split='train')
        key, match = digest(job), digest('match')
        base = dict(match=match, job=job, ending='timeout', hash='session')
        starts = [dict(status='branched', tape_frames=i, tick=i+1, start=digest(i), choices=[0, 1, 2])
                  for i in range(2)]
        body = dict(tape=[], branch=match, session='session', execution=digest([[], []]))
        data = dict(snapshot=protocol.sealed(body), execution=[], jobs=[], decisions=[])
        probes = [dict(p, attempts=digest([]), execution={}, comparison={}) for p in starts]
        evidence = dict(data, probes=probes, branches=[[{}, {}, {}] for _ in starts])
        recording = dict(q=evidence['branches'], clone=[])
        game = self.root/'reference/train/games/artifact'
        summary = dict(base, probes=probes, artifact=game.name,
                       evidence=archive.write(game/'evidence.json.gz', evidence),
                       recording=archive.write(game/'recording.json.gz', recording))
        archive.write(game/'summary.json.gz', summary)
        archive.write(self.root/'reference/train'/source.SCHEDULE, [job])
        part = SimpleNamespace(home=self.root, source=prod, jobs=[job], keys=[key], binding=lambda: dict(code=code),
                               order=dict(code=code), frozen=dict(engine=digest(code), plan={}),
                               folder=lambda p: game.relative_to(self.root), summary=lambda p: summary)
        plan = audit.branching.plan_replay_branches(part, 1)
        for kind in (source.GAME, source.FORKS):
            folder = self.root/kind/'parent/run-1'
            (folder/'probes').mkdir(parents=True)
            identity = dict(position=1, job=key, binding=part.binding())
            if kind == source.GAME:
                fields = dict(identity, schema=audit.branching.PARENT_COLLECT_SCHEMA, match=match,
                              continuation=match, branched_count=2)
                doc = dict(fields, seat=1, non_q_inputs=dict(clone=[]), summary_base=base, probes=starts, **data)
                for i, item in enumerate(starts):
                    audit.ledger.dump(folder/'probes'/f'probe-{i:03d}.ready.json', item)
                done = dict(fields, probes=starts)
                wrong = dict(doc, decisions=[1])
            else:
                inputs = plan['source_files'], plan['schedule_desc']
                fields = dict(identity, schema=audit.branching.PARENT_REPLAY_SCHEMA,
                              source_files=inputs[0], schedule_desc=inputs[1])
                core = audit.branching._replay_proof_contract(part, 1, source.PARENT, summary, evidence, probes)[0]
                doc = dict(fields, found=core)
                done = dict(fields, probe_count=2)
                wrong = dict(doc, found=dict(core, forks=1))

            def check(document):
                path = folder/'parent.json.gz'
                path.unlink(missing_ok=True)
                archive.write(path, document)
                audit.ledger.dump(folder/'parent.done.json', dict(done, status='ok', file=path.name,
                                                                 desc=audit.ledger.describe(path)))
                if kind == source.GAME:
                    audit.collect_parent(part, 1, folder, summary, evidence, recording)
                else:
                    audit.branching.verify_replay_parent(part, 1, folder, *inputs, 2)

            check(doc)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'parent (document|proof)'):
                check(wrong)


class IsolationTests(unittest.TestCase):
    def test_clean_producer_matches_checkout_and_actual_loop(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            code = root/'training/loop/module.py'
            code.parent.mkdir(parents=True)
            code.write_text('version = 1')
            (root/'.gitignore').write_text('ignored\n')

            def git(*args):
                subprocess.run(['git', '-C', root, '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                                *args], check=True, env=audit.sim_evidence._inspection_environment(os.environ))

            git('init', '-q')
            git('add', '.')
            git('commit', '-qm', 'baseline')
            actual = audit.clean_producer(root)
            self.assertEqual(audit.clean_producer(root, actual), actual)
            for change in (dict(changed=True), dict(changed=0), dict(loop=digest('other')), dict(revision='0'*40),
                           dict(root='another checkout')):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'producer differs'):
                    audit.clean_producer(root, dict(actual, **change))
            for path in (root/'ignored', root/'untracked', code):
                path.write_text('version = 2')
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'clean BOT'):
                    audit.clean_producer(root, actual)
                if path != code:
                    path.unlink()
            git('commit', '-qam', 'different revision')
            with self.assertRaisesRegex(ValueError, 'producer differs'):
                audit.clean_producer(root, actual)

    def test_deadline_and_failure_only_reap_own_descendants(self):
        def sleepers():
            if os.fork() == 0:
                os.setsid()
                if os.fork() == 0:
                    if os.fork() == 0:
                        os.setsid()
                (root/str(os.getpid())).touch()
                time.sleep(15)
                os._exit(0)
            if fail:
                until = time.monotonic()+2
                while len(list(root.iterdir())) < 3 and time.monotonic() < until:
                    time.sleep(.01)
                raise RuntimeError('intentional failure')
            time.sleep(15)

        with subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(15)']) as other:
            try:
                for fail in (False, True):
                    with TemporaryDirectory() as folder:
                        root = Path(folder)
                        if fail:
                            with redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, 'isolated benchmark failed'):
                                audit._bounded(sleepers, 4)
                        else:
                            self.assertEqual(audit._bounded(sleepers, 1), dict(status='TIMEOUT', timeout_seconds=1))
                        self.assertEqual(len(list(root.iterdir())), 3)
                        for marker in root.iterdir():
                            self.assertFalse(Path('/proc', marker.name).exists())
                        self.assertIsNone(other.poll())
            finally:
                other.terminate()

    def test_deadline_range_and_clean_exit(self):
        for limit in (0, -1, True, 86401):
            with self.assertRaises(ValueError):
                audit._bounded(lambda: {}, limit)
        self.assertEqual(audit._bounded(lambda: {'ok': True}, 1), {'ok': True})


class PilotTests(unittest.TestCase):
    def test_short_pilot_keeps_the_public_inputs_and_first_four_jobs(self):
        plan = audit.short_plan()
        self.assertEqual(plan['purpose'], 'reference-pilot')
        self.assertEqual(plan['cases'][0]['game']['limit_s'], 120)
        self.assertEqual([plan['settings'][k] for k in ('probes', 'alternatives', 'economy_s')], [[30, 60, 180], 3, 60])
        self.assertEqual(plan['engine'], audit.ledger.load(audit.PLANS/'siege-course-v4.json')['engine'])
        prod = source.Source()
        jobs = prod.pilot._jobs(dict(plan=plan, openings=study.assignments(plan)))[:4]
        self.assertEqual([(j['seed'], j['opponent'], j['reverse']) for j in jobs],
                         [(2241001, name, reverse) for name in ('pressure', 'range-pressure') for reverse in (False, True)])
        self.assertEqual(len({digest(job) for job in jobs}), 4)

    def test_resource_refusal_never_starts_bench(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)/'unused'
            resources = audit.preflight(root.parent)
            self.assertEqual(resources['needed_bytes'], 9*2**30)
            self.assertEqual(resources['needed_disk_bytes'], 5*2**30)
            if resources['cpus'] < 5:
                self.assertEqual(audit.run(root, root.parent/'absent')['status'], 'BLOCKED')
                self.assertFalse(root.exists())

    def test_verify_rejects_other_plans_before_visiting_a_bench(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root/'plan.json'
            audit.ledger.dump(plan, dict(audit.short_plan(), purpose='other'))
            before = plan.stat().st_mtime_ns, plan.read_bytes()
            with self.assertRaisesRegex(ValueError, 'only the public short pilot'):
                audit.verify(root, root/'absent')
            self.assertEqual(list(root.iterdir()), [plan])
            self.assertEqual((plan.stat().st_mtime_ns, plan.read_bytes()), before)

    def test_full_rows_and_recomputed_payment_and_outcome(self):
        group = [dict(action=i, target='unresolved', stop=240, final=digest(i), order_digest=digest(i),
                      match=digest([i])) for i in range(3)]
        for r in group:
            r['execution'] = dict(executed(r), ending='timeout')
        probe = dict(choices=[0, 1, 2], tick=60, execution=branches.execution_group(group, 60),
                     attempts=digest(group), comparison=comparison.compare(group))
        prod = source.Source()
        self.assertEqual(audit.check_group(prod, probe, group, group, group)['paid_variants'], 3)
        short = deepcopy(group)
        short[1]['stop'] -= 1
        with self.assertRaisesRegex(ValueError, 'unfinished fork'):
            audit.check_group(prod, probe, short, short, short)
        for change in (dict(target='win'), dict(final=digest('other')), dict(stop=True),
                       dict(execution=dict(group[1]['execution'], paid_digest=digest('other'))),
                       dict(execution=dict(group[1]['execution'], ending='conquest'))):
            wrong = deepcopy(group)
            wrong[1].update(change)
            for a, b in ((group, wrong), (wrong, group)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    audit.check_group(prod, probe, group, a, b)
        for change in (dict(execution=dict(probe['execution'], paid_variants=1)),
                       dict(comparison=dict(probe['comparison'], status='comparable'))):
            with self.assertRaises(ValueError):
                audit.check_group(prod, dict(probe, **change), group, group, group)
