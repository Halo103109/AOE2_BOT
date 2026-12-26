"""Offline counterexamples for the four-parent audit. These records are never bench evidence."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.loop_cases import executed
from training.loop import branches, comparison, study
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
    rows = [dict(event='start', kind=kind, upto=4, limits=limits, branch_parallel=True)]

    def emit(event, p, **fields):
        job = KEYS[p-1]
        rows.append(dict(event=event, position=p, kind=kind, attempt=f'{kind}-{p:04d}-{job[:16]}-1') | fields)

    def parent(p):
        emit('started', p, job=KEYS[p-1], branch_parallel=True)
        emit('parent_started', p, kind=kind+'_parent', pid=100+p, job=KEYS[p-1], parent_run='run-1')

    def release(p):
        emit('parent_staged', p, kind=kind+'_parent', parent_run='run-1', exit=0, processor_seconds=4, status='ok')

    def child(p, i, j, start):
        fields = dict(kind=kind+'_branch', probe_idx=i, choice_idx=j, action=PROBES[p, i]['choices'][j],
                      branch_run='run-1')
        if start:
            emit('branch_started', p, **fields, pid=200+len(rows), job=KEYS[p-1])
        else:
            emit('branch_staged', p, **fields, exit=0, processor_seconds=1)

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
        emit('staged', p)
        emit('published', p)
    stats = dict(kind=kind, jobs_started=4, jobs_completed=4, branch_jobs_started=24, branch_jobs_completed=24,
                 parent_jobs_reused=0, branch_jobs_reused=0, branch_jobs_lost=0, branch_lost=[], stopped=None,
                 published=list(audit.POSITIONS), waiting=[], lost=[], outside=[], degraded=False,
                 observed_workers=4, observed_parent_workers=4 if kind == source.GAME else 1, observed_branch_workers=3,
                 peak=dict(threads=1), phases=dict(branch_overlap=1))
    rows.append(dict(event='end', **stats))
    return [dict(r, run='collection-99') for r in rows], stats


class EventTests(unittest.TestCase):
    def test_replay_does_not_require_four_simultaneous_parents(self):
        for kind, peak in ((source.GAME, 4), (source.FORKS, 1)):
            rows, stats = records(kind)
            out, _ = audit.stage(rows, kind, KEYS, PROBES, stats)
            self.assertEqual((out['parents'], out['branches'], out['peak'], out['active_at_exit']), (4, 24, 4, 0))
            self.assertEqual((out['parent_peak'], out['branch_peak']), (peak, 3))

    def test_reject_bad_histories_despite_success_totals(self):
        for event, change in (
                ('parent_started', dict(pid=104)), ('parent_started', dict(job=KEYS[2])),
                ('probe_ready', dict(tick=61)), ('parent_staged', dict(exit=-9)),
                ('branch_started', dict(choice_idx=False)), ('parent_staged', dict(exit=False)),
                ('branch_started', dict(choice_idx=1)), ('branch_staged', dict(event='branch_lost')),
                ('branch_staged', dict(exit=75)), ('published', dict(run='other')),
                ('staged', dict(event='published')), ('end', dict(observed_workers=2))):
            rows, stats = records(source.GAME)
            next(r for r in rows if r['event'] == event).update(change)
            with self.subTest(event=event, change=change), self.assertRaises(ValueError):
                audit.stage(rows, source.GAME, KEYS, PROBES, stats)

    def test_refuse_a_run_with_relaxed_limits(self):
        for field in ('cpus', 'worker', 'reserve', 'disk'):
            rows, stats = records(source.FORKS)
            rows[0]['limits'][field] = 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'resource limits'):
                audit.stage(rows, source.FORKS, KEYS, PROBES, stats)

    def test_reject_fifth_concurrent_worker_missing_exit_and_duplicate_publication(self):
        for event in ('parent_staged', 'branch_staged', 'published'):
            rows, stats = records(source.GAME)
            index = next(i for i, r in enumerate(rows) if r['event'] == event)
            if event == 'parent_staged':
                rows[index], rows[index+1] = rows[index+1], rows[index]
            elif event == 'branch_staged':
                rows.pop(index)
            else:
                rows.insert(index, rows[index])
            with self.subTest(event=event), self.assertRaises(ValueError):
                audit.stage(rows, source.GAME, KEYS, PROBES, stats)

    def test_disk_event_and_live_process_evidence_are_all_required(self):
        rows, stats = records(source.GAME)
        events, parents = audit.stage(rows, source.GAME, KEYS, PROBES, stats)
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
