"""Linux recovery checks. Synthetic jobs only, no model, simulator, fit or large allocations."""
from contextlib import nullcontext
from functools import partial
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from land_ppo import collect, plan, resources
from pi_parallel import runner
from pi_parallel.store import _locked
from pi_ppo import parents
from training.loop import archive
from training.loop.protocol import digest
from training.open_parallel import guard

import land_ppo_fixture as fixture


def _write(root, i, job):
    key = archive.write(root/f'{i}.json.gz', dict(pid=os.getpid(), job=job))
    return dict(job=digest(job), receipt=key, recovery=False)


class Qualification(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.p = plan.protocol(device='cpu', workers=2)
        self.actors = fixture.actors(self.p)
        self.jobs = plan.schedules(self.p, 1)[0]['train']
        self.opts = dict(fixture.PUBLIC, period=15, stream=1, tasks=['ppo'], gamma=1, lam=.95)
        self.budget = runner.Budget(self.root, runner.Limits(workers=2))
        self.limits = self.budget.limits
        self.rss = 2*guard.GIB
        self.ns = 180*60*10**9

    def test_strict_boundary_and_malformed_reports(self):
        raw = dict(job=digest(1), receipt=digest(2), recovery=False, start=10, end=10+self.ns, rss=self.rss)
        args = dict(job=raw['job'], receipt=raw['receipt'], limits=self.limits, observed_ns=raw['end']+1)
        self.assertEqual(resources.qualify(raw, **args)['report'], digest(raw))
        for change in (dict(start=True), dict(end=10), dict(start=-1), dict(end=raw['end']+2),
                       dict(rss=0), dict(rss=1.), dict(rss=True), dict(rss=float('nan')), dict(recovery=0),
                       dict(status='ok'), dict(job=digest(0)), dict(receipt=digest(0))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                resources.qualify(dict(raw, **change), **args)
        for change in (dict(rss=self.rss+1), dict(end=raw['end']+1)):
            with self.subTest(change=change), self.assertRaises(guard.Paused):
                resources.qualify(dict(raw, **change), **args)
        for change in (dict(worker_gib=2.001), dict(job_minutes=181)):
            with self.assertRaises(ValueError):
                resources.qualify(raw, **dict(args, limits=runner.Limits(**change)))

    def _four(self):
        archive.write(self.root/'schedule.json.gz', collect._schedule(self.actors, self.jobs, self.opts))
        self.job = self.jobs[0]
        self.folder = parents._folder(self.root, self.actors, self.job, self.opts)
        _, receipt = fixture.publish(self.root, self.actors, self.job, self.opts)
        self.before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        self.assertEqual(set(self.before), set(collect.PARTS))
        self.queue = collect.Dispatch(self.root, self.actors, self.jobs, self.opts, self.budget, set())
        self.attempt = self.queue.attempt
        self.marker = self.root/'qualified/1.json.gz'
        self.reply = dict(job=digest(self.job), receipt=digest(receipt), recovery=False,
                          start=100, end=200, rss=300)
        self.pid = 501
        run = dict(binding=digest(self.queue.store.binding), todo=list(range(1, 13)), limits=vars(self.limits))
        archive.write(self.attempt/'run.json.gz', run)
        start = resources._dispatch(self.attempt, run, self.queue.binding, 1, self.job, self.pid, 50)
        self.dispatch = archive.write(self.attempt/'1.start.json.gz', start)

    def _reap(self, *, peak=100, observed=300, **edits):
        # Synthetic pipe and clock at the exact point after a child has written its four files.
        # The real parent checks the receipt, records the measurements and decides whether to publish.
        self.queue.active[1] = NS(pid=self.pid, exitcode=0, join=lambda: None,
                                  dispatch=self.dispatch, peak_rss=peak)
        self.queue.pipes[1] = nullcontext(NS(recv=lambda: (self.pid, dict(self.reply, **edits))))
        with patch.object(guard, 'usage', return_value=(0, 0, 0)), \
                patch.object(resources.time, 'monotonic_ns', return_value=observed):
            self.queue._reap(1)

    def _blocked(self):
        with patch.object(collect.Dispatch, 'run', side_effect=AssertionError('job was redispatched')), \
                patch.object(archive, 'write', side_effect=AssertionError('archive was changed')):
            for create in (False, True):
                with self.assertRaises((ValueError, OSError)):
                    collect.prepare(self.root, self.actors, self.jobs, self.opts, self.budget, create=create)
        self.assertEqual(self.before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_over_limit_after_four_parts_is_never_recovered(self):
        for changes, reason in [(dict(rss=self.rss+1), 'worker-rss'), (dict(peak=self.rss+1), 'worker-rss'),
                                (dict(end=self.ns+101, observed=self.ns+102), 'job-timeout'),
                                (dict(observed=self.ns+51), 'job-timeout')]:
            with self.subTest(changes=changes):
                self.root = Path(self.enterContext(TemporaryDirectory()))
                self._four()
                with self.assertRaisesRegex(guard.Paused, reason):
                    self._reap(**changes)
                self.assertTrue((self.attempt/'1.end.json.gz').is_file())
                self.assertFalse(self.marker.exists())
                self._blocked()

    def test_missing_dispatch_report_or_final_qualification_is_not_done(self):
        self._four()
        self._blocked()
        self._reap()
        for item in (self.marker, self.attempt/'1.end.json.gz', self.attempt/'1.start.json.gz',
                     self.attempt/'run.json.gz'):
            with self.subTest(item=item.name):
                backup = self.root/'held'
                item.rename(backup)
                self._blocked()
                backup.rename(item)

    def test_resealed_foreign_marker_or_worker_result_is_not_done(self):
        self._four()
        self._reap()
        end = self.attempt/'1.end.json.gz'
        for path, changes in [
                (self.marker, dict(job=digest(self.jobs[1]))), (self.marker, dict(position=2)),
                (self.marker, dict(receipt=digest('other'))), (self.marker, dict(manifest=digest('other'))),
                (self.marker, dict(limits=vars(runner.Limits(job_minutes=181)))),
                (self.marker, dict(rss=299)), (self.marker, dict(pid=self.pid+1)),
                (end, dict(pid=self.pid+1)), (end, dict(report=dict(self.reply, job=digest(self.jobs[1])))),
                (end, dict(report=dict(self.reply, receipt=digest('fake')))),
                (end, dict(report=dict(self.reply, rss=self.rss+1)))]:
            with self.subTest(changes=changes):
                backup = self.root/'held'
                path.rename(backup)
                archive.write(path, dict(archive.read(backup), **changes))
                self._blocked()
                path.unlink()
                backup.rename(path)

    def test_changed_material_and_old_writer_are_blocked(self):
        self._four()
        lease = self.root/'workers/1'
        lease.mkdir(parents=True)
        with _locked(lease, 'busy'), self.assertRaisesRegex(guard.Paused, 'worker-still-running'):
            resources.verified(self.root, self.jobs, self.limits, binding=self.queue.binding, verify=self.queue.verify)
        self._reap()
        for name in collect.PARTS:
            with self.subTest(name=name):
                path = self.folder/name
                backup = self.root/'held'
                path.rename(backup)
                archive.write(path, dict(archive.read(backup), extra=True))
                with self.assertRaises(ValueError):
                    resources.verified(self.root, self.jobs, self.limits, binding=self.queue.binding,
                                       verify=self.queue.verify)
                path.unlink()
                backup.rename(path)

    def test_callback_stops_new_work_drains_sibling_and_resumes_without_republication(self):
        jobs = [dict(number=i) for i in (1, 2, 3)]
        binding = digest(['manifest', jobs])
        calls = []

        def verify(i, job):
            doc = archive.read(self.root/f'{i}.json.gz')
            self.assertEqual(doc['job'], job)
            return digest(doc)

        def publish(i, job, qualification):
            self.assertEqual(archive.read(self.root/'qualified'/f'{i}.json.gz'), qualification)
            self.assertEqual(archive.read(self.root/f'{i}.json.gz')['pid'], qualification['pid'])
            self.assertNotEqual(os.getpid(), qualification['pid'])
            self.assertEqual(qualification['manifest'], binding)
            self.assertGreater(qualification['rss'], 0)
            self.assertLessEqual(qualification['launch_ns'], qualification['start'])
            calls.append(i)
            if len(calls) == 1:
                raise runner.ParentFailed('stop issuing')

        def queue(done):
            return resources.ResourceDispatch(self.root, jobs, self.budget, done, binding=binding,
                                              worker=partial(_write, self.root), verify=verify, publish=publish)

        def checked():
            return resources.verified(self.root, jobs, self.limits, binding=binding, verify=verify)

        # No disk-reserve dependency in public unit tests. The opt-in native smoke uses the real budget.
        self.enterContext(patch.object(self.budget, 'room', return_value=True))
        self.enterContext(patch.object(runner, 'POLL', .01))
        with self.assertRaisesRegex(runner.ParentFailed, 'stop issuing'):
            queue(set()).run()
        self.assertEqual(set(calls), {1, 2})
        self.assertFalse((self.root/'3.json.gz').exists())
        old = checked()
        self.assertEqual(set(old), {1, 2})
        with self.assertRaisesRegex(ValueError, 'unverified completed'):
            queue({1, 2, 3}).run()
        with self.assertRaises(ValueError):
            resources.verified(self.root, jobs, self.limits, binding=digest('other manifest'), verify=verify)
        queue(set(old)).run()
        fresh = checked()
        self.assertEqual({i: fresh[i] for i in old}, old)
        self.assertEqual(sorted(calls), [1, 2, 3])
        with patch.object(archive, 'write', side_effect=AssertionError('republication')):
            queue(set(fresh)).run()
            self.assertEqual(fresh, checked())


if __name__ == '__main__':
    unittest.main()
