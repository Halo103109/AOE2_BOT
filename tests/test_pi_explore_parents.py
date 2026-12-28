"""Pinned PPO dispatcher with real Linux spawn, synthetic tasks only."""
from contextlib import ExitStack
import multiprocessing
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from pi_parallel.runner import Budget, Limits
from pi_ppo import parents
from training.open_parallel import guard


def fixture_worker(parent, root, pool, job, options):
    def task(*args):
        if job == 'fail':
            raise SystemExit(7)
        barrier, times = options
        times[2*job] = time.monotonic_ns()
        barrier.wait(timeout=15)
        times[2*job+1] = time.monotonic_ns()

    with patch.object(parents, '_one', task):
        parents._worker(parent, root, pool, job, options)


class Dispatch(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.cpu = stack.enter_context(patch.object(guard, 'cpu_slots', return_value=2))
        stack.enter_context(patch.object(guard, 'memory', return_value=8*guard.GIB))
        stack.enter_context(patch('os.statvfs', return_value=SimpleNamespace(
            f_frsize=guard.GIB, f_bavail=20, f_files=0)))

    def test_serial_and_preflight(self):
        budget = Budget('.', Limits(workers=1))
        budget.room(start=True)
        parents._dispatch(None, None, [], {}, budget)
        self.assertEqual((budget.peak['active'], budget.peak['overlap']), (0, 0))
        with patch.object(parents, '_one') as one:
            parents._dispatch(None, None, [1, 2], {}, budget)
            self.assertEqual(one.call_count, 2)
        self.assertEqual(budget.peak['active'], 1)
        self.assertIsNone(budget.peak['overlap'])

    def test_overlapping_calls_and_downshift(self):
        ctx = multiprocessing.get_context('spawn')
        for slots in (1, 2):
            self.cpu.return_value = slots
            budget = Budget('.', Limits(workers=2))
            barrier, times = ctx.Barrier(slots), ctx.RawArray('q', 4)
            with patch.object(parents, '_worker', fixture_worker):
                parents._dispatch(None, None, [0, 1], (barrier, times), budget)
            self.assertEqual(budget.peak['active'], slots)
            self.assertEqual('low-cpu' in budget.degraded, slots == 1)
            # Only the fixture sees these worker clocks. The original PPO
            # scheduler cannot report them, including when calls really overlap.
            self.assertIsNone(budget.describe()['peak']['overlap'])
            self.assertEqual(max(times[0], times[2]) < min(times[1], times[3]), slots == 2)
            for i in (0, 2):
                budget.observe(times[i], times[i+1])
            self.assertEqual(budget.peak['overlap'], slots)

    def test_denial_or_bad_exit_never_fabricates_an_interval(self):
        budget = Budget('.', Limits(workers=2))
        self.cpu.return_value = 0
        pending = ['fail']
        with self.assertRaisesRegex(guard.Paused, 'low-cpu'):
            parents._dispatch(None, None, pending, {}, budget)
        self.assertEqual((budget.peak['active'], budget.peak['overlap']), (0, 0))
        self.assertEqual(pending, ['fail'])
        self.cpu.return_value = 2
        with patch.object(parents, '_worker', fixture_worker), self.assertRaisesRegex(ValueError, 'worker failed'):
            parents._dispatch(None, None, pending, None, budget)
        self.assertEqual(budget.peak['active'], 1)
        self.assertIsNone(budget.peak['overlap'])
        self.assertFalse(budget.intervals)
