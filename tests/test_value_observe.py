"""No model fitting. Exercise real public seat checks and the opt-in event boundary."""
from contextlib import redirect_stderr, redirect_stdout
import io
from itertools import count
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from continuity import learning, source
from tests import test_continuity as toy
from tests.test_rolling import settled
from training.loop import data
from training.loop.protocol import digest
from training.open_parallel import guard
from value_adapt import run
import value_observe as obs


@unittest.skipUnless(hasattr(sys, 'monitoring'), 'CPython 3.12+')
class ReadEvents(toy.ToyArchives):
    families = 8
    splits = ('train',)

    def setUp(self):
        self.enterContext(patch.object(toy, 'toy_game', settled))
        super().setUp()

    def test_same_prefix_index_and_rows_no_paths_or_labels(self):
        proof = digest(source.Prefix(self.new, 'target', 8).review())

        def scan():
            part = source.Prefix(self.new, 'target', 8)
            part.review(proof)
            ds = learning.support(part, 'value')
            key = digest([ds.index, [r['id'] for r in ds['rows']]])
            part.inputs.check()
            return key

        expected = scan()
        rows = []
        # Advance only the observer clock to exercise throttling without waiting.
        clock = count(0, 5)
        with patch.object(obs, 'time', NS(monotonic=lambda: next(clock))), obs.observe(rows.append):
            self.assertEqual(scan(), expected)
            # Enter the first loader with no existing arm. No Store I/O or fitting.
            x = NS(key='fixture', binding={'plans': {'warm': {}}})
            run._load(NS(root=self.root), x, 'warm', set())
            self.assertEqual(scan(), expected)
        events = [json.loads(line) for line in rows]
        self.assertEqual((events[-1]['phase'], events[-1]['parents'], events[-1]['loads']),
                         ('binding_verified', 32, 96))
        self.assertIn('progress', [v['event'] for v in events])
        self.assertEqual([v['phase'] for v in events if v['event'] == 'end'],
                         ['prefix', 'review', 'index', 'validate', 'support', 'vocabulary'])
        self.assertTrue(all(set(v) <= {'phase', 'event', 'call', 'parents', 'loads', 'elapsed_s', 'duration_s'}
                            for v in events))
        for secret in (proof, str(self.root), expected):
            self.assertNotIn(secret.encode(), b''.join(rows))


@unittest.skipUnless(hasattr(sys, 'monitoring'), 'CPython 3.12+')
class Isolation(unittest.TestCase):
    def test_broken_log_preserves_original_exception_and_releases_events(self):
        before = [sys.monitoring.get_tool(i) for i in (3, 4)]

        def fail(record):
            raise OSError('log unavailable')

        with self.assertRaisesRegex(ValueError, 'empty collection'), obs.observe(fail):
            data.compatible()
        self.assertEqual([sys.monitoring.get_tool(i) for i in (3, 4)], before)
        for i, name in zip((3, 4), before):
            if name is None:
                self.assertFalse(any(sys.monitoring.get_local_events(i, c) for c in obs._targets()))

    def test_occupied_tools_are_never_taken_over(self):
        with patch.object(sys.monitoring, 'get_tool', return_value='other'), \
                self.assertRaises(obs.Unavailable), obs.observe(io.BytesIO().write):
            self.fail('observer should have refused before any work')

    def test_no_cli_retry_guard_diagnostic_and_exit_status_survive(self):
        args = ['adapt', 'value', '--device', 'cpu', '--old', 'old', '--new', 'new',
                '--checkpoint', 'unused', digest('pre'), '--store', 'unused']
        for name in source.ROLES:
            args.extend(['--'+name, '8', digest(name)])

        with (patch.object(sys, 'platform', 'linux'), patch.dict(os.environ),
              patch.object(obs, '_writer', return_value=io.BytesIO().write),
              patch.object(run, 'private', side_effect=guard.Paused('low-disk')) as refused,
              patch.object(run, 'Study', side_effect=AssertionError('must not start')),
              redirect_stdout(io.BytesIO()) as out, redirect_stderr(io.StringIO()) as err):
            self.assertEqual(obs.main(args), 75)
            self.assertEqual(refused.call_count, 1)
        self.assertEqual(out.getvalue(), b'')
        self.assertEqual(json.loads(err.getvalue())['status'], 'PAUSED')
        self.assertIn('low-disk', err.getvalue())


@unittest.skipUnless(sys.platform == 'linux', 'Linux fd semantics')
class Destination(unittest.TestCase):
    def test_append_log_only(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'progress'
            with os.fdopen(os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
                with self.assertRaises(ValueError):
                    obs._writer(f.fileno())
            with p.open('ab') as f:
                obs._writer(f.fileno())(b'one\n')
            with p.open('ab') as f, self.assertRaises(ValueError):
                obs._writer(f.fileno())
            self.assertEqual(p.read_bytes(), b'one\n')
            with self.assertRaises(ValueError):
                obs._writer(1)
