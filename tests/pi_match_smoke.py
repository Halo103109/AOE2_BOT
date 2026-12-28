"""Opt-in public simulator integration. Run directly with --engine and --profile."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pi_match import contract
from pi_match.runtime import Diagnostic
from training.loop import archive, proof
from training.loop.protocol import digest


class SmokeRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = contract.registration(smoke=True, fixtures=True)
        cls.runtime = Diagnostic(cls.plan, ENGINE, PROFILE)

    def setUp(self):
        temp = TemporaryDirectory(prefix='pi-recovery-')
        self.addCleanup(temp.cleanup)
        self.root = self.runtime.prepare(Path(temp.name), create=True)

    def test_preview_and_matched_controller_options(self):
        facts = self.runtime.preview()
        self.assertEqual((facts['ticks'], facts['previews'], facts['initial_views']), (0, 12, 4))
        self.assertEqual(facts['preview_seed'], contract.SMOKE_SEED)
        self.assertEqual(facts['actors'], 'untrained-fixtures')
        self.assertNotEqual(self.runtime.models, contract.MODELS)
        for k in contract.FLAGS:
            self.assertIs(facts[k], False)

    def test_interrupt_resume_cache_and_read_only_replay(self):
        with patch.object(proof, 'prove', side_effect=ValueError('simulated interruption')):
            with self.assertRaisesRegex(ValueError, 'interruption'):
                self.runtime.one(self.root, 1)
        _, folder, receipt = self.runtime._position(self.root, 1)
        self.assertTrue((folder/'evidence.json.gz').is_file())
        self.assertFalse(receipt.exists())
        with patch.object(archive, 'play', side_effect=AssertionError('duplicated a game')):
            result = self.runtime.one(self.root, 1)
            self.assertFalse(result['played_now'])
            self.assertTrue(result['replayed_now'])
            self.assertIs(result['replay']['branches'], False)
            self.assertEqual(result['replay']['forks'], 0)
            before = {f: f.stat().st_mtime_ns for f in self.root.rglob('*') if f.is_file()}
            with patch.object(proof, 'prove', side_effect=AssertionError('duplicated a replay')):
                cached = self.runtime.one(self.root, 1)
                self.assertFalse(cached['played_now'] or cached['replayed_now'])
                self.assertEqual(cached['receipt'], result['receipt'])
            fresh = self.runtime.one(self.root, 1, replay_only=True)
            self.assertEqual(fresh['receipt'], result['receipt'])
            self.assertTrue(fresh['replayed_now'])
            self.assertEqual(before, {f: f.stat().st_mtime_ns for f in self.root.rglob('*') if f.is_file()})
            with self.assertRaisesRegex(ValueError, 'missing parent proofs'):
                self.runtime.report(self.root)
            (folder/'summary.json.gz').unlink()
            with self.assertRaises(FileNotFoundError):
                self.runtime.one(self.root, 1)

    def test_other_receipt_and_resealed_summary_are_refused(self):
        result = self.runtime.one(self.root, 2)
        self.assertTrue(result['played_now'] and result['replayed_now'])
        _, folder, receipt = self.runtime._position(self.root, 2)
        record = archive.read(receipt)
        receipt.unlink()
        archive.write(receipt, dict(record, binding=digest('different controller')))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.runtime.one(self.root, 2)
        path = folder/'summary.json.gz'
        summary = archive.read(path)
        path.unlink()
        archive.write(path, dict(summary, artifact='../other'))
        with self.assertRaisesRegex(ValueError, 'another job'):
            self.runtime.one(self.root, 2)

    def test_no_new_receipt_for_a_divergent_replay(self):
        with patch.object(proof, 'prove', return_value={'frames': 0}):
            with self.assertRaisesRegex(ValueError, 'parent proof'):
                self.runtime.one(self.root, 3)
        self.assertFalse((self.root/'proofs/3.json.gz').exists())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True, type=Path)
    parser.add_argument('--profile', required=True, type=Path)
    opts = parser.parse_args()
    ENGINE, PROFILE = opts.engine, opts.profile
    unittest.main(argv=[sys.argv[0]], verbosity=2)
