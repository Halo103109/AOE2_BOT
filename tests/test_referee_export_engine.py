"""Real recordings on the pinned engine: record, export, replay, compare, refuse. For Dot, not the VPS.

    AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim python -B -m unittest -v tests.test_referee_export_engine
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ENGINE = os.environ.get('AOE2_SIM_EVIDENCE_ROOT')
VERSION = os.environ.get('AOE2_REFEREE_VERSION', 'v1')      # v2 needs AOE2_sim a4d23fc2


@unittest.skipUnless(ENGINE, 'needs the pinned public AOE2_sim checkout, runs real games')
class AcceptanceTest(unittest.TestCase):
    def test_real_games_pass_every_check(self):
        from training.referee_data import acceptance
        with TemporaryDirectory() as folder:
            report = acceptance.run(Path(ENGINE).resolve(), Path(folder).resolve()/'run', version=VERSION,
                                    long=os.environ.get('AOE2_REFEREE_LONG') == '1')
        for row in report['checks']:
            with self.subTest(row['check']):
                self.assertTrue(row['ok'], row.get('detail'))
        self.assertEqual(report['status'], 'PASSED')


if __name__ == '__main__':
    unittest.main()
