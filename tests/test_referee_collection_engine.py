"""A small public study on the pinned engine: record, stop, continue, collect, compare. For Dot, not the VPS.

    AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim python -B -m unittest -v tests.test_referee_collection_engine
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ENGINE = os.environ.get('AOE2_SIM_EVIDENCE_ROOT')
VERSION = os.environ.get('AOE2_REFEREE_VERSION', 'v1')      # v3 needs AOE2_sim a4d23fc2


@unittest.skipUnless(ENGINE, 'needs the pinned public AOE2_sim checkout, runs real games')
class PilotTest(unittest.TestCase):
    def test_a_real_study_is_collected_in_parts(self):
        from training.referee_data import pilot
        with TemporaryDirectory() as folder:
            report = pilot.run(Path(ENGINE).resolve(), Path(folder).resolve()/'run', version=VERSION)
        for row in report['checks']:
            with self.subTest(row['check']):
                self.assertTrue(row['ok'], row.get('detail'))
        self.assertEqual(report['status'], 'PASSED')


if __name__ == '__main__':
    unittest.main()
