from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.check_static import REVISION, unpack
from tools.package_relay import CAPTAINS, PROBES, REPORT, evidence, render, verify
from training.relay_eval import decision, PATH


class StaticReleaseTests(unittest.TestCase):
    def test_adapter_preserves_regular_dispatch_and_role_checks(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(REPORT.read_text())
        checks = json.loads(REPORT.with_name('parser-052.json').read_text())
        self.assertEqual(data['evidence'], evidence())
        for result, role, items in zip(checks, ('play', 'probes'), (CAPTAINS, PROBES), strict=True):
            archive = root/'candidates'/result['archive']
            self.assertEqual(result['revision'], REVISION)
            self.assertEqual(result['sha256'], sha256(archive.read_bytes()).hexdigest())
            self.assertEqual(result['sha256'], data[role]['archive_sha256'])
            self.assertFalse(result['suppressed'] or result['totals']['finding_count'])
            self.assertEqual(result['roots'], sorted(x.name for x in items))
            self.assertEqual(len(verify(archive, items, render)), len(items))
            for cap in items:
                self.assertNotIn('sn-number-defend-groups', render(cap))

    def test_external_checker_rejects_unpaired_files_and_aliases(self):
        for extra in ['../AB-X.per', 'AB-X.ai', 'AB-z.per', 'AB-x.per']:
            with TemporaryDirectory() as folder:
                dest = Path(folder)
                archive = dest/'test.zip'
                with ZipFile(archive, 'w') as z:
                    z.writestr('resources/_common/ai/AB-X.per', 'foo')
                    z.writestr('resources/_common/ai/'+extra, 'invalid')
                with self.assertRaises(ValueError):
                    unpack(archive, dest)

    def test_relay_statistics_and_tradeoffs(self):
        report = json.loads(PATH.read_text())
        result = decision(report['primary'], report['synchronized'])
        self.assertEqual(result['gates'], report['gates'])
        self.assertTrue(result['passed'])
        self.assertGreater(report['primary']['differences']['D_A']['died']['delta'], 0)
        self.assertGreater(report['stress']['diverted']['A'], report['stress']['diverted']['D'])
