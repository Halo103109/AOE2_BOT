from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.generals import LOG7
from tools.package_roster import SHELF, bundles
from tools.package_sentry import NAME, PACKING, SOURCE, assemble, generate, validate
from tools.per_vm import Machine, Reader
from tools.read_probe import URGENT, read_records
from tools.roster import LOGGERS
from training.per_eval import setup
from training.roster_check import integrity
from training.sentry_check import REPORT, roster_change, timing


class SentryPackage(unittest.TestCase):
    def test_regular_and_missed_alarm_are_distinct(self):
        reader = Reader(generate(LOGGERS[0]))
        self.assertEqual(roster_change(reader), 7)
        checks = timing(reader, True)
        self.assertEqual(checks['cases'], 150)
        self.assertEqual(checks['recalled'], 140)
        self.assertGreater(checks['changed_orders'], 0)

    def test_recall_is_for_production_only(self):
        vm = Machine(Reader(generate(LOGGERS[0])), 1)
        board = setup(1, 8, (1, 2))
        board['game-time',] = 1200
        vm.scan(board)
        board['town-under-attack',] = True
        board['game-time',] = 1203
        vm.scan(board)
        self.assertFalse(vm.logs)
        board['game-time',] = 1215
        board['town-under-attack',] = False
        board['military-population',] = 16
        vm.scan(board)
        packet = [f'ABP7 {k}={vm.logs[k][0]}' for k, _ in LOG7]
        record, = read_records(packet)
        self.assertEqual((record['alarm'], record['recalled'], record['mode'], record['mission']), (0, 1, 2, 3))
        for field, value in (('alarm', 1), ('recalled', 0), ('mutual', 1), ('mode', 0), ('recalled', 2)):
            wrong = [f'ABP7 {key}={value if key == field else v}' for key, v in record.items()]
            with self.assertRaises(ValueError):
                list(read_records(wrong))
        urgent = [f'ABP7 {key}={v}' for key, v in zip(URGENT, (8, 1223, 4, 38, 3, 16, 38, 8))]
        self.assertEqual(list(read_records(packet+urgent, urgent=True))[0]['uto'], 4)
        with self.assertRaises(ValueError):
            list(read_records(packet+[s.replace('ABP7', 'ABP6') for s in urgent]))

    def test_do_not_pack_partial_or_unapproved_experiments(self):
        for mutation in ('pilot', 'failed', 'sample', 'control'):
            data = json.loads(SOURCE.read_text())
            if mutation == 'pilot':
                data['pilot'] = True
            elif mutation == 'sample':
                data['defense']['short']['starts'] = 512
            elif mutation == 'control':
                data['ffa']['noise_only']['results']['random']['delta']['latch']['points_pp']['ci95_pp'][0] = -3
            else:
                data['decision']['passed'] = False
            self.assertRaises(ValueError, validate, data)

    def test_independently_audited_archives_rebuild(self):
        result = json.loads(REPORT.read_text())
        self.assertTrue(result['passed'])
        self.assertEqual(result['both_versions_scans'], 65100)
        release = bundles(SHELF, NAME)
        self.assertEqual(integrity(PACKING, 'parser-056.json', release), result['archives'])
        with TemporaryDirectory() as directory:
            report = assemble(Path(directory))
            self.assertEqual(report, json.loads(PACKING.read_text()))
            for temp, published, digest in zip(bundles(directory, NAME), release, result['archives']):
                self.assertEqual(temp.read_bytes(), published.read_bytes())
                self.assertEqual(sha256(published.read_bytes()).hexdigest(), digest)
