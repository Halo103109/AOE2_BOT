import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.generals import LOG6, LOG7
from tools.per_vm import Machine, Reader
from tools.probe_review import HEADER, extract, review, write_sheet
from tools.read_probe import URGENT
from tools.relay import render
from tools.roster import LOGGERS
from training.per_eval import setup


def fixture(current=True):
    tag, fields = ('ABP7', LOG7) if current else ('ABP6', LOG6)
    machine = Machine(Reader(render(LOGGERS[0], sentry=current)), 1)
    data = setup(1, 6, (3, 8))
    output = ['Private unrelated chat must not survive export.']
    for t in (0, 3, 15, 31):
        data['game-time',] = 1200+t
        data['town-under-attack',] = t in (3, 31)
        data['military-population',] = 12
        data['can-train', '38'] = True
        data['can-train', '93'] = True
        machine.scan(data)
        if t != 3:
            output.extend(f'[sim] {tag} {k}={machine.logs[k][0]}' for k, _ in fields)
    return output


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = fixture()
        cls.older = fixture(False)

    def test_real_script_packets_and_legacy_fields(self):
        info, events = extract(self.current)
        self.assertEqual(info['decisions'], 3)
        self.assertEqual(info['median_interval_s'], 15.5)
        self.assertEqual(info['longest_s'], 16)
        self.assertEqual(info['intervals_above_15'], 1)
        self.assertEqual(info['two_opponents'], dict(pulses=3, current=1, recalled=1, routed=2))
        self.assertIn('mission', {r['kind'] for r in events})
        self.assertIn('production', {r['kind'] for r in events})
        old, _ = extract(self.older)
        self.assertIsNone(old['two_opponents']['recalled'])
        self.assertEqual(old['two_opponents']['routed'], 1)
        self.assertEqual(info['run'], extract(['arbitrary text']+self.current[1:])[0]['run'])

    def test_sequence_and_integrity(self):
        urgent = [f'ABP7 {k}={v}' for k, v in zip(URGENT, (6, 1240, 1, 38, 3, 37, 50, 6))]
        info, events = extract(self.current+urgent)
        self.assertEqual(info['urgent'], 1)
        self.assertEqual(events[-1]['kind'], 'urgent')
        variants = [self.current[:-1], [], urgent, self.current+self.older, self.current+self.current,
                    self.current+['ABP8 start=2'], self.current+['ABP7 start=x'],
                    self.current+['ABP7 start=2 ABP7 time=1241'],
                    self.current+[s.replace('=6', '=5') for s in urgent],
                    [s.replace('=1215', '=1214') for s in self.current]]
        for invalid in variants:
            self.assertRaises(ValueError, extract, invalid)

    def test_actual_observations_only_and_no_overwrite(self):
        _, events = extract(self.current)
        with TemporaryDirectory() as folder:
            out = Path(folder)/'observed.csv'
            write_sheet(out, events)
            self.assertNotIn('Private', out.read_text(encoding='utf8'))
            self.assertRaises(FileExistsError, write_sheet, out, events)
            totals = review(out, events)
            for part in totals.values():
                self.assertEqual(part['unknown'], part['issued'])
                self.assertEqual(part['finished'], 0)
            rows = [dict(record) for record in events]
            def check():
                with out.open('w', encoding='utf8', newline='') as stream:
                    csvout = csv.DictWriter(stream, HEADER)
                    csvout.writeheader()
                    csvout.writerows(rows)
                return review(out, events)
            rows[0].update(outcome='finished', finished_s='1230')
            observed = check()[rows[0]['kind']]
            self.assertEqual(observed['accepted_seen'], 0)
            self.assertEqual(observed['finished'], 1)
            self.assertEqual(observed['median_issue_to_finish_s'], 30)
            rows[0].update(accepted_s='1201')
            self.assertEqual(check()[rows[0]['kind']]['accepted_seen'], 1)
            for bad in [dict(finished_s='1200'), dict(outcome='rejected'), dict(run='wrong'),
                        dict(outcome='unknown'), dict(outcome='interrupted', accepted_s='', finished_s='')]:
                saved = rows[0].copy()
                rows[0].update(**bad)
                self.assertRaises(ValueError, check)
                rows[0] = saved
            rows.reverse()
            self.assertRaises(ValueError, check)
