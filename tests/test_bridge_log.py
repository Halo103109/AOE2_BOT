import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.bridge_log import ACTIONS, TOPICS, main, pack, parse_line, summarize, unpack


def clean_log(owners=(1, 2)):
    """Synthetic log: each owner passes all five self-checks, then one shadow suggestion."""
    lines = []
    for owner in owners:
        seq = 0
        for topic in range(1, 6):
            seq += 1
            lines.append(f'[0:{seq:02d}] Player {owner}: AB63 {pack(seq, owner, topic, -1, 1)}')
        seq += 1
        lines.append(f'AB63 {pack(seq, owner, 3, 7, 7)}\n')
    return lines


class PackTests(unittest.TestCase):
    def test_round_trip_every_topic_action_and_status(self):
        for topic, count in enumerate(ACTIONS, 1):
            for action in range(-1, count):
                for status in range(1, 10):
                    for seq, owner in ((1, 1), (21000, 99), (137, 9)):
                        value = pack(seq, owner, topic, action, status)
                        self.assertEqual(unpack(value), {'seq': seq, 'owner': owner, 'topic': topic,
                                                         'action': action, 'status': status})
        self.assertEqual(pack(12, 3, 4, 8, 9), 1203499)
        self.assertLess(pack(21000, 99, 5, 7, 9), 2**31)

    def test_out_of_range_fields_rejected(self):
        bad = [(0, 1, 1, 0, 1), (21001, 1, 1, 0, 1), (1, 0, 1, 0, 1), (1, 100, 1, 0, 1), (1, 1, 0, 0, 1),
               (1, 1, 6, 0, 1), (1, 1, 1, -2, 1), (1, 1, 1, 3, 1), (1, 1, 4, 9, 1), (1, 1, 3, 8, 1),
               (1, 1, 1, 0, 0), (1, 1, 1, 0, 10), (True, 1, 1, 0, 1), (1.0, 1, 1, 0, 1)]
        for args in bad:
            with self.assertRaises(ValueError, msg=args):
                pack(*args)
        for value in (0, -100011, 99999, 100000, 100011, 101001, 101601, 101041, 103391, 2100100011,
                      True, '100111', 100111.0):
            with self.assertRaises(ValueError, msg=value):
                unpack(value)


class ParseTests(unittest.TestCase):
    def test_prefix_ignored_and_strict_body(self):
        value = pack(5, 7, 2, 0, 6)
        for line in (f'AB63 {value}', f'12:03:44 p7 AB63 {value}\r\n', f'[AB] AB63 {value}  \n'):
            self.assertEqual(parse_line(line)['owner'], 7)
        self.assertIsNone(parse_line('unrelated 123 line'))
        forged = ['AB63', 'AB63 ', 'AB63  ', f'AB63  {value}', f'AB63 {value} 1', f'AB63 {value}x',
                  f'AB63 +{value}', f'AB63 -{value}', f'AB63 0{value}', f'AB63 {value}.0', f'AB63 1_{value}',
                  f'AB63 {value}\n9', f'AB63\t{value}', f'xAB63 {value}', f'9AB63 {value}', f'AB630 {value}',
                  f'AB63 {value} AB63 {value}', 'AB63 ١٠٠١١١', 'AB63 %d',
                  'AB63 99999999999']
        for line in forged:
            with self.assertRaises(ValueError, msg=line):
                parse_line(line)


class SummaryTests(unittest.TestCase):
    def test_clean_log_passes_with_any_owner_count(self):
        owners = tuple(range(1, 13))  # more than eight players is fine
        report = summarize(clean_log(owners))
        self.assertTrue(report['passed'])
        self.assertEqual(report['records'], 6*len(owners))
        self.assertEqual((report['malformed'], report['duplicates'], report['out_of_order'], report['gaps']),
                         (0, 0, 0, 0))
        cavalry = report['owners'][12]['topics']['cavalry']
        self.assertEqual(cavalry['actions'], {-1: 1, 7: 1})
        self.assertEqual(cavalry['statuses'], {'self_check_pass': 1, 'shadow_advice': 1})
        self.assertEqual(cavalry['self_check'], 'pass')
        self.assertNotIn('Player', json.dumps(report))

    def test_missing_self_check_is_not_pass(self):
        self.assertFalse(summarize([])['passed'])
        self.assertFalse(summarize(['no diagnostics here'])['passed'])
        lines = [f'AB63 {pack(1, 4, 1, -1, 1)}', f'AB63 {pack(2, 4, 2, 0, 7)}']
        report = summarize(lines)
        self.assertFalse(report['passed'])
        topics = report['owners'][4]['topics']
        self.assertEqual([topics[name]['self_check'] for name in TOPICS],
                         ['pass', 'missing', 'missing', 'missing', 'missing'])
        failed = summarize(clean_log((1,)) + [f'AB63 {pack(7, 1, 5, -1, 2)}'])
        self.assertEqual(failed['owners'][1]['topics']['naval']['self_check'], 'fail')
        self.assertFalse(failed['passed'])

    def test_duplicates_disorder_gaps_and_malformed(self):
        lines = clean_log((1, 2))
        lines += [lines[0], f'AB63 {pack(1, 1, 4, 2, 9)}',  # same seq: duplicate, not counted twice
                  f'AB63 {pack(10, 1, 4, 2, 9)}', f'AB63 {pack(8, 1, 4, 1, 8)}',  # seq 7, 9 missing; 8 late
                  'AB63 12x', 'AB63 ', f'AB63 {pack(11, 1, 1, 0, 1)} 5', 'AB63 100011']
        report = summarize(lines)
        self.assertFalse(report['passed'])
        self.assertEqual(report['malformed'], 4)
        self.assertEqual(report['malformed_lines'], [17, 18, 19, 20])
        owner = report['owners'][1]
        self.assertEqual((owner['duplicates'], owner['out_of_order'], owner['gaps'], owner['last_seq']),
                         (2, 1, 2, 10))
        self.assertEqual(owner['records'], 8)
        self.assertEqual(owner['topics']['siege']['statuses'],
                         {'self_check_pass': 1, 'hard_blocked': 1, 'sent_unconfirmed': 1})
        self.assertEqual(report['owners'][2]['gaps'], 0)
        self.assertEqual((report['duplicates'], report['out_of_order'], report['gaps']), (2, 1, 2))
        late_start = summarize([f'AB63 {pack(3, 5, 1, -1, 1)}'])
        self.assertEqual(late_start['gaps'], 2)

    def test_cli_reads_one_log_and_prints_json(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'game.log'
            path.write_text(''.join(line.rstrip('\n')+'\n' for line in clean_log((3,))), encoding='utf-8')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main([str(path)])
        report = json.loads(out.getvalue())
        self.assertTrue(report['passed'])
        self.assertEqual(report['owners']['3']['topics']['E04']['statuses'], {'self_check_pass': 1})


if __name__ == '__main__':
    unittest.main()
