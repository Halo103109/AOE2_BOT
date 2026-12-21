import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import bridge_actions, bridge_mux, bridge_probe
from tools.bridge_log import ACTIONS, SELF_CHECKS, TOPICS, main, pack, parse_line, summarize, unpack


def word(seq, owner, topic, action, status, prefix=''):
    return f'{prefix}AB63 {pack(seq, owner, topic, action, status)}'


def observation(seq, owner, action=None, status=7):
    """A valid formal observation on the topic pulse.xs rotates to at this seq."""
    topic = (seq-32) % 5 + 1
    return word(seq, owner, topic, -1 if status in (3, 4, 5) else action or 0, status)


def clean_log(owners=(1, 2), extra=5):
    """Synthetic log: each owner passes all 31 self-checks, then `extra` formal observations."""
    lines = []
    for owner in owners:
        lines += [word(seq, owner, topic, action, 1, f'[0:{seq:02d}] Player {owner}: ')
                  for seq, (topic, action) in enumerate(SELF_CHECKS, 1)]
        statuses = (7, 3, 6, 9, 4, 5, 7)
        lines += [observation(32+i, owner, ACTIONS[i % 5]-1, statuses[i % 7]) + '\n' for i in range(extra)]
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


class PlanTests(unittest.TestCase):
    def test_self_check_plan_matches_probe_order_and_action_menus(self):
        self.assertEqual(TOPICS, tuple(bridge_mux.TOPICS))
        self.assertEqual(ACTIONS, tuple(len(bridge_actions.ACTIONS[t]) for t in TOPICS))
        groups = {t: [{'action': i} for i in range(n)] for t, n in zip(TOPICS, ACTIONS)}
        probe = [(TOPICS.index(c['topic'])+1, c['action']) for c in bridge_probe._ordered(groups)]
        self.assertEqual(SELF_CHECKS, tuple(probe))
        self.assertEqual(len(SELF_CHECKS), 31)
        self.assertEqual(SELF_CHECKS[:6], ((1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (1, 1)))
        self.assertEqual(SELF_CHECKS[15:], ((3, 3), (4, 3), (5, 3), (3, 4), (4, 4), (5, 4), (3, 5), (4, 5),
                                            (5, 5), (3, 6), (4, 6), (5, 6), (3, 7), (4, 7), (5, 7), (4, 8)))


class SummaryTests(unittest.TestCase):
    def assertRejected(self, lines, owner=1, **expect):
        report = summarize(lines)
        self.assertFalse(report['passed'], lines[-3:])
        seat = report['owners'][owner]
        self.assertFalse(seat['passed'])
        for key, value in expect.items():
            self.assertEqual(seat[key], value, key)
        return report

    def test_clean_log_passes_with_any_owner_count(self):
        owners = tuple(range(1, 13))  # more than eight players is fine
        report = summarize(clean_log(owners, extra=12))
        self.assertTrue(report['passed'])
        self.assertTrue(report['self_check_passed'])
        self.assertTrue(report['observed'])
        self.assertEqual(report['records'], 43*len(owners))
        self.assertEqual((report['self_checks'], report['observations']), (31*12, 12*12))
        self.assertEqual((report['malformed'], report['duplicates'], report['out_of_order'], report['gaps'],
                          report['errors']), (0, 0, 0, 0, 0))
        seat = report['owners'][12]
        self.assertEqual((seat['self_check'], seat['errors'], seat['last_seq']), ('pass', {}, 43))
        cavalry = seat['topics']['cavalry']  # seqs 34, 39: handed back, shadow advice
        self.assertEqual(cavalry['actions'], {7: 2})  # self-check actions are not counted
        self.assertEqual(cavalry['statuses'], {'handed_back': 1, 'shadow_advice': 1})
        self.assertEqual(seat['topics']['E04']['actions'], {-1: 2, 2: 1})
        self.assertEqual((cavalry['self_check'], cavalry['covered']), ('pass', True))
        self.assertEqual(seat['covered'], ['E03', 'E04', 'cavalry', 'siege', 'naval'])
        self.assertNotIn('Player', json.dumps(report))

    def test_self_check_pass_is_separate_from_real_coverage(self):
        report = summarize(clean_log((1,), extra=0))
        self.assertTrue(report['passed'] and report['self_check_passed'])
        self.assertFalse(report['observed'])
        self.assertEqual(report['owners'][1]['covered'], [])
        misses = [observation(32+i, 1, status=3+i % 3) for i in range(5)]
        only_misses = summarize(clean_log((1,), extra=0) + misses)
        self.assertTrue(only_misses['passed'] and only_misses['observed'])
        self.assertEqual(only_misses['owners'][1]['covered'], [])  # no-result statuses are not coverage
        self.assertEqual(only_misses['owners'][1]['topics']['E03']['statuses'], {'no_subject': 1})

    def test_missing_or_truncated_self_check_is_not_pass(self):
        self.assertFalse(summarize([])['passed'])
        self.assertFalse(summarize(['no diagnostics here'])['passed'])
        clean = clean_log((4,), extra=0)
        report = self.assertRejected(clean[:30], owner=4, self_check='incomplete', self_checks=30, gaps=0)
        self.assertEqual(report['owners'][4]['topics']['siege']['self_check'], 'incomplete')
        self.assertEqual(report['owners'][4]['topics']['E03']['self_check'], 'pass')
        self.assertFalse(report['self_check_passed'])
        # Old behaviour: one status-1 word per topic was enough. Now it is not.
        five = [word(seq, 4, seq, -1, 1) for seq in range(1, 6)]
        self.assertRejected(five, owner=4, self_check='fail', errors={'self_check_mismatch': 5})
        # A missing self-check (gap) or observations without self-checks cannot pass either.
        self.assertRejected(clean[:10] + clean[11:], owner=4, gaps=1, self_check='incomplete')
        self.assertRejected([observation(32, 4)], owner=4, self_check='missing', gaps=31)

    def test_self_check_failure_is_explicit(self):
        clean = clean_log((1,), extra=0)
        failed = clean[:6] + [word(7, 1, 2, -1, 2)]  # XS mismatch path: status 2, no result
        report = self.assertRejected(failed, self_check='fail', errors={'self_check_fail': 1})
        self.assertEqual(report['owners'][1]['topics']['E04']['self_check'], 'fail')
        self.assertEqual(report['owners'][1]['topics']['E03']['self_check'], 'incomplete')
        after = failed + [word(8, 1, 3, 1, 1)]  # nothing valid may follow a fault
        self.assertRejected(after, errors={'self_check_fail': 1, 'after_fault': 1})
        for seq, topic, action, status in ((5, 5, 1, 1), (5, 4, 0, 1), (5, 5, 0, 7), (5, 5, -1, 1), (31, 4, 7, 1)):
            lines = clean[:seq-1] + [word(seq, 1, topic, action, status)] + clean[seq:]
            self.assertRejected(lines, self_check='fail', errors={'self_check_mismatch': 1})

    def test_observation_sequence_rules(self):
        base = clean_log((1,), extra=2)  # seq 32 is E03, 33 is E04, 34 is cavalry
        good = [(3, -1, 3), (3, -1, 4), (3, -1, 5), (3, 0, 6), (3, 7, 7), (3, 2, 9)]
        for topic, action, status in good:
            self.assertTrue(summarize(base + [word(34, 1, topic, action, status)])['passed'])
        bad = {(2, 0, 7): 'bad_topic', (4, 0, 7): 'bad_topic', (3, 0, 8): 'bad_status',
               (3, -1, 8): 'bad_status', (3, 0, 1): 'bad_status', (3, 0, 3): 'bad_action',
               (3, 0, 4): 'bad_action', (3, 1, 5): 'bad_action', (3, -1, 6): 'bad_action',
               (3, -1, 7): 'bad_action', (3, -1, 9): 'bad_action', (3, -1, 2): 'fault'}
        for (topic, action, status), error in bad.items():
            report = self.assertRejected(base + [word(34, 1, topic, action, status)], errors={error: 1})
            self.assertEqual(report['owners'][1]['observations'], 2)  # the bad word is not counted
            self.assertTrue(report['self_check_passed'])
        rotation = [observation(seq, 1, 0, 6) for seq in range(32, 48)]
        self.assertTrue(summarize(clean_log((1,), extra=0) + rotation)['passed'])
        self.assertRejected(base + [observation(34, 1, 0, 2), observation(35, 1, 0, 7)],
                            errors={'fault': 1, 'after_fault': 1})

    def test_duplicates_disorder_gaps_and_malformed(self):
        lines = clean_log((1, 2), extra=5)
        lines += [lines[0], word(1, 1, 4, 2, 9),  # same seq: duplicate, not counted twice
                  observation(39, 1, 1, 9), observation(38, 1, 1, 6),  # seq 37 missing; 38 late
                  'AB63 12x', 'AB63 ', f'{word(40, 1, 1, 0, 1)} 5', 'AB63 100011']
        report = summarize(lines)
        self.assertFalse(report['passed'])
        self.assertEqual(report['malformed'], 4)
        self.assertEqual(report['malformed_lines'], [77, 78, 79, 80])
        owner = report['owners'][1]
        self.assertEqual((owner['duplicates'], owner['out_of_order'], owner['gaps'], owner['last_seq']),
                         (2, 1, 1, 39))
        self.assertEqual((owner['records'], owner['observations'], owner['errors']), (38, 7, {}))
        self.assertFalse(owner['passed'])
        self.assertTrue(report['owners'][2]['passed'])
        self.assertEqual((report['duplicates'], report['out_of_order'], report['gaps']), (2, 1, 1))
        swapped = clean_log((1,), extra=3)
        swapped[32], swapped[33] = swapped[33], swapped[32]
        self.assertRejected(swapped, out_of_order=1)

    def test_cli_reads_one_log_and_prints_json(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'game.log'
            path.write_text(''.join(line.rstrip('\n')+'\n' for line in clean_log((3,))), encoding='utf-8')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main([str(path)])
        report = json.loads(out.getvalue())
        self.assertTrue(report['passed'])
        self.assertEqual(report['owners']['3']['topics']['E04']['statuses'], {'no_subject': 1})


if __name__ == '__main__':
    unittest.main()
