from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from tools import net_repeat_run as runner
from tools import net_drill as drill


def synthetic(entries):
    rows = [dict(case=c, paired=3, **{'4': [{'margin': 0}] * 2, '7': [{'margin': 3}] * 2})
            for c in entries]
    return dict(schema=runner.PROTOCOL, split='train', trial=1, part=0,
                engine=drill.report.ENGINE, fingerprint=drill.arena.PROFILE,
                limit_s=drill.HORIZON, systems_sha256=drill.report.SYSTEMS, rows=rows)


class RepeatRun(TestCase):
    def test_inputs_are_the_originals_with_seeds_replaced(self):
        orig = deepcopy(drill.design()['train', 0])
        entries = runner.cases(0, 1)
        for i, row in enumerate(entries):
            self.assertEqual(row, dict(orig[i], seed=670000000 + i * 4))
        entries[0]['actual'][0] += 1
        self.assertEqual(orig, drill.design()['train', 0])
        for p, t in ((2, 1), (0, 0), (0, 5), (0, True)):
            with self.assertRaises(ValueError):
                runner.cases(p, t)

    def test_cannot_feed_repeats_to_training(self):
        record = synthetic(runner.cases(0, 1))
        runner.verify(record, 0, 1)
        for p, t in ((0, 0), (0, 2), (1, 1)):
            with self.assertRaises(ValueError):
                runner.verify(record, p, t)
        record['rows'][4]['paired'] = -1
        with self.assertRaises(ValueError):
            runner.verify(record, 0, 1)

    def test_original_run_and_smoke_keep_their_selection(self):
        with patch.object(drill, 'play_entries') as play:
            drill.run('root', 'profile', 'valid', 2, limit=3)
            play.assert_called_once_with('root', 'profile', 'valid', 2, drill.design()['valid', 2][:3])
        with self.assertRaises(ValueError):
            runner.report([])
