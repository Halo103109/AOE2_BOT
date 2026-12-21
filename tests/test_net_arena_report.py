import json
import unittest

from tools import net_arena as panel, net_arena_report as report
from training.net_field_panel import cases


def blob(seed, seconds=40):
    def hit(n):
        return dict(margin=n, dealt=n, received=0, kills=0, seconds=seconds)
    return json.dumps(dict(schema='ab.net.arena.v1', fingerprint=panel.PROFILE,
                           systems_sha256=report.SYSTEMS, seed=seed, values=report.VALUES,
                           **({'limit_s': seconds} if seconds != 40 else {}),
                           rows=[{'case': case, '4': [hit(1), hit(3)], '7': [hit(0), hit(8)]}
                                 for case in cases()])).encode()


class Panel(unittest.TestCase):
    def test_paired(self):
        out = report.reduce_records(list(map(blob, panel.SEEDS)), 40)
        self.assertTrue(out['primary'])
        self.assertEqual(len(out['groups']), 4)
        for item in out['groups']:
            self.assertEqual(item['all']['net'], 2)
            self.assertEqual(item['all']['favours_skirm'], 72)
            self.assertEqual(item['per_tactic']['focus']['n'], 36)
            self.assertEqual(item['per_case'][0]['n'], 6)

    def test_reject_pooling_or_cherry_picking(self):
        records = [blob(s, 12) for s in panel.SEEDS]
        self.assertFalse(report.reduce_records(records, 12)['primary'])
        for batch in (records[:-1], records[::-1], records + records,
                      [blob(panel.SEEDS[0])] + records[1:]):
            with self.assertRaises(ValueError):
                report.reduce_records(batch, 12)
