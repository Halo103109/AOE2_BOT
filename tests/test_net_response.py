import unittest

from tools.net_response import evidence, response


class Response(unittest.TestCase):
    def test_first_positive_and_censoring(self):
        start = dict(seat=1, kind=1, seconds=3)
        x = [0, 0, 5, 0, 0, 0, 6, 3, 0, 0, 0, 0]
        known = dict(start, kind=2, seconds=500, x=x)
        receipt = dict(known, kind=3, seconds=560, old=4, want=7, changed=1, count=1)
        a = dict(seat=1, seconds=520, return_to=6782, unit=4, original=4,
                 ready4=1, ready7=1, can4=1, can7=0, active=0)
        rows = [start, known, dict(known, seat=3), dict(known, seconds=560), receipt]
        out = response(rows, [a, dict(a, seconds=560, unit=7)])
        self.assertEqual(out[0]['seconds_to_redirect'], 60)
        self.assertEqual(out[0]['archer_breakdown'], {'permission': 1, 'substituted': 1})
        self.assertEqual(out[0]['first_skirm_order'], 560)
        self.assertTrue(out[1]['censored'])
        self.assertIsNone(out[1]['seconds_to_redirect'])
        self.assertNotIn('archer_breakdown', response(rows)[0])
        with self.assertRaises(ValueError):
            response([start, known, start])

    def test_snapshot(self):
        last = dict(seconds=103, target=1, kind=3, x=[0]*4 + [0, 0, 15, 7] + [0]*4)
        target = dict(slot=1, map_base_ids=[0, 0, 2, 16], military_population=18)
        row = dict(world_ms=103567, network=dict(slot=2, last=last), players=[target])
        picked, = evidence([row, dict(row, world_ms=110000), dict(row, players=[])])
        self.assertEqual(picked['delta'], [0, 0, 13, -8])
        self.assertEqual((picked['excess'], picked['lag_ms']), (4, 567))
