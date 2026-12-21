"""Check observer summaries using synthetic native events and independent scene geometry."""
from copy import deepcopy
import unittest

from tools import net_raid_audit as raid, net_order_audit, net_raid_geometry
from tools import net_decode, net_raid_per, net_raid
from tests.test_net_link import MODEL


def fixture():
    m = dict(MODEL, w2=[[1], [0], [0], [0]], b2=[1, -1, 0, 0])
    first = dict(kind=0, seat=2, seconds=3, x=list(net_raid_per.PROBE), ack=2,
                 serial=0, **dict.fromkeys(raid.COUNTERS, 0))
    first['scores'] = net_decode.score(m, first['x'])
    case = net_raid.design()['train', 0][0]
    x = net_raid.vector(case)
    event = dict(kind=1, seat=2, seconds=734, serial=105, events=13, decisions=1, targets=4,
                 orders=22, mode=0, workers=2, total=5, army=3, n=5, majority=5, unit=448, upgrade=448,
                 gx=3000, gy=3000, wx=3200, wy=3200, fx=3725, fy=3000,
                 tile_x=37, tile_y=30, visible=1, reused_y=510, worker_tile_x=32, worker_tile_y=32,
                 reach=600, crew=0, fort=109, distance=725, worker_distance=283,
                 worker_to_fort=562, x=x, scores=net_decode.score(m, x), ack=2)
    return m, [first, event]


class RaidAudit(unittest.TestCase):
    def test_mixed_evidence(self):
        model, events = fixture()
        last = events[-1]
        out = raid.summarize([*events, dict(last, kind=2, ack=0),
                              dict(last, events=14, upgrade=546, decisions=2)],
                             model, net_raid_per.PROBE)
        self.assertEqual((out['in_bounds'], out['calls'], out['diagnostics']), (1, 2, 1))
        self.assertEqual(out['excluded'], {'unit': 1})
        self.assertEqual(out['advice_in_bounds'], {'focus': 1})
        self.assertEqual(out['geometry']['distance']['within_one'], 3)
        self.assertEqual(out['geometry']['worker_to_fort']['within_one'], 3)
        self.assertEqual(raid.decision([0, 0, 0, 0]), 'withdraw')
        self.assertEqual(raid.decision([10, 10, 0, 0]), 'burst')
        out = net_raid_geometry.summarize([dict(last, worker_distance=-1)])
        self.assertIsNone(out['worker_distance']['max_error'])

    def test_legacy_arithmetic_is_not_sufficient(self):
        model, rows = fixture()
        self.assertTrue(net_raid_geometry.quality(rows)['verified'])
        for change in (dict(tile_y=9), dict(worker_tile_x=0), dict(worker_tile_y=-1), dict(reused_y=3000)):
            out = raid.summarize([rows[0], dict(rows[1], **change)], model, net_raid_per.PROBE)
            self.assertFalse(out['quality']['verified'])
            self.assertEqual(out['in_bounds'], 0)
        del rows[1]['reused_y']
        out = raid.summarize(rows, model, net_raid_per.PROBE)
        self.assertEqual(out['geometry']['distance']['within_one'], 1)
        self.assertEqual(out['excluded'], {'legacy_overwritten_y': 1})
        self.assertEqual(out['in_bounds'], 0)

    def test_corrupt(self):
        model, events = fixture()
        for change in (dict(seat=1), dict(kind=3), dict(ack=1), dict(decisions=2),
                       dict(distance=900), dict(scores=[1, 2, 3, 4]), dict(seconds=1)):
            broken = deepcopy(events)
            broken[-1].update(change)
            with self.assertRaises(ValueError):
                raid.summarize(broken, model, net_raid_per.PROBE)
        with self.assertRaises(ValueError):
            net_raid_geometry.summarize([events[1], dict(events[1], seat=3)])

    def test_production(self):
        first = dict(seat=2, seconds=1010, calls=14, kind=2, want=7, first=15)
        last = dict(first, kind=3, count=1, changed=1)
        order = dict(seat=2, seconds=1010, calls=14, active=1, row=15, original=4, unit=7, argstate=3,
                     return_to=6782, order_serial=1, food=75, wood=35, queue_length=1,
                     **dict.fromkeys(net_order_audit.FACTS, 1))
        late = dict(order, unit=4, seconds=1011, active=0, argstate=0, order_serial=2)
        other = dict(order, seat=4, return_to=6802, active=0)
        orders = [order, other, late]
        before = deepcopy(orders)
        a, b = net_order_audit.summarize(orders, [first, last])
        self.assertEqual(orders, before)
        self.assertEqual((a['total'], a['eligible_both'], a['logged']), (2, 2, 1))
        self.assertEqual((a['receipts'], a['unlogged_funded_archer'], a['queue_nonempty']), (1, 1, 2))
        self.assertEqual((b['redirected'], b['from_second']), (0, 1))
        for bad in ([late], [order, order], [order, dict(late, seconds=100)]):
            with self.assertRaises(ValueError):
                net_order_audit.summarize(bad, [])
