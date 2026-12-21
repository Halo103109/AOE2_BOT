"""Check the fifth observer using only synthetic frames and score outputs."""
from copy import deepcopy
import re
import unittest

from tools import net_early_per as per, net_early_wire as audit, net_early_xs as xs
from tools import net_link, net_raid_per, net_raid_wire as prior, net_per, net_range, net_emit

MODEL = dict(w1=[[0]*12], b1=[1], w2=[[0], [0], [0], [1]], b2=[0]*4)
V = [10, 0, 10, 6, 0, 0, 69, 32, 71, 15, 11, 8]


def trial(v=None, *, advice=1, reserved=1, valid=1, hostile=1, can7=1, enemy=5, seat=6):
    def pack(values):
        return audit.SIZE.pack(per.HEAD, *values, per.HEAD + 1)
    if v is None:
        v = V
    y = net_emit.score(MODEL, per.PROBE)
    probe = pack([seat, 3, 0, 0] + [-1]*19 + [2, *per.PROBE, *y])
    data = pack([seat, 937, 1, 8, enemy, hostile, 7, 0, valid, reserved, advice, *v,
                 2 if hostile else 0, *audit.derive(v), *y])
    order = prior.FORMAT[prior.ALIGNED_ORDER].pack(
        prior.ALIGNED_ORDER, seat, 937, 1, 0, 6782, 4, 15, 4, 0, 0, 1, 1, 1, can7,
        *v[6:9], 8, 2, 9, 0, 8, int(v[6] >= 75), int(v[7] >= 35), 1, 1, 1, 0,
        prior.ALIGNED_ORDER + 1)
    return probe, data, order


def run(*args, **kwargs):
    p, d, o = trial(*args, **kwargs)
    blob, rows = audit.split(p + d + o)
    assert blob == o
    return audit.summarize(rows, prior.split(blob)[2], MODEL)


class NativeOrders(unittest.TestCase):
    def test_gates_receive_fresh_inputs_and_do_not_consume_escrow(self):
        t = run()
        self.assertEqual((t['valid'], t['positive'], t['advice']), (1, 1, 1))
        self.assertEqual(run(can7=0, valid=0, reserved=0, advice=0)['excluded'], {'permission': 1})
        v = V.copy()
        v[6] -= 1
        self.assertEqual(run(v, reserved=0, advice=0)['valid'], 1)
        self.assertEqual(audit.derive(v), list(per.PROBE))
        v[2:6] = [-1]*4
        self.assertEqual(run(v, enemy=-1, hostile=0, valid=0, reserved=0, advice=0)['scored'], 0)
        for index, bad in ((0, 16), (1, 5), (3, 1), (4, 7), (7, 25), (8, 44), (9, 19), (10, 3), (11, 0)):
            v = V.copy()
            v[index] = bad
            with self.subTest(index=index):
                self.assertEqual(run(v, valid=0, reserved=0, advice=0)['valid'], 0)
        v = V.copy()
        v[4:6] = [1, 1]
        self.assertIn('roster', run(v, valid=0, reserved=0, advice=0)['excluded'])
        v[4:8] = [0, 0, 75, 35]
        self.assertEqual(run(v, valid=0, reserved=0, advice=0)['excluded'], {'low': 1})

    def test_structure_and_inconsistencies(self):
        p, d, o = trial()
        self.assertEqual(len(per.TRACE)+2, audit.SIZE.size//4)
        for blob in (p+d, d+p+o, p+d+o[:-1], p[1:]+d+o, p+d+trial(seat=1)[2],
                     p+d+o+b'x', p[:-1]+b'\0'+d+o):
            with self.assertRaises(ValueError):
                audit.split(blob)
        for kwargs in (dict(hostile=0), dict(enemy=6), dict(can7=0), dict(advice=0)):
            with self.assertRaises(ValueError):
                run(**kwargs)
        _, rows = audit.split(p+d+o)
        orders = prior.split(o)[2]
        for key in ('raw', 'x', 'scores'):
            bad = deepcopy(rows)
            bad[1][key][-1] += 1
            with self.assertRaises(ValueError):
                audit.summarize(bad, orders, MODEL)
        with self.assertRaises(ValueError):
            audit.summarize(rows, orders*2, MODEL)
        with self.assertRaises(ValueError):
            audit.summarize(rows, [], MODEL)

    def test_per_is_observer_only(self):
        fixture = dict(wide=True, shadow=MODEL, fire=MODEL, raid=MODEL, early=MODEL)
        with self.assertRaises(ValueError):
            net_link.identity(**fixture)
        self.assertEqual(net_link.identity(**fixture, aligned=True), per.IDENTITY)
        body = ''.join(per.observe())
        self.assertNotIn('up-target', body)
        self.assertNotIn('up-train', body)
        self.assertNotIn('up-can-train', body)
        self.assertNotIn('with-escrow', body)
        self.assertNotIn('up-set-target', body)
        self.assertEqual(body.count('(up-modify-sn sn-target-player '), 2)
        self.assertLess(body.rindex('(up-modify-sn'), body.index(per.CALL))
        writes = re.findall(r'\(up-modify-goal (\d+) ', body)
        self.assertTrue(all(12400 <= int(g) < 12500 for g in writes))
        self.assertIn(net_per.eq(net_raid_per.CAN7, 1), body)
        self.assertIn(net_per.eq(net_range.ARG, 4), body)
        self.assertEqual(body.count('(up-get-player-fact target'), 4)
        self.assertEqual(xs.decode(xs.render(MODEL)), MODEL)
        with self.assertRaises(ValueError):
            per.verify(b'(defconst occupied 12416)')
        with self.assertRaises(ValueError):
            net_raid_per.before(1, observe=per.observe())
