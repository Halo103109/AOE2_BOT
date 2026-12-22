"""Offline observer crosschecks using the actual generated PER."""
from copy import deepcopy
import unittest

from tests.test_net_arc_per import run_case, M
from tools import net_arc as arc, net_arc_wire, net_raid_wire
from tools import net_escape_window as watch


def site():
    return next(c for b in arc.design().values() for c in b
                if c['crew'] == 1 and c['fort'] == 109 and c['d'] <= 800)


def records():
    model = dict(M, w2=[[0]]*4, b2=[-1, -1, 0, 0])
    _, stream = run_case(site(), model=model, sequence=True)
    old, rows = net_arc_wire.split(stream)
    _, cases, _ = net_raid_wire.split(old)
    return rows, cases, model


class Candidate(unittest.TestCase):
    def test_uncertainty_cone_and_bounds(self):
        def check(x, y, d=620):
            return watch.position(3000, 3000, 3620, 3000, d, x, y)
        self.assertEqual(check(1201, 3000), 'short')
        self.assertEqual(check(1200, 3000), 'away')
        self.assertEqual(check(2000, 4732), 'direction')
        self.assertEqual(check(1990, 4732), 'away')
        self.assertEqual(check(-1, 3000), 'invalid')
        self.assertEqual(check(1000, 3000, 599), 'inconsistent')
        self.assertEqual(check(4900, 3000), 'direction')

    def test_time_and_native_handling(self):
        r, encounters, model = records()
        def result(items):
            return watch.measure(items, encounters, model)['groups']
        self.assertEqual(result(r), {'suggested': 1, 'already_native': 1})
        self.assertEqual(result(r[:2])['unreached'], 1)
        self.assertEqual(result(r[:4])['potential'], 1)
        blocked = deepcopy(r[:3])
        blocked[2]['flag_b'] = 0
        self.assertEqual(result(blocked)['flags'], 1)
        with self.assertRaises(ValueError):
            result(r[:3])
        delayed = deepcopy(r[:4])
        delayed[3]['seconds'] += 1
        self.assertEqual(result(delayed)['stale'], 1)
        delayed[3]['seconds'] -= 1
        delayed[3]['order_mode'] = 5
        self.assertEqual(result(delayed)['retreat_mode'], 1)
        delayed[3].update(order_mode=6, px=5850)
        self.assertEqual(result(delayed)['direction'], 1)

    def test_contacts_before_roster_filter(self):
        _, encounters, _ = records()
        first = encounters[-1]
        second = dict(first, fort=79, distance=1780, reach=800, total=first['total']+2)
        stats = watch.contacts([dict(first, kind=0), first, second, dict(first, seat=2)])
        self.assertEqual((stats['measured'], stats['scans'], stats['multi']), (3, 2, 1))
        self.assertEqual(stats['unclassified'], {'0': 2, '2': 1})
        self.assertEqual([s['exposed'] for s in stats['sites']], [0, 2])
        self.assertFalse(stats['acted'])
        self.assertEqual(watch.contacts([])['sites'], [])

    def test_second_site_and_ties(self):
        r, e, model = records()
        self.assertEqual(watch.response(e[-1], [-1, 0, 0, 0]), 'tie')
        with self.assertRaises(ValueError):
            watch.response(dict(e[-1], visible=0), [-1, -1, 0, 0])
        e.append(dict(e[-1], kind=2, events=e[-1]['events']+1))
        self.assertEqual(watch.measure(r[:4], e, model)['groups']['multiple'], 1)
        with self.assertRaises(ValueError):
            watch.measure(r[:4], e+e[-1:], model)
