import unittest
from copy import deepcopy

from tests.test_net_fork_per import network
from tools import net_fork_history as audit


def source():
    ref = dict(advice='redirect', outcome='receipt', seconds=1098, calls=50,
               x=[0,0,15,2,0,0,11,6,0,0,0,0])
    match = dict(ver='070', seat=1, option_redirect=1, records=[ref])
    pre = dict(seat=1, serial=12, kind=1, seconds=1098, hostile=1, civ=7,
               raw=[20,2,11,6,0,1,270,45,75,10,5,4])
    order = dict(seat=1, active=1, calls=50, original=4, unit=7, order_serial=12,
                 seconds=1098, food=270, wood=45, gold=75, queue_length=1)
    return match, [pre, dict(pre,serial=13)], [order, dict(order,active=0,order_serial=13)]


class History(unittest.TestCase):
    def test_serial_breaks_a_time_tie_and_local_queue_is_not_global(self):
        rows = audit.join(*source())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['serial'], 12)
        self.assertEqual(rows[0]['partial'], [15,2,11,6,0,1,5,9,3,None,None,8])

    def test_observation_only_checks_first_nine_and_time(self):
        rows = audit.join(*source())
        train = [15,2,11,6,0,1,5,9,3,14,6,8]
        saved = deepcopy(rows)
        result = audit.compare(network(weights=[(3,9,1),(2,10,1)]), [train], rows)
        self.assertEqual(result['decisions'], {'depends':1})
        self.assertEqual(result['outside'], 0)
        self.assertEqual(result['exact'], 1)
        self.assertEqual(result['clipped_bow'], 1)
        self.assertEqual(result['prior_skirm'], 1)
        self.assertNotIn('observed',result['rows'][0])
        self.assertEqual(rows,saved)

    def test_pressure_requires_matching_selected_building_calls(self):
        m, obs, orders = source()
        for o in orders:
            o.update(return_to=6782, row=15, ready4=1, ready7=1, can4=1, can7=1,
                     alt4=1, alt7=1, food_gate=1, wood_gate=1)
        for r in obs:
            r['resume'] = 1120
        orders[1]['unit'] = 4
        a, b = audit.pressure_rows(m, obs, orders)
        self.assertTrue(a['switched'] and a['cooling'])
        self.assertTrue(b['cooling'] and not b['switched'])
        obs[1]['raw'] = [20,2,11,2,0,1,270,45,75,10,5,4]
        self.assertEqual(audit.pressure_rows(m,obs,orders), [a])
        orders[0]['row'] = 0
        with self.assertRaises(ValueError):
            audit.pressure_rows(m,obs,orders)

    def test_mismatch_and_duplicates_rejected(self):
        for edit in [lambda m,s,o:o.pop(0), lambda m,s,o:s.append(dict(s[0])),
                     lambda m,s,o:s[0].update(civ=8), lambda m,s,o:o[0].update(food=268),
                     lambda m,s,o:m['records'][0].update(outcome='missing')]:
            values = source()
            edit(*values)
            with self.assertRaises(ValueError):
                audit.join(*values)
