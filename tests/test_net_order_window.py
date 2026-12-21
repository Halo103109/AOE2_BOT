"""Post-game demand attribution with explicit samples, cooldown and queue receipts."""
import unittest

from tools import net_order_window as audit


def order(t, serial, **change):
    return dict(dict(seconds=t, seat=2, order_serial=serial, unit=4, return_to=6782, original=4,
                     active=0, row=15, argstate=0, food=90, wood=40, gold=45,
                     can4=1, can7=1, ready4=1, ready7=1, alt4=1, alt7=1, queue_length=0,
                     food_gate=1, wood_gate=1, default_flag=1, alternate_flag=0, calls=1),
                **change)


def frame(t=850, **change):
    return dict(dict(seconds=t, seat=2, kind=2, calls=1, x=[0, 0, 8, 1, 0, 0, 6, 3, 0, 0, 0, 0],
                     first=15, want=4, old=4, count=0, changed=0), **change)


class Attribution(unittest.TestCase):
    def test_paired_flags_and_confirmed_cooldown(self):
        rows = [order(820, 1, calls=0), order(850, 2, can7=0),
                order(852, 3, food=62, food_gate=0), order(855, 4, calls=2, unit=7, active=1, argstate=3),
                order(899, 5, calls=2), order(900, 6, calls=3, wood=34)]
        cmd = frame(855, calls=2, want=7, changed=1)
        result, = audit.summarize(rows, [frame(), cmd, dict(cmd, kind=3, count=1), frame(900, calls=3)])
        self.assertEqual(result['all_requests'], 6)
        self.assertEqual(result['first_redirect'], 855)
        self.assertEqual(result['count_by_priority']['redirected'], 1)
        self.assertEqual(result['feasible_unlogged'], dict(pre_contact=1, reserve=1, cooldown=1, not_armed=1))
        self.assertEqual([r['lag'] for r in result['inspect']], [2, 0])
        self.assertEqual(result['flags_before_redirect']['skirm'], {'01': 1, '11': 2})
        self.assertEqual(result['flags']['wood_disagrees'], 1)
        self.assertEqual(result['flags']['site_both_changed'], 1)

    def test_legacy_and_seats(self):
        a = order(855, 1, wood=29)
        for k in audit.FLAGS:
            del a[k]
        b = order(0, 1, seat=6, calls=0)
        first, last = audit.summarize([a, b], [frame()])
        self.assertIsNone(first['flags'])
        self.assertEqual(first['inspect'][0]['reason'], 'reserve')
        self.assertIsNone(last['first_pressure'])
        self.assertEqual(last['count_by_priority']['pre_contact'], 1)

    def test_fail_closed(self):
        for kwargs in (dict(alt7=-1), dict(argstate=3), dict(active=-1), dict(calls=2),
                       dict(unit=7, argstate=3)):
            with self.assertRaises(ValueError):
                audit.summarize([order(850, 1, **kwargs)], [frame()])
