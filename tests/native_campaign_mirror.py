"""Optional SIM-only microcheck. Two four-second sessions, no governor or training."""
from types import SimpleNamespace
from unittest import TestCase

from sim import Order, Rules, startup
from sim.session import Session

from opening_policy.integration import ENGINE, RULES
from opening_policy.ordinary import _clock, _terminal
from opening_policy.small_batch import _config


def center(view):
    base, = (u for u in view.own if u.kind == "town_center")
    return base


class Mirror(TestCase):
    def test_reverse_keeps_seats_orders_and_real_clock(self):
        self.assertEqual((startup.ENGINE, Rules.load().fingerprint), (ENGINE, RULES))
        cfg = dict(_config("rush", 36), limit_s=4)
        views = {}
        for reverse in (False, True):
            s = Session.match(cfg, seed=17, reverse=reverse)
            s.control(manual=s.seats)
            self.assertIs(s._spec["reverse"], reverse)
            self.assertEqual(s.seats, (1, 2))
            self.assertEqual(s.manual, s.seats)
            self.assertEqual((len(s.terrain[0]), s.interval_ticks), (68, 6))
            views[reverse] = {k: s.observe(k) for k in s.seats}
            _clock(s, SimpleNamespace(tick=0), 0, 8)
            both = {k: (Order(center(v).id, "train", item="villager"),)
                    for k, v in views[reverse].items()}
            first = s.step(both)
            self.assertEqual((first.index, first.tick), (1, 6))
            _clock(s, SimpleNamespace(tick=6), 1, 8)
            for k in s.seats:
                receipt, = s.receipts(k)
                self.assertTrue(receipt.accepted)
                self.assertEqual(s.observe(k).stock, (150, 200, 100, 150))
                self.assertEqual(center(s.observe(k)).queue, ("villager",))
            # Empty arrays continue both paid jobs without issuing a second order.
            last = s.step({k: () for k in s.seats})
            self.assertEqual((last.index, last.tick, last.status), (2, 8, "timeout"))
            _clock(s, SimpleNamespace(tick=8), 2, 8)
            for k in s.seats:
                self.assertEqual(s.receipts(k), ())
                self.assertEqual(s.observe(k).stock, (150, 200, 100, 150))
                self.assertEqual(center(s.observe(k)).queue, ("villager",))
            events = tuple(e for e in s.referee_events() if e["event"] == "ended")
            condition = SimpleNamespace(horizon=8, seat=1)
            self.assertEqual(_terminal(s, events, 2, condition), (last, "timeout", "unresolved"))
        for k in (1, 2):
            a, b = views[False][k], views[True][k]
            self.assertEqual((a.owner, b.owner), (k, k))
            self.assertEqual((center(a).pos, center(b).pos),
                             ((16, 34), (52, 34)) if k == 1 else ((52, 34), (16, 34)))
            self.assertEqual([(u.kind, (68-u.pos[0], u.pos[1])) for u in a.own],
                             [(u.kind, u.pos) for u in b.own])
            self.assertTrue(a.resources)
            reflected = [(handle, name, (68-x, y), *rest)
                         for handle, name, (x, y), *rest in a.resources]
            self.assertEqual(reflected, list(b.resources))
