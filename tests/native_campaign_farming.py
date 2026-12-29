"""Opt-in, one-process field microcase on unmodified SIM 4628b3e rules.

No match, policy update, replay data or model file. The small World receives
explicit orders. Host ownership is checked separately in whole_farming_host.
"""
from types import SimpleNamespace as Box
from unittest import TestCase

from sim import Grid, Order, Rules, Slot, World, startup
from sim.economy import audit

from opening_policy.menu import Opening, field_workers
from opening_policy.settlement import _Tracker
from opening_policy.treasury import DIRECT, FARM_MIXED, Limit


class NativeField(TestCase):
    def test_real_build_last_load_renew_and_transfer(self):
        self.assertEqual(startup.ENGINE,
                         "9b296621c2c0248b516ebb423a23cb5c678577c71c0f4871d45b5c16d63170af")
        rules = Rules.load()
        self.assertEqual(rules.fingerprint,
                         "f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4")
        w = World(Grid.plain(36, 18), [Slot(1, stock=(0, 120, 0, 0)), Slot(2)],
                  rules=rules, hz=2, limit_s=1200)
        w.spawn(1, "town_center", (4, 8))
        w.spawn(1, "mill", (8, 8))
        a = w.spawn(1, "villager", (11.5, 9.5))
        b = w.spawn(1, "villager", (14.5, 9.5))
        orders = []

        def own(uid):
            return next(u for u in w.observe(1).own if u.id == uid)

        def offers():
            v = w.observe(1)
            frame = Box(beat=Box(tick=v.tick, match_id="field", generation=1), view=v,
                        modes=dict.fromkeys(DIRECT, "policy"), grants={})
            cells = frozenset((x, y) for x in range(7, 20) for y in range(4, 16))
            menu = Opening.from_frame(frame, rules, buildable=cells)
            self.assertFalse(any(o.item == "farm" or o.verb == "renew" for o in menu.catalog))
            return {o.actor for o in menu.catalog}

        def issue(order, reason=""):
            v = w.observe(1)
            limit = Limit(1, v.tick, v.stock, frozenset(), frozenset(), None, FARM_MIXED)
            self.assertEqual(limit.screen(v, rules, (order,))[0], (order,))
            if not orders or orders[-1]["tick"] != w.tick:
                orders.append(dict(tick=w.tick, seat=1, issued=[]))
            orders[-1]["issued"].append(dict(actor=order.actor, verb=order.verb,
                                              target=order.target, item=order.item))
            self.assertEqual(w.issue({1: [order]})[0][2], reason)

        price = (0, 60, 0, 0)
        self.assertIn(a, offers())
        issue(Order(a, "build", point=(13, 9), item="farm"))
        field = own(a).order.target
        self.assertEqual((own(a).order.verb, own(field).finished), ("finish", False))
        self.assertNotIn(a, offers())
        w.advance(until=15)
        node = own(field).resource_id
        self.assertLess(node, 0)
        self.assertEqual(own(a).order, Order(a, "gather", node))
        self.assertEqual(w.observe(1).resources[0][3], 175)
        self.assertNotIn(a, offers())
        issue(Order(b, "gather", node), "field_busy")
        issue(Order(b, "renew", field), "not_spent_site")
        # Stop on the last observed cut, before the final load reaches the mill.
        for tick in range(31, 2100):
            w.advance(until=tick / 2)
            if w.observe(1).resources[0][3] == 0:
                break
        self.assertEqual((w.tick, w.observe(1).stock[:2], own(a).cargo), (1244, (170, 60), 5))
        self.assertEqual(field_workers(w.observe(1), rules.supplies), {a})
        self.assertNotIn(a, offers())
        issue(Order(b, "renew", field), "field_busy")
        w.advance(until=642)
        self.assertEqual((w.observe(1).stock[:2], own(a).order.verb), ((175, 60), "idle"))
        self.assertIn(a, offers())
        issue(Order(b, "renew", field))
        self.assertEqual((own(b).order, w.observe(1).stock[1]), (Order(b, "finish", field), 0))
        self.assertNotIn(b, offers())
        w.advance(until=644)
        issue(Order(b, "idle"))
        issue(Order(a, "finish", field))
        self.assertNotIn(a, offers())
        w.advance(until=658.5)
        self.assertTrue(own(field).finished)
        self.assertEqual((own(field).resource_id, w.observe(1).resources[0][3]), (node, 175))
        self.assertEqual((own(a).order, own(b).order.verb), (Order(a, "gather", node), "idle"))
        self.assertEqual(w.observe(1).stock, (175, 0, 0, 0))
        jobs = [job for row in _Tracker().attribute(orders, w.events, ()) for job in row]
        self.assertEqual([j["status"] for j in jobs],
                         ["paid", "not-charged", "not-charged", "not-charged", "paid", "free", "free"])
        paid = [(j["building"], tuple(j["cost"]), j["completed"]) for j in jobs if j["status"] == "paid"]
        self.assertEqual(paid, [(field, price, 30), (field, price, 1317)])
        audit(w)
