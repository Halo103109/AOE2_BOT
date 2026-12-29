"""Budget, exploration and task checks on immutable observations only."""
from dataclasses import replace
import unittest

from tests.test_opening_policy import CELLS, MODES, Rules, fixture, pick, unit

if Rules is not None:
    from sim.model import Contact, Order
    from opening_policy.field import Terrain, field_menu
    from opening_policy.menu import Opening, STOP
    from opening_policy.treasury import Limit, budget_menu

CONTROL = dict(MODES, lifecycle="policy", tactics="policy", scouting="policy")


@unittest.skipUnless(Rules is not None, "needs SIM definitions")
class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def plan(self, food, tick=0, previous=None, *, modes=CONTROL, **updates):
        frame = fixture(stock=(food, 200, 50, 0), tick=tick, **updates)
        frame.modes = modes
        base = Opening.from_frame(frame, self.rules, buildable=CELLS)
        menu, reason = budget_menu(base, frame.modes, previous, duration=60)
        return frame, menu, reason

    def reserve(self, food=450):
        frame, menu, _ = self.plan(food)
        action = pick(menu, 1, "reserve", "feudal")
        step = menu.step([action])
        self.assertEqual(step.available, (0, 200, 50, 0))
        self.assertEqual(step.saving.expires, 60)
        self.assertIn((pick(menu, 2, "train", "villager"), "stock"), step.blocked)
        self.assertIn(pick(menu, 5, "build", "house"), step.legal)
        return step.saving

    def test_cross_beat_savings_and_release_at_550(self):
        hold = self.reserve()
        for food, residual in ((480, 0), (500, 0), (549, 49), (550, 50)):
            frame, menu, reason = self.plan(food, 4, hold)
            self.assertEqual(reason, "")
            step = menu.step()
            self.assertEqual(step.available[0], residual)
            self.assertIn(STOP, step.legal)
            self.assertEqual(pick(menu, 1, "research", "feudal") in step.legal, food >= 500)
            self.assertEqual(pick(menu, 2, "train", "villager") in step.legal, food >= 550)
            self.assertNotIn(pick(menu, 1, "train", "villager"), step.legal)
            self.assertNotIn(pick(menu, 2, "research", "feudal"), step.legal)
            if food == 550:
                paid = menu.step((pick(menu, 2, "train", "villager"),
                                  pick(menu, 1, "research", "feudal")))
                self.assertEqual(paid.available[0], 0)
                self.assertIsNone(paid.saving)
            self.assertEqual(frame.view.stock[0], food)

    def test_explicit_abandonment_restores_actor_and_budget_in_same_prefix(self):
        _, menu, _ = self.plan(450, 5, self.reserve())
        release = pick(menu, 1, "release", "feudal")
        final = menu.step([release, pick(menu, 1, "train", "villager")])
        self.assertEqual(final.available[0], 400)
        self.assertIsNone(final.saving)
        with self.assertRaises(ValueError):
            menu.step([release, release])

    def test_lost_permission_busy_project_expiration_and_lost_prerequisite(self):
        hold = self.reserve()
        own = fixture().view.own
        for frame, menu, reason in (
            self.plan(450, 60, hold),
            self.plan(450, 10, hold, modes=dict(MODES, upgrade="rule")),
            self.plan(450, 10, hold, own=own[1:]),
            self.plan(450, 10, hold, own=tuple(u for u in own if u.kind != "mill")),
            self.plan(450, 10, hold, own=(replace(own[0], queue=("villager",)), *own[1:]))
        ):
            self.assertIn(reason, ("authority-lost", "expired", "project-changed"))
            self.assertIsNone(menu.step().saving)
            self.assertEqual(menu.step().available[0], 450)

    def test_guard_checks_other_queues_accumulated_costs_and_unknown_orders(self):
        own = (*fixture().view.own, unit(7, "town_center", (26., 8.)))
        frame, menu, _ = self.plan(550, 3, self.reserve(), own=own)
        limit = Limit.from_step(menu, menu.step(), {})
        base = (Order(1, "train", item="villager"), Order(2, "train", item="villager"),
                Order(7, "train", item="villager"), Order(5, "gather", -1),
                Order(6, "tribute", 2, item="food"))
        orders, blocked = limit.screen(frame.view, self.rules, base)
        self.assertEqual(orders, (base[1], base[3]))
        self.assertEqual(blocked, ((1, "reserved-actor"), (7, "reserved-stock"),
                                   (6, "unapproved-rule")))
        self.assertEqual(limit.for_rules(frame.view).stock[0], 50)
        with self.assertRaisesRegex(ValueError, "foreign"):
            limit.for_rules(replace(frame.view, owner=2))

    def test_funded_reserve_and_double_research_are_masked(self):
        _, menu, _ = self.plan(500)
        self.assertIn((pick(menu, 1, "reserve", "feudal"), "funded"), menu.step().blocked)
        step = menu.step((pick(menu, 2, "research", "feudal"),))
        self.assertIn((pick(menu, 1, "reserve", "feudal"), "inactive"), step.blocked)

    def field(self, *, modes=CONTROL, terrain=Terrain(), **updates):
        frame = fixture(**updates)
        frame.modes = modes
        base = Opening.from_frame(frame, self.rules)
        return field_menu(base, frame, self.rules, terrain, {})[0]

    def test_hidden_orders_raw_feedback_and_expired_memory_not_attack_targets(self):
        enemy = Contact(-8, 2, "archer", (33., 30.), 23, 0, True)
        for point in ((22., 35.), (31., 26.)):
            scout = unit(7, "scout", (17., 14.), order=Order(7, "assault", point=point))
            own = (*fixture().view.own, scout)
            menu = self.field(tick=451, own=own, memory=(enemy,))
            self.assertFalse(menu.state.contacts)
            self.assertNotIn(point, [a.point for a in menu.catalog])
            self.assertNotIn("assault", [a.verb for a in menu.catalog])
            self.assertNotIn(str(point), repr(menu))

    def test_attack_only_enemy_contact_and_updated_point_wins_over_memory(self):
        own = (*fixture().view.own, unit(7, "scout", (16., 11.)))
        enemy = Contact(-8, 2, "archer", (33., 30.), 23, 95, True)
        ally = replace(enemy, id=-9, owner=3, pos=(18., 22.))
        previous = replace(enemy, pos=(32., 29.), tick=1)
        menu = self.field(tick=95, own=own, allies=(1, 3), visible=(enemy, ally),
                          memory=(previous,))
        self.assertEqual([a.point for a in menu.catalog if a.verb == "assault"], [enemy.pos])
        self.assertEqual(len(menu.state.contacts), 1)

    def test_scout_waypoints_and_authority(self):
        own = (*fixture().view.own, unit(7, "scout", (17., 8.)))
        terrain = Terrain(explore=((24., 10.),), rally=((10., 9.),))
        menu = self.field(own=own, terrain=terrain)
        self.assertEqual({a.resource for a in menu.catalog if a.verb == "move"}, {"explore", "withdraw"})
        self.assertIn("guard", [a.verb for a in menu.catalog])
        limited = self.field(own=own, terrain=terrain, modes=MODES)
        self.assertFalse(any(a.actor == 7 for a in limited.catalog))
        for invalid in (((1., float("nan")),), ((-1, 2),), ((1, 2), (1, 2)), ((1, 2),) * 9):
            with self.assertRaises(ValueError):
                Terrain(explore=invalid)

    def test_no_blind_attack_or_unapproved_sweep_from_baseline(self):
        frame, menu, _ = self.plan(500)
        limit = Limit.from_step(menu, menu.step(), {})
        proposals = (Order(5, "attack", -2), Order(6, "assault", point=(27., 35.)))
        self.assertEqual(limit.screen(frame.view, self.rules, proposals)[0], ())

    def test_explicit_scope_authority_and_execution_exceptions(self):
        from opening_policy.treasury import DIRECT, authority
        for setting in (("unknown",), ("production", "production"), ["production"], ("rule",)):
            with self.assertRaises(ValueError):
                authority(setting)
        own = (*fixture().view.own, unit(7, "scout"))
        frame = fixture(own=own)
        initial = self.field(own=own)
        menu = replace(initial, state=replace(initial.state, exclusive=DIRECT))
        limit = Limit.from_step(menu, menu.step(), {})
        for actor, verb, domain in (
            (1, "train", "production"), (1, "research", "upgrade"),
            (5, "gather", "economy"), (5, "idle", "economy"),
            (5, "build", "construction"), (5, "renew", "construction"), (5, "finish", "construction"),
            (7, "guard", "tactics"), (7, "attack", "tactics"), (7, "idle", "tactics"),
            (7, "board", "tactics"), (7, "assault", "tactics"), (7, "move", "scouting"),
        ):
            self.assertEqual(limit.screen(frame.view, self.rules, (Order(actor, verb),)),
                             ((), ((actor, "policy-"+domain),)))
        micro = (Order(5, "drop"), Order(1, "unload"))
        self.assertEqual(limit.screen(frame.view, self.rules, micro), (micro, ()))
