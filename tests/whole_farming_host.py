"""Native arbitration, prescribed observations. See native_campaign_farming for actual crops."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from sim import Order

from opening_policy.settlement import _reconcile
from opening_policy.treasury import FARM_MIXED, Limit
from tests.test_opening_policy import fixture, unit
from tests.whole_campaign_host import campaign, observations, run
from tests.whole_settlement_host import event, receipts

PRICE = (0, 60, 0, 0)


def row(*, site=True, finished=True, node=True, food=0, task=None):
    base = fixture().view
    own = list(base.own)
    if site:
        own.append(unit(7, "farm", (13., 9.), resource_id=-2 if node else 0, finished=finished))
    if task:
        own = [replace(u, order=task) if u.id == task.actor else u for u in own]
    resources = base.resources + (((-2, "food", (13., 9.), food, "land", 0),) if node else ())
    return dict(own=tuple(own), resources=resources)


def fixture_trial(reject=False):
    start = row(site=False, node=False)
    building = row(finished=False, node=False, task=Order(5, "finish", 7))
    crop = row(food=175)
    spent = row()
    renewal = row(finished=False, task=Order(6, "finish", 7))
    end = row(food=175, task=Order(5, "gather", -2))
    frames = observations(start, building, crop, spent, renewal, end)
    rules = {0: (Order(5, "build", point=(13., 9.), item="farm"),),
             2: (Order(6, "finish", 7),), 4: (Order(5, "gather", -2),),
             6: (Order(6, "renew", 7),), 8: (Order(5, "finish", 7),)}
    d = campaign({1: frames}, {1: {}}, fallback={1: rules}, exclusive=FARM_MIXED)
    if reject:
        d.game._session.reject.add((6, 1, 6))
    turns = tuple(run(d) for _ in range(4 if reject else 5))
    log = []
    for turn in turns:
        record = turn[0][1]
        tick = record.beat.tick
        if tick == 4:
            log.append(event(tick, 7, "constructed", owner=1, kind_name="farm"))
        if tick == 6 and not reject:
            log.append(event(tick, 7, "reseeding", owner=1, builder=6, cost=PRICE))
        for e in receipts(turn):
            if e["event"] == "foundation":
                e["cost"] = PRICE
            log.append(e)
    if not reject:
        log.append(event(10, 7, "renewed", owner=1, kind_name="farm", amount=175))
    d.game._session.done = True
    d.game._session.referee_events = Mock(return_value=tuple(log))
    return d, turns, log


class HostFarm(TestCase):
    def test_paid_fields_are_rule_work_not_actor_credit(self):
        d, turns, _ = fixture_trial()
        decisions, _, fields = _reconcile(d, turns)
        self.assertEqual([(f.verb, f.worker, f.site, f.debit, f.completed) for f in fields],
                         [("build", 5, 7, PRICE, 4), ("finish", 6, 7, None, None),
                          ("renew", 6, 7, PRICE, 10), ("finish", 5, 7, None, None)])
        self.assertTrue(all(f.source == "rule" and f.seat == 1 for f in fields))
        self.assertTrue(all(not v.outcomes and not v.trace.actions for v in decisions[1]))
        self.assertEqual([v.executions[0].domain for v in decisions[1]],
                         ["construction", "construction", "economy", "construction", "construction"])
        self.assertEqual(len(d.game._session.calls), 5)
        d.game._session.referee_events.assert_called_once_with()
        self.assertFalse(any(a.actor == 5 for a in decisions[1][1].trace.opening.catalog))
        self.assertFalse(any(a.actor == 6 for a in decisions[1][4].trace.opening.catalog))

    def test_rejected_or_misassigned_renewal_is_not_a_debit(self):
        d, turns, _ = fixture_trial(reject=True)
        _, _, fields = _reconcile(d, turns)
        self.assertEqual((fields[-1].accepted, fields[-1].debit), (False, None))
        for name, changes in (("reseeding", {"actor": 8}), ("reseeding", {"owner": 2}),
                              ("reseeding", {"cost": (0, 59, 0, 0)}),
                              ("reseeding", {"builder": 5}), ("renewed", {"kind_name": "house"})):
            d, turns, log = fixture_trial()
            next(e for e in log if e["event"] == name).update(changes)
            with self.assertRaises(ValueError):
                _reconcile(d, turns)

    def test_policy_reservations_still_precede_native_farm_work(self):
        d, _, _ = fixture_trial()
        view = fixture(**row()).view
        proposal = (Order(5, "renew", 7),)
        for wood, held, cause in ((60, {5}, "reserved-actor"), (59, set(), "reserved-stock"),
                                  (60, set(), None)):
            limit = Limit(1, 0, (0, wood, 0, 0), frozenset(held), frozenset(), None, FARM_MIXED)
            kept, rejected = limit.screen(view, d.players[1].rules, proposal)
            self.assertEqual(kept, () if cause else proposal)
            self.assertEqual(rejected, ((5, cause),) if cause else ())
