"""Scripted host acknowledgements and artificial referee events, not a match."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from sim import Order
from opening_policy.field import Terrain
from opening_policy.settlement import settle_after_play
from tests.test_opening_policy import CELLS, fixture, unit
from tests.whole_campaign_host import campaign, observations, run


FOOD = (50, 0, 0, 0)
AGE = (500, 0, 0, 0)
WOOD = (0, 25, 0, 0)


def event(tick, actor, kind, **data):
    return dict(tick=tick, actor=actor, event=kind, **data)


def receipts(turn):
    rows = []
    for seat, record in turn[0].items():
        t = record.beat.tick
        for reply in record.replies:
            o = reply.command.order
            if reply.accepted and o.verb in ("train", "research"):
                rows.append(event(t, o.actor, "queued", item=o.item, cost=AGE if o.verb == "research" else FOOD))
            if reply.accepted and o.verb == "build":
                rows.append(event(t, 7, "foundation", builder=o.actor, cost=WOOD))
            rows.append(event(t, o.actor, "accepted" if reply.accepted else "rejected",
                              item=o.item, verb=o.verb, owner=seat, target=o.target, point=o.point,
                              reason=reply.reason))
    return tuple(rows)


def close(driver, turns, log):
    session = driver.game._session
    session.done = True
    session.referee_events = Mock(return_value=tuple(log))
    before = list(session.calls)
    result = settle_after_play(driver, turns)
    session.referee_events.assert_called_once_with()
    if session.calls != before:
        raise AssertionError("settlement submitted a command")
    return result


class Settlement(TestCase):
    def two_orders(self):
        initial = dict(stock=(550, 200, 50, 0))
        plan = {0: [(1, "research", "feudal"), (2, "train", "villager")]}
        driver = campaign({1: observations(initial, {}, {}, {})}, {1: plan})
        turns = [run(driver) for _ in range(3)]
        return driver, turns, receipts(turns[0])

    def test_two_delayed_endpoints_and_immutable_observation(self):
        driver, turns, log = self.two_orders()
        extra = (event(4, 2, "trained", owner=1, kind_name="villager", target=11),
                 event(6, 0, "researched", owner=1, item="feudal"))
        original = turns[0][1][1]
        self.assertEqual([o.payment for o in original.outcomes], ["unknown", "unknown"])
        first = close(driver, turns, log + extra)[1]
        again = close(driver, turns, log + extra)[1]
        self.assertEqual(first, again)
        self.assertEqual(original, turns[0][1][1])
        self.assertIs(first[0].trace, original.trace)
        self.assertIs(first[0].wake, original.wake)
        self.assertEqual([(o.cost, o.completed) for o in first[0].outcomes], [(AGE, 6), (FOOD, 4)])
        self.assertEqual([o.payment for o in original.outcomes], ["unknown", "unknown"])

    def test_refund_and_loss_do_not_become_positive_results(self):
        driver, turns, log = self.two_orders()
        extra = (event(3, 1, "cancelled", item="feudal", refund=AGE),
                 event(6, 2, "interrupted", item="villager"))
        age, villager = close(driver, turns, log + extra)[1][0].outcomes
        self.assertEqual((age.refund, age.completed, age.lost), (AGE, None, None))
        self.assertEqual((villager.refund, villager.completed, villager.lost), (None, None, 6))

    def test_build_pause_finish_one_payment_and_partial_refund(self):
        own = fixture().view.own
        site = unit(7, "house", (13., 9.), finished=False)
        working = tuple(replace(u, order=Order(5, "finish", 7)) if u.id == 5 else u for u in own)
        frames = observations({}, {"own": (*working, site)}, {"own": (*own, site)}, {})
        plan = {0: [(5, "build", "house")], 2: [(5, "interrupt_pause", "")], 4: [(5, "resume", "")]}
        d = campaign({1: frames}, {1: plan})
        turns = (run(d, terrain={1: Terrain(CELLS)}), run(d), run(d))
        log = sum(map(receipts, turns), ())
        success = close(d, turns, (*log, event(6, 7, "constructed", owner=1, kind_name="house")))[1]
        self.assertEqual([(x.outcomes[0].cost, x.outcomes[0].completed) for x in success],
                         [(WOOD, 6), (None, None), (None, None)])
        partial = (0, 12, 0, 0)
        aborted = event(6, 7, "build_cancelled", owner=1, kind_name="house", refund=partial)
        first = close(d, turns, (*log, aborted))[1][0].outcomes[0]
        self.assertEqual((first.cost, first.refund, first.completed), (WOOD, partial, None))

    def test_later_rule_queue_cancellation_cannot_take_first_payment(self):
        frames = observations({}, {}, {}, {})
        plan = {0: [(1, "train", "villager")], 2: [(1, "yield_to_base", "")]}
        rules = {2: (Order(1, "train", item="villager"),)}
        d = campaign({1: frames}, {1: plan}, fallback={1: rules})
        turns = [run(d) for _ in range(3)]
        self.assertEqual(turns[1][1][1].executions[0].source, "rule")
        log = sum(map(receipts, turns), ())
        advanced = event(6, 1, "trained", owner=1, kind_name="upgraded-type", target=9)
        for index in (0, 1):
            cancelled = event(4, 1, "cancelled", item="villager", index=index, refund=FOOD)
            first = close(d, turns, (*log, cancelled, advanced))[1][0].outcomes[0]
            self.assertEqual((first.completed, first.refund),
                             (None, FOOD) if index == 0 else (6, None))

    def test_rejected_order_cannot_inherit_payment(self):
        driver = campaign({1: observations({}, {})}, {1: {0: [(1, "train", "villager")]}})
        driver.game._session.reject.add((0, 1, 1))
        turn = run(driver)
        log = receipts(turn)
        first = close(driver, (turn,), log)[1][0].outcomes[0]
        self.assertEqual((first.payment, first.cost), ("not-charged", None))
        with self.assertRaises(ValueError):
            close(driver, (turn,), (event(0, 1, "queued", item="villager", cost=FOOD), *log))

    def test_bad_timelines_and_unverified_money_never_become_paid(self):
        d, turns, log = self.two_orders()
        with self.assertRaisesRegex(ValueError, "closed session"):
            settle_after_play(d, turns)
        for tail in (turns[:-1], turns[1:], turns[::-1], turns + [turns[-1]]):
            with self.subTest(length=len(tail)), self.assertRaises(ValueError):
                close(d, tail, log)
        for events in ((), log[1:], log[:-1], (*log, log[-1]),
                       (dict(log[0], cost=FOOD), *log[1:]),
                       (dict(log[0], cost=(500, False, 0, 0)), *log[1:]),
                       (log[0], dict(log[1], owner=2), *log[2:]),
                       (log[0], dict(log[1], point=(1., 2.)), *log[2:]),
                       (*log, event(2, 1, "cancelled", refund=AGE, item="other")),
                       (*log, event(2, 2, "cancelled", refund=AGE, item="villager")),
                       (*log, event(7, 1, "cancelled", refund=AGE, item="feudal")),
                       (*log, event(4, 2, "trained", owner=1), event(3, 0, "researched", owner=1,
                                                                    item="feudal"))):
            with self.subTest(events=events), self.assertRaises(ValueError):
                close(d, turns, events)

    def test_unrelated_opponent_events_do_not_change_decisions(self):
        d, turns, log = self.two_orders()
        rows = close(d, turns, log)[1]
        other = event(0, 18, "queued", item="villager", cost=FOOD)
        reply = event(0, 18, "accepted", owner=2, verb="train", item="villager")
        done = event(6, 18, "trained", owner=2, target=19, kind_name="villager")
        self.assertEqual(close(d, turns, (*log, other, reply, done))[1], rows)

    def test_other_seat_cannot_close_our_foundation(self):
        driver = campaign({1: observations({}, {})}, {1: {0: [(5, "build", "house")]}})
        t = run(driver, terrain={1: Terrain(CELLS)})
        for owner, item in ((2, "house"), (1, "mill")):
            end = event(2, 7, "constructed", owner=owner, kind_name=item)
            with self.subTest(owner=owner, item=item), self.assertRaises(ValueError):
                close(driver, [t], (*receipts(t), end))

    def test_both_seats_same_age_only_one_completion(self):
        own = tuple(replace(u, id=u.id + 20) for u in fixture().view.own)
        other = observations({"own": own}, {"own": own}, seat=2)
        plans = {1: {0: [(1, "research", "feudal")]}, 2: {0: [(21, "research", "feudal")]}}
        driver = campaign({1: observations({}, {}), 2: other}, plans)
        turn = run(driver)
        log = (*receipts(turn), event(2, 0, "researched", owner=2, item="feudal"))
        result = close(driver, [turn], log)
        self.assertEqual([result[s][0].outcomes[0].completed for s in (1, 2)], [None, 2])
        self.assertEqual(len(driver.game._session.calls), 1)

    def test_archive_requires_debit_before_publishing_sample(self):
        from tempfile import TemporaryDirectory
        from opening_policy.archive import Registration, publish, restore
        from opening_policy.batch import Episode
        from opening_policy.comparison import Conditions, Fixture
        from opening_policy.features import VERSION
        from opening_policy.network import ActorCritic
        d = campaign({1: observations({}, {}, {})}, {1: {}})
        for k in d.game._states[1].modes:
            d.game._states[1].modes[k] = "policy" if k == "production" else "rule"
        a = ActorCritic.initial(seed=88, width=4)
        d.players[1] = a.controller(d.players[1].rules, match="fixture", generation=1, seat=1,
                                    seed=2, ttl=12, save_ticks=20, exclusive=("production",))
        turns = [run(d), run(d)]
        self.assertEqual([t[1][1].outcomes[0].action.actor for t in turns], [2, 1])
        raw = Episode("A", "train", "unresolved", 4, tuple(t[1][1] for t in turns))
        conditions = Conditions("fixture", "rules", "book", "base", "production", VERSION,
                                "sample", 4, 1)
        reg = Registration("test-only", "fixture", Fixture("A", "map", "fixed", False, 2),
                           conditions, a.version, 1, ("production",))
        log = (*sum(map(receipts, turns), ()), event(3, 2, "trained", owner=1,
                                                     kind_name="villager", target=17),
               event(4, 1, "cancelled", item="villager", refund=FOOD))
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "unverified payment"):
                publish(folder, reg, a, raw)
            complete = replace(raw, decisions=close(d, turns, log)[1])
            seal = publish(folder, reg, a, complete)
            saved = restore(folder, reg, a, expected=seal)
        self.assertEqual(saved, complete)
        self.assertEqual(saved.target, "unresolved")
        self.assertEqual(saved.decisions[0].outcomes[0].completed, 3)
        self.assertEqual(saved.decisions[1].outcomes[0].refund, FOOD)
        self.assertEqual([r.outcomes[0].payment for r in raw.decisions], ["unknown", "unknown"])
