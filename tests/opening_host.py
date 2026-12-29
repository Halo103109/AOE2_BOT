"""Explicit cross-branch tests for the WHOLE-01 proposal boundary.

Runs the actual authority and command compiler on frozen seat views. No session,
time advancement, governor, model, or game. See docs/opening-policy.md for pins.
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from sim import Order, Rules
from sim.model import with_commands
from sim.session.orders import executed
from whole_game.host import _resolve
from whole_game.authority import Authority, Proposal
from whole_game.protocol import Beat, Record

from opening_policy.audit import Window, audit
from opening_policy.choice import choose
from opening_policy.menu import Opening
from tests.test_opening_policy import CELLS, MODES, fixture, pick, uniform


class HostTests(unittest.TestCase):
    def setUp(self):
        self.rules = Rules.load()
        self.view = fixture().view
        self.beat = Beat("test", 1, self.view.tick)
        self.plan = Proposal(Authority("test", 1, MODES), self.beat, self.view,
                             self.rules, (), (), 6)
        self.frame = self.plan.frame()
        self.menu = Opening.from_frame(self.frame, self.rules, buildable=CELLS)

    def propose(self, actions, base=()):
        requests = self.menu.requests(self.frame, self.rules, actions, ttl=6, buildable=CELLS)
        self.plan.apply(requests)
        return self.plan.merge(base)

    def test_sample_reaches_arbitration_without_changing_to_argmax(self):
        trace = choose(self.menu, uniform, seed=5)
        greedy = choose(self.menu, uniform, greedy=True, seed=5)
        self.assertNotEqual(trace.actions, greedy.actions)
        self.assertEqual([(a.actor, a.verb) for a in trace.actions],
                         [(2, "wait"), (1, "research"), (6, "gather")])
        base = tuple(Order(i, "train", item="villager") for i in (1, 2))
        commands = self.propose(trace.actions, base)
        self.assertEqual([(c.source, c.order) for c in commands],
                         [("policy", Order(1, "research", item="feudal")),
                          ("policy", Order(6, "gather", -1))])
        self.assertEqual(self.plan.orders.stock[0], 0)
        self.assertEqual([e.actor for e in self.plan.events if e.reason == "reserved"], [1, 2])

    def test_wait_blocks_that_queue_only_when_both_base_proposals_exist(self):
        # An explicit pair of inputs to merge. This does not test Governor's search.
        base = tuple(Order(i, "train", item="villager") for i in (1, 2))
        commands = self.propose([pick(self.menu, 1, "wait")], base)
        self.assertEqual([(c.source, c.order) for c in commands], [("rule", base[1])])
        self.assertEqual(set(self.plan.grants), {1})
        self.assertIsNone(self.plan.grants[1].target)

    def test_age_blocks_base_overspend_on_another_queue(self):
        base = (Order(2, "train", item="villager"),)
        commands = self.propose([pick(self.menu, 1, "research", "feudal")], base)
        self.assertEqual([c.order.verb for c in commands], ["research"])
        self.assertIn(("budget-conflict", 2), [(e.reason, e.actor) for e in self.plan.events])

    def test_stop_passes_base_and_has_no_lease(self):
        base = (Order(1, "train", item="villager"),)
        commands = self.propose((), base)
        self.assertEqual([(c.source, c.order) for c in commands], [("rule", base[0])])
        self.assertFalse(self.plan.grants)

    def test_gather_build_train_wire_and_debit(self):
        actions = [pick(self.menu, 6, "gather"), pick(self.menu, 5, "build", "house"),
                   pick(self.menu, 1, "train", "villager")]
        commands = self.propose(actions)
        self.assertEqual([c.order for c in commands],
                         [Order(6, "gather", -1), Order(5, "build", point=actions[1].point,
                                                        item="house"),
                          Order(1, "train", item="villager")])
        step = self.menu.step(actions)
        self.assertEqual((self.plan.orders.stock, self.plan.orders.room),
                         (step.available, step.remaining_pop))
        self.assertEqual(self.plan.orders.tiles, set(actions[1].tiles))

    def record(self, *, reject_age=False):
        """Synthetic host responses, checked by WHOLE-01's actual receipt correlator."""
        trace = choose(self.menu, uniform, seed=5)
        commands = self.propose(trace.actions)
        orders = tuple(c.order for c in commands)
        rows, receipts, events = [], [], []
        for o in orders:
            ok = not (reject_age and o.verb == "research")
            if ok:
                rows.append((o.actor, 1, 0))
                if o.verb == "research":
                    events.append(dict(event="queued", tick=0, actor=o.actor,
                                       item=o.item, cost=(500, 0, 0, 0)))
            receipts.append(executed(o.actor, o.verb, ok, "" if ok else "locked",
                                     (1, 0) if ok else None))
            events.append(dict(event="accepted" if ok else "rejected", tick=0, owner=1,
                               actor=o.actor, verb=o.verb, item=o.item))
        view = with_commands(replace(self.view, tick=6), tuple(rows))
        returned = SimpleNamespace(view=view, receipts=tuple(receipts), orders=orders)
        replies = _resolve(self.view, returned, commands)
        record = Record(self.beat, 1, 6, True, MODES, self.plan.grants.copy(),
                        tuple(self.plan.events), replies)
        return trace, record, tuple(events)

    def test_host_receipt_is_not_payment_and_refund_survives(self):
        trace, record, events = self.record()
        hold, age, gather = audit(trace, record)
        self.assertEqual((hold.status, hold.payment), ("held", "no-command"))
        self.assertEqual((age.status, age.payment), ("accepted", "unknown"))
        self.assertEqual((gather.status, gather.payment), ("accepted", "unknown"))
        cancelled = dict(event="cancelled", tick=8, actor=1, item="feudal", refund=[500, 0, 0, 0])
        _, age, gather = audit(trace, record, window=Window(self.beat, (*events, cancelled)))
        self.assertEqual((age.payment, age.cost, age.refund), ("paid", (500, 0, 0, 0), age.cost))
        self.assertIsNone(age.completed)
        self.assertEqual(gather.payment, "free")
        completed = dict(event="researched", tick=1300, actor=0, owner=1, item="feudal")
        age = audit(trace, record, window=Window(self.beat, (*events, completed)))[1]
        self.assertEqual((age.completed, age.refund), (1300, None))

    def test_rejection_has_no_serial_and_no_debit(self):
        trace, row, events = self.record(reject_age=True)
        age = audit(trace, row, window=Window(self.beat, events))[1]
        self.assertEqual((age.status, age.payment), ("rejected", "not-charged"))
        self.assertIsNone(age.cost)

    def test_incomplete_or_mismatched_events_never_certify_cost(self):
        trace, row, events = self.record()
        for bad in (events[1:], events[:-1], (events[0], dict(events[1], item="other"), events[2])):
            self.assertEqual(audit(trace, row, window=Window(self.beat, bad))[1].payment, "unknown")
        wrong = (dict(events[0], cost=(1, 0, 0, 0)), *events[1:])
        self.assertEqual(audit(trace, row, window=Window(self.beat, wrong))[1].payment, "price-mismatch")
        with self.assertRaisesRegex(ValueError, "foreign event"):
            audit(trace, row, window=Window(replace(self.beat, generation=2), events))

    def test_wrong_beat_duplicate_wrong_action_and_missing_serial_stop_audit(self):
        trace, row, _ = self.record()
        first, second = row.replies
        cmd = first.command
        changed = replace(cmd, order=replace(cmd.order, item="other"))
        for broken in (replace(row, seat=2), replace(row, replies=(first, first)),
                       replace(row, replies=(replace(first, serial=None), second)),
                       replace(row, replies=(replace(first, command=changed), second)),
                       replace(row, replies=(second,)),
                       replace(row, replies=(replace(first, receipt=second.receipt), second))):
            with self.assertRaises(ValueError):
                audit(trace, broken)
