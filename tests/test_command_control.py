"""Real headless World integration. No game, teacher, model, GPU or network."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from sim import Order, Rules, Slot, World
from sim.economy import audit
from sim.map import Grid
from tools.command_control import CommandControl


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def setUp(self):
        self.world = World(Grid.plain(40, 24), [
            Slot(2, team=8, age=3, stock=(250, 0, 100, 0)),
            Slot(6, team=8), Slot(15)
        ], rules=self.rules)
        self.bus = CommandControl(self.world)
        self.tc = self.world.spawn(2, "town_center", (6, 8))
        self.knight = self.world.spawn(2, "knight", (11, 8))
        self.ram = self.world.spawn(2, "ram", (12, 9))
        self.ally = self.world.spawn(6, "knight", (14, 13))
        self.enemy = self.world.spawn(15, "villager", (15, 8))
        self.charge = Order(self.knight, "attack", self.world.contact_id(2, self.enemy))
        self.train = Order(self.tc, "train", item="villager")
        self.addCleanup(audit, self.world)

    def squad(self, *actors, ttl=20):
        return self.bus.grant(2, "tactics", actors or [self.knight], kind="squad", ttl=ttl)

    def queue(self, ttl=20):
        return self.bus.grant(2, "production", [self.tc], kind="queue", ttl=ttl)

    def send(self, lease, *orders, seq=1):
        self.bus.send(lease, seq, orders, observed_tick=self.world.tick)

    def test_atomic_claims_no_slot_or_cross_kind_escape(self):
        first = self.squad(self.ram)
        for actors in ([self.knight, self.ram], [self.knight, self.ally], [self.enemy],
                       [self.tc], [self.knight, self.knight]):
            self.assertRaises(ValueError, self.squad, *actors)
        self.assertIsNone(self.bus.owner(2, self.knight))
        self.assertIs(first, self.bus.owner(2, self.ram))
        self.assertRaises(ValueError, self.bus.grant, 2, "bad", [self.knight], kind="queue", ttl=2)
        self.assertRaises(ValueError, self.bus.grant, 3, "bad", [self.knight], kind="squad", ttl=2)
        self.assertRaises(ValueError, self.queue, 0)
        q = self.queue()
        self.assertRaises(ValueError, self.queue)
        self.assertRaises(ValueError, self.send, q, Order(self.tc, "guard"))
        self.assertRaises(ValueError, self.send, first, Order(self.ram, "cancel"))
        self.assertRaises(ValueError, self.send, first, self.charge)
        self.assertRaises(ValueError, self.send, first, Order(self.ram, "guard"), Order(self.ram, "guard"))
        self.assertRaises(ValueError, self.send, replace(q), self.train)
        self.assertRaises(ValueError, self.send, first, Order(self.ram, "move", point=[3, 4]))

    def test_replies_correlated_by_slot_actor_and_ticket(self):
        enemy = self.bus.grant(15, "tactics", [self.enemy], kind="squad", ttl=4)
        group, queue = self.squad(self.ram, self.knight), self.queue()
        self.send(enemy, Order(self.enemy, "move", point=(19, 9)))
        self.send(group, self.charge, Order(self.ram, "move", point=(14, 9)), seq=73)
        self.send(queue, self.train)
        result = self.bus.step()
        self.assertEqual(len(result), 4)
        self.assertTrue(all(r.status == "accepted" for r in result))
        self.assertEqual({r.order.actor for r in result if r.sequence == 73}, set(group.actors))
        self.assertEqual(self.world.counts["accepted"], 4)
        self.assertEqual(self.world.counts["trained"], 0)
        self.assertEqual(self.world.observe(2).stock[0], 200)
        self.assertRaises(ValueError, self.send, group, self.charge)
        self.assertRaises(ValueError, self.send, queue, self.train)
        self.assertRaises(ValueError, self.bus.send, queue, 2, [self.train], observed_tick=0)
        self.assertEqual(self.bus.step(), ())

    def test_revoke_and_reacquire_reject_old_generation(self):
        old = self.squad()
        self.send(old, self.charge)
        self.bus.revoke(old)
        self.assertRaises(ValueError, self.send, old, self.charge)
        self.assertRaises(ValueError, self.squad)
        replies = self.bus.step()
        self.assertEqual([r.status for r in replies], ["revoked", "cancelled", "accepted", "released"])
        self.assertEqual(replies[1].order, self.charge)
        self.assertEqual(replies[2].sequence, 0)
        self.assertEqual(self.world.units[self.knight].order.verb, "guard")
        fresh = self.squad()
        self.assertGreater(fresh.id, old.id)
        self.assertRaises(ValueError, self.send, old, self.charge, seq=99)
        self.assertRaises(ValueError, self.bus.revoke, old)
        self.send(fresh, self.charge)
        self.bus.flush()
        self.assertRaises(ValueError, self.bus.flush)
        actor = next(u for u in self.world.observe(2).own if u.id == self.knight)
        self.assertEqual(actor.order, self.charge)
        self.assertEqual(self.world.units[self.knight].order.target, self.enemy)

    def test_timeout_stops_pursuit_and_keeps_paid_production(self):
        squad, queue = self.squad(ttl=1), self.queue(ttl=1)
        self.send(squad, self.charge)
        self.send(queue, self.train)
        self.bus.step()
        position = self.world.units[self.knight].pos
        self.assertGreater(position[0], 11)
        self.assertRaises(ValueError, self.send, squad, self.charge, seq=2)
        expiry = self.bus.step()
        self.assertEqual([r.reason for r in expiry if r.status == "revoked"], ["timeout"] * 2)
        self.assertIsNone(self.bus.owner(2, self.tc))
        self.assertIn("preserve_queue", [r.reason for r in expiry])
        self.assertEqual(self.world.units[self.knight].pos, position)
        self.world.advance(until=26)
        self.assertEqual(self.world.units[self.knight].pos, position)
        self.assertEqual(self.world.counts["trained"], 1)
        self.assertEqual(self.world.observe(2).stock[0], 200)

    def test_explicit_cancel_is_not_revoke(self):
        q = self.queue()
        self.send(q, self.train)
        self.bus.step()
        self.send(q, Order(self.tc, "cancel"), seq=2)
        self.assertEqual(self.bus.step()[0].status, "accepted")
        self.assertEqual(self.world.observe(2).stock[0], 250)
        self.assertEqual(self.world.counts["cancelled"], 1)
        self.send(q, self.train, seq=3)
        self.bus.revoke(q)
        self.bus.step()
        self.assertEqual(self.world.counts["queued"], 1)
        self.assertEqual(self.world.counts["cancelled"], 1)

    def test_queued_cancel_will_not_hit_another_job(self):
        q = self.queue()
        self.send(q, self.train)
        self.bus.step()
        self.send(q, self.train, seq=2)
        self.bus.step()
        self.send(q, Order(self.tc, "cancel"), seq=3)
        self.world.issue({2: [Order(self.tc, "cancel")]})  # deliberate external interference
        replies = self.bus.step()
        self.assertEqual(replies[0].reason, "queue_changed")
        self.assertEqual(self.world.counts["cancelled"], 1)
        self.assertEqual(len(self.world.units[self.tc].queue), 1)

    def test_missed_tick_or_dispatch_overwrite_fails_closed(self):
        group, queue = self.squad(), self.queue()
        self.send(queue, self.train)
        self.world.step()  # skipped the decision tick
        self.assertEqual(self.bus.step()[0].reason, "stale_command")
        self.assertEqual(self.world.counts["queued"], 0)
        self.send(group, self.charge)
        self.bus.step()
        self.world.issue({2: [Order(self.knight, "move", point=(24, 10))]})
        replies = self.bus.step()
        self.assertEqual(replies[0].reason, "control_lost")
        self.assertEqual(self.world.units[self.knight].order.verb, "guard")

    def test_one_unavailable_actor_retires_whole_squad(self):
        group = self.squad(self.ram, self.knight)
        self.send(group, self.charge, Order(self.ram, "guard"))
        self.world.kill(self.world.units[self.ram], 0)
        result = self.bus.step()
        self.assertEqual(result[0].reason, "actor_lost")
        self.assertEqual(sum(r.status == "cancelled" for r in result), 2)
        self.assertEqual(self.world.counts["accepted"], 1)
        self.assertEqual(self.world.units[self.knight].order.verb, "guard")

    def test_partial_rejection_returns_real_reason_and_blocks_handover(self):
        group = self.squad(self.ram, self.knight)
        self.send(group, self.charge, Order(self.ram, "attack", self.ally))
        replies = self.bus.step()
        self.assertEqual([(r.status, r.reason) for r in replies], [
            ("accepted", ""), ("rejected", "no_visible_enemy"), ("revoked", "dispatch_failed")])
        self.assertRaises(ValueError, self.squad)
        self.assertRaises(ValueError, self.send, group, self.charge, Order(self.ram, "guard"), seq=2)
        self.bus.step()
        self.assertTrue(all(self.world.units[a].order.verb == "guard" for a in group.actors))
        self.assertTrue(all(self.bus.owner(2, a) is None for a in group.actors))

    def test_lost_queue_receipt_cannot_double_spend(self):
        q = self.queue()
        self.send(q, self.train)
        issue = self.world.issue
        with patch.object(self.world, "issue", side_effect=lambda orders: issue(orders)[:0]):
            replies = self.bus.step()
        self.assertEqual((replies[0].status, replies[0].reason), ("unknown", "missing_reply"))
        self.assertRaises(ValueError, self.send, q, self.train, seq=2)
        self.bus.step()
        self.assertEqual(self.world.counts["queued"], 1)
        self.assertEqual(self.world.observe(2).stock[0], 200)
        self.assertIsNone(self.bus.owner(2, self.tc))

    def test_transport_timeout_after_commit_never_replays(self):
        q = self.queue()
        self.send(q, self.train)
        issue = self.world.issue

        def timed_out(batch):
            issue(batch)
            raise TimeoutError("reply unavailable")

        with patch.object(self.world, "issue", side_effect=timed_out):
            results = self.bus.step()
        self.assertEqual(results[0].reason, "reply_timeout")
        self.assertEqual(self.bus.step()[0].reason, "preserve_queue")
        self.assertEqual(self.world.counts["queued"], 1)
        self.assertEqual(self.world.observe(2).stock[0], 200)

    def test_research_and_recruitment_share_one_producer(self):
        barracks = self.world.spawn(2, "barracks", (7.5, 16.5))
        q = self.bus.grant(2, "upgrades", [barracks], kind="queue", ttl=5)
        self.assertRaises(ValueError, self.bus.grant, 2, "army", [barracks], kind="queue", ttl=2)
        self.send(q, Order(barracks, "research", item="pikes"))
        self.assertEqual(self.bus.step()[0].status, "accepted")
        self.send(q, Order(barracks, "train", item="militia"), seq=2)
        result = self.bus.step()
        self.assertEqual((result[0].status, result[0].reason), ("rejected", "resources"))
        self.bus.step()
        self.assertEqual(self.world.counts["queued"], 1)
        self.world.advance(until=36)
        self.assertIn("pikes", self.world.observe(2).techs)
        self.assertEqual(self.world.counts["trained"], 0)

    def test_normal_completion_does_not_revoke_a_live_lease(self):
        squad, queue = self.squad(ttl=125), self.queue(ttl=125)
        self.send(squad, Order(self.knight, "move", point=(11.5, 8)))
        self.send(queue, self.train)
        self.bus.step()
        for _ in range(100):
            self.assertEqual(self.bus.step(), ())
        self.assertEqual(self.world.counts["trained"], 1)
        self.assertEqual(self.world.units[self.knight].order.verb, "idle")
        self.send(squad, self.charge, seq=2)
        self.send(queue, self.train, seq=2)
        self.assertEqual([r.status for r in self.bus.step()], ["accepted", "accepted"])

    def test_ambiguous_guard_ack_retains_authority_and_retries_only_guard(self):
        group = self.squad()
        self.bus.revoke(group)
        stale = (2, self.knight, "")
        with patch.object(self.world, "issue", return_value=(stale, stale)):
            self.assertIn("duplicate_reply", [r.reason for r in self.bus.step()])
        self.assertRaises(ValueError, self.squad)
        with patch.object(self.world, "issue", return_value=(stale,)):
            self.assertIn("inconsistent_reply", [r.reason for r in self.bus.step()])
        self.assertIs(self.bus.owner(2, self.knight), group)
        result = self.bus.step()
        self.assertEqual([r.status for r in result], ["accepted", "released"])
        self.assertEqual(self.world.counts["accepted"], 1)


if __name__ == "__main__":
    unittest.main()
