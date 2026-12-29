"""Real candidate arbitration, artificial frames, no world or rollout."""
from dataclasses import replace
from unittest import TestCase

from sim import Order
from opening_policy.bridge import Campaign
from opening_policy.field import Terrain
from opening_policy.network import ActorCritic
from tests.test_campaign_survey import GuardedMap, allowed
from tests.test_opening_policy import fixture, unit
from tests.whole_campaign_host import campaign, observations, run


class SurveyHost(TestCase):
    def driver(self, frames, plans, *, tiles=None):
        host = campaign(frames, plans)
        visible = set()
        for seat, row in frames.items():
            visible.update(allowed(row[0], host.players[seat].rules))
        host.game._session.terrain = GuardedMap(40, 40, visible, tiles)
        return Campaign(host.game, host.players, survey=True)

    def test_automatic_house_and_scout_without_template_cells(self):
        own = (*fixture().view.own, unit(7, "scout", (16.5, 15.5)))
        rows = observations({"own": own}, {"own": own})
        script = {0: [(5, "build", "house"), (7, "move", "")]}
        d = self.driver({1: rows}, {1: script})
        records, decisions = run(d)
        first = decisions[1]
        self.assertEqual([(r.action.verb, r.status) for r in first.outcomes],
                         [("build", "accepted"), ("move", "accepted")])
        self.assertEqual(first.outcomes[0].payment, "unknown")
        self.assertEqual(len(records[1].replies), 2)
        session = d.game._session
        self.assertEqual(len(session.calls), 1)
        self.assertCountEqual(session.terrain.reads, session.terrain.approved)
        moves = [a for a in first.trace.opening.catalog if a.verb == "move"]
        self.assertEqual({a.resource for a in moves}, {"explore", "withdraw"})

    def test_sampling_trajectory_does_not_depend_on_the_far_corner(self):
        rows = observations({}, {})
        initial = ActorCritic.initial(seed=12, width=5)

        def drive(symbol):
            d = self.driver({1: rows}, {1: {}}, tiles={(39, 39): symbol})
            d.players[1] = initial.controller(d.players[1].rules, match="fixture",
                                             generation=1, seat=1, seed=33, ttl=20, save_ticks=20)
            _, decisions = run(d)
            self.assertNotIn((39, 39), d.game._session.terrain.reads)
            return decisions[1], d.game._session.calls

        self.assertEqual(drive("."), drive("~"))

    def test_recovery_of_an_earlier_valid_waypoint_after_frontier_moves(self):
        s = unit(7, "scout", (8.5, 8.5))
        moved = replace(s, pos=(30.5, 30.5), order=Order(7, "move"))
        hold = replace(moved, order=Order(7, "guard"))
        frames = observations(*[dict(own=(u,), resources=()) for u in (s, moved, hold, hold)])
        plan = {0: [(7, "move", "")], 2: [(7, "interrupt_pause", "")], 4: [(7, "resume", "")]}
        d = self.driver({1: frames}, {1: plan})
        first, _ = run(d)
        previous = first[1].replies[0].command.order
        for i in (1, 2):
            permitted = allowed(frames[i], d.players[1].rules)
            self.assertNotIn(tuple(int(v) for v in previous.point), permitted)
            d.game._session.terrain = GuardedMap(40, 40, permitted)
            rows, _ = run(d)
        self.assertEqual(previous, rows[1].replies[0].command.order)
        self.assertEqual(len(d.game._session.calls), 3)

    def test_each_seat_has_its_own_sight_and_one_submission(self):
        views = {s: observations({"own": (unit(7, "scout", (x, x)),), "resources": ()},
                                 {"own": (unit(7, "scout", (x, x)),), "resources": ()}, seat=s)
                 for s, x in ((1, 7.5), (2, 32.5))}
        d = self.driver(views, {1: {}, 2: {}})
        _, decisions = run(d)
        choices = []
        for seat, decision in decisions.items():
            valid = allowed(views[seat][0], d.players[seat].rules)
            points = {tuple(int(i) for i in x.point) for x in decision.trace.opening.catalog
                      if x.verb == "move"}
            self.assertTrue(points and points <= valid)
            choices.append(points)
        self.assertTrue(choices[0].isdisjoint(choices[1]))
        self.assertEqual(len(d.game._session.calls), 1)

    def test_ambiguous_or_unreadable_observation_never_sends(self):
        d = self.driver({1: observations({}, {})}, {1: {}})
        with self.assertRaisesRegex(ValueError, "mixed terrain"):
            run(d, terrain={1: Terrain()})
        self.assertFalse(d.game._session.calls)
        d.game._session.terrain = GuardedMap(40, 40, set())
        with self.assertRaises(AssertionError):
            run(d)
        self.assertFalse(d.game._session.calls)
        self.assertTrue(d.failed)
