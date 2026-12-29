"""No battle or order execution. Check candidate construction and joint sampling."""
from dataclasses import replace
from unittest import TestCase, skipUnless

import numpy as np

from tests.test_campaign_policy import CONTROL
from tests.test_opening_policy import Rules, fixture, unit

if Rules is not None:
    from sim.model import Contact, Order
    from opening_policy import features
    from opening_policy.choice import Query, choose, replay
    from opening_policy.field import Terrain, field_menu
    from opening_policy.menu import MAX_ACTORS, STOP, Intent, Opening, assignments
    from opening_policy.network import ActorCritic
    from opening_policy.objective import objective
    from opening_policy.treasury import Limit


def troops(n=4, offset=7):
    return tuple(unit(offset+i, "scout", (9. + i % 5, 9. + i // 5)) for i in range(n))


def formation_actor():
    """Fixed weights with a known preference for covering more units. No optimizer."""
    initial = ActorCritic.initial(seed=31, width=3)
    w = {name: np.zeros_like(v) for name, v in initial.weights.items()}
    w["option"][0, -6] = 1.  # scaled count, no dependence on unit numbers
    w["policy"][0] = 100.
    return ActorCritic(3, w)


@skipUnless(Rules is not None, "needs SIM definitions")
class SquadTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def field(self, own, *, visible=(), modes=CONTROL, terrain=None, held=()):
        frame = fixture(own=own, visible=visible)
        frame.modes = modes
        frame.grants = dict.fromkeys(held)
        base = Opening.from_frame(frame, self.rules)
        menu = field_menu(base, frame, self.rules, terrain or Terrain(), {})[0]
        return frame, menu

    def test_only_co_located_and_individually_authorised_actors(self):
        team = (*troops(), unit(12, "scout", (21., 22.)), unit(13, "villager"),
                unit(14, "scout", inside=True))
        enemy = Contact(-5, 2, "archer", (21., 25.), 30, 0, True)
        terrain = Terrain(explore=((16., 9.),), rally=((10., 17.),))
        _, menu = self.field(team, visible=(enemy,), terrain=terrain, held=(8,))
        groups = [a for a in menu.catalog if a.members]
        self.assertEqual({a.actors for a in groups}, {(7, 9), (7, 9, 10)})
        self.assertEqual({(a.verb, a.point) for a in groups},
                         {("guard", None), ("assault", enemy.pos), ("move", (16., 9.)),
                          ("move", (10., 17.))})
        for a in groups:
            self.assertTrue(set(a.singles()) <= set(menu.step().legal))
        _, smaller = self.field(team, modes=dict(tactics="rule", scouting="policy"))
        self.assertFalse(any(a.members for a in smaller.catalog))

    def test_squad_masks_singles_and_overlap_in_both_orders(self):
        frame, menu = self.field(troops(), terrain=Terrain(explore=((25., 10.),)))
        team = next(a for a in menu.catalog if a.verb == "move" and a.actors == (7, 8))
        other = next(a for a in menu.catalog if a.verb == "guard" and a.actors == (7, 8, 9, 10))
        lone = next(a for a in menu.catalog if a.verb == "guard" and a.actors == (8,))
        for first, conflict in ((team, lone), (lone, team), (team, other), (other, team)):
            self.assertIn((conflict, "actor"), menu.step((first,)).blocked)
            with self.assertRaisesRegex(ValueError, "actor"):
                menu.step((first, conflict))
        step = menu.step((team,))
        limit = Limit.from_step(menu, step, {})
        commands = (Order(7, "guard"), Order(8, "guard"), Order(9, "guard"))
        kept, blocked = limit.screen(frame.view, self.rules, commands)
        self.assertEqual(kept, commands[2:])
        self.assertEqual(blocked, ((7, "reserved-actor"), (8, "reserved-actor")))

    def test_bounded_command_count_and_no_blind_advance(self):
        _, menu = self.field(troops(10))
        self.assertFalse(any(a.verb == "assault" for a in menu.catalog))
        big = next(a for a in menu.catalog if len(a.actors) == MAX_ACTORS)
        remaining = next(a for a in menu.catalog if a != STOP and a.actor not in big.actors)
        self.assertIn((remaining, "actor-limit"), menu.step((big,)).blocked)
        self.assertEqual(menu.step((big,)).legal, (STOP,))
        self.assertEqual(len(assignments((big,))), MAX_ACTORS)

    def test_bad_groups_cannot_bypass_single_command_checks(self):
        for members in ((7,), (8, 8), (True,), (0,), list(range(8, 10)), tuple(range(8, 16))):
            with self.assertRaises(ValueError):
                Intent("tactics", 7, "guard", members=members)
        for domain, verb in (("production", "train"), ("upgrade", "research"), ("economy", "gather")):
            with self.assertRaises(ValueError):
                Intent(domain, 7, verb, members=(8,))
        _, menu = self.field(troops())
        group = next(a for a in menu.catalog if a.members)
        forged = replace(menu, catalog=(STOP, group))
        with self.assertRaisesRegex(ValueError, "missing squad member"):
            forged.step((group,))
        with self.assertRaisesRegex(ValueError, "unknown"):
            menu.step((replace(group, members=(999,)),))

    def test_features_distinguish_team_size_and_ignore_handle_values(self):
        def rows(own):
            _, menu = self.field(own)
            by_size = sorted((a for a in menu.catalog if a.actor == own[0].id),
                             key=lambda a: len(a.actors))
            q = Query(menu.step(), "members", (("actor", own[0].id),),
                      tuple(a.members for a in by_size))
            return features.options(q)

        result = rows(troops())
        self.assertEqual(result.shape, (3, features.OPTION))
        np.testing.assert_allclose(result[:, -6], np.array([1, 2, 4]) / MAX_ACTORS)
        np.testing.assert_array_equal(result, rows(troops(offset=301)))

    def test_group_has_one_conditional_choice_and_one_ratio(self):
        _, menu = self.field(troops())
        actor = formation_actor()
        trace = choose(menu, actor.score, seed=567)
        self.assertEqual([a.actors for a in trace.actions], [(7, 8, 9, 10)])
        picks = [p for p in trace.picks if p.field == "members"]
        self.assertEqual(len(picks), 1)
        self.assertEqual(picks[0].options[picks[0].index], (8, 9, 10))
        self.assertEqual(trace, replay(trace, menu, actor.score))
        loss = objective(actor, actor, trace, advantage=1., value_target=1.)
        self.assertEqual(loss.ratio, 1.)
        self.assertTrue(all(np.isfinite(v).all() for v in loss.gradient.values()))
        bad = replace(trace, actions=(replace(trace.actions[0], members=(8,)),))
        with self.assertRaisesRegex(ValueError, "trace mismatch"):
            replay(bad, menu, actor.score)
