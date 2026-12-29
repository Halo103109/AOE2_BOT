"""Temporary tasks on prescribed snapshots. No Session, World, fit or game."""
from dataclasses import replace
from unittest import TestCase

from sim import Order
from sim.model import Contact
from opening_policy.archive import _check_execution
from opening_policy.campaign import CampaignPolicy
from opening_policy.field import Terrain
from opening_policy.menu import STOP
from tests.test_opening_policy import fixture, unit
from tests.whole_campaign_host import campaign, observations, run


def policy(frames, script, *, enabled=True, ttl=24):
    d = campaign({1: frames}, {1: {}})

    def score(q):
        plan = script.get(q.step.state.tick)
        selected = STOP
        if plan and not q.step.prefix:
            matches = [a for a in q.step.legal if
                       (a.actor, a.verb, a.target, a.point, a.members) == plan]
            if len(matches) != 1:
                raise AssertionError((plan, q.step.state.tick, len(matches)))
            selected = matches[0]
        return [100. if x == getattr(selected, q.field) else -100. for x in q.options]

    d.players[1] = CampaignPolicy(d.players[1].rules, match="fixture", generation=1,
                                  seat=1, seed=7, version="script", score=score,
                                  critic=lambda _: 0., greedy=True, diversions=enabled,
                                  ttl=ttl, save_ticks=12)
    return d


def act(actor, verb, target=0, point=None, members=()):
    return actor, verb, target, point, members


def gather_frames():
    own = fixture().view.own
    resources = (*fixture().view.resources, (-2, "food", (11.5, 12.5), 100, "land", 0),
                 (-3, "food", (20.5, 12.5), 100, "land", 0),
                 (-4, "stone", (20.5, 10.5), 0, "land", 0))

    def frame(target):
        new = tuple(replace(u, order=Order(5, "gather", target)) if target and u.id == 5
                    else u for u in own)
        return dict(own=new, resources=resources)

    return observations(*(frame(i) for i in (0, -1, 0, -2, 0, -1)))


GATHER = {0: act(5, "gather", -1), 2: act(5, "interrupt_pause"), 4: act(5, "resume", -2),
          6: act(5, "interrupt_pause"), 8: act(5, "resume")}


class TemporaryTask(TestCase):
    def test_wood_food_wood_with_new_authority_each_time(self):
        d = policy(gather_frames(), GATHER)
        turns = tuple(run(d) for _ in range(5))
        rows = [records[1].replies[0] for records, _ in turns]
        outcomes = [choices[1].outcomes[0] for _, choices in turns]
        for _, decisions in turns:
            _check_execution(decisions[1], ())
        self.assertEqual([(r.command.order.verb, r.command.order.target) for r in rows],
                         [("gather", -1), ("idle", 0), ("gather", -2), ("idle", 0), ("gather", -1)])
        self.assertEqual([o.status for o in outcomes],
                         ["accepted", "paused", "diverted", "paused", "resumed"])
        self.assertEqual(len({r.command.grant.lease.lease_id for r in rows}), 1)
        self.assertEqual(len({r.command.sequence for r in rows}), 5)
        pending = turns[2][1][1]
        targets = [a.target for a in pending.trace.opening.catalog if a.diversion]
        self.assertEqual(targets, [-2])
        later = turns[4][1][1]
        self.assertFalse(any(a.diversion for a in later.trace.opening.catalog))
        self.assertEqual(later.trace.opening.state.tasks[0][9:], ("wood", -1, None, "food", -2, None))
        self.assertIsNone(d.players[1]._tasks[5].detour)
        self.assertEqual(len(d.game._session.calls), 5)

    def test_depleted_or_reused_resource_never_resumes(self):
        for loss in ("depleted", "retyped", "relocated"):
            f = list(gather_frames())
            old = f[3].resources[0]
            changed = (old[0], "stone" if loss == "retyped" else old[1],
                       (17., 12.) if loss == "relocated" else old[2],
                       0 if loss == "depleted" else old[3], *old[4:])
            f[3] = replace(f[3], resources=(changed, *f[3].resources[1:]))
            d = policy(f, {k: v for k, v in GATHER.items() if k <= 6})
            for _ in range(3):
                run(d)
            for index in range(2):
                _, rows = run(d)
                if index == 0:
                    self.assertEqual(rows[1].outcomes[0].status, "paused")
                menu = rows[1].trace.opening
                self.assertTrue(menu.state.tasks[0][7])
                self.assertFalse(any(a.verb == "resume" for a in menu.catalog))

    def test_gate_disabled_and_stale_destination_rejected(self):
        for enabled in (False, True):
            f = list(gather_frames())
            if enabled:
                f[2] = replace(f[2], resources=fixture().view.resources)
            d = policy(f, {k: v for k, v in GATHER.items() if k < 4}, enabled=enabled)
            run(d)
            run(d)
            _, choices = run(d)
            menu = choices[1].trace.opening
            self.assertFalse(any(a.diversion for a in menu.catalog))
            self.assertTrue(any(a.verb == "resume" for a in menu.catalog))

    def test_two_scouts_divert_together_and_resume_original_target(self):
        goal, safe = (27.5, 9.5), (9.5, 9.5)
        terrain = Terrain(explore=(goal,), rally=(safe,))
        squad = (unit(7, "scout", (17.5, 9.5)), unit(8, "scout", (18.5, 9.5)))
        threat = Contact(-45, 2, "archer", (24.5, 9.5), 25, 4, True)

        def frame(point, danger=False):
            units = tuple(replace(u, order=Order(u.id, "move", point=point)) for u in squad) if point else squad
            return dict(own=units, visible=(threat,) if danger else ())

        frames = observations(frame(None), frame(goal), frame(None, True), frame(safe),
                              frame(None), frame(goal))
        script = {0: act(7, "move", point=goal, members=(8,)), 2: act(7, "interrupt_pause", members=(8,)),
                  4: act(7, "resume", point=safe, members=(8,)), 6: act(7, "interrupt_pause", members=(8,)),
                  8: act(7, "resume", members=(8,))}
        d = policy(frames, script)
        turns = [run(d, terrain={1: terrain}) for _ in range(5)]
        third = turns[2][1][1]
        self.assertFalse(any(a.verb == "resume" and not a.diversion for a in third.trace.opening.catalog))
        self.assertEqual([x.status for x in third.by_intent()[0]], ["diverted", "diverted"])
        self.assertEqual(len(third.trace.actions), 1)
        for t, expected in ((0, goal), (2, safe), (4, goal)):
            replies = turns[t][0][1].replies
            self.assertEqual([r.command.order.point for r in replies], [expected, expected])
            _check_execution(turns[t][1][1], ())

    def test_no_unsafe_alternate_or_stale_grant(self):
        unit7 = unit(7, "scout", (17.5, 9.5))
        goal, fallback = (27.5, 9.5), (8.5, 9.5)
        threat = Contact(-2, 2, "archer", (11.5, 9.5), 10, 4, True)
        terrain = Terrain(explore=(goal,), rally=(fallback,))
        active = replace(unit7, order=Order(7, "move", point=goal))
        for ttl in (4, 22):
            rows = observations(dict(own=(unit7,)), dict(own=(active,)),
                                dict(own=(unit7,), visible=(threat,)), dict(own=(unit7,)))
            d = policy(rows, {0: act(7, "move", point=goal), 2: act(7, "interrupt_pause")}, ttl=ttl)
            for _ in range(3):
                _, decisions = run(d, terrain={1: terrain})
            self.assertFalse(any(a.diversion for a in decisions[1].trace.opening.catalog))

    def test_cold_network_samples_both_paths_and_preserves_the_record(self):
        from tempfile import TemporaryDirectory
        from opening_policy.archive import Registration, publish, restore
        from opening_policy.batch import Episode
        from opening_policy.choice import ratio
        from opening_policy.comparison import Conditions, Fixture
        from opening_policy.features import VERSION
        from opening_policy.network import ActorCritic
        from tests.whole_settlement_host import close, receipts
        # These seeds were selected to cover the two branches in a deterministic
        # fixture. They cannot be used to estimate a preference or win rate.
        a = ActorCritic.initial(seed=13, width=4)
        frames = tuple(replace(f, own=tuple(u for u in f.own if u.id == 5)) for f in gather_frames())

        def sample(seed, count):
            d = campaign({1: frames}, {1: {}})
            d.players[1] = a.controller(d.players[1].rules, match="fixture", generation=1,
                                        seat=1, seed=seed, ttl=24, save_ticks=12, diversions=True)
            turns = [run(d) for _ in range(count)]
            log = sum(map(receipts, turns), ())
            decisions = close(d, turns, log)[1]
            for row in decisions:
                self.assertEqual(ratio(row.trace, row.trace.opening, a.score), 1.)
            return decisions

        original = sample(6, 3)
        alternate = sample(6522, 5)
        self.assertEqual(original[2].trace.opening, alternate[2].trace.opening)
        self.assertEqual([r.outcomes[0].status for r in alternate],
                         ["accepted", "paused", "diverted", "paused", "resumed"])
        self.assertEqual(original[2].outcomes[0].status, "resumed")
        picks = [next(p for p in seq[2].trace.picks if p.field == "target")
                 for seq in (original, alternate)]
        self.assertEqual([p.options[p.index] for p in picks], [0, -2])
        self.assertEqual(picks[0].log_probs, picks[1].log_probs)
        self.assertNotEqual(*picks[0].log_probs)

        reg = Registration("test-only", "fixture", Fixture("A", "map", "fixed", False, 6522),
                           Conditions("fixed", "rules", "book", "temporary-1", "mixed",
                                      VERSION, "sample", 10, 1), a.version, 1, ())
        ep = Episode("A", "train", "unresolved", 10, alternate)
        with TemporaryDirectory() as folder:
            seal = publish(folder, reg, a, ep)
            self.assertEqual(restore(folder, reg, a, expected=seal), ep)
        changed = replace(alternate[2].executions[0], domain="scouting", verb="move")
        with self.assertRaisesRegex(ValueError, "execution mismatch"):
            _check_execution(replace(alternate[2], executions=(changed,)), ())

    def test_rejected_diversion_is_not_reported_as_a_resume_or_retried(self):
        d = policy(gather_frames(), GATHER)
        d.game._session.reject.add((4, 1, 5))
        run(d)
        run(d)
        with self.assertRaisesRegex(ValueError, "transition not executed"):
            run(d)
        with self.assertRaisesRegex(ValueError, "invalidated"):
            run(d)
        self.assertTrue(d.failed)
        self.assertEqual(len(d.game._session.calls), 3)

    def test_raid_defense_and_return_require_current_evidence(self):
        tc = unit(1, "town_center", (10., 10.))
        soldier = unit(7, "scout", (24., 10.))
        goal, alarm = (27.5, 10.), (13.5, 10.)
        script = {0: act(7, "assault", point=goal), 2: act(7, "interrupt_pause"),
                  4: act(7, "resume", point=alarm), 6: act(7, "interrupt_pause")}
        raid = Contact(-1, 2, "archer", goal, 25, 0, True)
        danger = Contact(-2, 2, "archer", alarm, 25, 4, True)
        distant = Contact(-3, 2, "archer", (24., 12.), 25, 4, True)
        friend = Contact(-4, 3, "archer", (11.5, 10.), 25, 4, True)

        def frame(tick, order=None, *, visible=True, alive=True):
            contacts = (replace(raid, tick=tick, hp=25 if alive else 0),) if visible else ()
            if tick == 4:
                contacts += (danger, distant, friend)
            # Earlier sightings remain in memory, but are ineligible for a new defense.
            memory = () if visible else (replace(raid, tick=6),)
            u = replace(soldier, order=Order(7, "assault", point=order)) if order else soldier
            return dict(own=(tc, u), visible=contacts, allies=(3,), memory=memory)

        for visible, alive in ((False, True), (True, False), (True, True)):
            frames = observations(frame(0), frame(2, goal), frame(4), frame(6, alarm),
                                  frame(8, visible=visible, alive=alive), frame(10))
            plan = dict(script)
            if visible and alive:
                plan[8] = act(7, "resume")
            d = policy(frames, plan)
            turns = [run(d) for _ in range(5)]
            orders, decisions = turns[2]
            defense = decisions[1]
            alts = [a for a in defense.trace.opening.catalog if a.diversion]
            self.assertEqual([(a.point, a.resource) for a in alts], [(alarm, "defend")])
            self.assertEqual(orders[1].replies[0].command.order, Order(7, "assault", point=alarm))
            self.assertEqual(defense.outcomes[0].status, "diverted")
            _check_execution(defense, ())
            if visible and alive:
                self.assertEqual(turns[4][0][1].replies[0].command.order, Order(7, "assault", point=goal))
            else:
                self.assertFalse(turns[4][0][1].replies)
                self.assertFalse(any(a.verb == "resume" for a in turns[4][1][1].trace.opening.catalog))
