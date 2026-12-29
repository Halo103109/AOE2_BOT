"""Mathematical and identity tests only. No training, world or parameter update."""
from dataclasses import replace
from hashlib import sha256
import json
from unittest import TestCase, skipUnless

import numpy as np

from tests.test_opening_policy import CELLS, Rules, fixture, unit

if Rules is not None:
    from sim.model import Contact, Order
    from opening_policy import features
    from opening_policy.choice import choose
    from opening_policy.field import Terrain, field_menu
    from opening_policy.menu import Opening, STOP
    from opening_policy.network import ActorCritic
    from opening_policy.objective import objective, verify_behavior
    from opening_policy.treasury import budget_menu
    from tests.test_campaign_policy import CONTROL


@skipUnless(Rules is not None, "requires SIM definitions")
class NetworkTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.menu = Opening.from_frame(fixture(), cls.rules, buildable=CELLS)
        cls.actor = ActorCritic.initial(seed=42, width=8)
        cls.alternative = ActorCritic.initial(seed=924, width=8)

    def sample(self, seed, menu=None):
        return choose(menu or self.menu, self.actor.score, seed=seed, temperature=.72)

    def test_frozen_export_rejects_unknown_schema_mutation_and_wrong_identity(self):
        raw = self.actor.export()
        restored = ActorCritic.restore(raw, expected=self.actor.version)
        self.assertEqual(restored.export(), raw)
        self.assertEqual(self.actor.version, ActorCritic.initial(seed=42, width=8).version)
        self.assertEqual(choose(self.menu, restored.score, seed=1, temperature=.72), self.sample(1))
        with self.assertRaises(ValueError):
            self.actor.weights["encoder"].setflags(write=True)
        with self.assertRaises(ValueError):
            ActorCritic.restore(raw, expected=self.alternative.version)
        for field, value in (("schema", "production"), ("view", "campaign-view-1"),
                             ("view", "other"), ("width", True)):
            body = json.loads(raw)
            body[field] = value
            bad = json.dumps(body).encode()
            with self.assertRaises(ValueError):
                ActorCritic.restore(bad, expected=sha256(bad).hexdigest())

    def test_joint_gradient_by_two_sided_differences(self):
        trace = self.sample(2)
        self.assertEqual(len(trace.actions), 3)
        settings = dict(advantage=.83, value_target=-.24, entropy=.04, critic=.37)
        actor = self.alternative
        result = objective(actor, self.actor, trace, **settings)
        self.assertFalse(result.clipped)
        self.assertGreater(result.entropy, 0.)
        # Check a large nonzero coordinate in every tensor plus two dense directions.
        rng = np.random.default_rng(132)
        for name, g in result.gradient.items():
            self.assertGreater(np.max(abs(g)), 1e-7)
            single = np.zeros_like(g)
            single.flat[np.argmax(abs(g))] = 1.
            for direction in (single, rng.normal(size=g.shape), rng.normal(size=g.shape)):
                direction /= np.linalg.norm(direction)

                def loss(delta):
                    weights = dict(actor.weights)
                    weights[name] = weights[name] + delta * direction
                    probe = ActorCritic(actor.width, weights)
                    return objective(probe, self.actor, trace, **settings).loss

                step = 2e-5
                numerical = (loss(step) - loss(-step))/(2 * step)
                self.assertAlmostEqual(numerical, float((g*direction).sum()), delta=2e-8,
                                       msg=name)

    def test_clipping_in_both_directions_and_unclipped_opposite(self):
        for seed, advantage in ((0, -1.), (1, 1.)):
            trace = self.sample(seed)
            settings = dict(critic=0., entropy=0., value_target=.3)
            clipped = objective(self.alternative, self.actor, trace, advantage=advantage, **settings)
            self.assertTrue(clipped.clipped)
            self.assertTrue(all(not np.any(g) for g in clipped.gradient.values()))
            reverse = objective(self.alternative, self.actor, trace, advantage=-advantage, **settings)
            self.assertFalse(reverse.clipped)
            self.assertGreater(np.linalg.norm(reverse.gradient["policy"]), 0.)

    def test_forced_step_trains_no_actor_and_greedy_is_rejected(self):
        forced = self.sample(0, replace(self.menu, catalog=(STOP,)))
        result = objective(self.actor, self.actor, forced, advantage=10., value_target=-1.)
        self.assertEqual(result.ratio, 1.)
        self.assertEqual(result.entropy, 0.)
        self.assertFalse(any(np.any(result.gradient[k]) for k in ("option", "joint", "policy")))
        self.assertGreater(np.linalg.norm(result.gradient["critic"]), 0.)
        evaluation = choose(self.menu, self.actor.score, seed=0, greedy=True)
        with self.assertRaisesRegex(ValueError, "greedy"):
            verify_behavior(self.actor, evaluation)

    def test_same_weights_ratio_and_pre_action_value(self):
        values, counts = set(), set()
        for seed in range(20):
            trace = self.sample(seed)
            result = objective(self.actor, self.actor, trace, advantage=.2, value_target=.3)
            self.assertEqual(result.ratio, 1.)
            self.assertEqual(result.value, self.actor.critic(self.menu.step()))
            counts.add(len(trace.actions))
            values.add(result.value)
            if trace.actions:
                with self.assertRaisesRegex(ValueError, "precede"):
                    self.actor.critic(self.menu.step(trace.actions))
        self.assertEqual(len(values), 1)
        self.assertTrue({0, 3} <= counts)
        with self.assertRaisesRegex(ValueError, "distribution changed"):
            verify_behavior(self.alternative, self.sample(1))

    def test_semantic_features_ignore_handles_and_hidden_orders(self):
        frame = fixture()
        spy = unit(7, "scout", (17.5, 8.5), order=Order(7, "move", point=(71., 45.)))
        frame.modes = CONTROL
        frame.view = replace(frame.view, own=(*frame.view.own, spy),
                             visible=(Contact(-8, 2, "archer", (24., 12.), 30, 0, True),))

        def features_of_view(frame):
            base = Opening.from_frame(frame, self.rules, buildable=CELLS)
            base = field_menu(base, frame, self.rules, Terrain(explore=((23., 12.),)), {})[0]
            menu = budget_menu(base, frame.modes, None, duration=40)[0]
            rows = [features.context(menu.step())]

            def score(q):
                rows.append(features.options(q))
                return self.actor.score(q)

            choose(menu, score, seed=1)
            return rows

        first = features_of_view(frame)
        units = tuple(replace(u, id=u.id+200, order=replace(u.order, actor=u.id+200,
                             point=(58., 19.) if u.id == 7 else None)) for u in frame.view.own)
        frame.view = replace(frame.view, own=units)
        second = features_of_view(frame)
        self.assertEqual(first[0].shape, (features.CONTEXT,))
        for x, y in zip(first, second, strict=True):
            np.testing.assert_array_equal(x, y)
            if x.ndim == 2:
                self.assertEqual(x.shape[1], features.OPTION)

    def episode(self, key="one", family="A", target="win", count=2):
        from opening_policy.audit import Outcome
        from opening_policy.batch import Episode
        from opening_policy.campaign import Decision
        from opening_policy.credit import Wake
        rows, history = [], ()
        for i in range(count):
            frame = fixture(tick=i * 3)
            frame.beat.match_id = key
            frame.modes = dict(economy="policy")
            base = Opening.from_frame(frame, self.rules)
            menu = replace(base, state=replace(base.state, history=history))
            trace = self.sample(i, menu)
            outcomes = tuple(Outcome(a, "accepted", "free") for a in trace.actions)
            w = Wake.from_trace(trace, policy=self.actor.version, critic=self.actor.critic(menu.step()))
            rows.append(Decision(trace, outcomes, w, None, "", (), 3))
            s = menu.state
            history = (*history[-3:], (s.tick, s.stock, s.population, 0,
                                       tuple((a.domain, a.verb, a.item) for a in trace.actions)))
        return Episode(family, "train", target, 3*count, tuple(rows))

    def batch(self, episodes, *, roster=None, held_out=("Z",)):
        from opening_policy.batch import inspect_batch
        from opening_policy.credit import CLOCK
        if roster is None:
            roster = {e.decisions[0].wake.match: e.family for e in episodes}
        return inspect_batch(self.actor, self.actor, episodes, roster=roster,
                             held_out=held_out, schedule=CLOCK)

    def test_family_weights_independent_of_episode_count_and_length(self):
        a = self.episode("one", "A", "win", 3)
        b = self.episode("two", "A", "draw", 5)
        c = self.episode("three", "B", "loss", 2)
        u = self.episode("four", "C", "unresolved", 4)
        summary = self.batch([u, c, a, b])
        self.assertEqual((summary.matches, summary.unresolved, summary.wakes,
                          summary.included_families), (4, 1, 10, ("A", "B")))
        sa, sb, sc = (self.batch([ep]) for ep in (a, b, c))
        self.assertAlmostEqual(summary.loss, .25*sa.loss + .25*sb.loss + .5*sc.loss)
        for k, g in summary.gradient.items():
            np.testing.assert_allclose(g, .25*sa.gradient[k] + .25*sb.gradient[k] + .5*sc.gradient[k],
                                       rtol=1e-11, atol=1e-12)
        self.assertIsNone(self.batch([u]).gradient)

    def test_missing_evidence_clock_partition_and_duplicate_matches(self):
        ep = self.episode()
        first, second = ep.decisions
        self.assertTrue(first.outcomes)
        bad = (replace(first, outcomes=()), replace(first, ticks=4),
               replace(first, wake=replace(first.wake, critic=2.)),
               replace(first, wake=replace(first.wake, policy="foreign")))
        for row in bad:
            with self.assertRaises(ValueError):
                self.batch([replace(ep, decisions=(row, second))])
        for episodes in ([ep, ep], [replace(ep, split="dev")], [replace(ep, stop_tick=7)]):
            with self.assertRaises(ValueError):
                self.batch(episodes)
        with self.assertRaisesRegex(ValueError, "roster"):
            self.batch([ep], roster={"one": "A", "another": "B"})
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.batch([ep], held_out=("A",))

    def test_production_approval_without_payment_is_ineligible(self):
        from opening_policy.audit import Outcome
        from opening_policy.batch import Episode
        from opening_policy.campaign import Decision
        from opening_policy.credit import Wake
        trace = self.sample(0)
        self.assertTrue(any(a.verb == "research" for a in trace.actions))
        w = Wake.from_trace(trace, policy=self.actor.version, critic=self.actor.critic(self.menu.step()))
        d = Decision(trace, tuple(Outcome(a, "accepted") for a in trace.actions), w, None, "", (), 3)
        with self.assertRaisesRegex(ValueError, "unverified payment"):
            self.batch([Episode("A", "train", "win", 3, (d,))])
