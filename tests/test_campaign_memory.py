"""Finite differences and frozen seat-visible traces. No game or fit."""
from dataclasses import replace
from hashlib import sha256
import json
from unittest import TestCase, skipUnless

import numpy as np

from tests.test_opening_policy import Rules, fixture

if Rules is not None:
    from opening_policy.audit import Outcome
    from opening_policy.batch import Episode, inspect_batch
    from opening_policy.campaign import Decision
    from opening_policy.choice import choose
    from opening_policy.credit import CLOCK, Wake, review
    from opening_policy.memory import INPUT, Recurrent, observation, sequence
    from opening_policy.menu import Opening, STOP
    from opening_policy.network import ActorCritic


@skipUnless(Rules is not None, "requires SIM definitions")
class MemoryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        base = ActorCritic.initial(seed=14, width=5)
        cls.actor = Recurrent.attach(base, seed=43)
        cls.other = Recurrent.attach(base, seed=76)

    def episode(self, *, n=6, food=100, forced=False, target="win", seat=1):
        history, rows = (), []
        h = self.actor.zero()
        for i in range(n):
            frame = fixture(tick=3*i, stock=(food if not i else 200, 180, 60, 20), owner=seat)
            frame.modes = dict(economy="policy")
            m = Opening.from_frame(frame, self.rules)
            m = replace(m, state=replace(m.state, history=history))
            if forced and i+1 < n:
                m = replace(m, catalog=(STOP,))
            bound = self.actor.bind(h)
            value = bound.critic(m.step())
            trace = choose(m, bound.score, seed=13+i)
            wake = Wake.from_trace(trace, policy=self.actor.version, critic=value)
            outcomes = tuple(Outcome(a, "accepted", "free") for a in trace.actions)
            after, _ = self.actor.advance(h, trace)
            rows.append(Decision(trace, outcomes, wake, None, "", (), 3,
                                 memory=tuple(map(float, h)), memory_after=tuple(map(float, after))))
            s = m.state
            history = (*history[-3:], (s.tick, s.stock, s.population, 0,
                                       tuple((a.domain, a.verb, a.item) for a in trace.actions)))
            h = after
        ep = Episode("A", "train", target, 3*n, tuple(rows))
        labels = review([r.wake for r in rows], target=target, stop_tick=ep.stop_tick, schedule=CLOCK)
        return ep, labels.rows

    def batch(self, ep, actor=None, **options):
        return inspect_batch(actor or self.actor, self.actor, (ep,), roster={"test": "A"},
                             held_out={"B"}, schedule=CLOCK, **options)

    def test_untrusted_checkpoint_cannot_mix_architectures(self):
        raw = self.actor.export()
        self.assertEqual(Recurrent.restore(raw, expected=self.actor.version).export(), raw)
        self.assertNotEqual(self.actor.version, self.actor.base.version)
        with self.assertRaises(ValueError):
            ActorCritic.restore(raw, expected=self.actor.version)
        with self.assertRaises(ValueError):
            Recurrent.restore(raw, expected=self.other.version)
        for field, value in (("base_id", "fake"), ("view", "old"), ("gru", [[1.]])):
            changed = json.loads(raw)
            changed[field] = value
            data = json.dumps(changed).encode()
            with self.assertRaises(ValueError):
                Recurrent.restore(data, expected=sha256(data).hexdigest())
        with self.assertRaises(ValueError):
            self.actor.weights["gru"].setflags(write=True)
        with self.assertRaises(ValueError):
            self.actor.zero().setflags(write=True)

    def test_earlier_observation_survives_identical_four_step_histories(self):
        a, _ = self.episode(n=9, food=100, forced=True)
        b, _ = self.episode(n=9, food=450, forced=True)
        left, right = a.decisions[-1], b.decisions[-1]
        self.assertEqual(left.trace.opening, right.trace.opening)
        self.assertEqual(len(left.trace.opening.state.history), 4)
        self.assertGreater(np.linalg.norm(np.subtract(left.memory, right.memory)), 1.e-6)
        self.assertGreater(abs(left.wake.critic-right.wake.critic), 1.e-8)
        self.assertEqual(self.batch(a).choices, 1)

    def test_recompute_from_zero_not_old_hidden_state_at_chunk_edges(self):
        ep, labels = self.episode(n=12)
        expected = sequence(self.other, self.actor, ep.decisions, labels, span=12)
        self.assertEqual(expected.ratios[0], 1.)
        self.assertTrue(any(abs(r-1.) > 1.e-6 for r in expected.ratios[1:]))
        for width in (1, 2, 5, 8, 64):
            result = sequence(self.other, self.actor, ep.decisions, labels, span=width)
            self.assertEqual((result.loss, result.ratios), (expected.loss, expected.ratios))
            if width == 1:
                self.assertEqual(np.linalg.norm(result.gradient["gru"]), 0.)
            if width >= 12:
                np.testing.assert_array_equal(result.gradient["gru"], expected.gradient["gru"])
        same = sequence(self.actor, self.actor, ep.decisions, labels, span=3)
        self.assertEqual(same.ratios, (1.,)*12)
        stats = self.batch(ep, actor=self.other, span=12)
        self.assertEqual((stats.wakes, stats.choices), (12, 12))
        self.assertAlmostEqual(stats.loss, expected.loss / 12)
        for key, grad in expected.gradient.items():
            np.testing.assert_allclose(stats.gradient[key], grad/12, atol=1.e-12)

    def test_full_bptt_numerical_derivatives_for_reset_update_and_candidate(self):
        ep, labels = self.episode()
        model = self.other
        gate = model.weights["gru"]
        options = dict(span=64, entropy=.025, critic=.5, epsilon=.75)
        base = sequence(model, self.actor, ep.decisions, labels, **options)
        grad = base.gradient["gru"]
        rng = np.random.default_rng(78)
        for block in range(3):
            start = block * model.width
            stop = start + model.width
            slab = grad[start:stop]
            for cols in (slice(0, INPUT), slice(INPUT, -1), slice(-1, None)):
                test = slab[:, cols]
                self.assertGreater(np.linalg.norm(test), 1.e-8)
                d = np.zeros_like(gate)
                d[start:stop, cols] = rng.normal(size=test.shape)
                d /= np.linalg.norm(d)

                def loss(t):
                    probe = Recurrent(model.base, gate + t*d)
                    return sequence(probe, self.actor, ep.decisions, labels, **options).loss

                delta = 2.e-5
                estimate = (loss(delta) - loss(-delta)) / (2*delta)
                self.assertAlmostEqual(estimate, np.sum(d*grad), delta=2.e-8, msg=(block, cols))

    def test_cross_seat_history_state_and_clock_are_not_reusable(self):
        ep, labels = self.episode()
        other, _ = self.episode(seat=2)
        a = ep.decisions[2]
        for row in (replace(a, memory=a.memory_after), replace(a, memory_after=()),
                    replace(a, memory=(float("nan"),)*self.actor.width),
                    other.decisions[2], replace(a, ticks=4)):
            damaged = replace(ep, decisions=(*ep.decisions[:2], row, *ep.decisions[3:]))
            with self.assertRaises(ValueError):
                self.batch(damaged)
            with self.assertRaises(ValueError):
                sequence(self.actor, self.actor, damaged.decisions, labels)
        with self.assertRaises(ValueError):
            sequence(self.actor, self.actor, ep.decisions, labels, span=False)
        with self.assertRaises(ValueError):
            self.batch(ep, actor=self.actor.base)

    def test_unresolved_is_replayed_without_creating_supervision(self):
        ep, _ = self.episode(target="unresolved")
        report = self.batch(ep)
        self.assertEqual((report.matches, report.unresolved, report.wakes), (1, 1, 0))
        self.assertIsNone(report.gradient)
        self.assertIsNone(report.loss)
        with self.assertRaisesRegex(ValueError, "memory mismatch"):
            self.batch(replace(ep, decisions=(*ep.decisions[:-1],
                                              replace(ep.decisions[-1], memory_after=()))))

    def test_81_wakes_cross_default_boundary_without_an_extra_loss(self):
        ep, labels = self.episode(n=81, forced=True)
        full = sequence(self.other, self.actor, ep.decisions, labels, span=81)
        chunks = sequence(self.other, self.actor, ep.decisions, labels)
        self.assertEqual((len(chunks.ratios), chunks.ratios, chunks.loss), (81, full.ratios, full.loss))
        self.assertGreater(np.max(abs(chunks.gradient["gru"] - full.gradient["gru"])), 1.e-8)
        stats = self.batch(ep, actor=self.other)
        self.assertEqual((stats.wakes, stats.choices), (81, 1))
        self.assertAlmostEqual(stats.loss, full.loss/81)

    def test_memory_input_ignores_hidden_and_order_only_locations(self):
        from sim.model import Contact, Order
        from opening_policy.field import Terrain, field_menu
        from tests.test_opening_policy import unit
        enemy = Contact(-8, 2, "archer", (32., 23.), 25, 0, True)

        def features(point, visible=()):
            own = (unit(7, "scout", (15., 15.), order=Order(7, "assault", point=point)),)
            f = fixture(own=own, visible=visible)
            f.modes = {}
            base = Opening.from_frame(f, self.rules)
            menu = field_menu(base, f, self.rules, Terrain(), {})[0]
            trace = choose(menu, self.actor.bind(self.actor.zero()).score, seed=67)
            return observation(trace), self.actor.advance(self.actor.zero(), trace)[0]

        a, b = features((18., 20.)), features((40., 40.))
        known = features((40., 40.), (enemy,))
        for i in range(2):
            np.testing.assert_array_equal(a[i], b[i])
            self.assertFalse(np.array_equal(known[i], a[i]))
