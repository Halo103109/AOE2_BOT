"""Updates on tiny, explicitly artificial sealed records. Never runs a match."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tests.test_opening_policy import Rules

if Rules is not None:
    import numpy as np
    from tests import test_campaign_archive as samples
    from training.loop.protocol import encode
    from opening_policy import archive, optimizer as opt, snapshots as ck
    from opening_policy.batch import inspect_batch


def synthetic(root, model, *, targets=("win", "loss", "unresolved")):
    """One six-wake prefix with deliberately varied labels, only for mechanics."""
    fixture = samples.ArchiveTests()
    pairs = []
    for match, target in zip("abcdef", targets):
        r, ep = fixture.sample(model, match, target)
        f = replace(r.fixture, family=match, opening=match)
        r = replace(r, fixture=f)
        pairs.append((r, archive.publish(root, r, model, replace(ep, family=match))))
    return pairs


def choice_pair(root, actor, *, reward_worker):
    """Two prescribed paths through the same actual menu, never a simulated return."""
    from opening_policy.audit import Outcome
    from opening_policy.batch import Episode
    from opening_policy.campaign import Decision, Execution
    from opening_policy.choice import choose
    from opening_policy.comparison import Conditions, Fixture
    from opening_policy.credit import Wake
    from opening_policy.features import VERSION
    from opening_policy.menu import Opening
    from opening_policy.seat import stream_seed
    from tests.test_opening_policy import fixture

    records, menus = [], []
    for take in (False, True):
        key = "work" if take else "stop"
        f = fixture()
        f.beat.match_id = key
        f.modes = {"economy": "policy"}
        f.view = replace(f.view, own=tuple(u for u in f.view.own if u.id == 5))
        o = Opening.from_frame(f, samples.ArchiveTests.rules)
        for stream in range(100):
            trace = choose(o, actor.score, seed=stream_seed(stream, o))
            if bool(trace.actions) == take:
                break
        else:
            raise AssertionError("could not cover both fixture branches")
        menus.append(o)
        conditions = Conditions("fixture", "rules", "book", "fixed", "mixed", VERSION,
                                "sample", 2, 1)
        reg = archive.Registration("sign", key, Fixture(key, key, "test", False, stream),
                                   conditions, actor.version, 1, ())
        wake = Wake.from_trace(trace, policy=actor.version, critic=actor.critic(o.step()))
        acts = tuple(Outcome(a, "accepted", "free") for a in trace.actions)
        commands = tuple(Execution(a.actor, a.verb, a.domain, "policy", True, False)
                         for a in trace.actions)
        row = Decision(trace, acts, wake, None, "", (), 2, commands)
        ep = Episode(key, "train", "win" if take == reward_worker else "loss", 2, (row,))
        records.append((reg, archive.publish(root, reg, actor, ep)))
    if menus[0].state != menus[1].state or menus[0].catalog != menus[1].catalog:
        raise AssertionError("fixture drift")
    return opt.Contract.fixtures(records, settings=opt.Settings(entropy=0., epochs=1)), menus[0]


def probability(actor, opening):
    from opening_policy.choice import choose
    trace = choose(opening, actor.score, seed=1)
    field = trace.picks[0]
    if field.field != "domain" or len(field.options) != 2:
        raise AssertionError("unexpected public options")
    return float(np.exp(field.log_probs[field.options.index("economy")]))


@skipUnless(Rules is not None, "requires SIM definitions")
class Optimizer(TestCase):
    @classmethod
    def setUpClass(cls):
        samples.ArchiveTests.setUpClass()
        cls.rnn, cls.ff = samples.ArchiveTests.actor, samples.ArchiveTests.base

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def ready(self, model=None, **settings):
        actor = model or self.ff
        data = synthetic(self.root, actor)
        plan = opt.Contract.fixtures(data, settings=opt.Settings(**settings))
        return opt.start(plan, actor)

    def restore(self, state, receipt):
        return ck.resume(self.root, state.contract, expected=receipt, records=self.root)

    def test_continuous_and_restored_updates_match_bit_for_bit(self):
        for actor in (self.ff, self.rnn):
            original = actor.export()
            s = self.ready(actor)
            self.assertIsNot(s.candidate, actor)
            for name, weights in actor.weights.items():
                self.assertFalse(np.shares_memory(weights, s.candidate.weights[name]))
            root = ck.publish(self.root, s)
            self.assertEqual(ck.stamp(self.restore(s, root)), root)
            first = opt.advance(self.root, s)
            one = ck.publish(self.root, first, prior=root)
            again = self.restore(s, one)
            self.assertEqual(ck.stamp(again), one)
            self.assertIsNot(first.candidate, again.candidate)
            self.assertEqual(ck.publish(self.root, again, prior=root), one)
            direct = opt.advance(self.root, first)
            recovered = opt.advance(self.root, again)
            self.assertEqual(ck.stamp(direct), ck.stamp(recovered))
            self.assertEqual(direct.history, recovered.history)
            self.assertTrue(recovered.complete)
            self.assertEqual(direct.candidate.export(), recovered.candidate.export())
            self.assertEqual(original, actor.export())
            self.assertEqual(original, recovered.behavior.export())
            self.assertNotEqual(original, recovered.candidate.export())
            self.assertEqual(recovered.history[-1].before, first.candidate.version)
            for h in recovered.history:
                self.assertEqual((h.wakes, h.choices, h.unresolved), (12, 12, 1))
                self.assertGreater(min(h.actor_delta, h.critic_delta, h.max_probability_change), 0)
                self.assertEqual(h.memory_delta > 0, actor is self.rnn)
                self.assertGreater(h.kl, 0)
            for k, v in recovered.first.items():
                np.testing.assert_array_equal(v, direct.first[k])
                np.testing.assert_array_equal(recovered.second[k], direct.second[k])
                self.assertFalse(v.flags.writeable)
                self.assertTrue((recovered.second[k] >= 0.).all())
            with self.assertRaisesRegex(ValueError, "wrong parent"):
                ck.publish(self.root, recovered, prior=root)
            last = ck.publish(self.root, recovered, prior=one)
            self.assertEqual(ck.stamp(self.restore(s, last)), last)
            with self.assertRaisesRegex(ValueError, "no completed ordinary update"):
                ck.development(self.root, s.contract, expected=last, records=self.root,
                               verifier=lambda *_: "fixture", plan=None)
            with self.assertRaisesRegex(ValueError, "later checkpoint"):
                self.restore(s, one)
            with self.assertRaisesRegex(ValueError, "exhausted"):
                opt.advance(self.root, recovered)

    def test_first_bias_corrected_step_matches_closed_form_and_full_batch(self):
        state = self.ready(norm=.01)
        cfg = state.contract.settings
        ep = [archive.restore(self.root, e.registration, state.behavior, expected=e.seal)
              for e in state.contract.entries]
        all_at_once = inspect_batch(state.behavior, state.behavior, ep,
                                    roster={k: k for k in "abc"}, held_out=(),
                                    schedule=cfg.schedule)
        actual = opt.advance(self.root, state)
        h = actual.history[0]
        self.assertAlmostEqual(h.loss, all_at_once.loss, places=14)
        self.assertLess(h.scale, 1)
        self.assertAlmostEqual(h.norm*h.scale, .01, places=14)
        for name, g in all_at_once.gradient.items():
            scaled = g * h.scale
            w = state.behavior.weights[name]
            expected = w - cfg.rate * scaled/(np.abs(scaled)+cfg.adam_epsilon)
            np.testing.assert_allclose(actual.candidate.weights[name], expected,
                                       rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(actual.first[name], .1*scaled, rtol=1e-14, atol=1e-16)
            np.testing.assert_allclose(actual.second[name], .001*scaled**2, rtol=1e-14, atol=1e-16)

    def test_unresolved_is_verified_but_has_zero_gradient_weight(self):
        with_u = self.ready()
        resolutions = tuple(e for e in with_u.contract.entries if e.seal.target != "unresolved")
        without_u = opt.start(replace(with_u.contract, entries=resolutions), self.ff)
        a, b = opt.advance(self.root, with_u), opt.advance(self.root, without_u)
        self.assertEqual(a.candidate.export(), b.candidate.export())
        self.assertEqual((a.history[0].unresolved, b.history[0].unresolved), (1, 0))
        unresolved = next(e for e in with_u.contract.entries if e.seal.target == "unresolved")
        record = archive.location(self.root, unresolved.registration)
        record.write_bytes(b"corrupt")
        with self.assertRaises((ValueError, OSError)):
            opt.advance(self.root, with_u)

    def test_contract_and_eligibility_precede_any_parameter_change(self):
        state = self.ready()
        data = [(e.registration, e.seal) for e in state.contract.entries]
        old = ck.stamp(state)
        self.assertEqual(opt.Contract.fixtures(reversed(data)), state.contract)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            opt.Contract.fixtures(data + data[:1])
        with self.assertRaisesRegex(ValueError, "partition"):
            opt.Contract.fixtures(data, held_out=(("a", "other"),))
        with self.assertRaisesRegex(ValueError, "partition"):
            opt.Contract.fixtures(data, held_out=(("other", "b"),))
        with self.assertRaisesRegex(ValueError, "contrast"):
            opt.Contract.fixtures([p for p in data if p[1].target != "loss"])
        with self.assertRaisesRegex(ValueError, "behavior"):
            opt.start(state.contract, self.rnn)
        for kwargs in (dict(beta1=1.), dict(epochs=True), dict(adam_epsilon=0.),
                       dict(max_kl=float("nan")), dict(schedule="auto"), dict(critic=0.)):
            with self.assertRaises(ValueError):
                opt.Settings(**kwargs)
        self.assertEqual(old, ck.stamp(state))

    def test_kl_rejection_and_partial_publication_do_not_modify_parent(self):
        state = self.ready(max_kl=1e-14)
        before = ck.publish(self.root, state)
        with self.assertRaisesRegex(ValueError, "KL"):
            opt.advance(self.root, state)
        self.assertEqual(before, ck.stamp(self.restore(state, before)))
        state = self.ready()
        parent = ck.publish(self.root, state)
        candidate = opt.advance(self.root, state)
        with patch.object(ck.os, "link", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                ck.publish(self.root, candidate, prior=parent)
        self.assertFalse(list(self.root.glob(".adam-*")))
        self.assertFalse(ck.path(self.root, state.contract, 1).exists())
        self.assertEqual(ck.stamp(self.restore(state, parent)), parent)
        self.assertEqual(ck.publish(self.root, candidate, prior=parent), ck.stamp(candidate))

    def test_mismatched_settings_archive_and_checkpoint_rejected(self):
        state = self.ready()
        root = ck.publish(self.root, state)
        plan = state.contract
        for altered in (replace(plan, settings=opt.Settings(rate=.0001)),
                        replace(plan, held_out=(("held", "other"),))):
            with self.assertRaisesRegex(ValueError, "wrong checkpoint contract"):
                ck.resume(self.root, altered, expected=root, records=self.root)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.restore(state, replace(root, digest="0"*64))
        with self.assertRaises(ValueError):
            self.restore(state, replace(root, candidate=self.rnn.version))
        archive.location(self.root, plan.entries[0].registration).unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.restore(state, root)

    def test_recognizable_wrong_schema_tensor_or_cursor_still_rejected_after_reencoding(self):
        state = self.ready(self.rnn)
        ticket = ck.publish(self.root, state)
        file = ck.path(self.root, state.contract, 0)
        source = file.read_bytes()
        for edit in (lambda b: b.update(schema="other"), lambda b: b.update(optimizer="prior"),
                     lambda b: b.update(architecture="feedforward"), lambda b: b.update(epoch=1),
                     lambda b: b["second"].update(policy=[-1.]*4),
                     lambda b: b["first"].update(policy=[.2]*4),
                     lambda b: b["second"].pop("gru"),
                     lambda b: b["first"].update(encoder=[[]]),
                     lambda b: b.update(extra="unsupported")):
            body = json.loads(source)
            edit(body)
            changed = encode(body)
            file.write_bytes(changed)
            claimed = replace(ticket, digest=sha256(changed).hexdigest())
            with self.assertRaises(ValueError):
                self.restore(state, claimed)
        with self.assertRaisesRegex(ValueError, "digest"):
            ck.publish(self.root, state)
        self.assertEqual(file.read_bytes(), changed)

    def test_reward_reversal_moves_a_real_menu_probability_in_opposite_directions(self):
        weights = dict(self.ff.weights)
        weights["critic"] = np.array([.25] + [0.] * self.ff.width)
        actor = opt.ActorCritic(self.ff.width, weights)
        after = []
        for reward_worker in (True, False):
            folder = self.root / str(reward_worker)
            folder.mkdir()
            contract, menu = choice_pair(folder, actor, reward_worker=reward_worker)
            state = opt.advance(folder, opt.start(contract, actor))
            after.append(probability(state.candidate, menu))
        before = probability(actor, menu)
        self.assertGreater(after[0], before)
        self.assertLess(after[1], before)
