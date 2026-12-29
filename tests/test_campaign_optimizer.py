"""Updates on tiny, explicitly artificial sealed records. Never runs a match."""
from dataclasses import replace
from hashlib import sha256
from math import exp, fsum, log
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


def synthetic(root, model, *, targets=("win", "loss", "unresolved"), forced_ticks=()):
    """One six-wake prefix with deliberately varied labels, only for mechanics."""
    fixture = samples.ArchiveTests()
    pairs = []
    for match, target in zip("abcdef", targets):
        r, ep = fixture.sample(model, match, target, forced_ticks=forced_ticks)
        f = replace(r.fixture, family=match, opening=match)
        r = replace(r, fixture=f)
        pairs.append((r, archive.publish(root, r, model, replace(ep, family=match))))
    return pairs


def choice_pair(root, actor, *, reward_worker, logged=None):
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
        if logged is not None:
            first, *rest = trace.picks
            trace = replace(trace, picks=(replace(first, log_probs=tuple(map(log, logged))), *rest))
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
                self.assertGreater(min(h.kl, h.replay_kl), 0)
                self.assertGreater(h.max_probability_change, opt.CHANGE_FLOOR)
                self.assertGreater(h.mean_probability_change, 0)
                self.assertGreaterEqual(h.changed_prefixes, h.changed_wakes)
                self.assertGreater(h.changed_wakes, 0)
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
        for edit in (lambda b: b.update(schema="campaign-step-1"),
                     lambda b: b.update(optimizer="campaign-adam-1"),
                     lambda b: b.update(change_floor=1e-12),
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

    def test_rounded_archived_probabilities_cannot_create_a_policy_change(self):
        # Distinct actor and critic parameters. Equal logits for both legal choices.
        w = dict(self.ff.weights)
        w["policy"] = np.zeros_like(w["policy"])
        w["option"] = np.zeros_like(w["option"])
        b = opt.rebuild(self.ff, w)
        w["policy"] = w["policy"] + .02
        w["critic"] = w["critic"] + .02
        c = opt.rebuild(b, w)
        logged = (.500000000002, .499999999998)
        contract, menu = choice_pair(self.root, b, reward_worker=True, logged=logged)
        state = opt.start(contract, b)
        self.assertEqual((probability(b, menu), probability(c, menu)), (.5, .5))
        self.assertTrue(all(not np.array_equal(b.weights[k], c.weights[k])
                            for k in ("policy", "critic")))
        for model in (b, c):
            with self.assertRaises(opt.NoPolicyChange) as rejected:
                opt._shift(self.root, state, model)
            row = rejected.exception.shift
            self.assertEqual((row.max_probability_change, row.mean_probability_change,
                              row.changed_prefixes, row.changed_wakes, row.replay_kl), (0, 0, 0, 0, 0))
            self.assertEqual((row.choices, row.choice_prefixes, row.compared_probabilities), (2, 2, 4))
        # The original authenticity check is unchanged.
        with self.assertRaisesRegex(ValueError, "behavior distribution changed"):
            choice_pair(self.root, b, reward_worker=True, logged=(.500001, .499999))

    def test_real_adam_change_below_floor_rejects_without_mutating_parent(self):
        state = self.ready(rate=1e-10)
        pin = ck.publish(self.root, state)
        before = state.candidate
        actual = opt._adam(state, opt._gradient(self.root, state)[0])[0]
        for k in ("policy", "critic"):
            self.assertFalse(np.array_equal(actual.weights[k], before.weights[k]))
        with self.assertRaises(opt.NoPolicyChange) as rejected:
            opt.advance(self.root, state)
        shift = rejected.exception.shift
        self.assertEqual(opt.CHANGE_FLOOR, 1e-6)
        self.assertTrue(0 < shift.mean_probability_change <= shift.max_probability_change
                        < opt.CHANGE_FLOOR)
        self.assertEqual((shift.changed_wakes, shift.changed_prefixes), (0, 0))
        self.assertEqual(ck.stamp(self.restore(state, pin)), pin)
        self.assertFalse(ck.path(self.root, state.contract, 1).exists())

    def test_only_forced_wakes_give_no_probability_evidence(self):
        data = synthetic(self.root, self.ff, forced_ticks=range(0, 18, 3))
        state = opt.start(opt.Contract.fixtures(data), self.ff)
        changed = opt.ActorCritic.initial(seed=7, width=self.ff.width)
        with self.assertRaisesRegex(ValueError, "no reachable multi-option"):
            opt._shift(self.root, state, changed)
        with self.assertRaisesRegex(ValueError, "no choices"):
            opt.advance(self.root, state)

    def test_gru_must_use_own_history_including_a_forced_first_wake(self):
        from opening_policy.choice import replay

        b = self.rnn
        w = dict(b.weights)
        w["gru"] = w["gru"].copy()
        w["gru"][2*b.width:, -1] += .2
        c = opt.rebuild(b, w)
        data = synthetic(self.root, b, forced_ticks=(0, 6, 9, 12, 15))
        state = opt.start(opt.Contract.fixtures(data), b)
        shift = opt._shift(self.root, state, c)
        # At tick 3, replaying both models on recorded B memory gives a false zero.
        # Advance each from the initial forced STOP instead. No fitted targets here.
        values, changed, prefixes = [], 0, 0
        for r, seal in data:
            if seal.target == "unresolved":
                continue
            d0, d1, *_ = archive.restore(self.root, r, b, expected=seal).decisions
            t = d1.trace
            self.assertFalse(d0.trace.trainable)
            self.assertTrue(t.trainable)
            hb = b.advance(b.zero(), d0.trace)[0]
            hc = c.advance(c.zero(), d0.trace)[0]
            old = replay(t, t.opening, b.bind(hb).score)
            same = replay(t, t.opening, c.bind(d1.memory).score)
            self.assertEqual(old.picks, same.picks)
            new = replay(t, t.opening, c.bind(hc).score)
            for a, z in zip(old.picks, new.picks, strict=True):
                if len(a.options) > 1:
                    diffs = [abs(exp(v)-exp(u)) for u, v in zip(a.log_probs, z.log_probs, strict=True)]
                    values.extend(diffs)
                    prefixes += 1
                    changed += max(diffs) > opt.CHANGE_FLOOR
        self.assertEqual((shift.choices, shift.changed_wakes), (2, 2))
        self.assertEqual((shift.choice_prefixes, shift.changed_prefixes), (prefixes, changed))
        self.assertEqual(shift.compared_probabilities, len(values))
        self.assertEqual(shift.max_probability_change, max(values))
        self.assertAlmostEqual(shift.mean_probability_change, fsum(values)/len(values), places=15)

    def test_conflicting_shift_history_cannot_be_restored_even_if_reencoded(self):
        state = self.ready()
        zero = ck.publish(self.root, state)
        first = opt.advance(self.root, state)
        ticket = ck.publish(self.root, first, prior=zero)
        saved = ck.path(self.root, state.contract, 1)
        raw = saved.read_bytes()
        for patch_row in (dict(changed_wakes=0), dict(changed_wakes=99),
                          dict(choice_prefixes=1), dict(changed_prefixes=0),
                          dict(max_probability_change=opt.CHANGE_FLOOR),
                          dict(mean_probability_change=0.), dict(compared_probabilities=1),
                          dict(replay_kl=.1)):
            body = json.loads(raw)
            body["history"][0].update(patch_row)
            changed = encode(body)
            saved.write_bytes(changed)
            claimed = replace(ticket, digest=sha256(changed).hexdigest())
            with self.assertRaisesRegex(ValueError, "invalid probability shift"):
                self.restore(state, claimed)
        saved.write_bytes(raw)
        self.assertEqual(ck.stamp(self.restore(state, ticket)), ticket)

    def three_way(self):
        """Real three-domain menu. Construct output weights for prescribed probabilities."""
        from random import Random
        from opening_policy.choice import Query, choose
        from tests.test_opening_policy import fixture

        f = fixture()
        f.modes = {"economy": "policy", "production": "policy"}
        menu = samples.Opening.from_frame(f, samples.ArchiveTests.rules)
        options = tuple(dict.fromkeys(a.domain for a in menu.step().legal))
        self.assertEqual(options, ("decision", "economy", "production"))
        query = Query(menu.step(), "domain", (), options)
        hidden = self.ff._forward(query)[1][-1]
        stream = next(n for n in range(100)
                      if .2 < Random(samples.stream_seed(n, menu)).random() < .4)
        cut = Random(samples.stream_seed(stream, menu)).random()

        def model(probabilities):
            w = dict(self.ff.weights)
            w["policy"] = np.linalg.lstsq(hidden, np.log(probabilities), rcond=None)[0]
            return opt.rebuild(self.ff, w)

        def seal(behavior, recorded):
            pairs = []
            for key in ("win", "loss"):
                o = replace(menu, match=key)
                trace = choose(o, recorded.score, seed=samples.stream_seed(stream, o))
                self.assertFalse(trace.actions)
                reg = samples.Registration(
                    "three-way", key, samples.Fixture(key, key, "test", False, stream),
                    samples.Conditions("fixture", "rules", "book", "fixed", "mixed",
                                       samples.VERSION, "sample", 2, 1), behavior.version, 1, ())
                wake = samples.Wake.from_trace(trace, policy=behavior.version,
                                               critic=behavior.critic(o.step()))
                d = samples.Decision(trace, (), wake, None, "", (), 2)
                ep = samples.Episode(key, "train", key, 2, (d,))
                pairs.append((reg, archive.publish(self.root, reg, behavior, ep)))
            return opt.start(opt.Contract.fixtures(pairs), behavior)

        return model, seal, cut

    def test_changes_to_unsampled_options_count_even_if_selected_probability_is_fixed(self):
        model, seal, _ = self.three_way()
        b = model([.5, .25, .25])
        c = model([.5, .28, .22])
        state = seal(b, b)
        shift = opt._shift(self.root, state, c)
        self.assertEqual((shift.choices, shift.changed_wakes, shift.choice_prefixes,
                          shift.changed_prefixes, shift.compared_probabilities), (2, 2, 2, 2, 6))
        self.assertAlmostEqual(shift.max_probability_change, .03, places=12)
        self.assertAlmostEqual(shift.mean_probability_change, .02, places=12)
        self.assertAlmostEqual(shift.kl, .25 * (log(.25/.28) + log(.25/.22)), places=12)
        self.assertAlmostEqual(shift.replay_kl, shift.kl, places=14)
        self.assertEqual(shift.clip_fraction, 0.)

    def test_tolerated_rounding_cannot_redirect_the_original_sample(self):
        model, seal, cut = self.three_way()
        # On the original stream the archived CDF just selects STOP, while B selects work.
        low, high = cut - 1e-12, cut + 1e-12
        b = model([low, (1-low)/2, (1-low)/2])
        logged = model([high, (1-high)/2, (1-high)/2])
        state = seal(b, logged)  # both distributions pass the original log-probability tolerance
        with self.assertRaisesRegex(ValueError, "unreachable behavior prefix"):
            opt._shift(self.root, state, model([.4, .3, .3]))

    def test_archive_tolerance_cannot_promote_subthreshold_recomputed_change(self):
        model, seal, _ = self.three_way()
        b = model([.5, .25, .25])
        logged = model([.500000000002, .249999999998, .25])
        c = model([.499999000001, .250000999999, .25])
        # Comparing the archive to C alone would exceed 1e-6 on two coordinates.
        state = seal(b, logged)
        with self.assertRaises(opt.NoPolicyChange) as rejected:
            opt._shift(self.root, state, c)
        maximum = rejected.exception.shift.max_probability_change
        self.assertAlmostEqual(maximum, .000000999999, places=13)
        self.assertLess(maximum, opt.CHANGE_FLOOR)

    def test_clipping_still_uses_recorded_denominator_while_both_kl_checks_run(self):
        from opening_policy.objective import objective

        model, seal, _ = self.three_way()
        b = model([.4, .3, .3])
        logged = model([.400000000002, .299999999998, .3])
        c = model([.480000000001, .259999999999, .26])
        state = seal(b, logged)
        entry = state.contract.entries[0]
        ep = archive.restore(self.root, entry.registration, b, expected=entry.seal)
        trace = ep.decisions[0].trace
        result = objective(c, b, trace, advantage=1., value_target=1.)
        self.assertLess(result.ratio, 1.2)
        self.assertFalse(result.clipped)
        self.assertGreater(.480000000001 / .4, 1.2)
        shift = opt._shift(self.root, state, c)
        self.assertEqual(shift.clip_fraction, 0.)
        self.assertGreater(shift.replay_kl, shift.kl)
        # A limit between the two must reject even though archived KL alone passes.
        cfg = replace(state.contract.settings, max_kl=(shift.kl+shift.replay_kl)/2)
        tight = opt.start(replace(state.contract, settings=cfg), b)
        with self.assertRaisesRegex(ValueError, "candidate KL"):
            opt._shift(self.root, tight, c)
