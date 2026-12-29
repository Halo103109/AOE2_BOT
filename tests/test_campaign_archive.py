"""Synthetic records and temporary directories only. No game, fit or private data."""
from dataclasses import replace
from gzip import BadGzipFile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tests.test_opening_policy import Rules, fixture

if Rules is not None:
    from opening_policy.archive import (Registration, inventory, location, publish, restore)
    from opening_policy.audit import Outcome
    from opening_policy.batch import Episode, inspect_batch
    from opening_policy.campaign import Decision, Execution
    from opening_policy.choice import choose
    from opening_policy.comparison import Conditions, Fixture
    from opening_policy.credit import CLOCK, Wake
    from opening_policy.features import VERSION
    from opening_policy.memory import Recurrent
    from opening_policy.menu import Opening
    from opening_policy.network import ActorCritic
    from opening_policy.seat import stream_seed


@skipUnless(Rules is not None, "requires SIM definitions")
class ArchiveTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.base = ActorCritic.initial(seed=88, width=4)
        cls.actor = Recurrent.attach(cls.base, seed=42)

    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def sample(self, actor=None, match="fixed", target="win", *, forced_ticks=()):
        model = actor or self.actor
        f = Fixture("family", "map", "pressure", False, 5)
        contract = Conditions("engine", "rules", "book", "wrapper", "mixed", VERSION, "sample", 90, 1)
        reg = Registration("study-1", match, f, contract, model.version, 1, ())
        history, rows = (), []
        h = model.zero() if type(model) is Recurrent else ()
        for t in range(0, 18, 3):
            frame = fixture(tick=t)
            frame.beat.match_id = match
            frame.modes = {} if t in forced_ticks else dict(economy="policy")
            o = Opening.from_frame(frame, self.rules)
            o = replace(o, state=replace(o.state, history=history))
            scorer = model.bind(h) if type(model) is Recurrent else model
            trace = choose(o, scorer.score, seed=stream_seed(f.stream, o))
            w = Wake.from_trace(trace, policy=model.version, critic=scorer.critic(o.step()))
            outcomes = tuple(Outcome(a, "accepted", "free") for a in trace.actions)
            execution = tuple(Execution(a.actor, a.verb, a.domain, "policy", True, False)
                              for a in trace.actions)
            prior = tuple(map(float, h))
            if type(model) is Recurrent:
                h, _ = model.advance(h, trace)
            rows.append(Decision(trace, outcomes, w, None, "", (), 3, execution,
                                 prior, tuple(map(float, h))))
            s = o.state
            history = (*history[-3:], (t, s.stock, s.population, 0,
                                       tuple((a.domain, a.verb, a.item) for a in trace.actions)))
        return reg, Episode(f.family, "train", target, 18, tuple(rows))

    def test_both_types_exact_round_trip_and_idempotent_publish(self):
        for model in (self.actor, self.base):
            reg, episode = self.sample(model)
            seal = publish(self.root, reg, model, episode)
            path = location(self.root, reg)
            old = path.read_bytes()
            self.assertEqual(restore(self.root, reg, model, expected=seal), episode)
            self.assertEqual(publish(self.root, reg, model, episode), seal)
            self.assertEqual(old, path.read_bytes())
        self.assertEqual(len(list(self.root.iterdir())), 2)

    def test_conflicting_winner_cannot_overwrite_record(self):
        reg, ep = self.sample()
        seal = publish(self.root, reg, self.actor, ep)
        with self.assertRaisesRegex(ValueError, "seal"):
            publish(self.root, reg, self.actor, replace(ep, target="loss"))
        self.assertEqual(restore(self.root, reg, self.actor, expected=seal), ep)
        self.assertEqual([location(self.root, reg)], list(self.root.iterdir()))

    def test_wrong_role_model_schedule_or_clock(self):
        reg, ep = self.sample()
        for altered in (replace(ep, family="other"), replace(ep, split="dev"),
                        replace(ep, stop_tick=17), replace(ep, target="failure")):
            with self.assertRaises(ValueError):
                publish(self.root, reg, self.actor, altered)
        for bad in (replace(reg, model=self.base.version), replace(reg, match="elsewhere"),
                    replace(reg, generation=2), replace(reg, exclusive=("economy",)),
                    replace(reg, fixture=replace(reg.fixture, stream=0)),
                    replace(reg, conditions=replace(reg.conditions, horizon=17))):
            with self.assertRaises(ValueError):
                publish(self.root, bad, self.actor, ep)
        self.assertFalse(list(self.root.iterdir()))

    def test_missing_repeated_or_unauthorized_policy_commands(self):
        reg, ep = self.sample()
        i = next(i for i, r in enumerate(ep.decisions) if r.executions)
        d = ep.decisions[i]
        cmd, *tail = d.executions
        for events in ((), (cmd, *d.executions), (replace(cmd, verb="attack"), *tail),
                       (replace(cmd, source="model-advice"), *tail),
                       (replace(cmd, accepted=False), *tail), (replace(cmd, source="rule"), *tail)):
            changed = replace(d, executions=events)
            rows = (*ep.decisions[:i], changed, *ep.decisions[i+1:])
            with self.assertRaises(ValueError):
                publish(self.root, reg, self.actor, replace(ep, decisions=rows))
        self.assertFalse(list(self.root.iterdir()))

    def test_failed_publish_never_leaves_partial_final_record(self):
        reg, ep = self.sample()
        with patch("opening_policy.archive.os.link", side_effect=OSError("unable")):
            with self.assertRaises(OSError):
                publish(self.root, reg, self.actor, ep)
        self.assertFalse(list(self.root.iterdir()))

    def test_damaged_records_and_unsealed_attempts_do_not_mean_collect_again(self):
        specs = []
        seals = {}
        for key in ("ready", "broken", "unsealed", "not-started", "interrupted", "lost"):
            reg, ep = self.sample(match=key)
            specs.append(reg)
            if key not in ("not-started", "interrupted"):
                seals[key] = publish(self.root, reg, self.actor, ep)
        broken = location(self.root, specs[1])
        broken.write_bytes(broken.read_bytes()[:-9])
        location(self.root, specs[-1]).unlink()
        del seals["unsealed"]
        result = inventory(self.root, specs, self.actor, seals=seals, attempted=("interrupted",))
        self.assertEqual(result.reusable, ("ready",))
        self.assertEqual(result.absent, ("not-started",))
        self.assertEqual(result.review, ("broken", "unsealed", "interrupted", "lost"))
        with self.assertRaises((EOFError, ValueError, BadGzipFile)):
            restore(self.root, specs[1], self.actor, expected=seals["broken"])

    def test_foreign_or_untrusted_seals_rejected(self):
        reg, ep = self.sample()
        seal = publish(self.root, reg, self.actor, ep)
        for altered in (replace(seal, key="foreign"), replace(seal, digest="changed"),
                        replace(seal, wakes=seal.wakes-1), replace(seal, target="loss")):
            with self.assertRaises(ValueError):
                restore(self.root, reg, self.actor, expected=altered)
        with self.assertRaises(ValueError):
            inventory(self.root, (reg, reg), self.actor, seals={})
        with self.assertRaises(ValueError):
            inventory(self.root, (reg,), self.actor, seals={"other": seal})

    def test_unresolved_record_reused_for_audit_but_no_label_or_gradient(self):
        reg, ep = self.sample(target="unresolved")
        seal = publish(self.root, reg, self.actor, ep)
        saved = restore(self.root, reg, self.actor, expected=seal)
        report = inspect_batch(self.actor, self.actor, (saved,), roster={reg.match: ep.family},
                               held_out={"holdout"}, schedule=CLOCK)
        self.assertEqual(report.unresolved, 1)
        self.assertIsNone(report.gradient)
        self.assertIsNone(report.loss)
