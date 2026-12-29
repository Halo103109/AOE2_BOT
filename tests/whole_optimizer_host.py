"""Qualification boundary on metadata only. No sessions, real records, or updates."""
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from sim.session import Session
from training.loop.protocol import digest
from opening_policy import optimizer as opt, snapshots as ck
from opening_policy.archive import Registration, Seal
from opening_policy.network import ActorCritic
from opening_policy.small_batch import first_batch
from opening_policy.treasury import FARM_MIXED


def qualified(reg, seal):
    # The actual signature, host and resources belong to the independent
    # coordinator. This deterministic test double does not grant any permission.
    return digest(("example-only", reg.key, seal.digest))


class Intake(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor = ActorCritic.initial(seed=4, width=4)
        with patch.object(Session, "_start", side_effect=AssertionError("no games")) as start:
            cls.plan = first_batch(build="metadata-only", before=cls.actor.version,
                                   seed=4401, stream=2401, resample_seed=777, exposed=(),
                                   ttl=24, save_ticks=180, exclusive=FARM_MIXED,
                                   diversions=True, survey=True)
            start.assert_not_called()
        cls.items = []
        for n, row in enumerate(cls.plan.train):
            q = row.slot
            r = Registration(cls.plan.digest, f"meta-{n}", q.fixture, q.conditions,
                             cls.actor.version, 1, q.exclusive)
            t = "win" if n in (0, 1) else "loss"
            cls.items.append((r, Seal(r.key, digest(n), 1, 2, t)))

    def recipe(self, pairs, verifier=qualified):
        return opt.Contract.ordinary(self.plan, pairs, expected=self.plan.digest, verifier=verifier)

    def test_missing_foreign_revoked_or_reused_resource_proof(self):
        for f in (None, lambda *_: None, lambda *_: False, lambda *_: digest("one")):
            with self.assertRaises(ValueError):
                self.recipe(self.items, f)
        c = self.recipe(self.items)
        self.assertEqual(c, self.recipe(reversed(self.items)))
        with self.assertRaisesRegex(ValueError, "qualification"):
            opt.start(c, self.actor)
        state = opt.start(c, self.actor, verifier=qualified)
        with TemporaryDirectory() as root:
            pin = ck.publish(root, state, verifier=qualified)
            revoked = lambda r, s: None if r.match == "meta-0" else qualified(r, s)
            with self.assertRaisesRegex(ValueError, "qualification"):
                ck.resume(root, c, expected=pin, records=root, verifier=revoked)
            with self.assertRaisesRegex(ValueError, "qualification"):
                opt.advance(root, state, verifier=revoked)
            with self.assertRaisesRegex(ValueError, "qualification"):
                ck.publish(root, state, verifier=revoked)
            with self.assertRaisesRegex(ValueError, "missing"):
                ck.resume(root, c, expected=pin, records=root, verifier=qualified)

    def test_slot_coverage_and_opponent_support(self):
        for items in (self.items[1:], [self.items[1], *self.items[1:]]):
            with self.assertRaises(ValueError):
                self.recipe(items)
        for n in (1, 2):
            cases = [(r, replace(s, target="unresolved") if i+1 <= n else s)
                     for i, (r, s) in enumerate(self.items)]
            if n == 1:
                self.assertEqual(self.recipe(cases).mode, "ordinary")
            else:
                with self.assertRaises(ValueError):
                    self.recipe(cases)
        split = [(r, replace(s, target="win" if "rush" in r.fixture.opponent else "loss"))
                 for r, s in self.items]
        with self.assertRaisesRegex(ValueError, "contrast"):
            self.recipe(split)
        r, s = self.items[0]
        for alt in (replace(r, fixture=self.plan.dev[0].slot.fixture),
                    replace(r, model=digest("substitute")), replace(r, exclusive=()),
                    replace(r, conditions=replace(r.conditions, executor="another")),
                    replace(r, plan=digest("different-plan"))):
            with self.assertRaises(ValueError):
                self.recipe([(alt, replace(s, key=alt.key)), *self.items[1:]])

    def test_unfinished_ordinary_checkpoint_cannot_enter_development(self):
        c = self.recipe(self.items)
        state = opt.start(c, self.actor, verifier=qualified)
        with TemporaryDirectory() as root:
            ticket = ck.publish(root, state, verifier=qualified)
            with self.assertRaisesRegex(ValueError, "no completed ordinary update"):
                ck.development(root, c, expected=ticket, records=root,
                               verifier=qualified, plan=self.plan)
