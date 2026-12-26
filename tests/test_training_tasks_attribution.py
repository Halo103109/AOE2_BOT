"""Both directions of execution evidence for multi-unit commands (#180). Standard library only.

T0 ends a whole command on one unit's refusal. That proves neither that the other units ran the
order nor that they did not. "Never executed" needs a credible refusal of every unit, "executed" an
acceptance of every unit, and a recorded effect keeps either label only while its proof holds.
Expected labels come from a model written out here independently of the implementation.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import pickle
import random
import unittest

from tests.test_training_tasks import _release_receipts
from tests.test_training_tasks_receipts import MATCH, Field
from tests.test_training_tasks_settlement import OUTCOMES, SENT, V, claim, flood, held, proof, request, sent_field
from tools.task_model import EventKind, TaskEvent, TaskState, canonical_digest
from training.tasks import (
    AcceptanceProvenance,
    CausalAttributionStatus as A,
    CausalBoundary,
    ExecutionProof,
    ForcedCandidateScorer,
    SeatTaskDecisionController,
    attribute_execution,
)

REFUSED = {"no": (V.REJECTED, A.REJECTED_BY_HOST), "cancel": (V.CANCELLED, A.NOT_EXECUTED_ON_HOST)}
NEGATIVE = {A.REJECTED_BY_HOST, A.NOT_EXECUTED_ON_HOST, A.BLOCKED_BEFORE_DISPATCH}
FACTS = ("unit_ids", "start_tick", "end_tick", "start_positions", "end_positions", "mean_displacement",
         "start_total_hp", "end_total_hp", "hp_delta", "final_task_state", "moment_id", "record_id")


def label(f, name="a"):
    """What a consumer of Layer 5 learns: ran, did not run, or neither."""
    cb = f.effect(name)
    return {(True, False): "ran", (False, True): "never"}.get(
        (cb.suggested_plan_executed, cb.unexecuted_proposal), "open")


def facts(f, name="a"):
    e = next(e for e in f.ctrl.ledger.observed_effects if e.moment_id == f[name].moment_id)
    return [getattr(e, n) for n in FACTS] + [e.causal_boundary.effect_observed]


def edited(f, change):
    snap = json.loads(f.ctrl.to_json())
    change(snap["body"]["ledger"])
    snap["sha256"] = canonical_digest(snap["body"])
    return SeatTaskDecisionController.from_dict(snap)


class Case(unittest.TestCase):
    def check(self, f, want, name="a"):
        """Proof, Layer 5 and its restored copy agree on ``want``."""
        for _ in range(2):
            p, cb = proof(f, name), f.effect(name)
            self.assertEqual(label(f, name), want)
            self.assertEqual((p.proven, p.never_executed), (want == "ran", want == "never"))
            self.assertEqual(cb.attribution_status in NEGATIVE, want == "never")
            f.restore()


class ReportedDefectTests(Case):
    def test_one_refusal_and_one_silent_unit(self):
        for outcome, ledger in itertools.product(REFUSED, (5, 2048)):
            with self.subTest(outcome=outcome, ledger=ledger):
                f = sent_field(ledger=ledger)
                f.step(3, claim(f, 0, 3, "r0", outcome))
                self.assertTrue(f.record_effect("a", 4).effect_observed)
                self.assertEqual((f.state("a"), f.executes("a")), (TaskState.OUT_OF_CONTROL, []))
                # The command as a whole was refused; unit 11 is open
                self.assertEqual((proof(f).verdict, proof(f).undetermined_units), (REFUSED[outcome][0], (11,)))
                self.assertEqual(f.effect("a").attribution_status, A.UNKNOWN_HOST_OUTCOME)
                self.check(f, "open")

    def test_acceptance_that_arrives_after_the_refusal(self):
        for outcome, ledger in itertools.product(REFUSED, (5, 2048)):
            with self.subTest(outcome=outcome, ledger=ledger):
                f = sent_field(ledger=ledger)
                f.step(3, claim(f, 0, 3, "r0", outcome))
                f.record_effect("a", 4)
                before = facts(f)
                f.restore()
                f.step(5, claim(f, 1, 5, "late"))
                self.assertEqual((request(f).accepted_units, proof(f).verdict), ((11,), V.UNPROVEN))
                self.check(f, "open")
                flood(f, 5, ledger)
                self.check(f, "open")
                self.assertEqual(facts(f), before)

    def test_command_never_submitted(self):
        for declared in (False, True):
            f = Field("a", submit="", units_each=2)
            f.step(SENT)
            if declared:
                f.ctrl.record_unexecuted_proposals((f["a"].proposal.proposal_id,), tick=SENT)
            self.assertFalse(f.record_effect("a", 3).effect_observed)
            self.assertEqual((f.verdict("a"), f.effect("a").attribution_status),
                             (V.NOT_SUBMITTED, A.NOT_EXECUTED_ON_HOST))
            self.check(f, "never")


class WholeCommandTests(Case):
    def test_every_unit_refused(self):
        """In one batch, one by one, in either order, mixed, or by one claim without a unit."""
        for units in (1, 2, 3):
            for combo in itertools.product(REFUSED, repeat=units):
                for backwards, together in itertools.product((False, True), repeat=2):
                    with self.subTest(combo=combo, backwards=backwards, together=together):
                        f = sent_field(units=units)
                        told = list(enumerate(combo))[::-1 if backwards else 1]
                        for i, (u, o) in enumerate(told):
                            if not together:
                                f.step(3 + i, claim(f, u, 3 + i, f"r{u}", o))
                                if i == 0:
                                    f.record_effect("a", 9)
                                self.assertEqual(label(f), "never" if i == units - 1 else "open")
                        if together:
                            f.step(3, *(claim(f, u, 3, f"r{u}", o) for u, o in told))
                            f.record_effect("a", 9)
                        want = REFUSED["no" if "no" in combo else "cancel"]
                        self.assertEqual((f.verdict("a"), f.effect("a").attribution_status), want)
                        self.assertEqual(f.executes("a"), [])
                        self.check(f, "never")
        for outcome in REFUSED:
            f = sent_field(units=3)
            f.step(3, claim(f, None, 3, "all", outcome))
            f.record_effect("a", 4)
            self.check(f, "never")

    def test_refusals_after_t0_gave_up_waiting(self):
        f = sent_field(receipt_timeout_ticks=3)
        f.step(6)
        f.record_effect("a", 6)
        self.assertEqual((f.state("a"), f.verdict("a")), (TaskState.OUT_OF_CONTROL, V.UNKNOWN))
        f.step(7, claim(f, 0, 7, "r0", "no"))
        self.check(f, "open")
        f.step(8, claim(f, 1, 8, "r1", "no"))
        self.assertEqual(f.state("a"), TaskState.OUT_OF_CONTROL)
        self.check(f, "never")

    def test_only_exact_trusted_and_dated_refusals_count(self):
        good = lambda f: claim(f, 1, 4, "r1", "no")
        for name, bad, kw in (
            ("verb", {"order_verb": "move"}, {}), ("action", {"action_id": "act-99"}, {}),
            ("grant", {"lease_grant_seq": 99}, {}), ("lease", {"lease_id": 99}, {}),
            ("seq", {"command_seq": 2}, {}), ("unit", {"unit_id": 12}, {}), ("match", {"match_id": "x"}, {}),
            ("future", {"tick": 9}, {}), ("before submission", {"tick": 1}, {}),
            ("untrusted", {}, {"receipt_provenance": AcceptanceProvenance.UNPROVEN_SOURCE}),
        ):
            with self.subTest(bad=name):
                f = sent_field()
                f.step(3, claim(f, 0, 3, "r0", "no"))
                f.record_effect("a", 4)
                f.step(4, dataclasses.replace(good(f), **bad), **kw)
                self.check(f, "open")
                f.step(5, dataclasses.replace(good(f), receipt_id="exact", tick=5))
                self.assertEqual(label(f), "never")


class LateEvidenceTests(Case):
    def refused(self, names="a", units=2, ledger=2048):
        f = sent_field(names, units=units, ledger=ledger)
        f.step(3, *(claim(f, u, 3, f"r{u}", "no") for u in range(units)))
        f.record_effect("a", 4)
        self.assertEqual(label(f), "never")
        return f

    def test_acceptance_or_unknown_withdraws_a_complete_refusal(self):
        for units, outcome, unit in itertools.product((1, 2, 3), ("yes", "lost"), (0, None)):
            with self.subTest(units=units, outcome=outcome, unit=unit):
                f = self.refused(units=units)
                before, verdict = facts(f), f.verdict("a")
                f.step(5, claim(f, unit, 5, "late", outcome))
                self.assertEqual(request(f).contested_units, (10,) if unit == 0 else f["a"].units)
                self.check(f, "open")
                self.assertEqual((facts(f), f.state("a")), (before, TaskState.OUT_OF_CONTROL))
                self.assertIn(f.verdict("a"), (verdict, V.UNKNOWN))

    def test_the_doubt_outlives_its_record(self):
        for outcome in ("yes", "lost"):
            f = sent_field(ledger=5)
            f.step(3, claim(f, 0, 3, "doubt", outcome))
            flood(f, 3, 5)
            self.assertNotIn("doubt", held(f))
            f.step(4, *(claim(f, u, 4, f"r{u}", "no") for u in (0, 1)))
            f.record_effect("a", 5)
            self.check(f, "open")

    def test_refusal_id_reused_by_another_squad(self):
        """The second refusal is one T0 turned away; its id is void although no request rests on it."""
        for rid in ("r0", "r1"):
            f = self.refused("ab", ledger=6)
            f.step(4, claim(f, 0, 4, rid, name="b"))
            self.check(f, "open")
            for i in range(6):          # evict one by one: no mix of records left over may bring it back
                flood(f, 4, 1, tag=f"n{i}")
                self.check(f, "open")

    def test_eviction_withdraws_either_label(self):
        for outcome, want in (("no", "never"), ("cancel", "never"), ("yes", "ran")):
            with self.subTest(outcome=outcome):
                f = sent_field(ledger=5)
                f.step(3, claim(f, 0, 3, "r0", outcome), claim(f, 1, 3, "r1", outcome))
                f.record_effect("a", 4)
                before = facts(f)
                flood(f, 4, 3)
                self.check(f, want)
                flood(f, 4, 1, tag="last")
                self.assertEqual({"r0", "r1"} & held(f), {"r1"})
                self.check(f, "open")
                self.assertEqual(facts(f), before)

    def test_submission_and_loss_of_the_request_withdraw_not_submitted(self):
        f = Field("a", submit="", units_each=2)
        f.step(SENT)
        f.record_effect("a", 2)
        self.assertEqual(label(f), "never")
        f.submit("a")
        self.assertEqual(f.effect("a").attribution_status, A.PENDING_HOST_OUTCOME)
        self.check(f, "open")
        f.step(3, claim(f, 0, 3, "r0"), claim(f, 1, 3, "r1"))
        # It ran after that window had closed, so the window shows no effect of it
        self.assertEqual((f.verdict("a"), f.effect("a").attribution_status),
                         (V.PROVEN, A.ACCEPTED_EFFECT_UNOBSERVED))
        self.assertEqual(label(f), "open")
        f.restore()
        g = Field("a", submit="", units_each=2, ledger=5)
        g.record_effect("a", 0)
        for i in range(5):
            g.ctrl.ledger.add_action_request(dataclasses.replace(
                request(g) if i == 0 else spare, record_id=f"req-2-{100 + i}", moment_id=None, lease_id=99))
            spare = g.ctrl.ledger.action_requests[-1]
        self.assertEqual((proof(g).reason, label(g)), ("missing_request", "open"))

    def test_effect_seen_before_the_proof_is_not_credited(self):
        f = sent_field()
        self.assertTrue(f.record_effect("a", 3).effect_observed)
        f.step(4, claim(f, 0, 4, "r0"), claim(f, 1, 4, "r1"))
        self.assertEqual((f.verdict("a"), f.effect("a").attribution_status),
                         (V.PROVEN, A.ACCEPTED_EFFECT_UNOBSERVED))
        self.assertTrue(f.effect("a").effect_observed)
        f.restore()

    def test_flags_beside_a_lost_control_or_clock_are_checked_too(self):
        for flag, status in (("control_lost", A.CONTROL_LOST_OR_INVALIDATED),
                             ("clock_fault", A.CLOCK_FAULT_INVALIDATED)):
            f = self.refused()
            ledger, old = f.ctrl.ledger, f.ctrl.ledger.observed_effects[0]
            got = ledger.attribute_effect(f["a"].moment_id, effect_observed=True, **{flag: True})
            self.assertEqual(got, (status, False, True))
            ledger.add_effect(dataclasses.replace(
                old, record_id=ledger.next_id("eff", 2),
                causal_boundary=CausalBoundary(*got, effect_observed=True, **{flag: True})))
            f.step(5, claim(f, 1, 5, "late"))
            self.assertEqual([(e.causal_boundary.attribution_status, e.causal_boundary.unexecuted_proposal)
                              for e in f.ctrl.ledger.observed_effects],
                             [(A.UNKNOWN_HOST_OUTCOME, False), (status, False)])
            f.restore()

    def test_doubtful_first_refusal_does_not_block_later_clear_ones(self):
        for replay, ledger in itertools.product((False, True), (6, 2048)):
            with self.subTest(replay=replay, ledger=ledger):
                f = sent_field(ledger=ledger)
                first = claim(f, 0, SENT, "r0", "no")
                f.step(3, first, claim(f, 1, 3, "r1", "no"))
                f.record_effect("a", 4)
                self.assertEqual(label(f), "never")
                f.step(4, claim(f, 0, 1, "early"))      # now tick 2 no longer shows which came first
                if replay:
                    f.step(4, first)
                self.check(f, "open")
                f.step(5, claim(f, 0, 5, "again", "no"))
                self.check(f, "never")

    def test_other_squads_keep_their_labels(self):
        f = sent_field("abc")
        f.step(3, *(claim(f, u, 3, f"{n}{u}", o, name=n)
                    for n, o in (("a", "no"), ("b", "no"), ("c", "yes")) for u in (0, 1)))
        for n in "abc":
            f.record_effect(n, 4)
        f.step(5, claim(f, 1, 5, "late"))
        self.assertEqual([label(f, n) for n in "abc"], ["open", "never", "ran"])
        for n, want in zip("abc", ("open", "never", "ran")):
            self.check(f, want, n)

    def test_fallback_instead_of_the_suggestion_stays_blocked(self):
        f = Field("a", units_each=1)
        f.step(1, f.rc("a"))
        rep = f.step(2, external_events=(TaskEvent(
            "e", MATCH, 2, 2, EventKind.CUSTOM, "probe", subject_units=(10,), task_id=f["a"].tid),),
            scorer=ForcedCandidateScorer("resume_primary_cleared"))
        self.assertTrue(rep.suggestions[0].fallback_triggered)
        f.ctrl.mark_directives_submitted(rep.machine_result.lease_directives)
        got = f.ctrl.ledger.attribute_effect(rep.moments[0].moment_id, effect_observed=True)
        self.assertEqual(got, (A.BLOCKED_BEFORE_DISPATCH, False, True))

    def test_withdrawal_directive(self):
        """The same gate for a pause: unsent is never executed, sent is open until the release."""
        f = Field("a", units_each=2)
        f.step(1, claim(f, 0, 1, "r0"), claim(f, 1, 1, "r1"))
        directives, mid = f.pause("a", 2)
        prove, attribute = f.ctrl.ledger.prove_execution, f.ctrl.ledger.attribute_effect
        self.assertTrue(prove(mid).never_executed)
        f.ctrl.mark_directives_submitted(directives)
        self.assertEqual(attribute(mid, effect_observed=True), (A.PENDING_HOST_OUTCOME, False, False))
        f.step(3, *_release_receipts(f.ctrl, directives, tick=3), verb="guard")
        self.assertEqual(attribute(mid, effect_observed=True), (A.EXECUTED_AND_OBSERVED, True, False))


class Model:
    """What the host said about each unit since the submission, with no regard to T0's state."""

    def __init__(self, units):
        self.units, self.said, self.early, self.false, self.clash = units, [], False, set(), False

    def step(self, now, batch, open_):
        self.early |= any(d < SENT for _, d, _ in batch)
        self.false |= {d for _, d, _ in batch if d > now}
        usable = [c for c in batch if SENT <= c[1] <= now and not self.doubtful(c[1])]
        # T0 judges by itself once the command is closed; before that, contradictions void it
        self.clash |= open_ and any(a[0] == b[0] and a[2] != b[2] for a in usable for b in usable)
        self.said += [(u, d, o, d <= now) for u, d, o in batch]

    def doubtful(self, date):
        return self.early and (date <= SENT or date in self.false)

    @property
    def never(self):
        """Every unit refused, and no word that any of them took the order or was lost."""
        def refused(u):
            told = [(d, o, came) for v, d, o, came in self.said if v == u and d >= SENT]
            return any(o in REFUSED and came and not self.doubtful(d) for d, o, came in told) and not any(
                o not in REFUSED for _, o, _ in told)
        return not self.clash and all(map(refused, range(self.units)))


class JointPropertyTests(Case):
    """T0, proof, Layer 5, restore and eviction together, over many histories."""

    def play(self, start, units, steps):
        small, full = (pickle.loads(s) for s in start)
        model, before = Model(units), facts(full)
        for now, batch in steps:
            open_ = full.ctrl.machine.get_lease(full["a"].proposal.lease_id).in_flight_seq is not None
            for f in (small, full):
                f.step(now, *(claim(f, u, d, f"c{now}-{i}", o) for i, (u, d, o) in enumerate(batch)))
            model.step(now, batch, open_)
            for f in (small, full):
                p = proof(f)
                self.assertEqual(facts(f), before)
                self.assertEqual((label(f) == "never", label(f) == "ran"), (p.never_executed, False))
                self.assertFalse(p.proven and p.never_executed)
                self.assertFalse(p.never_executed and f.executes("a"))
                self.assertLessEqual(p.proven, f.state("a") == TaskState.EXECUTING)
            self.assertEqual(label(full), "never" if model.never else "open")
            self.assertEqual(small.ctrl.machine.to_dict(), full.ctrl.machine.to_dict())
            if label(small) == "never":
                self.assertEqual(label(full), "never")      # eviction never adds a claim
            small.restore()
        full.restore()
        return full

    def starts(self, units):
        out = []
        for ledger in (4, 2048):
            f = sent_field(units=units, ledger=ledger)
            f.record_effect("a", 3)
            out.append(pickle.dumps(f))
        return out

    def combinations(self, units, first=(None, *OUTCOMES)):
        """Every unit gets one outcome or none: one per tick in both orders, or all in one batch."""
        start = self.starts(units)
        for combo in itertools.product(first, *[(None, *OUTCOMES)] * (units - 1)):
            told = [(u, o) for u, o in enumerate(combo) if o]
            ways = [[(3 + i, [(u, 3 + i, o)]) for i, (u, o) in enumerate(order)] for order in (told, told[::-1])]
            ways.append([(3, [(u, 3, o) for u, o in told])])
            for steps in ways if len(told) > 1 else ways[:1]:
                with self.subTest(combo=combo, steps=steps):
                    full = self.play(start, units, steps)
                    self.assertEqual(label(full) == "never", set(combo) <= set(REFUSED))
                    self.assertEqual(proof(full).proven, set(combo) == {"yes"})
                    self.assertEqual(len(full.executes("a")), set(combo) == {"yes"})

    def test_combinations_of_one_and_two_units(self):
        self.combinations(1)
        self.combinations(2)

    def test_combinations_of_three_units_first_silent_or_accepted(self):
        self.combinations(3, (None, "yes"))

    def test_combinations_of_three_units_first_refused_or_lost(self):
        self.combinations(3, ("no", "cancel", "lost"))

    def histories(self, units):
        rng, seen, start = random.Random(180 + units), set(), self.starts(units)
        for case in range(60):
            steps = [(now, [(rng.randrange(units), rng.choice((1, 2, now, now, now, now, now, 6)),
                             rng.choice(("no", "no", "no", "cancel", "cancel", "yes", "lost")))
                            for _ in range(rng.randint(0, 3))]) for now in (3, 4, 5, 6)]
            with self.subTest(units=units, case=case, steps=steps):
                seen.add(label(self.play(start, units, steps)))
        self.assertEqual(seen, {"never", "open"})

    def test_random_histories_of_one_unit(self):
        self.histories(1)

    def test_random_histories_of_two_units(self):
        self.histories(2)

    def test_random_histories_of_three_units(self):
        self.histories(3)

    def test_order_within_a_batch_does_not_matter(self):
        for outcomes in (("no", "no"), ("no", "cancel"), ("no", "yes"), ("cancel", "lost")):
            results = set()
            for order in itertools.permutations(range(3)):
                f = sent_field()
                f.record_effect("a", 3)
                batch = [claim(f, 0, 3, "r0", outcomes[0]), claim(f, 1, 3, "r1", outcomes[1]),
                         f.rc("a", 3, "noise", lease_id=99)]
                f.step(3, *(batch[i] for i in order))
                results.add((f.ctrl.state_digest(), label(f)))
            self.assertEqual(len(results), 1)


class GateTests(Case):
    """Labels cannot enter, or be edited into, a ledger that does not support them."""

    def test_unsupported_effect_is_refused(self):
        f = sent_field()
        f.step(3, claim(f, 0, 3, "r0", "no"))
        f.record_effect("a", 4)
        e = f.ctrl.ledger.observed_effects[0]
        for cb in (CausalBoundary(A.REJECTED_BY_HOST, False, True, effect_observed=True),
                   CausalBoundary(A.CONTROL_LOST_OR_INVALIDATED, False, True, control_lost=True),
                   CausalBoundary(A.EXECUTED_AND_OBSERVED, True, False, effect_observed=True)):
            with self.assertRaisesRegex(ValueError, "effect claims"):
                f.ctrl.ledger.add_effect(dataclasses.replace(e, record_id="eff-2-9", causal_boundary=cb))
            with self.assertRaisesRegex(ValueError, "effect claims"):
                edited(f, lambda raw: raw["observed_effects"][0].update(causal_boundary=cb.to_dict()))

    def test_status_and_flags_cannot_disagree(self):
        for status, unexecuted in ((A.REJECTED_BY_HOST, False), (A.NOT_EXECUTED_ON_HOST, False),
                                   (A.BLOCKED_BEFORE_DISPATCH, False), (A.UNKNOWN_HOST_OUTCOME, True),
                                   (A.PENDING_HOST_OUTCOME, True), (A.ACCEPTED_EFFECT_UNOBSERVED, True)):
            with self.subTest(status=status.value), self.assertRaises(ValueError):
                CausalBoundary(status, False, unexecuted)
        for verdict in (V.REJECTED, V.CANCELLED):
            partial = ExecutionProof("0" * 64, verdict, "r", undetermined_units=(11,))
            self.assertEqual(attribute_execution(partial, effect_observed=True),
                             (A.UNKNOWN_HOST_OUTCOME, False, False))

    def test_contested_units_cannot_be_edited_and_v5_is_refused(self):
        f = sent_field()
        f.step(3, claim(f, 0, 3, "r0", "no"), claim(f, 1, 3, "r1", "no"))
        f.step(4, claim(f, 0, 4, "late"))
        self.assertEqual(request(f).contested_units, (10,))
        edited(f, lambda raw: None)
        for value in ([], [10, 11], [11], [99], None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                edited(f, lambda raw: raw["action_requests"][0].update(contested_units=value))
        with self.assertRaises(ValueError):
            edited(f, lambda raw: raw["action_requests"][0].pop("contested_units"))
        with self.assertRaisesRegex(ValueError, "schema"):
            edited(f, lambda raw: raw.update(schema="aoe2.training.tasks.evidence.v5"))

    def test_claim_about_a_command_logged_before_it_existed_still_restores(self):
        """Same tick: claims about command 2 come first, T0 proposes it afterwards."""
        for outcome in ("lost", "no"):
            f = Field("a", units_each=2)
            f.step(1, claim(f, 0, 1, "r0"), claim(f, 1, 1, "r1"))
            rep = f.step(2, dataclasses.replace(claim(f, 0, 2, "odd", outcome), command_seq=2, action_id=None),
                         external_events=(TaskEvent("e", MATCH, 2, 2, EventKind.CUSTOM, "probe",
                                                    subject_units=(10, 11), task_id=f["a"].tid),),
                         scorer=ForcedCandidateScorer("adjust_detour_north"))
            second = next(r for r in rep.action_requests if r.request_kind == "order_proposal")
            self.assertEqual((second.command_seq, second.contested_units), (2, ()))
            f.ctrl.mark_proposals_submitted((second.proposal_id,))
            f.restore()
            self.assertFalse(f.ctrl.ledger.prove_execution(second.moment_id).never_executed)


if __name__ == "__main__":
    unittest.main()
