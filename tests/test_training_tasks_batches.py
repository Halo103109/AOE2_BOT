"""Receipt batches as one transaction (#175). Standard library only, no simulator.

One call may deliver several receipts. What they say about each other (an early claim, a reused id,
a contradiction) must be settled before T0 sees any of them, so arrival order inside a batch can
change neither T0 nor the evidence. Small fact sets are run in every order and every split into
batches, against a rule written out here independently of the implementation.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import pickle
import unittest

from tests.test_training_tasks import _accept_receipts, _release_receipts
from tests.test_training_tasks_receipts import COMMAND_OUTCOMES, Field
from tools.task_model import LeaseState, ReceiptStatus, TaskState, canonical_digest
from training.tasks import AuthorityVerdict, ExecutionVerdict, SeatTaskDecisionController

S = ReceiptStatus
SENT = 2    # both squads' commands are submitted at this tick
CLOSURE = {"command_seq": 0, "unit_id": None, "order_verb": "", "action_id": None}


def sent_field(names="ab", **kw):
    f = Field(names, submit="", **kw)
    f.step(SENT)
    f.submit(*names)
    return f


def outcome(f, name):
    return f.state(name), len(f.executes(name)), f.verdict(name)


def confirmed(f, name):
    return [t for t in f.ctrl.ledger.state_transitions
            if t.attribution == "confirmed_command" and t.moment_id == f[name].moment_id]


PROVEN = (TaskState.EXECUTING, 1, ExecutionVerdict.PROVEN)
WAITING = (TaskState.PROPOSED, 0, ExecutionVerdict.PENDING)
VOID = (TaskState.PROPOSED, 0, ExecutionVerdict.UNPROVEN)


class BatchCase(unittest.TestCase):
    def every_order(self, facts, *, now=3, names="ab", field=sent_field, **kw):
        """Deliver ``facts(field)`` in every order; all must end in the same bytes. Returns one."""
        digests, rulings, f = set(), set(), None
        start = pickle.dumps(field(names, **kw))    # every order starts from the same state
        for order in itertools.permutations(range(len(facts(pickle.loads(start))))):
            f = pickle.loads(start)
            receipts = facts(f)
            rep = f.step(now, *(receipts[i] for i in order))
            # The report still answers position by position
            self.assertEqual([a.receipt_id for a in rep.acceptances],
                             [receipts[i].receipt_id for i in order])
            digests.add(f.ctrl.state_digest())
            rulings.add(tuple(sorted(
                (a.receipt_id, a.host_status, a.tick, a.authority_verdict.value, a.authority_reason)
                for a in rep.acceptances)))
        self.assertEqual((len(digests), len(rulings)), (1, 1))
        before = {n: outcome(f, n) for n in names}
        f.restore()
        self.assertEqual({n: outcome(f, n) for n in names}, before)
        return f


class BatchOrderTests(BatchCase):
    def test_reported_defect_early_and_same_tick_claims_in_one_batch(self):
        for early, same in itertools.product(COMMAND_OUTCOMES, repeat=2):
            with self.subTest(early=early.value, same=same.value):
                f = self.every_order(lambda f: (
                    f.rc("a", 1, "early", status=early), f.rc("a", SENT, "same", status=same),
                    f.rc("b", SENT, "b")), now=SENT)
                self.assertEqual((outcome(f, "a"), outcome(f, "b")), (WAITING, PROVEN))
                self.assertEqual(confirmed(f, "a"), [])
                self.assertEqual(
                    {a.receipt_id: a.authority_reason for a in f.ctrl.ledger.acceptances},
                    {"early": "receipt_before_submission", "same": "receipt_order_ambiguous", "b": ""})
                # The order is then visibly in force: an observation, still not our proof
                f.step(3)
                self.assertTrue(f.record_effect("a", 4).effect_observed)
                self.assertFalse(f.effect("a").suggested_plan_executed)
                # A receipt dated after both the submission and the doubt settles it
                f.step(4, f.rc("a", 4, "late"))
                self.assertEqual(outcome(f, "a"), PROVEN)
                f.restore()

    def test_every_pair_and_triple_of_facts_is_order_free(self):
        """T0 state and evidence, checked apart, for sets of facts about squad a next to a good b."""
        facts = {
            "early": lambda f: f.rc("a", 1, "early"),
            "early_no": lambda f: f.rc("a", 1, "early_no", status=S.REJECTED),
            "same": lambda f: f.rc("a", 2, "same"),
            "same_lost": lambda f: f.rc("a", 2, "same_lost", status=S.UNKNOWN),
            "late": lambda f: f.rc("a", 3, "late"),
            "ahead": lambda f: f.rc("a", 9, "ahead", status=S.CANCELLED),
            "reused": lambda f: f.rc("a", 3, "late", status=S.REJECTED),   # the id of "late"
            "wrong_seq": lambda f: f.rc("a", 3, "wrong_seq", command_seq=2),
        }
        good = {"same", "late"}
        for size in (1, 2, 3):
            for names in itertools.combinations(facts, size):
                # b joins the smaller sets; adding it to triples only multiplies the orders
                squads = ("b",) if size < 3 else ()
                with self.subTest(facts=names):
                    f = self.every_order(lambda f: (
                        *(facts[n](f) for n in names), *(f.rc(s, 3, s) for s in squads)))
                    for s in squads:
                        self.assertEqual(outcome(f, s), PROVEN)
                    given = set(names)
                    if given & {"early", "early_no"}:
                        given -= {"same", "same_lost"}          # their order is unknown
                    if {"late", "reused"} <= given:
                        given -= {"late"}                       # one id, two contents
                    usable = given & good
                    if given & {"same_lost", "reused"}:
                        usable = set()                          # contradictory, or not accepted at all
                    state, executes, verdict = outcome(f, "a")
                    self.assertEqual(executes, 1 if usable else 0)
                    self.assertEqual(len(confirmed(f, "a")), executes)
                    # Two distinct acceptances, or a wrong sequence, make T0 fall back
                    clean = len(usable) == 1 and "wrong_seq" not in given
                    self.assertEqual(verdict == ExecutionVerdict.PROVEN, clean)
                    self.assertEqual(state == TaskState.EXECUTING, clean)
                    if "wrong_seq" in given:
                        self.assertEqual(state, TaskState.OUT_OF_CONTROL)

    def test_every_split_into_batches_follows_the_facts_known_so_far(self):
        dates = {"early": 1, "same": 2, "ahead": 5, "late": 4}
        start = pickle.dumps(sent_field("a"))
        # Each fact gets the number of its batch: every ordered partition once. The order inside a
        # batch is free by the test above, and by the whole set here.
        self.every_order(lambda f: tuple(f.rc("a", d, n) for n, d in dates.items()), now=4, names="a")
        for slots in itertools.product(range(len(dates)), repeat=len(dates)):
            if set(slots) != set(range(max(slots) + 1)):
                continue
            batches = [[n for n, s in zip(dates, slots) if s == k] for k in range(max(slots) + 1)]
            with self.subTest(batches=batches):
                f = pickle.loads(start)
                known, accepted = set(), []
                for batch in batches:                       # all delivered at tick 4
                    f.step(4, *(f.rc("a", dates[n], n) for n in batch))
                    known.update(batch)
                    accepted += [n for n in batch if n == "late" or (n == "same" and "early" not in known)]
                    f.restore()
                self.assertEqual(len(f.executes("a")), 1 if accepted else 0)
                self.assertEqual(f.verdict("a") == ExecutionVerdict.PROVEN, accepted == ["late"])
                if not accepted:
                    self.assertEqual(outcome(f, "a"), WAITING)

    def test_two_doubtful_squads_and_exact_copies(self):
        f = self.every_order(lambda f: (
            f.rc("a", 1, "a1"), f.rc("a", 2, "a2"), f.rc("b", 2, "b2"), f.rc("b", 2, "b2"),
            f.rc("a", 2, "a2")))
        self.assertEqual((outcome(f, "a"), outcome(f, "b")), (WAITING, PROVEN))
        before = [a.authority_verdict for a in f.ctrl.ledger.acceptances]
        self.assertEqual(before.count(AuthorityVerdict.DUPLICATE_IGNORED), 2)
        # The same batch again changes nothing but the log
        f.step(3, f.rc("b", 2, "b2"), f.rc("a", 2, "a2"), f.rc("a", 1, "a1"))
        self.assertEqual({a.authority_verdict for a in f.ctrl.ledger.acceptances[-3:]},
                         {AuthorityVerdict.DUPLICATE_IGNORED})
        self.assertEqual((outcome(f, "a"), outcome(f, "b")), (WAITING, PROVEN))

    def test_ambiguity_covers_every_unit_of_the_command(self):
        def facts(f):
            one, two = _accept_receipts(f.ctrl, (f["a"].proposal,), tick=SENT)
            return dataclasses.replace(one, receipt_id="early", tick=1), one, two
        f = self.every_order(facts, names="a", units_each=2)
        self.assertEqual(outcome(f, "a"), WAITING)
        lease = f.ctrl.machine.get_lease(f["a"].proposal.lease_id)
        self.assertEqual(lease.pending_ack_units, f["a"].units)     # not even half confirmed
        f = self.every_order(lambda f: facts(f)[1:], names="a", units_each=2)
        self.assertEqual(outcome(f, "a"), PROVEN)

    def test_unsent_command_next_to_a_sent_one(self):
        def field(names):
            f = Field(names, submit="b")
            f.step(1)
            return f
        f = self.every_order(lambda f: (
            f.rc("a", 2, "x"), f.rc("a", 2, "y", status=S.REJECTED), f.rc("b", 2)), now=2, field=field)
        self.assertEqual((f.state("a"), f.verdict("a")), (TaskState.PROPOSED, ExecutionVerdict.NOT_SUBMITTED))
        self.assertEqual(outcome(f, "b"), PROVEN)
        f.submit("a")
        f.step(3, f.rc("a", 3, "real"))
        self.assertEqual(outcome(f, "a"), PROVEN)


class BatchContradictionTests(BatchCase):
    def test_only_claims_that_could_count_contradict_each_other(self):
        for label, date in (("before_submission", 1), ("ahead", 9)):
            for other in COMMAND_OUTCOMES[1:]:
                with self.subTest(other=label, status=other.value):
                    f = self.every_order(lambda f: (
                        f.rc("a", date, "other", status=other), f.rc("a", 3, "real")), names="a")
                    self.assertEqual(outcome(f, "a"), PROVEN)
        for other in COMMAND_OUTCOMES[1:]:
            with self.subTest(other="valid", status=other.value):
                f = self.every_order(lambda f: (
                    f.rc("a", 3, "other", status=other), f.rc("a", 3, "real")), names="a")
                self.assertEqual(outcome(f, "a"), VOID)

    def test_claim_about_the_whole_command_contradicts_one_unit(self):
        for units, status in itertools.product((1, 2), COMMAND_OUTCOMES[1:]):
            with self.subTest(units=units, status=status.value):
                f = self.every_order(lambda f: (
                    f.rc("a", 3, "one"), f.rc("a", 3, "all", status=status, unit_id=None)),
                    names="a", units_each=units)
                self.assertEqual(outcome(f, "a"), VOID)

    def test_units_may_differ_and_a_refusal_does_not_hide_an_acceptance(self):
        for status in COMMAND_OUTCOMES[1:]:
            with self.subTest(status=status.value):
                f = self.every_order(lambda f: (
                    f.rc("a", 3, "z-yes"), f.rc("a", 3, "a-no", status=status, unit_id=11)),
                    names="a", units_each=2)
                self.assertEqual(outcome(f, "a"), (TaskState.OUT_OF_CONTROL, 0, ExecutionVerdict.UNPROVEN))

    def test_second_acceptance_under_another_id_is_lost_in_either_order(self):
        for ids in ("xy", "yx"):
            f = sent_field("a")
            rep = f.step(3, *(f.rc("a", 3, i) for i in ids))
            # The ids carry no order of their own, so here, and only here, the first one counts
            self.assertEqual([a.authority_verdict for a in rep.acceptances],
                             [AuthorityVerdict.VERIFIED, AuthorityVerdict.REJECTED])
            self.assertEqual(outcome(f, "a"), (TaskState.OUT_OF_CONTROL, 1, ExecutionVerdict.UNKNOWN))
            f.restore()

    def test_replay_of_a_settled_receipt_adds_no_contradiction(self):
        for together in (False, True):
            f = sent_field("a")
            f.step(3, f.rc("a", 3, "yes"))
            replay = (f.rc("a", 3, "yes"),) if together else ()
            rep = f.step(3, f.rc("a", 3, "no", status=S.REJECTED), *replay)
            self.assertEqual(rep.acceptances[0].authority_verdict, AuthorityVerdict.REJECTED)
            self.assertEqual(outcome(f, "a"), PROVEN)


class BatchFallbackTests(BatchCase):
    """T0 still gives up control when told to; that is never credited to a doubtful command."""

    def test_fallback_happens_without_execution(self):
        for label, last, state in (
            ("revoked", {"status": S.REVOKED, **CLOSURE}, LeaseState.REVOKING),
            ("released", {"status": S.RELEASED, **CLOSURE}, LeaseState.RELEASED),
            ("wrong_seq", {"command_seq": 7}, LeaseState.UNKNOWN_HOLD),
        ):
            with self.subTest(fallback=label):
                f = self.every_order(lambda f: (
                    f.rc("a", 1, "early"), f.rc("a", 2, "same"), f.rc("a", 3, "end", **last), f.rc("b", 3)))
                self.assertEqual((f.state("a"), len(f.executes("a"))), (TaskState.OUT_OF_CONTROL, 0))
                self.assertNotEqual(f.verdict("a"), ExecutionVerdict.PROVEN)
                self.assertEqual(f.ctrl.machine.get_lease(f["a"].proposal.lease_id).state, state)
                self.assertEqual(outcome(f, "b"), PROVEN)

    def test_pause_answered_before_and_after_it_was_sent(self):
        def paused(names):
            f = Field(names)
            f.step(1, f.rc("a"))
            f.directives, f.pause_id = f.pause("a", 2)
            f.step(3, verb="guard")
            f.ctrl.mark_directives_submitted(f.directives)
            return f

        def facts(*dates):
            def _build(f):
                rel = _release_receipts(f.ctrl, f.directives, tick=3)[0]
                return tuple(dataclasses.replace(rel, receipt_id=f"rel-{d}", tick=d) for d in dates)
            return _build
        # Dated 2: T0 releases the units, but that is no answer to a pause sent at tick 3
        for dates, verdict in (((3,), ExecutionVerdict.PROVEN), ((2, 3), ExecutionVerdict.UNPROVEN),
                               ((2, 3, 9), ExecutionVerdict.UNPROVEN)):
            with self.subTest(dates=dates):
                f = self.every_order(facts(*dates), names="a", field=paused)
                self.assertEqual(f.ctrl.ledger.prove_execution(f.pause_id).verdict, verdict)
                self.assertIsNone(f.ctrl.machine.owner_of(f["a"].units[0]))


class FalseDateTests(BatchCase):
    """A date claimed before it came is worthless once the command has an early claim."""

    def test_false_date_is_void_whichever_claim_came_first(self):
        for order in (("early", "ahead"), ("ahead", "early"), None):
            with self.subTest(order=order):
                f = sent_field("a")
                claims = {"early": f.rc("a", 1, "early"), "ahead": f.rc("a", 5, "ahead")}
                if order is None:
                    f.step(3, *claims.values())
                else:
                    for name in order:
                        f.step(3, claims[name])
                f.restore()
                f.step(5, claims["ahead"], f.rc("a", 5, "relabelled"))
                self.assertEqual(outcome(f, "a"), WAITING)
                f.step(6, f.rc("a", 6, "real"))
                self.assertEqual(outcome(f, "a"), PROVEN)
                f.restore()

    def test_early_claim_found_last_withdraws_the_proof(self):
        f = sent_field("a")
        ahead = f.rc("a", 5, "ahead")
        f.step(3, ahead)
        f.step(5, ahead)
        self.assertEqual(outcome(f, "a"), PROVEN)     # nothing speaks against it yet
        self.assertTrue(f.record_effect("a", 6).suggested_plan_executed)
        f.step(6, f.rc("a", 1, "early"))
        for _ in range(2):
            self.assertEqual(f.ctrl.ledger.prove_execution(f["a"].moment_id).reason, "receipt_order_ambiguous")
            self.assertFalse(f.effect("a").suggested_plan_executed)
            f.restore()

    def test_false_date_outlives_its_evicted_receipt(self):
        f = sent_field("a", ledger=4)
        f.step(3, f.rc("a", 1, "early"), f.rc("a", 5, "ahead"))
        for i in range(2):      # wrong unit: read and refused by T0, names another lease
            f.step(3, *(f.rc("a", 3, f"n{i}{k}", lease_id=99) for k in range(3)))
        self.assertNotIn("ahead", {a.receipt_id for a in f.ctrl.ledger.acceptances})
        f.restore()
        f.step(5, f.rc("a", 5, "relabelled"))
        self.assertEqual((f.state("a"), f.executes("a")), (TaskState.PROPOSED, []))

    def test_batch_that_evicts_a_false_date_keeps_its_own_good_receipt(self):
        f = sent_field("a", ledger=4)
        f.step(3, f.rc("a", 1, "early"), f.rc("a", 5, "ahead"))
        f.step(3, *(f.rc("a", 3, f"n{k}", lease_id=99) for k in range(2)))
        # These two are logged first and push out both old records before "real" is logged
        f.step(3, f.rc("a", 3, "real"), *(f.rc("a", 2, f"m{k}", lease_id=99) for k in range(2)))
        self.assertEqual(outcome(f, "a"), PROVEN)
        f.restore()
        self.assertEqual(outcome(f, "a"), PROVEN)


class SnapshotTests(BatchCase):
    def test_v4_snapshot_that_stored_a_false_date_as_the_mark_still_loads(self):
        """#173 raised the mark itself to a false date; such v4 snapshots stay valid."""
        f = sent_field("a")
        f.step(3, f.rc("a", 1, "early"), f.rc("a", 5, "ahead"))
        snap = json.loads(f.ctrl.to_json())
        ahead = next(a for a in snap["body"]["ledger"]["acceptances"] if a["receipt_id"] == "ahead")
        snap["body"]["ledger"]["action_requests"][0].update(
            early_receipt_tick=5, early_receipt_record_id=ahead["record_id"])
        snap["sha256"] = canonical_digest(snap["body"])
        f.ctrl = SeatTaskDecisionController.from_dict(snap)
        f.restore()
        f.step(5, f.rc("a", 5, "relabelled"))
        self.assertEqual(outcome(f, "a"), WAITING)
        f.step(6, f.rc("a", 6, "real"))
        self.assertEqual(outcome(f, "a"), PROVEN)

    def test_batch_facts_cannot_be_edited_out_of_a_snapshot(self):
        f = sent_field("a")
        f.step(SENT, f.rc("a", SENT, "same"), f.rc("a", 1, "early"))
        for change in ({"early_receipt_tick": None, "early_receipt_record_id": None}, {"early_receipt_tick": 0}):
            snap = json.loads(f.ctrl.to_json())
            snap["body"]["ledger"]["action_requests"][0].update(change)
            snap["sha256"] = canonical_digest(snap["body"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                SeatTaskDecisionController.from_dict(snap)


if __name__ == "__main__":
    unittest.main()
