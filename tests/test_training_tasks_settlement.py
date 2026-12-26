"""Settlement of multi-unit commands under a finite evidence ledger (#177). Standard library only.

One command may cover several units that answer at different times, while the ledger keeps
evicting its oldest receipts. The rule under test: a request keeps every doubt about itself, so
eviction may cost a proof its support but can neither change what T0 does nor improve a verdict.
T0 state, execute transitions and verdicts are compared with a run that evicts nothing and with a
model written out here independently of the implementation.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import pickle
import random
import unittest

from tests.test_training_tasks import _release_receipts
from tests.test_training_tasks_receipts import Field
from tools.task_model import LeaseKind, LeaseState, ReceiptStatus, TaskState, canonical_digest
from training.tasks import (
    AcceptanceProvenance,
    AuthorityVerdict,
    ExecutionVerdict,
    SeatTaskDecisionController,
    evidence,
)

S, V = ReceiptStatus, ExecutionVerdict
SENT = 2
OUTCOMES = {"yes": S.ACCEPTED, "no": S.REJECTED, "cancel": S.CANCELLED, "lost": S.UNKNOWN}
# What missing evidence may turn a verdict into. None of these says the order did or did not run.
OPEN_VERDICTS = {V.PENDING, V.UNKNOWN, V.UNPROVEN}


def sent_field(names="a", units=2, **kw):
    f = Field(names, submit="", units_each=units, **kw)
    f.step(SENT)
    f.submit(*names)
    return f


def claim(f, unit, date, rid, outcome="yes", name="a"):
    """A claim about the ``unit``-th unit of a squad's command, or about all of it for None."""
    return f.rc(name, date, rid, unit_id=None if unit is None else f[name].units[unit],
                status=OUTCOMES[outcome])


def flood(f, now, count, tag="n"):
    """Unrelated receipts: they name a lease this seat never had."""
    f.step(now, *(f.rc("a", now, f"{tag}{now}-{i}", lease_id=99) for i in range(count)))


def held(f):
    return {a.receipt_id for a in f.ctrl.ledger.acceptances}


def request(f, name="a"):
    return next(r for r in f.ctrl.ledger.action_requests if r.moment_id == f[name].moment_id)


def pending(f, name="a"):
    lease = f.ctrl.machine.get_lease(f[name].proposal.lease_id)
    return {f[name].units.index(u) for u in lease.pending_ack_units}


def proof(f, name="a"):
    return f.ctrl.ledger.prove_execution(f[name].moment_id)


class ReportedDefectTests(unittest.TestCase):
    """Unit 2's false date is evicted after unit 1 really accepted, then repeated under a new id."""

    def partial(self, ledger, **kw):
        f = sent_field(ledger=ledger, **kw)
        f.step(3, claim(f, 0, 1, "early"), claim(f, 1, 5, "ahead"))
        f.step(3, claim(f, 0, 3, "one"))
        return f

    def assertHalf(self, f, name="a"):
        self.assertEqual((f.state(name), f.executes(name), pending(f, name)), (TaskState.PROPOSED, [], {1}))
        self.assertEqual((proof(f, name).verdict, proof(f, name).reason), (V.PENDING, "partial_batch_pending"))

    def kept_partial(self, ledger=5):
        """The false date is evicted, unit 1's record stays and still will after one more receipt."""
        f = sent_field(ledger=ledger)
        f.step(3, claim(f, 1, 5, "ahead"))
        f.step(3, claim(f, 0, 1, "early"))
        f.step(3, claim(f, 0, 3, "one"), *(f.rc("a", 2, f"n{i}", lease_id=99) for i in range(ledger - 2)))
        self.assertEqual({"ahead", "one"} & held(f), {"one"})
        return f

    def test_reported_sequence(self):
        """Capacity 5, three unrelated receipts: used to end accepted, executing and proven."""
        for ledger in (5, 2048):
            for date, reason in ((5, "receipt_order_ambiguous"), (6, "")):
                with self.subTest(ledger=ledger, date=date):
                    f = self.kept_partial(ledger)
                    f.restore()
                    self.assertHalf(f)
                    rep = f.step(date, claim(f, 1, date, "relabelled"))
                    self.assertEqual(rep.acceptances[0].authority_reason, reason)
                    for _ in range(2):
                        if reason:
                            self.assertHalf(f)
                        else:
                            self.assertEqual((f.state("a"), len(f.executes("a")), f.verdict("a")),
                                             (TaskState.EXECUTING, 1, V.PROVEN))
                        f.restore()

    def test_partial_acceptance_keeps_the_other_units_false_date(self):
        # Here unit 1's own record is evicted by the next receipt: its support goes, no doubt does
        for ledger in (5, 2048):
            with self.subTest(ledger=ledger):
                f = self.partial(ledger)
                flood(f, 3, ledger - 1)
                self.assertEqual({"early", "ahead", "one"} & held(f), {"one"})
                f.restore()
                self.assertHalf(f)
                rep = f.step(5, claim(f, 1, 5, "relabelled"))
                self.assertEqual(rep.acceptances[0].authority_reason, "receipt_order_ambiguous")
                f.restore()
                self.assertHalf(f)
                # The host's later answer still completes the command unit 1 had already accepted
                f.step(6, claim(f, 1, 6, "real"))
                self.assertEqual((f.state("a"), len(f.executes("a"))), (TaskState.EXECUTING, 1))
                self.assertEqual(f.verdict("a"), V.PENDING)
                f.restore()

    def test_receipts_of_an_ended_lease_and_of_a_busy_squad_do_the_evicting(self):
        f = self.partial(7, names="abc")
        f.step(3, *(claim(f, u, 3, f"c{u}", name="c") for u in (0, 1)))
        directives, _ = f.pause("c", 4)
        f.ctrl.mark_directives_submitted(directives)
        f.step(4, *_release_receipts(f.ctrl, directives, tick=4))
        rep = f.step(4, *(claim(f, 0, 4, f"old{i}", name="c") for i in range(3)))
        self.assertEqual({a.authority_reason for a in rep.acceptances}, {"stale_closed_lease"})
        self.assertNotIn("ahead", held(f))
        f.restore()
        f.step(5, claim(f, 1, 5, "relabelled"), *(claim(f, u, 5, f"b{u}", name="b") for u in (0, 1)))
        self.assertHalf(f)
        self.assertEqual((f.state("b"), f.verdict("b")), (TaskState.EXECUTING, V.PROVEN))
        f.restore()

    def test_false_date_is_kept_even_if_the_early_claim_comes_last(self):
        for ledger in (5, 2048):
            with self.subTest(ledger=ledger):
                f = sent_field(ledger=ledger)
                f.step(3, claim(f, 1, 5, "ahead"), claim(f, 0, 3, "one"))
                flood(f, 3, ledger)
                f.step(4, claim(f, 0, 1, "early"))
                f.restore()
                f.step(5, claim(f, 1, 5, "relabelled"))
                self.assertEqual((f.state("a"), f.executes("a")), (TaskState.PROPOSED, []))

    def test_only_the_false_date_itself_is_void(self):
        f = self.kept_partial()
        f.step(5, claim(f, 1, 4, "delivered-late"))     # a real date before the false one
        self.assertEqual((f.state("a"), f.verdict("a")), (TaskState.EXECUTING, V.PROVEN))
        f.restore()


class Model:
    """What the claims delivered so far allow, computed without looking at the implementation."""

    def __init__(self, units):
        self.waiting, self.open, self.executed = set(range(units)), True, 0
        self.early, self.false, self.used = False, set(), []
        self.conflict, self.lost, self.refused = False, False, False

    def step(self, now, batch):
        self.early |= any(date < SENT for _, date, _ in batch)
        self.false |= {date for _, date, _ in batch if date > now}
        usable = [c for c in batch if SENT <= c[1] <= now and not self.doubtful(c[1])]
        if self.open:
            clash = [c for c in usable if any(c[0] == o[0] and c[2] != o[2] for o in usable)]
            self.conflict |= bool(clash)
            usable = [c for c in usable if c not in clash]
        for unit, date, outcome in sorted(usable, key=lambda c: (c[1], list(OUTCOMES).index(c[2]), c[0])):
            if outcome == "yes" and self.open and unit in self.waiting:
                self.waiting.discard(unit)
                self.used.append(date)
                if not self.waiting:
                    self.executed, self.open = 1, False
            elif outcome == "yes" and (self.open or self.executed) and not self.refused:
                self.open, self.lost = False, True          # a second acceptance: T0 gives up
            elif outcome != "yes" and self.open and not (outcome == "cancel" and unit not in self.waiting):
                self.open, self.refused = False, True
                self.used.append(date)

    def doubtful(self, date):
        return self.early and (date <= SENT or date in self.false)

    @property
    def proven(self):
        return bool(self.executed) and not (
            self.conflict or self.lost or any(self.doubtful(d) for d in self.used))


class EvictionNeverHelpsTests(unittest.TestCase):
    def assertWeaker(self, small, full, name="a"):
        """Same T0, and a verdict that is the same or says less."""
        self.assertEqual(small.ctrl.machine.to_dict(), full.ctrl.machine.to_dict())
        got, want = small.verdict(name), full.verdict(name)
        self.assertTrue(got == want or got in OPEN_VERDICTS, (got, want))
        if proof(full, name).reason == "conflicting_receipts":
            self.assertEqual(got, V.UNPROVEN)

    def advance(self, small, full, model, now, batch, label):
        """Deliver ``batch`` with and without eviction and compare both with the model."""
        for f in (small, full):
            f.step(now, *(claim(f, u, d, f"c{now}-{i}", o) for i, (u, d, o) in enumerate(batch)))
            flood(f, now, 5)        # evicts everything said so far from the small ledger
        model.step(now, batch)
        with self.subTest(case=label, now=now, batch=batch):
            self.assertWeaker(small, full)
            self.assertEqual(len(small.executes("a")), model.executed)
            self.assertEqual(full.verdict("a") == V.PROVEN, model.proven)
            self.assertEqual(small.state("a") == TaskState.EXECUTING, bool(model.executed) and not model.lost)

    def play(self, start, units, steps, label):
        """Run ``steps``, saving and restoring the small ledger every time and the full one at the end."""
        small, full = (pickle.loads(s) for s in start)
        model = Model(units)
        for now, batch in steps:
            self.advance(small, full, model, now, batch, (units, steps, label))
            small.restore()
        full.restore()              # nothing evicted: every kept fact must have its record
        return small, full

    def starts(self, units):
        return tuple(pickle.dumps(sent_field(units=units, ledger=n)) for n in (5, 2048))

    def test_two_units_every_short_history(self):
        """All histories of up to three single claims, delivered at ticks 3, 4 and 5."""
        facts = [(u, d, "yes") for u in (0, 1) for d in (1, 2, 5)] + [
            (u, "now", o) for u in (0, 1) for o in OUTCOMES]
        histories = [h for h in itertools.product(facts, repeat=3)
                     if h[0][0] == 0      # the units are interchangeable
                     and sum(o != "yes" for _, _, o in h) <= 1 and h[2][1] in ("now", 5)]
        self.assertGreater(len(histories), 500)
        small, full = self.starts(2)
        after = {(): pickle.dumps((pickle.loads(small), pickle.loads(full), Model(2)))}
        for length in (1, 2, 3):        # each prefix is played once and continued from its saved state
            now = 2 + length
            for prefix in dict.fromkeys(h[:length] for h in histories):
                small, full, model = pickle.loads(after[prefix[:-1]])
                unit, date, outcome = prefix[-1]
                self.advance(small, full, model, now, [(unit, now if date == "now" else date, outcome)], prefix)
                small.restore()
                if length < 3:
                    after[prefix] = pickle.dumps((small, full, model))

    def test_one_to_three_units_random_batches(self):
        rng = random.Random(177)
        for units in (1, 2, 3):
            start = self.starts(units)
            for case in range(40):
                steps = [(now, [
                    (rng.randrange(units), rng.choice((1, 2, now, now, now, 5, 6)),
                     rng.choice(("yes",) * 6 + tuple(OUTCOMES)))
                    for _ in range(rng.randint(0, 3))]) for now in (3, 4, 5, 6)]
                self.play(start, units, steps, case)

    def test_each_combination_of_unit_outcomes(self):
        """Every unit gets one outcome or none, one per tick or all at once."""
        for units in (1, 2, 3):
            start = self.starts(units)
            for combo in itertools.combinations_with_replacement((None, *OUTCOMES), units):
                orders = {tuple(p) for p in itertools.permutations(enumerate(combo))} if units < 3 else {
                    tuple(enumerate(combo)), tuple(enumerate(combo))[::-1]}
                for order, together in itertools.product(sorted(orders, key=repr), (False, True)):
                    told = [(u, o) for u, o in order if o]
                    if together:
                        steps = [(3, [(u, 3, o) for u, o in told])]
                    else:
                        steps = [(3 + i, [(u, 3 + i, o)]) for i, (u, o) in enumerate(told)]
                    small, full = self.play(start, units, steps, combo)
                    said = {o for _, o in told}
                    if said == {"yes"} and len(told) == units:
                        self.assertEqual(full.verdict("a"), V.PROVEN)
                    elif said <= {"yes"}:
                        self.assertEqual((full.verdict("a"), len(pending(full))), (V.PENDING, units - len(told)))
                    else:
                        self.assertEqual((full.executes("a"), full.state("a")), ([], TaskState.OUT_OF_CONTROL))
                        if "yes" in said:       # some unit did take the order: never "not executed"
                            self.assertFalse({full.verdict("a"), small.verdict("a")} & {V.REJECTED, V.CANCELLED})


class KeptFactTests(unittest.TestCase):
    """Each fact that withholds a receipt or refuses a proof, after its record is gone."""

    def test_withheld_contradiction_stays_withheld(self):
        for ledger in (5, 2048):
            with self.subTest(ledger=ledger):
                f = sent_field(ledger=ledger)
                f.step(3, claim(f, 0, 3, "one"), claim(f, 1, 3, "yes"), claim(f, 1, 3, "no", "no"))
                flood(f, 3, ledger)
                self.assertFalse({"yes", "no", "one"} & held(f))
                f.restore()
                f.step(4, claim(f, 1, 3, "yes"))
                self.assertEqual((f.state("a"), f.executes("a"), pending(f)), (TaskState.PROPOSED, [], {1}))
                # As before: a fresh answer moves T0, but the command stays unproven
                f.step(5, claim(f, 1, 5, "fresh"))
                self.assertEqual((f.state("a"), f.verdict("a")), (TaskState.EXECUTING, V.UNPROVEN))
                f.restore()

    def test_acceptance_of_one_unit_outlives_a_later_refusal(self):
        for ledger, outcome in itertools.product((5, 6, 2048), ("no", "cancel", "lost")):
            with self.subTest(ledger=ledger, outcome=outcome):
                f = sent_field(ledger=ledger)
                f.step(3, claim(f, 0, 3, "one"))
                if ledger < 2048:
                    flood(f, 3, ledger)
                f.step(4, claim(f, 1, 4, "two", outcome))
                for _ in range(2):
                    self.assertEqual(f.verdict("a"), V.UNPROVEN)
                    self.assertFalse(f.record_effect("a", 5).unexecuted_proposal)
                    f.restore()

    def test_acceptance_reported_after_the_refusal_is_not_denied(self):
        for outcome in ("no", "cancel"):
            with self.subTest(outcome=outcome):
                f = sent_field()
                f.step(3, claim(f, 0, 3, "one", outcome))
                self.assertIn(f.verdict("a"), (V.REJECTED, V.CANCELLED))
                rep = f.step(4, claim(f, 1, SENT, "two"))
                self.assertEqual(rep.acceptances[0].authority_reason, "accepted_for_non_active_lease")
                self.assertEqual((f.verdict("a"), f.executes("a")), (V.UNPROVEN, []))
                f.restore()
                # Its date becoming doubtful later does not make the saved state invalid
                f.step(5, claim(f, 0, 1, "early"))
                f.restore()
                # The same unit changing its answer stays settled by the first one, as before
                g = sent_field()
                g.step(3, claim(g, 0, 3, "one", outcome))
                before = g.verdict("a")
                g.step(4, claim(g, 0, 4, "again"))
                self.assertEqual(g.verdict("a"), before)
                g.restore()

    def test_already_read_receipt_does_not_contradict_a_new_one(self):
        for ledger in (5, 2048):
            with self.subTest(ledger=ledger):
                f = sent_field(ledger=ledger)
                bad = dataclasses.replace(claim(f, 1, 3, "bad", "no"), order_verb="move")
                self.assertEqual(f.step(3, bad).acceptances[0].authority_reason, "receipt_order_verb_mismatch")
                flood(f, 3, min(ledger, 400))       # within the window in which ids are remembered
                f.restore()
                f.step(4, bad, claim(f, 0, 4, "one"), claim(f, 1, 4, "two"))
                self.assertEqual((f.state("a"), f.verdict("a")), (TaskState.EXECUTING, V.PROVEN))
                # One that T0 could not date yet has not been read, and does contradict
                g = sent_field(ledger=ledger)
                ahead = claim(g, 1, 4, "ahead", "no")
                g.step(3, ahead)
                flood(g, 3, min(ledger, 400))
                g.restore()
                g.step(4, ahead, claim(g, 1, 4, "two"))
                self.assertEqual((g.state("a"), g.verdict("a")), (TaskState.PROPOSED, V.UNPROVEN))

    def test_reused_id_found_beyond_the_id_window(self):
        f = sent_field("ab", units=1, ledger=5, max_seen_receipt_ids=1)
        f.step(3, claim(f, 0, 3, "shared"))
        flood(f, 3, 1)
        f.step(4, claim(f, 0, 4, "shared", name="b"))
        for _ in range(2):
            self.assertEqual((f.verdict("a"), f.verdict("b")), (V.UNPROVEN, V.UNPROVEN))
            flood(f, 4, 4, tag="m")             # a's record leaves first; b's own is still there
            self.assertEqual("shared" in held(f), _ == 0)
            f.restore()

    def test_command_declared_unsent_cannot_be_sent_once_the_record_is_gone(self):
        f = sent_field(units=2, ledger=5)
        g = Field("a", submit="", units_each=2, ledger=5)
        g.ctrl.record_unexecuted_proposals((g["a"].proposal.proposal_id,), tick=0)
        flood(g, 1, 5)
        g.restore()
        with self.assertRaisesRegex(ValueError, "not submitted"):
            g.submit("a")
        rep = g.step(2, claim(g, 0, 2, "one"), claim(g, 1, 2, "two"))
        self.assertEqual({a.authority_reason for a in rep.acceptances}, {"request_recorded_as_not_submitted"})
        self.assertEqual((g.verdict("a"), g.executes("a")), (V.NOT_SUBMITTED, []))
        self.assertFalse(request(f).declared_unsent)

    def test_lease_closed_by_the_host_is_not_a_proven_withdrawal(self):
        closed = {"command_seq": 0, "unit_id": None, "order_verb": "", "action_id": None}
        for count in (0, 4):
            with self.subTest(noise=count):
                f = Field("a", units_each=2, ledger=5)
                f.step(1, claim(f, 0, 1, "one"), claim(f, 1, 1, "two"))
                directives, mid = f.pause("a", 2)
                f.ctrl.mark_directives_submitted(directives)
                f.step(3, f.rc("a", 3, "gone", status=S.REVOKED, reason="control_lost", **closed), verb="guard")
                flood(f, 3, count + 1)
                self.assertEqual("gone" in held(f), not count)
                f.step(4, *_release_receipts(f.ctrl, directives, tick=4), verb="guard")
                for _ in range(2):
                    self.assertEqual(f.ctrl.ledger.prove_execution(mid).reason, "host_closed_lease:control_lost")
                    f.restore()

    def test_effect_is_withdrawn_when_t0_loses_the_command_with_a_full_ledger(self):
        f = sent_field(ledger=5)
        flood(f, 2, 5)
        f.step(3, claim(f, 0, 3, "one"), claim(f, 1, 3, "two"))
        self.assertTrue(f.record_effect("a", 4).suggested_plan_executed)
        f.step(4, claim(f, 1, 4, "again"))
        self.assertEqual((f.state("a"), f.verdict("a")), (TaskState.OUT_OF_CONTROL, V.UNKNOWN))
        self.assertFalse(f.effect("a").suggested_plan_executed)
        f.restore()


class ReclaimTests(unittest.TestCase):
    """Keeping doubts must not keep receipts: settled and open commands alike are evicted in order."""

    ENDS = {
        "confirmed": lambda f: (claim(f, 0, 3, "e0"), claim(f, 1, 3, "e1")),
        "rejected": lambda f: (claim(f, 0, 3, "e0", "no"),),
        "cancelled": lambda f: (claim(f, None, 3, "e0", "cancel"),),
        "lost": lambda f: (claim(f, 0, 3, "e0"), claim(f, 1, 3, "e1", "lost")),
        "released": lambda f: (f.rc("a", 3, "e0", status=S.RELEASED, command_seq=0, unit_id=None,
                                    order_verb="", action_id=None),),
        "timeout": lambda f: (),
    }

    def test_ended_command_frees_the_ledger_and_revives_nothing(self):
        for end, build in self.ENDS.items():
            with self.subTest(end=end):
                f = sent_field("ab", ledger=5, receipt_timeout_ticks=4)
                f.step(3, claim(f, 0, 1, "early"), claim(f, 1, 9, "ahead"))
                f.step(3, *build(f), *(claim(f, u, 3, f"b{u}", name="b") for u in (0, 1)))
                f.step(7)
                state, runs = f.state("a"), len(f.executes("a"))
                self.assertEqual(runs, end == "confirmed")
                for now in (7, 8):
                    flood(f, now, 4)
                    f.restore()
                ledger = f.ctrl.ledger
                self.assertEqual(len(ledger.acceptances), 5)
                self.assertTrue(all(a.lease_id == 99 for a in ledger.acceptances))
                rep = f.step(9, claim(f, 0, 9, "x"), claim(f, 1, 9, "ahead"))
                self.assertNotIn(AuthorityVerdict.VERIFIED, {a.authority_verdict for a in rep.acceptances})
                self.assertEqual((f.state("a"), len(f.executes("a"))), (state, runs))
                self.assertNotEqual(f.verdict("a"), V.PROVEN)
                self.assertEqual(f.state("b"), TaskState.EXECUTING)
                f.restore()

    def test_facts_leave_with_their_request_and_the_command_then_fails_closed(self):
        f = sent_field(ledger=5)
        f.step(3, claim(f, 0, 1, "early"), claim(f, 1, 5, "ahead"), claim(f, 0, 3, "one"))
        filler = [dataclasses.replace(
            request(f), record_id=f"req-2-{100 + i}", moment_id=None, lease_id=99, false_dates=(),
            early_receipt_tick=None, early_receipt_record_id=None, accepted_units=()) for i in range(5)]
        for r in filler:
            f.ctrl.ledger.add_action_request(r)
        self.assertEqual([r.lease_id for r in f.ctrl.ledger.action_requests], [99] * 5)
        rep = f.step(5, claim(f, 1, 5, "relabelled"), claim(f, 1, 4, "real"))
        self.assertEqual({a.authority_reason for a in rep.acceptances}, {"no_unique_matching_request"})
        self.assertEqual((f.state("a"), f.executes("a")), (TaskState.PROPOSED, []))

    def test_history_of_a_command_not_yet_created_stays_finite(self):
        """Evicted before the command existed: out of reach, as documented. Held: it counts."""
        for count, early in ((0, 1), (5, None)):
            twin = Field("ab", units_each=2)
            f = Field("ab", propose="a", submit="a", units_each=2, ledger=5)
            f.step(1, claim(twin, 0, 1, "before", name="b"))
            flood(f, 1, count)
            f.propose("b", 1)
            self.assertEqual(request(f, "b").early_receipt_tick, early)

    def test_number_of_kept_facts_is_bounded_and_fails_closed(self):
        f = sent_field(ledger=5, receipt_timeout_ticks=2000)
        f.step(3, claim(f, 0, 1, "early"), claim(f, 0, 3, "one"))
        last = 10 + evidence.MAX_FALSE_DATES
        for order in (range(10, last + 5), reversed(range(10, last + 5))):
            g = pickle.loads(pickle.dumps(f))
            dates = list(order)
            for i in range(0, len(dates), 90):
                g.step(3, *(claim(g, 1, d, f"d{d}") for d in dates[i:i + 90]))
            g.restore()
            r = request(g)
            self.assertEqual((r.false_dates, r.false_dates_from), (tuple(range(10, last)), last))
            self.assertTrue(r.answerable_at(9))
            self.assertFalse(r.answerable_at(10) or r.answerable_at(last + 1000))
            g.step(9, claim(g, 1, 9, "real"))
            self.assertEqual(g.state("a"), TaskState.EXECUTING)
        g = pickle.loads(pickle.dumps(f))
        for i in range(evidence.MAX_CONFLICTING_IDS // 64 + 1):
            g.step(3, *(claim(g, 1, 3, f"x{i}-{k}", o) for k, o in enumerate(("yes", "no") * 32)))
        g.restore()
        self.assertEqual(len(request(g).conflicting_ids), evidence.MAX_CONFLICTING_IDS)
        g.step(4, claim(g, 1, 4, "fresh"))
        self.assertEqual((g.state("a"), g.verdict("a")), (TaskState.PROPOSED, V.UNPROVEN))


class SettlementSnapshotTests(unittest.TestCase):
    def load(self, f, change):
        snap = json.loads(f.ctrl.to_json())
        raw = next(r for r in snap["body"]["ledger"]["action_requests"] if r["moment_id"] == f["a"].moment_id)
        raw.update(change(raw) if callable(change) else change)
        snap["sha256"] = canonical_digest(snap["body"])
        return SeatTaskDecisionController.from_dict(snap)

    def test_kept_facts_cannot_be_edited_in_a_snapshot(self):
        f = sent_field()
        f.step(3, claim(f, 0, 1, "early"), claim(f, 1, 5, "ahead"), claim(f, 0, 3, "one"),
               claim(f, 1, 3, "y"), claim(f, 1, 3, "n", "no"))
        r = request(f)
        self.assertEqual((r.false_dates, r.accepted_units, r.conflicting_ids, r.receipts_conflict),
                         ((5,), (10,), ("n", "y"), True))
        self.load(f, {})
        for change in (
            {"false_dates": []}, {"false_dates": [5, 6]}, {"false_dates": [6, 5]}, {"false_dates_from": 5},
            {"accepted_units": []}, {"accepted_units": [10, 11]}, {"accepted_units": [10, 99]},
            {"receipts_conflict": False}, {"receipts_conflict": False, "conflicting_ids": []},
            {"conflicting_ids": ["n"]}, {"conflicting_ids": ["n", "y", "z"]},
            {"declared_unsent": True}, {"host_closure": "timeout"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(f, change)
        for name in ("false_dates", "false_dates_from", "receipts_conflict", "conflicting_ids",
                     "accepted_units", "host_closure", "declared_unsent"):
            with self.subTest(missing=name), self.assertRaises(ValueError):
                self.load(f, lambda raw: raw.pop(name) and {} or {})

    def test_v4_snapshot_is_refused_because_it_may_have_lost_a_fact(self):
        f = sent_field()
        for part in ("controller", "evidence"):
            snap = json.loads(f.ctrl.to_json())
            (snap if part == "controller" else snap["body"]["ledger"])["schema"] = f"aoe2.training.tasks.{part}.v4"
            snap["sha256"] = canonical_digest(snap["body"])
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, "unsupported .* schema"):
                SeatTaskDecisionController.from_dict(snap)

    def test_date_ahead_of_a_rolled_back_clock_still_restores(self):
        """Submitted at 5, which only a denied proposal had shown; the next frame says 3."""
        f = Field("ab", propose="a", submit="", units_each=2, max_active_tasks_per_seat=1)
        f.step(1)
        f.ctrl.register_goal(dataclasses.replace(f.ctrl.machine.goals()["g-a"], goal_id="g-b"))
        denied = f.ctrl.propose_squad_task(
            goal_id="g-b", squad_id="b", unit_ids=f.units["b"], lease_kind=LeaseKind.SQUAD,
            observation_or_frame=f.obs(5, verb="idle"))
        self.assertFalse(denied.proposal_outcome.accepted)
        f.submit("a")
        f.step(3, claim(f, 0, 5, "x"))
        self.assertEqual((request(f).submitted_tick, f.executes("a")), (5, []))
        f.restore()

    def test_untrusted_copies_teach_a_request_nothing(self):
        f = sent_field()
        before = request(f)
        f.step(3, claim(f, 0, 1, "early"), claim(f, 1, 5, "ahead"), claim(f, 0, 3, "one"),
               receipt_provenance=AcceptanceProvenance.UNPROVEN_SOURCE)
        self.assertEqual(request(f), before)
        f.step(4, claim(f, 0, 4, "r0"), claim(f, 1, 4, "r1"))
        self.assertEqual(f.verdict("a"), V.PROVEN)
        self.assertEqual(f.ctrl.machine.get_lease(f["a"].proposal.lease_id).state, LeaseState.ACTIVE)


if __name__ == "__main__":
    unittest.main()
