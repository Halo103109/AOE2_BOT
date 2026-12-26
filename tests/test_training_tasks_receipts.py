"""Receipt authority regressions for training.tasks (#169). Standard library only, no simulator.

Several squads of one seat run real T0 leases through one controller; the test plays the host.
Covers a receipt id shared by two squads, and host claims about commands that were never sent
or not sent yet. Every negative case has an untouched counterpart that must succeed.
"""
from __future__ import annotations

import dataclasses
import json
import unittest

from tests.test_training_tasks import _accept_receipts, _obs, _release_receipts, _unit
from tools.task_model import (
    EventKind,
    Goal,
    LeaseKind,
    ObservedContact,
    ReceiptStatus,
    TaskConfig,
    TaskEvent,
    TaskState,
    TransitionKind,
    canonical_digest,
)
from training.tasks import (
    AcceptanceProvenance,
    AuthorityVerdict,
    CausalAttributionStatus,
    CausalBoundary,
    ContinueHoldBaselineScorer,
    ExecutionVerdict,
    ForcedCandidateScorer,
    ObservedEffectRecord,
    SeatTaskDecisionController,
    TaskEvidenceLedger,
    attribute_execution,
)
from training.tasks.evidence import request_effect_visible

MATCH = "m-receipts"
TARGET = ObservedContact(50, 7, "villager", (30.0, 10.0), hp=25.0)
COMMAND_OUTCOMES = (
    ReceiptStatus.ACCEPTED, ReceiptStatus.REJECTED, ReceiptStatus.CANCELLED, ReceiptStatus.UNKNOWN,
)


class Squad:
    def __init__(self, name, units, rep):
        self.name, self.units = name, units
        self.proposal = rep.proposal_outcome.order_proposal
        self.tid = rep.proposal_outcome.task.task_id
        self.moment_id = rep.moment.moment_id


class Field:
    """One seat, one squad per name, each with its own unit, goal, task and lease."""

    def __init__(self, names="ab", *, submit=None, units_each=1, **config):
        config = {"event_debounce_ticks": 1, "receipt_timeout_ticks": 20, **config}
        self.ctrl = SeatTaskDecisionController(
            MATCH, 2, task_config=TaskConfig(**config), scorer=ContinueHoldBaselineScorer()
        )
        self.units = {n: tuple(10 * (i + 1) + k for k in range(units_each)) for i, n in enumerate(names)}
        self.squads = {}
        for name, units in self.units.items():
            self.ctrl.register_goal(
                Goal(f"g-{name}", MATCH, 2, "raid", target_contact_id=50, preferred_units=units)
            )
            self.squads[name] = Squad(name, units, self.ctrl.propose_squad_task(
                goal_id=f"g-{name}", squad_id=name, unit_ids=units, lease_kind=LeaseKind.SQUAD,
                observation_or_frame=self.obs(0, verb="idle"), lease_ttl_ticks=80, commitment_ticks=40,
            ))
        self.submit(*(names if submit is None else submit))

    def __getitem__(self, name):
        return self.squads[name]

    def obs(self, tick, *, verb="attack"):
        return _obs(
            tick, match_id=MATCH, visible_contacts=(TARGET,),
            own_units=tuple(
                _unit(u, pos=(10.0 + 0.3 * tick, 4.0 + u), order_verb=verb,
                      order_target=50 if verb == "attack" else 0)
                for units in self.units.values() for u in units
            ),
        )

    def submit(self, *names):
        for n in names:
            self.ctrl.mark_proposals_submitted((self[n].proposal.proposal_id,))

    def rc(self, name, tick=1, rid=None, **changes):
        """The exact receipt a host would send for this squad's first command."""
        rc = _accept_receipts(self.ctrl, (self[name].proposal,), tick=tick)[0]
        return dataclasses.replace(rc, receipt_id=rid or f"r-{name}", **changes)

    def step(self, tick, *receipts, verb="attack", **kw):
        return self.ctrl.step(self.obs(tick, verb=verb), receipts=receipts, extract_events=False, **kw)

    def pause(self, name, tick):
        sq = self[name]
        rep = self.step(tick, external_events=(TaskEvent(
            f"pause-{tick}", MATCH, 2, tick, EventKind.CUSTOM, "probe",
            subject_units=sq.units, task_id=sq.tid,
        ),), scorer=ForcedCandidateScorer("interrupt_pause"))
        return rep.machine_result.lease_directives, rep.moments[0].moment_id

    def verdict(self, name):
        return self.ctrl.ledger.prove_execution(self[name].moment_id).verdict

    def state(self, name):
        return self.ctrl.machine.get_task(self[name].tid).state

    def executes(self, name):
        return [t for t in self.ctrl.machine.transitions()
                if t.kind == TransitionKind.EXECUTE and t.task_id == self[name].tid]

    def record_effect(self, name, end_tick):
        """Layer 5 as the surrogate writes it: whatever the proof and this seat's view support."""
        sq, ledger = self[name], self.ctrl.ledger
        req = next(r for r in ledger.action_requests if r.moment_id == sq.moment_id)
        seen = request_effect_visible(req, self.obs(end_tick))
        status, executed, unexecuted = attribute_execution(
            ledger.prove_execution(sq.moment_id), effect_observed=seen)
        ledger.add_effect(ObservedEffectRecord(
            record_id=ledger.next_id("eff", 2), moment_id=sq.moment_id, match_id=MATCH,
            match_generation=1, seat=2, task_id=sq.tid, goal_id=f"g-{name}", squad_id=name,
            start_tick=0, end_tick=end_tick, unit_ids=sq.units,
            start_positions={u: (10.0, 4.0 + u) for u in sq.units},
            end_positions={u: (10.0 + 0.3 * end_tick, 4.0 + u) for u in sq.units},
            mean_displacement=0.3 * end_tick, start_total_hp=100.0, end_total_hp=100.0, hp_delta=0.0,
            units_lost=0, under_attack_ticks=0, final_task_state=self.state(name).value,
            completed=False, abandoned=False, invalidated=False, out_of_control=False,
            yielded_to_base=False, visible_enemies_start=1, visible_enemies_end=1,
            visible_hazards_seen=(), target_visible_start=True, target_visible_end=True,
            causal_boundary=CausalBoundary(status, executed, unexecuted, effect_observed=seen),
        ))
        return self.effect(name)

    def effect(self, name):
        return next(e.causal_boundary for e in self.ctrl.ledger.observed_effects
                    if e.moment_id == self[name].moment_id)

    def restore(self):
        raw = self.ctrl.to_json()
        self.ctrl = SeatTaskDecisionController.from_json(raw, scorer=ContinueHoldBaselineScorer())
        assert self.ctrl.to_json() == raw
        self.ctrl.ledger.verify_layer_separation()


class SharedReceiptIdTests(unittest.TestCase):
    def assertVoid(self, field, *names):
        """Neither live nor after an exact save/restore may these squads count as proven."""
        for _ in range(2):
            for n in names:
                proof = field.ctrl.ledger.prove_execution(field[n].moment_id)
                self.assertEqual((proof.verdict, proof.reason),
                                 (ExecutionVerdict.UNPROVEN, "conflicting_receipts"), n)
            field.restore()

    def test_distinct_ids_prove_both_squads(self):
        f = Field()
        rep = f.step(1, f.rc("a"), f.rc("b"))
        self.assertEqual([a.status for a in rep.acceptances], ["accepted", "accepted"])
        for n in "ab":
            self.assertEqual(f.record_effect(n, 2).attribution_status,
                             CausalAttributionStatus.EXECUTED_AND_OBSERVED)
        f.restore()
        self.assertEqual([f.verdict(n) for n in "ab"], [ExecutionVerdict.PROVEN] * 2)
        self.assertEqual([f.state(n) for n in "ab"], [TaskState.EXECUTING] * 2)

    def test_id_reused_by_another_squad_voids_the_older_proof(self):
        for first, second in ("ab", "ba"):
            for restore_first in (False, True):
                with self.subTest(first=first, restore_first=restore_first):
                    f = Field("abc")
                    f.step(1, f.rc(first, rid="r"), f.rc("c"))
                    f.step(2)
                    self.assertEqual(f.verdict(first), ExecutionVerdict.PROVEN)
                    self.assertTrue(f.record_effect(first, 2).suggested_plan_executed)
                    self.assertTrue(f.record_effect("c", 2).suggested_plan_executed)
                    if restore_first:
                        f.restore()
                    rep = f.step(3, f.rc(second, tick=3, rid="r"))
                    self.assertEqual(rep.acceptances[0].authority_verdict, AuthorityVerdict.CONFLICTING)
                    self.assertIsNone(rep.acceptances[0].moment_id)
                    self.assertVoid(f, first)
                    # The clashing receipt starts nothing and grants nothing
                    self.assertNotEqual(f.verdict(second), ExecutionVerdict.PROVEN)
                    self.assertEqual((f.state(second), f.executes(second)), (TaskState.PROPOSED, []))
                    self.assertEqual(rep.machine_result.lease_directives, ())
                    # The observed facts stay; only the claim that our order caused them goes
                    self.assertEqual(f.effect(first).attribution_status,
                                     CausalAttributionStatus.UNKNOWN_HOST_OUTCOME)
                    self.assertFalse(f.effect(first).suggested_plan_executed)
                    self.assertTrue(f.effect(first).effect_observed)
                    # The unrelated squad is untouched
                    self.assertEqual(f.verdict("c"), ExecutionVerdict.PROVEN)
                    self.assertTrue(f.effect("c").suggested_plan_executed)

    def test_a_conflicted_command_stays_unproven_even_with_a_fresh_receipt(self):
        f = Field()
        f.step(1, f.rc("a", rid="r"))
        f.step(2, f.rc("b", tick=2, rid="r"))
        f.step(3, f.rc("b", tick=2, rid="r"), f.rc("a", rid="r"))
        self.assertVoid(f, "a")
        self.assertEqual(f.executes("b"), [])
        f.step(4, f.rc("b", tick=4, rid="fresh"))
        self.assertVoid(f, "a", "b")

    def test_same_batch_is_void_in_both_orders(self):
        for order in ("ab", "ba"):
            with self.subTest(order=order):
                f = Field()
                rep = f.step(1, *(f.rc(n, rid="r") for n in order))
                self.assertEqual({a.authority_verdict for a in rep.acceptances}, {AuthorityVerdict.CONFLICTING})
                for n in "ab":
                    self.assertNotEqual(f.verdict(n), ExecutionVerdict.PROVEN)
                    self.assertEqual((f.state(n), f.executes(n)), (TaskState.PROPOSED, []))
                f.restore()

    def test_exact_repeats_stay_idempotent(self):
        f = Field()
        a, b = f.rc("a"), f.rc("b")
        rep = f.step(1, a, b, a)
        self.assertEqual(rep.acceptances[2].authority_verdict, AuthorityVerdict.DUPLICATE_IGNORED)
        f.restore()
        rep = f.step(2, b, a)
        self.assertEqual({x.authority_verdict for x in rep.acceptances}, {AuthorityVerdict.DUPLICATE_IGNORED})
        for n in "ab":
            self.assertEqual((f.verdict(n), len(f.executes(n))), (ExecutionVerdict.PROVEN, 1))
            self.assertTrue(f.record_effect(n, 3).suggested_plan_executed)
        f.restore()

    def test_one_shared_id_voids_a_whole_multi_unit_command(self):
        f = Field(units_each=2)
        both = _accept_receipts(f.ctrl, (f["a"].proposal,), tick=1)
        f.step(1, *both)
        self.assertEqual(f.verdict("a"), ExecutionVerdict.PROVEN)
        f.step(2, f.rc("b", tick=2, rid=both[1].receipt_id))
        self.assertVoid(f, "a")

    def test_shared_id_also_voids_a_negative_outcome(self):
        f = Field()
        f.step(1, f.rc("a", rid="r", status=ReceiptStatus.REJECTED))
        self.assertEqual(f.verdict("a"), ExecutionVerdict.REJECTED)
        f.step(2, f.rc("b", tick=2, rid="r"))
        self.assertVoid(f, "a")

    def test_shared_id_voids_a_proven_withdrawal(self):
        f = Field()
        f.step(1, f.rc("a"))
        directives, mid = f.pause("a", 2)
        f.ctrl.mark_directives_submitted(directives)
        f.step(3, *_release_receipts(f.ctrl, directives, tick=3, prefix="rel"), verb="guard")
        rid = f.ctrl.ledger.acceptances[-1].receipt_id
        self.assertEqual(f.ctrl.ledger.prove_execution(mid).verdict, ExecutionVerdict.PROVEN)
        f.step(4, f.rc("b", tick=4, rid=rid), verb="guard")
        self.assertEqual(f.ctrl.ledger.prove_execution(mid).verdict, ExecutionVerdict.UNPROVEN)
        # The command proven earlier by another receipt does not depend on that id
        self.assertEqual(f.verdict("a"), ExecutionVerdict.PROVEN)
        f.restore()

    def test_id_reuse_beyond_the_remembered_window_still_proves_nothing(self):
        f = Field("abc", max_seen_receipt_ids=1)
        f.step(1, f.rc("a", rid="r"))
        f.step(2, f.rc("c", tick=2))
        f.step(3, f.rc("b", tick=3, rid="r"))
        for n in "ab":
            self.assertNotEqual(f.verdict(n), ExecutionVerdict.PROVEN, n)
        self.assertEqual(f.verdict("c"), ExecutionVerdict.PROVEN)
        f.restore()

    def test_withheld_contradiction_cannot_be_replayed_into_progress(self):
        f = Field()
        yes = f.rc("a", rid="yes")
        f.step(1, yes, f.rc("a", rid="no", status=ReceiptStatus.REJECTED))
        f.restore()
        f.step(2, yes)
        self.assertEqual((f.state("a"), f.executes("a")), (TaskState.PROPOSED, []))
        self.assertVoid(f, "a")

    def test_accepted_but_unseen_effect_is_also_withdrawn(self):
        f = Field()
        f.step(1, f.rc("a", rid="r"))
        self.assertEqual(f.record_effect("a", 0).attribution_status,
                         CausalAttributionStatus.ACCEPTED_EFFECT_UNOBSERVED)
        f.step(2, f.rc("b", tick=2, rid="r"))
        self.assertEqual(f.effect("a").attribution_status, CausalAttributionStatus.UNKNOWN_HOST_OUTCOME)
        f.restore()

    def test_effect_claim_follows_the_proof_when_t0_later_loses_the_command(self):
        f = Field()
        f.step(1, f.rc("a"), f.rc("b"))
        f.record_effect("a", 2)
        f.step(2, f.rc("a", rid="again"))  # T0: second ack under a new id -> out_of_control
        self.assertEqual(f.state("a"), TaskState.OUT_OF_CONTROL)
        f.restore()
        self.assertFalse(f.effect("a").suggested_plan_executed)
        self.assertEqual(f.verdict("b"), ExecutionVerdict.PROVEN)


class UnsentCommandTests(unittest.TestCase):
    def assertUntouched(self, field, name, rep, verdict=ExecutionVerdict.NOT_SUBMITTED):
        self.assertEqual((field.state(name), field.executes(name)), (TaskState.PROPOSED, []))
        lease = field.ctrl.machine.get_lease(field[name].proposal.lease_id)
        self.assertEqual(lease.in_flight_seq, 1)
        for acc in rep.acceptances:
            self.assertEqual(acc.status, "not_authoritative")
            self.assertIsNone(acc.moment_id)
        self.assertEqual(field.verdict(name), verdict)
        field.restore()
        self.assertEqual(field.verdict(name), verdict)

    def test_exact_receipt_for_an_unsent_command_never_reaches_t0(self):
        for status in COMMAND_OUTCOMES:
            for label, record in (("unmarked", False), ("recorded_unexecuted", True)):
                with self.subTest(status=status.value, request=label):
                    f = Field("a", submit="")
                    if record:
                        f.ctrl.record_unexecuted_proposals((f["a"].proposal.proposal_id,), tick=0)
                    rep = f.step(1, f.rc("a", status=status))
                    self.assertEqual(rep.acceptances[0].authority_verdict, AuthorityVerdict.UNPROVEN)
                    self.assertEqual(rep.acceptances[0].host_status, status.value)
                    self.assertUntouched(f, "a", rep)
                    self.assertFalse(f.record_effect("a", 2).suggested_plan_executed)
                    f.restore()
                    if record:
                        with self.assertRaisesRegex(ValueError, "not submitted"):
                            f.submit("a")

    def test_later_submission_does_not_backdate_an_earlier_receipt(self):
        f = Field("a", submit="")
        early = f.rc("a")
        f.step(1, early)
        f.submit("a")
        self.assertEqual(f.verdict("a"), ExecutionVerdict.PENDING)
        f.restore()
        # The same receipt again, then the same claim re-labelled but dated before the submission
        rep = f.step(2, early, f.rc("a", tick=0, rid="relabelled"))
        self.assertUntouched(f, "a", rep, ExecutionVerdict.PENDING)
        # Control: the host's answer to the real submission still works
        f.step(3, f.rc("a", tick=3, rid="real"))
        self.assertEqual((f.verdict("a"), f.state("a")), (ExecutionVerdict.PROVEN, TaskState.EXECUTING))
        self.assertTrue(f.record_effect("a", 4).suggested_plan_executed)
        f.restore()

    def test_part_of_a_batch_claimed_before_submission_is_not_completed_later(self):
        f = Field("a", submit="", units_each=2)
        r1, r2 = _accept_receipts(f.ctrl, (f["a"].proposal,), tick=1)
        f.step(1, r1)
        f.submit("a")
        f.step(2, r1, dataclasses.replace(r2, tick=2))
        self.assertEqual((f.verdict("a"), f.executes("a")), (ExecutionVerdict.PENDING, []))

    def test_repeated_submission_mark_keeps_the_first_one(self):
        f = Field("a")
        first = f.ctrl.ledger.action_requests[0]
        f.step(1)
        f.step(2)
        f.submit("a")
        self.assertEqual(f.ctrl.ledger.action_requests[0], first)
        f.step(3, f.rc("a", tick=1))
        self.assertEqual(f.verdict("a"), ExecutionVerdict.PROVEN)

    def test_effect_seen_before_submission_is_not_this_commands_effect(self):
        f = Field("a", submit="")
        request = lambda: f.ctrl.ledger.action_requests[0]  # noqa: E731
        self.assertFalse(request_effect_visible(request(), f.obs(1)))
        f.step(2)
        f.submit("a")
        self.assertFalse(request_effect_visible(request(), f.obs(2)))
        self.assertTrue(request_effect_visible(request(), f.obs(3)))

    def test_only_the_submitted_squad_advances_across_restore(self):
        for sent, unsent in ("ab", "ba"):
            with self.subTest(sent=sent):
                f = Field(submit=sent)
                f.restore()
                rep = f.step(1, f.rc("a"), f.rc("b"))
                self.assertEqual({a.squad_id: a.status for a in rep.acceptances},
                                 {sent: "accepted", unsent: "not_authoritative"})
                f.restore()
                self.assertEqual((f.verdict(sent), f.state(sent)),
                                 (ExecutionVerdict.PROVEN, TaskState.EXECUTING))
                self.assertEqual((f.verdict(unsent), f.state(unsent)),
                                 (ExecutionVerdict.NOT_SUBMITTED, TaskState.PROPOSED))

    def test_release_before_the_pause_was_sent_is_not_its_answer(self):
        f = Field("a")
        f.step(1, f.rc("a"))
        directives, mid = f.pause("a", 2)
        rep = f.step(3, *_release_receipts(f.ctrl, directives, tick=3), verb="guard")
        self.assertIsNone(rep.acceptances[0].moment_id)
        self.assertEqual(f.ctrl.ledger.prove_execution(mid).verdict, ExecutionVerdict.NOT_SUBMITTED)
        f.ctrl.mark_directives_submitted(directives)
        self.assertNotEqual(f.ctrl.ledger.prove_execution(mid).verdict, ExecutionVerdict.PROVEN)
        f.restore()
        self.assertNotEqual(f.ctrl.ledger.prove_execution(mid).verdict, ExecutionVerdict.PROVEN)

    def test_receipt_after_timeout_or_cancellation_revives_nothing(self):
        for label, config, first in (
            ("timeout", {"receipt_timeout_ticks": 2}, ()),
            ("cancelled", {}, (ReceiptStatus.CANCELLED,)),
        ):
            with self.subTest(case=label):
                f = Field("a", **config)
                f.step(1, *(f.rc("a", rid="c", status=s) for s in first))
                f.step(2)
                before = f.state("a")
                f.restore()
                rep = f.step(3, f.rc("a", tick=2, rid="late"))
                self.assertEqual(rep.acceptances[0].authority_verdict, AuthorityVerdict.REJECTED)
                self.assertEqual((f.state("a"), f.executes("a")), (before, []))
                self.assertNotEqual(f.verdict("a"), ExecutionVerdict.PROVEN)
                f.restore()

    def test_receipt_for_a_released_grant_does_not_answer_anyone(self):
        f = Field()
        f.step(1, f.rc("a"), f.rc("b"))
        directives, _ = f.pause("a", 2)
        f.ctrl.mark_directives_submitted(directives)
        f.step(3, *_release_receipts(f.ctrl, directives, tick=3), verb="guard")
        rep = f.step(4, f.rc("a", tick=4, rid="old-grant"), verb="guard")
        self.assertEqual(rep.acceptances[0].authority_reason, "stale_closed_lease")
        self.assertEqual(f.state("a"), TaskState.PAUSED)
        self.assertEqual(f.verdict("b"), ExecutionVerdict.PROVEN)

    def test_receipt_delivered_early_still_counts_when_redelivered_in_time(self):
        f = Field("a")
        rc = f.rc("a", tick=2)
        self.assertEqual(f.step(1, rc).acceptances[0].authority_reason, "future_tick_receipt")
        f.step(2, rc)
        self.assertEqual(f.verdict("a"), ExecutionVerdict.PROVEN)

    def test_untrusted_copy_does_not_burn_the_genuine_receipt(self):
        f = Field("a")
        f.step(1, f.rc("a"), receipt_provenance=AcceptanceProvenance.UNPROVEN_SOURCE)
        f.step(2, f.rc("a"))
        self.assertEqual(f.verdict("a"), ExecutionVerdict.PROVEN)

    def test_v2_snapshots_are_refused(self):
        f = Field("a")
        for part in ("controller", "evidence"):
            snap = json.loads(f.ctrl.to_json())
            target = snap if part == "controller" else snap["body"]["ledger"]
            target["schema"] = f"aoe2.training.tasks.{part}.v2"
            snap["sha256"] = canonical_digest(snap["body"])
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, "unsupported .* schema"):
                SeatTaskDecisionController.from_dict(snap)

    def test_restored_receipt_cannot_predate_or_lack_its_submission(self):
        f = Field("a")
        f.step(1, f.rc("a"))
        for change in ({"submitted_to_host": False, "submitted_tick": None}, {"submitted_tick": 2}):
            snap = json.loads(f.ctrl.to_json())
            snap["body"]["ledger"]["action_requests"][0].update(change)
            snap["sha256"] = canonical_digest(snap["body"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                SeatTaskDecisionController.from_dict(snap)
        # An execute transition dated before the receipt that should have caused it proves nothing
        raw = f.ctrl.ledger.to_dict()
        next(t for t in raw["state_transitions"] if t["transition_kind"] == "execute")["tick"] = 0
        proof = TaskEvidenceLedger.from_dict(raw).prove_execution(f["a"].moment_id)
        self.assertEqual((proof.verdict, proof.reason),
                         (ExecutionVerdict.UNPROVEN, "transition_before_receipt"))


if __name__ == "__main__":
    unittest.main()
