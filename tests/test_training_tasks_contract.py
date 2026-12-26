"""Contract regressions for training.tasks (#167). Standard library only, no simulator.

Candidate/moment identity, T0-verified receipts, scorer failure boundary, event identity
conflicts, and seat-visible progress. Each negative case starts from a run whose untouched
counterpart is asserted to succeed.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import unittest

from tests.test_training_tasks import (
    _accept_receipts,
    _obs,
    _release_receipts,
    _submit_and_accept,
    _unit,
)
from tools.task_model import (
    EventKind,
    Goal,
    LeaseKind,
    ObservedContact,
    ReceiptStatus,
    TaskConfig,
    TaskEvent,
    TaskState,
    canonical_digest,
)
from training.tasks import (
    AcceptanceProvenance,
    AuthorityVerdict,
    CausalAttributionStatus,
    CausalBoundary,
    ContinueHoldBaselineScorer,
    DeterministicFeatureScorer,
    ExecutionVerdict,
    ForcedCandidateScorer,
    ScorerOutput,
    SeatTaskDecisionController,
    TaskDecisionMoment,
    TaskEvidenceLedger,
    TaskProgressTracker,
    attribute_execution,
    canonicalize_events,
    select_with_guards,
)
from training.tasks.controller import raw_snapshot_from_observation

MATCH = "m-contract"
TARGET = ObservedContact(50, 7, "villager", (16.0, 10.0), hp=25.0)


class Scene:
    """One seat attacking one visible villager with ``units``; the test plays the host."""

    def __init__(self, units=(10,), *, ttl=60, commit=20, scorer=None, **config):
        config.setdefault("event_debounce_ticks", 1)
        self.units = units
        self.ctrl = SeatTaskDecisionController(
            MATCH, 2, task_config=TaskConfig(**config), scorer=scorer or ContinueHoldBaselineScorer()
        )
        self.ctrl.register_goal(
            Goal("g", MATCH, 2, "raid", target_contact_id=50, preferred_units=units)
        )
        self.rep = self.ctrl.propose_squad_task(
            goal_id="g", squad_id="sq", unit_ids=units, lease_kind=LeaseKind.SQUAD,
            observation_or_frame=self.obs(0, verb="idle"), lease_ttl_ticks=ttl, commitment_ticks=commit,
        )
        self.proposal = self.rep.proposal_outcome.order_proposal
        self.tid = self.rep.proposal_outcome.task.task_id
        self.moment_id = self.rep.moment.moment_id
        self.ctrl.mark_proposals_submitted((self.proposal.proposal_id,))

    def obs(self, tick, *, x=None, verb="attack", target=TARGET, point=None, **kw):
        x = 10.0 + 0.3 * tick if x is None else x
        return _obs(
            tick, match_id=MATCH,
            own_units=tuple(
                _unit(u, pos=(x, 10.0 + i), order_verb=verb,
                      order_target=50 if verb == "attack" else 0, order_point=point)
                for i, u in enumerate(self.units)
            ),
            visible_contacts=(target,) if target is not None else (),
            **kw,
        )

    def step(self, tick, *, receipts=(), events=(), obs=None, **kw):
        return self.ctrl.step(
            obs or self.obs(tick), receipts=receipts, external_events=events, extract_events=False, **kw
        )

    def accepts(self, tick=1, proposal=None, prefix="rc"):
        return _accept_receipts(self.ctrl, (proposal or self.proposal,), tick=tick, prefix=prefix)

    def event(self, eid, tick, kind=EventKind.CUSTOM, cause="probe", **payload):
        return TaskEvent(eid, MATCH, 2, tick, kind, cause, subject_units=self.units,
                         task_id=self.tid, payload=payload)

    def adjust(self, tick):
        """Issue a second command on the same lease."""
        rep = self.step(tick, events=(self.event(f"adj-{tick}", tick),),
                        scorer=ForcedCandidateScorer("adjust_detour_north"))
        prop = rep.machine_result.order_proposals[0]
        self.ctrl.mark_proposals_submitted((prop.proposal_id,))
        return rep, prop

    def verdict(self, moment_id=None):
        return self.ctrl.ledger.prove_execution(moment_id or self.moment_id).verdict

    @property
    def state(self):
        return self.ctrl.machine.get_task(self.tid).state


def restore(ctrl):
    raw = ctrl.to_json()
    back = SeatTaskDecisionController.from_json(raw)
    assert back.to_json() == raw
    return back


def reseal(snapshot):
    snapshot["sha256"] = canonical_digest(snapshot["body"])
    return snapshot


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.scene.step(1, receipts=self.scene.accepts())
        self.snapshot = self.scene.ctrl.to_dict()

    def assertRejected(self, mutate, message=None):
        snap = json.loads(json.dumps(self.snapshot))
        mutate(snap["body"]["ledger"])
        with self.assertRaisesRegex(ValueError, message or ""):
            SeatTaskDecisionController.from_dict(reseal(snap))

    def test_untouched_save_restore_is_exact(self):
        back = SeatTaskDecisionController.from_dict(json.loads(json.dumps(self.snapshot)))
        self.assertEqual(back.to_dict(), self.snapshot)
        moment = self.scene.rep.moment
        self.assertEqual(TaskDecisionMoment.from_dict(moment.to_dict()), moment)

    def test_candidate_content_with_stale_digest_is_rejected(self):
        def candidate(slot, key, value):
            def _mutate(ledger):
                ledger["moments"][0]["candidates"][slot][key] = value
            return _mutate
        cand = self.snapshot["body"]["ledger"]["moments"][0]["candidates"][3]
        plan = copy.deepcopy(cand["plan"])
        plan["orders"][0]["point"] = [1.0, 1.0]
        for key, value in {
            "features": [0.25] + cand["features"][1:],
            "tags": {**cand["tags"], "verb": "attack"},
            "plan": plan,
            "candidate_digest": "0" * 64,
        }.items():
            with self.subTest(field=key):
                self.assertRejected(candidate(3, key, value), "candidate_digest mismatch")

        def _legal_flip(ledger):
            m = ledger["moments"][0]
            m["candidates"][3].update(legal=False, illegal_reason="edited")
            m["legal_mask"][3] = False
            m["legal_indices"].remove(3)
        self.assertRejected(_legal_flip, "candidate_digest mismatch")

    def test_rehashed_candidate_still_breaks_the_moment_identity(self):
        def _mutate(ledger):
            m = ledger["moments"][0]
            spec = dataclasses.replace(
                self.scene.rep.moment.candidates[3], features=(0.5,) * 22, candidate_digest=""
            )
            m["candidates"][3] = spec.to_dict()
        self.assertRejected(_mutate, "moment_id digest mismatch")

    def test_every_moment_field_is_bound(self):
        body = self.snapshot["body"]["ledger"]["moments"][0]
        for key, value in {
            "tick": 5, "time_ms": body["time_ms"] + 1, "decision_seq": 9, "trigger_reason": "edited",
            "observation_source": "offline_simulator_surrogate", "evidence_source": "edited",
            "unknown_fields": ["edited"], "observation_digest": "a" * 64,
            "trigger_event_ids": ["edited"], "active_squad_hazards": ["edited"],
            "observation_features": [0.5] + body["observation_features"][1:],
        }.items():
            with self.subTest(field=key):
                self.assertNotEqual(body[key], value)
                self.assertRejected(lambda led: led["moments"][0].__setitem__(key, value), "moment_id")

    def test_missing_blank_duplicate_and_coerced_identities_are_rejected(self):
        cases = {
            "no candidate_digest": lambda l: l["moments"][0]["candidates"][0].pop("candidate_digest"),
            "blank candidate_digest": lambda l: l["moments"][0]["candidates"][0].update(candidate_digest=""),
            "no moment_id": lambda l: l["moments"][0].pop("moment_id"),
            "blank moment_id": lambda l: l["moments"][0].update(moment_id=""),
            "extra field": lambda l: l["moments"][0].update(extra=1),
            "default omitted": lambda l: l["moments"][0].pop("evidence_source"),
            "bool coerced": lambda l: l["moments"][0]["legal_mask"].__setitem__(0, 1),
            "candidate missing": lambda l: l["moments"][0]["candidates"].pop(),
            "candidate repeated": lambda l: l["moments"][0]["candidates"].__setitem__(
                1, l["moments"][0]["candidates"][0]),
            "moment repeated": lambda l: l["moments"].append(l["moments"][0]),
            "moment dropped": lambda l: l["moments"].clear(),
            "suggestion options differ": lambda l: l["suggestions"][0]["legal_candidate_ids"].pop(),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                self.assertRejected(mutate)

    def test_duplicate_json_key_and_nan_are_rejected(self):
        raw = self.scene.ctrl.to_json()
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            SeatTaskDecisionController.from_json(raw.replace('"seat":2', '"seat":2,"seat":2', 1))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            SeatTaskDecisionController.from_json('{"schema":NaN}')

    def test_in_place_mutation_cannot_be_saved(self):
        self.scene.ctrl.ledger.moments[0].candidates[3].tags["verb"] = "attack"
        with self.assertRaisesRegex(ValueError, "candidate_digest mismatch"):
            self.scene.ctrl.to_dict()


class ReceiptAuthorityTests(unittest.TestCase):
    def assertUnattributed(self, scene, rep, verdict=AuthorityVerdict.REJECTED, moment_id=None):
        for acc in rep.acceptances:
            self.assertEqual(acc.status, "not_authoritative")
            self.assertEqual(acc.authority_verdict, verdict)
            self.assertTrue(acc.authority_reason)
            self.assertIsNone(acc.moment_id)
            self.assertFalse(acc.can_prove_real_live_execution)
        self.assertNotEqual(scene.verdict(moment_id), ExecutionVerdict.PROVEN)
        restore(scene.ctrl)

    def test_exact_receipt_and_transition_prove_the_command(self):
        s = Scene()
        self.assertEqual(s.verdict(), ExecutionVerdict.PENDING)
        rep = s.step(1, receipts=s.accepts())
        acc = rep.acceptances[0]
        self.assertEqual((acc.status, acc.host_status), ("accepted", "accepted"))
        self.assertEqual(acc.authority_verdict, AuthorityVerdict.VERIFIED)
        self.assertEqual((acc.moment_id, acc.proposal_id, acc.action_id, acc.command_seq),
                         (s.moment_id, s.proposal.proposal_id, s.proposal.action_id, 1))
        proof = s.ctrl.ledger.prove_execution(s.moment_id)
        self.assertEqual(proof.verdict, ExecutionVerdict.PROVEN)
        self.assertEqual((len(proof.acceptance_record_ids), len(proof.transition_record_ids)), (1, 1))
        # Acceptance alone is still not an observed effect
        self.assertEqual(attribute_execution(proof, effect_observed=False),
                         (CausalAttributionStatus.ACCEPTED_EFFECT_UNOBSERVED, False, False))
        self.assertEqual(attribute_execution(proof, effect_observed=True),
                         (CausalAttributionStatus.EXECUTED_AND_OBSERVED, True, False))
        self.assertEqual(restore(s.ctrl).ledger.prove_execution(s.moment_id), proof)

    def test_receipts_t0_rejects_are_never_accepted_evidence(self):
        for name, change in {
            "future_tick_receipt": {"tick": 99},
            "unexpected_accepted_seq": {"command_seq": 7},
            "receipt_action_mismatch": {"action_id": "act-9"},
            "receipt_order_verb_mismatch": {"order_verb": "move"},
            "receipt_unit_not_in_lease": {"unit_id": 11},
            "receipt_missing_unit_id": {"unit_id": None},
            "stale_or_unknown_lease": {"lease_grant_seq": 9},
            "stale_match_receipt": {"match_id": "other"},
        }.items():
            with self.subTest(fault=name):
                s = Scene()
                rep = s.step(1, receipts=(dataclasses.replace(s.accepts()[0], **change),))
                self.assertEqual(rep.acceptances[0].host_status, "accepted")
                self.assertEqual(rep.acceptances[0].authority_reason, name)
                self.assertUnattributed(s, rep)

    def test_receipt_arriving_with_a_clock_rollback_or_new_match(self):
        for label, tick, time_ms, match_id, reason in (
            ("time_ms back", 2, 500, MATCH, "time_ms_rollback"),
            ("tick back", 0, 1100, MATCH, "time_rollback"),
            ("new match", 0, 0, "m-next", "stale_match_receipt"),
        ):
            with self.subTest(case=label):
                s = Scene()
                s.step(1, obs=raw_snapshot_from_observation(s.obs(1), time_ms=1000))
                obs = dataclasses.replace(s.obs(tick), match_id=match_id)
                rep = s.step(tick, receipts=s.accepts(),
                             obs=raw_snapshot_from_observation(obs, time_ms=time_ms))
                self.assertEqual(rep.acceptances[0].authority_reason, reason)
                self.assertUnattributed(s, rep)

    def test_expired_lease_receipt(self):
        s = Scene(ttl=1)
        rep = s.step(1, receipts=s.accepts())
        self.assertEqual(rep.acceptances[0].authority_reason, "receipt_tick_after_lease_expiry")
        self.assertUnattributed(s, rep)

    def test_late_first_receipt_does_not_answer_second_command(self):
        s = Scene()
        s.step(1, receipts=s.accepts())
        rep2, prop2 = s.adjust(2)
        second = rep2.moments[0].moment_id
        good = copy.deepcopy(s)
        rep = s.step(3, receipts=s.accepts(tick=1, prefix="late"))
        self.assertUnattributed(s, rep, moment_id=second)
        # Genuine counterpart: the second command's own receipt proves only the second moment
        moving = good.obs(3, verb="move", point=prop2.orders[0].point)
        good.step(3, obs=moving, receipts=good.accepts(tick=3, proposal=prop2))
        self.assertEqual(good.verdict(second), ExecutionVerdict.PROVEN)
        self.assertEqual(good.verdict(), ExecutionVerdict.PROVEN)

    def test_repeated_receipt_id_is_recorded_as_duplicate(self):
        s = Scene()
        rc = s.accepts()[0]
        rep = s.step(1, receipts=(rc, rc))
        self.assertEqual([a.status for a in rep.acceptances], ["accepted", "not_authoritative"])
        self.assertEqual(rep.acceptances[1].authority_verdict, AuthorityVerdict.DUPLICATE_IGNORED)
        rep = s.step(2, receipts=(rc,))
        self.assertEqual(rep.acceptances[0].authority_verdict, AuthorityVerdict.DUPLICATE_IGNORED)
        self.assertEqual(s.verdict(), ExecutionVerdict.PROVEN)
        self.assertEqual(s.state, TaskState.EXECUTING)

    def test_second_ack_under_a_new_id_follows_t0_to_unknown(self):
        s = Scene()
        rep = s.step(1, receipts=s.accepts() + s.accepts(prefix="again"))
        self.assertEqual(rep.acceptances[1].authority_verdict, AuthorityVerdict.REJECTED)
        self.assertEqual(s.state, TaskState.OUT_OF_CONTROL)
        self.assertEqual(s.verdict(), ExecutionVerdict.UNKNOWN)

    def test_conflicting_receipts_prove_nothing_in_either_order(self):
        for label, change in {
            "same id": {},
            "new id": {"receipt_id": "other"},
        }.items():
            for flip in (False, True):
                with self.subTest(case=label, flip=flip):
                    s = Scene()
                    rc = s.accepts()[0]
                    bad = dataclasses.replace(rc, status=ReceiptStatus.REJECTED, **change)
                    rep = s.step(1, receipts=(bad, rc) if flip else (rc, bad))
                    self.assertUnattributed(s, rep, AuthorityVerdict.CONFLICTING)
                    self.assertEqual(s.verdict(), ExecutionVerdict.UNPROVEN)
                    self.assertEqual(s.state, TaskState.PROPOSED)
                    s.step(2)
                    self.assertEqual(s.state, TaskState.OUT_OF_CONTROL)

    def test_receipt_id_reused_later_with_new_content_voids_the_proof(self):
        s = Scene()
        rc = s.accepts()[0]
        s.step(1, receipts=(rc,))
        s.ctrl = restore(s.ctrl)
        rep = s.step(2, receipts=(dataclasses.replace(rc, status=ReceiptStatus.UNKNOWN),))
        self.assertUnattributed(s, rep, AuthorityVerdict.CONFLICTING)

    def test_stale_match_receipt_does_not_poison_current_id(self):
        s = Scene()
        rc = s.accepts()[0]
        rep = s.step(1, receipts=(dataclasses.replace(rc, match_id="old"), rc))
        self.assertEqual([a.authority_reason for a in rep.acceptances], ["stale_match_receipt", ""])
        self.assertEqual(s.verdict(), ExecutionVerdict.PROVEN)

    def test_batch_needs_every_unit(self):
        s = Scene(units=(10, 11))
        both = s.accepts()
        s.step(1, receipts=both[:1])
        self.assertEqual(s.verdict(), ExecutionVerdict.PENDING)
        full = Scene(units=(10, 11))
        full.step(1, receipts=both)
        self.assertEqual(full.verdict(), ExecutionVerdict.PROVEN)
        mixed = Scene(units=(10, 11))
        mixed.step(1, receipts=(both[0], dataclasses.replace(both[1], status=ReceiptStatus.REJECTED)))
        self.assertEqual(mixed.verdict(), ExecutionVerdict.UNPROVEN)

    def test_cross_task_and_cross_seat_receipts(self):
        s = Scene()
        s.ctrl.register_goal(Goal("g2", MATCH, 2, "raid", target_contact_id=50, preferred_units=(20,)))
        two = lambda t: dataclasses.replace(  # noqa: E731
            s.obs(t), own_units=s.obs(t).own_units + (_unit(20, pos=(9.0, 14.0), order_verb="attack", order_target=50),))
        other = s.ctrl.propose_squad_task(
            goal_id="g2", squad_id="sq2", unit_ids=(20,), lease_kind=LeaseKind.SQUAD, observation_or_frame=two(0))
        prop2 = other.proposal_outcome.order_proposal
        s.ctrl.mark_proposals_submitted((prop2.proposal_id,))
        # sq2's receipt carrying sq's lease names a unit that lease does not own
        wrong = dataclasses.replace(s.accepts(proposal=prop2)[0], lease_id=s.proposal.lease_id,
                                    lease_grant_seq=s.proposal.lease_grant_seq)
        rep = s.step(1, obs=two(1), receipts=(wrong,))
        self.assertUnattributed(s, rep)
        self.assertNotEqual(s.verdict(other.moment.moment_id), ExecutionVerdict.PROVEN)

        s = Scene()
        before = s.ctrl.state_digest()
        with self.assertRaisesRegex(ValueError, "cross-seat receipt"):
            s.step(1, receipts=(dataclasses.replace(s.accepts()[0], seat=7),))
        self.assertEqual(s.ctrl.state_digest(), before)

    def test_host_failure_outcomes_stay_distinct(self):
        for status, verdict in (
            (ReceiptStatus.REJECTED, ExecutionVerdict.REJECTED),
            (ReceiptStatus.CANCELLED, ExecutionVerdict.CANCELLED),
            (ReceiptStatus.UNKNOWN, ExecutionVerdict.UNKNOWN),
        ):
            with self.subTest(status=status.value):
                s = Scene()
                rep = s.step(1, receipts=(dataclasses.replace(s.accepts()[0], status=status),))
                self.assertEqual(rep.acceptances[0].status, status.value)
                self.assertEqual(rep.acceptances[0].moment_id, s.moment_id)
                self.assertEqual(s.verdict(), verdict)
                restore(s.ctrl)
        s = Scene()
        s.step(1)
        self.assertEqual(s.verdict(), ExecutionVerdict.PENDING)
        s.step(2)
        self.assertEqual(s.verdict(), ExecutionVerdict.UNKNOWN)

    def test_unsubmitted_request_is_never_executed(self):
        s = Scene()
        fresh = SeatTaskDecisionController.from_dict(s.ctrl.to_dict())
        with self.assertRaisesRegex(ValueError, "already submitted"):
            fresh.record_unexecuted_proposals((s.proposal.proposal_id,), tick=0)
        bare = Scene.__new__(Scene)
        bare.__dict__.update(s.__dict__)
        bare.ctrl = SeatTaskDecisionController(MATCH, 2)
        bare.ctrl.register_goal(Goal("g", MATCH, 2, "raid", target_contact_id=50, preferred_units=(10,)))
        rep = bare.ctrl.propose_squad_task(
            goal_id="g", squad_id="sq", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
            observation_or_frame=s.obs(0, verb="idle"))
        prop, mid = rep.proposal_outcome.order_proposal, rep.moment.moment_id
        self.assertEqual(bare.verdict(mid), ExecutionVerdict.NOT_SUBMITTED)
        bare.ctrl.record_unexecuted_proposals((prop.proposal_id,), tick=0)
        with self.assertRaisesRegex(ValueError, "not submitted"):
            bare.ctrl.mark_proposals_submitted((prop.proposal_id,))
        # A host claiming to have run it contradicts our own record
        step = bare.step(1, receipts=bare.accepts(proposal=prop))
        self.assertEqual(step.acceptances[0].authority_verdict, AuthorityVerdict.UNPROVEN)
        self.assertEqual(bare.verdict(mid), ExecutionVerdict.NOT_SUBMITTED)

    def test_unproven_provenance_never_reaches_t0(self):
        s = Scene()
        rep = s.step(1, receipts=s.accepts(), receipt_provenance=AcceptanceProvenance.UNPROVEN_SOURCE)
        self.assertUnattributed(s, rep, AuthorityVerdict.UNPROVEN)
        self.assertEqual(s.state, TaskState.PROPOSED)

    def test_execute_transition_keeps_its_own_moment_when_reevaluated_same_step(self):
        s = Scene()
        rep = s.step(1, receipts=s.accepts(), events=(s.event("now", 1),))
        new = rep.moments[0].moment_id
        self.assertNotEqual(new, s.moment_id)
        by_kind = {t.transition_kind: t for t in rep.state_transitions}
        self.assertEqual(by_kind["execute"].moment_id, s.moment_id)
        self.assertEqual(by_kind["continue"].moment_id, new)
        self.assertEqual(s.verdict(), ExecutionVerdict.PROVEN)
        self.assertEqual(s.verdict(new), ExecutionVerdict.NO_NEW_ORDER)

    def test_environment_transitions_are_unattributed(self):
        s = Scene(ttl=3)
        s.step(1, receipts=s.accepts())
        rep = s.step(3)
        self.assertTrue(rep.state_transitions)
        self.assertTrue(all(t.attribution == "unattributed" and t.moment_id is None
                            for t in rep.state_transitions))

    def test_pause_is_proven_only_by_submission_and_release(self):
        def _paused(submit=True):
            s = Scene()
            s.step(1, receipts=s.accepts())
            rep = s.step(2, events=(s.event("p", 2),), scorer=ForcedCandidateScorer("interrupt_pause"))
            if submit:
                self.assertEqual(len(s.ctrl.mark_directives_submitted(rep.machine_result.lease_directives)), 1)
            return s, rep, rep.moments[0].moment_id
        s, rep, mid = _paused(submit=False)
        self.assertEqual(s.verdict(mid), ExecutionVerdict.NOT_SUBMITTED)
        s, rep, mid = _paused()
        self.assertEqual(s.verdict(mid), ExecutionVerdict.PENDING)
        released = _release_receipts(s.ctrl, rep.machine_result.lease_directives, tick=3)
        s.step(3, obs=s.obs(3, verb="guard"), receipts=released)
        self.assertEqual(s.verdict(mid), ExecutionVerdict.PROVEN)
        restore(s.ctrl)
        s, rep, mid = _paused()
        s.step(3, obs=s.obs(3, verb="guard"),
               receipts=(dataclasses.replace(released[0], reason="actor_lost"),))
        self.assertEqual(s.verdict(mid), ExecutionVerdict.UNPROVEN)

    def test_records_cannot_be_forged_or_rebound(self):
        s = Scene()
        rep = s.step(1, receipts=s.accepts())
        acc = rep.acceptances[0]
        for change in (
            {"authority_verdict": AuthorityVerdict.REJECTED},
            {"request_record_id": None}, {"command_seq": 0}, {"unit_id": None},
            {"host_status": "rejected"}, {"host_match_id": "other"}, {"tick": 5},
            {"host_action_id": "act-9"}, {"status": "revoked"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                dataclasses.replace(acc, **change)
        with self.assertRaises(ValueError):
            CausalBoundary(CausalAttributionStatus.EXECUTED_AND_OBSERVED, True, False)
        with self.assertRaises(ValueError):
            CausalBoundary(CausalAttributionStatus.UNKNOWN_HOST_OUTCOME, True, False, effect_observed=True)
        for key, value in {"command_seq": 2, "proposal_id": "prop-9", "unit_id": 11, "lease_id": 4}.items():
            ledger = s.ctrl.ledger.to_dict()
            ledger["acceptances"][0][key] = value
            with self.subTest(rebound=key), self.assertRaises(ValueError):
                TaskEvidenceLedger.from_dict(ledger)


class _Scorer:
    scorer_id = "test.contract"
    scorer_version = "v1"
    uses_trained_weights = False

    def __init__(self, act=None, **fields):
        self.act, self.fields = act, fields

    def score(self, moment):
        if self.act is not None:
            self.act(moment)
        fields = {"scores": [0.5] * len(moment.candidates),
                  "selected_candidate_id": "adjust_engage_primary", **self.fields}
        return ScorerOutput(**fields)


class _BadIdentity(_Scorer):
    @property
    def scorer_id(self):
        raise RuntimeError("no id")


def _raise(exc):
    raise exc


class ScorerBoundaryTests(unittest.TestCase):
    CASES = {
        "reason int": (_Scorer(reason=17), "invalid_reason"),
        "reason None": (_Scorer(reason=None), "invalid_reason"),
        "reason bytes": (_Scorer(reason=b"x"), "invalid_reason"),
        "reason surrogate": (_Scorer(reason="\ud800"), "invalid_reason"),
        "reason huge": (_Scorer(reason="x" * 100000), "invalid_reason"),
        "metadata type": (_Scorer(metadata=[1]), "invalid_metadata"),
        "metadata nan": (_Scorer(metadata={"a": float("nan")}), "invalid_metadata"),
        "metadata key": (_Scorer(metadata={1: "a"}), "invalid_metadata"),
        "commitment bool": (_Scorer(commitment_ticks=True), "invalid_commitment_ticks"),
        "commitment beyond T0 limit": (_Scorer(commitment_ticks=10**6), "invalid_commitment_ticks"),
        "score overflow": (_Scorer(scores=[10**400] * 13), "invalid_scores"),
        "scores None": (_Scorer(scores=None), "invalid_scores"),
        "selected type": (_Scorer(selected_candidate_id=3), "invalid_selected_candidate_type"),
        "selected masked": (_Scorer(selected_candidate_id="complete_task"), "illegal_candidate_selected"),
        "selected surrogate": (_Scorer(selected_candidate_id="\ud800"), "illegal_candidate_selected"),
        "exception": (_Scorer(act=lambda m: _raise(RuntimeError())), "scorer_exception:RuntimeError"),
        "mutates tags": (_Scorer(act=lambda m: m.candidates[2].tags.update(x="y")), "scorer_mutated_moment"),
        "mutates mask": (_Scorer(act=lambda m: object.__setattr__(m, "legal_mask", (True,) * 13)),
                         "scorer_mutated_moment"),
        "identity raises": (_BadIdentity(), "invalid_scorer_identity"),
    }

    def test_initial_proposal_and_running_task_fall_back(self):
        for name, (scorer, reason) in self.CASES.items():
            with self.subTest(case=name):
                ctrl = SeatTaskDecisionController(MATCH, 2, scorer=scorer)
                ctrl.register_goal(Goal("g", MATCH, 2, "raid", target_contact_id=50, preferred_units=(10,)))
                rep = ctrl.propose_squad_task(
                    goal_id="g", squad_id="sq", unit_ids=(10,), lease_kind=LeaseKind.SQUAD,
                    observation_or_frame=_obs(0, match_id=MATCH, own_units=(_unit(10),), visible_contacts=(TARGET,)))
                self.assertTrue(rep.scorer_result.fallback_reason.startswith(reason))
                self.assertFalse(rep.proposal_outcome.accepted)
                self.assertIsNone(ctrl.machine.owner_of(10))
                rep.moment.verify_identity()
                restore(ctrl)

                s = Scene()
                s.step(1, receipts=s.accepts())
                run = s.step(2, events=(s.event("e", 2),), scorer=scorer)
                self.assertTrue(run.suggestions[0].fallback_reason.startswith(reason))
                self.assertEqual(run.machine_result.order_proposals, ())
                self.assertEqual(s.state, TaskState.ABANDONED)
                self.assertNotEqual(s.verdict(run.moments[0].moment_id), ExecutionVerdict.PROVEN)
                restore(s.ctrl)

    def test_valid_output_is_accepted(self):
        moment = Scene().rep.moment
        res = select_with_guards(moment, _Scorer(reason="ok", metadata={"a": 1}, commitment_ticks=4),
                                 suggestion_record_id="s", max_commitment_ticks=120)
        self.assertFalse(res.fallback_triggered)
        self.assertEqual(res.evaluation_decision.reason, "ok")

    def test_termination_signals_propagate(self):
        moment = Scene().rep.moment
        for exc in (KeyboardInterrupt, SystemExit):
            with self.subTest(exc=exc.__name__), self.assertRaises(exc):
                select_with_guards(moment, _Scorer(act=lambda m: _raise(exc())), suggestion_record_id="s")


class EventIdentityTests(unittest.TestCase):
    def _run(self, make):
        s = Scene(scorer=DeterministicFeatureScorer("balanced"))
        s.step(1, receipts=s.accepts())
        rep = s.step(2, events=make(s))
        return rep, s.ctrl.state_digest(), s

    def test_conflicting_id_is_rejected_in_both_orders(self):
        hazard = ("route_hazard:defense:unit:10", EventKind.HAZARD_DETECTED)
        for label, variant in {
            "kind": lambda s: s.event("dup", 2, hazard[1], hazard[0]),
            "tick": lambda s: s.event("dup", 1),
            "payload": lambda s: s.event("dup", 2, note="x"),
        }.items():
            with self.subTest(differs=label):
                fwd = self._run(lambda s: (s.event("dup", 2), variant(s), s.event("ok", 2, cause="ok")))
                rev = self._run(lambda s: (s.event("ok", 2, cause="ok"), variant(s), s.event("dup", 2)))
                self.assertEqual(fwd[1], rev[1])
                for rep, _, _ in (fwd, rev):
                    self.assertEqual(rep.conflicting_event_ids, ("dup",))
                    self.assertEqual([e.event_id for e in rep.canonical_events], ["ok"])
                    self.assertEqual(rep.moments[0].trigger_event_ids, ("ok",))

    def test_exact_repeat_is_idempotent(self):
        once = self._run(lambda s: (s.event("a", 2),))
        many = self._run(lambda s: (s.event("a", 2),) * 3)
        self.assertEqual(once[1], many[1])
        self.assertEqual(many[0].batch_duplicate_event_ids, ("a", "a"))
        self.assertEqual(many[0].conflicting_event_ids, ())

    def test_conflict_across_steps_and_restore(self):
        rep, _, s = self._run(lambda s: (s.event("a", 2),))
        s.ctrl = restore(s.ctrl)
        self.assertEqual(s.step(3, events=(s.event("a", 2),)).machine_result.ignored_duplicate_event_ids, ("a",))
        later = s.step(4, events=(s.event("a", 4),))
        self.assertEqual((later.conflicting_event_ids, later.moments), (("a",), ()))
        # Once ambiguous, the id stays unusable even for the original content
        self.assertEqual(s.step(5, events=(s.event("a", 2),)).conflicting_event_ids, ("a",))

    def test_stale_match_event_does_not_claim_the_id(self):
        rep, _, _ = self._run(lambda s: (dataclasses.replace(s.event("a", 2), match_id="old"), s.event("a", 2)))
        self.assertEqual(rep.conflicting_event_ids, ())
        self.assertIn(("a", "stale_match_event"), rep.machine_result.dropped_events)
        self.assertEqual(rep.moments[0].trigger_event_ids, ("a",))

    def test_canonicalize_reports_all_three_classes(self):
        s = Scene()
        a, b, b2 = s.event("a", 1), s.event("b", 1), s.event("b", 1, note=1)
        for batch in ((a, a, b, b2), (b2, a, b, a)):
            events, dups, conflicts = canonicalize_events(batch, seat=2)
            self.assertEqual((events, dups, conflicts), ((a,), ("a",), ("b",)))


class ProgressTests(unittest.TestCase):
    def _run(self, positions, *, hp=None, stall=6):
        s = Scene(commit=2, ttl=200, default_commitment_ticks=2, default_stall_limit_ticks=stall)
        s.step(1, receipts=s.accepts(), obs=s.obs(1, x=positions[0]))
        history = []
        for tick, x in enumerate(positions[1:], 2):
            target = dataclasses.replace(TARGET, hp=hp(tick)) if hp else TARGET
            s.step(tick, obs=s.obs(tick, x=x, target=target))
            history.append(copy.copy(s.ctrl.machine.get_task(s.tid).progress))
        self.assertEqual([r.request_kind for r in s.ctrl.ledger.action_requests].count("order_proposal"), 1)
        return s, history

    def test_continue_without_effect_stalls(self):
        s, history = self._run([10.0] * 20)
        self.assertEqual((history[-1].metric, history[-1].last_progress_tick), (0.0, 0))
        self.assertTrue(history[-1].stalled)
        self.assertGreater(history[-1].updates + len(s.ctrl.ledger.moments), 5)

    def test_pacing_back_and_forth_stalls(self):
        _, history = self._run([10.0] + [10.5, 10.0] * 12)
        self.assertTrue(history[-1].stalled)
        self.assertAlmostEqual(history[-1].metric, 0.5)

    def test_closing_in_and_damage_are_progress(self):
        _, closing = self._run([10.0 + 0.2 * i for i in range(20)])
        self.assertFalse(any(p.stalled for p in closing))
        _, damage = self._run([15.0] * 20, hp=lambda t: 25.0 - t)
        self.assertFalse(any(p.stalled for p in damage))

    def test_recovery_needs_a_real_effect(self):
        s, history = self._run([10.0] * 12 + [10.0 + 0.3 * i for i in range(1, 8)])
        self.assertTrue(history[9].stalled)
        self.assertFalse(history[-1].stalled)
        self.assertGreaterEqual(history[-1].last_progress_tick, 13)
        restore(s.ctrl)

    def test_unseen_progress_is_unknown_not_blocked(self):
        ctrl = SeatTaskDecisionController(
            MATCH, 2, task_config=TaskConfig(default_stall_limit_ticks=4, default_commitment_ticks=2))
        producer = lambda t, q: _obs(t, match_id=MATCH, own_units=(  # noqa: E731
            _unit(30, kind="town_center", is_producer=True, queue=q),))
        ctrl.register_goal(Goal("q", MATCH, 2, "train", target_item="villager",
                                preferred_units=(30,), lease_kind=LeaseKind.QUEUE))
        p = ctrl.propose_squad_task(goal_id="q", squad_id="tc", unit_ids=(30,), lease_kind=LeaseKind.QUEUE,
                                    observation_or_frame=producer(0, ()), commitment_ticks=2)
        prop = p.proposal_outcome.order_proposal
        ctrl.step(producer(1, ("villager",)), receipts=_submit_and_accept(ctrl, (prop,), tick=1), extract_events=False)
        for tick in range(2, 12):
            rep = ctrl.step(producer(tick, ("villager",)), extract_events=False)
            for m, sug in zip(rep.moments, rep.suggestions):
                self.assertIn("task_progress", m.unknown_fields)
                self.assertEqual(sug.suggested_candidate_id, "continue_current")
        task = ctrl.machine.get_task(p.proposal_outcome.task.task_id)
        self.assertEqual((task.state, task.progress.metric), (TaskState.EXECUTING, 0.0))
        restore(ctrl)

    def test_tracker_restore_rejects_inconsistent_state(self):
        good = TaskProgressTracker(action_id="act-1", metric=1.5, last_effect_tick=3).to_dict()
        self.assertEqual(TaskProgressTracker.from_dict(good).to_dict(), good)
        for key, value in {"metric": -1.0, "last_effect_tick": None, "measurable": 1}.items():
            with self.subTest(field=key), self.assertRaises(ValueError):
                TaskProgressTracker.from_dict({**good, key: value})


if __name__ == "__main__":
    unittest.main()
