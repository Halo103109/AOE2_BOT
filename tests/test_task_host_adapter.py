"""Pure standard-library unit tests for Stage 2 PER/XS host observation & read-only shadow adapter.

Requires ZERO ``sim`` or third-party dependencies.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

from tools import task_host_adapter as ha
from tools.task_model import (
    DecisionKind,
    EvaluationContext,
    EvaluationDecision,
    EventKind,
    Goal,
    LeaseKind,
    LeaseState,
    PlanCandidate,
    ReceiptStatus,
    TaskConfig,
    TaskProposalRequest,
    TaskState,
    UnitOrderSpec,
    canonical_digest,
)


def _u(
    uid: int,
    *,
    kind: str = "knight",
    pos: tuple[float, float] = (10.0, 10.0),
    hp: float = 100.0,
    max_hp: float = 100.0,
    finished: bool = True,
    inside: bool = False,
    is_producer: bool = False,
    order_verb: str | None = "idle",
    order_target: int | None = 0,
    order_point: tuple[float, float] | None = None,
    order_item: str | None = "",
    queue: tuple[str, ...] | None = (),
    group_slot: int | None = None,
    under_attack_flag: bool | None = None,
    path_blocked_flag: bool | None = None,
    source: ha.ObservationSource = ha.ObservationSource.DIRECT_HOST_READBACK,
    unknown_fields: tuple[str, ...] = (),
) -> ha.RawOwnUnitSample:
    return ha.RawOwnUnitSample(
        unit_id=uid,
        kind=kind,
        pos=pos,
        hp=hp,
        max_hp=max_hp,
        finished=finished,
        inside=inside,
        is_producer=is_producer,
        order_verb=order_verb,
        order_target=order_target,
        order_point=order_point,
        order_item=order_item,
        queue=queue,
        group_slot=group_slot,
        under_attack_flag=under_attack_flag,
        path_blocked_flag=path_blocked_flag,
        source=source,
        unknown_fields=unknown_fields,
    )


class _SimpleContinueEvaluator:
    def __init__(self) -> None:
        self.events_seen: list[EventKind] = []

    def evaluate(self, ctx: EvaluationContext) -> EvaluationDecision:
        self.events_seen.extend(e.kind for e in ctx.trigger_events)
        return EvaluationDecision(
            kind=DecisionKind.CONTINUE,
            progress_metric=float(ctx.observation.tick),
            reason="continue_on_event",
        )


class TaskHostAdapterStdlibTests(unittest.TestCase):
    def test_zero_sim_or_control_imports_and_no_private_bypass(self):
        src = Path(ha.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = ("sim", "tools.command_control", "command_control", "training", "numpy", "torch")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        self.assertFalse(
                            alias.name == bad or alias.name.startswith(bad + "."),
                            f"forbidden import {alias.name}",
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    self.assertFalse(
                        mod == bad or mod.startswith(bad + "."),
                        f"forbidden from-import {mod}",
                    )
        bad_priv = [
            (node.lineno, node.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls", "tracker", "adapter", "ex", "corr", "session", "j"))
        ]
        self.assertEqual(bad_priv, [], f"unexpected private attribute access: {bad_priv}")

    def test_capability_profiles_and_live_verified_fail_closed(self):
        for profile in (
            "pinned_sim_command_control",
            "sim_per_legacy_subset",
            "sim_per_host_offline",
            "ab_net_wire_telemetry",
            "live_aoe2de_per_xs_unverified",
        ):
            rep = ha.build_host_capability_report(profile)
            self.assertFalse(rep.live_verified)
            self.assertFalse(rep.can_prove_real_execution)
            self.assertTrue(rep.read_only_compatible)
            self.assertTrue(rep.missing_channels)
            as_dict = rep.to_dict()
            self.assertEqual(as_dict["schema"], ha.ADAPTER_SCHEMA_VERSION)
            self.assertFalse(as_dict["live_verified"])

        with self.assertRaises(ValueError):
            ha.build_host_capability_report("unknown_profile")
        with self.assertRaises(ValueError):
            ha.HostCapabilityReport(
                host_profile="forged",
                live_verified=True,
                read_only_compatible=True,
                can_prove_real_execution=True,
                items=(),
                missing_channels=(),
                approximated_channels=(),
            )
        with self.assertRaises(ValueError):
            ha.HostCapabilityReport(
                host_profile="forged_offline_proof",
                live_verified=False,
                read_only_compatible=True,
                can_prove_real_execution=True,
                items=(),
                missing_channels=(),
                approximated_channels=(),
            )

    def test_readonly_per_xs_static_fragment_inspector(self):
        # Clean read-only fragment in unoccupied Goal space (13500..13505)
        ok = ha.inspect_readonly_per_xs_fragment(
            """
            ; (train villager) inside comment must be ignored
            (defrule (true)
              =>
              (up-get-fact game-time 0 13500)
              (set-goal 13501 1)
              (up-log-data 0 "(up-target-objects 1 action-default -1 -1)" 13500))
            """,
            """
            // xsSetGoal(12000, 1); comment ignored
            /* xsSetGoal(12816, 2); block comment ignored */
            void abShadowSample() {
                string s = "xsSetGoal(15855, 1)";
                int t = xsGetGoal(13500);
                xsSetGoal(13502, t);
            }
            """,
            base_rule_count=9254,
        )
        self.assertTrue(ok["passes_readonly_contract"])
        self.assertTrue(ok["is_read_only"])
        self.assertTrue(ok["within_rule_budget"])
        self.assertEqual(ok["fragment_rules"], 1)
        self.assertEqual(ok["total_rules"], 9255)
        self.assertEqual(ok["goal_collisions"], [])
        self.assertFalse(ok["live_verified"])
        self.assertFalse(ok["has_real_execution_receipt_channel"])

        # Mutating PER actions rejected
        bad_mut = ha.inspect_readonly_per_xs_fragment(
            "(defrule (true) => (up-create-group 0 0 c: 6) (up-target-objects 1 action-default -1 -1) (train villager))",
            base_rule_count=8715,
        )
        self.assertFalse(bad_mut["is_read_only"])
        self.assertFalse(bad_mut["passes_readonly_contract"])
        self.assertIn("train", bad_mut["mutating_ops"])
        self.assertIn("up-create-group", bad_mut["mutating_ops"])
        self.assertIn("up-target-objects", bad_mut["mutating_ops"])

        # Goal collision detected against occupied banks (12000..12173, 12800..13081, 15855..15863)
        bad_goal = ha.inspect_readonly_per_xs_fragment(
            "(defrule (goal 12816 2) => (set-goal 15855 4))",
            "void f() { xsSetGoal(12027, 2); }",
            base_rule_count=8715,
        )
        self.assertFalse(bad_goal["passes_readonly_contract"])
        collided = {c["goal"] for c in bad_goal["goal_collisions"]}
        self.assertEqual(collided, {12027, 12816, 15855})

        # Rule budget overflow detected
        bad_budget = ha.inspect_readonly_per_xs_fragment(
            "(defrule (true) => (do-nothing))\n(defrule (true) => (do-nothing))",
            base_rule_count=9999,
        )
        self.assertFalse(bad_budget["within_rule_budget"])
        self.assertFalse(bad_budget["passes_readonly_contract"])

        # PER Goal-writing ops beyond set-goal (e.g. up-get-fact arg 2, up-get-point 2-goal span)
        bad_get_fact = ha.inspect_readonly_per_xs_fragment(
            "(defrule (true) => (up-get-fact game-time 0 12816))"
        )
        self.assertFalse(bad_get_fact["passes_readonly_contract"])
        self.assertEqual({c["goal"] for c in bad_get_fact["goal_collisions"]}, {12816})
        self.assertIn(12816, bad_get_fact["written_goals"])

        bad_bare_get_fact = ha.inspect_readonly_per_xs_fragment("(up-get-fact game-time 0 12816)")
        self.assertFalse(bad_bare_get_fact["passes_readonly_contract"])
        self.assertEqual({c["goal"] for c in bad_bare_get_fact["goal_collisions"]}, {12816})

        bad_const_alias = ha.inspect_readonly_per_xs_fragment(
            "(defconst g-bad 12816)\n(defrule (true) => (up-get-fact game-time 0 g-bad))"
        )
        self.assertFalse(bad_const_alias["passes_readonly_contract"])
        self.assertEqual({c["goal"] for c in bad_const_alias["goal_collisions"]}, {12816})

        bad_point_span = ha.inspect_readonly_per_xs_fragment(
            "(defrule (true) => (up-get-point position-self 12799))"
        )
        self.assertFalse(bad_point_span["passes_readonly_contract"])
        self.assertEqual({c["goal"] for c in bad_point_span["goal_collisions"]}, {12800})

        bad_typed_g_read = ha.inspect_readonly_per_xs_fragment(
            "(defrule (true) => (up-modify-goal 13500 g:+ 12816))"
        )
        self.assertFalse(bad_typed_g_read["passes_readonly_contract"])
        self.assertEqual({c["goal"] for c in bad_typed_g_read["goal_collisions"]}, {12816})

        # Indirect / unresolved PER goals fail closed as uncertain
        for per_uncertain in (
            "(defrule (true) => (up-get-fact game-time 0 UNRESOLVED_GOAL))",
            "(defrule (true) => (up-get-fact game-time 0 g:13500))",
            "(defrule (true) => (up-get-indirect-goal 13500 13501))",
        ):
            res_u = ha.inspect_readonly_per_xs_fragment(per_uncertain)
            self.assertFalse(res_u["passes_readonly_contract"], per_uncertain)
            self.assertTrue(res_u["uncertain_goal_refs"], per_uncertain)

        # XS variable alias & arithmetic goal write detected
        bad_xs_alias = ha.inspect_readonly_per_xs_fragment("", "int g=12816; xsSetGoal(g,123)")
        self.assertFalse(bad_xs_alias["passes_readonly_contract"])
        self.assertEqual({c["goal"] for c in bad_xs_alias["goal_collisions"]}, {12816})

        bad_xs_expr = ha.inspect_readonly_per_xs_fragment(
            "", "void f() { int base = 12800; int g = base + 16; xsSetGoal(g, 1); }"
        )
        self.assertFalse(bad_xs_expr["passes_readonly_contract"])
        self.assertEqual({c["goal"] for c in bad_xs_expr["goal_collisions"]}, {12816})

        # XS dynamic / parameter goal argument fails closed as uncertain
        for xs_uncertain in (
            "void f(int g) { xsSetGoal(g, 123); }",
            "void f() { int g = xsGetGoal(13500); xsSetGoal(g, 123); }",
        ):
            res_xu = ha.inspect_readonly_per_xs_fragment("", xs_uncertain)
            self.assertFalse(res_xu["passes_readonly_contract"], xs_uncertain)
            self.assertTrue(res_xu["uncertain_goal_refs"], xs_uncertain)

        # Unknown PER & XS operations rejected (allowlist enforced)
        bad_unk_per = ha.inspect_readonly_per_xs_fragment("(defrule (true) => (unknown-op 1 2))")
        self.assertFalse(bad_unk_per["is_read_only"])
        self.assertFalse(bad_unk_per["passes_readonly_contract"])
        self.assertIn("unknown-op", bad_unk_per["unknown_ops"])

        bad_unk_xs = ha.inspect_readonly_per_xs_fragment("", "void f() { unknownXsCall(1); }")
        self.assertFalse(bad_unk_xs["is_read_only"])
        self.assertFalse(bad_unk_xs["passes_readonly_contract"])
        self.assertIn("unknownXsCall", bad_unk_xs["unknown_ops"])

        # Semicolon inside quoted PER string MUST NOT mask following mutating action!
        bad_quote_semi = ha.inspect_readonly_per_xs_fragment(
            '(defrule (true) => (up-log-data 0 "x;y" 13500) (train villager))'
        )
        self.assertFalse(bad_quote_semi["is_read_only"])
        self.assertFalse(bad_quote_semi["passes_readonly_contract"])
        self.assertIn("train", bad_quote_semi["mutating_ops"])

        # Unsupported syntax (unbalanced parens, unterminated string/comment, #load, XS include/rule) rejected
        for per_bad, xs_bad in (
            ("(defrule (true) => (do-nothing)", ""),
            ('(defrule (true) => (up-log-data 0 "unterminated))', ""),
            ('#load "external.per"', ""),
            ("", 'include "external.xs";'),
            ("", "rule evil active { xsSetGoal(13500, 1); }"),
            ("", "/* unterminated comment"),
        ):
            res_syn = ha.inspect_readonly_per_xs_fragment(per_bad, xs_bad)
            self.assertFalse(res_syn["passes_readonly_contract"], (per_bad, xs_bad))
            self.assertTrue(res_syn["unsupported_syntax"], (per_bad, xs_bad))

    def test_identity_tracker_unit_death_id_reuse_and_group_slot_generations(self):
        tracker = ha.IdentityTracker("m1", 2)

        # Tick 0: unit 10 in group slot 6 -> gen 1, slot 6 gen 1
        s0 = ha.HostRawSnapshot(
            "m1", 2, 0,
            own_units=(_u(10, group_slot=6), _u(20)),
            group_slots=(ha.RawGroupSlotSample(6, (10,)),),
        )
        rb, nm, retired, rotated = tracker.update(s0)
        self.assertFalse(rb)
        self.assertFalse(nm)
        self.assertEqual(retired, ())
        self.assertEqual(rotated, ())
        self.assertEqual(tracker.unit_track(10).unit_generation, 1)
        self.assertEqual(tracker.group_track(6).group_generation, 1)

        # Tick 1: unit 10 dies; group slot 6 reused for unit 20 -> unit 10 retired, slot 6 -> gen 2!
        s1 = ha.HostRawSnapshot(
            "m1", 2, 1,
            own_units=(_u(20, group_slot=6),),
            group_slots=(ha.RawGroupSlotSample(6, (20,)),),
        )
        rb, nm, retired, rotated = tracker.update(s1)
        self.assertFalse(rb)
        self.assertEqual(retired, ((10, 1, "unit_dead_or_missing"),))
        self.assertFalse(tracker.unit_track(10).alive)
        self.assertEqual(tracker.group_track(6).group_generation, 2)
        self.assertEqual(tracker.unit_track(20).group_slot, 6)
        self.assertEqual(tracker.unit_track(20).group_generation, 2)
        self.assertEqual(rotated, ((6, 1, 2, "slot_membership_changed"),))

        # Tick 2: explicit slot reset (up-create-group) on slot 6 -> gen 3 even with same member!
        s2 = ha.HostRawSnapshot(
            "m1", 2, 2,
            own_units=(_u(20, group_slot=6),),
            group_slots=(ha.RawGroupSlotSample(6, (20,), slot_reset=True),),
        )
        _, _, _, rotated2 = tracker.update(s2)
        self.assertEqual(tracker.group_track(6).group_generation, 3)
        self.assertEqual(rotated2, ((6, 2, 3, "explicit_slot_reset"),))

        # Tick 3: numeric unit ID 10 reappears after death -> MUST rotate to unit_generation=2!
        s3 = ha.HostRawSnapshot(
            "m1", 2, 3,
            own_units=(_u(10), _u(20, group_slot=6)),
            group_slots=(ha.RawGroupSlotSample(6, (20,)),),
        )
        tracker.update(s3)
        self.assertTrue(tracker.unit_track(10).alive)
        self.assertEqual(tracker.unit_track(10).unit_generation, 2)

        # Tick 4: unit 10 changes kind unexpectedly -> fail-closed rotation to unit_generation=3!
        s4 = ha.HostRawSnapshot(
            "m1", 2, 4,
            own_units=(_u(10, kind="archer"), _u(20, group_slot=6)),
            group_slots=(ha.RawGroupSlotSample(6, (20,)),),
        )
        _, _, retired4, _ = tracker.update(s4)
        self.assertEqual(retired4, ((10, 2, "kind_mismatch_or_reused"),))
        self.assertEqual(tracker.unit_track(10).unit_generation, 3)

        # Invalid group slot out of 0..19 rejected
        with self.assertRaises(ValueError):
            ha.RawGroupSlotSample(20, (10,))
        with self.assertRaises(ValueError):
            ha.RawGroupSlotSample(-1, (10,))

        # Cross-seat snapshot rejected
        with self.assertRaises(ValueError):
            tracker.update(ha.HostRawSnapshot("m1", 7, 5))

    def test_clock_rollback_on_tick_or_time_ms_and_cross_match_reset(self):
        tracker = ha.IdentityTracker("m1", 2)
        tracker.update(ha.HostRawSnapshot("m1", 2, 5, time_ms=1250, own_units=(_u(1),)))
        # Backward time_ms even with equal tick -> rollback fault!
        rb, _, _, _ = tracker.update(ha.HostRawSnapshot("m1", 2, 5, time_ms=1000, own_units=(_u(1),)))
        self.assertTrue(rb)
        self.assertTrue(tracker.clock_fault)
        # Backward recovery refused
        with self.assertRaises(ValueError):
            tracker.recover_clock(4)
        tracker.recover_clock(6, time_ms=1500)
        self.assertFalse(tracker.clock_fault)

        # Cross-match reset increments match_generation & clears prior tracks
        rb2, nm2, _, _ = tracker.update(ha.HostRawSnapshot("m2", 2, 0, own_units=(_u(9),)))
        self.assertFalse(rb2)
        self.assertTrue(nm2)
        self.assertEqual(tracker.match_generation, 2)
        self.assertIsNone(tracker.unit_track(1))
        self.assertEqual(tracker.unit_track(9).unit_generation, 1)

    def test_provenance_unknown_fields_and_event_extraction_per_unit_scoping(self):
        adapter = ha.PerXsObservationAdapter("m1", 2, hazard_margin=1.5)
        extractor = ha.HostEventExtractor(route_blocked_ticks=2, progress_stall_ticks=3)
        goal = Goal("g1", "m1", 2, "raid", target_contact_id=501, preferred_units=(1,))

        # Tick 0: unit 1 near tower (hazard) & moving; unit 2 far away (no hazard!); unit 3 has unknown order_verb
        s0 = ha.HostRawSnapshot(
            "m1", 2, 0,
            own_units=(
                _u(1, pos=(18.0, 12.0), hp=100.0, order_verb="move", order_point=(25.0, 12.0)),
                _u(2, pos=(2.0, 2.0), hp=100.0, order_verb="attack", order_target=502),
                _u(3, pos=(5.0, 5.0), order_verb=None, queue=None),
            ),
            contacts=(
                ha.RawContactSample(501, 7, "villager", (22.0, 12.0), visible=True, hp=25.0),
                ha.RawContactSample(502, 7, "villager", (3.0, 2.0), visible=True, hp=25.0),
                ha.RawContactSample(
                    503, 7, "tower", (21.0, 12.0), visible=True, hp=1000.0,
                    is_defense_hazard=True, threat_radius=8.0,
                ),
            ),
        )
        f0 = adapter.adapt(s0)
        self.assertIn("order_verb", f0.unit_unknown_fields[3])
        self.assertIn("queue", f0.unit_unknown_fields[3])
        self.assertIn("enemy_garrison", f0.contact_unknown_fields[503])
        self.assertIn("route_hazard:defense:unit:1", f0.observation.active_hazards)
        self.assertNotIn("route_hazard:defense:unit:2", f0.observation.active_hazards)
        evs0 = extractor.extract(s0, f0, tracked_goals=(goal,))
        haz_evs = [e for e in evs0 if e.event.kind == EventKind.HAZARD_DETECTED]
        self.assertEqual(len(haz_evs), 1)
        self.assertEqual(haz_evs[0].event.subject_units, (1,))

        # Tick 1: unit 1 does not move (stuck 1), unit 2 takes HP loss -> UNDER_ATTACK, target 501 disappears
        s1 = ha.HostRawSnapshot(
            "m1", 2, 1,
            own_units=(
                _u(1, pos=(18.0, 12.0), hp=100.0, order_verb="move", order_point=(25.0, 12.0)),
                _u(2, pos=(2.0, 2.0), hp=97.0, order_verb="attack", order_target=502),
                _u(3, pos=(5.0, 5.0), order_verb=None, queue=None),
            ),
            contacts=(
                ha.RawContactSample(501, 7, "villager", (22.0, 12.0), visible=False, hp=None),
                ha.RawContactSample(502, 7, "villager", (3.0, 2.0), visible=True, hp=25.0),
            ),
        )
        f1 = adapter.adapt(s1)
        evs1 = extractor.extract(s1, f1, tracked_goals=(goal,))
        kinds1 = {e.event.kind for e in evs1}
        self.assertIn(EventKind.UNDER_ATTACK, kinds1)
        self.assertIn(EventKind.TARGET_NOT_VISIBLE, kinds1)
        self.assertIn(EventKind.HAZARD_CLEARED, kinds1)
        ua = next(e for e in evs1 if e.event.kind == EventKind.UNDER_ATTACK)
        self.assertEqual(ua.source, ha.ObservationSource.DERIVED_SEAT_LOCAL)
        self.assertIn("attacker_id", ua.unknown_fields)
        tnv = next(e for e in evs1 if e.event.kind == EventKind.TARGET_NOT_VISIBLE)
        self.assertIn("target_live_pos", tnv.unknown_fields)

        # Tick 2 & 3: unit 1 remains stationary -> ROUTE_BLOCKED at tick 2, PROGRESS_STALLED at tick 3
        for t in (2, 3):
            st = ha.HostRawSnapshot(
                "m1", 2, t,
                own_units=(
                    _u(1, pos=(18.0, 12.0), hp=100.0, order_verb="move", order_point=(25.0, 12.0)),
                    _u(2, pos=(2.0, 2.0), hp=97.0, order_verb="attack", order_target=502),
                ),
            )
            ft = adapter.adapt(st)
            evst = extractor.extract(st, ft, tracked_goals=(goal,))
            if t == 2:
                self.assertTrue(any(e.event.kind == EventKind.ROUTE_BLOCKED for e in evst))
            else:
                self.assertTrue(any(e.event.kind == EventKind.PROGRESS_STALLED for e in evst))

        # Tick 4: unit 1 moves again -> ROUTE_CLEARED
        s4 = ha.HostRawSnapshot(
            "m1", 2, 4,
            own_units=(
                _u(1, pos=(19.0, 12.0), hp=100.0, order_verb="move", order_point=(25.0, 12.0)),
                _u(2, pos=(2.0, 2.0), hp=97.0, order_verb="attack", order_target=502),
            ),
        )
        f4 = adapter.adapt(s4)
        evs4 = extractor.extract(s4, f4, tracked_goals=(goal,))
        self.assertTrue(any(e.event.kind == EventKind.ROUTE_CLEARED for e in evs4))

    def test_correlator_forbids_non_readback_sources_and_unexecuted_shadow_candidates(self):
        corr = ha.ReadbackCorrelator("m1", 2, max_readback_delay_ticks=2)
        tracker = ha.IdentityTracker("m1", 2)
        tracker.update(ha.HostRawSnapshot("m1", 2, 0, own_units=(_u(1, group_slot=6), _u(2))))
        utr = tracker.all_unit_tracks()
        gtr = tracker.all_group_tracks()

        # Shadow candidate cannot ever have dispatched_to_host=True
        with self.assertRaises(ValueError):
            ha.TrackedCommand(
                "bad", "shadow_candidate", True, "m1", 1, 2, 0, 10, 1, 1,
                LeaseKind.SQUAD, UnitOrderSpec(1, "move", point=(12.0, 10.0)),
            )

        # Unexecuted shadow candidate stays UNKNOWN even if a real readback matches its order!
        scmd = ha.TrackedCommand(
            "scmd-1", "shadow_candidate", False, "m1", 1, 2, 0, 10, 1, 1,
            LeaseKind.SQUAD, UnitOrderSpec(1, "move", point=(12.0, 10.0)),
            group_slot=6, group_generation=1, lease_id=1, lease_grant_seq=1, command_seq=1,
        )
        init_rec = corr.register_command(scmd)
        self.assertIsNotNone(init_rec)
        self.assertEqual(init_rec.status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(init_rec.reason, "shadow_candidate_not_executed_on_host")

        recs, rcpts = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-try-shadow", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 1,
            unit_id=1, unit_generation=1, group_slot=6, group_generation=1,
            command_id="scmd-1", lease_id=1, lease_grant_seq=1, command_seq=1,
            observed_order=UnitOrderSpec(1, "move", point=(12.0, 10.0)),
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(recs[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(rcpts, ())

        # Real dispatched base command MUST reject all non-real-readback sources as UNKNOWN!
        bcmd = ha.TrackedCommand(
            "bcmd-1", "base_controller", True, "m1", 1, 2, 0, 10, 2, 1,
            LeaseKind.SQUAD, UnitOrderSpec(2, "attack", target_id=99),
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
        )
        self.assertIsNone(corr.register_command(bcmd))
        for sk in (
            ha.ReadbackSourceKind.COMMAND_ISSUED_ONLY,
            ha.ReadbackSourceKind.RULE_FIRED_ONLY,
            ha.ReadbackSourceKind.XS_ACK_ONLY,
            ha.ReadbackSourceKind.SYNC_SURROGATE_REPLY,
            ha.ReadbackSourceKind.MISSING,
        ):
            r_list, rc_list = corr.ingest_evidence((ha.ReadbackEvidence(
                f"rb-{sk.value}", sk, "m1", 1, 2, 1,
                unit_id=2, unit_generation=1, command_id="bcmd-1",
                lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
                observed_order=UnitOrderSpec(2, "attack", target_id=99),
            ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
            self.assertEqual(r_list[0].status, ha.CorrelationStatus.UNKNOWN)
            self.assertEqual(r_list[0].reason, f"unproven_source:{sk.value}")
            self.assertEqual(rc_list, ())
        self.assertEqual(corr.get_command("bcmd-1").status, ha.CorrelationStatus.PENDING)

        # Idle readback when expecting attack -> UNKNOWN (cannot assume dropped order succeeded!)
        r_idle, rc_idle = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-idle", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 1,
            unit_id=2, unit_generation=1, command_id="bcmd-1",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
            observed_order=UnitOrderSpec(2, "idle"),
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_idle[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(r_idle[0].reason, "readback_order_state_mismatch")
        self.assertEqual(rc_idle, ())

        # Unknown field on order_verb -> UNKNOWN!
        r_unk, rc_unk = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-unk", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 1,
            unit_id=2, unit_generation=1, command_id="bcmd-1",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
            observed_order=UnitOrderSpec(2, "attack", target_id=99),
            unknown_fields=("order_verb",),
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_unk[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertIn("insufficient_readback_evidence", r_unk[0].reason)
        self.assertEqual(rc_unk, ())

        # Valid delayed real readback at tick 2 (within max_delay=2) -> PROVEN_EFFECTIVE!
        r_ok, rc_ok = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-real-ok", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 2,
            unit_id=2, unit_generation=1, command_id="bcmd-1",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
            observed_order=UnitOrderSpec(2, "attack", target_id=99),
        ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_ok[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
        self.assertEqual(r_ok[0].readback_latency_ticks, 2)
        self.assertEqual(len(rc_ok), 1)
        self.assertEqual(rc_ok[0].status, ReceiptStatus.ACCEPTED)

        # Exact same readback_id replayed -> deduplicated
        r_dup_id, rc_dup_id = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-real-ok", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 2,
            unit_id=2, unit_generation=1, command_id="bcmd-1",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
            observed_order=UnitOrderSpec(2, "attack", target_id=99),
        ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_dup_id[0].reason, "duplicate_readback_id_ignored")
        self.assertEqual(rc_dup_id, ())

        # Distinct conflicting readback on later tick -> escalates to UNKNOWN + REVOKED receipt!
        r_conf, rc_conf = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-real-conflict", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 2,
            unit_id=2, unit_generation=1, command_id="bcmd-1",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
            observed_order=UnitOrderSpec(2, "guard"),
        ),), obs_tick=3, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_conf[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(r_conf[0].reason, "duplicate_or_conflicting_readback")
        self.assertEqual(len(rc_conf), 1)
        self.assertEqual(rc_conf[0].status, ReceiptStatus.REVOKED)

    def test_correlator_queue_cancel_ambiguity_and_same_batch_conflict(self):
        corr = ha.ReadbackCorrelator("m1", 2, max_readback_delay_ticks=2)
        tracker = ha.IdentityTracker("m1", 2)
        tracker.update(ha.HostRawSnapshot(
            "m1", 2, 0,
            own_units=(_u(50, kind="town_center", is_producer=True, queue=("villager", "loom")),),
        ))
        utr = tracker.all_unit_tracks()
        gtr = tracker.all_group_tracks()

        # Cancel without refund proof -> UNKNOWN (cannot distinguish from natural head completion!)
        ccmd = ha.TrackedCommand(
            "q-cancel", "base_controller", True, "m1", 1, 2, 0, 10, 50, 1,
            LeaseKind.QUEUE, UnitOrderSpec(50, "cancel"),
            pre_order_queue=("villager", "loom"),
        )
        corr.register_command(ccmd)
        r_amb, _ = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-q-1", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 1,
            unit_id=50, unit_generation=1, command_id="q-cancel",
            observed_queue=("loom",), cancel_refund_confirmed=False,
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_amb[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(r_amb[0].reason, "ambiguous_queue_head_removal_without_refund_proof")

        # Cancel WITH refund proof -> PROVEN_EFFECTIVE
        r_ok, _ = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-q-2", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 1,
            unit_id=50, unit_generation=1, command_id="q-cancel",
            observed_queue=("loom",), cancel_refund_confirmed=True,
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_ok[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)

        # Same-batch duplicate/conflicting real readbacks -> NEITHER emits ACCEPTED!
        tcmd = ha.TrackedCommand(
            "q-train", "base_controller", True, "m1", 1, 2, 1, 10, 50, 1,
            LeaseKind.QUEUE, UnitOrderSpec(50, "train", item="villager"),
            lease_id=9, lease_grant_seq=9, command_seq=1, pre_order_queue=("loom",),
        )
        corr.register_command(tcmd)
        r_batch, rc_batch = corr.ingest_evidence((
            ha.ReadbackEvidence(
                "rb-b1", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 2,
                unit_id=50, unit_generation=1, command_id="q-train",
                lease_id=9, lease_grant_seq=9, command_seq=1,
                observed_queue=("loom", "villager"),
            ),
            ha.ReadbackEvidence(
                "rb-b2", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m1", 1, 2, 2,
                unit_id=50, unit_generation=1, command_id="q-train",
                lease_id=9, lease_grant_seq=9, command_seq=1,
                observed_queue=("loom",),
            ),
        ), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        self.assertTrue(all(r.status == ha.CorrelationStatus.UNKNOWN for r in r_batch))
        self.assertEqual([rc.status for rc in rc_batch], [ReceiptStatus.UNKNOWN])

    def test_shadow_session_save_restore_tamper_rejection_and_log_correlation(self):
        ev = _SimpleContinueEvaluator()
        session = ha.ShadowBypassSession(
            "m-ser", 2, task_config=TaskConfig(event_debounce_ticks=0), evaluator=ev
        )
        s0 = ha.HostRawSnapshot(
            "m-ser", 2, 0,
            own_units=(_u(10, pos=(10.0, 10.0), hp=100.0, order_verb="idle", group_slot=6),),
            group_slots=(ha.RawGroupSlotSample(6, (10,)),),
        )
        r0 = session.observe_step(s0, auto_correlate_frame=False)
        session.register_goal(Goal("g1", "m-ser", 2, "move", preferred_units=(10,)))
        ord_spec = UnitOrderSpec(10, "move", point=(16.0, 10.0))
        out = session.propose_observed_base_task(
            TaskProposalRequest(
                "g1", "shadow_ser", (10,), LeaseKind.SQUAD,
                PlanCandidate("move_1", (ord_spec,)),
            ),
            r0.frame,
            base_orders=(ord_spec,),
        )
        self.assertTrue(out.accepted)

        s1 = ha.HostRawSnapshot(
            "m-ser", 2, 1,
            own_units=(_u(10, pos=(10.5, 10.0), hp=100.0, order_verb="move", order_point=(16.0, 10.0), group_slot=6),),
            group_slots=(ha.RawGroupSlotSample(6, (10,)),),
        )
        rep1 = session.observe_step(s1)
        # Offline pinned_sim_command_control session MUST NOT falsely prove real execution or set EXECUTING!
        self.assertNotEqual(session.machine.get_task(out.task.task_id).state, TaskState.EXECUTING)
        self.assertTrue(all(
            c.status == ha.CorrelationStatus.UNKNOWN
            and c.source_kind != ha.ReadbackSourceKind.REAL_HOST_READBACK
            and not c.emitted_host_receipt
            for c in rep1.readback_correlations
        ))

        # Save & restore mid-run: last_frame MUST be preserved and round-trip idempotent!
        saved = session.to_json()
        restored = ha.ShadowBypassSession.from_json(saved, evaluator=_SimpleContinueEvaluator())
        self.assertEqual(restored.state_digest(), session.state_digest())
        self.assertIsNotNone(restored.last_frame)
        self.assertEqual(restored.last_frame, session.last_frame)
        self.assertEqual(restored.to_dict(), session.to_dict())

        # Step both identically on tick 2 with HP drop -> UNDER_ATTACK extracted & states remain equal
        s2 = ha.HostRawSnapshot(
            "m-ser", 2, 2,
            own_units=(_u(10, pos=(11.0, 10.0), hp=95.0, order_verb="move", order_point=(16.0, 10.0), group_slot=6),),
            group_slots=(ha.RawGroupSlotSample(6, (10,)),),
        )
        rep_a = session.observe_step(s2)
        rep_b = restored.observe_step(s2)
        self.assertFalse(rep_a.host_control_modified)
        self.assertEqual(session.state_digest(), restored.state_digest())
        self.assertEqual(session.journal.digest(), restored.journal.digest())
        self.assertEqual(session.last_frame, restored.last_frame)
        self.assertTrue(any(e.event.kind == EventKind.UNDER_ATTACK for e in rep_a.events))
        self.assertEqual(session.machine.get_task(out.task.task_id).state, TaskState.OUT_OF_CONTROL)

        # Log correlation query by match/seat/unit/generation/group_slot/tick_range
        session.journal.verify_separation_invariants()
        sliced = session.journal.correlate(
            match_id="m-ser", match_generation=1, seat=2,
            unit_id=10, unit_generation=1, group_slot=6, group_generation=1,
            min_tick=0, max_tick=2,
        )
        self.assertEqual(len(sliced["observations"]), 3)
        self.assertEqual(len(sliced["base_actual_orders"]), 1)
        self.assertGreaterEqual(len(sliced["events"]), 1)
        self.assertGreaterEqual(len(sliced["shadow_candidates"]), 2)
        self.assertGreaterEqual(len(sliced["readback_correlations"]), 1)

        # Tamper detection: corrupted digest, forged executed_on_host=True, cross-seat mismatch
        bad_digest = json.loads(saved)
        bad_digest["body"]["cand_seq"] += 1
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(bad_digest)

        forged_exec = json.loads(saved)
        forged_exec["body"]["journal"]["shadow_candidates"][0]["executed_on_host"] = True
        forged_exec["sha256"] = canonical_digest(forged_exec["body"])
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(forged_exec)

        # Forged cross-seat journal entry with recomputed digest MUST fail closed!
        forged_seat = json.loads(saved)
        forged_seat["body"]["journal"]["events"].append({"seat": 7, "match_id": "m-ser", "tick": 1})
        forged_seat["sha256"] = canonical_digest(forged_seat["body"])
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(forged_seat)

        # Extra unexpected key in snapshot body with recomputed digest MUST fail closed!
        forged_extra = json.loads(saved)
        forged_extra["body"]["extra_key"] = 1
        forged_extra["sha256"] = canonical_digest(forged_extra["body"])
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(forged_extra)

        with self.assertRaises(ValueError):
            ha.ShadowCandidateRecord(
                "r1", "m-ser", 1, 2, 0, "order_proposal", "t1", "g1", 1, 1, None, 1,
                (10,), {10: 1}, (), {}, "forged", executed_on_host=True,
            )

    def test_source_non_elevation_and_required_identity_fields(self):
        # 1) correlate_from_frame MUST NOT elevate non-direct or receipt-gap frames to REAL_HOST_READBACK
        for src, ufields in (
            (ha.ObservationSource.OFFLINE_SIMULATOR_SURROGATE, ("real_per_xs_execution_receipt",)),
            (ha.ObservationSource.APPROXIMATED_HOST_SERVICE, ()),
            (ha.ObservationSource.DERIVED_SEAT_LOCAL, ()),
            (ha.ObservationSource.UNAVAILABLE_UNKNOWN, ()),
            (ha.ObservationSource.DIRECT_HOST_READBACK, ("real_per_xs_execution_receipt",)),
        ):
            with self.subTest(source=src.value, unknown_fields=ufields):
                adapter = ha.PerXsObservationAdapter("m-src", 2)
                corr = ha.ReadbackCorrelator("m-src", 2, max_readback_delay_ticks=2)
                f0 = adapter.adapt(ha.HostRawSnapshot(
                    "m-src", 2, 0,
                    own_units=(_u(10, order_verb="idle", source=src),),
                    source=src,
                    unknown_fields=ufields,
                ))
                cmd = ha.TrackedCommand(
                    "b-src", "base_controller", True, "m-src", 1, 2, 0, 10, 10, 1,
                    LeaseKind.SQUAD, UnitOrderSpec(10, "move", point=(14.0, 10.0)),
                    lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-1",
                )
                corr.register_command(cmd)
                f1 = adapter.adapt(ha.HostRawSnapshot(
                    "m-src", 2, 1,
                    own_units=(_u(10, order_verb="move", order_point=(14.0, 10.0), source=src),),
                    source=src,
                    unknown_fields=ufields,
                ))
                recs, rcpts = corr.correlate_from_frame(f1)
                self.assertEqual(len(recs), 1)
                self.assertEqual(recs[0].status, ha.CorrelationStatus.UNKNOWN)
                self.assertNotEqual(recs[0].source_kind, ha.ReadbackSourceKind.REAL_HOST_READBACK)
                self.assertFalse(recs[0].emitted_host_receipt)
                self.assertEqual(rcpts, ())
                self.assertNotEqual(corr.get_command("b-src").status, ha.CorrelationStatus.PROVEN_EFFECTIVE)

        # 2) Explicit REAL_HOST_READBACK missing ALL or ANY of (lease_id, lease_grant_seq, command_seq, action_id) -> UNKNOWN!
        tracker = ha.IdentityTracker("m-id", 2)
        tracker.update(ha.HostRawSnapshot("m-id", 2, 0, own_units=(_u(2),)))
        utr = tracker.all_unit_tracks()
        gtr = tracker.all_group_tracks()
        ord_spec = UnitOrderSpec(2, "attack", target_id=99)

        missing_cases = (
            ("missing_all_4", dict(lease_id=None, lease_grant_seq=None, command_seq=None, action_id=None), "missing_required_field:lease_id"),
            ("missing_lease_id", dict(lease_id=None, lease_grant_seq=2, command_seq=1, action_id="act-2"), "missing_required_field:lease_id"),
            ("missing_grant_seq", dict(lease_id=2, lease_grant_seq=None, command_seq=1, action_id="act-2"), "missing_required_field:lease_grant_seq"),
            ("missing_command_seq", dict(lease_id=2, lease_grant_seq=2, command_seq=None, action_id="act-2"), "missing_required_field:command_seq"),
            ("missing_action_id", dict(lease_id=2, lease_grant_seq=2, command_seq=1, action_id=None), "missing_required_field:action_id"),
        )
        for tag, kwargs, expected_reason in missing_cases:
            with self.subTest(case=tag):
                corr = ha.ReadbackCorrelator("m-id", 2, max_readback_delay_ticks=2)
                corr.register_command(ha.TrackedCommand(
                    "bcmd-id", "base_controller", True, "m-id", 1, 2, 0, 10, 2, 1,
                    LeaseKind.SQUAD, ord_spec,
                    lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
                ))
                recs, rcpts = corr.ingest_evidence((ha.ReadbackEvidence(
                    f"rb-{tag}", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-id", 1, 2, 1,
                    unit_id=2, unit_generation=1, command_id="bcmd-id",
                    observed_order=ord_spec,
                    **kwargs,
                ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(recs[0].status, ha.CorrelationStatus.UNKNOWN)
                self.assertEqual(recs[0].reason, expected_reason)
                self.assertEqual(rcpts, ())
                self.assertEqual(corr.get_command("bcmd-id").status, ha.CorrelationStatus.PENDING)

        # 3) Offline host_profile correlator refuses even explicit REAL_HOST_READBACK with full identity
        off_corr = ha.ReadbackCorrelator("m-id", 2, host_profile="pinned_sim_command_control")
        self.assertFalse(off_corr.host_can_prove_real_execution)
        off_corr.register_command(ha.TrackedCommand(
            "bcmd-off", "base_controller", True, "m-id", 1, 2, 0, 10, 2, 1,
            LeaseKind.SQUAD, ord_spec,
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
        ))
        o_recs, o_rcpts = off_corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-off-try", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-id", 1, 2, 1,
            unit_id=2, unit_generation=1, command_id="bcmd-off",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
            observed_order=ord_spec,
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(o_recs[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(o_recs[0].reason, "host_cannot_prove_real_execution")
        self.assertEqual(o_rcpts, ())

    def test_timing_reception_window_same_tick_echo_and_same_id_conflict(self):
        tracker = ha.IdentityTracker("m-tm", 2)
        tracker.update(ha.HostRawSnapshot("m-tm", 2, 0, own_units=(_u(2),)))
        utr = tracker.all_unit_tracks()
        gtr = tracker.all_group_tracks()
        ord_move = UnitOrderSpec(2, "move", point=(12.0, 10.0))

        # 1) Expired lease (expires_tick=3) receiving old readback tick=1 at obs_tick=20 (and obs_tick=3) -> UNKNOWN!
        for obs_t in (3, 20):
            corr_exp = ha.ReadbackCorrelator("m-tm", 2, max_readback_delay_ticks=5)
            corr_exp.register_command(ha.TrackedCommand(
                "b-exp", "base_controller", True, "m-tm", 1, 2, 0, 3, 2, 1,
                LeaseKind.SQUAD, ord_move,
                lease_id=2, lease_grant_seq=2, command_seq=1, action_id="a-exp",
            ))
            recs, rcpts = corr_exp.ingest_evidence((ha.ReadbackEvidence(
                f"rb-exp-{obs_t}", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-tm", 1, 2, 1,
                unit_id=2, unit_generation=1, command_id="b-exp",
                lease_id=2, lease_grant_seq=2, command_seq=1, action_id="a-exp",
                observed_order=ord_move,
            ),), obs_tick=obs_t, unit_tracks=utr, group_tracks=gtr)
            self.assertEqual(recs[0].status, ha.CorrelationStatus.UNKNOWN)
            self.assertEqual(recs[0].reason, "readback_received_after_lease_expired")
            self.assertEqual(rcpts, ())

        # 2) Same-batch duplicate readback_id with conflicting states (move vs idle) -> BOTH UNKNOWN, NO ACCEPTED!
        corr_dup = ha.ReadbackCorrelator("m-tm", 2, max_readback_delay_ticks=3)
        corr_dup.register_command(ha.TrackedCommand(
            "b-dup", "base_controller", True, "m-tm", 1, 2, 0, 10, 2, 1,
            LeaseKind.SQUAD, ord_move,
            lease_id=3, lease_grant_seq=3, command_seq=1, action_id="a-dup",
        ))
        recs_d, rcpts_d = corr_dup.ingest_evidence((
            ha.ReadbackEvidence(
                "rb-same-id", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-tm", 1, 2, 1,
                unit_id=2, unit_generation=1, command_id="b-dup",
                lease_id=3, lease_grant_seq=3, command_seq=1, action_id="a-dup",
                observed_order=ord_move,
            ),
            ha.ReadbackEvidence(
                "rb-same-id", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-tm", 1, 2, 1,
                unit_id=2, unit_generation=1, command_id="b-dup",
                lease_id=3, lease_grant_seq=3, command_seq=1, action_id="a-dup",
                observed_order=UnitOrderSpec(2, "idle"),
            ),
        ), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(len(recs_d), 2)
        self.assertTrue(all(r.status == ha.CorrelationStatus.UNKNOWN for r in recs_d))
        self.assertTrue(all(r.reason == "conflicting_duplicate_readback_id" for r in recs_d))
        self.assertEqual([rc.status for rc in rcpts_d], [ReceiptStatus.UNKNOWN])
        self.assertEqual(corr_dup.get_command("b-dup").status, ha.CorrelationStatus.UNKNOWN)

        # 3) Same-tick command echo (ev.tick == sent_tick) at obs_tick=0 or obs_tick=1 -> UNKNOWN!
        for obs_t in (0, 1):
            corr_echo = ha.ReadbackCorrelator("m-tm", 2, max_readback_delay_ticks=3)
            corr_echo.register_command(ha.TrackedCommand(
                "b-echo", "base_controller", True, "m-tm", 1, 2, 0, 10, 2, 1,
                LeaseKind.SQUAD, ord_move,
                lease_id=4, lease_grant_seq=4, command_seq=1, action_id="a-echo",
            ))
            recs_e, rcpts_e = corr_echo.ingest_evidence((ha.ReadbackEvidence(
                f"rb-echo-{obs_t}", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-tm", 1, 2, 0,
                unit_id=2, unit_generation=1, command_id="b-echo",
                lease_id=4, lease_grant_seq=4, command_seq=1, action_id="a-echo",
                observed_order=ord_move,
            ),), obs_tick=obs_t, unit_tracks=utr, group_tracks=gtr)
            self.assertEqual(recs_e[0].status, ha.CorrelationStatus.UNKNOWN)
            self.assertEqual(recs_e[0].reason, "same_tick_command_echo_not_proof")
            self.assertEqual(rcpts_e, ())

        # 4) Positive: delayed-but-legal real readback window (sent=0, ev.tick=1, obs_tick=2 <= max_delay=3 < expires=10)
        corr_ok = ha.ReadbackCorrelator("m-tm", 2, max_readback_delay_ticks=3)
        corr_ok.register_command(ha.TrackedCommand(
            "b-ok", "base_controller", True, "m-tm", 1, 2, 0, 10, 2, 1,
            LeaseKind.SQUAD, ord_move,
            lease_id=5, lease_grant_seq=5, command_seq=1, action_id="a-ok",
        ))
        recs_ok, rcpts_ok = corr_ok.ingest_evidence((ha.ReadbackEvidence(
            "rb-delayed-legal", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-tm", 1, 2, 1,
            unit_id=2, unit_generation=1, command_id="b-ok",
            lease_id=5, lease_grant_seq=5, command_seq=1, action_id="a-ok",
            observed_order=ord_move,
        ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(recs_ok[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
        self.assertEqual([rc.status for rc in rcpts_ok], [ReceiptStatus.ACCEPTED])

        # Cross-batch conflicting reuse of same readback_id revokes prior confirmation!
        recs_cb, rcpts_cb = corr_ok.ingest_evidence((ha.ReadbackEvidence(
            "rb-delayed-legal", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-tm", 1, 2, 1,
            unit_id=2, unit_generation=1, command_id="b-ok",
            lease_id=5, lease_grant_seq=5, command_seq=1, action_id="a-ok",
            observed_order=UnitOrderSpec(2, "idle"),
        ),), obs_tick=3, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(recs_cb[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(recs_cb[0].reason, "conflicting_duplicate_readback_id")
        self.assertEqual([rc.status for rc in rcpts_cb], [ReceiptStatus.REVOKED])
        self.assertEqual(corr_ok.get_command("b-ok").status, ha.CorrelationStatus.UNKNOWN)

        # Reception delay beyond max_delay (sent=0, max_delay=2, ev.tick=1, obs_tick=3) -> UNKNOWN!
        corr_late = ha.ReadbackCorrelator("m-tm", 2, max_readback_delay_ticks=2)
        corr_late.register_command(ha.TrackedCommand(
            "b-late", "base_controller", True, "m-tm", 1, 2, 0, 10, 2, 1,
            LeaseKind.SQUAD, ord_move,
            lease_id=6, lease_grant_seq=6, command_seq=1, action_id="a-late",
        ))
        recs_l, rcpts_l = corr_late.ingest_evidence((ha.ReadbackEvidence(
            "rb-too-late", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-tm", 1, 2, 1,
            unit_id=2, unit_generation=1, command_id="b-late",
            lease_id=6, lease_grant_seq=6, command_seq=1, action_id="a-late",
            observed_order=ord_move,
        ),), obs_tick=3, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(recs_l[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(recs_l[0].reason, "readback_received_after_delay_window")
        self.assertEqual(rcpts_l, ())

    def test_snapshot_last_frame_roundtrip_and_resealed_semantic_forgery_rejection(self):
        session = ha.ShadowBypassSession("m-snap", 2)
        r0 = session.observe_step(
            ha.HostRawSnapshot("m-snap", 2, 0, own_units=(_u(10, order_verb="idle", group_slot=6),),
                               group_slots=(ha.RawGroupSlotSample(6, (10,)),)),
            auto_correlate_frame=False,
        )
        session.register_goal(Goal("g-snap", "m-snap", 2, "move", preferred_units=(10,)))
        ord_spec = UnitOrderSpec(10, "move", point=(14.0, 10.0))
        out = session.propose_shadow_candidate(
            TaskProposalRequest("g-snap", "sc-snap", (10,), LeaseKind.SQUAD, PlanCandidate("p-snap", (ord_spec,))),
            r0.frame,
        )
        self.assertTrue(out.accepted)
        raw = session.to_dict()
        restored = ha.ShadowBypassSession.from_dict(raw)
        self.assertIsNotNone(restored.last_frame)
        self.assertEqual(restored.last_frame, session.last_frame)
        self.assertEqual(restored.state_digest(), session.state_digest())
        self.assertEqual(restored.to_dict(), raw)

        def _reseal(mutator):
            d = json.loads(json.dumps(raw))
            mutator(d["body"])
            d["sha256"] = canonical_digest(d["body"])
            return d

        # 1) Undispatched correlator.status forged to proven_effective + re-sealed digest -> REJECTED!
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                lambda b: b["correlator"]["commands"][0].__setitem__("status", "proven_effective")
            ))

        # 2) Forged host_can_prove_real_execution=True on offline profile + re-sealed digest -> REJECTED!
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                lambda b: b["correlator"].__setitem__("host_can_prove_real_execution", True)
            ))

        # 3) Dropped last_frame=None when tick already observed + re-sealed digest -> REJECTED!
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                lambda b: b.__setitem__("last_frame", None)
            ))

        # 4) Time misalignment: last_frame tick != tracker last_tick + re-sealed digest -> REJECTED!
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                lambda b: b["last_frame"]["observation"].__setitem__("tick", 5)
            ))

        # 5) Seat / match misalignment on last_frame + re-sealed digest -> REJECTED!
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                lambda b: b["last_frame"]["observation"].__setitem__("seat", 7)
            ))
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                lambda b: b["last_frame"]["observation"].__setitem__("match_id", "other-match")
            ))

        # 6) Lease misalignment between correlator and machine + re-sealed digest -> REJECTED!
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                lambda b: b["correlator"]["commands"][0].__setitem__("lease_grant_seq", 999)
            ))

    def test_slot_reset_invalidates_old_group_generation_even_for_living_unit(self):
        session = ha.ShadowBypassSession("m-slot-reset", 2, max_readback_delay_ticks=3)
        s0 = ha.HostRawSnapshot(
            "m-slot-reset", 2, 0,
            own_units=(_u(10, order_verb="idle", group_slot=6),),
            group_slots=(ha.RawGroupSlotSample(6, (10,)),),
        )
        r0 = session.observe_step(s0, auto_correlate_frame=False)
        ord_spec = UnitOrderSpec(10, "move", point=(14.0, 10.0))
        bo = session.record_base_order(ord_spec, r0.frame, lease_kind=LeaseKind.SQUAD)
        self.assertEqual(bo.group_slot, 6)
        self.assertEqual(bo.group_generation, 1)

        # Tick 1: explicit PER slot_reset=True rotates slot 6 to group_generation=2 while unit 10 stays alive!
        s1 = ha.HostRawSnapshot(
            "m-slot-reset", 2, 1,
            own_units=(_u(10, order_verb="move", order_point=(14.0, 10.0), group_slot=6),),
            group_slots=(ha.RawGroupSlotSample(6, (10,), slot_reset=True),),
        )
        rep1 = session.observe_step(s1)
        self.assertEqual(session.tracker.group_track(6).group_generation, 2)
        self.assertEqual(session.correlator.get_command(bo.command_id).status, ha.CorrelationStatus.PENDING)
        self.assertTrue(any(
            c.command_id == bo.command_id
            and c.status == ha.CorrelationStatus.UNKNOWN
            and c.source_kind != ha.ReadbackSourceKind.REAL_HOST_READBACK
            for c in rep1.readback_correlations
        ))

        # Also verify standalone ReadbackCorrelator with REAL_HOST_READBACK rejects stale group_generation!
        corr = ha.ReadbackCorrelator("m-slot-reset", 2, max_readback_delay_ticks=3)
        corr.register_command(ha.TrackedCommand(
            "b-slot", "base_controller", True, "m-slot-reset", 1, 2, 0, 10, 10, 1,
            LeaseKind.SQUAD, ord_spec, group_slot=6, group_generation=1,
        ))
        recs, rcpts = corr.ingest_evidence((ha.ReadbackEvidence(
            "rb-slot-gen2", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-slot-reset", 1, 2, 1,
            unit_id=10, unit_generation=1, group_slot=6, group_generation=2,
            command_id="b-slot", observed_order=ord_spec,
        ),), obs_tick=1, unit_tracks=rep1.frame.unit_tracks, group_tracks=rep1.frame.group_tracks)
        self.assertEqual(recs[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(recs[0].reason, "stale_or_mismatched_group_generation")
        self.assertEqual(rcpts, ())


if __name__ == "__main__":
    unittest.main()
