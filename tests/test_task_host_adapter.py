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

    def test_xs_cross_function_global_goal_order_independence_and_short_interpreter_parity(self):
        """Verify interprocedural XS Goal analysis never equates textual order with runtime order."""

        def _run_public_short_xs(
            xs_text: str,
            entry_func: str,
            *,
            initial_goals: dict[int, int] | None = None,
            call_count: int = 1,
        ) -> tuple[set[int], set[int], dict[int, int]]:
            """Independent tiny deterministic interpreter for synthetic XS programs."""
            import re as _re

            tok_spec = _re.compile(
                r"\s+|//[^\n]*|/\*.*?\*/"
                r"|(?P<INT>0[xX][0-9a-fA-F]+|\d+)"
                r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
                r"|(?P<OP>==|!=|<=|>=|\+=|-=|\+\+|--|[+\-*/=<>])"
                r"|(?P<PUNCT>[(){}\[\];,])",
                _re.DOTALL,
            )
            tokens: list[tuple[str, str]] = []
            pos_t = 0
            while pos_t < len(xs_text):
                m_tok = tok_spec.match(xs_text, pos_t)
                self.assertIsNotNone(m_tok, f"unexpected char at {pos_t}: {xs_text[pos_t:pos_t+10]!r}")
                assert m_tok is not None
                if m_tok.lastgroup is not None:
                    tokens.append((m_tok.lastgroup, m_tok.group()))
                pos_t = m_tok.end()
            goals: dict[int, int] = dict(initial_goals or {})
            written: set[int] = set()
            read: set[int] = set()
            globals_env: dict[str, int] = {}
            funcs: dict[str, tuple[list[str], list[tuple[str, str]]]] = {}

            def _match(seq: list[tuple[str, str]], start: int, o_ch: str, c_ch: str) -> int:
                d = 0
                for idx in range(start, len(seq)):
                    if seq[idx] == ("PUNCT", o_ch):
                        d += 1
                    elif seq[idx] == ("PUNCT", c_ch):
                        d -= 1
                        if d == 0:
                            return idx
                raise AssertionError("unmatched delimiter")

            def _split_commas(seq: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
                if not seq:
                    return []
                out: list[list[tuple[str, str]]] = [[]]
                d = 0
                for tok in seq:
                    if tok[0] == "PUNCT" and tok[1] in "([{":
                        d += 1
                    elif tok[0] == "PUNCT" and tok[1] in ")]}":
                        d -= 1
                    elif tok == ("PUNCT", ",") and d == 0:
                        out.append([])
                        continue
                    out[-1].append(tok)
                return out

            def _eval_expr(expr: list[tuple[str, str]], locals_env: dict[str, int]) -> int:
                pos = [0]
                m = len(expr)

                def _cmp() -> int:
                    v = _add()
                    while pos[0] < m and expr[pos[0]][0] == "OP" and expr[pos[0]][1] in ("==", "!=", "<", ">", "<=", ">="):
                        op = expr[pos[0]][1]
                        pos[0] += 1
                        r = _add()
                        if op == "==":
                            v = int(v == r)
                        elif op == "!=":
                            v = int(v != r)
                        elif op == "<":
                            v = int(v < r)
                        elif op == ">":
                            v = int(v > r)
                        elif op == "<=":
                            v = int(v <= r)
                        else:
                            v = int(v >= r)
                    return v

                def _add() -> int:
                    v = _mul()
                    while pos[0] < m and expr[pos[0]][0] == "OP" and expr[pos[0]][1] in ("+", "-"):
                        op = expr[pos[0]][1]
                        pos[0] += 1
                        r = _mul()
                        v = v + r if op == "+" else v - r
                    return v

                def _mul() -> int:
                    v = _unary()
                    while pos[0] < m and expr[pos[0]][0] == "OP" and expr[pos[0]][1] == "*":
                        pos[0] += 1
                        v *= _unary()
                    return v

                def _unary() -> int:
                    if pos[0] < m and expr[pos[0]][0] == "OP" and expr[pos[0]][1] in ("+", "-"):
                        op = expr[pos[0]][1]
                        pos[0] += 1
                        v = _unary()
                        return v if op == "+" else -v
                    return _primary()

                def _primary() -> int:
                    tk, tv = expr[pos[0]]
                    if tk == "INT":
                        pos[0] += 1
                        return int(tv, 0)
                    if tk == "IDENT":
                        pos[0] += 1
                        if pos[0] < m and expr[pos[0]] == ("PUNCT", "("):
                            end_p = _match(expr, pos[0], "(", ")")
                            arg_toks = _split_commas(expr[pos[0] + 1:end_p])
                            pos[0] = end_p + 1
                            arg_vals = [_eval_expr(a, locals_env) for a in arg_toks]
                            return _call(tv, arg_vals)
                        if tv in locals_env:
                            return locals_env[tv]
                        return globals_env[tv]
                    if tk == "PUNCT" and tv == "(":
                        pos[0] += 1
                        v = _cmp()
                        pos[0] += 1
                        return v
                    raise AssertionError(f"unsupported expr token {expr[pos[0]]}")

                return _cmp()

            def _exec_seq(seq: list[tuple[str, str]], locals_env: dict[str, int], *, top: bool = False) -> None:
                k = 0
                m = len(seq)
                while k < m:
                    if seq[k] == ("PUNCT", ";"):
                        k += 1
                        continue
                    if seq[k] == ("PUNCT", "{"):
                        end_b = _match(seq, k, "{", "}")
                        _exec_seq(seq[k + 1:end_b], locals_env)
                        k = end_b + 1
                        continue
                    if seq[k] == ("IDENT", "if"):
                        end_p = _match(seq, k + 1, "(", ")")
                        cond = _eval_expr(seq[k + 2:end_p], locals_env)
                        # Parse single statement or block for then/else
                        body_start = end_p + 1
                        if seq[body_start] == ("PUNCT", "{"):
                            body_end = _match(seq, body_start, "{", "}") + 1
                        else:
                            body_end = body_start
                            while body_end < m and seq[body_end] != ("PUNCT", ";"):
                                body_end += 1
                            body_end += 1
                        then_slice = seq[body_start:body_end]
                        else_slice: list[tuple[str, str]] = []
                        next_k = body_end
                        if next_k < m and seq[next_k] == ("IDENT", "else"):
                            e_start = next_k + 1
                            if seq[e_start] == ("PUNCT", "{"):
                                e_end = _match(seq, e_start, "{", "}") + 1
                            else:
                                e_end = e_start
                                while e_end < m and seq[e_end] != ("PUNCT", ";"):
                                    e_end += 1
                                e_end += 1
                            else_slice = seq[e_start:e_end]
                            next_k = e_end
                        if cond:
                            _exec_seq(then_slice, locals_env)
                        elif else_slice:
                            _exec_seq(else_slice, locals_env)
                        k = next_k
                        continue
                    # Simple statement
                    st_start = k
                    while k < m and seq[k] != ("PUNCT", ";"):
                        k += 1
                    stmt = seq[st_start:k]
                    if k < m and seq[k] == ("PUNCT", ";"):
                        k += 1
                    if not stmt:
                        continue
                    if stmt[0][0] == "IDENT" and stmt[0][1] in ("int", "const", "extern"):
                        s_i = 0
                        while s_i < len(stmt) and stmt[s_i][1] in ("const", "extern"):
                            s_i += 1
                        vname = stmt[s_i + 1][1]
                        val = _eval_expr(stmt[s_i + 3:], locals_env) if len(stmt) > s_i + 2 else 0
                        if top:
                            globals_env[vname] = val
                        else:
                            locals_env[vname] = val
                    elif len(stmt) >= 3 and stmt[0][0] == "IDENT" and stmt[1][0] == "OP" and stmt[1][1] in ("=", "+=", "-="):
                        vname, op = stmt[0][1], stmt[1][1]
                        rhs = _eval_expr(stmt[2:], locals_env)
                        target = locals_env if vname in locals_env else globals_env
                        if op == "=":
                            target[vname] = rhs
                        elif op == "+=":
                            target[vname] = target[vname] + rhs
                        else:
                            target[vname] = target[vname] - rhs
                    elif len(stmt) == 2 and stmt[0][0] == "IDENT" and stmt[1] in (("OP", "++"), ("OP", "--")):
                        vname = stmt[0][1]
                        target = locals_env if vname in locals_env else globals_env
                        target[vname] += 1 if stmt[1][1] == "++" else -1
                    else:
                        _eval_expr(stmt, locals_env)

            def _call(fname: str, arg_vals: list[int]) -> int:
                if fname == "xsGetGoal":
                    read.add(arg_vals[0])
                    return goals.get(arg_vals[0], 0)
                if fname == "xsSetGoal":
                    written.add(arg_vals[0])
                    goals[arg_vals[0]] = arg_vals[1]
                    return 0
                params, body = funcs[fname]
                local_frame = dict(zip(params, arg_vals))
                _exec_seq(body, local_frame)
                return 0

            # Parse top-level globals & functions
            idx = 0
            top_init: list[tuple[str, str]] = []
            while idx < len(tokens):
                if (
                    idx + 2 < len(tokens)
                    and tokens[idx][0] == "IDENT"
                    and tokens[idx][1] in ("void", "int")
                    and tokens[idx + 1][0] == "IDENT"
                    and tokens[idx + 2] == ("PUNCT", "(")
                ):
                    end_p = _match(tokens, idx + 2, "(", ")")
                    end_b = _match(tokens, end_p + 1, "{", "}")
                    p_parts = _split_commas(tokens[idx + 3:end_p])
                    p_names = [p[-1][1] for p in p_parts if p]
                    funcs[tokens[idx + 1][1]] = (p_names, tokens[end_p + 2:end_b])
                    idx = end_b + 1
                else:
                    st_s = idx
                    while idx < len(tokens) and tokens[idx] != ("PUNCT", ";"):
                        idx += 1
                    top_init.extend(tokens[st_s:idx + 1])
                    idx += 1
            _exec_seq(top_init, {}, top=True)
            for _ in range(call_count):
                _call(entry_func, [])
            return written, read, goals

        per_cb = '(defrule (true) => (xs-script-call "cb"))'

        # 1) Helper defined FIRST reading global g; later function modifies g to OCCUPIED 12816;
        #    callback calls modifier THEN helper -> MUST NOT assume textual order!
        xs_occupied_retarget = """
        int g = 13500;
        void helper() {
            xsSetGoal(g, 1);
        }
        void retarget() {
            g = 12816;
        }
        void cb() {
            retarget();
            helper();
        }
        """
        w1, r1, gstore1 = _run_public_short_xs(xs_occupied_retarget, "cb")
        self.assertEqual(w1, {12816})
        self.assertEqual(gstore1[12816], 1)
        res1 = ha.inspect_readonly_per_xs_fragment(per_cb, xs_occupied_retarget)
        self.assertFalse(res1["passes_readonly_contract"])
        self.assertTrue({12816, 13500}.issubset(set(res1["written_goals"])))
        self.assertEqual({c["goal"] for c in res1["goal_collisions"]}, {12816})
        self.assertTrue(res1["uncertain_goal_refs"])

        # 2) Same cross-function pattern mutating global g to another UNOCCUPIED goal 13502:
        #    cannot prove target is uniquely safe -> conservatively rejected AND static superset covers 13502!
        xs_unoccupied_retarget = """
        int g = 13500;
        void helper() {
            xsSetGoal(g, 1);
        }
        void retarget() {
            g = 13502;
        }
        void cb() {
            retarget();
            helper();
        }
        """
        w2, _, _ = _run_public_short_xs(xs_unoccupied_retarget, "cb")
        self.assertEqual(w2, {13502})
        res2 = ha.inspect_readonly_per_xs_fragment(per_cb, xs_unoccupied_retarget)
        self.assertFalse(res2["passes_readonly_contract"])
        self.assertTrue(w2.issubset(set(res2["written_goals"])))
        self.assertEqual(set(res2["written_goals"]), {13500, 13502})
        self.assertTrue(res2["uncertain_goal_refs"])

        # 3) Helper reads global g via xsGetGoal(g), later function mutates g to occupied 12816
        xs_read_retarget = """
        int g = 13500;
        void helper() {
            int v = xsGetGoal(g);
            xsSetGoal(13501, v);
        }
        void retarget() {
            g = 12816;
        }
        void cb() {
            retarget();
            helper();
        }
        """
        w3, r3, _ = _run_public_short_xs(xs_read_retarget, "cb", initial_goals={12816: 7})
        self.assertEqual(r3, {12816})
        self.assertEqual(w3, {13501})
        res3 = ha.inspect_readonly_per_xs_fragment(per_cb, xs_read_retarget)
        self.assertFalse(res3["passes_readonly_contract"])
        self.assertTrue(r3.issubset(set(res3["read_goals"])))
        self.assertIn(12816, {c["goal"] for c in res3["goal_collisions"]})

        # 4) Multi-hop chained globals in reverse textual order + unbraced if + local copy
        xs_chained = """
        int h = 13500;
        int g = 13500;
        void helper() {
            int dst = g;
            xsSetGoal(dst, 1);
        }
        void copyH() {
            if (xsGetGoal(13505) == 1)
                g = h + 16;
        }
        void setH() {
            h = 12800;
        }
        void cb() {
            setH();
            copyH();
            helper();
        }
        """
        w4, _, _ = _run_public_short_xs(xs_chained, "cb", initial_goals={13505: 1})
        self.assertEqual(w4, {12816})
        res4 = ha.inspect_readonly_per_xs_fragment(per_cb, xs_chained)
        self.assertFalse(res4["passes_readonly_contract"])
        self.assertTrue(w4.issubset(set(res4["written_goals"])))
        self.assertIn(12816, {c["goal"] for c in res4["goal_collisions"]})

        # 5) Cross-function arithmetic increment across callbacks widens to unknown -> rejected!
        xs_unbounded = """
        int g = 13500;
        void helper() {
            xsSetGoal(g, 1);
        }
        void bump() {
            g = g + 1;
        }
        void cb() {
            bump();
            helper();
        }
        """
        w5, _, _ = _run_public_short_xs(xs_unbounded, "cb", call_count=3)
        self.assertEqual(w5, {13501, 13502, 13503})
        res5 = ha.inspect_readonly_per_xs_fragment(per_cb, xs_unbounded)
        self.assertFalse(res5["passes_readonly_contract"])
        self.assertTrue(res5["uncertain_goal_refs"])

        # 6) Positive safe cases: immutable global, local shadowing of mutated global, straight-line locals
        for safe_xs, expected_w in (
            (
                """
                int g = 13500;
                void helper() { xsSetGoal(g, 1); }
                void cb() { helper(); }
                """,
                {13500},
            ),
            (
                """
                int g = 13500;
                void mutate() { g = 12816; }
                void helper() { int g = 13501; xsSetGoal(g, 1); }
                void cb() { mutate(); helper(); }
                """,
                {13501},
            ),
            (
                """
                void cb() {
                    int g = 13500;
                    xsSetGoal(g, 1);
                    g = 13501;
                    xsSetGoal(g, 2);
                }
                """,
                {13500, 13501},
            ),
        ):
            ws, rs, _ = _run_public_short_xs(safe_xs, "cb")
            self.assertEqual(ws, expected_w)
            res_s = ha.inspect_readonly_per_xs_fragment(per_cb, safe_xs)
            self.assertTrue(res_s["passes_readonly_contract"], safe_xs)
            self.assertEqual(set(res_s["written_goals"]), ws)
            self.assertTrue(rs.issubset(set(res_s["read_goals"])))
            self.assertEqual(res_s["uncertain_goal_refs"], [])
            self.assertEqual(res_s["goal_collisions"], [])

    def test_cross_batch_different_command_same_readback_id_conflict_and_strict_restore(self):
        tracker = ha.IdentityTracker("m-xrb", 2)
        tracker.update(ha.HostRawSnapshot(
            "m-xrb", 2, 0,
            own_units=(_u(10), _u(20), _u(30), _u(40)),
        ))
        utr = tracker.all_unit_tracks()
        gtr = tracker.all_group_tracks()

        ord_a = UnitOrderSpec(10, "move", point=(12.0, 10.0))
        ord_b = UnitOrderSpec(20, "attack", target_id=99)
        ord_keep = UnitOrderSpec(30, "move", point=(15.0, 10.0))
        ord_c = UnitOrderSpec(40, "guard")

        # 1) Positive: distinct legal readback_ids for distinct commands confirm & round-trip cleanly
        corr_ok = ha.ReadbackCorrelator("m-xrb", 2, max_readback_delay_ticks=3)
        corr_ok.register_command(ha.TrackedCommand(
            "cmd-a", "base_controller", True, "m-xrb", 1, 2, 0, 10, 10, 1,
            LeaseKind.SQUAD, ord_a, lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-a",
        ))
        corr_ok.register_command(ha.TrackedCommand(
            "cmd-b", "base_controller", True, "m-xrb", 1, 2, 0, 10, 20, 1,
            LeaseKind.SQUAD, ord_b, lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-b",
        ))
        r1_ok, rc1_ok = corr_ok.ingest_evidence((ha.ReadbackEvidence(
            "rb-unique-a", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-xrb", 1, 2, 1,
            unit_id=10, unit_generation=1, command_id="cmd-a",
            lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-a",
            observed_order=ord_a,
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        r2_ok, rc2_ok = corr_ok.ingest_evidence((ha.ReadbackEvidence(
            "rb-unique-b", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-xrb", 1, 2, 2,
            unit_id=20, unit_generation=1, command_id="cmd-b",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-b",
            observed_order=ord_b,
        ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r1_ok[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
        self.assertEqual(r2_ok[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
        self.assertEqual([rc.status for rc in rc1_ok + rc2_ok], [ReceiptStatus.ACCEPTED, ReceiptStatus.ACCEPTED])
        snap_ok = corr_ok.to_dict()
        self.assertEqual(ha.ReadbackCorrelator.from_dict(snap_ok).to_dict(), snap_ok)

        # 2) Cross-batch conflict: DIFFERENT commands reusing SAME readback_id with conflicting payload
        corr = ha.ReadbackCorrelator("m-xrb", 2, max_readback_delay_ticks=4)
        corr.register_command(ha.TrackedCommand(
            "cmd-a", "base_controller", True, "m-xrb", 1, 2, 0, 10, 10, 1,
            LeaseKind.SQUAD, ord_a, lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-a",
        ))
        corr.register_command(ha.TrackedCommand(
            "cmd-b", "base_controller", True, "m-xrb", 1, 2, 0, 10, 20, 1,
            LeaseKind.SQUAD, ord_b, lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-b",
        ))
        corr.register_command(ha.TrackedCommand(
            "cmd-keep", "base_controller", True, "m-xrb", 1, 2, 0, 10, 30, 1,
            LeaseKind.SQUAD, ord_keep, lease_id=3, lease_grant_seq=3, command_seq=1, action_id="act-keep",
        ))
        corr.register_command(ha.TrackedCommand(
            "cmd-c", "base_controller", True, "m-xrb", 1, 2, 0, 10, 40, 1,
            LeaseKind.SQUAD, ord_c, lease_id=4, lease_grant_seq=4, command_seq=1, action_id="act-c",
        ))

        # Batch 1: confirm cmd-a with "rb-shared" and unrelated cmd-keep with "rb-keep"
        b1_recs, b1_rcpts = corr.ingest_evidence((
            ha.ReadbackEvidence(
                "rb-shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-xrb", 1, 2, 1,
                unit_id=10, unit_generation=1, command_id="cmd-a",
                lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-a",
                observed_order=ord_a,
            ),
            ha.ReadbackEvidence(
                "rb-keep", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-xrb", 1, 2, 1,
                unit_id=30, unit_generation=1, command_id="cmd-keep",
                lease_id=3, lease_grant_seq=3, command_seq=1, action_id="act-keep",
                observed_order=ord_keep,
            ),
        ), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual([r.status for r in b1_recs], [ha.CorrelationStatus.PROVEN_EFFECTIVE] * 2)
        self.assertEqual([rc.status for rc in b1_rcpts], [ReceiptStatus.ACCEPTED, ReceiptStatus.ACCEPTED])

        # Batch 2: cmd-b reuses "rb-shared" with conflicting payload -> BOTH cmd-a AND cmd-b must conflict/revoke!
        b2_recs, b2_rcpts = corr.ingest_evidence((
            ha.ReadbackEvidence(
                "rb-shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-xrb", 1, 2, 2,
                unit_id=20, unit_generation=1, command_id="cmd-b",
                lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-b",
                observed_order=ord_b,
            ),
        ), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(corr.get_command("cmd-a").status, ha.CorrelationStatus.UNKNOWN)
        self.assertIsNone(corr.get_command("cmd-a").proven_tick)
        self.assertIsNone(corr.get_command("cmd-a").proven_readback_id)
        self.assertEqual(corr.get_command("cmd-a").status_reason, "conflicting_duplicate_readback_id")
        self.assertEqual(corr.get_command("cmd-b").status, ha.CorrelationStatus.UNKNOWN)
        self.assertIsNone(corr.get_command("cmd-b").proven_tick)
        self.assertIsNone(corr.get_command("cmd-b").proven_readback_id)
        self.assertEqual(corr.get_command("cmd-b").status_reason, "conflicting_duplicate_readback_id")
        # Unrelated cmd-keep remains PROVEN_EFFECTIVE!
        self.assertEqual(corr.get_command("cmd-keep").status, ha.CorrelationStatus.PROVEN_EFFECTIVE)

        rcpt_by_lease = {rc.lease_id: rc.status for rc in b2_rcpts}
        self.assertEqual(rcpt_by_lease, {1: ReceiptStatus.REVOKED, 2: ReceiptStatus.UNKNOWN})
        rec_by_cmd = {r.command_id: r for r in b2_recs}
        self.assertEqual(set(rec_by_cmd.keys()), {"cmd-a", "cmd-b"})
        self.assertEqual(rec_by_cmd["cmd-a"].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(rec_by_cmd["cmd-a"].host_receipt_status, ReceiptStatus.REVOKED.value)
        self.assertEqual(rec_by_cmd["cmd-b"].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(rec_by_cmd["cmd-b"].host_receipt_status, ReceiptStatus.UNKNOWN.value)

        # Self-generated state MUST strictly restore and round-trip identically!
        snap_after_b2 = corr.to_dict()
        restored = ha.ReadbackCorrelator.from_dict(snap_after_b2)
        self.assertEqual(restored.to_dict(), snap_after_b2)

        # Forging cmd-a back to proven_effective while "rb-shared" is conflicted MUST still fail!
        forged_snap = json.loads(json.dumps(snap_after_b2))
        for item in forged_snap["commands"]:
            if item["command_id"] == "cmd-a":
                item["status"] = "proven_effective"
                item["proven_tick"] = 1
                item["proven_readback_id"] = "rb-shared"
        with self.assertRaises(ValueError):
            ha.ReadbackCorrelator.from_dict(forged_snap)

        # Batch 3 on restored correlator: cmd-c reusing "rb-shared" is also rejected without re-emitting cmd-a receipt
        b3_recs, b3_rcpts = restored.ingest_evidence((
            ha.ReadbackEvidence(
                "rb-shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-xrb", 1, 2, 3,
                unit_id=40, unit_generation=1, command_id="cmd-c",
                lease_id=4, lease_grant_seq=4, command_seq=1, action_id="act-c",
                observed_order=ord_c,
            ),
        ), obs_tick=3, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual([r.command_id for r in b3_recs], ["cmd-c"])
        self.assertEqual(restored.get_command("cmd-c").status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual([(rc.lease_id, rc.status) for rc in b3_rcpts], [(4, ReceiptStatus.UNKNOWN)])
        self.assertEqual(ha.ReadbackCorrelator.from_dict(restored.to_dict()).to_dict(), restored.to_dict())

        # 3) LRU eviction edge case: even if "rb-1" was evicted from seen_readback_ids,
        #    reusing "rb-1" for another command STILL revokes the previously proven command!
        corr_lru = ha.ReadbackCorrelator("m-xrb", 2, max_readback_delay_ticks=4, max_seen_readback_ids=2)
        corr_lru.register_command(ha.TrackedCommand(
            "lru-1", "base_controller", True, "m-xrb", 1, 2, 0, 10, 10, 1,
            LeaseKind.SQUAD, ord_a, lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-1",
        ))
        corr_lru.register_command(ha.TrackedCommand(
            "lru-2", "base_controller", True, "m-xrb", 1, 2, 0, 10, 20, 1,
            LeaseKind.SQUAD, ord_b, lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-2",
        ))
        corr_lru.register_command(ha.TrackedCommand(
            "lru-3", "base_controller", True, "m-xrb", 1, 2, 0, 10, 30, 1,
            LeaseKind.SQUAD, ord_keep, lease_id=3, lease_grant_seq=3, command_seq=1, action_id="act-3",
        ))
        corr_lru.register_command(ha.TrackedCommand(
            "lru-4", "base_controller", True, "m-xrb", 1, 2, 0, 10, 40, 1,
            LeaseKind.SQUAD, ord_c, lease_id=4, lease_grant_seq=4, command_seq=1, action_id="act-4",
        ))
        for rid, cid, uid, lid, aid, spec in (
            ("rb-lru-1", "lru-1", 10, 1, "act-1", ord_a),
            ("rb-lru-2", "lru-2", 20, 2, "act-2", ord_b),
            ("rb-lru-3", "lru-3", 30, 3, "act-3", ord_keep),
        ):
            corr_lru.ingest_evidence((ha.ReadbackEvidence(
                rid, ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-xrb", 1, 2, 1,
                unit_id=uid, unit_generation=1, command_id=cid,
                lease_id=lid, lease_grant_seq=lid, command_seq=1, action_id=aid,
                observed_order=spec,
            ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(corr_lru.get_command("lru-1").status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
        _, lru_rcpts = corr_lru.ingest_evidence((ha.ReadbackEvidence(
            "rb-lru-1", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-xrb", 1, 2, 2,
            unit_id=40, unit_generation=1, command_id="lru-4",
            lease_id=4, lease_grant_seq=4, command_seq=1, action_id="act-4",
            observed_order=ord_c,
        ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(corr_lru.get_command("lru-1").status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(corr_lru.get_command("lru-4").status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual({rc.lease_id: rc.status for rc in lru_rcpts}, {1: ReceiptStatus.REVOKED, 4: ReceiptStatus.UNKNOWN})
        self.assertEqual(ha.ReadbackCorrelator.from_dict(corr_lru.to_dict()).to_dict(), corr_lru.to_dict())

    def test_clock_rollback_recover_clock_immediate_save_restore_and_last_frame_guards(self):
        session = ha.ShadowBypassSession("m-clk", 2)
        pre_rb_frame = None
        for t in (0, 1, 2, 3):
            rep = session.observe_step(
                ha.HostRawSnapshot(
                    "m-clk", 2, t, time_ms=t * 1000,
                    own_units=(_u(10, pos=(10.0 + t * 0.5, 10.0), group_slot=6),),
                    group_slots=(ha.RawGroupSlotSample(6, (10,)),),
                ),
                auto_correlate_frame=False,
            )
            pre_rb_frame = rep.frame
        self.assertFalse(session.awaiting_post_recovery_frame)
        self.assertIsNotNone(session.last_frame)
        normal_raw = session.to_dict()

        # Trigger rollback: tick=3 -> tick=1
        rb_rep = session.observe_step(
            ha.HostRawSnapshot(
                "m-clk", 2, 1, time_ms=1000,
                own_units=(_u(10, pos=(10.5, 10.0), group_slot=6),),
                group_slots=(ha.RawGroupSlotSample(6, (10,)),),
            ),
            auto_correlate_frame=False,
        )
        self.assertTrue(rb_rep.frame.clock_rollback)
        self.assertTrue(session.tracker.clock_fault)
        self.assertTrue(session.machine.clock_fault)
        self.assertFalse(session.awaiting_post_recovery_frame)
        fault_raw = session.to_dict()
        self.assertEqual(ha.ShadowBypassSession.from_dict(fault_raw).to_dict(), fault_raw)

        # Recover at tick=3, time_ms=3000 -> explicit intermediate state (next frame not yet observed)
        session.recover_clock(3, time_ms=3000)
        self.assertFalse(session.tracker.clock_fault)
        self.assertFalse(session.machine.clock_fault)
        self.assertEqual(session.tracker.last_tick, 3)
        self.assertEqual(session.tracker.last_time_ms, 3000)
        self.assertIsNone(session.last_frame)
        self.assertTrue(session.awaiting_post_recovery_frame)

        # Immediate save/restore right after recover_clock(3, time_ms=3000) MUST succeed!
        recovered_raw = session.to_dict()
        restored = ha.ShadowBypassSession.from_dict(recovered_raw)
        self.assertIsNone(restored.last_frame)
        self.assertTrue(restored.awaiting_post_recovery_frame)
        self.assertEqual(restored.tracker.last_tick, 3)
        self.assertEqual(restored.tracker.last_time_ms, 3000)
        self.assertEqual(restored.state_digest(), session.state_digest())
        self.assertEqual(restored.to_dict(), recovered_raw)

        # Recording an order with a stale pre-rollback frame before observing next frame MUST fail!
        assert pre_rb_frame is not None
        with self.assertRaises(ValueError):
            restored.record_base_order(UnitOrderSpec(10, "guard"), pre_rb_frame)

        # Continue observing tick=3 (3000ms) and tick=4 (4000ms) on both original & restored -> identical!
        for next_t in (3, 4):
            snap_next = ha.HostRawSnapshot(
                "m-clk", 2, next_t, time_ms=next_t * 1000,
                own_units=(_u(10, pos=(11.5 + (next_t - 3) * 0.5, 10.0), group_slot=6),),
                group_slots=(ha.RawGroupSlotSample(6, (10,)),),
            )
            session.observe_step(snap_next)
            restored.observe_step(snap_next)
            self.assertFalse(session.awaiting_post_recovery_frame)
            self.assertFalse(restored.awaiting_post_recovery_frame)
            self.assertIsNotNone(restored.last_frame)
            self.assertEqual(session.last_frame, restored.last_frame)
            self.assertEqual(session.state_digest(), restored.state_digest())

        # Pure time_ms rollback (same tick=4, time_ms 4000 -> 3500) + recover_clock(4, time_ms=4000) -> immediate save/restore OK
        session.observe_step(ha.HostRawSnapshot(
            "m-clk", 2, 4, time_ms=3500,
            own_units=(_u(10, pos=(12.0, 10.0), group_slot=6),),
            group_slots=(ha.RawGroupSlotSample(6, (10,)),),
        ))
        self.assertTrue(session.tracker.clock_fault)
        session.recover_clock(4, time_ms=4000)
        self.assertTrue(session.awaiting_post_recovery_frame)
        self.assertIsNone(session.last_frame)
        ms_rec_raw = session.to_dict()
        self.assertEqual(ha.ShadowBypassSession.from_dict(ms_rec_raw).to_dict(), ms_rec_raw)

        # Strict negative checks: illegal deletion of last_frame MUST remain rejected even if re-sealed!
        def _reseal(base_raw: dict, mutator):
            d = json.loads(json.dumps(base_raw))
            mutator(d["body"])
            d["sha256"] = canonical_digest(d["body"])
            return d

        # 1) Normal session: delete last_frame (awaiting_post_recovery_frame=False) -> REJECTED
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(normal_raw, lambda b: b.__setitem__("last_frame", None)))

        # 2) Normal session: delete last_frame AND flip awaiting_post_recovery_frame=True -> REJECTED
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                normal_raw,
                lambda b: (b.__setitem__("last_frame", None), b.__setitem__("awaiting_post_recovery_frame", True)),
            ))

        # 3) Normal session: delete last_frame + awaiting=True + fake clock_rollback=True on latest obs -> REJECTED
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                normal_raw,
                lambda b: (
                    b.__setitem__("last_frame", None),
                    b.__setitem__("awaiting_post_recovery_frame", True),
                    b["journal"]["observations"][-1].__setitem__("clock_rollback", True),
                ),
            ))

        # 4) Active clock_fault (before recover_clock): delete last_frame -> REJECTED (for both flag values)
        for flag in (False, True):
            with self.assertRaises(ValueError):
                ha.ShadowBypassSession.from_dict(_reseal(
                    fault_raw,
                    lambda b, f=flag: (
                        b.__setitem__("last_frame", None),
                        b.__setitem__("awaiting_post_recovery_frame", f),
                    ),
                ))

        # 5) Normal session with last_frame present: flip awaiting_post_recovery_frame=True -> REJECTED
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                normal_raw, lambda b: b.__setitem__("awaiting_post_recovery_frame", True)
            ))

        # 6) Recovered intermediate snapshot: clear awaiting_post_recovery_frame=False while last_frame=None -> REJECTED
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                recovered_raw, lambda b: b.__setitem__("awaiting_post_recovery_frame", False)
            ))

    def test_cross_seat_frame_rejection_and_restore_order_group_identity_checks(self):
        session2 = ha.ShadowBypassSession("m-seat", 2)
        session7 = ha.ShadowBypassSession("m-seat", 7)

        r2 = session2.observe_step(
            ha.HostRawSnapshot(
                "m-seat", 2, 0,
                own_units=(
                    _u(10, group_slot=6),
                    _u(11, group_slot=8),
                    _u(12, group_slot=9),
                ),
                group_slots=(
                    ha.RawGroupSlotSample(6, (10,)),
                    ha.RawGroupSlotSample(8, (11,)),
                    ha.RawGroupSlotSample(9, (12,)),
                ),
            ),
            auto_correlate_frame=False,
        )
        r7 = session7.observe_step(
            ha.HostRawSnapshot(
                "m-seat", 7, 0,
                own_units=(_u(70, group_slot=3),),
                group_slots=(ha.RawGroupSlotSample(3, (70,)),),
            ),
            auto_correlate_frame=False,
        )

        session2.register_goal(Goal("g-base", "m-seat", 2, "raid", preferred_units=(11,)))
        session2.register_goal(Goal("g-cand", "m-seat", 2, "escort", preferred_units=(12,)))

        # 1) Seat 2 MUST reject Seat 7's frame across ALL recording/proposal/correlation APIs
        with self.assertRaises(ValueError):
            session2.record_base_order(UnitOrderSpec(70, "attack", target_id=10), r7.frame)
        with self.assertRaises(ValueError):
            session2.record_base_order(UnitOrderSpec(10, "attack", target_id=70), r7.frame)
        with self.assertRaises(ValueError):
            session2.propose_shadow_candidate(
                TaskProposalRequest(
                    "g-cand", "sc-xseat", (70,), LeaseKind.SQUAD,
                    PlanCandidate("p-xseat", (UnitOrderSpec(70, "guard"),)),
                ),
                r7.frame,
            )
        with self.assertRaises(ValueError):
            session2.propose_observed_base_task(
                TaskProposalRequest(
                    "g-base", "ob-xseat", (70,), LeaseKind.SQUAD,
                    PlanCandidate("p-xseat2", (UnitOrderSpec(70, "guard"),)),
                ),
                r7.frame,
                base_orders=(UnitOrderSpec(70, "guard"),),
            )
        with self.assertRaises(ValueError):
            session2.correlator.correlate_from_frame(r7.frame)

        # Seat 2 MUST also reject recording Seat 7's unit ID even when passing Seat 2's own frame!
        with self.assertRaises(ValueError):
            session2.record_base_order(UnitOrderSpec(70, "attack", target_id=10), r2.frame)
        with self.assertRaises(ValueError):
            session2.propose_observed_base_task(
                TaskProposalRequest(
                    "g-base", "ob-foreign-unit", (11,), LeaseKind.SQUAD,
                    PlanCandidate("p-ok", (UnitOrderSpec(11, "attack", target_id=70),)),
                ),
                r2.frame,
                base_orders=(
                    UnitOrderSpec(11, "attack", target_id=70),
                    UnitOrderSpec(70, "guard"),
                ),
            )

        # Ensure NONE of the rejected attempts polluted Seat 2's journal or correlator!
        self.assertEqual(session2.journal.base_actual_orders, [])
        self.assertEqual(session2.correlator.commands(), {})

        # 2) Valid seat-2 recording: standalone base order + leased base task + shadow candidate
        bo = session2.record_base_order(
            UnitOrderSpec(10, "attack", target_id=70), r2.frame, lease_kind=LeaseKind.SQUAD
        )
        self.assertEqual(bo.seat, 2)
        self.assertEqual(bo.group_slot, 6)
        self.assertEqual(bo.group_generation, 1)

        out_base = session2.propose_observed_base_task(
            TaskProposalRequest(
                "g-base", "ob-s2", (11,), LeaseKind.SQUAD,
                PlanCandidate("p-base", (UnitOrderSpec(11, "attack", target_id=71),)),
            ),
            r2.frame,
            base_orders=(UnitOrderSpec(11, "attack", target_id=71),),
        )
        self.assertTrue(out_base.accepted)

        out_cand = session2.propose_shadow_candidate(
            TaskProposalRequest(
                "g-cand", "sc-s2", (12,), LeaseKind.SQUAD,
                PlanCandidate("p-cand", (UnitOrderSpec(12, "attack", target_id=72),)),
            ),
            r2.frame,
        )
        self.assertTrue(out_cand.accepted)

        # Clean round-trip succeeds
        raw = session2.to_dict()
        restored = ha.ShadowBypassSession.from_dict(raw)
        self.assertEqual(restored.to_dict(), raw)

        # Stale frame / dead unit / cross-match frame rejected after advancing
        r2_t1 = session2.observe_step(
            ha.HostRawSnapshot(
                "m-seat", 2, 1,
                own_units=(_u(11, group_slot=8), _u(12, group_slot=9)),
                group_slots=(
                    ha.RawGroupSlotSample(8, (11,)),
                    ha.RawGroupSlotSample(9, (12,)),
                ),
            ),
            auto_correlate_frame=False,
        )
        # Passing stale tick-0 frame r2.frame rejected
        with self.assertRaises(ValueError):
            session2.record_base_order(UnitOrderSpec(11, "guard"), r2.frame)
        # Recording order for unit 10 (now dead/retired in tick 1) rejected
        with self.assertRaises(ValueError):
            session2.record_base_order(UnitOrderSpec(10, "guard"), r2_t1.frame)

        # 3) Restore-time tampering with re-sealed outer sha256 MUST ALL fail closed!
        def _reseal(mutator):
            d = json.loads(json.dumps(raw))
            mutator(d["body"])
            d["sha256"] = canonical_digest(d["body"])
            return d

        def _cmd_index(body: dict, cid: str) -> int:
            for idx, c in enumerate(body["correlator"]["commands"]):
                if c["command_id"] == cid:
                    return idx
            raise AssertionError(f"missing {cid}")

        standalone_cid = bo.command_id
        leased_base_cid = next(
            row["command_id"] for row in raw["body"]["journal"]["base_actual_orders"]
            if row["unit_id"] == 11
        )
        shadow_cand_cid = next(
            c["command_id"] for c in raw["body"]["correlator"]["commands"]
            if c["unit_id"] == 12
        )

        tamper_cases = (
            (
                "only_base_journal_order_target_changed",
                lambda b: b["journal"]["base_actual_orders"][0]["order"].__setitem__("target_id", 999),
            ),
            (
                "only_correlator_standalone_order_target_changed",
                lambda b: b["correlator"]["commands"][_cmd_index(b, standalone_cid)]["expected_order"].__setitem__("target_id", 999),
            ),
            (
                "only_correlator_leased_order_target_changed",
                lambda b: b["correlator"]["commands"][_cmd_index(b, leased_base_cid)]["expected_order"].__setitem__("target_id", 999),
            ),
            (
                "only_correlator_shadow_candidate_order_target_changed",
                lambda b: b["correlator"]["commands"][_cmd_index(b, shadow_cand_cid)]["expected_order"].__setitem__("target_id", 999),
            ),
            (
                "only_shadow_candidate_detail_order_target_changed",
                lambda b: next(
                    r for r in b["journal"]["shadow_candidates"]
                    if r["candidate_kind"] == "order_proposal" and r["unit_ids"] == [12]
                )["detail"]["orders"][0].__setitem__("target_id", 999),
            ),
            (
                "both_base_journal_and_correlator_leased_target_changed_vs_machine",
                lambda b: (
                    next(r for r in b["journal"]["base_actual_orders"] if r["unit_id"] == 11)["order"].__setitem__("target_id", 999),
                    b["correlator"]["commands"][_cmd_index(b, leased_base_cid)]["expected_order"].__setitem__("target_id", 999),
                ),
            ),
            (
                "only_base_journal_group_slot_changed",
                lambda b: b["journal"]["base_actual_orders"][0].__setitem__("group_slot", 8),
            ),
            (
                "only_correlator_group_slot_changed",
                lambda b: b["correlator"]["commands"][_cmd_index(b, standalone_cid)].__setitem__("group_slot", 8),
            ),
            (
                "both_base_journal_and_correlator_group_slot_changed_vs_tracker",
                lambda b: (
                    b["journal"]["base_actual_orders"][0].__setitem__("group_slot", 8),
                    b["correlator"]["commands"][_cmd_index(b, standalone_cid)].__setitem__("group_slot", 8),
                ),
            ),
            (
                "base_journal_command_id_stripped",
                lambda b: b["journal"]["base_actual_orders"][0].__setitem__("command_id", ""),
            ),
            (
                "base_journal_lease_kind_changed",
                lambda b: b["journal"]["base_actual_orders"][0].__setitem__("lease_kind", "queue"),
            ),
            (
                "base_journal_match_id_changed_same_generation",
                lambda b: b["journal"]["base_actual_orders"][0].__setitem__("match_id", "other-match"),
            ),
            (
                "readback_correlation_group_slot_changed",
                lambda b: b["journal"]["readback_correlations"][0].__setitem__("group_slot", 6),
            ),
            (
                "readback_correlation_command_seq_changed",
                lambda b: b["journal"]["readback_correlations"][0].__setitem__("command_seq", 99),
            ),
        )
        for tag, mut in tamper_cases:
            with self.subTest(tamper=tag):
                with self.assertRaises(ValueError, msg=f"tamper {tag} should have been rejected"):
                    ha.ShadowBypassSession.from_dict(_reseal(mut))

    def test_conflict_readback_long_lived_revocation_survives_cache_eviction_and_restore(self):
        """Conflicted readback_id remains revoked across cache eviction & save/restore within same match/seat."""
        tracker = ha.IdentityTracker("m-revoke", 2)
        tracker.update(ha.HostRawSnapshot(
            "m-revoke", 2, 0,
            own_units=tuple(_u(10 + i) for i in range(12)),
        ))
        utr = tracker.all_unit_tracks()
        gtr = tracker.all_group_tracks()

        def _reg(corr_obj: ha.ReadbackCorrelator, idx: int, cid: str, verb: str = "move") -> UnitOrderSpec:
            uid = 10 + idx
            spec = (
                UnitOrderSpec(uid, "move", point=(12.0 + idx, 10.0))
                if verb == "move"
                else UnitOrderSpec(uid, "attack", target_id=90 + idx)
            )
            corr_obj.register_command(ha.TrackedCommand(
                cid, "base_controller", True, "m-revoke", 1, 2, 0, 20, uid, 1,
                LeaseKind.SQUAD, spec,
                lease_id=idx + 1, lease_grant_seq=idx + 1, command_seq=1, action_id=f"act-{cid}",
            ))
            return spec

        def _roundtrip(corr_obj: ha.ReadbackCorrelator) -> ha.ReadbackCorrelator:
            snap = corr_obj.to_dict()
            restored = ha.ReadbackCorrelator.from_dict(snap)
            self.assertEqual(restored.to_dict(), snap)
            return restored

        # Test both max_seen_readback_ids=2 and boundary max_seen_readback_ids=1
        for max_seen in (2, 1):
            with self.subTest(max_seen_readback_ids=max_seen):
                corr = ha.ReadbackCorrelator(
                    "m-revoke", 2, max_readback_delay_ticks=10, max_seen_readback_ids=max_seen
                )
                ord_a = _reg(corr, 0, "cmd-a", "move")
                ord_b = _reg(corr, 1, "cmd-b", "attack")
                ord_l1 = _reg(corr, 2, "cmd-legal-1", "move")
                ord_l2 = _reg(corr, 3, "cmd-legal-2", "move")
                ord_l3 = _reg(corr, 4, "cmd-legal-3", "move")
                ord_c = _reg(corr, 5, "cmd-c", "attack")
                ord_l4 = _reg(corr, 6, "cmd-legal-4", "move")
                ord_l5 = _reg(corr, 7, "cmd-legal-5", "move")
                ord_d = _reg(corr, 8, "cmd-d", "move")
                ord_ok_end = _reg(corr, 9, "cmd-legal-after", "move")

                # Step 1: Command A confirmed with ID "shared"
                r1, rc1 = corr.ingest_evidence((ha.ReadbackEvidence(
                    "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 1,
                    unit_id=10, unit_generation=1, command_id="cmd-a",
                    lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-cmd-a",
                    observed_order=ord_a,
                ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(r1[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                self.assertEqual([rc.status for rc in rc1], [ReceiptStatus.ACCEPTED])
                self.assertEqual(corr.revoked_readback_ids, frozenset())
                corr = _roundtrip(corr)

                # Step 2: Command B reuses "shared" -> revokes A and rejects B
                r2, rc2 = corr.ingest_evidence((ha.ReadbackEvidence(
                    "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 2,
                    unit_id=11, unit_generation=1, command_id="cmd-b",
                    lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-cmd-b",
                    observed_order=ord_b,
                ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(corr.get_command("cmd-a").status, ha.CorrelationStatus.UNKNOWN)
                self.assertIsNone(corr.get_command("cmd-a").proven_readback_id)
                self.assertEqual(corr.get_command("cmd-b").status, ha.CorrelationStatus.UNKNOWN)
                self.assertEqual({rc.lease_id: rc.status for rc in rc2}, {1: ReceiptStatus.REVOKED, 2: ReceiptStatus.UNKNOWN})
                self.assertTrue(all(r.status == ha.CorrelationStatus.UNKNOWN for r in r2))
                self.assertIn("shared", corr.revoked_readback_ids)
                corr = _roundtrip(corr)

                # Step 3: Enough distinct legal IDs confirm and evict "shared" from bounded seen cache
                for idx_l, (rid, cid, uid, lid, spec) in enumerate((
                    ("rb-legal-1", "cmd-legal-1", 12, 3, ord_l1),
                    ("rb-legal-2", "cmd-legal-2", 13, 4, ord_l2),
                    ("rb-legal-3", "cmd-legal-3", 14, 5, ord_l3),
                ), start=3):
                    rl, rcl = corr.ingest_evidence((ha.ReadbackEvidence(
                        rid, ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, idx_l,
                        unit_id=uid, unit_generation=1, command_id=cid,
                        lease_id=lid, lease_grant_seq=lid, command_seq=1, action_id=f"act-{cid}",
                        observed_order=spec,
                    ),), obs_tick=idx_l, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(rl[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                    self.assertEqual([rc.status for rc in rcl], [ReceiptStatus.ACCEPTED])

                snap_evicted = corr.to_dict()
                self.assertNotIn("shared", snap_evicted["seen_readback_ids"])
                self.assertNotIn("shared", snap_evicted["seen_readback_digests"])
                self.assertIn("shared", snap_evicted["revoked_readback_ids"])
                corr = _roundtrip(corr)

                # Forgery checks after eviction: restoring forged proven command OR stripped revoked set MUST fail!
                forged_proven = json.loads(json.dumps(snap_evicted))
                for item in forged_proven["commands"]:
                    if item["command_id"] == "cmd-a":
                        item["status"] = "proven_effective"
                        item["status_reason"] = "order_state_matched_exact"
                        item["proven_tick"] = 1
                        item["proven_readback_id"] = "shared"
                with self.assertRaises(ValueError):
                    ha.ReadbackCorrelator.from_dict(forged_proven)

                forged_stripped = json.loads(json.dumps(snap_evicted))
                forged_stripped["revoked_readback_ids"] = []
                with self.assertRaises(ValueError):
                    ha.ReadbackCorrelator.from_dict(forged_stripped)

                # Step 4a: Reuse "shared" for brand-new pending Command C AFTER cache eviction -> MUST REJECT!
                r4, rc4 = corr.ingest_evidence((ha.ReadbackEvidence(
                    "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 6,
                    unit_id=15, unit_generation=1, command_id="cmd-c",
                    lease_id=6, lease_grant_seq=6, command_seq=1, action_id="act-cmd-c",
                    observed_order=ord_c,
                ),), obs_tick=6, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(len(r4), 1)
                self.assertEqual(r4[0].status, ha.CorrelationStatus.UNKNOWN)
                self.assertEqual(r4[0].reason, "conflicting_duplicate_readback_id")
                self.assertEqual(corr.get_command("cmd-c").status, ha.CorrelationStatus.UNKNOWN)
                self.assertIsNone(corr.get_command("cmd-c").proven_tick)
                self.assertIsNone(corr.get_command("cmd-c").proven_readback_id)
                self.assertTrue(all(rc.status != ReceiptStatus.ACCEPTED for rc in rc4))
                self.assertEqual([(rc.lease_id, rc.status) for rc in rc4], [(6, ReceiptStatus.UNKNOWN)])
                corr = _roundtrip(corr)

                # Step 4b: Evict "shared" AGAIN with more legal IDs, restore, then try replaying A, lease-only D, and explicit release
                for tick_l, (rid, cid, uid, lid, spec) in enumerate((
                    ("rb-legal-4", "cmd-legal-4", 16, 7, ord_l4),
                    ("rb-legal-5", "cmd-legal-5", 17, 8, ord_l5),
                ), start=7):
                    rl2, rcl2 = corr.ingest_evidence((ha.ReadbackEvidence(
                        rid, ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, tick_l,
                        unit_id=uid, unit_generation=1, command_id=cid,
                        lease_id=lid, lease_grant_seq=lid, command_seq=1, action_id=f"act-{cid}",
                        observed_order=spec,
                    ),), obs_tick=tick_l, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(rl2[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                    self.assertEqual([rc.status for rc in rcl2], [ReceiptStatus.ACCEPTED])
                self.assertNotIn("shared", corr.to_dict()["seen_readback_ids"])
                corr = _roundtrip(corr)

                # Replay A's payload with "shared" -> STILL rejected, never re-proven, never ACCEPTED
                r_rep_a, rc_rep_a = corr.ingest_evidence((ha.ReadbackEvidence(
                    "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 1,
                    unit_id=10, unit_generation=1, command_id="cmd-a",
                    lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-cmd-a",
                    observed_order=ord_a,
                ),), obs_tick=9, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(r_rep_a[0].status, ha.CorrelationStatus.UNKNOWN)
                self.assertEqual(r_rep_a[0].reason, "conflicting_duplicate_readback_id")
                self.assertEqual(corr.get_command("cmd-a").status, ha.CorrelationStatus.UNKNOWN)
                self.assertTrue(all(rc.status != ReceiptStatus.ACCEPTED for rc in rc_rep_a))

                # Match pending Command D via lease key (command_id=None) with "shared" -> STILL rejected
                r_d, rc_d = corr.ingest_evidence((ha.ReadbackEvidence(
                    "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 9,
                    unit_id=18, unit_generation=1, command_id=None,
                    lease_id=9, lease_grant_seq=9, command_seq=1, action_id="act-cmd-d",
                    observed_order=ord_d,
                ),), obs_tick=9, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(r_d[0].status, ha.CorrelationStatus.UNKNOWN)
                self.assertEqual(corr.get_command("cmd-d").status, ha.CorrelationStatus.UNKNOWN)
                self.assertTrue(all(rc.status != ReceiptStatus.ACCEPTED for rc in rc_d))

                # Explicit release using revoked "shared" -> STILL rejected, never PROVEN_RELEASED
                r_rel, rc_rel = corr.ingest_evidence((ha.ReadbackEvidence(
                    "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 9,
                    lease_id=3, lease_grant_seq=3, explicit_release_reason="base_released",
                ),), obs_tick=9, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(r_rel[0].status, ha.CorrelationStatus.UNKNOWN)
                self.assertEqual(r_rel[0].reason, "conflicting_duplicate_readback_id")
                self.assertEqual(rc_rel, ())
                corr = _roundtrip(corr)

                # Step 5: Unrelated legal positive case AFTER conflict + eviction still confirms cleanly!
                r_ok, rc_ok = corr.ingest_evidence((ha.ReadbackEvidence(
                    "rb-legal-after", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 10,
                    unit_id=19, unit_generation=1, command_id="cmd-legal-after",
                    lease_id=10, lease_grant_seq=10, command_seq=1, action_id="act-cmd-legal-after",
                    observed_order=ord_ok_end,
                ),), obs_tick=10, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(r_ok[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                self.assertEqual([rc.status for rc in rc_ok], [ReceiptStatus.ACCEPTED])
                for keep_cid in ("cmd-legal-1", "cmd-legal-2", "cmd-legal-3", "cmd-legal-4", "cmd-legal-5", "cmd-legal-after"):
                    self.assertEqual(corr.get_command(keep_cid).status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                corr = _roundtrip(corr)

                # Cross-match reset clears revoked_readback_ids for the new match generation
                corr.reset_for_new_match("m-revoke-next", 2)
                self.assertEqual(corr.revoked_readback_ids, frozenset())
                _roundtrip(corr)

        # Distinct-readback conflict revocation ALSO permanently revokes old proven ID & conflicting ID across eviction
        corr_dist = ha.ReadbackCorrelator("m-revoke", 2, max_readback_delay_ticks=10, max_seen_readback_ids=2)
        ord0 = _reg(corr_dist, 0, "d-0", "move")
        ord1 = _reg(corr_dist, 1, "d-1", "move")
        ord2 = _reg(corr_dist, 2, "d-2", "move")
        ord3 = _reg(corr_dist, 3, "d-3", "move")
        ord4 = _reg(corr_dist, 4, "d-4", "move")
        ord5 = _reg(corr_dist, 5, "d-5", "move")
        corr_dist.ingest_evidence((ha.ReadbackEvidence(
            "rb-orig", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 1,
            unit_id=10, unit_generation=1, command_id="d-0",
            lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-d-0",
            observed_order=ord0,
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        # Evict "rb-orig", then revoke d-0 using distinct "rb-second"
        for t, rid, cid, uid, lid, sp in (
            (2, "rb-fill-1", "d-1", 11, 2, ord1),
            (3, "rb-fill-2", "d-2", 12, 3, ord2),
        ):
            corr_dist.ingest_evidence((ha.ReadbackEvidence(
                rid, ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, t,
                unit_id=uid, unit_generation=1, command_id=cid,
                lease_id=lid, lease_grant_seq=lid, command_seq=1, action_id=f"act-{cid}",
                observed_order=sp,
            ),), obs_tick=t, unit_tracks=utr, group_tracks=gtr)
        _, rc_rev = corr_dist.ingest_evidence((ha.ReadbackEvidence(
            "rb-second", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 4,
            unit_id=10, unit_generation=1, command_id="d-0",
            lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-d-0",
            observed_order=UnitOrderSpec(10, "guard"),
        ),), obs_tick=4, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual([rc.status for rc in rc_rev], [ReceiptStatus.REVOKED])
        self.assertTrue({"rb-orig", "rb-second"}.issubset(corr_dist.revoked_readback_ids))
        corr_dist = _roundtrip(corr_dist)
        # Evict "rb-second" as well
        for t, rid, cid, uid, lid, sp in (
            (5, "rb-fill-3", "d-3", 13, 4, ord3),
            (6, "rb-fill-4", "d-4", 14, 5, ord4),
        ):
            corr_dist.ingest_evidence((ha.ReadbackEvidence(
                rid, ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, t,
                unit_id=uid, unit_generation=1, command_id=cid,
                lease_id=lid, lease_grant_seq=lid, command_seq=1, action_id=f"act-{cid}",
                observed_order=sp,
            ),), obs_tick=t, unit_tracks=utr, group_tracks=gtr)
        corr_dist = _roundtrip(corr_dist)
        # Reusing evicted "rb-orig" for pending d-5 MUST STILL FAIL!
        r_resurrect, rc_resurrect = corr_dist.ingest_evidence((ha.ReadbackEvidence(
            "rb-orig", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-revoke", 1, 2, 7,
            unit_id=15, unit_generation=1, command_id="d-5",
            lease_id=6, lease_grant_seq=6, command_seq=1, action_id="act-d-5",
            observed_order=ord5,
        ),), obs_tick=7, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_resurrect[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(corr_dist.get_command("d-5").status, ha.CorrelationStatus.UNKNOWN)
        self.assertTrue(all(rc.status != ReceiptStatus.ACCEPTED for rc in rc_resurrect))

        # Session-level snapshot tamper: stripping revoked_readback_ids while journal recorded conflict MUST fail!
        sess = ha.ShadowBypassSession("m-sess-rev", 2)
        sess.observe_step(
            ha.HostRawSnapshot("m-sess-rev", 2, 0, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-sess-shared", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-rev", 1, 2, 0,
                    unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "move", point=(12.0, 10.0)),
                ),
                ha.ReadbackEvidence(
                    "rb-sess-shared", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-rev", 1, 2, 0,
                    unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                ),
            ),
            auto_correlate_frame=False,
        )
        self.assertIn("rb-sess-shared", sess.correlator.revoked_readback_ids)
        sess_raw = sess.to_dict()
        self.assertEqual(ha.ShadowBypassSession.from_dict(sess_raw).to_dict(), sess_raw)
        tampered_sess = json.loads(json.dumps(sess_raw))
        tampered_sess["body"]["correlator"]["revoked_readback_ids"] = []
        tampered_sess["body"]["correlator"]["seen_readback_digests"]["rb-sess-shared"] = "deadbeef"
        tampered_sess["sha256"] = canonical_digest(tampered_sess["body"])
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(tampered_sess)

    def test_xs_block_scoping_flat_local_parity_and_conservative_ambiguity_rejection(self):
        """XS static analysis matches public simulator function-flat locals and conservatively rejects ambiguity.

        Public simulator XS semantics (``AOE2_sim`` ``sim/per/xs_host.py`` and synthetic short
        interpreter): each function invocation shares one flat ``local`` dictionary across
        nested ``{ ... }``, ``if``/``else``, and ``while`` blocks, so an inner ``int g = ...;``
        mutates the outer function-local binding and persists after the block exits.
        ``tools/xs_eval.py`` also runs with a flat function ``env`` and rejects inner local
        redeclaration at parse time. Real AoE2 DE live XS scoping remains unverified
        (``live_verified=False``; no live safety claim).
        """
        from tools import xs_eval

        def _run_flat_local_xs(
            xs_text: str,
            entry_func: str,
            *,
            initial_goals: dict[int, int] | None = None,
        ) -> tuple[set[int], set[int], dict[int, int]]:
            """Small reference interpreter mirroring ``AOE2_sim`` ``sim/per/xs_host.py`` flat function locals."""
            import re as _re

            tok_spec = _re.compile(
                r"\s+|//[^\n]*|/\*.*?\*/"
                r"|(?P<INT>0[xX][0-9a-fA-F]+|\d+)"
                r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
                r"|(?P<OP>==|!=|<=|>=|\+=|-=|\+\+|--|[+\-*/=<>])"
                r"|(?P<PUNCT>[(){}\[\];,])",
                _re.DOTALL,
            )
            tokens: list[tuple[str, str]] = []
            pos_t = 0
            while pos_t < len(xs_text):
                m_tok = tok_spec.match(xs_text, pos_t)
                self.assertIsNotNone(m_tok)
                assert m_tok is not None
                if m_tok.lastgroup is not None:
                    tokens.append((m_tok.lastgroup, m_tok.group()))
                pos_t = m_tok.end()
            goals: dict[int, int] = dict(initial_goals or {})
            written: set[int] = set()
            read: set[int] = set()
            globals_env: dict[str, tuple[int, bool]] = {}
            funcs: dict[str, tuple[list[str], list[tuple[str, str]]]] = {}

            def _match(seq: list[tuple[str, str]], start: int, o_ch: str, c_ch: str) -> int:
                d = 0
                for idx in range(start, len(seq)):
                    if seq[idx] == ("PUNCT", o_ch):
                        d += 1
                    elif seq[idx] == ("PUNCT", c_ch):
                        d -= 1
                        if d == 0:
                            return idx
                raise AssertionError("unmatched delimiter")

            def _split_commas(seq: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
                if not seq:
                    return []
                out: list[list[tuple[str, str]]] = [[]]
                d = 0
                for tok in seq:
                    if tok[0] == "PUNCT" and tok[1] in "([{":
                        d += 1
                    elif tok[0] == "PUNCT" and tok[1] in ")]}":
                        d -= 1
                    elif tok == ("PUNCT", ",") and d == 0:
                        out.append([])
                        continue
                    out[-1].append(tok)
                return out

            def _eval_expr(expr: list[tuple[str, str]], locals_env: dict[str, tuple[int, bool]]) -> int:
                pos = [0]
                m = len(expr)

                def _cmp() -> int:
                    v = _add()
                    while pos[0] < m and expr[pos[0]][0] == "OP" and expr[pos[0]][1] in ("==", "!=", "<", ">", "<=", ">="):
                        op = expr[pos[0]][1]
                        pos[0] += 1
                        r = _add()
                        v = int(
                            v == r if op == "==" else
                            v != r if op == "!=" else
                            v < r if op == "<" else
                            v > r if op == ">" else
                            v <= r if op == "<=" else
                            v >= r
                        )
                    return v

                def _add() -> int:
                    v = _mul()
                    while pos[0] < m and expr[pos[0]][0] == "OP" and expr[pos[0]][1] in ("+", "-"):
                        op = expr[pos[0]][1]
                        pos[0] += 1
                        r = _mul()
                        v = v + r if op == "+" else v - r
                    return v

                def _mul() -> int:
                    v = _unary()
                    while pos[0] < m and expr[pos[0]][0] == "OP" and expr[pos[0]][1] == "*":
                        pos[0] += 1
                        v *= _unary()
                    return v

                def _unary() -> int:
                    if pos[0] < m and expr[pos[0]][0] == "OP" and expr[pos[0]][1] in ("+", "-"):
                        op = expr[pos[0]][1]
                        pos[0] += 1
                        v = _unary()
                        return v if op == "+" else -v
                    return _primary()

                def _primary() -> int:
                    tk, tv = expr[pos[0]]
                    if tk == "INT":
                        pos[0] += 1
                        return int(tv, 0)
                    if tk == "IDENT":
                        pos[0] += 1
                        if pos[0] < m and expr[pos[0]] == ("PUNCT", "("):
                            end_p = _match(expr, pos[0], "(", ")")
                            arg_toks = _split_commas(expr[pos[0] + 1:end_p])
                            pos[0] = end_p + 1
                            return _call(tv, [_eval_expr(a, locals_env) for a in arg_toks])
                        if tv in locals_env:
                            return locals_env[tv][0]
                        return globals_env[tv][0]
                    if tk == "PUNCT" and tv == "(":
                        pos[0] += 1
                        v = _cmp()
                        pos[0] += 1
                        return v
                    raise AssertionError(f"unsupported expr token {expr[pos[0]]}")

                return _cmp()

            def _exec_seq(seq: list[tuple[str, str]], locals_env: dict[str, tuple[int, bool]], *, top: bool = False) -> None:
                k = 0
                m = len(seq)
                while k < m:
                    if seq[k] == ("PUNCT", ";"):
                        k += 1
                        continue
                    if seq[k] == ("PUNCT", "{"):
                        end_b = _match(seq, k, "{", "}")
                        _exec_seq(seq[k + 1:end_b], locals_env)
                        k = end_b + 1
                        continue
                    if seq[k] == ("IDENT", "if"):
                        end_p = _match(seq, k + 1, "(", ")")
                        cond = _eval_expr(seq[k + 2:end_p], locals_env)
                        b_start = end_p + 1
                        if seq[b_start] == ("PUNCT", "{"):
                            b_end = _match(seq, b_start, "{", "}") + 1
                        else:
                            b_end = b_start
                            while b_end < m and seq[b_end] != ("PUNCT", ";"):
                                b_end += 1
                            b_end += 1
                        then_slice = seq[b_start:b_end]
                        else_slice: list[tuple[str, str]] = []
                        next_k = b_end
                        if next_k < m and seq[next_k] == ("IDENT", "else"):
                            e_start = next_k + 1
                            if seq[e_start] == ("PUNCT", "{"):
                                e_end = _match(seq, e_start, "{", "}") + 1
                            else:
                                e_end = e_start
                                while e_end < m and seq[e_end] != ("PUNCT", ";"):
                                    e_end += 1
                                e_end += 1
                            else_slice = seq[e_start:e_end]
                            next_k = e_end
                        if cond:
                            _exec_seq(then_slice, locals_env)
                        elif else_slice:
                            _exec_seq(else_slice, locals_env)
                        k = next_k
                        continue
                    if seq[k] == ("IDENT", "while"):
                        end_p = _match(seq, k + 1, "(", ")")
                        cond_toks = seq[k + 2:end_p]
                        b_start = end_p + 1
                        b_end = _match(seq, b_start, "{", "}") + 1
                        while _eval_expr(cond_toks, locals_env):
                            _exec_seq(seq[b_start:b_end], locals_env)
                        k = b_end
                        continue
                    st_start = k
                    while k < m and seq[k] != ("PUNCT", ";"):
                        k += 1
                    stmt = seq[st_start:k]
                    if k < m and seq[k] == ("PUNCT", ";"):
                        k += 1
                    if not stmt:
                        continue
                    if stmt[0][0] == "IDENT" and stmt[0][1] in ("int", "const", "extern"):
                        s_i = 0
                        is_const = False
                        while s_i < len(stmt) and stmt[s_i][1] in ("const", "extern"):
                            if stmt[s_i][1] == "const":
                                is_const = True
                            s_i += 1
                        vname = stmt[s_i + 1][1]
                        val = _eval_expr(stmt[s_i + 3:], locals_env) if len(stmt) > s_i + 2 else 0
                        if top:
                            globals_env[vname] = (val, is_const)
                        else:
                            # Mirrors sim/per/xs_host.py: flat local[name] = (kind, val, const)
                            locals_env[vname] = (val, is_const)
                    elif len(stmt) >= 3 and stmt[0][0] == "IDENT" and stmt[1] == ("OP", "="):
                        vname = stmt[0][1]
                        rhs = _eval_expr(stmt[2:], locals_env)
                        target = locals_env if vname in locals_env else globals_env
                        if target[vname][1]:
                            raise ValueError(f"cannot assign const {vname}")
                        target[vname] = (rhs, False)
                    else:
                        _eval_expr(stmt, locals_env)

            def _call(fname: str, arg_vals: list[int]) -> int:
                if fname == "xsGetGoal":
                    read.add(arg_vals[0])
                    return goals.get(arg_vals[0], 0)
                if fname == "xsSetGoal":
                    written.add(arg_vals[0])
                    goals[arg_vals[0]] = arg_vals[1]
                    return 0
                params, body = funcs[fname]
                _exec_seq(body, {p: (v, False) for p, v in zip(params, arg_vals)})
                return 0

            idx = 0
            top_init: list[tuple[str, str]] = []
            while idx < len(tokens):
                if (
                    idx + 2 < len(tokens)
                    and tokens[idx][0] == "IDENT"
                    and tokens[idx][1] in ("void", "int")
                    and tokens[idx + 1][0] == "IDENT"
                    and tokens[idx + 2] == ("PUNCT", "(")
                ):
                    end_p = _match(tokens, idx + 2, "(", ")")
                    end_b = _match(tokens, end_p + 1, "{", "}")
                    p_parts = _split_commas(tokens[idx + 3:end_p])
                    p_names = [p[-1][1] for p in p_parts if p]
                    funcs[tokens[idx + 1][1]] = (p_names, tokens[end_p + 2:end_b])
                    idx = end_b + 1
                else:
                    st_s = idx
                    while idx < len(tokens) and tokens[idx] != ("PUNCT", ";"):
                        idx += 1
                    top_init.extend(tokens[st_s:idx + 1])
                    idx += 1
            _exec_seq(top_init, {}, top=True)
            _call(entry_func, [])
            return written, read, goals

        per_cb = '(defrule (true) => (xs-script-call "cb"))'

        # 1) Inner redeclaration inside if/nested block/const/unbraced/while/nested-twice + outer xsSetGoal:
        #    public simulator shares function local binding so outer xsSetGoal ACTUALLY writes the inner value!
        redecl_occupied_cases = (
            (
                "if_inner_redecl_occupied",
                """
                void cb() {
                    int g = 13500;
                    if (xsGetGoal(13505) == 1) {
                        int g = 12816;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                {13505: 1},
            ),
            (
                "plain_nested_block_redecl_occupied",
                """
                void cb() {
                    int g = 13500;
                    {
                        int g = 12816;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                {},
            ),
            (
                "unbraced_if_redecl_occupied",
                """
                void cb() {
                    int g = 13500;
                    if (xsGetGoal(13505) == 1)
                        int g = 12816;
                    xsSetGoal(g, 1);
                }
                """,
                {13505: 1},
            ),
            (
                "double_nested_block_redecl_occupied",
                """
                void cb() {
                    int g = 13500;
                    if (xsGetGoal(13505) == 1) {
                        {
                            int g = 12816;
                        }
                    }
                    xsSetGoal(g, 1);
                }
                """,
                {13505: 1},
            ),
            (
                "const_outer_redeclared_in_if_occupied",
                """
                void cb() {
                    const int g = 13500;
                    if (xsGetGoal(13505) == 1) {
                        int g = 12816;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                {13505: 1},
            ),
            (
                "while_inner_redecl_occupied",
                """
                void cb() {
                    int g = 13500;
                    int i = 0;
                    while (i < 1) {
                        int g = 12816;
                        i = i + 1;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                {},
            ),
            (
                "nested_block_shadows_global_occupied",
                """
                int g = 13500;
                void cb() {
                    if (xsGetGoal(13505) == 1) {
                        int g = 12816;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                {13505: 1},
            ),
            (
                "escaped_block_local_occupied",
                """
                void cb() {
                    if (xsGetGoal(13505) == 1) {
                        int g = 12816;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                {13505: 1},
            ),
            (
                "outer_local_shadows_global_then_inner_redecl_occupied",
                """
                int g = 13500;
                void helper() {
                    int g = 13501;
                    if (xsGetGoal(13505) == 1) {
                        int g = 12816;
                    }
                    xsSetGoal(g, 1);
                }
                void cb() { helper(); }
                """,
                {13505: 1},
            ),
        )
        for tag, code, init_g in redecl_occupied_cases:
            with self.subTest(case=tag):
                sim_w, _, _ = _run_flat_local_xs(code, "cb", initial_goals=init_g)
                self.assertEqual(sim_w, {12816})
                res = ha.inspect_readonly_per_xs_fragment(per_cb, code)
                self.assertFalse(res["passes_readonly_contract"])
                self.assertFalse(res["live_verified"])
                self.assertTrue(sim_w.issubset(set(res["written_goals"])))
                self.assertIn(12816, {c["goal"] for c in res["goal_collisions"]})
                self.assertTrue(res["unsupported_syntax"])
                self.assertTrue(res["uncertain_goal_refs"])
                self.assertIn("unverified", res["xs_scope_semantics"]["live_game_aoe2de"])

        # Cross-check with tools/xs_eval.py: inner redeclaration is also rejected at parse time!
        with self.assertRaises(ValueError):
            xs_eval.Program("""
                void cb() {
                    int g = 13500;
                    if (xsGetGoal(13505) == 1) {
                        int g = 12816;
                    }
                    xsSetGoal(g, 1);
                }
            """)

        # 2) Uncertain condition & scoping ambiguity with UNOCCUPIED inner goals -> MUST still reject!
        ambig_unoccupied_cases = (
            (
                "if_uncertain_inner_redecl_unoccupied",
                """
                void cb() {
                    int g = 13500;
                    if (xsGetGoal(13505) == 1) {
                        int g = 13502;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                ({13505: 0}, {13500}),
                ({13505: 1}, {13502}),
                {13500, 13502},
            ),
            (
                "plain_nested_block_redecl_unoccupied",
                """
                void cb() {
                    int g = 13500;
                    {
                        int g = 13502;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                ({}, {13502}),
                ({}, {13502}),
                {13500, 13502},
            ),
            (
                "if_else_redecl_different_unoccupied",
                """
                void cb() {
                    int g = 13500;
                    if (xsGetGoal(13505) == 1) {
                        int g = 13502;
                    } else {
                        int g = 13503;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                ({13505: 0}, {13503}),
                ({13505: 1}, {13502}),
                {13500, 13502, 13503},
            ),
            (
                "inner_redecl_same_value_still_ambiguous",
                """
                void cb() {
                    int g = 13500;
                    {
                        int g = 13500;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                ({}, {13500}),
                ({}, {13500}),
                {13500},
            ),
            (
                "escaped_block_local_unoccupied",
                """
                void cb() {
                    {
                        int g = 13502;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                ({}, {13502}),
                ({}, {13502}),
                {13502},
            ),
            (
                "if_uncertain_assignment_no_redecl_unoccupied",
                """
                void cb() {
                    int g = 13500;
                    if (xsGetGoal(13505) == 1) {
                        g = 13502;
                    }
                    xsSetGoal(g, 1);
                }
                """,
                ({13505: 0}, {13500}),
                ({13505: 1}, {13502}),
                {13500, 13502},
            ),
        )
        for tag, code, (g0, w0), (g1, w1), expected_static_w in ambig_unoccupied_cases:
            with self.subTest(case=tag):
                sim_w0, _, _ = _run_flat_local_xs(code, "cb", initial_goals=g0)
                sim_w1, _, _ = _run_flat_local_xs(code, "cb", initial_goals=g1)
                self.assertEqual(sim_w0, w0)
                self.assertEqual(sim_w1, w1)
                res = ha.inspect_readonly_per_xs_fragment(per_cb, code)
                self.assertFalse(res["passes_readonly_contract"])
                self.assertEqual(set(res["written_goals"]), expected_static_w)
                self.assertTrue(res["uncertain_goal_refs"])

        # 3) Const reassignment rejected, while normal immutable constants and non-conflicting positive cases PASS!
        for bad_const_tag, bad_const_code in (
            ("const_global_reassigned", "const int G = 13500; void mut() { G = 12816; } void cb() { xsSetGoal(G, 1); }"),
            ("const_local_reassigned", "void cb() { const int g = 13500; g = 13501; xsSetGoal(g, 1); }"),
            ("const_missing_init", "void cb() { const int g; xsSetGoal(13500, 1); }"),
        ):
            with self.subTest(case=bad_const_tag):
                res_bc = ha.inspect_readonly_per_xs_fragment(per_cb, bad_const_code)
                self.assertFalse(res_bc["passes_readonly_contract"])
                self.assertTrue(res_bc["unsupported_syntax"])

        # 4) Positive safe cases: outer function-local shadowing of mutated global, immutable consts,
        #    non-conflicting inner block locals that never collide or escape, clean loops
        safe_cases = (
            (
                "outer_local_shadows_mutated_global",
                """
                int g = 13500;
                void mutate() { g = 12816; }
                void helper() {
                    int g = 13501;
                    if (xsGetGoal(13505) == 1) {
                        int val = 2;
                        xsSetGoal(g, val);
                    }
                    xsSetGoal(g, 3);
                }
                void cb() { mutate(); helper(); }
                """,
                {13505: 1},
                {13501},
            ),
            (
                "immutable_const_global_and_local",
                """
                const int BASE = 13500;
                void cb() {
                    const int TARGET = BASE + 2;
                    if (xsGetGoal(13505) == 1) {
                        xsSetGoal(TARGET, 1);
                    }
                    xsSetGoal(TARGET, 2);
                }
                """,
                {13505: 1},
                {13502},
            ),
            (
                "non_conflicting_if_else_disjoint_locals",
                """
                void cb() {
                    int g = 13500;
                    if (xsGetGoal(13505) == 1) {
                        int v = 1;
                        xsSetGoal(g, v);
                    } else {
                        int v = 2;
                        xsSetGoal(g, v);
                    }
                    xsSetGoal(g, 3);
                }
                """,
                {13505: 1},
                {13500},
            ),
            (
                "non_conflicting_while_fresh_inner_local",
                """
                void cb() {
                    int g = 13500;
                    int i = 0;
                    while (i < 2) {
                        int v = 1;
                        xsSetGoal(g, v);
                        i = i + 1;
                    }
                }
                """,
                {},
                {13500},
            ),
            (
                "separate_functions_same_local_name",
                """
                void f1() { int g = 13501; xsSetGoal(g, 1); }
                void f2() { int g = 13502; xsSetGoal(g, 2); }
                void cb() { f1(); f2(); }
                """,
                {},
                {13501, 13502},
            ),
        )
        for tag, code, init_g, expected_w in safe_cases:
            with self.subTest(safe_case=tag):
                sim_w, _, _ = _run_flat_local_xs(code, "cb", initial_goals=init_g)
                self.assertEqual(sim_w, expected_w)
                res = ha.inspect_readonly_per_xs_fragment(per_cb, code)
                self.assertTrue(res["passes_readonly_contract"], f"{tag}: {res}")
                self.assertFalse(res["live_verified"])
                self.assertEqual(set(res["written_goals"]), expected_w)
                self.assertEqual(res["goal_collisions"], [])
                self.assertEqual(res["uncertain_goal_refs"], [])
                self.assertEqual(res["unsupported_syntax"], [])

    def test_counterexample1_revoked_prior_proven_id_other_never_resurrects(self):
        """Counterexample 1 (#154): A proven by 'shared', B proven by 'other', then B reuses 'shared'.

        Both A and B confirmations are revoked, ALL prior proven IDs (including 'other') stay
        permanently revoked and auditable across bounded cache eviction (max_seen=1/2) and
        consecutive save/restore, and reusing 'other' for new C MUST reject (never ACCEPTED /
        PROVEN_EFFECTIVE). Unrelated legal readbacks, idempotent replays, explicit release,
        and new-match resets continue to work cleanly.
        """
        tracker = ha.IdentityTracker("m-ce1", 2)
        tracker.update(ha.HostRawSnapshot(
            "m-ce1", 2, 0,
            own_units=tuple(_u(10 + i) for i in range(14)),
        ))
        utr = tracker.all_unit_tracks()
        gtr = tracker.all_group_tracks()

        def _reg(corr_obj: ha.ReadbackCorrelator, idx: int, cid: str, verb: str = "move") -> UnitOrderSpec:
            uid = 10 + idx
            spec = (
                UnitOrderSpec(uid, "move", point=(12.0 + idx, 10.0))
                if verb == "move"
                else UnitOrderSpec(uid, "attack", target_id=90 + idx)
            )
            corr_obj.register_command(ha.TrackedCommand(
                cid, "base_controller", True, corr_obj.match_id, corr_obj.match_generation,
                2, 0, 30, uid, 1, LeaseKind.SQUAD, spec,
                lease_id=idx + 1, lease_grant_seq=idx + 1, command_seq=1, action_id=f"act-{cid}",
            ))
            return spec

        def _double_roundtrip(corr_obj: ha.ReadbackCorrelator) -> ha.ReadbackCorrelator:
            snap1 = corr_obj.to_dict()
            r1 = ha.ReadbackCorrelator.from_dict(snap1)
            self.assertEqual(r1.to_dict(), snap1)
            r2 = ha.ReadbackCorrelator.from_dict(r1.to_dict())
            self.assertEqual(r2.to_dict(), snap1)
            return r2

        for max_seen in (2, 1):
            for match_b_by_lease_only in (False, True):
                with self.subTest(max_seen=max_seen, lease_only=match_b_by_lease_only):
                    corr = ha.ReadbackCorrelator(
                        "m-ce1", 2, max_readback_delay_ticks=20, max_seen_readback_ids=max_seen
                    )
                    ord_a = _reg(corr, 0, "cmd-a", "move")
                    ord_b = _reg(corr, 1, "cmd-b", "attack")
                    ord_l1 = _reg(corr, 2, "cmd-l1", "move")
                    ord_l2 = _reg(corr, 3, "cmd-l2", "move")
                    ord_l3 = _reg(corr, 4, "cmd-l3", "move")
                    ord_c = _reg(corr, 5, "cmd-c", "attack")
                    ord_d = _reg(corr, 6, "cmd-d", "move")
                    ord_ok = _reg(corr, 7, "cmd-legal-ok", "move")

                    # Step 1: A legally confirmed by "shared"
                    ra, rca = corr.ingest_evidence((ha.ReadbackEvidence(
                        "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 1,
                        unit_id=10, unit_generation=1, command_id="cmd-a",
                        lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-cmd-a",
                        observed_order=ord_a,
                    ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(ra[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                    self.assertEqual([rc.status for rc in rca], [ReceiptStatus.ACCEPTED])

                    # Step 2: B legally confirmed by "other"
                    rb, rcb = corr.ingest_evidence((ha.ReadbackEvidence(
                        "other", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 2,
                        unit_id=11, unit_generation=1, command_id="cmd-b",
                        lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-cmd-b",
                        observed_order=ord_b,
                    ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(rb[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                    self.assertEqual([rc.status for rc in rcb], [ReceiptStatus.ACCEPTED])
                    corr = _double_roundtrip(corr)

                    # Step 3: B reuses "shared" -> BOTH A and B confirmations are revoked AND "other" is permanently revoked!
                    r_conf, rc_conf = corr.ingest_evidence((ha.ReadbackEvidence(
                        "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 3,
                        unit_id=11, unit_generation=1,
                        command_id=None if match_b_by_lease_only else "cmd-b",
                        lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-cmd-b",
                        observed_order=ord_b,
                    ),), obs_tick=3, unit_tracks=utr, group_tracks=gtr)
                    self.assertTrue(all(r.status == ha.CorrelationStatus.UNKNOWN for r in r_conf))
                    self.assertEqual({rc.lease_id: rc.status for rc in rc_conf}, {
                        1: ReceiptStatus.REVOKED,
                        2: ReceiptStatus.REVOKED,
                    })
                    cmd_a = corr.get_command("cmd-a")
                    cmd_b = corr.get_command("cmd-b")
                    assert cmd_a is not None and cmd_b is not None
                    self.assertEqual(cmd_a.status, ha.CorrelationStatus.UNKNOWN)
                    self.assertIsNone(cmd_a.proven_readback_id)
                    self.assertEqual(cmd_a.revoked_proven_readback_ids, ("shared",))
                    self.assertEqual(cmd_a.revoked_readback_ids, ("shared",))
                    self.assertEqual(cmd_b.status, ha.CorrelationStatus.UNKNOWN)
                    self.assertIsNone(cmd_b.proven_readback_id)
                    self.assertEqual(cmd_b.revoked_proven_readback_ids, ("other",))
                    self.assertEqual(cmd_b.revoked_readback_ids, ("other", "shared"))
                    self.assertEqual(corr.revoked_readback_ids, frozenset({"shared", "other"}))
                    self.assertEqual(corr.revoked_readback_links, {
                        "other": {
                            "command_ids": ["cmd-b"],
                            "proven_command_id": "cmd-b",
                            "reasons": ["conflicting_duplicate_readback_id"],
                        },
                        "shared": {
                            "command_ids": ["cmd-a", "cmd-b"],
                            "proven_command_id": "cmd-a",
                            "reasons": ["conflicting_duplicate_readback_id"],
                        },
                    })
                    corr = _double_roundtrip(corr)

                    # Step 4: Bounded cache evicts BOTH "other" and "shared" via legal confirmations
                    for t, rid, cid, uid, lid, sp in (
                        (4, "rb-l1", "cmd-l1", 12, 3, ord_l1),
                        (5, "rb-l2", "cmd-l2", 13, 4, ord_l2),
                        (6, "rb-l3", "cmd-l3", 14, 5, ord_l3),
                    ):
                        rl, rcl = corr.ingest_evidence((ha.ReadbackEvidence(
                            rid, ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, t,
                            unit_id=uid, unit_generation=1, command_id=cid,
                            lease_id=lid, lease_grant_seq=lid, command_seq=1, action_id=f"act-{cid}",
                            observed_order=sp,
                        ),), obs_tick=t, unit_tracks=utr, group_tracks=gtr)
                        self.assertEqual(rl[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                        self.assertEqual([rc.status for rc in rcl], [ReceiptStatus.ACCEPTED])

                    snap_evicted = corr.to_dict()
                    self.assertNotIn("other", snap_evicted["seen_readback_ids"])
                    self.assertNotIn("shared", snap_evicted["seen_readback_ids"])
                    self.assertIn("other", snap_evicted["revoked_readback_ids"])
                    self.assertIn("shared", snap_evicted["revoked_readback_ids"])

                    # Exact save/restore as-is, then consecutive restore
                    corr = _double_roundtrip(corr)

                    # Step 5: Brand-new pending Command C reuses evicted "other" -> MUST REJECT!
                    rc_c_recs, rc_c_rcpts = corr.ingest_evidence((ha.ReadbackEvidence(
                        "other", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 7,
                        unit_id=15, unit_generation=1, command_id="cmd-c",
                        lease_id=6, lease_grant_seq=6, command_seq=1, action_id="act-cmd-c",
                        observed_order=ord_c,
                    ),), obs_tick=7, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(len(rc_c_recs), 1)
                    self.assertEqual(rc_c_recs[0].status, ha.CorrelationStatus.UNKNOWN)
                    self.assertEqual(rc_c_recs[0].reason, "conflicting_duplicate_readback_id")
                    cmd_c = corr.get_command("cmd-c")
                    assert cmd_c is not None
                    self.assertEqual(cmd_c.status, ha.CorrelationStatus.UNKNOWN)
                    self.assertIsNone(cmd_c.proven_tick)
                    self.assertIsNone(cmd_c.proven_readback_id)
                    self.assertEqual(cmd_c.revoked_readback_ids, ("other",))
                    self.assertEqual(cmd_c.revoked_proven_readback_ids, ())
                    self.assertTrue(all(rc.status != ReceiptStatus.ACCEPTED for rc in rc_c_rcpts))
                    self.assertEqual([(rc.lease_id, rc.status) for rc in rc_c_rcpts], [(6, ReceiptStatus.UNKNOWN)])

                    # Lease-key-only D using "other" and explicit release using "other" also rejected
                    rd_recs, rd_rcpts = corr.ingest_evidence((ha.ReadbackEvidence(
                        "other", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 8,
                        unit_id=16, unit_generation=1, command_id=None,
                        lease_id=7, lease_grant_seq=7, command_seq=1, action_id="act-cmd-d",
                        observed_order=ord_d,
                    ),), obs_tick=8, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(rd_recs[0].status, ha.CorrelationStatus.UNKNOWN)
                    self.assertTrue(all(rc.status != ReceiptStatus.ACCEPTED for rc in rd_rcpts))

                    r_rel_bad, rc_rel_bad = corr.ingest_evidence((ha.ReadbackEvidence(
                        "other", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 8,
                        lease_id=3, lease_grant_seq=3, explicit_release_reason="base_released",
                    ),), obs_tick=8, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(r_rel_bad[0].status, ha.CorrelationStatus.UNKNOWN)
                    self.assertEqual(rc_rel_bad, ())

                    # Positive: unrelated fresh legal readback + exact duplicate replay + fresh explicit release succeed!
                    r_ok, rc_ok = corr.ingest_evidence((ha.ReadbackEvidence(
                        "rb-legal-ok", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 9,
                        unit_id=17, unit_generation=1, command_id="cmd-legal-ok",
                        lease_id=8, lease_grant_seq=8, command_seq=1, action_id="act-cmd-legal-ok",
                        observed_order=ord_ok,
                    ),), obs_tick=9, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(r_ok[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                    self.assertEqual([rc.status for rc in rc_ok], [ReceiptStatus.ACCEPTED])

                    # Exact idempotent duplicate delivery of non-revoked "rb-legal-ok" (still in cache) is ignored without revoking
                    r_dup, rc_dup = corr.ingest_evidence((ha.ReadbackEvidence(
                        "rb-legal-ok", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 9,
                        unit_id=17, unit_generation=1, command_id="cmd-legal-ok",
                        lease_id=8, lease_grant_seq=8, command_seq=1, action_id="act-cmd-legal-ok",
                        observed_order=ord_ok,
                    ),), obs_tick=10, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(r_dup[0].reason, "duplicate_readback_id_ignored")
                    self.assertEqual(rc_dup, ())
                    self.assertEqual(corr.get_command("cmd-legal-ok").status, ha.CorrelationStatus.PROVEN_EFFECTIVE)

                    r_rel_ok, rc_rel_ok = corr.ingest_evidence((ha.ReadbackEvidence(
                        "rb-release-fresh", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 10,
                        lease_id=8, lease_grant_seq=8, explicit_release_reason="base_released",
                    ),), obs_tick=10, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(r_rel_ok[0].status, ha.CorrelationStatus.PROVEN_RELEASED)
                    self.assertEqual([rc.status for rc in rc_rel_ok], [ReceiptStatus.RELEASED])
                    corr = _double_roundtrip(corr)

                    # Positive: new match clears old revocations so "shared" and "other" work cleanly in the new match!
                    corr.reset_for_new_match("m-ce1-new", 2)
                    self.assertEqual(corr.revoked_readback_ids, frozenset())
                    self.assertEqual(corr.revoked_readback_links, {})
                    ord_new_s = _reg(corr, 0, "new-a", "move")
                    ord_new_o = _reg(corr, 1, "new-b", "attack")
                    rn, rcn = corr.ingest_evidence((
                        ha.ReadbackEvidence(
                            "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1-new", 2, 2, 1,
                            unit_id=10, unit_generation=1, command_id="new-a",
                            lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-new-a",
                            observed_order=ord_new_s,
                        ),
                        ha.ReadbackEvidence(
                            "other", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1-new", 2, 2, 1,
                            unit_id=11, unit_generation=1, command_id="new-b",
                            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-new-b",
                            observed_order=ord_new_o,
                        ),
                    ), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual([r.status for r in rn], [
                        ha.CorrelationStatus.PROVEN_EFFECTIVE,
                        ha.CorrelationStatus.PROVEN_EFFECTIVE,
                    ])
                    self.assertEqual([rc.status for rc in rcn], [ReceiptStatus.ACCEPTED, ReceiptStatus.ACCEPTED])
                    _double_roundtrip(corr)

        # Same-batch order independence: 3-way transitive revocation chain in forward & reverse order
        for reverse_order in (False, True):
            with self.subTest(same_batch_chain_reverse=reverse_order):
                c_chain = ha.ReadbackCorrelator("m-ce1", 2, max_readback_delay_ticks=20, max_seen_readback_ids=2)
                oa = _reg(c_chain, 0, "ca", "move")
                ob = _reg(c_chain, 1, "cb", "attack")
                oc = _reg(c_chain, 2, "cc", "move")
                c_chain.ingest_evidence((
                    ha.ReadbackEvidence(
                        "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 1,
                        unit_id=10, unit_generation=1, command_id="ca",
                        lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-ca",
                        observed_order=oa,
                    ),
                    ha.ReadbackEvidence(
                        "other", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 1,
                        unit_id=11, unit_generation=1, command_id="cb",
                        lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-cb",
                        observed_order=ob,
                    ),
                    ha.ReadbackEvidence(
                        "third", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 1,
                        unit_id=12, unit_generation=1, command_id="cc",
                        lease_id=3, lease_grant_seq=3, command_seq=1, action_id="act-cc",
                        observed_order=oc,
                    ),
                ), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
                batch = [
                    ha.ReadbackEvidence(
                        "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 2,
                        unit_id=11, unit_generation=1, command_id="cb",
                        lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-cb",
                        observed_order=ob,
                    ),
                    ha.ReadbackEvidence(
                        "other", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 2,
                        unit_id=12, unit_generation=1, command_id="cc",
                        lease_id=3, lease_grant_seq=3, command_seq=1, action_id="act-cc",
                        observed_order=oc,
                    ),
                ]
                if reverse_order:
                    batch.reverse()
                _, rc_chain = c_chain.ingest_evidence(tuple(batch), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
                self.assertEqual(c_chain.revoked_readback_ids, frozenset({"shared", "other", "third"}))
                self.assertEqual({rc.lease_id: rc.status for rc in rc_chain}, {
                    1: ReceiptStatus.REVOKED,
                    2: ReceiptStatus.REVOKED,
                    3: ReceiptStatus.REVOKED,
                })
                self.assertEqual(c_chain.get_command("ca").revoked_proven_readback_ids, ("shared",))
                self.assertEqual(c_chain.get_command("cb").revoked_proven_readback_ids, ("other",))
                self.assertEqual(c_chain.get_command("cc").revoked_proven_readback_ids, ("third",))
                _double_roundtrip(c_chain)

        # PROVEN_REJECTED command B ("other-r") reusing "shared-r" ALSO permanently revokes "other-r"
        c_rej = ha.ReadbackCorrelator("m-ce1", 2, max_readback_delay_ticks=20, max_seen_readback_ids=1)
        oa_r = _reg(c_rej, 0, "ra", "move")
        ob_r = _reg(c_rej, 1, "rb", "attack")
        ol_r = _reg(c_rej, 2, "rl", "move")
        oc_r = _reg(c_rej, 3, "rc", "move")
        c_rej.ingest_evidence((ha.ReadbackEvidence(
            "shared-r", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 1,
            unit_id=10, unit_generation=1, command_id="ra",
            lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-ra",
            observed_order=oa_r,
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        r_brej, rc_brej = c_rej.ingest_evidence((ha.ReadbackEvidence(
            "other-r", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 2,
            unit_id=11, unit_generation=1, command_id="rb",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-rb",
            explicit_rejection_reason="engine_rejected",
        ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_brej[0].status, ha.CorrelationStatus.PROVEN_REJECTED)
        self.assertEqual([rc.status for rc in rc_brej], [ReceiptStatus.REJECTED])
        c_rej.ingest_evidence((ha.ReadbackEvidence(
            "shared-r", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 3,
            unit_id=11, unit_generation=1, command_id="rb",
            lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-rb",
            observed_order=ob_r,
        ),), obs_tick=3, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(c_rej.revoked_readback_ids, frozenset({"shared-r", "other-r"}))
        self.assertEqual(c_rej.get_command("rb").revoked_proven_readback_ids, ("other-r",))
        c_rej.ingest_evidence((ha.ReadbackEvidence(
            "rb-evict-r", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 4,
            unit_id=12, unit_generation=1, command_id="rl",
            lease_id=3, lease_grant_seq=3, command_seq=1, action_id="act-rl",
            observed_order=ol_r,
        ),), obs_tick=4, unit_tracks=utr, group_tracks=gtr)
        c_rej = _double_roundtrip(c_rej)
        r_cr, rc_cr = c_rej.ingest_evidence((ha.ReadbackEvidence(
            "other-r", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce1", 1, 2, 5,
            unit_id=13, unit_generation=1, command_id="rc",
            lease_id=4, lease_grant_seq=4, command_seq=1, action_id="act-rc",
            observed_order=oc_r,
        ),), obs_tick=5, unit_tracks=utr, group_tracks=gtr)
        self.assertEqual(r_cr[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertTrue(all(rc.status != ReceiptStatus.ACCEPTED for rc in rc_cr))

    def test_counterexample2_partial_revoked_snapshot_tamper_and_legacy_rejection(self):
        """Counterexample 2 (#154): Two independent conflicts evicted from cache, partial deletion rejected.

        Deleting ANY single revoked_readback_ids entry while keeping all other commands & the
        other revocation record (including re-sealing the outer SHA-256) MUST fail restore;
        legacy snapshots lacking per-item revocation associations MUST also be explicitly rejected.
        """
        tracker = ha.IdentityTracker("m-ce2", 2)
        tracker.update(ha.HostRawSnapshot(
            "m-ce2", 2, 0,
            own_units=tuple(_u(10 + i) for i in range(12)),
        ))
        utr = tracker.all_unit_tracks()
        gtr = tracker.all_group_tracks()

        def _reg(corr_obj: ha.ReadbackCorrelator, idx: int, cid: str, verb: str = "move") -> UnitOrderSpec:
            uid = 10 + idx
            spec = (
                UnitOrderSpec(uid, "move", point=(12.0 + idx, 10.0))
                if verb == "move"
                else UnitOrderSpec(uid, "attack", target_id=90 + idx)
            )
            corr_obj.register_command(ha.TrackedCommand(
                cid, "base_controller", True, "m-ce2", 1, 2, 0, 30, uid, 1,
                LeaseKind.SQUAD, spec,
                lease_id=idx + 1, lease_grant_seq=idx + 1, command_seq=1, action_id=f"act-{cid}",
            ))
            return spec

        for max_seen in (2, 1):
            with self.subTest(correlator_max_seen=max_seen):
                corr = ha.ReadbackCorrelator(
                    "m-ce2", 2, max_readback_delay_ticks=20, max_seen_readback_ids=max_seen
                )
                oa1 = _reg(corr, 0, "a1", "move")
                ob1 = _reg(corr, 1, "b1", "attack")
                oa2 = _reg(corr, 2, "a2", "move")
                ob2 = _reg(corr, 3, "b2", "attack")
                ol1 = _reg(corr, 4, "l1", "move")
                ol2 = _reg(corr, 5, "l2", "move")
                ol3 = _reg(corr, 6, "l3", "move")

                # Independent Conflict 1: a1 confirmed by "rb-c1", then b1 reuses "rb-c1"
                corr.ingest_evidence((ha.ReadbackEvidence(
                    "rb-c1", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce2", 1, 2, 1,
                    unit_id=10, unit_generation=1, command_id="a1",
                    lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-a1",
                    observed_order=oa1,
                ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
                corr.ingest_evidence((ha.ReadbackEvidence(
                    "rb-c1", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce2", 1, 2, 2,
                    unit_id=11, unit_generation=1, command_id="b1",
                    lease_id=2, lease_grant_seq=2, command_seq=1, action_id="act-b1",
                    observed_order=ob1,
                ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)

                # Independent Conflict 2: a2 confirmed by "rb-c2", then b2 reuses "rb-c2"
                corr.ingest_evidence((ha.ReadbackEvidence(
                    "rb-c2", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce2", 1, 2, 3,
                    unit_id=12, unit_generation=1, command_id="a2",
                    lease_id=3, lease_grant_seq=3, command_seq=1, action_id="act-a2",
                    observed_order=oa2,
                ),), obs_tick=3, unit_tracks=utr, group_tracks=gtr)
                corr.ingest_evidence((ha.ReadbackEvidence(
                    "rb-c2", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce2", 1, 2, 4,
                    unit_id=13, unit_generation=1, command_id="b2",
                    lease_id=4, lease_grant_seq=4, command_seq=1, action_id="act-b2",
                    observed_order=ob2,
                ),), obs_tick=4, unit_tracks=utr, group_tracks=gtr)

                # Evict BOTH "rb-c1" and "rb-c2" from bounded cache using legal readbacks
                for t, rid, cid, uid, lid, sp in (
                    (5, "rb-l1", "l1", 14, 5, ol1),
                    (6, "rb-l2", "l2", 15, 6, ol2),
                    (7, "rb-l3", "l3", 16, 7, ol3),
                ):
                    rl, rcl = corr.ingest_evidence((ha.ReadbackEvidence(
                        rid, ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce2", 1, 2, t,
                        unit_id=uid, unit_generation=1, command_id=cid,
                        lease_id=lid, lease_grant_seq=lid, command_seq=1, action_id=f"act-{cid}",
                        observed_order=sp,
                    ),), obs_tick=t, unit_tracks=utr, group_tracks=gtr)
                    self.assertEqual(rl[0].status, ha.CorrelationStatus.PROVEN_EFFECTIVE)
                    self.assertEqual([rc.status for rc in rcl], [ReceiptStatus.ACCEPTED])

                snap = corr.to_dict()
                self.assertNotIn("rb-c1", snap["seen_readback_ids"])
                self.assertNotIn("rb-c2", snap["seen_readback_ids"])
                self.assertEqual(set(snap["revoked_readback_ids"]), {"rb-c1", "rb-c2"})
                self.assertEqual(ha.ReadbackCorrelator.from_dict(snap).to_dict(), snap)

                # Tamper 1 (exact counterexample): delete ONLY "rb-c1" from revoked_readback_ids
                t1 = json.loads(json.dumps(snap))
                t1["revoked_readback_ids"] = ["rb-c2"]
                with self.assertRaises(ValueError):
                    ha.ReadbackCorrelator.from_dict(t1)

                # Tamper 2: delete "rb-c1" from BOTH revoked_readback_ids AND revoked_readback_links, keep commands
                t2 = json.loads(json.dumps(snap))
                t2["revoked_readback_ids"] = ["rb-c2"]
                del t2["revoked_readback_links"]["rb-c1"]
                with self.assertRaises(ValueError):
                    ha.ReadbackCorrelator.from_dict(t2)

                # Tamper 3: ALSO erase a1/b1 revoked_readback_ids while keeping conflict status_reason
                t3 = json.loads(json.dumps(t2))
                for c in t3["commands"]:
                    if c["command_id"] in ("a1", "b1"):
                        c["revoked_readback_ids"] = []
                        c["revoked_proven_readback_ids"] = []
                with self.assertRaises(ValueError):
                    ha.ReadbackCorrelator.from_dict(t3)

                # Tamper 4: try redirecting a1/b1 to "rb-c2" (collides with a2's proven_command_id)
                t4 = json.loads(json.dumps(t2))
                for c in t4["commands"]:
                    if c["command_id"] == "a1":
                        c["revoked_readback_ids"] = ["rb-c2"]
                        c["revoked_proven_readback_ids"] = ["rb-c2"]
                    elif c["command_id"] == "b1":
                        c["revoked_readback_ids"] = ["rb-c2"]
                t4["revoked_readback_links"]["rb-c2"]["command_ids"] = ["a1", "a2", "b1", "b2"]
                with self.assertRaises(ValueError):
                    ha.ReadbackCorrelator.from_dict(t4)

                # Tamper 5: Legacy PR #153 snapshot missing revoked_readback_links & command revocation fields
                legacy_full = json.loads(json.dumps(snap))
                del legacy_full["revoked_readback_links"]
                for c in legacy_full["commands"]:
                    del c["revoked_readback_ids"]
                    del c["revoked_proven_readback_ids"]
                with self.assertRaises(ValueError):
                    ha.ReadbackCorrelator.from_dict(legacy_full)

                # Tamper 6: Legacy PR #153 snapshot even with ZERO conflicts MUST still be rejected
                empty_legacy = ha.ReadbackCorrelator("m-ce2", 2, max_seen_readback_ids=max_seen).to_dict()
                del empty_legacy["revoked_readback_links"]
                with self.assertRaises(ValueError):
                    ha.ReadbackCorrelator.from_dict(empty_legacy)

        # Also verify distinct-readback revocation (duplicate_or_conflicting_readback) partial strip rejection
        corr_mix = ha.ReadbackCorrelator("m-ce2", 2, max_readback_delay_ticks=20, max_seen_readback_ids=2)
        om0 = _reg(corr_mix, 0, "m0", "move")
        om1 = _reg(corr_mix, 1, "m1", "move")
        om2 = _reg(corr_mix, 2, "m2", "move")
        om3 = _reg(corr_mix, 3, "m3", "move")
        corr_mix.ingest_evidence((ha.ReadbackEvidence(
            "rb-orig-m", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce2", 1, 2, 1,
            unit_id=10, unit_generation=1, command_id="m0",
            lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-m0",
            observed_order=om0,
        ),), obs_tick=1, unit_tracks=utr, group_tracks=gtr)
        corr_mix.ingest_evidence((ha.ReadbackEvidence(
            "rb-second-m", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce2", 1, 2, 2,
            unit_id=10, unit_generation=1, command_id="m0",
            lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-m0",
            observed_order=UnitOrderSpec(10, "guard"),
        ),), obs_tick=2, unit_tracks=utr, group_tracks=gtr)
        for t, rid, cid, uid, lid, sp in (
            (3, "rb-m1", "m1", 11, 2, om1),
            (4, "rb-m2", "m2", 12, 3, om2),
            (5, "rb-m3", "m3", 13, 4, om3),
        ):
            corr_mix.ingest_evidence((ha.ReadbackEvidence(
                rid, ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-ce2", 1, 2, t,
                unit_id=uid, unit_generation=1, command_id=cid,
                lease_id=lid, lease_grant_seq=lid, command_seq=1, action_id=f"act-{cid}",
                observed_order=sp,
            ),), obs_tick=t, unit_tracks=utr, group_tracks=gtr)
        snap_mix = corr_mix.to_dict()
        self.assertNotIn("rb-orig-m", snap_mix["seen_readback_ids"])
        self.assertNotIn("rb-second-m", snap_mix["seen_readback_ids"])
        self.assertEqual(set(snap_mix["revoked_readback_ids"]), {"rb-orig-m", "rb-second-m"})
        for drop_rid in ("rb-orig-m", "rb-second-m"):
            tm = json.loads(json.dumps(snap_mix))
            tm["revoked_readback_ids"].remove(drop_rid)
            with self.assertRaises(ValueError):
                ha.ReadbackCorrelator.from_dict(tm)
            del tm["revoked_readback_links"][drop_rid]
            with self.assertRaises(ValueError):
                ha.ReadbackCorrelator.from_dict(tm)

        # Full ShadowBypassSession snapshot tamper tests (with outer SHA-256 re-sealed!)
        for max_seen in (2, 1):
            with self.subTest(session_max_seen=max_seen):
                sess = ha.ShadowBypassSession("m-sess-ce2", 2, max_seen_readback_ids=max_seen)
                r0 = sess.observe_step(
                    ha.HostRawSnapshot("m-sess-ce2", 2, 0, own_units=(_u(10), _u(11), _u(12))),
                    auto_correlate_frame=False,
                )
                bo1 = sess.record_base_order(UnitOrderSpec(10, "move", point=(12.0, 10.0)), r0.frame)
                bo2 = sess.record_base_order(UnitOrderSpec(11, "attack", target_id=99), r0.frame)

                # Conflict 1 on bo1 ("rb-s1")
                sess.observe_step(
                    ha.HostRawSnapshot("m-sess-ce2", 2, 1, own_units=(_u(10), _u(11), _u(12))),
                    extra_readbacks=(
                        ha.ReadbackEvidence(
                            "rb-s1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-ce2", 1, 2, 1,
                            unit_id=10, unit_generation=1, command_id=bo1.command_id,
                            observed_order=UnitOrderSpec(10, "move", point=(12.0, 10.0)),
                        ),
                        ha.ReadbackEvidence(
                            "rb-s1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-ce2", 1, 2, 1,
                            unit_id=10, unit_generation=1, command_id=bo1.command_id,
                            observed_order=UnitOrderSpec(10, "idle"),
                        ),
                    ),
                    auto_correlate_frame=False,
                )
                # Conflict 2 on bo2 ("rb-s2")
                sess.observe_step(
                    ha.HostRawSnapshot("m-sess-ce2", 2, 2, own_units=(_u(10), _u(11), _u(12))),
                    extra_readbacks=(
                        ha.ReadbackEvidence(
                            "rb-s2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-ce2", 1, 2, 2,
                            unit_id=11, unit_generation=1, command_id=bo2.command_id,
                            observed_order=UnitOrderSpec(11, "attack", target_id=99),
                        ),
                        ha.ReadbackEvidence(
                            "rb-s2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-ce2", 1, 2, 2,
                            unit_id=11, unit_generation=1, command_id=bo2.command_id,
                            observed_order=UnitOrderSpec(11, "idle"),
                        ),
                    ),
                    auto_correlate_frame=False,
                )
                # Evict both "rb-s1" and "rb-s2" from bounded seen cache
                sess.observe_step(
                    ha.HostRawSnapshot("m-sess-ce2", 2, 3, own_units=(_u(10), _u(11), _u(12))),
                    extra_readbacks=(
                        ha.ReadbackEvidence(
                            "rb-ev-1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-ce2", 1, 2, 3,
                            unit_id=12, unit_generation=1, observed_order=UnitOrderSpec(12, "idle"),
                        ),
                        ha.ReadbackEvidence(
                            "rb-ev-2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-ce2", 1, 2, 3,
                            unit_id=12, unit_generation=1, observed_order=UnitOrderSpec(12, "idle"),
                        ),
                    ),
                    auto_correlate_frame=False,
                )
                s_raw = sess.to_dict()
                self.assertNotIn("rb-s1", s_raw["body"]["correlator"]["seen_readback_ids"])
                self.assertNotIn("rb-s2", s_raw["body"]["correlator"]["seen_readback_ids"])
                self.assertEqual(set(s_raw["body"]["correlator"]["revoked_readback_ids"]), {"rb-s1", "rb-s2"})
                # Consecutive save/restore passes identically
                s_rest = ha.ShadowBypassSession.from_dict(s_raw)
                self.assertEqual(s_rest.to_dict(), s_raw)
                self.assertEqual(ha.ShadowBypassSession.from_json(s_rest.to_json()).to_dict(), s_raw)

                # Re-sealed tamper 1: remove ONLY "rb-s1" from revoked_readback_ids
                st1 = json.loads(json.dumps(s_raw))
                st1["body"]["correlator"]["revoked_readback_ids"] = ["rb-s2"]
                st1["sha256"] = canonical_digest(st1["body"])
                with self.assertRaises(ValueError):
                    ha.ShadowBypassSession.from_dict(st1)

                # Re-sealed tamper 2: remove "rb-s1" from revoked_readback_ids AND revoked_readback_links
                st2 = json.loads(json.dumps(st1))
                del st2["body"]["correlator"]["revoked_readback_links"]["rb-s1"]
                st2["sha256"] = canonical_digest(st2["body"])
                with self.assertRaises(ValueError):
                    ha.ShadowBypassSession.from_dict(st2)

                # Re-sealed tamper 3: ALSO strip bo1 command's revoked_readback_ids (journal & cmd status catch it!)
                st3 = json.loads(json.dumps(st2))
                for c in st3["body"]["correlator"]["commands"]:
                    if c["command_id"] == bo1.command_id:
                        c["revoked_readback_ids"] = []
                st3["sha256"] = canonical_digest(st3["body"])
                with self.assertRaises(ValueError):
                    ha.ShadowBypassSession.from_dict(st3)

                # Re-sealed tamper 4: Legacy PR #153 ShadowBypassSession format MUST be rejected even if re-sealed!
                st_leg = json.loads(json.dumps(s_raw))
                del st_leg["body"]["correlator"]["revoked_readback_links"]
                for c in st_leg["body"]["correlator"]["commands"]:
                    del c["revoked_readback_ids"]
                    del c["revoked_proven_readback_ids"]
                st_leg["sha256"] = canonical_digest(st_leg["body"])
                with self.assertRaises(ValueError):
                    ha.ShadowBypassSession.from_dict(st_leg)

                # Re-sealed commandless two-conflict tamper: delete one revoked ID from BOTH set & links -> journal catches it!
                sess_cl = ha.ShadowBypassSession("m-sess-cl", 2, max_seen_readback_ids=max_seen)
                sess_cl.observe_step(
                    ha.HostRawSnapshot("m-sess-cl", 2, 0, own_units=(_u(10),)),
                    extra_readbacks=(
                        ha.ReadbackEvidence(
                            "rb-cl1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-cl", 1, 2, 0,
                            unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "move", point=(12.0, 10.0)),
                        ),
                        ha.ReadbackEvidence(
                            "rb-cl1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-cl", 1, 2, 0,
                            unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                        ),
                        ha.ReadbackEvidence(
                            "rb-cl2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-cl", 1, 2, 0,
                            unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "move", point=(13.0, 10.0)),
                        ),
                        ha.ReadbackEvidence(
                            "rb-cl2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-cl", 1, 2, 0,
                            unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                        ),
                    ),
                    auto_correlate_frame=False,
                )
                sess_cl.observe_step(
                    ha.HostRawSnapshot("m-sess-cl", 2, 1, own_units=(_u(10),)),
                    extra_readbacks=(
                        ha.ReadbackEvidence(
                            "rb-cl-ev1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-cl", 1, 2, 1,
                            unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                        ),
                        ha.ReadbackEvidence(
                            "rb-cl-ev2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-sess-cl", 1, 2, 1,
                            unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                        ),
                    ),
                    auto_correlate_frame=False,
                )
                cl_raw = sess_cl.to_dict()
                self.assertNotIn("rb-cl1", cl_raw["body"]["correlator"]["seen_readback_ids"])
                self.assertNotIn("rb-cl2", cl_raw["body"]["correlator"]["seen_readback_ids"])
                self.assertEqual(ha.ShadowBypassSession.from_dict(cl_raw).to_dict(), cl_raw)
                cl_t = json.loads(json.dumps(cl_raw))
                cl_t["body"]["correlator"]["revoked_readback_ids"] = ["rb-cl2"]
                del cl_t["body"]["correlator"]["revoked_readback_links"]["rb-cl1"]
                cl_t["sha256"] = canonical_digest(cl_t["body"])
                with self.assertRaises(ValueError):
                    ha.ShadowBypassSession.from_dict(cl_t)

                # New-match reset on ShadowBypassSession cleanly clears old-match revocations and roundtrips
                s_rest.reset_for_new_match("m-sess-ce2-next")
                self.assertEqual(s_rest.correlator.revoked_readback_ids, frozenset())
                self.assertEqual(s_rest.correlator.revoked_readback_links, {})
                self.assertEqual(
                    ha.ShadowBypassSession.from_dict(s_rest.to_dict()).to_dict(),
                    s_rest.to_dict(),
                )

    def _build_p2_same_command_two_conflicts_session(
        self,
        *,
        match_id: str = "m-p2-156",
        seat: int = 2,
        max_seen_readback_ids: int = 2,
        max_journal_entries: int = 2048,
    ) -> tuple[ha.ShadowBypassSession, ha.ObservedBaseOrder]:
        """Reproduce the P2 offline session: one command, two independent conflicts, then cache eviction."""
        sess = ha.ShadowBypassSession(
            match_id,
            seat,
            max_seen_readback_ids=max_seen_readback_ids,
            max_journal_entries=max_journal_entries,
        )
        r0 = sess.observe_step(
            ha.HostRawSnapshot(match_id, seat, 0, time_ms=0, own_units=(_u(10), _u(11))),
            auto_correlate_frame=False,
        )
        bo1 = sess.record_base_order(UnitOrderSpec(10, "move", point=(12.0, 10.0)), r0.frame)

        # Conflict 1 on bo1 ("rb-p2-c1") -> corr-{seat}-1, corr-{seat}-2
        sess.observe_step(
            ha.HostRawSnapshot(match_id, seat, 1, time_ms=1000, own_units=(_u(10), _u(11))),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-p2-c1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, match_id, 1, seat, 1,
                    unit_id=10, unit_generation=1, command_id=bo1.command_id,
                    observed_order=UnitOrderSpec(10, "move", point=(12.0, 10.0)),
                ),
                ha.ReadbackEvidence(
                    "rb-p2-c1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, match_id, 1, seat, 1,
                    unit_id=10, unit_generation=1, command_id=bo1.command_id,
                    observed_order=UnitOrderSpec(10, "idle"),
                ),
            ),
            auto_correlate_frame=False,
        )
        # Conflict 2 on the SAME command bo1 ("rb-p2-c2") -> corr-{seat}-3, corr-{seat}-4
        sess.observe_step(
            ha.HostRawSnapshot(match_id, seat, 2, time_ms=2000, own_units=(_u(10), _u(11))),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-p2-c2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, match_id, 1, seat, 2,
                    unit_id=10, unit_generation=1, command_id=bo1.command_id,
                    observed_order=UnitOrderSpec(10, "move", point=(12.0, 10.0)),
                ),
                ha.ReadbackEvidence(
                    "rb-p2-c2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, match_id, 1, seat, 2,
                    unit_id=10, unit_generation=1, command_id=bo1.command_id,
                    observed_order=UnitOrderSpec(10, "guard"),
                ),
            ),
            auto_correlate_frame=False,
        )
        # Evict both revoked IDs from bounded seen cache -> corr-{seat}-5, corr-{seat}-6
        sess.observe_step(
            ha.HostRawSnapshot(match_id, seat, 3, time_ms=3000, own_units=(_u(10), _u(11))),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-p2-ev1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, match_id, 1, seat, 3,
                    unit_id=11, unit_generation=1, observed_order=UnitOrderSpec(11, "idle"),
                ),
                ha.ReadbackEvidence(
                    "rb-p2-ev2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, match_id, 1, seat, 3,
                    unit_id=11, unit_generation=1, observed_order=UnitOrderSpec(11, "idle"),
                ),
            ),
            auto_correlate_frame=False,
        )
        return sess, bo1

    def test_p2_same_command_two_conflicts_head_log_deletion_and_detection_boundary(self):
        """P2 regression (#156): 6 real history correlations (corr_seq=6, max_entries=2048); deleting head 2 rejected."""
        sess, bo1 = self._build_p2_same_command_two_conflicts_session(
            max_seen_readback_ids=2, max_journal_entries=2048
        )
        raw = sess.to_dict()
        self.assertEqual(raw["body"]["correlator"]["corr_seq"], 6)
        self.assertEqual(raw["body"]["journal"]["max_entries"], 2048)
        self.assertEqual(
            [r["correlation_id"] for r in raw["body"]["journal"]["readback_correlations"]],
            ["corr-2-1", "corr-2-2", "corr-2-3", "corr-2-4", "corr-2-5", "corr-2-6"],
        )
        self.assertNotIn("rb-p2-c1", raw["body"]["correlator"]["seen_readback_ids"])
        self.assertNotIn("rb-p2-c2", raw["body"]["correlator"]["seen_readback_ids"])
        self.assertEqual(set(raw["body"]["correlator"]["revoked_readback_ids"]), {"rb-p2-c1", "rb-p2-c2"})

        # Clean consecutive restore passes identically
        r1 = ha.ShadowBypassSession.from_dict(raw)
        r2 = ha.ShadowBypassSession.from_json(r1.to_json())
        self.assertEqual(r2.to_dict(), raw)

        def _reseal(mutator):
            d = json.loads(json.dumps(raw))
            mutator(d["body"])
            d["sha256"] = canonical_digest(d["body"])
            return d

        def _strip_c1_revocation(body: dict) -> None:
            body["correlator"]["revoked_readback_ids"] = ["rb-p2-c2"]
            del body["correlator"]["revoked_readback_links"]["rb-p2-c1"]
            for c in body["correlator"]["commands"]:
                if c["command_id"] == bo1.command_id:
                    c["revoked_readback_ids"] = ["rb-p2-c2"]

        # Step 1 (PR #155): delete rb-p2-c1 from revoked set/links/command, keep 6 original logs -> REJECTED
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(_strip_c1_revocation))

        # Step 2 (EXACT P2 counterexample!): ALSO delete the 2 original logs for rb-p2-c1 (corr-2-1, corr-2-2),
        # keeping corr_seq=6, remaining normal logs 3..6, and all other state, re-seal -> MUST REJECT!
        def _p2_delete_head_two_logs(body: dict) -> None:
            _strip_c1_revocation(body)
            body["journal"]["readback_correlations"] = body["journal"]["readback_correlations"][2:]

        p2_tamper = _reseal(_p2_delete_head_two_logs)
        self.assertEqual(p2_tamper["body"]["correlator"]["corr_seq"], 6)
        self.assertEqual(
            [r["correlation_id"] for r in p2_tamper["body"]["journal"]["readback_correlations"]],
            ["corr-2-3", "corr-2-4", "corr-2-5", "corr-2-6"],
        )
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(p2_tamper)

        # Step 3: Even if corr_seq is lowered to 4 while keeping 3..6 (missing 1..2 in non-full window) -> REJECTED!
        def _p2_lower_seq_keep_3_to_6(body: dict) -> None:
            _p2_delete_head_two_logs(body)
            body["correlator"]["corr_seq"] = 4

        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(_p2_lower_seq_keep_3_to_6))

        # Step 4 (Explicitly bounded detection scope — NOT claiming arbitrary full-state anti-tampering):
        # A completely rewritten consistent state (rb-p2-c1 erased everywhere, logs 3..6 renumbered 1..4,
        # corr_seq rewritten to 4, outer digest re-sealed) is observationally identical to a real session
        # where only conflict 2 + evictions ever happened, so it restores as a 4-record session while
        # still preserving rb-p2-c2 revocation.
        def _fully_rewritten_consistent_state(body: dict) -> None:
            _p2_delete_head_two_logs(body)
            body["correlator"]["corr_seq"] = 4
            for idx, row in enumerate(body["journal"]["readback_correlations"], start=1):
                row["correlation_id"] = f"corr-2-{idx}"

        rewritten = ha.ShadowBypassSession.from_dict(_reseal(_fully_rewritten_consistent_state))
        self.assertEqual(rewritten.correlator.corr_seq, 4)
        self.assertEqual(rewritten.correlator.revoked_readback_ids, frozenset({"rb-p2-c2"}))

    def test_journal_correlation_window_missing_duplicate_out_of_order_count_and_illegal_ids(self):
        """Reject missing head/middle/tail, duplicate, out-of-order, count mismatch, migration expansion, and illegal IDs."""
        sess_full, _ = self._build_p2_same_command_two_conflicts_session(
            max_seen_readback_ids=2, max_journal_entries=2048
        )
        raw_full = sess_full.to_dict()

        sess_evict, _ = self._build_p2_same_command_two_conflicts_session(
            max_seen_readback_ids=2, max_journal_entries=4
        )
        raw_evict = sess_evict.to_dict()
        self.assertEqual(
            [r["correlation_id"] for r in raw_evict["body"]["journal"]["readback_correlations"]],
            ["corr-2-3", "corr-2-4", "corr-2-5", "corr-2-6"],
        )

        sess_exact, _ = self._build_p2_same_command_two_conflicts_session(
            max_seen_readback_ids=2, max_journal_entries=6
        )
        raw_exact = sess_exact.to_dict()
        self.assertEqual(len(raw_exact["body"]["journal"]["readback_correlations"]), 6)

        def _reseal(base_raw: dict, mutator):
            d = json.loads(json.dumps(base_raw))
            mutator(d["body"])
            d["sha256"] = canonical_digest(d["body"])
            return d

        def _make_fake_rb_row(base_row: dict, cid: str, *, tick: int | None = None,
                              rid: str | None = "rb-fake", reason: str = "clock_rollback",
                              origin: str | None = None, status: str = "unknown") -> dict:
            r = json.loads(json.dumps(base_row))
            r["correlation_id"] = cid
            if tick is not None:
                r["tick"] = tick
            r["readback_id"] = rid
            r["reason"] = reason
            r["command_origin"] = origin
            r["status"] = status
            r["emitted_host_receipt"] = False
            r["host_receipt_status"] = None
            r["readback_latency_ticks"] = None
            return r

        non_full_rejects = (
            # Head / middle / tail omissions
            ("non_full_delete_head", lambda b: b["journal"]["readback_correlations"].pop(0)),
            ("non_full_delete_middle", lambda b: b["journal"]["readback_correlations"].pop(2)),
            ("non_full_delete_tail", lambda b: b["journal"]["readback_correlations"].pop(-1)),
            ("non_full_empty_with_seq6", lambda b: b["journal"]["readback_correlations"].clear()),
            # Tail deletion + lowered corr_seq caught via seen_readback_ids in complete window!
            ("non_full_tail_drop_with_lowered_seq_caught_by_seen", lambda b: (
                b["journal"].__setitem__("readback_correlations", b["journal"]["readback_correlations"][:4]),
                b["correlator"].__setitem__("corr_seq", 4),
            )),
            # Duplicate normal sequence numbers
            ("non_full_duplicate_seq_replace", lambda b: b["journal"]["readback_correlations"][2].__setitem__("correlation_id", "corr-2-2")),
            ("non_full_duplicate_seq_insert", lambda b: (
                b["journal"]["readback_correlations"].insert(2, json.loads(json.dumps(b["journal"]["readback_correlations"][1]))),
                b["correlator"].__setitem__("corr_seq", 7),
            )),
            # Out-of-order normal sequence numbers
            ("non_full_out_of_order", lambda b: b["journal"].__setitem__(
                "readback_correlations",
                [
                    b["journal"]["readback_correlations"][0],
                    b["journal"]["readback_correlations"][2],
                    b["journal"]["readback_correlations"][1],
                    b["journal"]["readback_correlations"][3],
                    b["journal"]["readback_correlations"][4],
                    b["journal"]["readback_correlations"][5],
                ],
            )),
            # Count mismatches & extreme corr_seq values
            ("non_full_corr_seq_too_high", lambda b: b["correlator"].__setitem__("corr_seq", 7)),
            ("non_full_corr_seq_too_low", lambda b: b["correlator"].__setitem__("corr_seq", 5)),
            ("non_full_corr_seq_huge_empty", lambda b: (
                b["journal"]["readback_correlations"].clear(),
                b["correlator"].__setitem__("corr_seq", 10**18),
            )),
            ("non_full_corr_seq_bool", lambda b: b["correlator"].__setitem__("corr_seq", True)),
            # Illegal / ambiguous correlation IDs
            ("illegal_seq_zero", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-0")),
            ("illegal_seq_leading_zero", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-01")),
            ("illegal_seq_negative", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2--1")),
            ("illegal_seq_plus", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-+1")),
            ("illegal_seq_trailing_space", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-1 ")),
            ("illegal_seq_leading_space", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", " corr-2-1")),
            ("illegal_seq_alpha", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-abc")),
            ("illegal_seq_unicode_digit", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-\u0661")),
            ("illegal_seq_extra_suffix", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-1-extra")),
            ("illegal_wrong_seat", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-7-1")),
            ("illegal_arbitrary_id", lambda b: b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "custom-1")),
            ("ambiguous_normal_id_with_clock_rollback_reason", lambda b: (
                b["journal"]["readback_correlations"][5].__setitem__("reason", "clock_rollback"),
                b["journal"]["readback_correlations"][5].__setitem__("command_origin", None),
            )),
            # Spoofed / malformed rollback special IDs
            ("spoofed_rollback_without_rollback_obs", lambda b: b["journal"]["readback_correlations"].append(
                _make_fake_rb_row(b["journal"]["readback_correlations"][5], "corr-rb-2-1-rb-fake", tick=1, rid="rb-fake")
            )),
            ("spoofed_rollback_wrong_seat_id", lambda b: b["journal"]["readback_correlations"].append(
                _make_fake_rb_row(b["journal"]["readback_correlations"][5], "corr-rb-7-1-rb-fake", tick=1, rid="rb-fake")
            )),
            ("spoofed_rollback_wrong_tick_in_id", lambda b: b["journal"]["readback_correlations"].append(
                _make_fake_rb_row(b["journal"]["readback_correlations"][5], "corr-rb-2-99-rb-fake", tick=1, rid="rb-fake")
            )),
            ("spoofed_rollback_wrong_rid_in_id", lambda b: b["journal"]["readback_correlations"].append(
                _make_fake_rb_row(b["journal"]["readback_correlations"][5], "corr-rb-2-1-rb-other", tick=1, rid="rb-fake")
            )),
            ("spoofed_rollback_none_rid", lambda b: b["journal"]["readback_correlations"].append(
                _make_fake_rb_row(b["journal"]["readback_correlations"][5], "corr-rb-2-1-None", tick=1, rid=None)
            )),
            ("spoofed_rollback_conflict_reason", lambda b: b["journal"]["readback_correlations"].append(
                _make_fake_rb_row(
                    b["journal"]["readback_correlations"][0],
                    "corr-rb-2-1-rb-p2-c1",
                    tick=1,
                    rid="rb-p2-c1",
                    reason="conflicting_duplicate_readback_id",
                )
            )),
            ("spoofed_rollback_with_origin", lambda b: b["journal"]["readback_correlations"].append(
                _make_fake_rb_row(
                    b["journal"]["readback_correlations"][5],
                    "corr-rb-2-1-rb-fake",
                    tick=1,
                    rid="rb-fake",
                    origin="base_controller",
                )
            )),
            # base_actual_orders sequence tamper
            ("base_order_head_deleted", lambda b: b["journal"]["base_actual_orders"].clear()),
            ("base_order_bad_id", lambda b: b["journal"]["base_actual_orders"][0].__setitem__("base_order_id", "border-2-01")),
            ("base_order_seq_mismatch", lambda b: b.__setitem__("base_order_seq", 2)),
        )
        for name, mut in non_full_rejects:
            with self.subTest(case=name):
                with self.assertRaises(ValueError, msg=f"case {name} should be rejected"):
                    ha.ShadowBypassSession.from_dict(_reseal(raw_full, mut))

        # Bounded / evicted full-window negative cases (max_entries=4, corr_seq=6, valid suffix [3, 4, 5, 6])
        evicted_rejects = (
            ("evicted_middle_gap_2_3_5_6", lambda b: (
                b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-2"),
                b["journal"]["readback_correlations"][1].__setitem__("correlation_id", "corr-2-3"),
                b["journal"]["readback_correlations"][2].__setitem__("correlation_id", "corr-2-5"),
                b["journal"]["readback_correlations"][3].__setitem__("correlation_id", "corr-2-6"),
            )),
            ("evicted_tail_missing_2_3_4_5", lambda b: (
                b["journal"]["readback_correlations"][0].__setitem__("correlation_id", "corr-2-2"),
                b["journal"]["readback_correlations"][1].__setitem__("correlation_id", "corr-2-3"),
                b["journal"]["readback_correlations"][2].__setitem__("correlation_id", "corr-2-4"),
                b["journal"]["readback_correlations"][3].__setitem__("correlation_id", "corr-2-5"),
            )),
            ("evicted_duplicate_3_4_4_6", lambda b: b["journal"]["readback_correlations"][2].__setitem__("correlation_id", "corr-2-4")),
            ("evicted_out_of_order_3_5_4_6", lambda b: b["journal"].__setitem__(
                "readback_correlations",
                [
                    b["journal"]["readback_correlations"][0],
                    b["journal"]["readback_correlations"][2],
                    b["journal"]["readback_correlations"][1],
                    b["journal"]["readback_correlations"][3],
                ],
            )),
            ("evicted_corr_seq_lowered_to_5", lambda b: b["correlator"].__setitem__("corr_seq", 5)),
            ("evicted_corr_seq_inflated_to_7", lambda b: b["correlator"].__setitem__("corr_seq", 7)),
            # Migration tamper: artificially expand max_entries from 4 to 2048 on an evicted snapshot -> REJECTED!
            ("evicted_migration_expand_max_entries", lambda b: b["journal"].__setitem__("max_entries", 2048)),
        )
        for name, mut in evicted_rejects:
            with self.subTest(case=name):
                with self.assertRaises(ValueError, msg=f"case {name} should be rejected"):
                    ha.ShadowBypassSession.from_dict(_reseal(raw_evict, mut))

        # Exact-capacity boundary (len == max_entries == 6 == corr_seq): ZERO eviction occurred, so
        # cur_match_corr_complete MUST be True and missing seen/revoked entries MUST still be rejected!
        self.assertEqual(ha.ShadowBypassSession.from_dict(raw_exact).to_dict(), raw_exact)
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                raw_exact,
                lambda b: (
                    b["journal"]["readback_correlations"].pop(-1),
                    b["correlator"].__setitem__("corr_seq", 5),
                ),
            ))

        # Empty fresh session with spoofed rollback correlation (no observations at all) -> REJECTED
        empty_raw = ha.ShadowBypassSession("m-empty-rb", 2).to_dict()
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                empty_raw,
                lambda b: b["journal"]["readback_correlations"].append({
                    "correlation_id": "corr-rb-2-0-rb-fake",
                    "match_id": "m-empty-rb",
                    "match_generation": 1,
                    "seat": 2,
                    "tick": 0,
                    "command_id": None,
                    "command_origin": None,
                    "readback_id": "rb-fake",
                    "source_kind": "offline_simulator_observation",
                    "unit_id": None,
                    "unit_generation": None,
                    "group_slot": None,
                    "group_generation": None,
                    "lease_id": None,
                    "lease_grant_seq": None,
                    "command_seq": 0,
                    "status": "unknown",
                    "reason": "clock_rollback",
                    "emitted_host_receipt": False,
                    "host_receipt_status": None,
                    "readback_latency_ticks": None,
                }),
            ))

        # shadow_candidates sequence deletion / out-of-order / bad ID -> REJECTED
        cand_sess = ha.ShadowBypassSession("m-cand-seq", 2)
        cr0 = cand_sess.observe_step(
            ha.HostRawSnapshot("m-cand-seq", 2, 0, own_units=(_u(10),)),
            auto_correlate_frame=False,
        )
        cand_sess.register_goal(Goal("g-c", "m-cand-seq", 2, "move", preferred_units=(10,)))
        cand_sess.propose_shadow_candidate(
            TaskProposalRequest("g-c", "t-c", (10,), LeaseKind.SQUAD, PlanCandidate("p-c", (UnitOrderSpec(10, "move", point=(12.0, 10.0)),))),
            cr0.frame,
        )
        cand_raw = cand_sess.to_dict()
        self.assertGreaterEqual(cand_raw["body"]["cand_seq"], 2)
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                cand_raw, lambda b: b["journal"]["shadow_candidates"].pop(0)
            ))
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(_reseal(
                cand_raw, lambda b: b["journal"]["shadow_candidates"][0].__setitem__("record_id", "scand-2-01")
            ))

        # Standalone ReadbackCorrelator corr_seq lower-bound rejection
        corr_snap = raw_full["body"]["correlator"]
        corr_too_low = json.loads(json.dumps(corr_snap))
        corr_too_low["corr_seq"] = 3  # seen={"rb-p2-ev1","rb-p2-ev2"} | revoked={"rb-p2-c1","rb-p2-c2"} => min 4
        with self.assertRaises(ValueError):
            ha.ReadbackCorrelator.from_dict(corr_too_low)

    def test_journal_retention_window_legal_complete_eviction_rollback_reset_and_extremes(self):
        """Legal complete, capacity-evicted, rollback special IDs, match reset, and extreme (0 / 1) windows all pass."""
        def _roundtrip(session: ha.ShadowBypassSession) -> ha.ShadowBypassSession:
            raw = session.to_dict()
            r1 = ha.ShadowBypassSession.from_dict(raw)
            self.assertEqual(r1.to_dict(), raw)
            r2 = ha.ShadowBypassSession.from_json(r1.to_json())
            self.assertEqual(r2.to_dict(), raw)
            return r2

        # 1. Extreme empty sessions (corr_seq=0, seat=0 and seat=2, max_entries=1 and 2048)
        for seat, cap in ((0, 1), (0, 2048), (2, 1)):
            with self.subTest(empty_seat=seat, cap=cap):
                s0 = ha.ShadowBypassSession("m-empty", seat, max_journal_entries=cap)
                self.assertEqual(s0.correlator.corr_seq, 0)
                _roundtrip(s0)

        # 2. Legal FIFO capacity eviction (max_journal_entries=4, corr_seq=6 -> retains 3..6)
        #    Evicted conflict rb-p2-c1 remains permanently revoked and rejected after restore!
        s_ev, bo1 = self._build_p2_same_command_two_conflicts_session(
            max_seen_readback_ids=2, max_journal_entries=4
        )
        self.assertEqual(s_ev.correlator.corr_seq, 6)
        self.assertEqual(
            [r["correlation_id"] for r in s_ev.journal.readback_correlations],
            ["corr-2-3", "corr-2-4", "corr-2-5", "corr-2-6"],
        )
        s_ev = _roundtrip(s_ev)
        self.assertEqual(s_ev.correlator.revoked_readback_ids, frozenset({"rb-p2-c1", "rb-p2-c2"}))
        rep_reuse = s_ev.observe_step(
            ha.HostRawSnapshot("m-p2-156", 2, 4, time_ms=4000, own_units=(_u(10), _u(11))),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-p2-c1", ha.ReadbackSourceKind.REAL_HOST_READBACK, "m-p2-156", 1, 2, 4,
                    unit_id=10, unit_generation=1, command_id=bo1.command_id,
                    observed_order=UnitOrderSpec(10, "move", point=(12.0, 10.0)),
                ),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual(rep_reuse.readback_correlations[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(rep_reuse.readback_correlations[0].reason, "conflicting_duplicate_readback_id")
        self.assertEqual(
            [r["correlation_id"] for r in s_ev.journal.readback_correlations],
            ["corr-2-4", "corr-2-5", "corr-2-6", "corr-2-7"],
        )
        _roundtrip(s_ev)

        # 3. Exact capacity boundary (max_journal_entries=6, corr_seq=6 -> zero eviction), then 1 more evicts head
        s_ex, _ = self._build_p2_same_command_two_conflicts_session(
            max_seen_readback_ids=2, max_journal_entries=6
        )
        s_ex = _roundtrip(s_ex)
        s_ex.observe_step(
            ha.HostRawSnapshot("m-p2-156", 2, 4, time_ms=4000, own_units=(_u(10), _u(11))),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-ex-7", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-p2-156", 1, 2, 4,
                    unit_id=11, unit_generation=1, observed_order=UnitOrderSpec(11, "idle"),
                ),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual(
            [r["correlation_id"] for r in s_ex.journal.readback_correlations],
            ["corr-2-2", "corr-2-3", "corr-2-4", "corr-2-5", "corr-2-6", "corr-2-7"],
        )
        _roundtrip(s_ex)

        # 4. Extreme max_journal_entries=1 across 0 -> 1 -> 6 -> rollback pushing normal out
        s_one = ha.ShadowBypassSession("m-one", 0, max_seen_readback_ids=1, max_journal_entries=1)
        _roundtrip(s_one)
        s_one.observe_step(
            ha.HostRawSnapshot("m-one", 0, 0, time_ms=0, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-o1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-one", 1, 0, 0,
                    unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                ),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual([r["correlation_id"] for r in s_one.journal.readback_correlations], ["corr-0-1"])
        s_one = _roundtrip(s_one)
        for t in (1, 2, 3):
            s_one.observe_step(
                ha.HostRawSnapshot("m-one", 0, t, time_ms=t * 1000, own_units=(_u(10),)),
                extra_readbacks=(
                    ha.ReadbackEvidence(
                        f"rb-o{t + 1}", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-one", 1, 0, t,
                        unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                    ),
                ),
                auto_correlate_frame=False,
            )
        self.assertEqual([r["correlation_id"] for r in s_one.journal.readback_correlations], ["corr-0-4"])
        s_one = _roundtrip(s_one)
        # Clock rollback pushes corr-0-4 out -> window has ONLY [corr-rb-0-1-rb-push] while corr_seq=4!
        s_one.observe_step(
            ha.HostRawSnapshot("m-one", 0, 1, time_ms=1000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-push", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-one", 1, 0, 1,
                    unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                ),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual(s_one.correlator.corr_seq, 4)
        self.assertEqual([r["correlation_id"] for r in s_one.journal.readback_correlations], ["corr-rb-0-1-rb-push"])
        s_one = _roundtrip(s_one)
        # Recover & advance 2 ticks with zero readbacks so observations evicts rollback obs, while corr-rb remains!
        s_one.recover_clock(4, time_ms=4000)
        s_one = _roundtrip(s_one)
        s_one.observe_step(ha.HostRawSnapshot("m-one", 0, 4, time_ms=4000, own_units=(_u(10),)), auto_correlate_frame=False)
        self.assertEqual([r["correlation_id"] for r in s_one.journal.readback_correlations], ["corr-rb-0-1-rb-push"])
        _roundtrip(s_one)

        # 5. Clock rollback special IDs: corr_seq=0 rollback-only (including duplicate corr-rb),
        #    interleaved before/between/after normal corr-2-k (tick & time_ms rollbacks), hyphenated & numeric readback_ids,
        #    leased command reference during rollback, AND bounded eviction with interleaved rollback!
        s_rb = ha.ShadowBypassSession("m-rb", 2, max_journal_entries=2048)
        r0 = s_rb.observe_step(
            ha.HostRawSnapshot("m-rb", 2, 1, time_ms=1000, own_units=(_u(10),)),
            auto_correlate_frame=False,
        )
        s_rb.register_goal(Goal("g-rb", "m-rb", 2, "move", preferred_units=(10,)))
        out_b = s_rb.propose_observed_base_task(
            TaskProposalRequest("g-rb", "t-rb", (10,), LeaseKind.SQUAD, PlanCandidate("p-rb", (UnitOrderSpec(10, "move", point=(12.0, 10.0)),))),
            r0.frame,
            base_orders=(UnitOrderSpec(10, "move", point=(12.0, 10.0)),),
        )
        self.assertTrue(out_b.accepted)
        leased_cid = next(iter(s_rb.correlator.commands().keys()))
        # Rollback at corr_seq=0 (with duplicate corr-rb ID + hyphenated & digit readback_ids + leased command_id without lease fields)
        s_rb.observe_step(
            ha.HostRawSnapshot("m-rb", 2, 0, time_ms=0, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-dup-a", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb", 1, 2, 0,
                    unit_id=10, unit_generation=1, command_id=leased_cid, observed_order=UnitOrderSpec(10, "idle"),
                ),
                ha.ReadbackEvidence(
                    "rb-dup-a", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb", 1, 2, 0,
                    unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                ),
                ha.ReadbackEvidence(
                    "123", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb", 1, 2, 0,
                    unit_id=10, unit_generation=1, observed_order=UnitOrderSpec(10, "idle"),
                ),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual(s_rb.correlator.corr_seq, 0)
        self.assertEqual(
            [r["correlation_id"] for r in s_rb.journal.readback_correlations],
            ["corr-rb-2-0-rb-dup-a", "corr-rb-2-0-rb-dup-a", "corr-rb-2-0-123"],
        )
        s_rb = _roundtrip(s_rb)
        s_rb.recover_clock(2, time_ms=2000)
        s_rb = _roundtrip(s_rb)
        # Normal records corr-2-1, corr-2-2
        s_rb.observe_step(
            ha.HostRawSnapshot("m-rb", 2, 2, time_ms=2000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-n1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb", 1, 2, 2),
                ha.ReadbackEvidence("rb-n2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb", 1, 2, 2),
            ),
            auto_correlate_frame=False,
        )
        # time_ms-only rollback at tick=2 (2000 -> 1500) -> corr-rb-2-2-rb-ms-x interleaved between 2 and 3!
        s_rb.observe_step(
            ha.HostRawSnapshot("m-rb", 2, 2, time_ms=1500, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-ms-x", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb", 1, 2, 2),
            ),
            auto_correlate_frame=False,
        )
        s_rb = _roundtrip(s_rb)
        s_rb.recover_clock(3, time_ms=3000)
        s_rb.observe_step(
            ha.HostRawSnapshot("m-rb", 2, 3, time_ms=3000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-n3", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb", 1, 2, 3),
            ),
            auto_correlate_frame=False,
        )
        # Note: tick 3 also expires the tick-1 pending base command (max_delay=2) -> corr-2-4!
        self.assertEqual(s_rb.correlator.corr_seq, 4)
        self.assertEqual(
            [r["correlation_id"] for r in s_rb.journal.readback_correlations],
            [
                "corr-rb-2-0-rb-dup-a",
                "corr-rb-2-0-rb-dup-a",
                "corr-rb-2-0-123",
                "corr-2-1",
                "corr-2-2",
                "corr-rb-2-2-rb-ms-x",
                "corr-2-3",
                "corr-2-4",
            ],
        )
        _roundtrip(s_rb)

        # Bounded eviction WITH interleaved rollback: max_entries=4 -> retains [corr-2-2, corr-rb-2-0-rb-mid, corr-2-3, corr-2-4]
        s_rbev = ha.ShadowBypassSession("m-rbev", 2, max_journal_entries=4)
        s_rbev.observe_step(
            ha.HostRawSnapshot("m-rbev", 2, 1, time_ms=1000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rbev", 1, 2, 1),
                ha.ReadbackEvidence("rb-2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rbev", 1, 2, 1),
            ),
            auto_correlate_frame=False,
        )
        s_rbev.observe_step(
            ha.HostRawSnapshot("m-rbev", 2, 0, time_ms=0, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-mid", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rbev", 1, 2, 0),
            ),
            auto_correlate_frame=False,
        )
        s_rbev.recover_clock(2, time_ms=2000)
        s_rbev.observe_step(
            ha.HostRawSnapshot("m-rbev", 2, 2, time_ms=2000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-3", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rbev", 1, 2, 2),
                ha.ReadbackEvidence("rb-4", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rbev", 1, 2, 2),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual(
            [r["correlation_id"] for r in s_rbev.journal.readback_correlations],
            ["corr-2-2", "corr-rb-2-0-rb-mid", "corr-2-3", "corr-2-4"],
        )
        _roundtrip(s_rbev)

        # Bounded eviction where rollback records push ALL normal records out (m=0, L=M=2, corr_seq=3)
        s_rb_all = ha.ShadowBypassSession("m-rb-all", 2, max_journal_entries=2)
        s_rb_all.observe_step(
            ha.HostRawSnapshot("m-rb-all", 2, 2, time_ms=2000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-a1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb-all", 1, 2, 2),
                ha.ReadbackEvidence("rb-a2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb-all", 1, 2, 2),
                ha.ReadbackEvidence("rb-a3", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb-all", 1, 2, 2),
            ),
            auto_correlate_frame=False,
        )
        s_rb_all.observe_step(
            ha.HostRawSnapshot("m-rb-all", 2, 1, time_ms=1000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-out1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb-all", 1, 2, 1),
                ha.ReadbackEvidence("rb-out2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rb-all", 1, 2, 1),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual(s_rb_all.correlator.corr_seq, 3)
        self.assertEqual(
            [r["correlation_id"] for r in s_rb_all.journal.readback_correlations],
            ["corr-rb-2-1-rb-out1", "corr-rb-2-1-rb-out2"],
        )
        _roundtrip(s_rb_all)

        # 6. Match reset semantics (explicit reset_for_new_match AND implicit new_match_reset),
        #    both non-full and bounded eviction (with retained prior-match record & with Match 2 self-eviction + stale_match_readback)
        s_rst, _ = self._build_p2_same_command_two_conflicts_session(
            match_id="m-rst-1", max_seen_readback_ids=2, max_journal_entries=4
        )
        s_rst.reset_for_new_match("m-rst-2")
        # Immediately after reset: corr_seq=6, Match 1 rows [3..6] retained, Match 2 empty -> roundtrips!
        s_rst = _roundtrip(s_rst)
        r2_0 = s_rst.observe_step(
            ha.HostRawSnapshot("m-rst-2", 2, 0, time_ms=0, own_units=(_u(10),)),
            auto_correlate_frame=False,
        )
        bo_m2 = s_rst.record_base_order(UnitOrderSpec(10, "move", point=(12.0, 10.0)), r2_0.frame)
        s_rst.observe_step(
            ha.HostRawSnapshot("m-rst-2", 2, 1, time_ms=1000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence(
                    "rb-m2-c1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rst-2", 2, 2, 1,
                    unit_id=10, unit_generation=1, command_id=bo_m2.command_id,
                    observed_order=UnitOrderSpec(10, "move", point=(12.0, 10.0)),
                ),
                ha.ReadbackEvidence(
                    "rb-m2-c1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rst-2", 2, 2, 1,
                    unit_id=10, unit_generation=1, command_id=bo_m2.command_id,
                    observed_order=UnitOrderSpec(10, "idle"),
                ),
            ),
            auto_correlate_frame=False,
        )
        # Window now holds [corr-2-5 (mg=1), corr-2-6 (mg=1), corr-2-7 (mg=2), corr-2-8 (mg=2)]!
        self.assertEqual(
            [(r["correlation_id"], r["match_generation"]) for r in s_rst.journal.readback_correlations],
            [("corr-2-5", 1), ("corr-2-6", 1), ("corr-2-7", 2), ("corr-2-8", 2)],
        )
        s_rst = _roundtrip(s_rst)

        # Non-monotonic match_generation tamper on non-stale normal rows -> REJECTED!
        bad_mg = json.loads(json.dumps(s_rst.to_dict()))
        bad_mg["body"]["journal"]["readback_correlations"][0]["match_generation"] = 2
        bad_mg["body"]["journal"]["readback_correlations"][0]["match_id"] = "m-rst-2"
        bad_mg["sha256"] = canonical_digest(bad_mg["body"])
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(bad_mg)

        # Prior-match normal rows still in window -> Match 2 is proven non-evicted (cur_match_corr_complete=True),
        # so missing Match 2 seen_readback_id MUST still be rejected!
        bad_m2_seen = json.loads(json.dumps(s_rst.to_dict()))
        bad_m2_seen["body"]["correlator"]["seen_readback_ids"].append("rb-m2-ghost")
        bad_m2_seen["body"]["correlator"]["seen_readback_digests"]["rb-m2-ghost"] = "deadbeef"
        bad_m2_seen["sha256"] = canonical_digest(bad_m2_seen["body"])
        with self.assertRaises(ValueError):
            ha.ShadowBypassSession.from_dict(bad_m2_seen)

        # Match 2 evicts its own earlier conflict rows [7, 8] AND receives a stale_match_readback (mg=1)!
        s_rst.observe_step(
            ha.HostRawSnapshot("m-rst-2", 2, 2, time_ms=2000, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-m2-a", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rst-2", 2, 2, 2),
                ha.ReadbackEvidence("rb-m2-b", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rst-2", 2, 2, 2),
                ha.ReadbackEvidence("rb-m2-c", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rst-2", 2, 2, 2),
                ha.ReadbackEvidence("rb-stale-m1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rst-1", 1, 2, 2),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual(
            [(r["correlation_id"], r["match_generation"], r["reason"]) for r in s_rst.journal.readback_correlations],
            [
                ("corr-2-9", 2, "no_matching_pending_command"),
                ("corr-2-10", 2, "no_matching_pending_command"),
                ("corr-2-11", 2, "no_matching_pending_command"),
                ("corr-2-12", 1, "stale_match_readback"),
            ],
        )
        s_rst = _roundtrip(s_rst)

        # Implicit new_match_reset via observe_step(match_id="m-rst-3") continues corr_seq=13 cleanly!
        s_rst.observe_step(
            ha.HostRawSnapshot("m-rst-3", 2, 0, time_ms=0, own_units=(_u(10),)),
            extra_readbacks=(
                ha.ReadbackEvidence("rb-m3-1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "m-rst-3", 3, 2, 0),
            ),
            auto_correlate_frame=False,
        )
        self.assertEqual(s_rst.match_generation, 3)
        self.assertEqual(s_rst.correlator.corr_seq, 13)
        self.assertEqual(
            [r["correlation_id"] for r in s_rst.journal.readback_correlations],
            ["corr-2-10", "corr-2-11", "corr-2-12", "corr-2-13"],
        )
        _roundtrip(s_rst)


if __name__ == "__main__":
    unittest.main()
