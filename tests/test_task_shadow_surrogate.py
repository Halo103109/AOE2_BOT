"""Public offline short shadow-bypass surrogate tests over sim.World and tools.command_control.

Skipped cleanly when the standalone ``sim`` package is not initialized on ``sys.path``,
matching the convention in ``tests/test_task_surrogate.py``.
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import unittest


def _simulator_available() -> bool:
    return find_spec("sim") is not None and all(
        find_spec(name) is not None for name in ("sim.rules", "sim.world", "sim.economy")
    )


SIM = unittest.skipUnless(_simulator_available(), "initialize AOE2_sim (sim.rules and sim.world)")


@SIM
class TaskShadowSurrogateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sim import Rules
        from tools import task_shadow_surrogate as sur

        cls.rules = Rules.load()
        cls.sur = sur

    def test_all_nine_shadow_scenarios_pass_and_preserve_exact_parity_multi_seed(self):
        for seed in (1, 11, 42):
            with self.subTest(seed=seed):
                reports = self.sur.run_all_shadow_surrogate_scenarios(self.rules, seed=seed)
                self.assertEqual(len(reports), 9)
                for rep in reports:
                    self.assertTrue(
                        rep.parity["all_identical"],
                        msg=f"{rep.scenario} parity diverged on seed={seed}: {rep.parity}",
                    )
                    self.assertTrue(
                        rep.passed,
                        msg=f"{rep.scenario} failed on seed={seed}: {rep.summary}",
                    )

    def test_visible_threat_and_no_hardcoded_retreat_details(self):
        rep = self.sur.run_visible_threat_and_no_hardcoded_retreat(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertGreaterEqual(rep.summary["duel_under_attack_events"], 1)
        self.assertEqual(rep.summary["duel_hazard_events"], 0)
        self.assertGreaterEqual(rep.summary["raid_hazard_events"], 1)
        self.assertTrue(rep.summary["duel_villager_killed"])
        self.assertTrue(rep.summary["duel_knight_survived"])
        self.assertEqual(rep.summary["duel_task_state"], "out_of_control")
        self.assertEqual(rep.summary["raid_task_state"], "out_of_control")
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)
        self.assertEqual(rep.summary["real_host_readback_records"], 0)
        self.assertTrue(rep.summary["all_shadow_unexecuted"])

    def test_task_blocked_and_progress_stalled_details(self):
        rep = self.sur.run_task_blocked_and_progress_stalled(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["route_blocked_seen"])
        self.assertTrue(rep.summary["stalled_seen"])
        self.assertEqual(rep.summary["t1_final_state"], "out_of_control")
        self.assertEqual(rep.summary["t2_final_state"], "out_of_control")
        self.assertGreaterEqual(rep.summary["unexecuted_shadow_correlations"], 1)
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_target_not_visible_details(self):
        rep = self.sur.run_target_not_visible(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["not_vis_event_seen"])
        self.assertTrue(rep.summary["unknown_target_fields_marked"])
        self.assertEqual(rep.summary["task_state"], "out_of_control")
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_unit_death_and_group_slot_reuse_details(self):
        rep = self.sur.run_unit_death_and_group_slot_reuse(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertFalse(rep.summary["unit_a_alive_in_tracker"])
        self.assertEqual(rep.summary["task_a_state"], "invalidated")
        self.assertEqual(rep.summary["group_slot_6_final_gen"], 2)
        self.assertNotEqual(rep.summary["task_b_state"], "executing")
        self.assertTrue(rep.summary["stale_readback_rejected"])
        self.assertEqual(rep.summary["slot6_gen1_base_orders"], 1)
        self.assertEqual(rep.summary["slot6_gen2_base_orders"], 1)
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_contention_and_non_preemption_details(self):
        rep = self.sur.run_contention_and_non_preemption(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertEqual(rep.summary["sq_loser_reason"], "lease_denied:unit_already_owned")
        self.assertEqual(rep.summary["q_unknown_loser_reason"], "lease_denied:unknown_hold")
        self.assertTrue(rep.summary["offline_release_rejected"])
        self.assertEqual(rep.summary["q_after_offline_release_reason"], "lease_denied:unknown_hold")
        self.assertTrue(rep.summary["base_owner_unchanged"])
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_readback_anomalies_details(self):
        rep = self.sur.run_readback_anomalies_delayed_missing_duplicate_unproven(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertEqual(rep.summary["delayed_status"], "unknown")
        self.assertIsNone(rep.summary["delayed_proven_tick"])
        self.assertEqual(rep.summary["delayed_task_state"], "out_of_control")
        self.assertEqual(rep.summary["missing_status"], "unknown")
        self.assertEqual(rep.summary["missing_lease_state"], "unknown_hold")
        self.assertEqual(rep.summary["dup_status"], "unknown")
        self.assertEqual(rep.summary["dup_lease_state"], "unknown_hold")
        self.assertEqual(rep.summary["unproven_status"], "unknown")
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)
        self.assertEqual(
            rep.summary["unproven_sources_rejected"],
            [
                "unproven_source:command_issued_only",
                "unproven_source:offline_simulator_observation",
                "unproven_source:rule_fired_only",
                "unproven_source:sync_surrogate_reply",
                "unproven_source:xs_ack_only",
            ],
        )

    def test_clock_rollback_and_cross_match_reset_details(self):
        rep = self.sur.run_clock_rollback_and_cross_match_reset(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["rollback_detected"])
        self.assertTrue(rep.summary["proposal_denied_on_fault"])
        self.assertTrue(rep.summary["stale_match_readback_rejected"])
        self.assertEqual(rep.summary["final_match_generation"], 2)
        self.assertEqual(rep.summary["match_b_task_state"], "out_of_control")
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_save_and_restore_equivalence_details(self):
        rep = self.sur.run_save_and_restore_equivalence(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["state_digest_equal"])
        self.assertTrue(rep.summary["journal_digest_equal"])
        self.assertTrue(rep.summary["last_frame_restored_at_save"])
        self.assertTrue(rep.summary["last_frame_final_equal"])
        self.assertTrue(rep.summary["tamper_rejected"])
        self.assertTrue(rep.summary["reseal_forgery_rejected"])
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_hidden_enemy_invariance_details(self):
        rep = self.sur.run_hidden_enemy_invariance(self.rules, seed=11)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.parity["all_identical"])
        self.assertTrue(rep.summary["invariance_ok"])
        self.assertEqual(rep.summary["state_digest_light"], rep.summary["state_digest_heavy"])
        self.assertGreater(rep.summary["ally_visible_heavy"], rep.summary["ally_visible_light"])
        self.assertEqual(rep.summary["proven_base_readbacks"], 0)

    def test_minimal_sim_world_offline_readback_cannot_prove_or_execute(self):
        from sim import Order, Slot, World
        from sim.map import Grid
        from tools import task_host_adapter as ha
        from tools.task_model import Goal, LeaseKind, PlanCandidate, TaskProposalRequest, TaskState, UnitOrderSpec

        world = World(
            Grid.plain(32, 20),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=11,
            rules=self.rules,
            hz=4,
        )
        knight = world.spawn(2, "knight", (10.0, 10.0))
        world.spawn(7, "villager", (20.0, 10.0))
        v0 = world.observe(2)
        ord_sim = Order(knight, "move", point=(16.0, 10.0))
        world.issue({2: [ord_sim]})

        snap0 = self.sur.snapshot_from_view("min-offline", v0, self.rules)
        self.assertIn("real_per_xs_execution_receipt", snap0.unknown_fields)
        self.assertEqual(snap0.source, ha.ObservationSource.OFFLINE_SIMULATOR_SURROGATE)

        session = ha.ShadowBypassSession("min-offline", 2)
        self.assertFalse(session.capability_report.live_verified)
        self.assertFalse(session.capability_report.can_prove_real_execution)
        rep0 = session.observe_step(snap0, auto_correlate_frame=False)
        session.register_goal(Goal("g-min", "min-offline", 2, "move", preferred_units=(knight,)))
        spec = UnitOrderSpec(knight, "move", point=(16.0, 10.0))
        out = session.propose_observed_base_task(
            TaskProposalRequest("g-min", "s-min", (knight,), LeaseKind.SQUAD, PlanCandidate("p-min", (spec,))),
            rep0.frame,
            base_orders=(spec,),
        )
        self.assertTrue(out.accepted and out.task is not None)

        world.step()
        snap1 = self.sur.snapshot_from_view("min-offline", world.observe(2), self.rules)
        rep1 = session.observe_step(snap1)
        self.assertTrue(rep1.readback_correlations)
        for corr in rep1.readback_correlations:
            self.assertNotEqual(corr.source_kind, ha.ReadbackSourceKind.REAL_HOST_READBACK)
            self.assertEqual(corr.status, ha.CorrelationStatus.UNKNOWN)
            self.assertFalse(corr.emitted_host_receipt)
            self.assertNotEqual(corr.host_receipt_status, "accepted")
        self.assertNotEqual(session.machine.get_task(out.task.task_id).state, TaskState.EXECUTING)

        # Direct correlate_from_frame on a standalone ReadbackCorrelator also refuses offline elevation
        standalone = ha.ReadbackCorrelator("min-offline", 2)
        standalone.register_command(ha.TrackedCommand(
            "b-standalone", "base_controller", True, "min-offline", 1, 2, 0, 10, knight, 1,
            LeaseKind.SQUAD, spec, lease_id=1, lease_grant_seq=1, command_seq=1, action_id="act-1",
        ))
        d_recs, d_rcpts = standalone.correlate_from_frame(rep1.frame)
        self.assertEqual(len(d_recs), 1)
        self.assertNotEqual(d_recs[0].source_kind, ha.ReadbackSourceKind.REAL_HOST_READBACK)
        self.assertEqual(d_recs[0].status, ha.CorrelationStatus.UNKNOWN)
        self.assertEqual(d_rcpts, ())
        self.assertNotEqual(standalone.get_command("b-standalone").status, ha.CorrelationStatus.PROVEN_EFFECTIVE)

    def test_optional_per_host_shadow_check_contract(self):
        res = self.sur.run_optional_per_host_shadow_check()
        self.assertEqual(res["schema"], "aoe2.task_host_shadow.v1")
        if res["available"]:
            self.assertFalse(res["live_verified"])
            self.assertTrue(res["report_identical"])
            self.assertTrue(res["session_digest_identical"])
            self.assertEqual(res["proven_base_readbacks"], 0)
        else:
            self.assertEqual(res["capability_report"]["host_profile"], "sim_per_legacy_subset")
            self.assertFalse(res["capability_report"]["live_verified"])

    def test_no_private_attribute_bypass_in_shadow_surrogate(self):
        src = Path(self.sur.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        bad = [
            (node.lineno, node.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and not (isinstance(node.value, ast.Name) and node.value.id == "self")
        ]
        self.assertEqual(bad, [], f"unexpected private attribute access: {bad}")

    def test_cli_json_and_capabilities_smoke(self):
        buf = StringIO()
        with redirect_stdout(buf):
            rc = self.sur.main(["--json"])
        self.assertEqual(rc, 0)
        rows = json.loads(buf.getvalue())
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(r["passed"] and r["parity"]["all_identical"] for r in rows))

        buf_cap = StringIO()
        with redirect_stdout(buf_cap):
            rc_cap = self.sur.main(["--capabilities"])
        self.assertEqual(rc_cap, 0)
        cap = json.loads(buf_cap.getvalue())
        self.assertEqual(cap["schema"], "aoe2.task_host_shadow.v1")
        self.assertTrue(cap["readonly_fragment_self_check"]["passes_readonly_contract"])
        self.assertFalse(cap["readonly_fragment_self_check"]["live_verified"])

    def test_surrogate_cross_seat_frame_rejection_post_recovery_restore_and_order_target_tamper(self):
        from sim import Order, Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools import task_host_adapter as ha
        from tools.task_model import Goal, LeaseKind, PlanCandidate, TaskProposalRequest, UnitOrderSpec, canonical_digest

        def _run_world(shadow_enabled: bool):
            world = World(
                Grid.plain(32, 20),
                [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                seed=11,
                rules=self.rules,
                hz=4,
            )
            k2 = world.spawn(2, "knight", (10.0, 10.0))
            k7 = world.spawn(7, "knight", (20.0, 10.0))
            o2 = Order(k2, "move", point=(14.0, 10.0))
            o7 = Order(k7, "move", point=(16.0, 10.0))
            world.issue({2: [o2], 7: [o7]})
            traj = [world.checksum()]
            orders_log = [
                {"seat": 2, "unit": k2, "verb": "move", "point": [14.0, 10.0]},
                {"seat": 7, "unit": k7, "verb": "move", "point": [16.0, 10.0]},
            ]
            meta = {}
            if shadow_enabled:
                s2 = ha.ShadowBypassSession("sur-149", 2)
                s7 = ha.ShadowBypassSession("sur-149", 7)
                rep2_0 = s2.observe_step(
                    self.sur.snapshot_from_view("sur-149", world.observe(2), self.rules, unit_group_map={k2: 6}),
                    auto_correlate_frame=False,
                )
                rep7_0 = s7.observe_step(
                    self.sur.snapshot_from_view("sur-149", world.observe(7), self.rules, unit_group_map={k7: 3}),
                    auto_correlate_frame=False,
                )
                # Seat 2 MUST reject Seat 7's frame and unit
                with self.assertRaises(ValueError):
                    s2.record_base_order(UnitOrderSpec(k7, "move", point=(16.0, 10.0)), rep7_0.frame)
                with self.assertRaises(ValueError):
                    s2.record_base_order(UnitOrderSpec(k7, "move", point=(16.0, 10.0)), rep2_0.frame)
                self.assertEqual(s2.journal.base_actual_orders, [])

                s2.register_goal(Goal("g-s2", "sur-149", 2, "move", preferred_units=(k2,)))
                spec2 = UnitOrderSpec(k2, "move", point=(14.0, 10.0))
                out = s2.propose_observed_base_task(
                    TaskProposalRequest("g-s2", "sh-s2", (k2,), LeaseKind.SQUAD, PlanCandidate("p-s2", (spec2,))),
                    rep2_0.frame,
                    base_orders=(spec2,),
                )
                self.assertTrue(out.accepted)

                # Re-sealed order target tamper on base_actual_orders MUST be rejected!
                raw0 = s2.to_dict()
                tampered = json.loads(json.dumps(raw0))
                tampered["body"]["journal"]["base_actual_orders"][0]["order"]["point"] = [25.0, 10.0]
                tampered["sha256"] = canonical_digest(tampered["body"])
                with self.assertRaises(ValueError):
                    ha.ShadowBypassSession.from_dict(tampered)

                for step_i in range(1, 4):
                    world.step()
                    traj.append(world.checksum())
                    s2.observe_step(
                        self.sur.snapshot_from_view(
                            "sur-149", world.observe(2), self.rules,
                            unit_group_map={k2: 6}, tick_override=step_i,
                        )
                    )
                # Inject rollback 3 -> 1, then recover_clock(3, time_ms=3000) and immediately save/restore!
                rb_snap = self.sur.snapshot_from_view(
                    "sur-149", world.observe(2), self.rules, unit_group_map={k2: 6}, tick_override=1
                )
                rb_rep = s2.observe_step(rb_snap)
                self.assertTrue(rb_rep.frame.clock_rollback)
                s2.recover_clock(3, time_ms=3000)
                self.assertTrue(s2.awaiting_post_recovery_frame)
                self.assertIsNone(s2.last_frame)
                restored_s2 = ha.ShadowBypassSession.from_json(s2.to_json())
                self.assertEqual(restored_s2.state_digest(), s2.state_digest())
                self.assertTrue(restored_s2.awaiting_post_recovery_frame)

                world.step()
                traj.append(world.checksum())
                next_snap = self.sur.snapshot_from_view(
                    "sur-149", world.observe(2), self.rules, unit_group_map={k2: 6}, tick_override=4
                )
                next_snap = ha.HostRawSnapshot(
                    next_snap.match_id, next_snap.seat, next_snap.tick, time_ms=4000,
                    hz=next_snap.hz, own_units=next_snap.own_units, contacts=next_snap.contacts,
                    group_slots=next_snap.group_slots, threats=next_snap.threats,
                    source=next_snap.source, unknown_fields=next_snap.unknown_fields,
                )
                s2.observe_step(next_snap)
                restored_s2.observe_step(next_snap)
                self.assertFalse(s2.awaiting_post_recovery_frame)
                self.assertEqual(s2.state_digest(), restored_s2.state_digest())
                self.assertEqual(s2.journal.digest(), restored_s2.journal.digest())
                self.assertEqual(s2.last_frame, restored_s2.last_frame)
                self.assertEqual(
                    sum(1 for r in s2.journal.readback_correlations if r["status"] == "proven_effective"),
                    0,
                )
                meta = {"digest": s2.state_digest()}
            else:
                for _ in range(4):
                    world.step()
                    traj.append(world.checksum())

            audit(world)
            return {
                "world": self.sur.world_state_fingerprint(world),
                "orders": orders_log,
                "trajectory": traj,
            }, meta

        off_trace, _ = _run_world(False)
        on_trace, meta = _run_world(True)
        self.assertEqual(off_trace, on_trace)
        self.assertTrue(meta["digest"])

    def test_surrogate_conflict_revocation_persistence_and_offline_unknown_parity(self):
        """Offline short surrogate preserves Off/Shadow parity, long-lived revocation, and zero proven readbacks."""
        from sim import Order, Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools import task_host_adapter as ha
        from tools.task_model import ReceiptStatus, UnitOrderSpec, canonical_digest

        def _run_world(shadow_enabled: bool):
            world = World(
                Grid.plain(32, 20),
                [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                seed=11,
                rules=self.rules,
                hz=4,
            )
            k2 = world.spawn(2, "knight", (10.0, 10.0))
            world.spawn(7, "knight", (24.0, 10.0))
            world.issue({2: [Order(k2, "move", point=(14.0, 10.0))]})
            traj = [world.checksum()]
            if shadow_enabled:
                sess = ha.ShadowBypassSession("sur-152", 2)
                s0 = self.sur.snapshot_from_view("sur-152", world.observe(2), self.rules, unit_group_map={k2: 6})
                r0 = sess.observe_step(s0, auto_correlate_frame=False)
                bo = sess.record_base_order(UnitOrderSpec(k2, "move", point=(14.0, 10.0)), r0.frame)

                world.step()
                traj.append(world.checksum())
                s1 = self.sur.snapshot_from_view(
                    "sur-152", world.observe(2), self.rules, unit_group_map={k2: 6}, tick_override=1
                )
                r1 = sess.observe_step(
                    s1,
                    extra_readbacks=(
                        ha.ReadbackEvidence(
                            "shared", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "sur-152", 1, 2, 1,
                            unit_id=k2, unit_generation=1, group_slot=6, group_generation=1,
                            command_id=bo.command_id,
                            observed_order=UnitOrderSpec(k2, "move", point=(14.0, 10.0)),
                        ),
                        ha.ReadbackEvidence(
                            "shared", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION, "sur-152", 1, 2, 1,
                            unit_id=k2, unit_generation=1, group_slot=6, group_generation=1,
                            command_id=bo.command_id,
                            observed_order=UnitOrderSpec(k2, "idle"),
                        ),
                    ),
                )
                self.assertIn("shared", sess.correlator.revoked_readback_ids)
                self.assertTrue(all(
                    c.status == ha.CorrelationStatus.UNKNOWN and c.host_receipt_status != ReceiptStatus.ACCEPTED.value
                    for c in r1.readback_correlations
                ))

                # Save & restore preserves revoked_readback_ids; stripping it in a re-sealed snapshot is rejected
                saved = sess.to_json()
                restored = ha.ShadowBypassSession.from_json(saved)
                self.assertEqual(restored.state_digest(), sess.state_digest())
                self.assertIn("shared", restored.correlator.revoked_readback_ids)

                tampered = json.loads(saved)
                tampered["body"]["correlator"]["revoked_readback_ids"] = []
                tampered["body"]["correlator"]["seen_readback_digests"]["shared"] = "forged"
                tampered["sha256"] = canonical_digest(tampered["body"])
                with self.assertRaises(ValueError):
                    ha.ShadowBypassSession.from_dict(tampered)

                world.step()
                traj.append(world.checksum())
                s2 = self.sur.snapshot_from_view(
                    "sur-152", world.observe(2), self.rules, unit_group_map={k2: 6}, tick_override=2
                )
                r2 = restored.observe_step(
                    s2,
                    extra_readbacks=(
                        ha.ReadbackEvidence(
                            "shared", ha.ReadbackSourceKind.REAL_HOST_READBACK, "sur-152", 1, 2, 2,
                            unit_id=k2, unit_generation=1, group_slot=6, group_generation=1,
                            command_id=bo.command_id,
                            observed_order=UnitOrderSpec(k2, "move", point=(14.0, 10.0)),
                        ),
                    ),
                )
                self.assertTrue(any(
                    c.readback_id == "shared"
                    and c.status == ha.CorrelationStatus.UNKNOWN
                    and c.reason == "conflicting_duplicate_readback_id"
                    for c in r2.readback_correlations
                ))
                self.assertEqual(
                    sum(1 for c in restored.journal.readback_correlations if c["status"] == "proven_effective"),
                    0,
                )
            else:
                for _ in range(2):
                    world.step()
                    traj.append(world.checksum())
            audit(world)
            return {"world": self.sur.world_state_fingerprint(world), "trajectory": traj}

        self.assertEqual(_run_world(False), _run_world(True))

        # When the optional AOE2_sim sim.per.xs_host interpreter is on sys.path, directly cross-check
        # that its flat function-local binding writes 12816 and inspect_readonly_per_xs_fragment rejects it.
        if find_spec("sim.per.xs_host") is not None and find_spec("sim.per.xs_syntax") is not None:
            from sim.per.xs_host import XS
            from sim.per.xs_syntax import compile_xs

            xs_redecl = """
            void cb() {
                int g = 13500;
                if (xsGetGoal(13505) == 1) {
                    int g = 12816;
                }
                xsSetGoal(g, 1);
            }
            """
            lib = compile_xs({"redecl.xs": xs_redecl})
            goals_out = {13505: 1}
            XS(lib, 2).call("cb", goals_out, {})
            self.assertEqual(goals_out.get(12816), 1)
            audit_res = ha.inspect_readonly_per_xs_fragment(
                '(defrule (true) => (xs-script-call "cb"))',
                xs_redecl,
            )
            self.assertFalse(audit_res["passes_readonly_contract"])
            self.assertFalse(audit_res["live_verified"])
            self.assertIn(12816, audit_res["written_goals"])
            self.assertIn(12816, {c["goal"] for c in audit_res["goal_collisions"]})

    def test_surrogate_two_independent_conflicts_partial_strip_legacy_and_parity(self):
        """Short public surrogate (#154): two evicted conflicts, partial tamper & legacy rejection, zero proven, exact Off/Shadow parity."""
        from sim import Order, Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools import task_host_adapter as ha
        from tools.task_model import ReceiptStatus, UnitOrderSpec, canonical_digest

        for max_seen in (2, 1):
            with self.subTest(max_seen=max_seen):
                def _run_world(shadow_enabled: bool):
                    world = World(
                        Grid.plain(32, 20),
                        [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                        seed=42,
                        rules=self.rules,
                        hz=4,
                    )
                    k1 = world.spawn(2, "knight", (10.0, 8.0))
                    k2 = world.spawn(2, "knight", (10.0, 12.0))
                    world.spawn(7, "knight", (24.0, 10.0))
                    orders_log = [
                        (0, k1, "move", (14.0, 8.0)),
                        (0, k2, "move", (14.0, 12.0)),
                    ]
                    world.issue({2: [
                        Order(k1, "move", point=(14.0, 8.0)),
                        Order(k2, "move", point=(14.0, 12.0)),
                    ]})
                    traj = [world.checksum()]
                    if shadow_enabled:
                        sess = ha.ShadowBypassSession(
                            "sur-154", 2, max_seen_readback_ids=max_seen
                        )
                        s0 = self.sur.snapshot_from_view(
                            "sur-154", world.observe(2), self.rules, unit_group_map={k1: 6, k2: 7}
                        )
                        r0 = sess.observe_step(s0, auto_correlate_frame=False)
                        bo1 = sess.record_base_order(UnitOrderSpec(k1, "move", point=(14.0, 8.0)), r0.frame)
                        bo2 = sess.record_base_order(UnitOrderSpec(k2, "move", point=(14.0, 12.0)), r0.frame)

                        # Tick 1: Independent conflict 1 on bo1 ("rb-sur-c1")
                        world.step()
                        traj.append(world.checksum())
                        s1 = self.sur.snapshot_from_view(
                            "sur-154", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=1,
                        )
                        sess.observe_step(
                            s1,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-sur-c1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-154", 1, 2, 1,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    command_id=bo1.command_id,
                                    observed_order=UnitOrderSpec(k1, "move", point=(14.0, 8.0)),
                                ),
                                ha.ReadbackEvidence(
                                    "rb-sur-c1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-154", 1, 2, 1,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    command_id=bo1.command_id,
                                    observed_order=UnitOrderSpec(k1, "idle"),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )

                        # Tick 2: Independent conflict 2 on bo2 ("rb-sur-c2")
                        world.step()
                        traj.append(world.checksum())
                        s2 = self.sur.snapshot_from_view(
                            "sur-154", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=2,
                        )
                        sess.observe_step(
                            s2,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-sur-c2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-154", 1, 2, 2,
                                    unit_id=k2, unit_generation=1, group_slot=7, group_generation=1,
                                    command_id=bo2.command_id,
                                    observed_order=UnitOrderSpec(k2, "move", point=(14.0, 12.0)),
                                ),
                                ha.ReadbackEvidence(
                                    "rb-sur-c2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-154", 1, 2, 2,
                                    unit_id=k2, unit_generation=1, group_slot=7, group_generation=1,
                                    command_id=bo2.command_id,
                                    observed_order=UnitOrderSpec(k2, "idle"),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )

                        # Tick 3: Evict both revoked IDs from bounded seen cache
                        world.step()
                        traj.append(world.checksum())
                        s3 = self.sur.snapshot_from_view(
                            "sur-154", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=3,
                        )
                        sess.observe_step(
                            s3,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-sur-ev1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-154", 1, 2, 3,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    observed_order=UnitOrderSpec(k1, "idle"),
                                ),
                                ha.ReadbackEvidence(
                                    "rb-sur-ev2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-154", 1, 2, 3,
                                    unit_id=k2, unit_generation=1, group_slot=7, group_generation=1,
                                    observed_order=UnitOrderSpec(k2, "idle"),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )
                        saved_dict = sess.to_dict()
                        self.assertNotIn("rb-sur-c1", saved_dict["body"]["correlator"]["seen_readback_ids"])
                        self.assertNotIn("rb-sur-c2", saved_dict["body"]["correlator"]["seen_readback_ids"])
                        self.assertEqual(
                            set(saved_dict["body"]["correlator"]["revoked_readback_ids"]),
                            {"rb-sur-c1", "rb-sur-c2"},
                        )

                        # Consecutive save/restore roundtrip
                        restored = ha.ShadowBypassSession.from_json(sess.to_json())
                        restored = ha.ShadowBypassSession.from_json(restored.to_json())
                        self.assertEqual(restored.state_digest(), sess.state_digest())
                        self.assertEqual(
                            restored.correlator.revoked_readback_ids,
                            frozenset({"rb-sur-c1", "rb-sur-c2"}),
                        )

                        # Partial deletion tamper (remove ONLY "rb-sur-c1", keep "rb-sur-c2" & commands, re-seal)
                        tampered_one = json.loads(json.dumps(saved_dict))
                        tampered_one["body"]["correlator"]["revoked_readback_ids"] = ["rb-sur-c2"]
                        tampered_one["sha256"] = canonical_digest(tampered_one["body"])
                        with self.assertRaises(ValueError):
                            ha.ShadowBypassSession.from_dict(tampered_one)

                        # Also delete link for "rb-sur-c1", re-seal -> STILL rejected via command & journal links
                        tampered_link = json.loads(json.dumps(tampered_one))
                        del tampered_link["body"]["correlator"]["revoked_readback_links"]["rb-sur-c1"]
                        tampered_link["sha256"] = canonical_digest(tampered_link["body"])
                        with self.assertRaises(ValueError):
                            ha.ShadowBypassSession.from_dict(tampered_link)

                        # Legacy PR #153 format (re-sealed) -> MUST be rejected!
                        tampered_legacy = json.loads(json.dumps(saved_dict))
                        del tampered_legacy["body"]["correlator"]["revoked_readback_links"]
                        for cmd_item in tampered_legacy["body"]["correlator"]["commands"]:
                            del cmd_item["revoked_readback_ids"]
                            del cmd_item["revoked_proven_readback_ids"]
                        tampered_legacy["sha256"] = canonical_digest(tampered_legacy["body"])
                        with self.assertRaises(ValueError):
                            ha.ShadowBypassSession.from_dict(tampered_legacy)

                        # Tick 4: Reusing evicted "rb-sur-c1" after restore MUST still reject, zero proven readbacks
                        world.step()
                        traj.append(world.checksum())
                        s4 = self.sur.snapshot_from_view(
                            "sur-154", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=4,
                        )
                        r4 = restored.observe_step(
                            s4,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-sur-c1", ha.ReadbackSourceKind.REAL_HOST_READBACK,
                                    "sur-154", 1, 2, 4,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    command_id=bo1.command_id,
                                    observed_order=UnitOrderSpec(k1, "move", point=(14.0, 8.0)),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )
                        self.assertTrue(any(
                            c.readback_id == "rb-sur-c1"
                            and c.status == ha.CorrelationStatus.UNKNOWN
                            and c.reason == "conflicting_duplicate_readback_id"
                            and c.host_receipt_status != ReceiptStatus.ACCEPTED.value
                            for c in r4.readback_correlations
                        ))
                        self.assertEqual(
                            sum(
                                1 for c in restored.journal.readback_correlations
                                if c["status"] == "proven_effective"
                            ),
                            0,
                        )
                        self.assertFalse(restored.capability_report.live_verified)
                        self.assertFalse(restored.capability_report.can_prove_real_execution)
                    else:
                        for _ in range(4):
                            world.step()
                            traj.append(world.checksum())
                    audit(world)
                    return {
                        "world": self.sur.world_state_fingerprint(world),
                        "orders": orders_log,
                        "trajectory": traj,
                    }

                self.assertEqual(_run_world(False), _run_world(True))

    def test_surrogate_p2_same_command_two_conflicts_log_trim_and_legal_window_parity(self):
        """Short public surrogate (#156 P2): same command, two independent conflicts + cache eviction,
        head-2/middle/tail/duplicate/out-of-order/count-mismatch log tampering rejected, legal bounded
        eviction + rollback special ID + match reset pass with exact Off/Shadow parity and 0 proven."""
        from sim import Order, Slot, World
        from sim.economy import audit
        from sim.map import Grid
        from tools import task_host_adapter as ha
        from tools.task_model import ReceiptStatus, UnitOrderSpec, canonical_digest

        def _reseal(base_raw: dict, mutator):
            d = json.loads(json.dumps(base_raw))
            mutator(d["body"])
            d["sha256"] = canonical_digest(d["body"])
            return d

        for max_journal_entries in (2048, 4):
            with self.subTest(max_journal_entries=max_journal_entries):
                def _run_world(shadow_enabled: bool):
                    world = World(
                        Grid.plain(32, 20),
                        [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                        seed=42,
                        rules=self.rules,
                        hz=4,
                    )
                    k1 = world.spawn(2, "knight", (10.0, 8.0))
                    k2 = world.spawn(2, "knight", (10.0, 12.0))
                    world.spawn(7, "knight", (24.0, 10.0))
                    orders_log = [(0, k1, "move", (14.0, 8.0))]
                    world.issue({2: [Order(k1, "move", point=(14.0, 8.0))]})
                    traj = [world.checksum()]
                    if shadow_enabled:
                        sess = ha.ShadowBypassSession(
                            "sur-156-p2",
                            2,
                            max_seen_readback_ids=2,
                            max_journal_entries=max_journal_entries,
                        )
                        s0 = self.sur.snapshot_from_view(
                            "sur-156-p2", world.observe(2), self.rules, unit_group_map={k1: 6, k2: 7}
                        )
                        r0 = sess.observe_step(s0, auto_correlate_frame=False)
                        bo1 = sess.record_base_order(UnitOrderSpec(k1, "move", point=(14.0, 8.0)), r0.frame)

                        # Tick 1: Conflict 1 on bo1 ("rb-p2-c1") -> corr-2-1, corr-2-2
                        world.step()
                        traj.append(world.checksum())
                        s1 = self.sur.snapshot_from_view(
                            "sur-156-p2", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=1,
                        )
                        sess.observe_step(
                            s1,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-p2-c1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-156-p2", 1, 2, 1,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    command_id=bo1.command_id,
                                    observed_order=UnitOrderSpec(k1, "move", point=(14.0, 8.0)),
                                ),
                                ha.ReadbackEvidence(
                                    "rb-p2-c1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-156-p2", 1, 2, 1,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    command_id=bo1.command_id,
                                    observed_order=UnitOrderSpec(k1, "idle"),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )

                        # Tick 2: Conflict 2 on SAME bo1 ("rb-p2-c2") -> corr-2-3, corr-2-4
                        world.step()
                        traj.append(world.checksum())
                        s2 = self.sur.snapshot_from_view(
                            "sur-156-p2", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=2,
                        )
                        sess.observe_step(
                            s2,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-p2-c2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-156-p2", 1, 2, 2,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    command_id=bo1.command_id,
                                    observed_order=UnitOrderSpec(k1, "move", point=(14.0, 8.0)),
                                ),
                                ha.ReadbackEvidence(
                                    "rb-p2-c2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-156-p2", 1, 2, 2,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    command_id=bo1.command_id,
                                    observed_order=UnitOrderSpec(k1, "guard"),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )

                        # Tick 3: Evict both revoked IDs from bounded seen cache -> corr-2-5, corr-2-6
                        world.step()
                        traj.append(world.checksum())
                        s3 = self.sur.snapshot_from_view(
                            "sur-156-p2", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=3,
                        )
                        sess.observe_step(
                            s3,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-p2-ev1", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-156-p2", 1, 2, 3,
                                    unit_id=k2, unit_generation=1, group_slot=7, group_generation=1,
                                    observed_order=UnitOrderSpec(k2, "idle"),
                                ),
                                ha.ReadbackEvidence(
                                    "rb-p2-ev2", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-156-p2", 1, 2, 3,
                                    unit_id=k2, unit_generation=1, group_slot=7, group_generation=1,
                                    observed_order=UnitOrderSpec(k2, "idle"),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )

                        saved = sess.to_dict()
                        self.assertEqual(saved["body"]["correlator"]["corr_seq"], 6)
                        self.assertEqual(saved["body"]["journal"]["max_entries"], max_journal_entries)
                        self.assertNotIn("rb-p2-c1", saved["body"]["correlator"]["seen_readback_ids"])
                        self.assertNotIn("rb-p2-c2", saved["body"]["correlator"]["seen_readback_ids"])

                        # Clean consecutive save/restore passes identically
                        restored = ha.ShadowBypassSession.from_json(sess.to_json())
                        restored = ha.ShadowBypassSession.from_json(restored.to_json())
                        self.assertEqual(restored.state_digest(), sess.state_digest())

                        if max_journal_entries == 2048:
                            self.assertEqual(
                                [r["correlation_id"] for r in saved["body"]["journal"]["readback_correlations"]],
                                ["corr-2-1", "corr-2-2", "corr-2-3", "corr-2-4", "corr-2-5", "corr-2-6"],
                            )

                            def _strip_c1(body: dict) -> None:
                                body["correlator"]["revoked_readback_ids"] = ["rb-p2-c2"]
                                del body["correlator"]["revoked_readback_links"]["rb-p2-c1"]
                                for c in body["correlator"]["commands"]:
                                    if c["command_id"] == bo1.command_id:
                                        c["revoked_readback_ids"] = ["rb-p2-c2"]

                            # Keep 6 logs, strip rb-p2-c1 -> REJECTED
                            with self.assertRaises(ValueError):
                                ha.ShadowBypassSession.from_dict(_reseal(saved, _strip_c1))

                            # EXACT P2: also delete corr-2-1 & corr-2-2, keep corr_seq=6 and 3..6, re-seal -> REJECTED!
                            with self.assertRaises(ValueError):
                                ha.ShadowBypassSession.from_dict(_reseal(
                                    saved,
                                    lambda b: (
                                        _strip_c1(b),
                                        b["journal"].__setitem__(
                                            "readback_correlations",
                                            b["journal"]["readback_correlations"][2:],
                                        ),
                                    ),
                                ))
                            # Middle / tail / duplicate / out-of-order / count mismatch -> ALL REJECTED!
                            with self.assertRaises(ValueError):
                                ha.ShadowBypassSession.from_dict(_reseal(
                                    saved, lambda b: b["journal"]["readback_correlations"].pop(2)
                                ))
                            with self.assertRaises(ValueError):
                                ha.ShadowBypassSession.from_dict(_reseal(
                                    saved, lambda b: b["journal"]["readback_correlations"].pop(-1)
                                ))
                            with self.assertRaises(ValueError):
                                ha.ShadowBypassSession.from_dict(_reseal(
                                    saved, lambda b: b["journal"]["readback_correlations"][3].__setitem__("correlation_id", "corr-2-3")
                                ))
                            with self.assertRaises(ValueError):
                                ha.ShadowBypassSession.from_dict(_reseal(
                                    saved, lambda b: b["correlator"].__setitem__("corr_seq", 7)
                                ))
                        else:
                            # Legal capacity eviction: retains [corr-2-3..6], rb-p2-c1 STILL permanently revoked!
                            self.assertEqual(
                                [r["correlation_id"] for r in saved["body"]["journal"]["readback_correlations"]],
                                ["corr-2-3", "corr-2-4", "corr-2-5", "corr-2-6"],
                            )
                            # Expanding max_entries on an evicted snapshot -> REJECTED!
                            with self.assertRaises(ValueError):
                                ha.ShadowBypassSession.from_dict(_reseal(
                                    saved, lambda b: b["journal"].__setitem__("max_entries", 2048)
                                ))

                        # Tick 4: Reuse evicted rb-p2-c1 -> still rejected, plus rollback special ID & reset roundtrip
                        world.step()
                        traj.append(world.checksum())
                        s4 = self.sur.snapshot_from_view(
                            "sur-156-p2", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=4,
                        )
                        r4 = restored.observe_step(
                            s4,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-p2-c1", ha.ReadbackSourceKind.REAL_HOST_READBACK,
                                    "sur-156-p2", 1, 2, 4,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    command_id=bo1.command_id,
                                    observed_order=UnitOrderSpec(k1, "move", point=(14.0, 8.0)),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )
                        self.assertEqual(r4.readback_correlations[0].status, ha.CorrelationStatus.UNKNOWN)
                        self.assertEqual(r4.readback_correlations[0].reason, "conflicting_duplicate_readback_id")
                        self.assertNotEqual(r4.readback_correlations[0].host_receipt_status, ReceiptStatus.ACCEPTED.value)

                        # Clock rollback special ID (corr-rb-2-2-rb-sur-rb) + reset_for_new_match roundtrip cleanly
                        s_rb = self.sur.snapshot_from_view(
                            "sur-156-p2", world.observe(2), self.rules,
                            unit_group_map={k1: 6, k2: 7}, tick_override=2,
                        )
                        r_rb = restored.observe_step(
                            s_rb,
                            extra_readbacks=(
                                ha.ReadbackEvidence(
                                    "rb-sur-rb", ha.ReadbackSourceKind.OFFLINE_SIMULATOR_OBSERVATION,
                                    "sur-156-p2", 1, 2, 2,
                                    unit_id=k1, unit_generation=1, group_slot=6, group_generation=1,
                                    observed_order=UnitOrderSpec(k1, "idle"),
                                ),
                            ),
                            auto_correlate_frame=False,
                        )
                        self.assertEqual(r_rb.readback_correlations[0].correlation_id, "corr-rb-2-2-rb-sur-rb")
                        self.assertEqual(
                            ha.ShadowBypassSession.from_json(restored.to_json()).state_digest(),
                            restored.state_digest(),
                        )
                        restored.reset_for_new_match("sur-156-p2-next")
                        self.assertEqual(
                            ha.ShadowBypassSession.from_json(restored.to_json()).state_digest(),
                            restored.state_digest(),
                        )
                        self.assertEqual(
                            sum(
                                1 for c in restored.journal.readback_correlations
                                if c["status"] == "proven_effective"
                            ),
                            0,
                        )
                        self.assertFalse(restored.capability_report.live_verified)
                        self.assertFalse(restored.capability_report.can_prove_real_execution)
                    else:
                        for _ in range(4):
                            world.step()
                            traj.append(world.checksum())
                    audit(world)
                    return {
                        "world": self.sur.world_state_fingerprint(world),
                        "orders": orders_log,
                        "trajectory": traj,
                    }

                self.assertEqual(_run_world(False), _run_world(True))


if __name__ == "__main__":
    unittest.main()
