"""Synthetic offline unit tests for composable weakness triage and policy freeze."""
from __future__ import annotations

from copy import deepcopy
import unittest

from training.apprentice import weakness as wk


def make_thresholds(**overrides) -> dict:
    base = dict(
        min_layouts=4,
        min_cases_per_layout=2,
        require_balanced_layouts=True,
        max_layout_imbalance_ratio=1.0,
        require_mirrors=True,
        mirror_tolerance=1e-9,
        max_mirror_mismatches=0,
        max_unexplained_diff=0.0,
        max_rejection_rate=0.02,
        max_execution_error_rate=0.0,
        min_weakness_gap=1.0,
        require_ci_excludes_zero=True,
        min_worse_layout_share=0.75,
        bootstrap_seed=17,
        bootstrap_draws=500,
        min_improvement=1.0,
        max_regression=0.0,
        max_rejection_delta=0.0,
        max_safety_degradation=dict(tc_received=0.0, spear_damage=0.0, never_fired=0.05),
    )
    base.update(overrides)
    return base


def make_declaration(
    skill: str = "L03",
    target: str = "retreat_under_tc_fire",
    *,
    environment: str = wk.ENV_UNCALIBRATED_SIM,
    split: str = "validation",
    primary_metric: str = "utility",
    metrics: dict | None = None,
    calibration_digest: str | None = None,
    requested_training_level: str | None = None,
    expected_layouts: list[str] | None = None,
    panel_digest: str | None = None,
    thresholds: dict | None = None,
) -> dict:
    metric_map = metrics or dict(
        utility="higher",
        tc_received="lower",
        spear_damage="lower",
        never_fired="lower",
    )
    rule_digest = f"{skill}-rule-sha"
    student_digest = f"{skill}-student-sha"
    teacher_digest = f"{skill}-teacher-sha"
    return dict(
        skill=skill,
        target=target,
        subject="student",
        executors=dict(
            rule=dict(id=f"{skill}-rule", digest=rule_digest),
            student=dict(id=f"{skill}-student", digest=student_digest),
            teacher=dict(id=f"{skill}-teacher", digest=teacher_digest),
        ),
        controls=dict(
            rule=dict(id=f"{skill}-rule", digest=rule_digest, kind="baseline"),
            sparring=dict(id=f"{skill}-sparring", digest=f"{skill}-sparring-sha", kind="opponent"),
        ),
        scope=dict(
            environment=environment,
            split=split,
            primary_metric=primary_metric,
            metrics=metric_map,
            reference_controls=["rule", "sparring"],
            expected_layouts=expected_layouts,
            calibration_digest=calibration_digest,
            requested_training_level=requested_training_level,
            panel_digest=panel_digest,
        ),
        thresholds=thresholds if thresholds is not None else make_thresholds(),
    )


def make_row(
    layout: str,
    case: str,
    reverse: bool,
    policy: str,
    *,
    utility: float = 0.0,
    tc_received: float = 2.0,
    spear_damage: float = 4.0,
    never_fired: float = 0.1,
    split: str = "validation",
    environment: str = wk.ENV_UNCALIBRATED_SIM,
    evidence_kind: str = "execution",
    orders_issued: int = 20,
    orders_rejected: int = 0,
    execution_errors: int = 0,
    executable: bool = True,
    unexplained_diff: float = 0.0,
    layout_digest: str | None = None,
    policy_digest: str | None = None,
    no_threat: bool = False,
    teacher_disconnected: bool = True,
) -> dict:
    return dict(
        layout=layout,
        case=case,
        reverse=reverse,
        policy=policy,
        split=split,
        environment=environment,
        evidence_kind=evidence_kind,
        metrics=dict(
            utility=utility,
            tc_received=tc_received,
            spear_damage=spear_damage,
            never_fired=never_fired,
        ),
        execution=dict(
            orders_issued=orders_issued,
            orders_rejected=orders_rejected,
            execution_errors=execution_errors,
            executable=executable,
            unexplained_diff=unexplained_diff,
        ),
        layout_digest=layout_digest or f"ld-{layout}",
        policy_digest=policy_digest,
        no_threat=no_threat,
        teacher_disconnected=teacher_disconnected,
    )


def build_paired_rows(
    layouts: list[str],
    cases_per_layout: int,
    policy_values: dict[str, dict],
    *,
    environment: str = wk.ENV_UNCALIBRATED_SIM,
    split: str = "validation",
    evidence_kind: str = "execution",
    no_threat: bool = False,
) -> list[dict]:
    rows = []
    for idx, layout in enumerate(layouts):
        for c in range(cases_per_layout):
            case = f"c{c}"
            for rev in (False, True):
                for policy, cfg in policy_values.items():
                    jitter = 0.1 * idx + 0.01 * c
                    rows.append(
                        make_row(
                            layout,
                            case,
                            rev,
                            policy,
                            utility=cfg.get("utility", 0.0) + jitter,
                            tc_received=cfg.get("tc_received", 2.0),
                            spear_damage=cfg.get("spear_damage", 4.0),
                            never_fired=cfg.get("never_fired", 0.1),
                            split=split,
                            environment=environment,
                            evidence_kind=evidence_kind,
                            orders_issued=cfg.get("orders_issued", 20),
                            orders_rejected=cfg.get("orders_rejected", 0),
                            execution_errors=cfg.get("execution_errors", 0),
                            executable=cfg.get("executable", True),
                            unexplained_diff=cfg.get("unexplained_diff", 0.0),
                            policy_digest=cfg.get("policy_digest"),
                            no_threat=no_threat,
                            teacher_disconnected=cfg.get("teacher_disconnected", True),
                        )
                    )
    return rows


def snapshot_from_plan(plan: dict) -> dict:
    return {
        skill: dict(
            executors=deepcopy(info["executors"]),
            controls=deepcopy(info["controls"]),
        )
        for skill, info in plan["skills"].items()
    }


class WeaknessTriageTests(unittest.TestCase):
    def test_four_verdicts_and_governance_flags(self):
        layouts = ["v1", "v2", "v3", "v4"]
        # 1. Stable skill -> keep (frozen)
        keep_decl = make_declaration("E02", "worker_rebalance")
        keep_rows = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(utility=5.0),
                rule=dict(utility=4.8),
                sparring=dict(utility=5.2),
            ),
        )
        keep_res = wk.assess_skill(keep_decl, keep_rows)
        self.assertEqual(keep_res["verdict"], wk.VERDICT_KEEP)
        self.assertEqual(keep_res["training_level"], wk.LEVEL_NONE)
        self.assertFalse(keep_res["eligible_for_training"])
        self.assertEqual(keep_res["freeze_status"], "frozen")
        self.assertFalse(keep_res["governance"]["auto_train"])
        self.assertFalse(keep_res["governance"]["auto_deploy"])
        self.assertFalse(keep_res["governance"]["certified_real_game"])

        # 2. Clear weakness -> optimize at offline_sim_research level
        weak_decl = make_declaration("L03", "retreat_under_tc_fire")
        weak_rows = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(utility=-9.0),
                rule=dict(utility=-6.0),
                sparring=dict(utility=-5.0),
            ),
        )
        weak_res = wk.assess_skill(weak_decl, weak_rows)
        self.assertEqual(weak_res["verdict"], wk.VERDICT_OPTIMIZE)
        self.assertEqual(weak_res["training_level"], wk.LEVEL_OFFLINE_SIM)
        self.assertTrue(weak_res["eligible_for_training"])
        self.assertEqual(weak_res["weak_against"], ["rule", "sparring"])

        # 3. Imitation hits instead of execution -> missing_evidence
        imit_rows = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(utility=-9.0),
                rule=dict(utility=-6.0),
                sparring=dict(utility=-5.0),
            ),
            evidence_kind="imitation_hit",
        )
        imit_res = wk.assess_skill(weak_decl, imit_rows)
        self.assertEqual(imit_res["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("imitation_only_not_execution", imit_res["evidence_issues"])
        self.assertEqual(imit_res["training_level"], wk.LEVEL_NONE)

        # 4. High rejection rate / non-executable action -> fix_execution even if weak
        bad_exec_rows = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(utility=-12.0, orders_issued=20, orders_rejected=3),
                rule=dict(utility=-6.0),
                sparring=dict(utility=-5.0),
            ),
        )
        exec_res = wk.assess_skill(weak_decl, bad_exec_rows)
        self.assertEqual(exec_res["verdict"], wk.VERDICT_FIX_EXECUTION)
        self.assertIn("excessive_order_rejection", exec_res["execution_issues"])
        self.assertEqual(exec_res["training_level"], wk.LEVEL_NONE)

        non_exec_rows = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(utility=-12.0, executable=False),
                rule=dict(utility=-6.0),
                sparring=dict(utility=-5.0),
            ),
        )
        non_exec_res = wk.assess_skill(weak_decl, non_exec_rows)
        self.assertEqual(non_exec_res["verdict"], wk.VERDICT_FIX_EXECUTION)
        self.assertIn("action_not_executable", non_exec_res["execution_issues"])

    def test_environment_separation_sim_vs_real_game(self):
        layouts = ["r1", "r2", "r3", "r4"]
        # Uncalibrated sim requesting real-game training must be blocked.
        mismatch_decl = make_declaration(
            "L03",
            environment=wk.ENV_UNCALIBRATED_SIM,
            requested_training_level=wk.LEVEL_REAL_GAME,
        )
        rows_sim = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-8.0), rule=dict(utility=-3.0), sparring=dict(utility=-2.0)),
            environment=wk.ENV_UNCALIBRATED_SIM,
        )
        res = wk.assess_skill(mismatch_decl, rows_sim)
        self.assertEqual(res["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("training_level_exceeds_environment", res["evidence_issues"])

        # Calibrated sim without calibration_digest is blocked; with digest enters calibrated tier.
        cal_missing = make_declaration("L03", environment=wk.ENV_CALIBRATED_SIM)
        rows_cal = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-8.0), rule=dict(utility=-3.0), sparring=dict(utility=-2.0)),
            environment=wk.ENV_CALIBRATED_SIM,
        )
        self.assertIn(
            "missing_calibration_digest",
            wk.assess_skill(cal_missing, rows_cal)["evidence_issues"],
        )
        cal_ok = make_declaration(
            "L03", environment=wk.ENV_CALIBRATED_SIM, calibration_digest="cal-v1-sha"
        )
        cal_res = wk.assess_skill(cal_ok, rows_cal)
        self.assertEqual(cal_res["verdict"], wk.VERDICT_OPTIMIZE)
        self.assertEqual(cal_res["training_level"], wk.LEVEL_CALIBRATED_SIM)
        self.assertFalse(cal_res["governance"]["certified_real_game"])

        # Real-game evidence enters real_game_training (still governance only).
        rg_decl = make_declaration("L03", environment=wk.ENV_REAL_GAME)
        rows_rg = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-8.0), rule=dict(utility=-3.0), sparring=dict(utility=-2.0)),
            environment=wk.ENV_REAL_GAME,
        )
        rg_res = wk.assess_skill(rg_decl, rows_rg)
        self.assertEqual(rg_res["verdict"], wk.VERDICT_OPTIMIZE)
        self.assertEqual(rg_res["training_level"], wk.LEVEL_REAL_GAME)
        self.assertFalse(rg_res["governance"]["auto_train"])

        # Mixing uncalibrated sim and real_game rows in one skill is rejected.
        mixed = list(rows_rg)
        mixed[0] = dict(mixed[0], environment=wk.ENV_UNCALIBRATED_SIM)
        mix_res = wk.assess_skill(rg_decl, mixed)
        self.assertEqual(mix_res["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("mixed_environments", mix_res["evidence_issues"])

    def test_imbalance_detection_and_equal_layout_weighting(self):
        # Layout L1 has 12 weak cases (-10 vs 0); L2, L3, L4 each have 2 strong cases (+2 vs 0).
        # Naive case-weighted average would be negative (-3.78), falsely claiming weakness.
        # Equal layout weighting gives (-10 + 2 + 2 + 2) / 4 = -1.0, and only 1/4 layouts worse!
        rows = []
        rows.extend(
            build_paired_rows(
                ["L1"],
                12,
                dict(student=dict(utility=-10.0), rule=dict(utility=0.0), sparring=dict(utility=0.0)),
            )
        )
        rows.extend(
            build_paired_rows(
                ["L2", "L3", "L4"],
                2,
                dict(student=dict(utility=2.0), rule=dict(utility=0.0), sparring=dict(utility=0.0)),
            )
        )

        strict_decl = make_declaration(
            "L03", thresholds=make_thresholds(require_balanced_layouts=True)
        )
        strict_res = wk.assess_skill(strict_decl, rows)
        self.assertEqual(strict_res["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("layout_imbalance", strict_res["evidence_issues"])
        self.assertEqual(strict_res["comparisons"]["rule"]["imbalance_ratio"], 6.0)

        relaxed_decl = make_declaration(
            "L03",
            thresholds=make_thresholds(
                require_balanced_layouts=False,
                require_ci_excludes_zero=False,
                min_worse_layout_share=0.5,
            ),
        )
        relaxed_res = wk.assess_skill(relaxed_decl, rows)
        self.assertEqual(relaxed_res["verdict"], wk.VERDICT_KEEP)
        self.assertEqual(relaxed_res["comparisons"]["rule"]["metrics"]["utility"]["layouts_worse"], 1)
        self.assertEqual(relaxed_res["comparisons"]["rule"]["metrics"]["utility"]["layouts_better"], 3)

        # Unpaired records (missing a control row) are rejected as missing_evidence.
        unpaired = [r for r in rows if not (r["layout"] == "L2" and r["policy"] == "rule" and r["case"] == "c0")]
        unpaired_res = wk.assess_skill(relaxed_decl, unpaired)
        self.assertEqual(unpaired_res["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("unpaired_records", unpaired_res["evidence_issues"])

    def test_mirrors_duplicates_and_layout_aliases(self):
        layouts = ["m1", "m2", "m3", "m4"]
        decl = make_declaration("L03")
        base_rows = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-8.0), rule=dict(utility=-4.0), sparring=dict(utility=-3.0)),
        )

        # 1. Missing mirror direction
        missing_mirror = [r for r in base_rows if not (r["layout"] == "m1" and r["case"] == "c0" and r["reverse"])]
        res_mm = wk.assess_skill(decl, missing_mirror)
        self.assertEqual(res_mm["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("missing_mirror_direction", res_mm["evidence_issues"])

        # 2. Exact duplicate row padding
        dup_rows = list(base_rows) + [deepcopy(base_rows[0])]
        res_dup = wk.assess_skill(decl, dup_rows)
        self.assertEqual(res_dup["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("duplicate_records", res_dup["evidence_issues"])
        self.assertEqual(res_dup["evidence_meta"]["duplicate_exact_count"], 1)

        # 3. Conflicting duplicate row (unexplained non-determinism on identical key)
        conflict = deepcopy(base_rows[0])
        conflict["metrics"]["utility"] += 3.5
        res_conf = wk.assess_skill(decl, list(base_rows) + [conflict])
        self.assertEqual(res_conf["verdict"], wk.VERDICT_FIX_EXECUTION)
        self.assertIn("conflicting_duplicate_records", res_conf["execution_issues"])
        self.assertEqual(res_conf["evidence_meta"]["duplicate_conflict_count"], 1)

        # 4. Renamed layout copy sharing the exact same layout_digest
        aliased = deepcopy(base_rows)
        for r in aliased:
            if r["layout"] == "m4":
                r["layout_digest"] = "ld-m1"
        res_alias = wk.assess_skill(decl, aliased)
        self.assertEqual(res_alias["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("duplicate_layout_alias", res_alias["evidence_issues"])

        # 5. Mirror directions collapse into one case, never inflating layout_count.
        two_layouts = build_paired_rows(
            ["m1", "m2"],
            2,
            dict(student=dict(utility=-8.0), rule=dict(utility=-4.0), sparring=dict(utility=-3.0)),
        )
        res_two = wk.assess_skill(decl, two_layouts)
        self.assertEqual(res_two["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("insufficient_layouts", res_two["evidence_issues"])
        self.assertEqual(res_two["comparisons"]["rule"]["layout_count"], 2)

    def test_unexplained_discrepancies_block_optimization(self):
        layouts = ["u1", "u2", "u3", "u4"]
        decl = make_declaration("L03")
        rows = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-9.0), rule=dict(utility=-4.0), sparring=dict(utility=-3.0)),
        )

        # 1. Mirror asymmetry on one case
        asym = deepcopy(rows)
        for r in asym:
            if r["layout"] == "u1" and r["case"] == "c0" and r["policy"] == "student" and r["reverse"]:
                r["metrics"]["utility"] += 0.25
        res_asym = wk.assess_skill(decl, asym)
        self.assertEqual(res_asym["verdict"], wk.VERDICT_FIX_EXECUTION)
        self.assertIn("unexplained_mirror_asymmetry", res_asym["execution_issues"])

        # 2. Replay unexplained discrepancy on subject or control
        replay_bad = deepcopy(rows)
        replay_bad[0]["execution"]["unexplained_diff"] = 0.05
        res_rep = wk.assess_skill(decl, replay_bad)
        self.assertEqual(res_rep["verdict"], wk.VERDICT_FIX_EXECUTION)
        self.assertIn("unexplained_replay_discrepancy", res_rep["execution_issues"])

        # 3. Policy digest mismatch between evidence and declaration
        digest_bad = deepcopy(rows)
        digest_bad[0]["policy_digest"] = "wrong-digest"
        res_dig = wk.assess_skill(decl, digest_bad)
        self.assertEqual(res_dig["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("policy_digest_mismatch", res_dig["evidence_issues"])

    def test_final_split_cannot_retroactively_select_training(self):
        layouts = ["f1", "f2", "f3", "f4"]
        # Direct final split in declaration or rows is forbidden for selection.
        final_decl = make_declaration("L03", split="final")
        final_rows = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-9.0), rule=dict(utility=-4.0), sparring=dict(utility=-3.0)),
            split="final",
        )
        res_final = wk.assess_skill(final_decl, final_rows)
        self.assertEqual(res_final["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("final_split_forbidden_for_selection", res_final["evidence_issues"])

        # Valid selection -> one-shot final verification emits final_exposures receipt.
        val_decl = make_declaration("L03", panel_digest="panel-v1")
        val_rows = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-9.0), rule=dict(utility=-4.0), sparring=dict(utility=-3.0)),
            split="validation",
        )
        plan = wk.select_candidates([val_decl], {"L03": val_rows})
        self.assertIn("L03", plan["trainable_targets"])

        snap = snapshot_from_plan(plan)
        snap["L03"]["executors"]["student"]["digest"] = "L03-cand-sha"
        proposal = dict(
            candidate_id="cand-L03",
            plan_digest=plan["plan_digest"],
            target_skills=["L03"],
            target_items={"L03": "retreat_under_tc_fire"},
            training_level=wk.LEVEL_OFFLINE_SIM,
            skills_snapshot=snap,
        )
        cand_final_rows = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(utility=-9.0, policy_digest="L03-student-sha"),
                **{"cand-L03": dict(utility=-2.0, policy_digest="L03-cand-sha")},
            ),
            split="final",
        )
        ver = wk.verify_candidate(plan, proposal, {"L03": cand_final_rows}, split="final")
        self.assertTrue(ver["approved"])
        self.assertEqual(len(ver["final_exposures"]), 1)

        # Feeding that final exposure receipt back blocks retroactive selection on same metric & panel!
        retro = wk.select_candidates(
            [val_decl], {"L03": val_rows}, final_exposures=ver["final_exposures"]
        )
        self.assertNotIn("L03", retro["trainable_targets"])
        self.assertIn("final_metric_retroactive_selection", retro["skills"]["L03"]["reasons"])

        # Switching to a newly registered independent panel is permitted.
        fresh_panel_decl = make_declaration("L03", panel_digest="panel-v2")
        fresh = wk.select_candidates(
            [fresh_panel_decl], {"L03": val_rows}, final_exposures=ver["final_exposures"]
        )
        self.assertIn("L03", fresh["trainable_targets"])

    def test_multi_seed_determinism_and_validation_errors(self):
        layouts = ["s1", "s2", "s3", "s4"]
        rows = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-8.0), rule=dict(utility=-4.0), sparring=dict(utility=-3.0)),
        )
        a1 = wk.assess_skill(make_declaration("L03", thresholds=make_thresholds(bootstrap_seed=17)), rows)
        a2 = wk.assess_skill(make_declaration("L03", thresholds=make_thresholds(bootstrap_seed=17)), rows)
        self.assertEqual(a1["assessment_digest"], a2["assessment_digest"])
        for seed in (17, 29, 41, 79):
            res = wk.assess_skill(
                make_declaration("L03", thresholds=make_thresholds(bootstrap_seed=seed)), rows
            )
            self.assertEqual(res["verdict"], wk.VERDICT_OPTIMIZE)
            self.assertGreater(res["comparisons"]["rule"]["metrics"]["utility"]["weakness_ci95"][0], 0.0)

        with self.assertRaises(ValueError):
            wk.validate_declaration(
                make_declaration("L03", thresholds=make_thresholds(min_layouts=1, require_ci_excludes_zero=True))
            )
        bad_row = make_row("s1", "c0", False, "student", orders_issued=2, orders_rejected=3)
        with self.assertRaises(ValueError):
            wk.assess_skill(make_declaration("L03"), [bad_row])

    def test_lower_is_better_metric_absent_teacher_and_opponent_only_weakness(self):
        layouts = ["t1", "t2", "t3", "t4"]
        decl = make_declaration(
            "E01",
            "reduce_tc_idle",
            primary_metric="tc_received",
        )
        decl["executors"]["teacher"] = None
        # Subject beats baseline rule (6.0 vs 7.0, lower is better) but is clearly worse than opponent (2.0).
        rows = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(tc_received=6.0),
                rule=dict(tc_received=7.0),
                sparring=dict(tc_received=2.0),
            ),
        )
        res = wk.assess_skill(decl, rows)
        self.assertEqual(res["verdict"], wk.VERDICT_OPTIMIZE)
        self.assertEqual(res["weak_against"], ["sparring"])
        self.assertGreater(res["comparisons"]["sparring"]["metrics"]["tc_received"]["weakness_gap"], 3.9)

        # Teacher still connected during rollout -> not standalone execution -> missing_evidence.
        connected = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(tc_received=6.0, teacher_disconnected=False),
                rule=dict(tc_received=7.0),
                sparring=dict(tc_received=2.0),
            ),
        )
        res_conn = wk.assess_skill(decl, connected)
        self.assertEqual(res_conn["verdict"], wk.VERDICT_MISSING_EVIDENCE)
        self.assertIn("teacher_still_connected", res_conn["evidence_issues"])

        # Setting subject to an absent (None) executor raises ValueError.
        bad_decl = deepcopy(decl)
        bad_decl["subject"] = "teacher"
        with self.assertRaises(ValueError):
            wk.validate_declaration(bad_decl)

    def test_rejected_final_verification_still_records_final_exposure(self):
        layouts = ["x1", "x2", "x3", "x4"]
        decl = make_declaration("L03", panel_digest="final-panel-99")
        val_rows = build_paired_rows(
            layouts,
            2,
            dict(student=dict(utility=-9.0), rule=dict(utility=-4.0), sparring=dict(utility=-3.0)),
        )
        plan = wk.select_candidates([decl], {"L03": val_rows})
        snap = snapshot_from_plan(plan)
        snap["L03"]["executors"]["student"]["digest"] = "cand-fail-sha"
        proposal = dict(
            candidate_id="cand-fail",
            plan_digest=plan["plan_digest"],
            target_skills=["L03"],
            target_items={"L03": "retreat_under_tc_fire"},
            training_level=wk.LEVEL_OFFLINE_SIM,
            skills_snapshot=snap,
        )
        # Fails safety on final split (tc_received jumps from 3.0 to 9.0), yet exposure is still recorded!
        final_rows = build_paired_rows(
            layouts,
            2,
            dict(
                student=dict(utility=-9.0, tc_received=3.0),
                **{"cand-fail": dict(utility=5.0, tc_received=9.0)},
            ),
            split="final",
        )
        ver = wk.verify_candidate(plan, proposal, {"L03": final_rows}, split="final")
        self.assertFalse(ver["approved"])
        self.assertEqual(len(ver["final_exposures"]), 1)
        retro = wk.select_candidates([decl], {"L03": val_rows}, final_exposures=ver["final_exposures"])
        self.assertNotIn("L03", retro["trainable_targets"])
        self.assertIn("final_metric_retroactive_selection", retro["skills"]["L03"]["reasons"])

    def test_proposal_stale_plan_digest_missing_snapshot_and_target_item_mismatch(self):
        layouts = ["p1", "p2", "p3", "p4"]
        d1 = make_declaration("L03", "retreat_under_tc_fire")
        d2 = make_declaration("E02", "worker_rebalance")
        r1 = build_paired_rows(
            layouts, 2, dict(student=dict(utility=-9.0), rule=dict(utility=-4.0), sparring=dict(utility=-3.0))
        )
        r2 = build_paired_rows(
            layouts, 2, dict(student=dict(utility=5.0), rule=dict(utility=5.0), sparring=dict(utility=5.0))
        )
        plan = wk.select_candidates([d1, d2], {"L03": r1, "E02": r2})
        snap = snapshot_from_plan(plan)
        snap["L03"]["executors"]["student"]["digest"] = "cand-sha"
        bad_snap = dict(L03=snap["L03"], EXTRA=snap["E02"])
        proposal = dict(
            candidate_id="cand-bad",
            plan_digest="stale-plan-digest",
            target_skills=["L03"],
            target_items={"L03": "wrong_target_item"},
            training_level=wk.LEVEL_OFFLINE_SIM,
            skills_snapshot=bad_snap,
        )
        ev = dict(
            L03=build_paired_rows(layouts, 2, dict(student=dict(utility=-9.0), **{"cand-bad": dict(utility=-1.0)})),
            E02=build_paired_rows(layouts, 2, dict(student=dict(utility=5.0), **{"cand-bad": dict(utility=5.0)})),
        )
        ver = wk.verify_candidate(plan, proposal, ev)
        self.assertFalse(ver["approved"])
        reasons = ver["checks"]["freeze_integrity"]["reasons"]
        self.assertIn("plan_digest_mismatch", reasons)
        self.assertIn("target_item_mismatch:L03", reasons)
        self.assertIn("missing_skill_snapshot:E02", reasons)
        self.assertIn("undeclared_skill_snapshot:EXTRA", reasons)


class ComposableFreezeAndCandidateVerifyTests(unittest.TestCase):
    def setUp(self):
        self.layouts = ["v1", "v2", "v3", "v4"]
        self.decl_l03 = make_declaration("L03", "retreat_under_tc_fire")
        self.decl_e02 = make_declaration("E02", "worker_rebalance")
        self.decl_n04 = make_declaration("N04", "dock_blockade_breakout")

        self.rows_l03 = build_paired_rows(
            self.layouts,
            2,
            dict(student=dict(utility=-9.0), rule=dict(utility=-5.0), sparring=dict(utility=-4.0)),
        )
        self.rows_e02 = build_paired_rows(
            self.layouts,
            2,
            dict(student=dict(utility=5.0), rule=dict(utility=4.9), sparring=dict(utility=5.1)),
        )
        # N04 has missing evidence -> blocked skill.
        plan_cav = wk.select_candidates([self.decl_l03], {"L03": self.rows_l03})
        plan_eco = wk.select_candidates([self.decl_e02, self.decl_n04], {"E02": self.rows_e02})
        self.plan = wk.compose_plans([plan_cav, plan_eco])

    def _clean_proposal(self, candidate_id: str = "cand-L03-v1") -> dict:
        snap = snapshot_from_plan(self.plan)
        snap["L03"]["executors"]["student"]["digest"] = "L03-cand-v1-sha"
        return dict(
            candidate_id=candidate_id,
            plan_digest=self.plan["plan_digest"],
            target_skills=["L03"],
            target_items={"L03": "retreat_under_tc_fire"},
            training_level=wk.LEVEL_OFFLINE_SIM,
            skills_snapshot=snap,
        )

    def _clean_evidence(self, candidate_id: str = "cand-L03-v1") -> dict:
        return dict(
            L03=build_paired_rows(
                self.layouts,
                2,
                dict(
                    student=dict(utility=-9.0, tc_received=5.0, spear_damage=4.0, never_fired=0.2),
                    **{
                        candidate_id: dict(
                            utility=-2.0, tc_received=3.0, spear_damage=3.0, never_fired=0.22
                        )
                    },
                ),
            ),
            E02=build_paired_rows(
                self.layouts,
                2,
                dict(
                    student=dict(utility=5.0, tc_received=0.0, spear_damage=0.0, never_fired=0.0),
                    **{
                        candidate_id: dict(
                            utility=5.0, tc_received=0.0, spear_damage=0.0, never_fired=0.0
                        )
                    },
                ),
            ),
        )

    def test_plan_composition_and_tamper_detection(self):
        self.assertEqual(sorted(self.plan["trainable_targets"]), ["L03"])
        self.assertEqual(sorted(self.plan["frozen_skills"]), ["E02"])
        self.assertEqual(sorted(self.plan["blocked_skills"]), ["N04"])
        self.assertEqual(len(self.plan["source_plans"]), 2)

        # Overlapping skills across plans rejected
        with self.assertRaises(ValueError):
            wk.compose_plans([self.plan, self.plan])

        # Tampered plan digest rejected
        tampered = deepcopy(self.plan)
        tampered["frozen_skills"]["E02"]["executors"]["student"]["digest"] = "drifted"
        with self.assertRaises(ValueError):
            wk.compose_plans([tampered])
        with self.assertRaises(ValueError):
            wk.verify_candidate(tampered, self._clean_proposal(), self._clean_evidence())

        # Conflicting shared control digest across skills rejected
        d1 = make_declaration("A01")
        d2 = make_declaration("A02")
        d1["controls"]["sparring"] = dict(id="shared-opp", digest="sha-1", kind="opponent")
        d2["controls"]["sparring"] = dict(id="shared-opp", digest="sha-2", kind="opponent")
        with self.assertRaises(ValueError):
            wk.select_candidates([d1, d2], {"A01": self.rows_e02, "A02": self.rows_e02})

    def test_clean_candidate_passes_without_auto_deploy(self):
        proposal = self._clean_proposal()
        evidence = self._clean_evidence()
        ver = wk.verify_candidate(self.plan, proposal, evidence)
        self.assertTrue(ver["approved"])
        self.assertFalse(ver["rollback"]["required"])
        self.assertEqual(ver["rollback"]["triggers"], [])
        self.assertFalse(ver["governance"]["auto_deploy"])
        self.assertFalse(ver["governance"]["certified_real_game"])

    def test_freeze_drift_and_touching_frozen_items_rejected(self):
        evidence = self._clean_evidence()

        # 1. Explicitly targeting a frozen skill
        p_frozen = self._clean_proposal()
        p_frozen["target_skills"] = ["L03", "E02"]
        p_frozen["target_items"]["E02"] = "worker_rebalance"
        v1 = wk.verify_candidate(self.plan, p_frozen, evidence)
        self.assertFalse(v1["approved"])
        self.assertFalse(v1["checks"]["freeze_integrity"]["passed"])
        self.assertIn("touched_frozen_skill:E02", v1["checks"]["freeze_integrity"]["reasons"])
        self.assertTrue(v1["rollback"]["required"])

        # 2. Explicitly targeting a blocked skill
        p_blocked = self._clean_proposal()
        p_blocked["target_skills"] = ["N04"]
        p_blocked["target_items"] = {"N04": "dock_blockade_breakout"}
        v2 = wk.verify_candidate(self.plan, p_blocked, evidence)
        self.assertFalse(v2["approved"])
        self.assertIn("touched_blocked_skill:N04", v2["checks"]["freeze_integrity"]["reasons"])

        # 3. Silent drift in a frozen skill's executor digest
        p_drift = self._clean_proposal()
        p_drift["skills_snapshot"]["E02"]["executors"]["student"]["digest"] = "silent-edit-sha"
        v3 = wk.verify_candidate(self.plan, p_drift, evidence)
        self.assertFalse(v3["approved"])
        self.assertIn("frozen_skill_drift:E02", v3["checks"]["freeze_integrity"]["reasons"])

        # 4. Silent drift in a frozen control digest
        p_ctrl = self._clean_proposal()
        p_ctrl["skills_snapshot"]["L03"]["controls"]["sparring"]["digest"] = "mutated-control"
        v4 = wk.verify_candidate(self.plan, p_ctrl, evidence)
        self.assertFalse(v4["approved"])
        self.assertIn("frozen_control_drift:L03", v4["checks"]["freeze_integrity"]["reasons"])

        # 5. Silent drift in non-subject executor (rule) on trainable skill
        p_rule = self._clean_proposal()
        p_rule["skills_snapshot"]["L03"]["executors"]["rule"]["digest"] = "mutated-rule"
        v5 = wk.verify_candidate(self.plan, p_rule, evidence)
        self.assertFalse(v5["approved"])
        self.assertIn("frozen_executor_drift:L03", v5["checks"]["freeze_integrity"]["reasons"])

        # 6. Escalating uncalibrated-sim target to real_game_training rejected
        p_level = self._clean_proposal()
        p_level["training_level"] = wk.LEVEL_REAL_GAME
        v6 = wk.verify_candidate(self.plan, p_level, evidence)
        self.assertFalse(v6["approved"])
        self.assertIn("training_level_mismatch:L03", v6["checks"]["freeze_integrity"]["reasons"])

    def test_improving_target_that_harms_other_skill_triggers_rollback(self):
        proposal = self._clean_proposal()
        evidence = self._clean_evidence()
        # L03 improves massively (+7.0), while frozen E02 degrades (-1.5)!
        evidence["E02"] = build_paired_rows(
            self.layouts,
            2,
            dict(
                student=dict(utility=5.0, tc_received=0.0, spear_damage=0.0, never_fired=0.0),
                **{
                    "cand-L03-v1": dict(
                        utility=3.5, tc_received=0.0, spear_damage=0.0, never_fired=0.0
                    )
                },
            ),
        )
        ver = wk.verify_candidate(self.plan, proposal, evidence)
        self.assertFalse(ver["approved"])
        self.assertTrue(ver["checks"]["freeze_integrity"]["passed"])
        self.assertTrue(ver["checks"]["target_improvement"]["passed"])
        self.assertFalse(ver["checks"]["cross_skill_regression"]["passed"])
        self.assertEqual(
            ver["checks"]["cross_skill_regression"]["violations"][0]["reason"],
            "cross_skill_regression",
        )
        self.assertEqual(ver["checks"]["cross_skill_regression"]["violations"][0]["skill"], "E02")
        self.assertTrue(ver["rollback"]["required"])
        self.assertIn("cross_skill_regression", ver["rollback"]["triggers"])
        self.assertEqual(
            ver["rollback"]["restore_to"]["L03"]["executors"]["student"]["digest"],
            "L03-student-sha",
        )

        # Missing cross-skill evidence for frozen E02 also fails independently.
        missing_cross = wk.verify_candidate(self.plan, proposal, {"L03": evidence["L03"]})
        self.assertFalse(missing_cross["approved"])
        self.assertEqual(
            missing_cross["checks"]["cross_skill_regression"]["violations"][0]["reason"],
            "missing_cross_skill_evidence",
        )

    def test_independent_preservation_of_rejection_safety_and_no_threat_degradation(self):
        proposal = self._clean_proposal()
        # Candidate gains +15 utility (huge primary gain!) BUT simultaneously:
        # 1) increases order rejections, 2) increases TC damage (safety degradation),
        # 3) causes false alarms on no-threat scenarios, 4) has unexplained replay diff!
        evidence = self._clean_evidence()
        evidence["L03"] = build_paired_rows(
            self.layouts,
            2,
            dict(
                student=dict(
                    utility=-9.0, tc_received=3.0, spear_damage=4.0, never_fired=0.2,
                    orders_issued=20, orders_rejected=0,
                ),
                **{
                    "cand-L03-v1": dict(
                        utility=6.0, tc_received=8.0, spear_damage=4.0, never_fired=0.2,
                        orders_issued=20, orders_rejected=2, unexplained_diff=0.1,
                    )
                },
            ),
        )
        no_threat = dict(
            L03=build_paired_rows(
                ["nt1", "nt2"],
                1,
                dict(
                    student=dict(utility=2.0, tc_received=0.0, spear_damage=0.0, never_fired=0.0),
                    **{
                        "cand-L03-v1": dict(
                            utility=1.0, tc_received=0.0, spear_damage=0.0, never_fired=0.4
                        )
                    },
                ),
                no_threat=True,
            )
        )
        ver = wk.verify_candidate(
            self.plan,
            proposal,
            evidence,
            verify_thresholds={"L03": dict(max_no_threat_degradation=dict(never_fired=0.05))},
            no_threat_evidence=no_threat,
        )
        self.assertFalse(ver["approved"])
        # Primary gain passed, yet every guardrail is independently evaluated and preserved!
        self.assertTrue(ver["checks"]["target_improvement"]["passed"])
        self.assertFalse(ver["checks"]["order_rejection"]["passed"])
        self.assertFalse(ver["checks"]["safety_degradation"]["passed"])
        self.assertFalse(ver["checks"]["evidence_integrity"]["passed"])

        safety_contexts = {v["context"] for v in ver["checks"]["safety_degradation"]["violations"]}
        self.assertEqual(safety_contexts, {"overall", "no_threat"})
        self.assertTrue(ver["rollback"]["required"])
        self.assertEqual(
            set(ver["rollback"]["triggers"]),
            {"evidence_integrity", "order_rejection", "safety_degradation"},
        )

    def test_inline_no_threat_rows_and_unpaired_no_threat_caught(self):
        proposal = self._clean_proposal()
        evidence = self._clean_evidence()
        # Mark one layout's rows as inline no_threat=True and degrade never_fired on it.
        for r in evidence["L03"]:
            if r["layout"] == "v4":
                r["no_threat"] = True
                if r["policy"] == "cand-L03-v1":
                    r["metrics"]["never_fired"] = 0.6
        ver = wk.verify_candidate(
            self.plan,
            proposal,
            evidence,
            verify_thresholds={"L03": dict(max_no_threat_degradation=dict(never_fired=0.05))},
        )
        self.assertFalse(ver["approved"])
        self.assertFalse(ver["checks"]["safety_degradation"]["passed"])
        self.assertTrue(
            any(
                v["context"] == "no_threat" and v["reason"] == "no_threat_safety_degradation"
                for v in ver["checks"]["safety_degradation"]["violations"]
            )
        )


if __name__ == "__main__":
    unittest.main()
