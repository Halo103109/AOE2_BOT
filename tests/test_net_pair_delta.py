"""Unit tests for tools.net_pair_delta."""

from __future__ import annotations

import copy
import json
import math
import random
from types import MappingProxyType
import unittest

from tools.net_pair_delta import (
    CI_LEVEL,
    CI_METHOD,
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    DELTA_CONVENTION,
    MAIN_ANALYSIS_SCOPE,
    SCHEMA,
    summarize,
)


def _row(
    block: object,
    arm: object,
    cluster: object,
    mode: object,
    outcome: object,
    utility: object,
    opportunities: object,
    changes: object,
    **extra: object,
) -> dict[str, object]:
    rec: dict[str, object] = {
        "block": block,
        "arm": arm,
        "cluster": cluster,
        "mode": mode,
        "outcome": outcome,
        "utility": utility,
        "opportunities": opportunities,
        "changes": changes,
    }
    rec.update(extra)
    return rec


def _pair(
    block: str,
    cluster: str,
    mode: str,
    *,
    ref_outcome: int | float,
    cand_outcome: int | float,
    ref_utility: int | float,
    cand_utility: int | float,
    ref_opp: int = 10,
    cand_opp: int = 10,
    cand_changes: int = 3,
    ref_changes: int = 0,
) -> list[dict[str, object]]:
    return [
        _row(block, "reference", cluster, mode, ref_outcome, ref_utility, ref_opp, ref_changes),
        _row(block, "candidate", cluster, mode, cand_outcome, cand_utility, cand_opp, cand_changes),
    ]


class NetPairDeltaTests(unittest.TestCase):
    def test_modes_summary_metrics_and_json_roundtrip(self) -> None:
        rows: list[dict[str, object]] = []
        # 1v1: 2 clusters, 4 blocks total (2 mirrored blocks per cluster)
        rows += _pair("b1_a", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=10.0, cand_utility=14.0, ref_opp=8, cand_opp=10, cand_changes=4)
        rows += _pair("b1_b", "c1", "1v1", ref_outcome=0.5, cand_outcome=0.5, ref_utility=12.0, cand_utility=12.0, ref_opp=6, cand_opp=5, cand_changes=2)
        rows += _pair("b2_a", "c2", "1v1", ref_outcome=1, cand_outcome=0.5, ref_utility=20.0, cand_utility=18.0, ref_opp=4, cand_opp=5, cand_changes=1)
        rows += _pair("b2_b", "c2", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=6.0, cand_utility=10.0, ref_opp=2, cand_opp=0, cand_changes=0)
        # 2v2: 2 clusters, 2 blocks total
        rows += _pair("t1", "k1", "2v2", ref_outcome=0.5, cand_outcome=1, ref_utility=100, cand_utility=115, ref_opp=12, cand_opp=15, cand_changes=6)
        rows += _pair("t2", "k2", "2v2", ref_outcome=1, cand_outcome=1, ref_utility=90, cand_utility=95, ref_opp=8, cand_opp=5, cand_changes=4)
        # Add extra metadata on one row to verify extra fields are tolerated
        rows[0]["seed"] = 99901

        snap = copy.deepcopy(rows)
        out = summarize(rows)
        self.assertEqual(rows, snap)

        self.assertEqual(out["schema"], SCHEMA)
        self.assertEqual(out["draws"], DEFAULT_DRAWS)
        self.assertEqual(out["seed"], DEFAULT_SEED)
        self.assertEqual(out["ci_level"], CI_LEVEL)
        self.assertEqual(out["ci_method"], CI_METHOD)
        self.assertEqual(out["delta_convention"], DELTA_CONVENTION)
        self.assertEqual(out["main_analysis_scope"], MAIN_ANALYSIS_SCOPE)
        self.assertEqual(list(out["modes"].keys()), ["1v1", "2v2"])

        m1 = out["modes"]["1v1"]
        self.assertEqual(m1["blocks"], 4)
        self.assertEqual(m1["matches"], 8)
        self.assertEqual(m1["clusters"], 2)
        self.assertEqual(m1["cluster_ids"], ["c1", "c2"])
        self.assertEqual(m1["status"], "ok")
        self.assertFalse(m1["no_intervention"])
        self.assertTrue(m1["attribution_allowed"])
        self.assertFalse(m1["single_cluster"])
        self.assertEqual(m1["flags"], [])

        # 1v1 outcomes: ref=[0, 0.5, 1, 0] mean=0.375; cand=[1, 0.5, 0.5, 1] mean=0.75; delta=+0.375
        self.assertAlmostEqual(m1["reference"]["mean_outcome"], 0.375, places=12)
        self.assertAlmostEqual(m1["candidate"]["mean_outcome"], 0.75, places=12)
        self.assertAlmostEqual(m1["outcome"]["delta"], 0.375, places=12)
        self.assertEqual(m1["outcome"]["wins"], 2)
        self.assertEqual(m1["outcome"]["ties"], 1)
        self.assertEqual(m1["outcome"]["losses"], 1)
        self.assertEqual(m1["reference"]["outcomes"], {"win": 1, "draw": 1, "loss": 2})
        self.assertEqual(m1["candidate"]["outcomes"], {"win": 2, "draw": 2, "loss": 0})

        # 1v1 utilities: ref=[10, 12, 20, 6] mean=12.0; cand=[14, 12, 18, 10] mean=13.5; delta=+1.5
        self.assertAlmostEqual(m1["reference"]["mean_utility"], 12.0, places=12)
        self.assertAlmostEqual(m1["candidate"]["mean_utility"], 13.5, places=12)
        self.assertAlmostEqual(m1["utility"]["delta"], 1.5, places=12)
        self.assertEqual(m1["utility"]["wins"], 2)
        self.assertEqual(m1["utility"]["ties"], 1)
        self.assertEqual(m1["utility"]["losses"], 1)

        # Opportunities and changes (including zero-coverage block b2_b retained in main analysis)
        self.assertEqual(m1["reference"]["opportunities"], 20)
        self.assertEqual(m1["reference"]["changes"], 0)
        self.assertEqual(m1["candidate"]["opportunities"], 20)
        self.assertEqual(m1["candidate"]["changes"], 7)
        self.assertAlmostEqual(m1["candidate"]["change_rate"], 7 / 20, places=12)
        self.assertEqual(m1["coverage"]["blocks_with_zero_opportunities"], 1)
        self.assertEqual(m1["coverage"]["blocks_with_zero_changes"], 1)
        self.assertTrue(m1["coverage"]["all_blocks_retained"])
        self.assertEqual(len(m1["block_deltas"]), 4)
        self.assertIsNotNone(m1["outcome"]["ci95"])
        self.assertIsNotNone(m1["utility"]["ci95"])

        m2 = out["modes"]["2v2"]
        self.assertEqual(m2["blocks"], 2)
        self.assertAlmostEqual(m2["outcome"]["delta"], 0.25, places=12)
        self.assertEqual((m2["outcome"]["wins"], m2["outcome"]["ties"], m2["outcome"]["losses"]), (1, 1, 0))
        self.assertAlmostEqual(m2["utility"]["delta"], 10.0, places=12)
        self.assertEqual((m2["utility"]["wins"], m2["utility"]["ties"], m2["utility"]["losses"]), (2, 0, 0))
        self.assertEqual(m2["reference"]["opportunities"], 20)
        self.assertEqual(m2["candidate"]["opportunities"], 20)
        self.assertEqual(m2["candidate"]["changes"], 10)

        # Overall combines all 6 blocks across 4 clusters
        ov = out["overall"]
        self.assertEqual(ov["blocks"], 6)
        self.assertEqual(ov["clusters"], 4)
        self.assertEqual(ov["reference"]["opportunities"], 40)
        self.assertEqual(ov["candidate"]["opportunities"], 40)
        self.assertEqual(ov["candidate"]["changes"], 17)

        # Strict JSON serializability (no NaN/Inf)
        encoded = json.dumps(out, allow_nan=False)
        self.assertEqual(json.loads(encoded), out)

        # Immutable MappingProxyType rows also work
        frozen_rows = tuple(MappingProxyType(r) for r in rows)
        self.assertEqual(summarize(frozen_rows), out)

    def test_interleaved_order_determinism_and_mode_isolation(self) -> None:
        base_1v1: list[dict[str, object]] = []
        base_2v2: list[dict[str, object]] = []
        for idx in range(6):
            cluster = f"map_{idx // 2}"
            base_1v1 += _pair(
                f"m1_{idx}",
                cluster,
                "1v1",
                ref_outcome=(idx % 3) * 0.5,
                cand_outcome=((idx + 1) % 3) * 0.5,
                ref_utility=10.5 * idx - 3.25,
                cand_utility=10.5 * idx - 1.75 + (idx % 2),
                ref_opp=5 + idx,
                cand_opp=6 + idx,
                cand_changes=idx % 4,
            )
        for idx in range(4):
            cluster = f"team_map_{idx // 2}"
            base_2v2 += _pair(
                f"m2_{idx}",
                cluster,
                "2v2",
                ref_outcome=0.5 if idx % 2 else 0,
                cand_outcome=1 if idx % 2 else 0.5,
                ref_utility=50.0 + idx * 1.1,
                cand_utility=52.3 + idx * 0.9,
                ref_opp=10,
                cand_opp=12,
                cand_changes=2 + idx,
            )

        combined = base_1v1 + base_2v2
        baseline = summarize(combined, draws=500, seed=74023)

        # Explicitly interleave reference/candidate and 1v1/2v2 rows
        interleaved: list[dict[str, object]] = []
        refs = [r for r in combined if r["arm"] == "reference"]
        cands = [r for r in combined if r["arm"] == "candidate"]
        for r_row, c_row in zip(reversed(refs), cands):
            interleaved.append(c_row)
            interleaved.append(r_row)
        self.assertEqual(summarize(interleaved, draws=500, seed=74023), baseline)

        # Multiple random shuffles must produce bit-for-bit identical output
        shuffler = random.Random(2026)
        for _ in range(8):
            perm = list(combined)
            shuffler.shuffle(perm)
            self.assertEqual(summarize(perm, draws=500, seed=74023), baseline)

        # Per-mode summary must be identical whether the other mode is present or absent
        only_1v1 = summarize(base_1v1, draws=500, seed=74023)
        only_2v2 = summarize(base_2v2, draws=500, seed=74023)
        self.assertEqual(only_1v1["modes"]["1v1"], baseline["modes"]["1v1"])
        self.assertEqual(only_2v2["modes"]["2v2"], baseline["modes"]["2v2"])
        # Single-mode overall matches its sole mode CI and metrics
        self.assertEqual(only_1v1["overall"]["outcome"], only_1v1["modes"]["1v1"]["outcome"])
        self.assertEqual(only_1v1["overall"]["utility"], only_1v1["modes"]["1v1"]["utility"])

    def test_cluster_resampling_never_treats_mirrors_as_independent(self) -> None:
        # 1) Replication invariance: duplicating mirrored blocks within each cluster
        #    must NOT shrink the cluster-bootstrap 95% confidence interval.
        cluster_specs = [
            ("seed_a", 0, 1, 0.0, 10.0),    # outcome +1.0, util +10.0
            ("seed_b", 1, 0, 10.0, 0.0),    # outcome -1.0, util -10.0
            ("seed_c", 0.5, 1, 5.0, 9.0),   # outcome +0.5, util +4.0
            ("seed_d", 1, 0.5, 8.0, 4.0),   # outcome -0.5, util -4.0
        ]
        single_block_rows: list[dict[str, object]] = []
        replicated_mirror_rows: list[dict[str, object]] = []
        for cid, ro, co, ru, cu in cluster_specs:
            single_block_rows += _pair(
                f"{cid}_0", cid, "1v1",
                ref_outcome=ro, cand_outcome=co,
                ref_utility=ru, cand_utility=cu,
                ref_opp=4, cand_opp=4, cand_changes=2,
            )
            for seat in range(8):
                replicated_mirror_rows += _pair(
                    f"{cid}_seat{seat}", cid, "1v1",
                    ref_outcome=ro, cand_outcome=co,
                    ref_utility=ru, cand_utility=cu,
                    ref_opp=4, cand_opp=4, cand_changes=2,
                )

        res_single = summarize(single_block_rows, draws=1000, seed=74023)["modes"]["1v1"]
        res_mirrors = summarize(replicated_mirror_rows, draws=1000, seed=74023)["modes"]["1v1"]

        self.assertEqual(res_single["clusters"], 4)
        self.assertEqual(res_mirrors["clusters"], 4)
        self.assertEqual(res_mirrors["blocks"], 32)
        self.assertEqual(res_mirrors["outcome"]["delta"], res_single["outcome"]["delta"])
        self.assertEqual(res_mirrors["utility"]["delta"], res_single["utility"]["delta"])
        self.assertEqual(res_mirrors["outcome"]["ci95"], res_single["outcome"]["ci95"])
        self.assertEqual(res_mirrors["utility"]["ci95"], res_single["utility"]["ci95"])
        # CI must remain wide across the 4 opposing clusters (not falsely narrowed by 32 blocks)
        self.assertLess(res_mirrors["outcome"]["ci95"][0], -0.5)
        self.assertGreater(res_mirrors["outcome"]["ci95"][1], 0.5)

        # 2) Mirror cancellation within each cluster: every seed has seat1 (+1, +20)
        #    and mirror seat2 (-1, -20), so every whole cluster has net delta 0.
        #    Whole-cluster resampling MUST give [0.0, 0.0], never splitting mirror pairs.
        cancel_rows: list[dict[str, object]] = []
        for idx in range(5):
            cid = f"mirror_seed_{idx}"
            cancel_rows += _pair(
                f"{cid}_s1", cid, "2v2",
                ref_outcome=0, cand_outcome=1, ref_utility=0.0, cand_utility=20.0,
                ref_opp=6, cand_opp=6, cand_changes=3,
            )
            cancel_rows += _pair(
                f"{cid}_s2", cid, "2v2",
                ref_outcome=1, cand_outcome=0, ref_utility=20.0, cand_utility=0.0,
                ref_opp=6, cand_opp=6, cand_changes=3,
            )
        cancel_out = summarize(cancel_rows, draws=800, seed=74023)["modes"]["2v2"]
        self.assertEqual(cancel_out["outcome"]["delta"], 0.0)
        self.assertEqual(cancel_out["utility"]["delta"], 0.0)
        self.assertEqual(cancel_out["outcome"]["ci95"], [0.0, 0.0])
        self.assertEqual(cancel_out["utility"]["ci95"], [0.0, 0.0])

        # 3) Unequal cluster sizes: whole-cluster resampling pools block counts of drawn clusters.
        unequal_rows: list[dict[str, object]] = []
        for i in range(4):
            unequal_rows += _pair(
                f"big_{i}", "c_big", "1v1",
                ref_outcome=0, cand_outcome=1, ref_utility=0.0, cand_utility=10.0,
                ref_opp=5, cand_opp=5, cand_changes=2,
            )
        for i in range(2):
            unequal_rows += _pair(
                f"small_{i}", "c_small", "1v1",
                ref_outcome=1, cand_outcome=0.5, ref_utility=10.0, cand_utility=5.0,
                ref_opp=5, cand_opp=5, cand_changes=2,
            )
        unequal_out = summarize(unequal_rows, draws=600, seed=74023)["modes"]["1v1"]
        # Exact pooled block means: (4*1 + 2*(-0.5)) / 6 = 0.5, (4*10 + 2*(-5)) / 6 = 5.0
        self.assertAlmostEqual(unequal_out["outcome"]["delta"], 0.5, places=12)
        self.assertAlmostEqual(unequal_out["utility"]["delta"], 5.0, places=12)
        self.assertGreaterEqual(unequal_out["outcome"]["ci95"][0], -0.5)
        self.assertLessEqual(unequal_out["outcome"]["ci95"][1], 1.0)
        self.assertGreaterEqual(unequal_out["utility"]["ci95"][0], -5.0)
        self.assertLessEqual(unequal_out["utility"]["ci95"][1], 10.0)

    def test_single_cluster_omits_confidence_intervals(self) -> None:
        # Four mirrored blocks in a single cluster still count as 1 cluster -> no CI
        rows: list[dict[str, object]] = []
        for seat in range(4):
            rows += _pair(
                f"s{seat}", "only_seed", "1v1",
                ref_outcome=0, cand_outcome=1, ref_utility=10.0, cand_utility=15.0,
                ref_opp=5, cand_opp=5, cand_changes=2,
            )
        out = summarize(rows, draws=500, seed=74023)
        m1 = out["modes"]["1v1"]
        self.assertEqual(m1["blocks"], 4)
        self.assertEqual(m1["clusters"], 1)
        self.assertTrue(m1["single_cluster"])
        self.assertEqual(m1["status"], "single_cluster")
        self.assertEqual(m1["flags"], ["single_cluster"])
        self.assertIsNone(m1["ci_method"])
        self.assertIsNone(m1["outcome"]["ci95"])
        self.assertIsNone(m1["utility"]["ci95"])
        self.assertAlmostEqual(m1["outcome"]["delta"], 1.0, places=12)
        self.assertAlmostEqual(m1["utility"]["delta"], 5.0, places=12)
        self.assertTrue(m1["attribution_allowed"])
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        # Sharing the exact same single cluster across 1v1 and 2v2 keeps overall single-cluster too
        rows_both = rows + _pair(
            "t0", "only_seed", "2v2",
            ref_outcome=0.5, cand_outcome=1, ref_utility=20.0, cand_utility=25.0,
            ref_opp=5, cand_opp=5, cand_changes=1,
        )
        out_both = summarize(rows_both, draws=500, seed=74023)
        self.assertIsNone(out_both["modes"]["1v1"]["outcome"]["ci95"])
        self.assertIsNone(out_both["modes"]["2v2"]["outcome"]["ci95"])
        self.assertEqual(out_both["overall"]["clusters"], 1)
        self.assertIsNone(out_both["overall"]["outcome"]["ci95"])
        self.assertIsNone(out_both["overall"]["utility"]["ci95"])

    def test_zero_coverage_no_intervention_and_full_retention(self) -> None:
        # Case 1: Zero opportunities and zero changes, but non-zero raw noise deltas.
        # Must mark no_intervention, forbid attribution, and still report raw deltas & CI.
        zero_opp_rows = (
            _pair("z1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=10.0, cand_utility=18.0, ref_opp=0, cand_opp=0, cand_changes=0)
            + _pair("z2", "c2", "1v1", ref_outcome=0.5, cand_outcome=1, ref_utility=12.0, cand_utility=16.0, ref_opp=0, cand_opp=0, cand_changes=0)
        )
        out_zero = summarize(zero_opp_rows, draws=400, seed=74023)
        m_zero = out_zero["modes"]["1v1"]
        self.assertEqual(m_zero["status"], "no_intervention")
        self.assertTrue(m_zero["no_intervention"])
        self.assertFalse(m_zero["attribution_allowed"])
        self.assertIn("no_intervention", m_zero["flags"])
        self.assertIn("zero_opportunities", m_zero["flags"])
        self.assertIn("no_intervention", m_zero["note"])
        self.assertIn("must not be attributed", m_zero["note"].lower())
        self.assertIsNone(m_zero["candidate"]["change_rate"])
        # Raw deltas and CI are still reported for diagnostics
        self.assertAlmostEqual(m_zero["outcome"]["delta"], 0.75, places=12)
        self.assertAlmostEqual(m_zero["utility"]["delta"], 6.0, places=12)
        self.assertEqual((m_zero["outcome"]["wins"], m_zero["outcome"]["ties"], m_zero["outcome"]["losses"]), (2, 0, 0))
        self.assertIsNotNone(m_zero["outcome"]["ci95"])
        self.assertIsNotNone(m_zero["utility"]["ci95"])
        self.assertEqual(json.loads(json.dumps(out_zero, allow_nan=False)), out_zero)

        # Case 2: Positive opportunities, zero changes, single cluster -> both guards active
        zero_chg_single = _pair(
            "zc1", "only_c", "2v2",
            ref_outcome=0, cand_outcome=0.5, ref_utility=5.0, cand_utility=9.0,
            ref_opp=7, cand_opp=9, cand_changes=0,
        )
        m_zcs = summarize(zero_chg_single, draws=400, seed=74023)["modes"]["2v2"]
        self.assertEqual(m_zcs["status"], "no_intervention")
        self.assertTrue(m_zcs["no_intervention"])
        self.assertFalse(m_zcs["attribution_allowed"])
        self.assertTrue(m_zcs["single_cluster"])
        self.assertEqual(m_zcs["flags"], ["no_intervention", "single_cluster"])
        self.assertEqual(m_zcs["candidate"]["change_rate"], 0.0)
        self.assertIsNone(m_zcs["outcome"]["ci95"])
        self.assertIsNone(m_zcs["utility"]["ci95"])
        self.assertAlmostEqual(m_zcs["outcome"]["delta"], 0.5, places=12)
        self.assertAlmostEqual(m_zcs["utility"]["delta"], 4.0, places=12)

        # Case 3: Mixed zero-coverage and intervened blocks -> ALL pairs retained in main analysis
        mixed_rows = (
            # Intervened blocks (+1.0 outcome, +12 utility)
            _pair("a1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=0.0, cand_utility=12.0, ref_opp=10, cand_opp=10, cand_changes=4)
            + _pair("a2", "c2", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=0.0, cand_utility=12.0, ref_opp=10, cand_opp=10, cand_changes=4)
            # Zero-coverage blocks (0.0 outcome delta, 0.0 utility delta)
            + _pair("z1", "c3", "1v1", ref_outcome=0.5, cand_outcome=0.5, ref_utility=5.0, cand_utility=5.0, ref_opp=0, cand_opp=0, cand_changes=0)
            + _pair("z2", "c4", "1v1", ref_outcome=0.5, cand_outcome=0.5, ref_utility=5.0, cand_utility=5.0, ref_opp=0, cand_opp=0, cand_changes=0)
        )
        m_mix = summarize(mixed_rows, draws=400, seed=74023)["modes"]["1v1"]
        self.assertEqual(m_mix["blocks"], 4)
        self.assertEqual(m_mix["clusters"], 4)
        # Main analysis mean MUST be diluted across all 4 blocks (0.5 and 6.0), NOT subset (1.0 and 12.0)
        self.assertAlmostEqual(m_mix["outcome"]["delta"], 0.5, places=12)
        self.assertAlmostEqual(m_mix["utility"]["delta"], 6.0, places=12)
        self.assertEqual(m_mix["outcome"]["wins"], 2)
        self.assertEqual(m_mix["outcome"]["ties"], 2)
        self.assertEqual(m_mix["outcome"]["losses"], 0)
        self.assertEqual(m_mix["coverage"]["blocks_with_opportunities"], 2)
        self.assertEqual(m_mix["coverage"]["blocks_with_zero_opportunities"], 2)
        self.assertEqual(m_mix["coverage"]["blocks_with_changes"], 2)
        self.assertEqual(m_mix["coverage"]["blocks_with_zero_changes"], 2)
        self.assertTrue(m_mix["coverage"]["all_blocks_retained"])
        self.assertFalse(m_mix["no_intervention"])
        self.assertTrue(m_mix["attribution_allowed"])
        by_blk = {entry["block"]: entry for entry in m_mix["block_deltas"]}
        self.assertFalse(by_blk["a1"]["no_intervention"])
        self.assertTrue(by_blk["z1"]["no_intervention"])

        # Case 4: Intervened 1v1 alongside no_intervention 2v2 keeps guards per mode
        # and retains all blocks in overall; draws=1 boundary also works cleanly.
        cross_mode = mixed_rows + zero_opp_rows[:2] + _pair(
            "t_zero", "tc2", "2v2",
            ref_outcome=0, cand_outcome=1, ref_utility=1.0, cand_utility=5.0,
            ref_opp=4, cand_opp=4, cand_changes=0,
        )
        cross_mode[8] = {**cross_mode[8], "block": "t_z1", "cluster": "tc1", "mode": "2v2"}
        cross_mode[9] = {**cross_mode[9], "block": "t_z1", "cluster": "tc1", "mode": "2v2"}
        out_cross = summarize(cross_mode, draws=1, seed=74023)
        self.assertFalse(out_cross["modes"]["1v1"]["no_intervention"])
        self.assertTrue(out_cross["modes"]["2v2"]["no_intervention"])
        self.assertFalse(out_cross["modes"]["2v2"]["attribution_allowed"])
        self.assertEqual(out_cross["overall"]["blocks"], 6)
        self.assertEqual(len(out_cross["modes"]["2v2"]["outcome"]["ci95"]), 2)
        self.assertEqual(json.loads(json.dumps(out_cross, allow_nan=False)), out_cross)

    def test_precision_large_ints_extreme_floats_and_signed_zero(self) -> None:
        big = 10**20
        rows = (
            _pair("p1", "c1", "1v1", ref_outcome=0.0, cand_outcome=-0.0, ref_utility=big, cand_utility=big + 1, ref_opp=1, cand_opp=1, cand_changes=1)
            + _pair("p2", "c2", "1v1", ref_outcome=-0.0, cand_outcome=0.0, ref_utility=-0.0, cand_utility=-0.0, ref_opp=1, cand_opp=1, cand_changes=1)
        )
        out = summarize(rows, draws=200, seed=74023)
        m1 = out["modes"]["1v1"]
        self.assertEqual(m1["utility"]["wins"], 1)
        self.assertEqual(m1["utility"]["ties"], 1)
        self.assertEqual(m1["utility"]["losses"], 0)
        self.assertAlmostEqual(m1["utility"]["delta"], 0.5, places=12)
        self.assertEqual(math.copysign(1.0, m1["outcome"]["delta"]), 1.0)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        # Extreme finite utilities that don't overflow delta (1e308 - 0.0)
        hi_rows = (
            _pair("h1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=0.0, cand_utility=1e308, ref_opp=1, cand_opp=1, cand_changes=1)
            + _pair("h2", "c2", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=0.0, cand_utility=1e308, ref_opp=1, cand_opp=1, cand_changes=1)
        )
        hi_out = summarize(hi_rows, draws=100, seed=74023)
        self.assertEqual(hi_out["modes"]["1v1"]["utility"]["delta"], 1e308)
        self.assertEqual(hi_out["modes"]["1v1"]["utility"]["ci95"], [1e308, 1e308])
        self.assertEqual(json.loads(json.dumps(hi_out, allow_nan=False)), hi_out)

    def test_rejects_non_finite_and_invalid_inputs(self) -> None:
        valid = _pair("b1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=1.0, cand_utility=2.0)

        # Keyword-only enforcement
        with self.assertRaises(TypeError):
            summarize(valid, 100)  # type: ignore[misc]

        # Invalid draws / seed
        for kwargs in (
            {"draws": 0},
            {"draws": -5},
            {"draws": True},
            {"draws": 10.0},
            {"draws": "100"},
            {"seed": True},
            {"seed": 1.5},
            {"seed": "74023"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                summarize(valid, **kwargs)  # type: ignore[arg-type]

        # Invalid rows containers
        for bad_rows in ([], "rows", b"rows", {"block": "b1"}, 42, None, ["not_a_dict"]):
            with self.subTest(bad_rows=bad_rows), self.assertRaises(ValueError):
                summarize(bad_rows)

        # Non-finite utilities and outcomes, and delta overflow
        bad_numeric_cases = [
            _pair("b1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=float("nan"), cand_utility=1.0),
            _pair("b1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=1.0, cand_utility=float("inf")),
            _pair("b1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=float("-inf"), cand_utility=1.0),
            _pair("b1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=-1e308, cand_utility=1e308),
            _pair("b1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=10**400, cand_utility=1.0),
            _pair("b1", "c1", "1v1", ref_outcome=float("nan"), cand_outcome=1, ref_utility=1.0, cand_utility=2.0),
            _pair("b1", "c1", "1v1", ref_outcome=float("inf"), cand_outcome=1, ref_utility=1.0, cand_utility=2.0),
            _pair("b1", "c1", "1v1", ref_outcome=0.25, cand_outcome=1, ref_utility=1.0, cand_utility=2.0),
            _pair("b1", "c1", "1v1", ref_outcome=-1, cand_outcome=1, ref_utility=1.0, cand_utility=2.0),
            _pair("b1", "c1", "1v1", ref_outcome=2, cand_outcome=1, ref_utility=1.0, cand_utility=2.0),
            [_row("b1", "reference", "c1", "1v1", True, 1.0, 2, 0), _row("b1", "candidate", "c1", "1v1", 1, 2.0, 2, 1)],
            [_row("b1", "reference", "c1", "1v1", 0, False, 2, 0), _row("b1", "candidate", "c1", "1v1", 1, 2.0, 2, 1)],
        ]
        for bad in bad_numeric_cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(bad)

        # Pairing, reference changes, opportunities/changes bounds, and schema validation
        bad_pair_cases = [
            # Missing candidate
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, 5, 0)],
            # Missing reference
            [_row("b1", "candidate", "c1", "1v1", 1, 2.0, 5, 1)],
            # Duplicate reference arm
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, 5, 0), _row("b1", "reference", "c1", "1v1", 1, 2.0, 5, 0)],
            # Extra third row in same block
            valid + [_row("b1", "candidate", "c1", "1v1", 1, 2.0, 5, 1)],
            # Same block reused across two modes
            valid + _pair("b1", "c1", "2v2", ref_outcome=0, cand_outcome=1, ref_utility=1.0, cand_utility=2.0),
            # Mismatched cluster within block
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, 5, 0), _row("b1", "candidate", "c2", "1v1", 1, 2.0, 5, 1)],
            # Mismatched mode within block
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, 5, 0), _row("b1", "candidate", "c1", "2v2", 1, 2.0, 5, 1)],
            # Reference arm with non-zero changes
            _pair("b1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=1.0, cand_utility=2.0, ref_opp=5, ref_changes=1),
            # Candidate changes > opportunities
            _pair("b1", "c1", "1v1", ref_outcome=0, cand_outcome=1, ref_utility=1.0, cand_utility=2.0, cand_opp=3, cand_changes=4),
            # Negative opportunities / changes
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, -1, 0), _row("b1", "candidate", "c1", "1v1", 1, 2.0, 5, 1)],
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, 5, 0), _row("b1", "candidate", "c1", "1v1", 1, 2.0, 5, -1)],
            # Bool or float opportunities / changes
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, True, 0), _row("b1", "candidate", "c1", "1v1", 1, 2.0, 5, 1)],
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, 5.0, 0), _row("b1", "candidate", "c1", "1v1", 1, 2.0, 5, 1)],
            [_row("b1", "reference", "c1", "1v1", 0, 1.0, 5, 0), _row("b1", "candidate", "c1", "1v1", 1, 2.0, 5, False)],
            # Empty / whitespace block or cluster
            [_row("", "reference", "c1", "1v1", 0, 1.0, 5, 0), _row("", "candidate", "c1", "1v1", 1, 2.0, 5, 1)],
            [_row("   ", "reference", "c1", "1v1", 0, 1.0, 5, 0), _row("   ", "candidate", "c1", "1v1", 1, 2.0, 5, 1)],
            [_row("b1", "reference", "  ", "1v1", 0, 1.0, 5, 0), _row("b1", "candidate", "  ", "1v1", 1, 2.0, 5, 1)],
            # Invalid arm / mode
            [_row("b1", "baseline", "c1", "1v1", 0, 1.0, 5, 0), _row("b1", "candidate", "c1", "1v1", 1, 2.0, 5, 1)],
            [_row("b1", "reference", "c1", "4v4", 0, 1.0, 5, 0), _row("b1", "candidate", "c1", "4v4", 1, 2.0, 5, 1)],
            # Missing field
            [{k: v for k, v in valid[0].items() if k != "utility"}, valid[1]],
        ]
        for bad in bad_pair_cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(bad)


if __name__ == "__main__":
    unittest.main()
