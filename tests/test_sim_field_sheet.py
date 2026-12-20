"""Pure-synthetic offline unit tests for tools.sim_field_sheet.

Tests plan generation, CSV/JSON round-trips, duplicate/missing/timing checks,
status distinctions (unmeasured/blocked/ship_lost/true_zero/ok), pair matching,
anti-simulation-as-live guards, and sample-sufficiency reporting.
No AoE2 installation, game launch, or live telemetry is used.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.sim_field_sheet import (
    COLUMNS,
    DEFAULT_MIN_PAIRS,
    MEASURED_COLUMNS,
    PAIR_SPECS,
    PLAN_COLUMNS,
    SCHEMA_VERSION,
    SUMMARY_CSV_COLUMNS,
    WORK_TYPES,
    build_plan,
    format_summary_csv,
    is_unfilled_template,
    main,
    read_sheet,
    summarize_rows,
    validate_rows,
    write_sheet,
)


def _fill_ok_row(
    row: dict,
    *,
    index: int,
    evidence_source: str = "live_game",
    timebase: str = "game_ms",
    game_version: str = "DE-188329",
    evidence_ref: str | None = None,
    carry_load: int = 15,
    delivered_amount: int | None = None,
    gather_ms: int = 30000,
    turnaround_ms: int = 250,
    return_ms: int = 4000,
) -> dict:
    """Create a synthetic populated row for testing validation and summaries."""
    filled = dict(row)
    civ = "byzantines" if row["planned_civ"] == "generic" else row["planned_civ"]
    t0 = index * 100000
    t_work = t0 + 1000
    t_full = t_work + gather_ms
    t_ret = t_full + turnaround_ms
    t_drop = t_ret + return_ms
    if evidence_ref is None:
        prefix = "match_rec" if evidence_source == "live_game" else f"{evidence_source}:run"
        evidence_ref = f"{prefix}_{index:03d}"
    filled.update(
        {
            "status": "ok",
            "evidence_source": evidence_source,
            "evidence_ref": evidence_ref,
            "game_version": game_version,
            "observed_civ": civ,
            "timebase": timebase,
            "initial_time_ms": t0,
            "initial_stock": 200,
            "initial_node_amount": 250,
            "first_work_ms": t_work,
            "full_load_ms": t_full,
            "return_start_ms": t_ret,
            "first_dropoff_ms": t_drop,
            "carry_load": carry_load,
            "delivered_amount": carry_load if delivered_amount is None else delivered_amount,
            "round_trip_tiles": row["planned_round_trip_tiles"],
            "notes": "",
        }
    )
    return filled


def _fill_all_ok(
    rows: list[dict],
    *,
    evidence_source: str = "live_game",
    timebase: str = "game_ms",
) -> list[dict]:
    result = []
    for idx, row in enumerate(rows):
        is_variant = row["pair_role"] == "variant"
        carry = 20 if (row["work_type"] == "fishing_ship_tech" and is_variant) else 15
        gather = 25000 if is_variant else 30000
        ret = 6000 if float(row["planned_round_trip_tiles"]) > 6 else 4000
        result.append(
            _fill_ok_row(
                row,
                index=idx + 1,
                evidence_source=evidence_source,
                timebase=timebase,
                carry_load=carry,
                gather_ms=gather,
                return_ms=ret,
            )
        )
    return result


class PlanTemplateTests(unittest.TestCase):
    def test_default_plan_covers_all_work_types_and_never_prefills_measurements(self):
        rows = build_plan()
        self.assertEqual(len(rows), len(PAIR_SPECS) * 2)
        self.assertEqual({r["work_type"] for r in rows}, set(WORK_TYPES))
        self.assertTrue(is_unfilled_template(rows))

        # Every plan column is populated; every measured column is None.
        for row in rows:
            self.assertEqual(row["schema_version"], SCHEMA_VERSION)
            for col in PLAN_COLUMNS:
                self.assertIsNotNone(row[col])
                self.assertNotEqual(str(row[col]).strip(), "")
            for col in MEASURED_COLUMNS:
                self.assertIsNone(row[col])

        # Verify two-stage fishing ship techs and key civ controls exist.
        tech_pairs = [r["techs"] for r in rows if r["work_type"] == "fishing_ship_tech"]
        self.assertIn("none", tech_pairs)
        self.assertIn("fishing_lines", tech_pairs)
        self.assertIn("fishing_lines+gillnets", tech_pairs)

        civs = {r["planned_civ"] for r in rows}
        self.assertTrue({"generic", "japanese", "dravidians", "slavs", "malay"} <= civs)
        sources = {r["resource_source"] for r in rows}
        self.assertTrue({"deep_fish", "shore_fish", "farm", "fish_trap"} <= sources)

        report = summarize_rows(rows)
        self.assertTrue(report["valid"])
        self.assertFalse(report["calibrated"])
        self.assertTrue(report["template_only"])
        self.assertEqual(report["calibration_status"], "uncalibrated")
        self.assertIn("template_only", report["uncalibrated_reasons"])
        self.assertIn("insufficient_live_pairs", report["uncalibrated_reasons"])
        self.assertEqual(report["counts"]["by_status"]["unmeasured"], len(rows))

    def test_plan_replicates_and_work_type_filtering(self):
        subset = build_plan(replicates=2, work_types=["deep_fish", "fish_trap"])
        self.assertEqual(len(subset), 2 * 2 * 2)
        self.assertEqual({r["work_type"] for r in subset}, {"deep_fish", "fish_trap"})
        self.assertEqual(len({r["trial_id"] for r in subset}), len(subset))
        self.assertEqual(len({(r["pair_id"], r["pair_role"]) for r in subset}), len(subset))

        with self.assertRaises(ValueError):
            build_plan(replicates=0)
        with self.assertRaises(ValueError):
            build_plan(replicates=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_plan(work_types=[])
        with self.assertRaises(ValueError):
            build_plan(work_types=["unknown_job"])


class RoundTripFormatTests(unittest.TestCase):
    def test_csv_and_json_roundtrip_produce_identical_reports(self):
        rows = _fill_all_ok(build_plan(replicates=2))
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "sheet.csv"
            json_path = Path(tmp) / "sheet.json"
            write_sheet(csv_path, rows)
            write_sheet(json_path, rows)

            # Overwrite refused by default.
            with self.assertRaises(FileExistsError):
                write_sheet(csv_path, rows)
            write_sheet(csv_path, rows, overwrite=True)

            csv_rows = read_sheet(csv_path)
            json_rows = read_sheet(json_path)
            self.assertEqual(summarize_rows(csv_rows), summarize_rows(json_rows))

    def test_blank_template_csv_has_empty_measured_cells_and_handles_bom(self):
        rows = build_plan()
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "template.csv"
            write_sheet(csv_path, rows)
            raw_text = csv_path.read_text(encoding="utf-8")
            # Re-save with UTF-8 BOM to simulate Excel export.
            bom_path = Path(tmp) / "template_bom.csv"
            bom_path.write_text(raw_text, encoding="utf-8-sig")

            loaded = read_sheet(bom_path)
            self.assertTrue(is_unfilled_template(loaded))
            for r in loaded:
                for col in MEASURED_COLUMNS:
                    self.assertEqual(r[col], "")

    def test_malformed_csv_and_json_inputs_rejected(self):
        with TemporaryDirectory() as tmp:
            bad_header = Path(tmp) / "bad_header.csv"
            bad_header.write_text("trial_id,pair_id\nT001,P1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_sheet(bad_header)

            ragged = Path(tmp) / "ragged.csv"
            ragged.write_text(
                ",".join(COLUMNS) + "\n" + ",".join(["x"] * (len(COLUMNS) - 1)) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_sheet(ragged)

            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_sheet(bad_json)

            wrong_schema = Path(tmp) / "wrong_schema.json"
            wrong_schema.write_text(json.dumps({"schema": "other.v9", "trials": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_sheet(wrong_schema)

            bare_list = Path(tmp) / "bare.json"
            bare_list.write_text(json.dumps(build_plan(work_types=["deep_fish"])), encoding="utf-8")
            self.assertEqual(len(read_sheet(bare_list)), 2)

            unknown_ext = Path(tmp) / "sheet.txt"
            with self.assertRaises(ValueError):
                write_sheet(unknown_ext, build_plan())


class ValidationBoundaryTests(unittest.TestCase):
    def _error_codes(self, rows: list[dict]) -> set[str]:
        return {e["code"] for e in validate_rows(rows)["errors"]}

    def test_duplicate_trial_pair_and_evidence_timestamp_detection(self):
        rows = _fill_all_ok(build_plan(work_types=["deep_fish"]))
        dup_trial = [rows[0], dict(rows[1], trial_id=rows[0]["trial_id"])]
        self.assertIn("duplicate_trial_id", self._error_codes(dup_trial))

        dup_arm = [rows[0], dict(rows[1], pair_role="control")]
        codes = self._error_codes(dup_arm)
        self.assertIn("duplicate_pair_arm", codes)
        self.assertIn("incomplete_pair_definition", codes)

        dup_ev_same_time = [
            rows[0],
            dict(
                rows[1],
                evidence_ref=rows[0]["evidence_ref"],
                initial_time_ms=rows[0]["initial_time_ms"],
                first_work_ms=rows[0]["first_work_ms"],
                full_load_ms=rows[0]["full_load_ms"],
                return_start_ms=rows[0]["return_start_ms"],
                first_dropoff_ms=rows[0]["first_dropoff_ms"],
            ),
        ]
        self.assertIn("duplicate_evidence_timestamp", self._error_codes(dup_ev_same_time))

        # Same replay file at a different initial_time_ms is allowed (small-match workflow).
        same_match_diff_time = [rows[0], dict(rows[1], evidence_ref=rows[0]["evidence_ref"])]
        summary = summarize_rows(same_match_diff_time)
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["counts"]["distinct_live_evidence_refs"], 1)

    def test_missing_fields_and_unmeasured_conflicts(self):
        self.assertIn("empty_sheet", self._error_codes([]))

        rows = build_plan(work_types=["deep_fish"])
        # Blank status but filled measurement -> missing_status.
        bad1 = [dict(rows[0], carry_load=15), rows[1]]
        self.assertIn("missing_status", self._error_codes(bad1))

        # Explicit unmeasured with filled measurement -> unmeasured_has_measurements.
        bad2 = [dict(rows[0], status="unmeasured", first_work_ms=1000), rows[1]]
        self.assertIn("unmeasured_has_measurements", self._error_codes(bad2))

        # Explicit unmeasured with only notes -> valid.
        ok_note = [dict(rows[0], status="unmeasured", notes="deferred to next match"), rows[1]]
        self.assertTrue(validate_rows(ok_note)["valid"])

        # Missing metadata on ok row.
        filled = _fill_all_ok(rows)
        missing_meta = [
            dict(filled[0], game_version="", observed_civ="", evidence_ref="", round_trip_tiles=""),
            filled[1],
        ]
        codes = self._error_codes(missing_meta)
        self.assertIn("missing_field", codes)
        self.assertIn("invalid_round_trip_tiles", codes)

        # Boolean/float/negative/NaN numeric edge cases.
        bad_types = [
            dict(
                filled[0],
                initial_time_ms=True,
                initial_stock=-1,
                carry_load=15.5,
                round_trip_tiles=float("nan"),
            ),
            filled[1],
        ]
        codes = self._error_codes(bad_types)
        self.assertIn("invalid_initial_time", codes)
        self.assertIn("invalid_initial_stock", codes)
        self.assertIn("invalid_carry_load", codes)
        self.assertIn("invalid_round_trip_tiles", codes)

    def test_chronological_and_milestone_dependency_errors(self):
        base = _fill_all_ok(build_plan(work_types=["deep_fish"]))

        # first_work < initial_time
        c1 = [dict(base[0], first_work_ms=base[0]["initial_time_ms"] - 1), base[1]]
        self.assertIn("timing_order_error", self._error_codes(c1))

        # full_load == first_work (zero gather time for positive load)
        c2 = [dict(base[0], full_load_ms=base[0]["first_work_ms"]), base[1]]
        self.assertIn("timing_order_error", self._error_codes(c2))

        # return_start < full_load
        c3 = [dict(base[0], return_start_ms=base[0]["full_load_ms"] - 10), base[1]]
        self.assertIn("timing_order_error", self._error_codes(c3))

        # first_dropoff < return_start
        c4 = [dict(base[0], first_dropoff_ms=base[0]["return_start_ms"] - 1), base[1]]
        self.assertIn("timing_order_error", self._error_codes(c4))

        # Missing preceding milestone on blocked row: full_load without first_work.
        c5 = [
            dict(
                base[0],
                status="blocked",
                first_work_ms="-",
                full_load_ms=base[0]["initial_time_ms"] + 5000,
                return_start_ms="-",
                first_dropoff_ms="-",
                delivered_amount="-",
            ),
            base[1],
        ]
        self.assertIn("missing_preceding_milestone", self._error_codes(c5))

        # Valid boundary equalities: initial == first_work, full_load == return_start.
        t0 = base[0]["initial_time_ms"]
        ok_bound = [
            dict(
                base[0],
                first_work_ms=t0,
                full_load_ms=t0 + 20000,
                return_start_ms=t0 + 20000,
                first_dropoff_ms=t0 + 20000,
                round_trip_tiles=0.0,
            ),
            base[1],
        ]
        res = validate_rows(ok_bound)
        self.assertTrue(res["valid"])
        self.assertNotIn("zero_return_duration", {w["code"] for w in res["warnings"]})
        self.assertIn("distance_deviation_from_plan", {w["code"] for w in res["warnings"]})

        # Zero return duration with positive distance emits warning (not error).
        ok_warn = [
            dict(base[0], first_dropoff_ms=base[0]["return_start_ms"]),
            base[1],
        ]
        res_warn = validate_rows(ok_warn)
        self.assertTrue(res_warn["valid"])
        self.assertIn("zero_return_duration", {w["code"] for w in res_warn["warnings"]})

        # Delivered exceeds initial_node_amount -> hard error.
        exceed_node = [dict(base[0], initial_node_amount=10, carry_load=15, delivered_amount=15), base[1]]
        self.assertIn("delivered_exceeds_node", self._error_codes(exceed_node))

        # Delivered exceeds carry_load -> warning only (does not fail valid).
        exceed_carry = [dict(base[0], carry_load=15, delivered_amount=16), base[1]]
        res_ec = validate_rows(exceed_carry)
        self.assertTrue(res_ec["valid"])
        self.assertIn("delivered_exceeds_carry", {w["code"] for w in res_ec["warnings"]})

    def test_distinguishes_unmeasured_blocked_ship_lost_true_zero_and_ok(self):
        rows = _fill_all_ok(build_plan(replicates=2, work_types=["deep_fish"]))
        # Row 0: blocked after reaching full_load, never dropped off.
        rows[0].update(
            status="blocked",
            return_start_ms="-",
            first_dropoff_ms="-",
            delivered_amount="-",
            notes="dock blocked by enemy ships",
        )
        # Row 1: ship_lost during return.
        rows[1].update(
            status="ship_lost",
            first_dropoff_ms="-",
            delivered_amount=0,
            notes="sunk by galley while returning",
        )
        # Row 2: true_zero (explicit 0 delivered, explicit 0 carry, no dropoff time).
        rows[2].update(
            status="true_zero",
            first_work_ms="-",
            full_load_ms="-",
            return_start_ms="-",
            first_dropoff_ms="-",
            carry_load=0,
            delivered_amount=0,
            notes="uncompleted site tested before finish -> genuine zero",
        )
        # Row 3: stays ok.
        report = summarize_rows(rows, min_pairs=1)
        self.assertTrue(report["valid"])
        self.assertEqual(report["counts"]["by_status"]["blocked"], 1)
        self.assertEqual(report["counts"]["by_status"]["ship_lost"], 1)
        self.assertEqual(report["counts"]["by_status"]["true_zero"], 1)
        self.assertEqual(report["counts"]["by_status"]["ok"], 1)
        self.assertEqual(report["counts"]["complete_live_pairs"], 0)
        self.assertEqual(report["counts"]["true_zero_live_pairs"], 1)
        self.assertEqual(report["calibration_status"], "uncalibrated")

        # Invalid status contradictions:
        # 1) ok with 0 delivered rejected.
        bad_ok_zero = _fill_all_ok(build_plan(work_types=["deep_fish"]))
        bad_ok_zero[0]["delivered_amount"] = 0
        self.assertIn("invalid_delivered_amount", self._error_codes(bad_ok_zero))

        # 2) blocked with completed dropoff rejected.
        bad_blocked = _fill_all_ok(build_plan(work_types=["deep_fish"]))
        bad_blocked[0]["status"] = "blocked"
        codes_b = self._error_codes(bad_blocked)
        self.assertIn("incident_has_dropoff", codes_b)
        self.assertIn("incident_has_positive_delivery", codes_b)

        # 3) ship_lost with completed dropoff rejected.
        bad_lost = _fill_all_ok(build_plan(work_types=["deep_fish"]))
        bad_lost[0]["status"] = "ship_lost"
        codes_l = self._error_codes(bad_lost)
        self.assertIn("incident_has_dropoff", codes_l)
        self.assertIn("incident_has_positive_delivery", codes_l)

        # 4) true_zero with blank or positive delivery or dropoff time rejected.
        bad_tz = _fill_all_ok(build_plan(work_types=["deep_fish"]))
        bad_tz[0].update(status="true_zero", delivered_amount="", carry_load="")
        codes_tz = self._error_codes(bad_tz)
        self.assertIn("true_zero_requires_zero_delivery", codes_tz)
        self.assertIn("true_zero_requires_explicit_carry", codes_tz)
        self.assertIn("true_zero_has_dropoff_time", codes_tz)

    def test_pair_consistency_civ_check_and_anti_sim_guards(self):
        rows = _fill_all_ok(build_plan(work_types=["civ_control"]))

        # Version / timebase / evidence_source mismatch within a pair.
        v_mis = [dict(rows[0], game_version="DE-188329"), dict(rows[1], game_version="DE-999999"), rows[2], rows[3]]
        self.assertIn("pair_version_mismatch", self._error_codes(v_mis))

        t_mis = [dict(rows[0], timebase="game_ms"), dict(rows[1], timebase="real_ms_1_7x"), rows[2], rows[3]]
        self.assertIn("pair_timebase_mismatch", self._error_codes(t_mis))

        s_mis = [
            rows[0],
            dict(rows[1], evidence_source="sim", evidence_ref="sim:trial2"),
            rows[2],
            rows[3],
        ]
        self.assertIn("pair_evidence_source_mismatch", self._error_codes(s_mis))

        # Civ mismatch on non-generic planned civ (rows[1] is japanese).
        civ_bad = list(rows)
        civ_bad[1] = dict(rows[1], observed_civ="franks")
        self.assertIn("observed_civ_mismatch", self._error_codes(civ_bad))

        # live_game cannot use sim_tick_ms or sim:/fixture- evidence_ref.
        sim_tb = list(rows)
        sim_tb[0] = dict(rows[0], timebase="sim_tick_ms")
        sim_tb[1] = dict(rows[1], timebase="sim_tick_ms")
        self.assertIn("sim_output_as_live_evidence", self._error_codes(sim_tb))

        sim_ref = list(rows)
        sim_ref[0] = dict(rows[0], evidence_ref="sim:world_trace_01")
        self.assertIn("sim_output_as_live_evidence", self._error_codes(sim_ref))

        # Innocent filename starting with "simple" must NOT false-positive.
        innocent = list(rows)
        innocent[0] = dict(rows[0], evidence_ref="simple_coast_match_01.aoe2record")
        self.assertTrue(validate_rows(innocent)["valid"])


class SampleSufficiencyAndCalibrationBoundaryTests(unittest.TestCase):
    def test_simulation_output_never_counts_as_live_calibration(self):
        sim_rows = _fill_all_ok(
            build_plan(replicates=2),
            evidence_source="sim",
            timebase="sim_tick_ms",
        )
        report = summarize_rows(sim_rows, min_pairs=DEFAULT_MIN_PAIRS)
        self.assertTrue(report["valid"])
        self.assertFalse(report["calibrated"])
        self.assertEqual(report["calibration_status"], "uncalibrated")
        self.assertIn("simulation_output_not_live_evidence", report["uncalibrated_reasons"])
        self.assertEqual(report["counts"]["complete_live_pairs"], 0)
        self.assertEqual(report["counts"]["complete_non_live_pairs"], len(PAIR_SPECS) * 2)
        self.assertTrue(all(not p["usable_for_calibration"] for p in report["pairs"]))
        self.assertTrue(all(v["status"] == "uncalibrated" for v in report["by_work_type"].values()))

    def test_synthetic_data_never_counts_as_live_calibration(self):
        syn_rows = _fill_all_ok(build_plan(replicates=2), evidence_source="synthetic")
        report = summarize_rows(syn_rows)
        self.assertTrue(report["valid"])
        self.assertEqual(report["calibration_status"], "uncalibrated")
        self.assertIn("synthetic_data_not_live_evidence", report["uncalibrated_reasons"])

    def test_one_replicate_live_sheet_is_explicitly_uncalibrated_under_default_threshold(self):
        live_1x = _fill_all_ok(build_plan(replicates=1))
        report = summarize_rows(live_1x)
        self.assertTrue(report["valid"])
        self.assertFalse(report["calibrated"])
        self.assertEqual(report["calibration_status"], "uncalibrated")
        self.assertIn("insufficient_live_pairs", report["uncalibrated_reasons"])
        self.assertEqual(report["by_work_type"]["deep_fish"]["complete_live_pairs"], 1)
        self.assertEqual(report["by_work_type"]["deep_fish"]["status"], "uncalibrated")
        # 2-pair categories (fishing_ship_tech, civ_control, gather_then_dropoff) have 2 pairs.
        self.assertEqual(report["by_work_type"]["fishing_ship_tech"]["complete_live_pairs"], 2)
        self.assertEqual(report["by_work_type"]["fishing_ship_tech"]["status"], "ready_for_review")

    def test_two_replicate_live_sheet_reaches_ready_for_review_and_computes_deltas(self):
        live_2x = _fill_all_ok(build_plan(replicates=2))
        report = summarize_rows(live_2x, min_pairs=2)
        self.assertTrue(report["valid"])
        self.assertFalse(report["calibrated"])
        self.assertEqual(report["calibration_status"], "ready_for_review")
        self.assertEqual(report["uncalibrated_reasons"], [])
        self.assertEqual(report["missing_work_types"], [])
        self.assertEqual(report["counts"]["complete_live_pairs"], len(PAIR_SPECS) * 2)
        self.assertTrue(all(p["usable_for_calibration"] for p in report["pairs"]))

        # Check paired rate math on FT1-R1 (control carry=15 in 30s -> 0.5/s; variant carry=20 in 25s -> 0.8/s).
        ft1 = next(p for p in report["pairs"] if p["pair_id"] == "FT1-R1")
        self.assertAlmostEqual(ft1["control"]["gather_rate_per_s"], 0.5, places=6)
        self.assertAlmostEqual(ft1["variant"]["gather_rate_per_s"], 0.8, places=6)
        self.assertEqual(ft1["delta"]["carry_load_delta"], 5)
        self.assertAlmostEqual(ft1["delta"]["gather_rate_ratio"], 1.6, places=6)

    def test_incident_or_pending_row_keeps_sheet_uncalibrated_when_below_threshold_or_unfinished(self):
        # 1) 2-replicate sheet with 1 blocked trial drops deep_fish below 2 complete pairs.
        live_2x = _fill_all_ok(build_plan(replicates=2))
        live_2x[0].update(status="blocked", first_dropoff_ms="-", delivered_amount="-")
        r_blocked = summarize_rows(live_2x, min_pairs=2)
        self.assertTrue(r_blocked["valid"])
        self.assertEqual(r_blocked["calibration_status"], "uncalibrated")
        self.assertIn("insufficient_live_pairs", r_blocked["uncalibrated_reasons"])

        # 2) 3-replicate sheet with 2 completed + 1 unmeasured stays uncalibrated (anti-peeking).
        live_3x_partial = build_plan(replicates=3)
        cutoff = len(PAIR_SPECS) * 4
        live_3x_partial[:cutoff] = _fill_all_ok(live_3x_partial[:cutoff])
        r_partial = summarize_rows(live_3x_partial, min_pairs=2)
        self.assertTrue(r_partial["valid"])
        self.assertEqual(r_partial["calibration_status"], "uncalibrated")
        self.assertIn("unmeasured_trials_present", r_partial["uncalibrated_reasons"])

        # 3) 3-replicate sheet with 2 completed + 1 executed ship_lost -> ready_for_review with incident visible.
        live_3x_incident = _fill_all_ok(build_plan(replicates=3))
        live_3x_incident[-1].update(status="ship_lost", first_dropoff_ms="-", delivered_amount=0)
        r_inc = summarize_rows(live_3x_incident, min_pairs=2)
        self.assertTrue(r_inc["valid"])
        self.assertEqual(r_inc["calibration_status"], "ready_for_review")
        self.assertEqual(r_inc["counts"]["by_status"]["ship_lost"], 1)

    def test_invalid_sheet_never_crashes_summary_metrics(self):
        rows = _fill_all_ok(build_plan(work_types=["deep_fish"]))
        rows[0]["full_load_ms"] = ""
        rows[0]["carry_load"] = ""
        report = summarize_rows(rows)
        self.assertFalse(report["valid"])
        self.assertEqual(report["calibration_status"], "invalid")
        self.assertIn("validation_errors", report["uncalibrated_reasons"])
        self.assertIsNone(report["pairs"][0]["delta"])


class CliTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_plan_check_and_summary_in_csv_and_json(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            csv_sheet = base / "pilot.csv"
            json_sheet = base / "pilot.json"

            code, out, err = self._run_cli(["plan", str(csv_sheet)])
            self.assertEqual(code, 0, err)
            meta = json.loads(out)
            self.assertTrue(meta["template_only"])
            self.assertEqual(meta["calibration_status"], "uncalibrated")

            code, out, err = self._run_cli(["plan", str(json_sheet), "--replicates", "2"])
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["trials"], len(PAIR_SPECS) * 4)

            # Check valid empty template -> exit 0, uncalibrated.
            code, out, err = self._run_cli(["check", str(csv_sheet)])
            self.assertEqual(code, 0, err)
            chk = json.loads(out)
            self.assertTrue(chk["valid"])
            self.assertEqual(chk["calibration_status"], "uncalibrated")
            self.assertNotIn("pairs", chk)

            # Summary in CSV format written to file.
            summary_csv = base / "summary.csv"
            code, out, err = self._run_cli(
                ["summary", str(csv_sheet), "--format", "csv", "--output", str(summary_csv)]
            )
            self.assertEqual(code, 0, err)
            with summary_csv.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), SUMMARY_CSV_COLUMNS)
                summary_rows = list(reader)
            self.assertEqual(len(summary_rows), len(WORK_TYPES))
            self.assertTrue(all(r["overall_calibration_status"] == "uncalibrated" for r in summary_rows))

            # Invalid sheet -> exit 1 with structured error report.
            bad_rows = _fill_all_ok(read_sheet(csv_sheet))
            bad_rows[0]["first_dropoff_ms"] = bad_rows[0]["initial_time_ms"]
            bad_path = base / "bad.json"
            write_sheet(bad_path, bad_rows)
            code, out, err = self._run_cli(["check", str(bad_path)])
            self.assertEqual(code, 1)
            bad_report = json.loads(out)
            self.assertFalse(bad_report["valid"])
            self.assertEqual(bad_report["calibration_status"], "invalid")

            # Format helper direct smoke test.
            csv_text = format_summary_csv(summarize_rows(read_sheet(csv_sheet)))
            self.assertIn("deep_fish", csv_text)

            # Bad arguments -> exit 2.
            code, out, err = self._run_cli(["plan", str(csv_sheet)])  # already exists without --overwrite
            self.assertEqual(code, 2)
            self.assertIn("error:", err)

    def test_row_order_invariance_crlf_and_partial_scope_boundary(self):
        rows = _fill_all_ok(build_plan(replicates=2))
        reversed_rows = list(reversed(rows))
        self.assertEqual(summarize_rows(rows), summarize_rows(reversed_rows))

        # Windows CRLF + spaces around cells round-trip cleanly.
        with TemporaryDirectory() as tmp:
            crlf_path = Path(tmp) / "windows.csv"
            write_sheet(crlf_path, rows)
            text = crlf_path.read_text(encoding="utf-8").replace("\n", "\r\n")
            crlf_path.write_text(text, encoding="utf-8")
            self.assertEqual(summarize_rows(read_sheet(crlf_path)), summarize_rows(rows))

        # Partial scope: single work type with >= min_pairs is ready locally,
        # while overall sheet stays uncalibrated due to missing_work_types.
        sub = _fill_all_ok(build_plan(replicates=2, work_types=["deep_fish"]))
        rep = summarize_rows(sub, min_pairs=2)
        self.assertTrue(rep["valid"])
        self.assertEqual(rep["by_work_type"]["deep_fish"]["status"], "ready_for_review")
        self.assertEqual(rep["calibration_status"], "uncalibrated")
        self.assertIn("missing_work_types", rep["uncalibrated_reasons"])
        self.assertEqual(len(rep["missing_work_types"]), len(WORK_TYPES) - 1)

        # Partial-load early return before ship_lost is valid; full_load with carry_load=0 on true_zero is invalid.
        sub_inc = _fill_all_ok(build_plan(work_types=["deep_fish"]))
        sub_inc[0].update(
            status="ship_lost",
            full_load_ms="-",
            first_dropoff_ms="-",
            carry_load=7,
            delivered_amount=0,
        )
        self.assertTrue(validate_rows(sub_inc)["valid"])

        sub_tz_bad = _fill_all_ok(build_plan(work_types=["deep_fish"]))
        sub_tz_bad[0].update(
            status="true_zero",
            first_dropoff_ms="-",
            carry_load=0,
            delivered_amount=0,
        )
        self.assertIn("true_zero_full_load_conflict", {e["code"] for e in validate_rows(sub_tz_bad)["errors"]})


if __name__ == "__main__":
    unittest.main()
