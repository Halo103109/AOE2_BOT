"""Offline economy calibration field-sheet generator, validator, and summarizer.

Pure Python 3.11+ standard library. Reads no game files or unpublished data,
never launches the game, never pre-fills measured values in generated templates,
and never treats simulator or synthetic output as live-game calibration evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

SCHEMA_VERSION = "sim.field_sheet.v1"
SUMMARY_SCHEMA_VERSION = "sim.field_sheet.summary.v1"
DEFAULT_MIN_PAIRS = 2

PLAN_COLUMNS = (
    "schema_version",
    "trial_id",
    "pair_id",
    "pair_role",
    "replicate",
    "work_type",
    "worker_kind",
    "resource_source",
    "techs",
    "planned_civ",
    "planned_age",
    "planned_round_trip_tiles",
    "plan_note",
)

MEASURED_COLUMNS = (
    "status",
    "evidence_source",
    "evidence_ref",
    "game_version",
    "observed_civ",
    "timebase",
    "initial_time_ms",
    "initial_stock",
    "initial_node_amount",
    "first_work_ms",
    "full_load_ms",
    "return_start_ms",
    "first_dropoff_ms",
    "carry_load",
    "delivered_amount",
    "round_trip_tiles",
    "notes",
)

COLUMNS = PLAN_COLUMNS + MEASURED_COLUMNS

WORK_TYPES = (
    "deep_fish",
    "shore_fish_ship",
    "shore_fish_villager",
    "fishing_ship_tech",
    "civ_control",
    "farm",
    "fish_trap",
    "gather_then_dropoff",
)

WORKER_KINDS = ("fishing_ship", "villager")
RESOURCE_SOURCES = ("deep_fish", "shore_fish", "farm", "fish_trap", "forest")
PAIR_ROLES = ("control", "variant")
STATUSES = ("unmeasured", "ok", "blocked", "ship_lost", "true_zero")
EVIDENCE_SOURCES = ("live_game", "sim", "synthetic")
LIVE_TIMEBASES = ("game_ms", "real_ms_1x", "real_ms_1_7x")
TIMEBASES = LIVE_TIMEBASES + ("sim_tick_ms",)
MILESTONES = ("first_work_ms", "full_load_ms", "return_start_ms", "first_dropoff_ms")

SUMMARY_CSV_COLUMNS = (
    "work_type",
    "planned_pairs",
    "complete_live_pairs",
    "complete_non_live_pairs",
    "true_zero_live_pairs",
    "unmeasured",
    "ok",
    "blocked",
    "ship_lost",
    "true_zero",
    "min_pairs_required",
    "status",
    "overall_calibration_status",
)

_NON_NEG_INT_RE = re.compile(r"0|[1-9][0-9]*")
_NON_LIVE_REF_PREFIXES = (
    "sim:",
    "sim://",
    "sim-",
    "sim_",
    "synthetic:",
    "synthetic-",
    "synthetic_",
    "fixture:",
    "fixture-",
    "fixture_",
)
_UNMEASURED_FORBIDDEN_COLUMNS = tuple(
    col for col in MEASURED_COLUMNS if col not in ("status", "notes")
)


@dataclass(frozen=True)
class ArmSpec:
    worker_kind: str
    resource_source: str
    techs: str
    planned_civ: str
    planned_age: str
    planned_round_trip_tiles: float
    plan_note: str


@dataclass(frozen=True)
class PairSpec:
    code: str
    work_type: str
    control: ArmSpec
    variant: ArmSpec


PAIR_SPECS: tuple[PairSpec, ...] = (
    PairSpec(
        code="DF",
        work_type="deep_fish",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Deep fish near dock (no fishing techs)",
        ),
        variant=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=10.0,
            plan_note="Deep fish far dock (separates gather from travel)",
        ),
    ),
    PairSpec(
        code="SFS",
        work_type="shore_fish_ship",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Fishing ship deep fish control at equal distance",
        ),
        variant=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="shore_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Fishing ship shore fish comparison at equal distance",
        ),
    ),
    PairSpec(
        code="SFV",
        work_type="shore_fish_villager",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="shore_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Fishing ship shore fish baseline",
        ),
        variant=ArmSpec(
            worker_kind="villager",
            resource_source="shore_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Villager shore fish paired comparison",
        ),
    ),
    PairSpec(
        code="FT1",
        work_type="fishing_ship_tech",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Fishing ship stage-0 (no fishing tech)",
        ),
        variant=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="fishing_lines",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Fishing ship stage-1 (Fishing Lines)",
        ),
    ),
    PairSpec(
        code="FT2",
        work_type="fishing_ship_tech",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="fishing_lines",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Fishing ship stage-1 (Fishing Lines)",
        ),
        variant=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="fishing_lines+gillnets",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Fishing ship stage-2 (Fishing Lines + Gillnets)",
        ),
    ),
    PairSpec(
        code="CIV_JP",
        work_type="civ_control",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Generic civ fishing ship deep fish control",
        ),
        variant=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="japanese",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Japanese civ fishing ship work-rate comparison",
        ),
    ),
    PairSpec(
        code="CIV_DR",
        work_type="civ_control",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Generic civ fishing ship carry control",
        ),
        variant=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="dravidians",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Dravidians civ fishing ship carry-capacity comparison",
        ),
    ),
    PairSpec(
        code="FARM",
        work_type="farm",
        control=ArmSpec(
            worker_kind="villager",
            resource_source="farm",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=2.0,
            plan_note="Generic villager newly built farm first delivery",
        ),
        variant=ArmSpec(
            worker_kind="villager",
            resource_source="farm",
            techs="none",
            planned_civ="slavs",
            planned_age="castle",
            planned_round_trip_tiles=2.0,
            plan_note="Slavs villager newly built farm paired comparison",
        ),
    ),
    PairSpec(
        code="TRAP",
        work_type="fish_trap",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="fish_trap",
            techs="none",
            planned_civ="generic",
            planned_age="feudal",
            planned_round_trip_tiles=4.0,
            plan_note="Generic fishing ship newly built fish trap first delivery",
        ),
        variant=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="fish_trap",
            techs="none",
            planned_civ="malay",
            planned_age="feudal",
            planned_round_trip_tiles=4.0,
            plan_note="Malay fishing ship newly built fish trap paired comparison",
        ),
    ),
    PairSpec(
        code="GTD_SEA",
        work_type="gather_then_dropoff",
        control=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Sea gather-then-dropoff short return (verify credit only on dropoff)",
        ),
        variant=ArmSpec(
            worker_kind="fishing_ship",
            resource_source="deep_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=12.0,
            plan_note="Sea gather-then-dropoff long return (verify credit only on dropoff)",
        ),
    ),
    PairSpec(
        code="GTD_LAND",
        work_type="gather_then_dropoff",
        control=ArmSpec(
            worker_kind="villager",
            resource_source="shore_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=4.0,
            plan_note="Land gather-then-dropoff short return (verify credit only on dropoff)",
        ),
        variant=ArmSpec(
            worker_kind="villager",
            resource_source="shore_fish",
            techs="none",
            planned_civ="generic",
            planned_age="castle",
            planned_round_trip_tiles=12.0,
            plan_note="Land gather-then-dropoff long return (verify credit only on dropoff)",
        ),
    ),
)


def build_plan(
    *,
    replicates: int = 1,
    work_types: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build a blank-measurement calibration plan template.

    Only plan columns are populated. Every observation/measurement column is
    left empty (None) so measured values are never pre-filled.
    """
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be an integer >= 1")
    selected: tuple[str, ...]
    if work_types is None:
        selected = WORK_TYPES
    else:
        seen = []
        for item in work_types:
            if item not in WORK_TYPES:
                raise ValueError(f"unknown work_type: {item!r}")
            if item not in seen:
                seen.append(item)
        if not seen:
            raise ValueError("work_types cannot be empty")
        selected = tuple(seen)

    rows: list[dict[str, Any]] = []
    trial_num = 1
    for rep in range(1, replicates + 1):
        for spec in PAIR_SPECS:
            if spec.work_type not in selected:
                continue
            pair_id = f"{spec.code}-R{rep}"
            for role, arm in (("control", spec.control), ("variant", spec.variant)):
                row: dict[str, Any] = {
                    "schema_version": SCHEMA_VERSION,
                    "trial_id": f"T{trial_num:03d}",
                    "pair_id": pair_id,
                    "pair_role": role,
                    "replicate": rep,
                    "work_type": spec.work_type,
                    "worker_kind": arm.worker_kind,
                    "resource_source": arm.resource_source,
                    "techs": arm.techs,
                    "planned_civ": arm.planned_civ,
                    "planned_age": arm.planned_age,
                    "planned_round_trip_tiles": arm.planned_round_trip_tiles,
                    "plan_note": arm.plan_note,
                }
                for col in MEASURED_COLUMNS:
                    row[col] = None
                rows.append(row)
                trial_num += 1
    return rows


def detect_format(path: Path, fmt: str | None = None) -> str:
    if fmt is not None:
        if fmt not in ("csv", "json"):
            raise ValueError(f"unsupported format: {fmt!r}")
        return fmt
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    raise ValueError("cannot infer format from file extension; pass --format csv|json")


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def write_sheet(
    path: str | Path,
    rows: list[dict[str, Any]],
    *,
    fmt: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Write a trial sheet in CSV or JSON format. Refuses overwrite by default."""
    target = Path(path)
    chosen = detect_format(target, fmt)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    if chosen == "csv":
        with target.open(mode, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({col: _csv_cell(row.get(col)) for col in COLUMNS})
    else:
        payload = {
            "schema": SCHEMA_VERSION,
            "calibrated": False,
            "note": (
                "Plan/observation sheet. Templates leave measured columns null. "
                "Do not treat simulator or synthetic output as live-game evidence."
            ),
            "columns": list(COLUMNS),
            "trials": [{col: row.get(col) for col in COLUMNS} for row in rows],
        }
        with target.open(mode, encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    return target


def read_sheet(path: str | Path, *, fmt: str | None = None) -> list[dict[str, Any]]:
    """Read a CSV or JSON trial sheet with strict column/structure checking."""
    source = Path(path)
    chosen = detect_format(source, fmt)
    if chosen == "csv":
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            header = tuple(reader.fieldnames or ())
            if header != COLUMNS:
                missing = [c for c in COLUMNS if c not in header]
                extra = [c for c in header if c not in COLUMNS]
                detail = []
                if missing:
                    detail.append(f"missing={missing}")
                if extra:
                    detail.append(f"extra={extra}")
                if not detail:
                    detail.append("column order mismatch")
                raise ValueError("unexpected CSV header: " + "; ".join(detail))
            rows: list[dict[str, Any]] = []
            for idx, raw in enumerate(reader, start=2):
                if None in raw or any(v is None for v in raw.values()):
                    raise ValueError(f"ragged CSV row at line {idx}")
                rows.append({col: raw[col] for col in COLUMNS})
            return rows

    raw_text = source.read_text(encoding="utf-8-sig")
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if isinstance(doc, dict):
        schema = doc.get("schema")
        if schema is not None and schema != SCHEMA_VERSION:
            raise ValueError(f"unsupported JSON schema: {schema!r}")
        trials = doc.get("trials")
        if not isinstance(trials, list):
            raise ValueError("JSON sheet must contain a 'trials' list")
    elif isinstance(doc, list):
        trials = doc
    else:
        raise ValueError("JSON sheet must be an object with 'trials' or a list of rows")

    rows = []
    for idx, item in enumerate(trials):
        if not isinstance(item, dict):
            raise ValueError(f"trial entry {idx} must be a JSON object")
        missing = [c for c in COLUMNS if c not in item]
        extra = [c for c in item if c not in COLUMNS]
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing={missing}")
            if extra:
                parts.append(f"extra={extra}")
            raise ValueError(f"trial entry {idx} schema mismatch: {'; '.join(parts)}")
        rows.append({col: item[col] for col in COLUMNS})
    return rows


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _parse_non_neg_int(value: Any, *, allow_dash: bool = False) -> tuple[int | str | None, str | None]:
    if _is_blank(value):
        return None, None
    if type(value) is bool:
        return None, "boolean is not a valid integer"
    if isinstance(value, int):
        if value < 0:
            return None, "must be a non-negative integer"
        return value, None
    if isinstance(value, float):
        return None, "must be an integer, not float"
    text = _clean_text(value)
    if allow_dash and text == "-":
        return "-", None
    if not _NON_NEG_INT_RE.fullmatch(text):
        return None, f"expected non-negative integer{'' if not allow_dash else ' or -'}, got {value!r}"
    return int(text), None


def _parse_non_neg_float(value: Any) -> tuple[float | None, str | None]:
    if _is_blank(value):
        return None, None
    if type(value) is bool:
        return None, "boolean is not a valid number"
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        text = value.strip()
        try:
            num = float(text)
        except ValueError:
            return None, f"expected non-negative number, got {value!r}"
    else:
        return None, f"expected non-negative number, got {value!r}"
    if not math.isfinite(num) or num < 0:
        return None, f"expected finite number >= 0, got {value!r}"
    if num == 0:
        num = 0.0
    return num, None


def is_unfilled_template(rows: list[dict[str, Any]]) -> bool:
    """Return True iff every row leaves all measured columns blank."""
    return bool(rows) and all(_is_blank(row.get(col)) for row in rows for col in MEASURED_COLUMNS)


def _issue(
    bucket: list[dict[str, Any]],
    *,
    code: str,
    message: str,
    row_index: int | None = None,
    trial_id: str | None = None,
    pair_id: str | None = None,
    field: str | None = None,
) -> None:
    bucket.append(
        {
            "row_index": row_index,
            "trial_id": trial_id,
            "pair_id": pair_id,
            "field": field,
            "code": code,
            "message": message,
        }
    )


def validate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate plan integrity, duplicates, missing fields, timings, and evidence isolation."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    parsed_rows: list[dict[str, Any]] = []

    seen_trial_ids: dict[str, int] = {}
    seen_pair_roles: dict[tuple[str, str], int] = {}
    seen_evidence_starts: dict[tuple[str, int], str] = {}
    pair_members: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    if not rows:
        _issue(errors, code="empty_sheet", message="sheet contains no trials")
        return {"valid": False, "errors": errors, "warnings": warnings, "parsed_rows": parsed_rows}

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            _issue(errors, row_index=idx, code="invalid_row", message="row must be a mapping")
            continue
        missing_cols = [c for c in COLUMNS if c not in row]
        extra_cols = [c for c in row if c not in COLUMNS]
        if missing_cols:
            _issue(
                errors,
                row_index=idx,
                code="missing_columns",
                message=f"missing required columns: {missing_cols}",
            )
            continue
        if extra_cols:
            _issue(
                errors,
                row_index=idx,
                code="extra_columns",
                message=f"unexpected extra columns: {extra_cols}",
            )

        trial_id = _clean_text(row.get("trial_id"))
        pair_id = _clean_text(row.get("pair_id"))
        pair_role = _clean_text(row.get("pair_role"))

        def err(code: str, message: str, field: str | None = None) -> None:
            _issue(
                errors,
                row_index=idx,
                trial_id=trial_id or None,
                pair_id=pair_id or None,
                field=field,
                code=code,
                message=message,
            )

        def warn(code: str, message: str, field: str | None = None) -> None:
            _issue(
                warnings,
                row_index=idx,
                trial_id=trial_id or None,
                pair_id=pair_id or None,
                field=field,
                code=code,
                message=message,
            )

        if _clean_text(row.get("schema_version")) != SCHEMA_VERSION:
            err("invalid_schema_version", f"expected {SCHEMA_VERSION!r}", "schema_version")
        if not trial_id:
            err("missing_plan_field", "trial_id is required", "trial_id")
        elif trial_id in seen_trial_ids:
            err(
                "duplicate_trial_id",
                f"duplicate trial_id {trial_id!r} (first seen at row {seen_trial_ids[trial_id]})",
                "trial_id",
            )
        else:
            seen_trial_ids[trial_id] = idx

        if not pair_id:
            err("missing_plan_field", "pair_id is required", "pair_id")
        if pair_role not in PAIR_ROLES:
            err("invalid_pair_role", f"pair_role must be one of {PAIR_ROLES}", "pair_role")
        elif pair_id:
            key = (pair_id, pair_role)
            if key in seen_pair_roles:
                err(
                    "duplicate_pair_arm",
                    f"duplicate pair arm {key!r} (first seen at row {seen_pair_roles[key]})",
                    "pair_role",
                )
            else:
                seen_pair_roles[key] = idx

        replicate, rep_err = _parse_non_neg_int(row.get("replicate"))
        if rep_err or replicate is None or replicate < 1:
            err("invalid_replicate", "replicate must be an integer >= 1", "replicate")

        work_type = _clean_text(row.get("work_type"))
        if work_type not in WORK_TYPES:
            err("invalid_work_type", f"work_type must be one of {WORK_TYPES}", "work_type")

        worker_kind = _clean_text(row.get("worker_kind"))
        if worker_kind not in WORKER_KINDS:
            err("invalid_worker_kind", f"worker_kind must be one of {WORKER_KINDS}", "worker_kind")

        resource_source = _clean_text(row.get("resource_source"))
        if resource_source not in RESOURCE_SOURCES:
            err(
                "invalid_resource_source",
                f"resource_source must be one of {RESOURCE_SOURCES}",
                "resource_source",
            )

        techs = _clean_text(row.get("techs"))
        planned_civ = _clean_text(row.get("planned_civ"))
        planned_age = _clean_text(row.get("planned_age"))
        if not techs:
            err("missing_plan_field", "techs is required (use 'none' if none)", "techs")
        if not planned_civ:
            err("missing_plan_field", "planned_civ is required", "planned_civ")
        if not planned_age:
            err("missing_plan_field", "planned_age is required", "planned_age")

        planned_dist, planned_dist_err = _parse_non_neg_float(row.get("planned_round_trip_tiles"))
        if planned_dist_err or planned_dist is None:
            err(
                "invalid_planned_distance",
                planned_dist_err or "planned_round_trip_tiles is required",
                "planned_round_trip_tiles",
            )

        raw_status = _clean_text(row.get("status"))
        other_measured_non_blank = [
            col for col in MEASURED_COLUMNS if col != "status" and not _is_blank(row.get(col))
        ]

        if raw_status == "":
            if other_measured_non_blank:
                err(
                    "missing_status",
                    f"status is empty while measurement columns are populated: {other_measured_non_blank}",
                    "status",
                )
            effective_status = "unmeasured"
        elif raw_status == "unmeasured":
            forbidden_non_blank = [
                col for col in _UNMEASURED_FORBIDDEN_COLUMNS if not _is_blank(row.get(col))
            ]
            if forbidden_non_blank:
                err(
                    "unmeasured_has_measurements",
                    f"unmeasured trial must leave measurement columns blank: {forbidden_non_blank}",
                    "status",
                )
            effective_status = "unmeasured"
        elif raw_status in STATUSES:
            effective_status = raw_status
        else:
            err("invalid_status", f"status must be blank or one of {STATUSES}", "status")
            effective_status = raw_status

        parsed: dict[str, Any] = {
            "row_index": idx,
            "trial_id": trial_id,
            "pair_id": pair_id,
            "pair_role": pair_role,
            "replicate": replicate,
            "work_type": work_type,
            "worker_kind": worker_kind,
            "resource_source": resource_source,
            "techs": techs,
            "planned_civ": planned_civ,
            "planned_age": planned_age,
            "planned_round_trip_tiles": planned_dist,
            "status": effective_status,
            "evidence_source": None,
            "evidence_ref": None,
            "game_version": None,
            "observed_civ": None,
            "timebase": None,
            "initial_time_ms": None,
            "initial_stock": None,
            "initial_node_amount": None,
            "first_work_ms": None,
            "full_load_ms": None,
            "return_start_ms": None,
            "first_dropoff_ms": None,
            "carry_load": None,
            "delivered_amount": None,
            "round_trip_tiles": None,
            "notes": _clean_text(row.get("notes")),
        }

        if effective_status == "unmeasured" or effective_status not in STATUSES:
            parsed_rows.append(parsed)
            if pair_id and pair_role in PAIR_ROLES and pair_role not in pair_members[pair_id]:
                pair_members[pair_id][pair_role] = parsed
            continue

        # Required observation metadata for ok / blocked / ship_lost / true_zero.
        ev_source = _clean_text(row.get("evidence_source"))
        ev_ref = _clean_text(row.get("evidence_ref"))
        game_version = _clean_text(row.get("game_version"))
        observed_civ = _clean_text(row.get("observed_civ"))
        timebase = _clean_text(row.get("timebase"))

        if ev_source not in EVIDENCE_SOURCES:
            err(
                "invalid_evidence_source",
                f"evidence_source must be one of {EVIDENCE_SOURCES}",
                "evidence_source",
            )
        if not ev_ref:
            err("missing_field", "evidence_ref is required for observed trials", "evidence_ref")
        if not game_version:
            err("missing_field", "game_version is required for observed trials", "game_version")
        if not observed_civ:
            err("missing_field", "observed_civ is required for observed trials", "observed_civ")
        if timebase not in TIMEBASES:
            err("invalid_timebase", f"timebase must be one of {TIMEBASES}", "timebase")

        # Anti-simulation-as-live-evidence guards.
        if ev_source == "live_game":
            if timebase == "sim_tick_ms":
                err(
                    "sim_output_as_live_evidence",
                    "live_game trial cannot use sim_tick_ms timebase",
                    "timebase",
                )
            lower_ref = ev_ref.lower()
            if any(lower_ref.startswith(prefix) for prefix in _NON_LIVE_REF_PREFIXES):
                err(
                    "sim_output_as_live_evidence",
                    f"live_game evidence_ref {ev_ref!r} looks like simulator/synthetic output",
                    "evidence_ref",
                )

        if planned_civ and planned_civ.lower() != "generic" and observed_civ:
            if observed_civ.lower() != planned_civ.lower():
                err(
                    "observed_civ_mismatch",
                    f"observed_civ {observed_civ!r} does not match planned_civ {planned_civ!r}",
                    "observed_civ",
                )

        init_t, init_t_err = _parse_non_neg_int(row.get("initial_time_ms"))
        if init_t_err or init_t is None:
            err("invalid_initial_time", init_t_err or "initial_time_ms is required", "initial_time_ms")

        init_stock, init_stock_err = _parse_non_neg_int(row.get("initial_stock"))
        if init_stock_err or init_stock is None:
            err(
                "invalid_initial_stock",
                init_stock_err or "initial_stock is required",
                "initial_stock",
            )

        init_node, init_node_err = _parse_non_neg_int(row.get("initial_node_amount"), allow_dash=True)
        if init_node_err:
            err("invalid_initial_node_amount", init_node_err, "initial_node_amount")

        rt_dist, rt_dist_err = _parse_non_neg_float(row.get("round_trip_tiles"))
        if rt_dist_err or rt_dist is None:
            err("invalid_round_trip_tiles", rt_dist_err or "round_trip_tiles is required", "round_trip_tiles")

        if ev_ref and isinstance(init_t, int):
            ev_key = (ev_ref, init_t)
            if ev_key in seen_evidence_starts:
                err(
                    "duplicate_evidence_timestamp",
                    f"duplicate (evidence_ref, initial_time_ms)={ev_key!r} already used by {seen_evidence_starts[ev_key]}",
                    "evidence_ref",
                )
            else:
                seen_evidence_starts[ev_key] = trial_id or f"row:{idx}"

        milestones: dict[str, int | str | None] = {}
        for mcol in MILESTONES:
            mval, merr = _parse_non_neg_int(row.get(mcol), allow_dash=True)
            if merr:
                err("invalid_timestamp", merr, mcol)
            milestones[mcol] = mval

        allow_dash_load = effective_status in ("blocked", "ship_lost")
        carry_load, carry_err = _parse_non_neg_int(row.get("carry_load"), allow_dash=allow_dash_load)
        if carry_err:
            err("invalid_carry_load", carry_err, "carry_load")
        delivered, deliv_err = _parse_non_neg_int(
            row.get("delivered_amount"), allow_dash=allow_dash_load
        )
        if deliv_err:
            err("invalid_delivered_amount", deliv_err, "delivered_amount")

        # Status-specific requirements and invariants.
        fw = milestones["first_work_ms"]
        fl = milestones["full_load_ms"]
        rs = milestones["return_start_ms"]
        fd = milestones["first_dropoff_ms"]

        if effective_status == "ok":
            for mcol in MILESTONES:
                if not isinstance(milestones[mcol], int):
                    err(
                        "missing_milestone",
                        f"completed 'ok' trial requires integer {mcol}",
                        mcol,
                    )
            if not isinstance(carry_load, int) or carry_load <= 0:
                err(
                    "invalid_carry_load",
                    "completed 'ok' trial requires carry_load > 0 (use true_zero/blocked/ship_lost for zero)",
                    "carry_load",
                )
            if not isinstance(delivered, int) or delivered <= 0:
                err(
                    "invalid_delivered_amount",
                    "completed 'ok' trial requires delivered_amount > 0 (use true_zero/blocked/ship_lost for zero)",
                    "delivered_amount",
                )
            if isinstance(fw, int) and isinstance(fl, int) and fl <= fw:
                err(
                    "timing_order_error",
                    f"full_load_ms ({fl}) must be strictly greater than first_work_ms ({fw}) for positive carry",
                    "full_load_ms",
                )
            if isinstance(init_node, int) and isinstance(delivered, int) and delivered > init_node:
                err(
                    "delivered_exceeds_node",
                    f"delivered_amount ({delivered}) exceeds initial_node_amount ({init_node})",
                    "delivered_amount",
                )
            if isinstance(carry_load, int) and isinstance(delivered, int) and delivered > carry_load:
                warn(
                    "delivered_exceeds_carry",
                    f"delivered_amount ({delivered}) exceeds carry_load ({carry_load}); verify civ/dropoff bonus",
                    "delivered_amount",
                )
            if (
                isinstance(rs, int)
                and isinstance(fd, int)
                and rs == fd
                and rt_dist is not None
                and rt_dist > 0
            ):
                warn(
                    "zero_return_duration",
                    "first_dropoff_ms equals return_start_ms despite positive round_trip_tiles",
                    "first_dropoff_ms",
                )
            if (
                planned_dist is not None
                and rt_dist is not None
                and abs(rt_dist - planned_dist) > 2.0
            ):
                warn(
                    "distance_deviation_from_plan",
                    (
                        f"measured round_trip_tiles ({rt_dist}) deviates from "
                        f"planned_round_trip_tiles ({planned_dist}) by more than 2.0 tiles"
                    ),
                    "round_trip_tiles",
                )

        elif effective_status == "true_zero":
            if delivered != 0:
                err(
                    "true_zero_requires_zero_delivery",
                    "true_zero trial must record explicit delivered_amount = 0",
                    "delivered_amount",
                )
            if not isinstance(carry_load, int):
                err(
                    "true_zero_requires_explicit_carry",
                    "true_zero trial must record explicit integer carry_load (>= 0)",
                    "carry_load",
                )
            if isinstance(fd, int):
                err(
                    "true_zero_has_dropoff_time",
                    "true_zero trial with zero delivery must record first_dropoff_ms as '-' or blank",
                    "first_dropoff_ms",
                )
            if carry_load == 0 and isinstance(fl, int):
                err(
                    "true_zero_full_load_conflict",
                    "true_zero trial with carry_load = 0 cannot record full_load_ms",
                    "full_load_ms",
                )

        elif effective_status in ("blocked", "ship_lost"):
            if isinstance(fd, int):
                err(
                    "incident_has_dropoff",
                    f"{effective_status} trial cannot record a completed first_dropoff_ms",
                    "first_dropoff_ms",
                )
            if isinstance(delivered, int) and delivered > 0:
                err(
                    "incident_has_positive_delivery",
                    f"{effective_status} trial cannot record positive delivered_amount ({delivered})",
                    "delivered_amount",
                )

        # Milestone dependency and chronological ordering checks (applies across ALL observed statuses).
        if isinstance(fl, int) and not isinstance(fw, int):
            err(
                "missing_preceding_milestone",
                "full_load_ms cannot be set without first_work_ms",
                "full_load_ms",
            )
        if isinstance(rs, int) and not isinstance(fw, int):
            err(
                "missing_preceding_milestone",
                "return_start_ms cannot be set without first_work_ms",
                "return_start_ms",
            )
        if isinstance(fd, int) and not (isinstance(fw, int) and isinstance(rs, int)):
            err(
                "missing_preceding_milestone",
                "first_dropoff_ms requires first_work_ms and return_start_ms",
                "first_dropoff_ms",
            )

        chain = [
            ("initial_time_ms", init_t),
            ("first_work_ms", fw),
            ("full_load_ms", fl),
            ("return_start_ms", rs),
            ("first_dropoff_ms", fd),
        ]
        prev_name: str | None = None
        prev_val: int | None = None
        for cname, cval in chain:
            if isinstance(cval, int):
                if prev_val is not None and cval < prev_val:
                    err(
                        "timing_order_error",
                        f"{cname} ({cval}) is earlier than {prev_name} ({prev_val})",
                        cname,
                    )
                prev_name, prev_val = cname, cval

        parsed.update(
            {
                "evidence_source": ev_source,
                "evidence_ref": ev_ref,
                "game_version": game_version,
                "observed_civ": observed_civ,
                "timebase": timebase,
                "initial_time_ms": init_t,
                "initial_stock": init_stock,
                "initial_node_amount": init_node if isinstance(init_node, int) else None,
                "first_work_ms": fw if isinstance(fw, int) else None,
                "full_load_ms": fl if isinstance(fl, int) else None,
                "return_start_ms": rs if isinstance(rs, int) else None,
                "first_dropoff_ms": fd if isinstance(fd, int) else None,
                "carry_load": carry_load if isinstance(carry_load, int) else None,
                "delivered_amount": delivered if isinstance(delivered, int) else None,
                "round_trip_tiles": rt_dist,
            }
        )
        parsed_rows.append(parsed)
        if pair_id and pair_role in PAIR_ROLES and pair_role not in pair_members[pair_id]:
            pair_members[pair_id][pair_role] = parsed

    # Cross-arm pair integrity checks.
    for pair_id, arms in pair_members.items():
        if set(arms) != set(PAIR_ROLES):
            missing_roles = sorted(set(PAIR_ROLES) - set(arms))
            _issue(
                errors,
                pair_id=pair_id,
                code="incomplete_pair_definition",
                message=f"pair {pair_id!r} is missing partner role(s): {missing_roles}",
                field="pair_role",
            )
            continue
        ctrl = arms["control"]
        var = arms["variant"]
        if ctrl["work_type"] != var["work_type"]:
            _issue(
                errors,
                pair_id=pair_id,
                code="pair_work_type_mismatch",
                message=f"control ({ctrl['work_type']}) and variant ({var['work_type']}) differ in work_type",
                field="work_type",
            )
        if ctrl["status"] != "unmeasured" and var["status"] != "unmeasured":
            if ctrl["game_version"] != var["game_version"]:
                _issue(
                    errors,
                    pair_id=pair_id,
                    code="pair_version_mismatch",
                    message=(
                        f"control game_version ({ctrl['game_version']!r}) != "
                        f"variant game_version ({var['game_version']!r})"
                    ),
                    field="game_version",
                )
            if ctrl["timebase"] != var["timebase"]:
                _issue(
                    errors,
                    pair_id=pair_id,
                    code="pair_timebase_mismatch",
                    message=(
                        f"control timebase ({ctrl['timebase']!r}) != "
                        f"variant timebase ({var['timebase']!r})"
                    ),
                    field="timebase",
                )
            if ctrl["evidence_source"] != var["evidence_source"]:
                _issue(
                    errors,
                    pair_id=pair_id,
                    code="pair_evidence_source_mismatch",
                    message=(
                        f"control evidence_source ({ctrl['evidence_source']!r}) != "
                        f"variant evidence_source ({var['evidence_source']!r})"
                    ),
                    field="evidence_source",
                )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "parsed_rows": parsed_rows,
    }


def _arm_metrics(arm: dict[str, Any]) -> dict[str, Any]:
    base = {
        "trial_id": arm["trial_id"],
        "status": arm["status"],
        "evidence_source": arm["evidence_source"],
        "observed_civ": arm["observed_civ"],
        "game_version": arm["game_version"],
        "timebase": arm["timebase"],
        "round_trip_tiles": arm["round_trip_tiles"],
        "carry_load": arm["carry_load"],
        "delivered_amount": arm["delivered_amount"],
    }
    if arm["status"] != "ok":
        return base
    req_ints = (
        arm["initial_time_ms"],
        arm["first_work_ms"],
        arm["full_load_ms"],
        arm["return_start_ms"],
        arm["first_dropoff_ms"],
        arm["carry_load"],
        arm["delivered_amount"],
    )
    if not all(isinstance(v, int) for v in req_ints):
        return base
    gather_ms = arm["full_load_ms"] - arm["first_work_ms"]
    turnaround_ms = arm["return_start_ms"] - arm["full_load_ms"]
    return_ms = arm["first_dropoff_ms"] - arm["return_start_ms"]
    cycle_ms = arm["first_dropoff_ms"] - arm["first_work_ms"]
    elapsed_ms = arm["first_dropoff_ms"] - arm["initial_time_ms"]
    if gather_ms <= 0 or cycle_ms <= 0 or arm["carry_load"] <= 0 or arm["delivered_amount"] <= 0:
        return base
    base.update(
        {
            "gather_ms": gather_ms,
            "turnaround_ms": turnaround_ms,
            "return_ms": return_ms,
            "cycle_ms": cycle_ms,
            "elapsed_from_initial_ms": elapsed_ms,
            "gather_rate_per_s": round(arm["carry_load"] / (gather_ms / 1000.0), 6),
            "effective_delivery_rate_per_s": round(
                arm["delivered_amount"] / (cycle_ms / 1000.0), 6
            ),
        }
    )
    return base


def summarize_rows(
    rows: list[dict[str, Any]],
    *,
    min_pairs: int = DEFAULT_MIN_PAIRS,
) -> dict[str, Any]:
    """Validate and summarize paired economy trials, clearly marking uncalibrated states."""
    if type(min_pairs) is not int or min_pairs < 1:
        raise ValueError("min_pairs must be an integer >= 1")

    check = validate_rows(rows)
    parsed = check["parsed_rows"]
    template_only = is_unfilled_template(rows)

    status_counts = Counter({s: 0 for s in STATUSES})
    source_counts = Counter({"live_game": 0, "sim": 0, "synthetic": 0, "none": 0})
    live_refs: set[str] = set()

    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for item in parsed:
        if item["status"] in status_counts:
            status_counts[item["status"]] += 1
        src = item["evidence_source"] or "none"
        if src in source_counts:
            source_counts[src] += 1
        if item["evidence_source"] == "live_game" and item["evidence_ref"]:
            live_refs.add(item["evidence_ref"])
        if item["pair_id"] and item["pair_role"] in PAIR_ROLES:
            by_pair[item["pair_id"]][item["pair_role"]] = item

    work_stats: dict[str, dict[str, Any]] = {}
    for wt in WORK_TYPES:
        work_stats[wt] = {
            "planned_pairs": 0,
            "complete_live_pairs": 0,
            "complete_non_live_pairs": 0,
            "true_zero_live_pairs": 0,
            "non_live_trials": 0,
            "status_counts": {s: 0 for s in STATUSES},
            "min_pairs_required": min_pairs,
            "sufficient_live_samples": False,
            "status": "uncalibrated",
        }

    present_work_types: set[str] = set()
    pair_summaries: list[dict[str, Any]] = []
    complete_live_pairs = 0
    complete_non_live_pairs = 0
    true_zero_live_pairs = 0

    for item in parsed:
        wt = item["work_type"]
        if wt in work_stats:
            present_work_types.add(wt)
            if item["status"] in STATUSES:
                work_stats[wt]["status_counts"][item["status"]] += 1
            if item["evidence_source"] in ("sim", "synthetic"):
                work_stats[wt]["non_live_trials"] += 1

    for pair_id in sorted(by_pair):
        arms = by_pair[pair_id]
        if set(arms) != set(PAIR_ROLES):
            continue
        ctrl, var = arms["control"], arms["variant"]
        wt = ctrl["work_type"]
        if wt in work_stats:
            work_stats[wt]["planned_pairs"] += 1

        both_ok = ctrl["status"] == "ok" and var["status"] == "ok"
        both_observed_zero_or_ok = (
            ctrl["status"] in ("ok", "true_zero")
            and var["status"] in ("ok", "true_zero")
            and (ctrl["status"] == "true_zero" or var["status"] == "true_zero")
        )
        same_source = ctrl["evidence_source"] == var["evidence_source"]
        is_live = same_source and ctrl["evidence_source"] == "live_game"
        is_non_live = same_source and ctrl["evidence_source"] in ("sim", "synthetic")

        if both_ok and is_live:
            complete_live_pairs += 1
            if wt in work_stats:
                work_stats[wt]["complete_live_pairs"] += 1
        elif both_ok and is_non_live:
            complete_non_live_pairs += 1
            if wt in work_stats:
                work_stats[wt]["complete_non_live_pairs"] += 1
        elif both_observed_zero_or_ok and is_live:
            true_zero_live_pairs += 1
            if wt in work_stats:
                work_stats[wt]["true_zero_live_pairs"] += 1

        ctrl_m = _arm_metrics(ctrl)
        var_m = _arm_metrics(var)
        delta: dict[str, Any] | None = None
        if (
            both_ok
            and same_source
            and "gather_rate_per_s" in ctrl_m
            and "gather_rate_per_s" in var_m
        ):
            delta = {
                "carry_load_delta": var["carry_load"] - ctrl["carry_load"],
                "delivered_amount_delta": var["delivered_amount"] - ctrl["delivered_amount"],
                "gather_ms_delta": var_m["gather_ms"] - ctrl_m["gather_ms"],
                "return_ms_delta": var_m["return_ms"] - ctrl_m["return_ms"],
                "cycle_ms_delta": var_m["cycle_ms"] - ctrl_m["cycle_ms"],
                "gather_rate_ratio": round(
                    var_m["gather_rate_per_s"] / ctrl_m["gather_rate_per_s"], 6
                ),
                "effective_delivery_rate_ratio": round(
                    var_m["effective_delivery_rate_per_s"]
                    / ctrl_m["effective_delivery_rate_per_s"],
                    6,
                ),
            }
        elif (
            both_observed_zero_or_ok
            and same_source
            and isinstance(ctrl["carry_load"], int)
            and isinstance(var["carry_load"], int)
            and isinstance(ctrl["delivered_amount"], int)
            and isinstance(var["delivered_amount"], int)
        ):
            delta = {
                "carry_load_delta": var["carry_load"] - ctrl["carry_load"],
                "delivered_amount_delta": var["delivered_amount"] - ctrl["delivered_amount"],
            }

        pair_summaries.append(
            {
                "pair_id": pair_id,
                "work_type": wt,
                "evidence_source": ctrl["evidence_source"] if same_source else "mixed_or_none",
                "usable_for_calibration": bool(check["valid"] and both_ok and is_live),
                "control": ctrl_m,
                "variant": var_m,
                "delta": delta,
            }
        )

    missing_work_types = [wt for wt in WORK_TYPES if wt not in present_work_types]

    for wt, stats in work_stats.items():
        if wt not in present_work_types:
            stats["status"] = "uncalibrated"
            stats["sufficient_live_samples"] = False
            continue
        sufficient = (
            check["valid"]
            and stats["complete_live_pairs"] >= min_pairs
            and stats["non_live_trials"] == 0
        )
        stats["sufficient_live_samples"] = sufficient
        stats["status"] = "ready_for_review" if sufficient else "uncalibrated"

    reasons: list[str] = []
    if not check["valid"]:
        reasons.append("validation_errors")
    if not rows:
        reasons.append("empty_sheet")
    if template_only:
        reasons.append("template_only")
    if source_counts["sim"] > 0:
        reasons.append("simulation_output_not_live_evidence")
    if source_counts["synthetic"] > 0:
        reasons.append("synthetic_data_not_live_evidence")
    if missing_work_types:
        reasons.append("missing_work_types")
    if any(
        wt in present_work_types and work_stats[wt]["complete_live_pairs"] < min_pairs
        for wt in WORK_TYPES
    ):
        reasons.append("insufficient_live_pairs")
    if status_counts["unmeasured"] > 0 and not template_only:
        reasons.append("unmeasured_trials_present")

    if not check["valid"]:
        calibration_status = "invalid"
        calibration_label = "校验未通过 (invalid)"
    elif not reasons:
        calibration_status = "ready_for_review"
        calibration_label = "样本齐备待人工复核 (ready_for_review)"
    else:
        calibration_status = "uncalibrated"
        calibration_label = "未校准 (uncalibrated)"

    return {
        "schema": SUMMARY_SCHEMA_VERSION,
        "valid": check["valid"],
        "calibrated": False,
        "calibration_status": calibration_status,
        "calibration_label": calibration_label,
        "uncalibrated_reasons": reasons,
        "template_only": template_only,
        "min_pairs_required": min_pairs,
        "counts": {
            "trials": len(rows),
            "pairs": len(pair_summaries),
            "by_status": dict(status_counts),
            "by_evidence_source": dict(source_counts),
            "distinct_live_evidence_refs": len(live_refs),
            "complete_live_pairs": complete_live_pairs,
            "complete_non_live_pairs": complete_non_live_pairs,
            "true_zero_live_pairs": true_zero_live_pairs,
        },
        "missing_work_types": missing_work_types,
        "by_work_type": {wt: work_stats[wt] for wt in WORK_TYPES},
        "pairs": pair_summaries,
        "errors": check["errors"],
        "warnings": check["warnings"],
    }


def format_summary_csv(report: dict[str, Any]) -> str:
    """Serialize per-work-type calibration summary to CSV text."""
    lines: list[str] = []

    class _Buffer:
        def write(self, text: str) -> int:
            lines.append(text)
            return len(text)

    writer = csv.DictWriter(_Buffer(), fieldnames=SUMMARY_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    overall = report["calibration_status"]
    for wt in WORK_TYPES:
        entry = report["by_work_type"][wt]
        sc = entry["status_counts"]
        writer.writerow(
            {
                "work_type": wt,
                "planned_pairs": entry["planned_pairs"],
                "complete_live_pairs": entry["complete_live_pairs"],
                "complete_non_live_pairs": entry["complete_non_live_pairs"],
                "true_zero_live_pairs": entry["true_zero_live_pairs"],
                "unmeasured": sc["unmeasured"],
                "ok": sc["ok"],
                "blocked": sc["blocked"],
                "ship_lost": sc["ship_lost"],
                "true_zero": sc["true_zero"],
                "min_pairs_required": entry["min_pairs_required"],
                "status": entry["status"],
                "overall_calibration_status": overall,
            }
        )
    return "".join(lines)


def _write_text(path: Path, text: str, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Generate a blank-measurement trial sheet (CSV or JSON)")
    p_plan.add_argument("output", type=Path, help="Output .csv or .json path")
    p_plan.add_argument("--replicates", type=int, default=1, help="Replicates per pair (default: 1)")
    p_plan.add_argument(
        "--work-types",
        help="Comma-separated subset of work types: " + ",".join(WORK_TYPES),
    )
    p_plan.add_argument("--format", choices=("csv", "json"), dest="fmt", default=None)
    p_plan.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing file")

    for name, help_text in (
        ("check", "Validate a trial sheet and report errors, warnings, and calibration readiness"),
        ("summary", "Validate and summarize paired metrics and sample sufficiency"),
    ):
        p_cmd = sub.add_parser(name, help=help_text)
        p_cmd.add_argument("sheet", type=Path, help="Input .csv or .json sheet path")
        p_cmd.add_argument("--input-format", choices=("csv", "json"), default=None)
        p_cmd.add_argument("--min-pairs", type=int, default=DEFAULT_MIN_PAIRS)
        p_cmd.add_argument("--format", choices=("json", "csv"), dest="out_fmt", default="json")
        p_cmd.add_argument("--output", type=Path, default=None, help="Optional output file path")
        p_cmd.add_argument("--overwrite", action="store_true", help="Allow overwriting --output")

    args = cli.parse_args(argv)
    try:
        if args.command == "plan":
            selected = (
                [s.strip() for s in args.work_types.split(",") if s.strip()]
                if args.work_types
                else None
            )
            rows = build_plan(replicates=args.replicates, work_types=selected)
            out_path = write_sheet(args.output, rows, fmt=args.fmt, overwrite=args.overwrite)
            report = summarize_rows(rows)
            payload = {
                "command": "plan",
                "output": str(out_path),
                "format": detect_format(out_path, args.fmt),
                "trials": len(rows),
                "pairs": report["counts"]["pairs"],
                "template_only": report["template_only"],
                "calibration_status": report["calibration_status"],
                "calibration_label": report["calibration_label"],
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        rows = read_sheet(args.sheet, fmt=args.input_format)
        report = summarize_rows(rows, min_pairs=args.min_pairs)
        if args.command == "check" and args.out_fmt == "json":
            # Keep check output focused on validation + coverage without full per-pair table.
            output_obj = {k: v for k, v in report.items() if k != "pairs"}
            rendered = json.dumps(output_obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        elif args.out_fmt == "csv":
            rendered = format_summary_csv(report)
        else:
            rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

        if args.output is not None:
            _write_text(args.output, rendered, overwrite=args.overwrite)
        else:
            sys.stdout.write(rendered)
        return 0 if report["valid"] else 1
    except (OSError, ValueError, csv.Error) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
