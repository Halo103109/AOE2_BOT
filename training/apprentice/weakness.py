"""Composable policy freeze and evidence-gated weakness selection.

Experimental governance module only: decides whether each skill stays frozen,
needs better validation evidence, needs execution-layer fixes first, or may
enter level-matched training research, and verifies candidate changes without
auto-training, auto-deploying, or certifying real-game strength.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite
from random import Random

SCHEMA_DECLARATION = "apprentice.skill-declaration.v1"
SCHEMA_ASSESSMENT = "apprentice.weakness-assessment.v1"
SCHEMA_FREEZE_PLAN = "apprentice.freeze-plan.v1"
SCHEMA_VERIFICATION = "apprentice.candidate-verification.v1"

VERDICT_KEEP = "keep"
VERDICT_MISSING_EVIDENCE = "missing_evidence"
VERDICT_OPTIMIZE = "optimize"
VERDICT_FIX_EXECUTION = "fix_execution"
VERDICTS = (
    VERDICT_KEEP,
    VERDICT_MISSING_EVIDENCE,
    VERDICT_OPTIMIZE,
    VERDICT_FIX_EXECUTION,
)

ENV_UNCALIBRATED_SIM = "uncalibrated_sim"
ENV_CALIBRATED_SIM = "calibrated_sim"
ENV_REAL_GAME = "real_game"
ENVIRONMENTS = (ENV_UNCALIBRATED_SIM, ENV_CALIBRATED_SIM, ENV_REAL_GAME)

LEVEL_NONE = "none"
LEVEL_OFFLINE_SIM = "offline_sim_research"
LEVEL_CALIBRATED_SIM = "calibrated_sim_training"
LEVEL_REAL_GAME = "real_game_training"
TRAINING_LEVELS = (
    LEVEL_NONE,
    LEVEL_OFFLINE_SIM,
    LEVEL_CALIBRATED_SIM,
    LEVEL_REAL_GAME,
)
ENV_TO_TRAINING_LEVEL = {
    ENV_UNCALIBRATED_SIM: LEVEL_OFFLINE_SIM,
    ENV_CALIBRATED_SIM: LEVEL_CALIBRATED_SIM,
    ENV_REAL_GAME: LEVEL_REAL_GAME,
}

SPLITS = ("train", "validation", "final")
REQUIRED_EXECUTOR_ROLES = ("rule", "student", "teacher")
DIRECTIONS = ("higher", "lower")
EPS = 1e-12

GOVERNANCE_NOTE = (
    "Experimental governance record only: never launches training, never "
    "deploys policies, and never certifies real-game strength from "
    "uncalibrated simulation."
)


def canonical_digest(value) -> str:
    """Return a deterministic SHA-256 hex digest for canonical JSON data."""
    raw = (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf8")
    return sha256(raw).hexdigest()


def _r(value: float) -> float:
    return round(float(value), 6) + 0.0


def _text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _num(value, name: str, *, nonneg: bool = False, positive: bool = False,
         upper: float | None = None) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if nonneg and out < 0.0:
        raise ValueError(f"{name} must be non-negative")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be positive")
    if upper is not None and out > upper:
        raise ValueError(f"{name} must be <= {upper}")
    return out


def _int(value, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _bool(value, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")
    return value


def _summary(raw, name: str, *, allow_none: bool = False) -> dict | None:
    if raw is None and allow_none:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a dict")
    item = dict(raw)
    item["id"] = _text(item.get("id"), f"{name}.id")
    item["digest"] = _text(item.get("digest"), f"{name}.digest")
    if "kind" in item and item["kind"] is not None:
        item["kind"] = _text(item["kind"], f"{name}.kind")
    return item


def _percentile(ordered: list[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _governance(environment: str) -> dict:
    return dict(
        mode="experimental_governance",
        auto_train=False,
        auto_deploy=False,
        calibrated=environment != ENV_UNCALIBRATED_SIM,
        certified_real_game=False,
        note=GOVERNANCE_NOTE,
    )


def _validate_thresholds(raw, metrics: dict[str, str], *, for_verify: bool = False) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("thresholds must be a dict")
    out = dict(raw)
    out["min_layouts"] = _int(raw.get("min_layouts"), "thresholds.min_layouts", minimum=1)
    out["min_cases_per_layout"] = _int(
        raw.get("min_cases_per_layout"), "thresholds.min_cases_per_layout", minimum=1
    )
    out["require_balanced_layouts"] = _bool(
        raw.get("require_balanced_layouts"), "thresholds.require_balanced_layouts"
    )
    ratio_raw = raw.get("max_layout_imbalance_ratio", 1.0)
    out["max_layout_imbalance_ratio"] = _num(
        ratio_raw, "thresholds.max_layout_imbalance_ratio", positive=True
    )
    if out["max_layout_imbalance_ratio"] < 1.0:
        raise ValueError("thresholds.max_layout_imbalance_ratio must be >= 1.0")
    out["require_mirrors"] = _bool(raw.get("require_mirrors"), "thresholds.require_mirrors")
    out["mirror_tolerance"] = _num(
        raw.get("mirror_tolerance"), "thresholds.mirror_tolerance", nonneg=True
    )
    out["max_mirror_mismatches"] = _int(
        raw.get("max_mirror_mismatches"), "thresholds.max_mirror_mismatches", minimum=0
    )
    out["max_unexplained_diff"] = _num(
        raw.get("max_unexplained_diff"), "thresholds.max_unexplained_diff", nonneg=True
    )
    out["max_rejection_rate"] = _num(
        raw.get("max_rejection_rate"), "thresholds.max_rejection_rate", nonneg=True, upper=1.0
    )
    out["max_execution_error_rate"] = _num(
        raw.get("max_execution_error_rate"),
        "thresholds.max_execution_error_rate",
        nonneg=True,
        upper=1.0,
    )
    out["min_weakness_gap"] = _num(
        raw.get("min_weakness_gap"), "thresholds.min_weakness_gap", positive=True
    )
    out["require_ci_excludes_zero"] = _bool(
        raw.get("require_ci_excludes_zero"), "thresholds.require_ci_excludes_zero"
    )
    if out["require_ci_excludes_zero"] and out["min_layouts"] < 2:
        raise ValueError("require_ci_excludes_zero requires min_layouts >= 2")
    out["min_worse_layout_share"] = _num(
        raw.get("min_worse_layout_share"),
        "thresholds.min_worse_layout_share",
        positive=True,
        upper=1.0,
    )
    raw_seed = raw.get("bootstrap_seed")
    if type(raw_seed) is not int:
        raise ValueError("thresholds.bootstrap_seed must be an integer")
    out["bootstrap_seed"] = raw_seed
    out["bootstrap_draws"] = _int(
        raw.get("bootstrap_draws"), "thresholds.bootstrap_draws", minimum=1
    )

    if for_verify or any(
        k in raw for k in (
            "min_improvement",
            "max_regression",
            "max_rejection_delta",
            "max_safety_degradation",
            "max_no_threat_degradation",
        )
    ):
        if "min_improvement" in raw or for_verify:
            out["min_improvement"] = _num(
                raw.get("min_improvement"), "thresholds.min_improvement", positive=True
            )
        if "max_regression" in raw or for_verify:
            out["max_regression"] = _num(
                raw.get("max_regression"), "thresholds.max_regression", nonneg=True
            )
        if "max_rejection_delta" in raw or for_verify:
            out["max_rejection_delta"] = _num(
                raw.get("max_rejection_delta"),
                "thresholds.max_rejection_delta",
                nonneg=True,
                upper=1.0,
            )
        for field in ("max_safety_degradation", "max_no_threat_degradation"):
            if field in raw or (for_verify and field == "max_safety_degradation"):
                limits = raw.get(field)
                if not isinstance(limits, dict):
                    raise ValueError(f"thresholds.{field} must be a dict")
                cleaned = {}
                for m, bound in limits.items():
                    if m not in metrics:
                        raise ValueError(f"thresholds.{field} references undeclared metric {m!r}")
                    cleaned[m] = _num(bound, f"thresholds.{field}.{m}", nonneg=True)
                out[field] = cleaned
    if "require_cross_skill_eval" in raw:
        out["require_cross_skill_eval"] = _bool(
            raw["require_cross_skill_eval"], "thresholds.require_cross_skill_eval"
        )
    if "require_ci_for_improvement" in raw:
        out["require_ci_for_improvement"] = _bool(
            raw["require_ci_for_improvement"], "thresholds.require_ci_for_improvement"
        )
    return out


def validate_declaration(declaration: dict) -> dict:
    """Validate and normalize a per-skill local governance declaration."""
    if not isinstance(declaration, dict):
        raise ValueError("declaration must be a dict")
    skill = _text(declaration.get("skill"), "skill")
    target = _text(declaration.get("target"), "target")
    subject = _text(declaration.get("subject"), "subject")

    raw_executors = declaration.get("executors")
    if not isinstance(raw_executors, dict):
        raise ValueError("executors must be a dict")
    missing_roles = [r for r in REQUIRED_EXECUTOR_ROLES if r not in raw_executors]
    if missing_roles:
        raise ValueError("missing executor roles: " + ", ".join(missing_roles))
    executors: dict[str, dict | None] = {}
    for role, item in raw_executors.items():
        role_name = _text(role, "executor role")
        executors[role_name] = _summary(item, f"executors.{role_name}", allow_none=True)
    if subject not in executors or executors[subject] is None:
        raise ValueError(f"subject executor {subject!r} must be present and non-None")

    raw_controls = declaration.get("controls")
    if not isinstance(raw_controls, dict) or not raw_controls:
        raise ValueError("controls must be a non-empty dict")
    controls: dict[str, dict] = {}
    for name, item in raw_controls.items():
        cname = _text(name, "control name")
        summary = _summary(item, f"controls.{cname}", allow_none=False)
        assert summary is not None
        if cname in executors and executors[cname] is not None:
            if executors[cname]["digest"] != summary["digest"]:
                raise ValueError(
                    f"executor and control digests disagree for {cname!r}"
                )
        controls[cname] = summary

    raw_scope = declaration.get("scope")
    if not isinstance(raw_scope, dict):
        raise ValueError("scope must be a dict")
    environment = _text(raw_scope.get("environment"), "scope.environment")
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unsupported environment {environment!r}")
    split = _text(raw_scope.get("split"), "scope.split")
    if split not in SPLITS:
        raise ValueError(f"unsupported split {split!r}")
    raw_metrics = raw_scope.get("metrics")
    if not isinstance(raw_metrics, dict) or not raw_metrics:
        raise ValueError("scope.metrics must be a non-empty dict")
    metrics: dict[str, str] = {}
    for m, direction in raw_metrics.items():
        mname = _text(m, "metric name")
        if direction not in DIRECTIONS:
            raise ValueError(f"metric {mname!r} direction must be 'higher' or 'lower'")
        metrics[mname] = direction
    primary_metric = _text(raw_scope.get("primary_metric"), "scope.primary_metric")
    if primary_metric not in metrics:
        raise ValueError("scope.primary_metric must be declared in scope.metrics")

    raw_refs = raw_scope.get("reference_controls")
    if not isinstance(raw_refs, (list, tuple)) or not raw_refs:
        raise ValueError("scope.reference_controls must be a non-empty list")
    refs = [_text(r, "scope.reference_controls[]") for r in raw_refs]
    if len(refs) != len(set(refs)):
        raise ValueError("scope.reference_controls contains duplicates")
    for ref in refs:
        if ref == subject:
            raise ValueError("subject cannot also be a reference control")
        if ref not in controls:
            raise ValueError(f"reference control {ref!r} not found in controls")

    expected_layouts = None
    if raw_scope.get("expected_layouts") is not None:
        raw_layouts = raw_scope["expected_layouts"]
        if not isinstance(raw_layouts, (list, tuple)) or not raw_layouts:
            raise ValueError("scope.expected_layouts must be a non-empty list when set")
        expected_layouts = [_text(x, "scope.expected_layouts[]") for x in raw_layouts]
        if len(expected_layouts) != len(set(expected_layouts)):
            raise ValueError("scope.expected_layouts contains duplicates")

    calibration_digest = raw_scope.get("calibration_digest")
    if calibration_digest is not None:
        calibration_digest = _text(calibration_digest, "scope.calibration_digest")
    requested_level = raw_scope.get("requested_training_level")
    if requested_level is not None:
        requested_level = _text(requested_level, "scope.requested_training_level")
        if requested_level not in TRAINING_LEVELS:
            raise ValueError(f"unsupported requested_training_level {requested_level!r}")
    panel_digest = raw_scope.get("panel_digest")
    if panel_digest is not None:
        panel_digest = _text(panel_digest, "scope.panel_digest")

    scope = dict(
        environment=environment,
        split=split,
        primary_metric=primary_metric,
        metrics=metrics,
        reference_controls=refs,
        expected_layouts=expected_layouts,
        calibration_digest=calibration_digest,
        requested_training_level=requested_level,
        panel_digest=panel_digest,
    )
    thresholds = _validate_thresholds(declaration.get("thresholds"), metrics)
    return dict(
        schema=SCHEMA_DECLARATION,
        skill=skill,
        target=target,
        subject=subject,
        executors=executors,
        controls=controls,
        scope=scope,
        thresholds=thresholds,
    )


def _parse_row(row, declared_metrics: dict[str, str]) -> dict:
    if not isinstance(row, dict):
        raise ValueError("each evidence row must be a dict")
    layout = _text(row.get("layout"), "row.layout")
    case = _text(row.get("case"), "row.case")
    reverse = _bool(row.get("reverse"), "row.reverse")
    policy = _text(row.get("policy"), "row.policy")
    split = _text(row.get("split"), "row.split")
    if split not in SPLITS:
        raise ValueError(f"unsupported row.split {split!r}")
    environment = _text(row.get("environment"), "row.environment")
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unsupported row.environment {environment!r}")
    evidence_kind = _text(row.get("evidence_kind"), "row.evidence_kind")

    raw_metrics = row.get("metrics")
    if not isinstance(raw_metrics, dict):
        raise ValueError("row.metrics must be a dict")
    missing_metrics = [m for m in declared_metrics if m not in raw_metrics]
    if missing_metrics:
        raise ValueError("row.metrics missing declared metrics: " + ", ".join(missing_metrics))
    metrics = {m: _num(raw_metrics[m], f"row.metrics.{m}") for m in declared_metrics}

    raw_exec = row.get("execution")
    if not isinstance(raw_exec, dict):
        raise ValueError("row.execution must be a dict")
    orders_issued = _int(raw_exec.get("orders_issued"), "row.execution.orders_issued", minimum=0)
    orders_rejected = _int(
        raw_exec.get("orders_rejected"), "row.execution.orders_rejected", minimum=0
    )
    if orders_rejected > orders_issued:
        raise ValueError("row.execution.orders_rejected cannot exceed orders_issued")
    execution_errors = _int(
        raw_exec.get("execution_errors"), "row.execution.execution_errors", minimum=0
    )
    executable = _bool(raw_exec.get("executable", True), "row.execution.executable")
    unexplained_diff = _num(
        raw_exec.get("unexplained_diff", 0.0), "row.execution.unexplained_diff", nonneg=True
    )

    layout_digest = row.get("layout_digest")
    if layout_digest is not None:
        layout_digest = _text(layout_digest, "row.layout_digest")
    policy_digest = row.get("policy_digest")
    if policy_digest is not None:
        policy_digest = _text(policy_digest, "row.policy_digest")
    no_threat = _bool(row.get("no_threat", False), "row.no_threat")
    teacher_disconnected = _bool(
        row.get("teacher_disconnected", True), "row.teacher_disconnected"
    )

    return dict(
        layout=layout,
        case=case,
        reverse=reverse,
        policy=policy,
        split=split,
        environment=environment,
        evidence_kind=evidence_kind,
        metrics=metrics,
        execution=dict(
            orders_issued=orders_issued,
            orders_rejected=orders_rejected,
            execution_errors=execution_errors,
            executable=executable,
            unexplained_diff=unexplained_diff,
        ),
        layout_digest=layout_digest,
        policy_digest=policy_digest,
        no_threat=no_threat,
        teacher_disconnected=teacher_disconnected,
    )


def _add_issue(bucket: list[str], code: str) -> None:
    if code not in bucket:
        bucket.append(code)


def _normalize_exposures(final_exposures) -> list[dict]:
    if not final_exposures:
        return []
    out = []
    for entry in final_exposures:
        if not isinstance(entry, dict):
            raise ValueError("each final_exposure entry must be a dict")
        item = dict(
            skill=_text(entry.get("skill"), "final_exposure.skill"),
            metric=_text(entry.get("metric"), "final_exposure.metric"),
            panel_digest=entry.get("panel_digest"),
        )
        if item["panel_digest"] is not None:
            item["panel_digest"] = _text(item["panel_digest"], "final_exposure.panel_digest")
        out.append(item)
    return out


def _execution_stats(rows_by_key: dict[tuple, dict]) -> dict:
    issued = sum(r["execution"]["orders_issued"] for r in rows_by_key.values())
    rejected = sum(r["execution"]["orders_rejected"] for r in rows_by_key.values())
    errors = sum(r["execution"]["execution_errors"] for r in rows_by_key.values())
    non_exec = sum(1 for r in rows_by_key.values() if not r["execution"]["executable"])
    max_diff = max(
        (r["execution"]["unexplained_diff"] for r in rows_by_key.values()),
        default=0.0,
    )
    rejection_rate = (rejected / issued) if issued > 0 else 0.0
    error_rate = (errors / issued) if issued > 0 else (1.0 if errors > 0 else 0.0)
    return dict(
        runs=len(rows_by_key),
        orders_issued=issued,
        orders_rejected=rejected,
        rejection_rate=_r(rejection_rate),
        execution_errors=errors,
        execution_error_rate=_r(error_rate),
        non_executable_runs=non_exec,
        max_unexplained_diff=_r(max_diff),
    )


def _ingest_evidence(
    rows,
    *,
    declared_metrics: dict[str, str],
    expected_env: str,
    expected_split: str,
    expected_digests: dict[str, str],
    for_selection: bool,
) -> tuple[dict[str, dict[tuple, dict]], list[str], list[str], dict]:
    """Parse, index, and validate evidence rows without mutating caller inputs."""
    if isinstance(rows, (str, bytes, dict)):
        raise ValueError("evidence rows must be an iterable of row dicts")
    parsed = [_parse_row(r, declared_metrics) for r in rows]
    evidence_issues: list[str] = []
    execution_issues: list[str] = []

    by_policy: dict[str, dict[tuple, dict]] = defaultdict(dict)
    layout_to_digest: dict[str, str] = {}
    digest_to_layouts: dict[str, set[str]] = defaultdict(set)
    exact_dups = 0
    conflict_dups = 0

    if not parsed:
        _add_issue(evidence_issues, "empty_evidence")

    for r in parsed:
        if r["evidence_kind"] != "execution":
            _add_issue(evidence_issues, "imitation_only_not_execution")
        if not r["teacher_disconnected"]:
            _add_issue(evidence_issues, "teacher_still_connected")
        if r["environment"] != expected_env:
            _add_issue(evidence_issues, "mixed_environments")
        if for_selection:
            if r["split"] == "final":
                _add_issue(evidence_issues, "final_split_forbidden_for_selection")
            elif r["split"] != "validation":
                _add_issue(evidence_issues, "non_validation_split_for_selection")
        elif r["split"] != expected_split:
            _add_issue(evidence_issues, "split_mismatch")

        exp_digest = expected_digests.get(r["policy"])
        if exp_digest is not None and r["policy_digest"] is not None:
            if r["policy_digest"] != exp_digest:
                _add_issue(evidence_issues, "policy_digest_mismatch")

        if r["layout_digest"] is not None:
            prev_ld = layout_to_digest.get(r["layout"])
            if prev_ld is not None and prev_ld != r["layout_digest"]:
                _add_issue(evidence_issues, "inconsistent_layout_digest")
            layout_to_digest[r["layout"]] = r["layout_digest"]
            digest_to_layouts[r["layout_digest"]].add(r["layout"])

        key = (r["layout"], r["case"], r["reverse"])
        existing = by_policy[r["policy"]].get(key)
        if existing is not None:
            if (
                existing["metrics"] == r["metrics"]
                and existing["execution"] == r["execution"]
            ):
                exact_dups += 1
                _add_issue(evidence_issues, "duplicate_records")
            else:
                conflict_dups += 1
                _add_issue(execution_issues, "conflicting_duplicate_records")
        else:
            by_policy[r["policy"]][key] = r

    if any(len(names) > 1 for names in digest_to_layouts.values()):
        _add_issue(evidence_issues, "duplicate_layout_alias")

    meta = dict(
        row_count=len(parsed),
        duplicate_exact_count=exact_dups,
        duplicate_conflict_count=conflict_dups,
        evidence_digest=canonical_digest(parsed),
    )
    return by_policy, evidence_issues, execution_issues, meta


def _paired_summary(
    cand_rows: dict[tuple, dict],
    base_rows: dict[tuple, dict],
    *,
    metrics: dict[str, str],
    thresholds: dict,
    expected_layouts: list[str] | None,
    seed_tag: str,
) -> tuple[dict | None, list[str], list[str]]:
    """Collapse mirrors, weight layout families equally, and bootstrap CI95."""
    ev_issues: list[str] = []
    ex_issues: list[str] = []

    if not cand_rows or not base_rows:
        _add_issue(ev_issues, "unpaired_records")
        return None, ev_issues, ex_issues
    if set(cand_rows) != set(base_rows):
        _add_issue(ev_issues, "unpaired_records")
        return None, ev_issues, ex_issues

    case_dirs: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for layout, case, rev in cand_rows:
        case_dirs[(layout, case)].add(rev)

    tol = thresholds["mirror_tolerance"]
    req_mirrors = thresholds["require_mirrors"]
    by_layout: dict[str, list[tuple[str, list[dict], list[dict]]]] = defaultdict(list)
    cand_mismatches = 0
    base_mismatches = 0

    for layout, case in sorted(case_dirs):
        dirs = case_dirs[(layout, case)]
        if req_mirrors and dirs != {False, True}:
            _add_issue(ev_issues, "missing_mirror_direction")
            continue
        ordered_dirs = sorted(dirs)
        c_list = [cand_rows[(layout, case, d)] for d in ordered_dirs]
        b_list = [base_rows[(layout, case, d)] for d in ordered_dirs]
        if len(ordered_dirs) == 2:
            if any(abs(c_list[0]["metrics"][m] - c_list[1]["metrics"][m]) > tol for m in metrics):
                cand_mismatches += 1
            if any(abs(b_list[0]["metrics"][m] - b_list[1]["metrics"][m]) > tol for m in metrics):
                base_mismatches += 1
        by_layout[layout].append((case, c_list, b_list))

    layouts = sorted(by_layout)
    if expected_layouts is not None:
        exp_set, obs_set = set(expected_layouts), set(layouts)
        if exp_set - obs_set:
            _add_issue(ev_issues, "missing_expected_layouts")
        if obs_set - exp_set:
            _add_issue(ev_issues, "unexpected_layouts")

    n = len(layouts)
    if n < thresholds["min_layouts"]:
        _add_issue(ev_issues, "insufficient_layouts")
    if n == 0:
        return None, ev_issues, ex_issues

    case_counts = {lay: len(by_layout[lay]) for lay in layouts}
    min_cases = min(case_counts.values())
    max_cases = max(case_counts.values())
    if min_cases < thresholds["min_cases_per_layout"]:
        _add_issue(ev_issues, "insufficient_cases_per_layout")
    imbalance_ratio = max_cases / min_cases
    balanced = imbalance_ratio <= thresholds["max_layout_imbalance_ratio"] + EPS
    if thresholds["require_balanced_layouts"] and not balanced:
        _add_issue(ev_issues, "layout_imbalance")

    if (
        cand_mismatches > thresholds["max_mirror_mismatches"]
        or base_mismatches > thresholds["max_mirror_mismatches"]
    ):
        _add_issue(ex_issues, "unexplained_mirror_asymmetry")

    per_layout = {m: ([], [], []) for m in metrics}
    for layout in layouts:
        group = by_layout[layout]
        size = len(group)
        for m in metrics:
            c_mean = fsum(
                fsum(r["metrics"][m] for r in c_list) / len(c_list)
                for _, c_list, _ in group
            ) / size
            b_mean = fsum(
                fsum(r["metrics"][m] for r in b_list) / len(b_list)
                for _, _, b_list in group
            ) / size
            d_mean = fsum(
                fsum(
                    c_r["metrics"][m] - b_r["metrics"][m]
                    for c_r, b_r in zip(c_list, b_list, strict=True)
                ) / len(c_list)
                for _, c_list, b_list in group
            ) / size
            per_layout[m][0].append(c_mean)
            per_layout[m][1].append(b_mean)
            per_layout[m][2].append(d_mean)

    draws = thresholds["bootstrap_draws"]
    rng = Random(f"{thresholds['bootstrap_seed']}\0{seed_tag}")
    samples = [rng.choices(range(n), k=n) for _ in range(draws)] if n >= 2 else None

    metric_stats = {}
    for m, direction in metrics.items():
        c_means, b_means, d_means = per_layout[m]
        sign = 1.0 if direction == "higher" else -1.0
        # Oriented improvement: positive means cand is better than base.
        imp_means = [sign * d for d in d_means]
        better_n = sum(v > EPS for v in imp_means)
        worse_n = sum(v < -EPS for v in imp_means)
        ci95 = None
        imp_ci95 = None
        if samples is not None:
            boot_d = sorted(fsum(d_means[i] for i in idx) / n for idx in samples)
            ci95 = [_r(_percentile(boot_d, 0.025)), _r(_percentile(boot_d, 0.975))]
            boot_imp = sorted(fsum(imp_means[i] for i in idx) / n for idx in samples)
            imp_ci95 = [_r(_percentile(boot_imp, 0.025)), _r(_percentile(boot_imp, 0.975))]
        metric_stats[m] = dict(
            better=direction,
            candidate=_r(fsum(c_means) / n),
            baseline=_r(fsum(b_means) / n),
            delta=_r(fsum(d_means) / n),
            improvement=_r(fsum(imp_means) / n),
            weakness_gap=_r(-fsum(imp_means) / n),
            ci95=ci95,
            improvement_ci95=imp_ci95,
            weakness_ci95=(
                [_r(-imp_ci95[1]), _r(-imp_ci95[0])] if imp_ci95 is not None else None
            ),
            layouts_better=better_n,
            layouts_tied=n - better_n - worse_n,
            layouts_worse=worse_n,
            worse_layout_share=_r(worse_n / n),
            better_layout_share=_r(better_n / n),
        )

    summary = dict(
        layouts=layouts,
        layout_count=n,
        cases=sum(case_counts.values()),
        cases_per_layout=case_counts,
        imbalance_ratio=_r(imbalance_ratio),
        balanced=balanced,
        mirror_mismatches=dict(candidate=cand_mismatches, baseline=base_mismatches),
        ci_method="layout_cluster_percentile_bootstrap" if n >= 2 else None,
        metrics=metric_stats,
    )
    return summary, ev_issues, ex_issues


def assess_skill(declaration: dict, rows, *, final_exposures=()) -> dict:
    """Assess one skill's paired validation evidence and assign a governance verdict."""
    decl = validate_declaration(declaration)
    exposures = _normalize_exposures(final_exposures)
    scope = decl["scope"]
    thresholds = decl["thresholds"]
    subject = decl["subject"]
    primary = scope["primary_metric"]
    env = scope["environment"]

    evidence_issues: list[str] = []
    execution_issues: list[str] = []

    if scope["split"] == "final":
        _add_issue(evidence_issues, "final_split_forbidden_for_selection")
    elif scope["split"] != "validation":
        _add_issue(evidence_issues, "non_validation_split_for_selection")

    for exp in exposures:
        if exp["skill"] == decl["skill"] and exp["metric"] == primary:
            if (
                exp["panel_digest"] is None
                or scope["panel_digest"] is None
                or exp["panel_digest"] == scope["panel_digest"]
            ):
                _add_issue(evidence_issues, "final_metric_retroactive_selection")

    if env == ENV_CALIBRATED_SIM and scope["calibration_digest"] is None:
        _add_issue(evidence_issues, "missing_calibration_digest")

    allowed_level = ENV_TO_TRAINING_LEVEL[env]
    req_level = scope["requested_training_level"]
    if req_level is not None and req_level != allowed_level:
        _add_issue(evidence_issues, "training_level_exceeds_environment")

    expected_digests = {
        name: info["digest"]
        for name, info in decl["executors"].items()
        if info is not None
    }
    expected_digests.update(
        {name: info["digest"] for name, info in decl["controls"].items()}
    )

    by_policy, ingest_ev, ingest_ex, meta = _ingest_evidence(
        rows,
        declared_metrics=scope["metrics"],
        expected_env=env,
        expected_split="validation",
        expected_digests=expected_digests,
        for_selection=True,
    )
    for code in ingest_ev:
        _add_issue(evidence_issues, code)
    for code in ingest_ex:
        _add_issue(execution_issues, code)

    subj_rows = by_policy.get(subject, {})
    if not subj_rows:
        _add_issue(evidence_issues, "missing_subject_evidence")

    subj_exec = _execution_stats(subj_rows)
    if subj_rows:
        if subj_exec["non_executable_runs"] > 0:
            _add_issue(execution_issues, "action_not_executable")
        if subj_exec["rejection_rate"] > thresholds["max_rejection_rate"] + EPS:
            _add_issue(execution_issues, "excessive_order_rejection")
        if subj_exec["execution_error_rate"] > thresholds["max_execution_error_rate"] + EPS:
            _add_issue(execution_issues, "excessive_execution_errors")
        if subj_exec["max_unexplained_diff"] > thresholds["max_unexplained_diff"] + EPS:
            _add_issue(execution_issues, "unexplained_replay_discrepancy")

    comparisons: dict[str, dict] = {}
    weak_against: list[str] = []
    for ctrl in scope["reference_controls"]:
        ctrl_rows = by_policy.get(ctrl, {})
        if not ctrl_rows:
            _add_issue(evidence_issues, f"missing_control_evidence:{ctrl}")
            continue
        ctrl_exec = _execution_stats(ctrl_rows)
        if ctrl_exec["max_unexplained_diff"] > thresholds["max_unexplained_diff"] + EPS:
            _add_issue(execution_issues, "unexplained_replay_discrepancy")
        summary, pair_ev, pair_ex = _paired_summary(
            subj_rows,
            ctrl_rows,
            metrics=scope["metrics"],
            thresholds=thresholds,
            expected_layouts=scope["expected_layouts"],
            seed_tag=f"{decl['skill']}:{ctrl}",
        )
        for code in pair_ev:
            _add_issue(evidence_issues, code)
        for code in pair_ex:
            _add_issue(execution_issues, code)
        if summary is None:
            continue
        pstat = summary["metrics"][primary]
        ci = pstat["weakness_ci95"]
        ci_ok = (not thresholds["require_ci_excludes_zero"]) or (
            ci is not None and ci[0] > 0.0
        )
        confirmed = (
            pstat["weakness_gap"] >= thresholds["min_weakness_gap"] - EPS
            and pstat["worse_layout_share"] >= thresholds["min_worse_layout_share"] - EPS
            and ci_ok
        )
        summary["control"] = ctrl
        summary["control_kind"] = decl["controls"][ctrl].get("kind")
        summary["control_execution"] = ctrl_exec
        summary["confirmed_weakness"] = confirmed
        comparisons[ctrl] = summary
        if confirmed:
            weak_against.append(ctrl)

    if evidence_issues:
        verdict = VERDICT_MISSING_EVIDENCE
        training_level = LEVEL_NONE
        freeze_status = "blocked"
    elif execution_issues:
        verdict = VERDICT_FIX_EXECUTION
        training_level = LEVEL_NONE
        freeze_status = "blocked"
    elif weak_against:
        verdict = VERDICT_OPTIMIZE
        training_level = allowed_level
        freeze_status = "trainable"
    else:
        verdict = VERDICT_KEEP
        training_level = LEVEL_NONE
        freeze_status = "frozen"

    reasons = list(evidence_issues) + list(execution_issues)
    if not reasons:
        reasons = [f"weak_against:{c}" for c in weak_against] or ["stable_within_thresholds"]

    payload = dict(
        schema=SCHEMA_ASSESSMENT,
        skill=decl["skill"],
        target=decl["target"],
        subject=subject,
        verdict=verdict,
        freeze_status=freeze_status,
        eligible_for_training=verdict == VERDICT_OPTIMIZE,
        training_level=training_level,
        environment=env,
        reasons=reasons,
        evidence_issues=evidence_issues,
        execution_issues=execution_issues,
        weak_against=weak_against if verdict == VERDICT_OPTIMIZE else [],
        executors=decl["executors"],
        controls=decl["controls"],
        scope=scope,
        thresholds=thresholds,
        execution_summary=subj_exec,
        comparisons=comparisons,
        evidence_meta=meta,
        declaration_digest=canonical_digest(decl),
        governance=_governance(env),
    )
    payload["assessment_digest"] = canonical_digest(payload)
    return payload


def _verify_shared_digests(entries: list[dict]) -> None:
    seen_exec: dict[str, str] = {}
    seen_ctrl: dict[str, str] = {}
    for entry in entries:
        for info in entry["executors"].values():
            if info is None:
                continue
            prev = seen_exec.get(info["id"])
            if prev is not None and prev != info["digest"]:
                raise ValueError(f"conflicting digest for shared executor id {info['id']!r}")
            seen_exec[info["id"]] = info["digest"]
        for info in entry["controls"].values():
            prev = seen_ctrl.get(info["id"])
            if prev is not None and prev != info["digest"]:
                raise ValueError(f"conflicting digest for shared control id {info['id']!r}")
            seen_ctrl[info["id"]] = info["digest"]


def _plan_body(plan: dict) -> dict:
    return {k: v for k, v in plan.items() if k != "plan_digest"}


def build_freeze_plan(assessments, *, source_plans: list[str] | None = None) -> dict:
    """Build a fingerprinted freeze plan from per-skill assessments."""
    items = list(assessments)
    if not items:
        raise ValueError("assessments must be non-empty")
    by_skill: dict[str, dict] = {}
    for item in items:
        if not isinstance(item, dict) or item.get("schema") != SCHEMA_ASSESSMENT:
            raise ValueError("each item must be a valid skill assessment")
        expected = canonical_digest({k: v for k, v in item.items() if k != "assessment_digest"})
        if item.get("assessment_digest") != expected:
            raise ValueError(f"tampered assessment for skill {item.get('skill')!r}")
        skill = item["skill"]
        if skill in by_skill:
            raise ValueError(f"duplicate skill {skill!r} in freeze plan")
        by_skill[skill] = item

    ordered = [by_skill[k] for k in sorted(by_skill)]
    _verify_shared_digests(ordered)

    frozen_skills: dict[str, dict] = {}
    blocked_skills: dict[str, dict] = {}
    trainable_targets: dict[str, dict] = {}
    frozen_controls: dict[str, dict] = {}
    skills: dict[str, dict] = {}

    for item in ordered:
        skill = item["skill"]
        frozen_controls[skill] = item["controls"]
        snapshot = dict(
            skill=skill,
            target=item["target"],
            subject=item["subject"],
            verdict=item["verdict"],
            freeze_status=item["freeze_status"],
            training_level=item["training_level"],
            environment=item["environment"],
            executors=item["executors"],
            controls=item["controls"],
            scope=item["scope"],
            thresholds=item["thresholds"],
            reasons=item["reasons"],
            weak_against=item["weak_against"],
            assessment_digest=item["assessment_digest"],
        )
        skills[skill] = snapshot
        if item["verdict"] == VERDICT_KEEP:
            frozen_skills[skill] = snapshot
        elif item["verdict"] == VERDICT_OPTIMIZE:
            trainable_targets[skill] = snapshot
        else:
            blocked_skills[skill] = snapshot

    envs = sorted({item["environment"] for item in ordered})
    gov_env = ENV_UNCALIBRATED_SIM if ENV_UNCALIBRATED_SIM in envs else envs[0]
    plan = dict(
        schema=SCHEMA_FREEZE_PLAN,
        skills=skills,
        frozen_skills=frozen_skills,
        blocked_skills=blocked_skills,
        trainable_targets=trainable_targets,
        frozen_controls=frozen_controls,
        environments=envs,
        source_plans=list(source_plans) if source_plans else [],
        governance=_governance(gov_env),
    )
    plan["plan_digest"] = canonical_digest(_plan_body(plan))
    return plan


def select_candidates(declarations, evidence_by_skill: dict, *, final_exposures=()) -> dict:
    """Assess all declared skills and produce a composable freeze plan."""
    if not isinstance(evidence_by_skill, dict):
        raise ValueError("evidence_by_skill must be a dict keyed by skill")
    assessments = []
    for decl in declarations:
        norm = validate_declaration(decl)
        rows = evidence_by_skill.get(norm["skill"], ())
        assessments.append(assess_skill(norm, rows, final_exposures=final_exposures))
    return build_freeze_plan(assessments)


def compose_plans(plans) -> dict:
    """Compose multiple non-overlapping freeze plans into one unified plan."""
    plan_list = list(plans)
    if not plan_list:
        raise ValueError("plans must be non-empty")
    merged_skills: dict[str, dict] = {}
    source_digests: list[str] = []
    for plan in plan_list:
        if not isinstance(plan, dict) or plan.get("schema") != SCHEMA_FREEZE_PLAN:
            raise ValueError("each plan must be a valid freeze plan")
        if plan.get("plan_digest") != canonical_digest(_plan_body(plan)):
            raise ValueError("tampered or drifted freeze plan")
        source_digests.append(plan["plan_digest"])
        for skill, snap in plan["skills"].items():
            if skill in merged_skills:
                raise ValueError(f"overlapping skill {skill!r} across composed plans")
            merged_skills[skill] = snap

    ordered = [merged_skills[k] for k in sorted(merged_skills)]
    _verify_shared_digests(ordered)

    frozen_skills = {k: v for k, v in merged_skills.items() if v["verdict"] == VERDICT_KEEP}
    trainable_targets = {
        k: v for k, v in merged_skills.items() if v["verdict"] == VERDICT_OPTIMIZE
    }
    blocked_skills = {
        k: v
        for k, v in merged_skills.items()
        if v["verdict"] in (VERDICT_MISSING_EVIDENCE, VERDICT_FIX_EXECUTION)
    }
    frozen_controls = {k: merged_skills[k]["controls"] for k in sorted(merged_skills)}
    envs = sorted({v["environment"] for v in ordered})
    gov_env = ENV_UNCALIBRATED_SIM if ENV_UNCALIBRATED_SIM in envs else envs[0]
    composed = dict(
        schema=SCHEMA_FREEZE_PLAN,
        skills={k: merged_skills[k] for k in sorted(merged_skills)},
        frozen_skills={k: frozen_skills[k] for k in sorted(frozen_skills)},
        blocked_skills={k: blocked_skills[k] for k in sorted(blocked_skills)},
        trainable_targets={k: trainable_targets[k] for k in sorted(trainable_targets)},
        frozen_controls=frozen_controls,
        environments=envs,
        source_plans=source_digests,
        governance=_governance(gov_env),
    )
    composed["plan_digest"] = canonical_digest(_plan_body(composed))
    return composed


def _check_freeze_integrity(plan: dict, proposal: dict) -> dict:
    reasons: list[str] = []
    drifted_skills: list[str] = []
    drifted_controls: list[str] = []
    unauthorized_targets: list[str] = []

    if proposal.get("plan_digest") != plan["plan_digest"]:
        _add_issue(reasons, "plan_digest_mismatch")

    raw_targets = proposal.get("target_skills")
    if not isinstance(raw_targets, (list, tuple)) or not raw_targets:
        raise ValueError("proposal.target_skills must be a non-empty list")
    targets = [_text(s, "proposal.target_skills[]") for s in raw_targets]
    if len(targets) != len(set(targets)):
        raise ValueError("proposal.target_skills contains duplicates")
    target_set = set(targets)

    target_items = proposal.get("target_items", {})
    if not isinstance(target_items, dict):
        raise ValueError("proposal.target_items must be a dict")
    prop_level = _text(proposal.get("training_level"), "proposal.training_level")
    if prop_level not in TRAINING_LEVELS:
        raise ValueError(f"unsupported proposal.training_level {prop_level!r}")

    for skill in targets:
        if skill in plan["frozen_skills"]:
            unauthorized_targets.append(skill)
            _add_issue(reasons, f"touched_frozen_skill:{skill}")
        elif skill in plan["blocked_skills"]:
            unauthorized_targets.append(skill)
            _add_issue(reasons, f"touched_blocked_skill:{skill}")
        elif skill not in plan["trainable_targets"]:
            unauthorized_targets.append(skill)
            _add_issue(reasons, f"unknown_target_skill:{skill}")
        else:
            auth = plan["trainable_targets"][skill]
            if target_items.get(skill) != auth["target"]:
                _add_issue(reasons, f"target_item_mismatch:{skill}")
            if prop_level != auth["training_level"]:
                _add_issue(reasons, f"training_level_mismatch:{skill}")

    snapshot = proposal.get("skills_snapshot")
    if not isinstance(snapshot, dict):
        raise ValueError("proposal.skills_snapshot must be a dict")

    expected_skills = set(plan["skills"])
    actual_skills = set(snapshot)
    for missing in sorted(expected_skills - actual_skills):
        _add_issue(reasons, f"missing_skill_snapshot:{missing}")
    for extra in sorted(actual_skills - expected_skills):
        _add_issue(reasons, f"undeclared_skill_snapshot:{extra}")

    for skill in sorted(expected_skills & actual_skills):
        base = plan["skills"][skill]
        prop = snapshot[skill]
        if not isinstance(prop, dict):
            raise ValueError(f"skills_snapshot[{skill!r}] must be a dict")
        prop_execs = prop.get("executors")
        prop_ctrls = prop.get("controls")
        if not isinstance(prop_execs, dict) or not isinstance(prop_ctrls, dict):
            raise ValueError(f"skills_snapshot[{skill!r}] must include executors and controls")

        if prop_ctrls != base["controls"]:
            drifted_controls.append(skill)
            _add_issue(reasons, f"frozen_control_drift:{skill}")

        if skill not in target_set:
            if prop_execs != base["executors"]:
                drifted_skills.append(skill)
                if skill in plan["frozen_skills"]:
                    _add_issue(reasons, f"frozen_skill_drift:{skill}")
                else:
                    _add_issue(reasons, f"untargeted_skill_drift:{skill}")
        else:
            subj = base["subject"]
            base_other = {k: v for k, v in base["executors"].items() if k != subj}
            prop_other = {k: v for k, v in prop_execs.items() if k != subj}
            if prop_other != base_other:
                drifted_skills.append(skill)
                _add_issue(reasons, f"frozen_executor_drift:{skill}")
            _summary(prop_execs.get(subj), f"skills_snapshot.{skill}.executors.{subj}")

    return dict(
        passed=not reasons,
        reasons=reasons,
        unauthorized_targets=unauthorized_targets,
        drifted_skills=drifted_skills,
        drifted_controls=drifted_controls,
    )


def verify_candidate(
    freeze_plan: dict,
    proposal: dict,
    evidence_by_skill: dict,
    *,
    split: str = "validation",
    verify_thresholds: dict | None = None,
    no_threat_evidence: dict | None = None,
) -> dict:
    """Verify a candidate change against a freeze plan with independent guardrails."""
    if not isinstance(freeze_plan, dict) or freeze_plan.get("schema") != SCHEMA_FREEZE_PLAN:
        raise ValueError("freeze_plan must be a valid freeze plan")
    if freeze_plan.get("plan_digest") != canonical_digest(_plan_body(freeze_plan)):
        raise ValueError("freeze_plan digest mismatch (plan drifted or tampered)")
    if not isinstance(proposal, dict):
        raise ValueError("proposal must be a dict")
    if not isinstance(evidence_by_skill, dict):
        raise ValueError("evidence_by_skill must be a dict keyed by skill")
    if split not in ("validation", "final"):
        raise ValueError("verification split must be 'validation' or 'final'")

    candidate_id = _text(proposal.get("candidate_id"), "proposal.candidate_id")
    freeze_check = _check_freeze_integrity(freeze_plan, proposal)
    target_set = set(proposal["target_skills"])

    evidence_violations: list[dict] = []
    improvement_violations: list[dict] = []
    regression_violations: list[dict] = []
    rejection_violations: list[dict] = []
    safety_violations: list[dict] = []
    skill_reports: dict[str, dict] = {}
    final_exposures: list[dict] = []

    no_threat_map = no_threat_evidence or {}
    if not isinstance(no_threat_map, dict):
        raise ValueError("no_threat_evidence must be a dict when provided")

    for skill in sorted(freeze_plan["skills"]):
        base = freeze_plan["skills"][skill]
        scope = base["scope"]
        merged_th = dict(base["thresholds"])
        if verify_thresholds is not None:
            if not isinstance(verify_thresholds, dict):
                raise ValueError("verify_thresholds must be a dict")
            if skill in verify_thresholds and isinstance(verify_thresholds[skill], dict):
                merged_th.update(verify_thresholds[skill])
            elif not any(k in freeze_plan["skills"] for k in verify_thresholds):
                merged_th.update(verify_thresholds)
        th = _validate_thresholds(merged_th, scope["metrics"], for_verify=True)
        is_target = skill in target_set
        require_cross = th.get("require_cross_skill_eval", True)

        rows = evidence_by_skill.get(skill)
        if rows is None:
            if is_target:
                evidence_violations.append(dict(skill=skill, reason="missing_target_evidence"))
            elif require_cross and skill in freeze_plan["frozen_skills"]:
                regression_violations.append(
                    dict(skill=skill, reason="missing_cross_skill_evidence")
                )
            continue

        subj = base["subject"]
        prop_snap = proposal.get("skills_snapshot", {}).get(skill, {})
        prop_execs = prop_snap.get("executors", {}) if isinstance(prop_snap, dict) else {}
        cand_info = prop_execs.get(subj)
        expected_digests = {subj: base["executors"][subj]["digest"]}
        if isinstance(cand_info, dict) and isinstance(cand_info.get("digest"), str):
            expected_digests[candidate_id] = cand_info["digest"]

        by_policy, ev_issues, ex_issues, meta = _ingest_evidence(
            rows,
            declared_metrics=scope["metrics"],
            expected_env=base["environment"],
            expected_split=split,
            expected_digests=expected_digests,
            for_selection=False,
        )
        cand_rows = by_policy.get(candidate_id, {})
        base_rows = by_policy.get(subj, {})
        if not cand_rows:
            _add_issue(ev_issues, "missing_candidate_evidence")
        if not base_rows:
            _add_issue(ev_issues, "missing_baseline_evidence")

        cand_exec = _execution_stats(cand_rows)
        base_exec = _execution_stats(base_rows)

        if cand_rows:
            if cand_exec["non_executable_runs"] > 0:
                rejection_violations.append(
                    dict(skill=skill, reason="candidate_not_executable", stats=cand_exec)
                )
            if cand_exec["rejection_rate"] > th["max_rejection_rate"] + EPS:
                rejection_violations.append(
                    dict(
                        skill=skill,
                        reason="candidate_rejection_rate_exceeded",
                        rate=cand_exec["rejection_rate"],
                        limit=th["max_rejection_rate"],
                    )
                )
            rej_delta = _r(cand_exec["rejection_rate"] - base_exec["rejection_rate"])
            if base_rows and rej_delta > th["max_rejection_delta"] + EPS:
                rejection_violations.append(
                    dict(
                        skill=skill,
                        reason="order_rejection_regression",
                        delta=rej_delta,
                        limit=th["max_rejection_delta"],
                    )
                )
            if cand_exec["execution_error_rate"] > th["max_execution_error_rate"] + EPS:
                rejection_violations.append(
                    dict(
                        skill=skill,
                        reason="candidate_execution_error_rate_exceeded",
                        rate=cand_exec["execution_error_rate"],
                        limit=th["max_execution_error_rate"],
                    )
                )
            if cand_exec["max_unexplained_diff"] > th["max_unexplained_diff"] + EPS:
                _add_issue(ex_issues, "unexplained_replay_discrepancy")
        if base_rows and base_exec["max_unexplained_diff"] > th["max_unexplained_diff"] + EPS:
            _add_issue(ex_issues, "unexplained_replay_discrepancy")

        summary, pair_ev, pair_ex = _paired_summary(
            cand_rows,
            base_rows,
            metrics=scope["metrics"],
            thresholds=th,
            expected_layouts=scope["expected_layouts"],
            seed_tag=f"verify:{candidate_id}:{skill}:{split}",
        )
        for code in pair_ev:
            _add_issue(ev_issues, code)
        for code in pair_ex:
            _add_issue(ex_issues, code)

        for code in ev_issues + ex_issues:
            evidence_violations.append(dict(skill=skill, reason=code))

        primary = scope["primary_metric"]
        if summary is not None:
            pstat = summary["metrics"][primary]
            if is_target:
                req_ci = th.get("require_ci_for_improvement", th["require_ci_excludes_zero"])
                if split == "final" and summary["layout_count"] >= 2:
                    req_ci = True
                if pstat["improvement"] < th["min_improvement"] - EPS:
                    improvement_violations.append(
                        dict(
                            skill=skill,
                            metric=primary,
                            reason="insufficient_target_improvement",
                            improvement=pstat["improvement"],
                            required=th["min_improvement"],
                        )
                    )
                ci = pstat["improvement_ci95"]
                if req_ci and (ci is None or ci[0] <= 0.0):
                    improvement_violations.append(
                        dict(
                            skill=skill,
                            metric=primary,
                            reason="improvement_ci95_includes_zero",
                            ci95=ci,
                        )
                    )
            else:
                # Non-target (frozen or blocked) skill must not regress!
                regression = pstat["weakness_gap"]  # positive means candidate is worse than base
                if regression > th["max_regression"] + EPS:
                    regression_violations.append(
                        dict(
                            skill=skill,
                            metric=primary,
                            reason="cross_skill_regression",
                            regression=regression,
                            limit=th["max_regression"],
                        )
                    )

            for m, limit in th.get("max_safety_degradation", {}).items():
                degradation = summary["metrics"][m]["weakness_gap"]
                if degradation > limit + EPS:
                    safety_violations.append(
                        dict(
                            skill=skill,
                            metric=m,
                            context="overall",
                            reason="safety_degradation",
                            degradation=degradation,
                            limit=limit,
                        )
                    )

            # No-threat safety check (from tagged rows or explicit no_threat_evidence).
            nt_rows = no_threat_map.get(skill)
            if nt_rows is None:
                nt_cand = {k: v for k, v in cand_rows.items() if v["no_threat"]}
                nt_base = {k: v for k, v in base_rows.items() if v["no_threat"]}
            else:
                nt_by, nt_ev, nt_ex, _ = _ingest_evidence(
                    nt_rows,
                    declared_metrics=scope["metrics"],
                    expected_env=base["environment"],
                    expected_split=split,
                    expected_digests=expected_digests,
                    for_selection=False,
                )
                for code in nt_ev + nt_ex:
                    evidence_violations.append(
                        dict(skill=skill, context="no_threat", reason=code)
                    )
                nt_cand = nt_by.get(candidate_id, {})
                nt_base = nt_by.get(subj, {})
                nt_cand_exec = _execution_stats(nt_cand)
                nt_base_exec = _execution_stats(nt_base)
                if nt_cand and nt_cand_exec["max_unexplained_diff"] > th["max_unexplained_diff"] + EPS:
                    evidence_violations.append(
                        dict(skill=skill, context="no_threat", reason="unexplained_replay_discrepancy")
                    )
                if nt_base and nt_base_exec["max_unexplained_diff"] > th["max_unexplained_diff"] + EPS:
                    evidence_violations.append(
                        dict(skill=skill, context="no_threat", reason="unexplained_replay_discrepancy")
                    )
                if nt_cand and nt_cand_exec["rejection_rate"] > th["max_rejection_rate"] + EPS:
                    rejection_violations.append(
                        dict(
                            skill=skill,
                            context="no_threat",
                            reason="candidate_rejection_rate_exceeded",
                            rate=nt_cand_exec["rejection_rate"],
                            limit=th["max_rejection_rate"],
                        )
                    )

            nt_limits = th.get("max_no_threat_degradation") or {}
            if nt_cand or nt_base:
                nt_th = dict(th, min_layouts=1, min_cases_per_layout=1,
                             require_balanced_layouts=False)
                nt_sum, nt_pev, nt_pex = _paired_summary(
                    nt_cand,
                    nt_base,
                    metrics=scope["metrics"],
                    thresholds=nt_th,
                    expected_layouts=None,
                    seed_tag=f"verify-nothreat:{candidate_id}:{skill}:{split}",
                )
                for code in nt_pev + nt_pex:
                    evidence_violations.append(
                        dict(skill=skill, context="no_threat", reason=code)
                    )
                if nt_sum is not None:
                    check_limits = nt_limits or th.get("max_safety_degradation", {})
                    for m, limit in check_limits.items():
                        degradation = nt_sum["metrics"][m]["weakness_gap"]
                        if degradation > limit + EPS:
                            safety_violations.append(
                                dict(
                                    skill=skill,
                                    metric=m,
                                    context="no_threat",
                                    reason="no_threat_safety_degradation",
                                    degradation=degradation,
                                    limit=limit,
                                )
                            )
            elif nt_limits:
                safety_violations.append(
                    dict(
                        skill=skill,
                        context="no_threat",
                        reason="missing_no_threat_evidence",
                    )
                )

            if split == "final":
                final_exposures.append(
                    dict(
                        skill=skill,
                        metric=primary,
                        panel_digest=scope["panel_digest"] or meta["evidence_digest"],
                        candidate_id=candidate_id,
                    )
                )

        skill_reports[skill] = dict(
            is_target=is_target,
            evidence_meta=meta,
            candidate_execution=cand_exec,
            baseline_execution=base_exec,
            paired=summary,
        )

    checks = dict(
        freeze_integrity=freeze_check,
        evidence_integrity=dict(
            passed=not evidence_violations,
            violations=evidence_violations,
        ),
        target_improvement=dict(
            passed=not improvement_violations,
            violations=improvement_violations,
        ),
        cross_skill_regression=dict(
            passed=not regression_violations,
            violations=regression_violations,
        ),
        order_rejection=dict(
            passed=not rejection_violations,
            violations=rejection_violations,
        ),
        safety_degradation=dict(
            passed=not safety_violations,
            violations=safety_violations,
        ),
    )

    triggers = [name for name, res in checks.items() if not res["passed"]]
    approved = not triggers
    restore_to = {
        skill: dict(
            executors=freeze_plan["skills"][skill]["executors"],
            controls=freeze_plan["skills"][skill]["controls"],
        )
        for skill in sorted(freeze_plan["skills"])
    }
    rollback = dict(
        required=not approved,
        triggers=triggers,
        conditions=checks,
        restore_to=restore_to,
        plan_digest=freeze_plan["plan_digest"],
    )

    envs = freeze_plan["environments"]
    gov_env = ENV_UNCALIBRATED_SIM if ENV_UNCALIBRATED_SIM in envs else envs[0]
    report = dict(
        schema=SCHEMA_VERIFICATION,
        candidate_id=candidate_id,
        split=split,
        plan_digest=freeze_plan["plan_digest"],
        approved=approved,
        checks=checks,
        rollback=rollback,
        skills=skill_reports,
        final_exposures=final_exposures,
        governance=_governance(gov_env),
    )
    report["verification_digest"] = canonical_digest(report)
    return report
