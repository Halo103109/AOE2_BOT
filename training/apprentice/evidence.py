"""Adapt completed mirrored battle.play validation runs into weakness evidence rows.

Pure adapter: it checks completeness and hashes, then hands rows to
``weakness.assess_skill`` unchanged. It sets no thresholds, makes no claims,
and does not hide mirror asymmetry. battle.play raises on rejected or illegal
orders, so a report that passes the issued and decision-hash checks is marked
with zero rejections and zero execution errors. No replay is claimed.
"""
from __future__ import annotations

from math import isfinite
import re

from .weakness import DIRECTIONS, ENV_UNCALIBRATED_SIM, canonical_digest

POLICIES = ("rule", "student")
VARIANTS = range(4)
RECORD_KEYS = {"topic", "group", "index", "variant", "mirror", "policy", "split",
               "teacher_disconnected", "model_sha256", "report"}
REPORT_KEYS = {"issued", "decisions", "tick", "outcome", "commands_sha256", "features_sha256"}
_SHA = re.compile(r"[0-9a-f]{64}")


def _sha(value, name):
    if type(value) is not str or not _SHA.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _report(report, metrics, where):
    if not isinstance(report, dict) or set(report) != REPORT_KEYS:
        raise ValueError(f"{where}: report fields do not match battle.play")
    tick = _count(report["tick"], f"{where}.tick")
    decisions = report["decisions"]
    if not isinstance(decisions, (list, tuple)) or not decisions:
        raise ValueError(f"{where}: decisions must be a list")
    last, issued = -1, 0
    for item in decisions:
        if (not isinstance(item, (list, tuple)) or len(item) != 3 or type(item[1]) is not str
                or type(item[2]) is not bool):
            raise ValueError(f"{where}: malformed decision {item!r}")
        at = _count(item[0], f"{where}.decision tick")
        if at <= last or at >= tick or not item[1].strip():
            raise ValueError(f"{where}: decision ticks out of order")
        last, issued = at, issued + item[2]
    if _count(report["issued"], f"{where}.issued") != issued:
        raise ValueError(f"{where}: issued does not match decisions")
    if _sha(report["commands_sha256"], f"{where}.commands_sha256") != canonical_digest(decisions):
        raise ValueError(f"{where}: commands_sha256 does not match decisions")
    _sha(report["features_sha256"], f"{where}.features_sha256")
    outcome = report["outcome"]
    if not isinstance(outcome, dict):
        raise ValueError(f"{where}: outcome must be a dict")
    values = {}
    for m in metrics:
        v = outcome.get(m)
        if type(v) not in (int, float) or not isfinite(v):
            raise ValueError(f"{where}: outcome.{m} missing or not a finite number")
        values[m] = v
    return issued, values, frozenset(outcome)


def rows(records, *, topic, metrics, executor_sha, layouts):
    """Return one weakness execution row per verified (group, variant, mirror, policy) run."""
    if type(topic) is not str or not topic:
        raise ValueError("topic must be a non-empty string")
    if (not isinstance(metrics, dict) or not metrics
            or any(type(m) is not str or not m or d not in DIRECTIONS for m, d in metrics.items())):
        raise ValueError("metrics must map metric names to 'higher' or 'lower'")
    if not isinstance(executor_sha, dict) or set(executor_sha) != set(POLICIES):
        raise ValueError("executor_sha must name exactly rule and student")
    shas = {p: _sha(executor_sha[p], f"executor_sha.{p}") for p in POLICIES}
    if len(set(shas.values())) != len(POLICIES):
        raise ValueError("rule and student share one SHA-256")
    if not isinstance(layouts, dict) or not layouts:
        raise ValueError("layouts must be a non-empty dict")
    for g, info in layouts.items():
        if type(g) is not str or not g or not isinstance(info, dict) or set(info) != {"index", "sha256"}:
            raise ValueError(f"layout {g!r} must be {{'index', 'sha256'}}")
        _count(info["index"], f"layouts.{g}.index")
        _sha(info["sha256"], f"layouts.{g}.sha256")
    for field in ("index", "sha256"):
        if len({info[field] for info in layouts.values()}) != len(layouts):
            raise ValueError(f"layouts repeat a {field}")
    if not isinstance(records, list):
        raise ValueError("records must be a list")

    seen, out, fields = set(), [], None
    for n, rec in enumerate(records):
        where = f"records[{n}]"
        if not isinstance(rec, dict) or set(rec) != RECORD_KEYS:
            raise ValueError(f"{where}: record fields do not match")
        group, policy = rec["group"], rec["policy"]
        if rec["topic"] != topic:
            raise ValueError(f"{where}: topic {rec['topic']!r} is not {topic!r}")
        if rec["split"] != "validation":
            raise ValueError(f"{where}: split {rec['split']!r} is not validation")
        if rec["teacher_disconnected"] is not True:
            raise ValueError(f"{where}: teacher is not disconnected")
        if type(group) is not str or group not in layouts:
            raise ValueError(f"{where}: group {group!r} is not a listed layout")
        if type(rec["index"]) is not int or rec["index"] != layouts[group]["index"]:
            raise ValueError(f"{where}: index does not match layout {group!r}")
        if type(rec["variant"]) is not int or rec["variant"] not in VARIANTS:
            raise ValueError(f"{where}: variant must be 0..3")
        if type(rec["mirror"]) is not bool:
            raise ValueError(f"{where}: mirror must be a bool")
        if policy not in POLICIES:
            raise ValueError(f"{where}: policy {policy!r} is not rule or student")
        if _sha(rec["model_sha256"], f"{where}.model_sha256") != shas[policy]:
            raise ValueError(f"{where}: model_sha256 is not the frozen {policy} SHA-256")
        key = (group, rec["variant"], rec["mirror"], policy)
        if key in seen:
            raise ValueError(f"{where}: duplicate run {key}")
        seen.add(key)
        issued, values, keys = _report(rec["report"], metrics, where)
        if fields is None:
            fields = keys
        elif keys != fields:
            raise ValueError(f"{where}: outcome fields differ from other runs")
        out.append(dict(
            layout=group, case=str(rec["variant"]), reverse=rec["mirror"], policy=policy,
            split="validation", environment=ENV_UNCALIBRATED_SIM, evidence_kind="execution",
            metrics=values,
            execution=dict(orders_issued=issued, orders_rejected=0, execution_errors=0,
                           executable=True),
            layout_digest=layouts[group]["sha256"], policy_digest=shas[policy],
            teacher_disconnected=True))
    missing = [(g, v, m, p) for g in layouts for v in VARIANTS for m in (False, True)
               for p in POLICIES if (g, v, m, p) not in seen]
    if missing:
        raise ValueError(f"missing {len(missing)} runs, first {missing[0]}")
    return sorted(out, key=lambda r: (r["layout"], r["case"], r["reverse"], r["policy"]))
