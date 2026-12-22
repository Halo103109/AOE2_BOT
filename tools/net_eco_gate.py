"""Holdout promotion gate for AB-Net 0.8.0 economy evaluations (stdlib only)."""

from __future__ import annotations

from collections.abc import Mapping
import math

STAT_KEYS = ("control", "mean", "delta", "lo", "hi")
MIN_DELIVERED_GAIN = 0.02
SAFETY_LIMITS: tuple[tuple[str, str, str, float], ...] = (
    ("20", "military", "min", -1.5),
    ("20", "no_army", "max", 0.02),
    ("20", "feudal_capped_s", "max", 20.0),
    ("25", "villagers", "min", -1.0),
    ("25", "idle_need_s", "max", 15.0),
    ("25", "castle", "min", -0.10),
)
_FULL = {"20": ("military", "no_army", "feudal_capped_s"),
         "25": ("delivered", "villagers", "idle_need_s", "castle")}
SPECS = (("D-B", "D", "B", _FULL), ("D-C", "D", "C", _FULL),
         ("D2-B", "D2", "B", {"25": ("delivered",)}), ("D2-C", "D2", "C", {"25": ("delivered",)}))


def _finite(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _read_summary(
    summary: object, treatment: str, baseline: str, required: tuple[str, ...], label: str
) -> dict[str, dict[str, float]]:
    if not isinstance(summary, Mapping):
        raise ValueError(f"{label} must be a mapping")
    if summary.get("treatment") != treatment or summary.get("baseline") != baseline:
        raise ValueError(f"{label} labels must be treatment={treatment!r}, baseline={baseline!r}")
    metrics = summary.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError(f"{label}.metrics must be a mapping")
    parsed: dict[str, dict[str, float]] = {}
    for name in required:
        stat = metrics.get(name)
        if not isinstance(stat, Mapping):
            raise ValueError(f"{label}.metrics missing {name!r}")
        if any(key not in stat for key in STAT_KEYS):
            raise ValueError(f"{label}.metrics[{name!r}] missing stat keys")
        parsed[name] = {k: _finite(stat[k], f"{label}.metrics[{name!r}].{k}") for k in STAT_KEYS}
    return parsed


def evaluate(comparisons: Mapping[str, Mapping[str, Mapping[str, object]]]) -> dict[str, object]:
    """Evaluate docs/net-080-economy.md holdout criteria on net_eco_pairs.summarize outputs."""
    if not isinstance(comparisons, Mapping):
        raise ValueError("comparisons must be a mapping")
    data: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for pair, treatment, baseline, horizons in SPECS:
        entry = comparisons.get(pair)
        if not isinstance(entry, Mapping):
            raise ValueError(f"comparisons missing mapping for {pair!r}")
        data[pair] = {h: _read_summary(entry.get(h), treatment, baseline, req, f"{pair}[{h!r}]")
                      for h, req in horizons.items()}
        if "20" not in horizons and "20" in entry:
            _read_summary(entry["20"], treatment, baseline, (), f"{pair}['20']")

    issues: list[str] = []
    db = data["D-B"]["25"]["delivered"]
    gain_ok = db["control"] > 0.0 and db["delta"] / db["control"] >= MIN_DELIVERED_GAIN
    if not gain_ok:
        issues.append("D-B 25m delivered control <= 0" if db["control"] <= 0.0 else "D-B 25m delivered gain < 2%")
    if db["lo"] <= 0.0:
        issues.append("D-B 25m delivered 95% CI lower bound <= 0")
    beats_rule = gain_ok and db["lo"] > 0.0

    reinforcement_gain = beats_rule and data["D-C"]["25"]["delivered"]["lo"] > 0.0
    if not reinforcement_gain:
        issues.append("D-C 25m delivered gated by D-B" if not beats_rule else "D-C 25m delivered 95% CI lower bound <= 0")

    replicated = True
    for pair in ("D2-B", "D2-C"):
        if data[pair]["25"]["delivered"]["delta"] <= 0.0:
            replicated = False
            issues.append(f"{pair} 25m delivered delta <= 0")

    safe = True
    for pair in ("D-B", "D-C"):
        for horizon, metric, kind, limit in SAFETY_LIMITS:
            delta = data[pair][horizon][metric]["delta"]
            if (kind == "min" and delta < limit) or (kind == "max" and delta > limit):
                safe = False
                issues.append(f"{pair} {horizon}m {metric} delta {delta:g} violates {kind} {limit:g}")

    eligible = beats_rule and reinforcement_gain and replicated and safe
    return {"beats_rule": beats_rule, "reinforcement_gain": reinforcement_gain,
            "replicated": replicated, "safe": safe, "eligible": eligible, "issues": issues}
