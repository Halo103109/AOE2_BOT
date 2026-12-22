"""Same-base three-arm contrast (off / fixed rule / net) over paired full-match blocks.

Pure standard library. Each ``block`` holds one ``off``, ``rule`` and ``net`` row on
the same ``mode`` and ``cluster``. Per mode: mean utility/outcome differences over
all blocks, 95% cluster-bootstrap intervals (none for one cluster), blocks whose
arms ended in different world checksums, and per-arm timeouts. Rows sharing a
checksum must agree on utility, outcome and status.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
import random

SCHEMA = "aoe2.net_arm_contrast.v1"
ARMS = ("off", "rule", "net")
MODES = ("1v1", "2v2")
STATUSES = ("win", "draw", "timeout")
CONTRASTS = (("net", "rule"), ("net", "off"), ("rule", "off"))
FIELDS = ("block", "mode", "cluster", "arm", "utility", "outcome", "checksum", "status")
CI_METHOD = "cluster_percentile_bootstrap_95"


def _text(row: Mapping, key: str, label: str) -> str:
    value = row[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}.{key} must be a non-empty string")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _parse(raw: object, idx: int) -> dict:
    label = f"rows[{idx}]"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a mapping")
    missing = [key for key in FIELDS if key not in raw]
    if missing:
        raise ValueError(f"{label} missing fields: {', '.join(missing)}")
    row = {key: _text(raw, key, label) for key in ("block", "mode", "cluster", "arm", "checksum", "status")}
    if row["mode"] not in MODES:
        raise ValueError(f"{label}.mode must be one of {MODES}, got {row['mode']!r}")
    if row["arm"] not in ARMS:
        raise ValueError(f"{label}.arm must be one of {ARMS}, got {row['arm']!r}")
    if row["status"] not in STATUSES:
        raise ValueError(f"{label}.status must be one of {STATUSES}, got {row['status']!r}")
    row["utility"] = _number(raw["utility"], f"{label}.utility")
    outcome = _number(raw["outcome"], f"{label}.outcome")
    if outcome not in (0.0, 0.5, 1.0):
        raise ValueError(f"{label}.outcome must be 0, 0.5 or 1")
    if (row["status"] == "win") != (outcome != 0.5):
        raise ValueError(f"{label}: status {row['status']!r} does not match outcome {outcome}")
    row["outcome"] = outcome
    return row


def _mean(values: list[float]) -> float:
    try:
        mean = math.fsum(values) / len(values)
    except OverflowError:
        mean = math.inf
    if not math.isfinite(mean):
        raise ValueError("mean difference is not finite")
    return mean + 0.0


def _percentile(ordered: list[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo) + 0.0


def _blocks(rows: object) -> dict[str, dict[str, dict]]:
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise ValueError("rows must be an iterable of row mappings")
    blocks: dict[str, dict[str, dict]] = {}
    worlds: dict[str, tuple] = {}
    for idx, raw in enumerate(rows):
        row = _parse(raw, idx)
        arms = blocks.setdefault(row["block"], {})
        if row["arm"] in arms:
            raise ValueError(f"block {row['block']!r} has duplicate arm {row['arm']!r}")
        first = next(iter(arms.values()), row)
        if (first["mode"], first["cluster"]) != (row["mode"], row["cluster"]):
            raise ValueError(f"block {row['block']!r} mixes mode or cluster")
        result = (row["utility"], row["outcome"], row["status"])
        if worlds.setdefault(row["checksum"], result) != result:
            raise ValueError(f"checksum {row['checksum']!r} has conflicting utility/outcome/status")
        arms[row["arm"]] = row
    if not blocks:
        raise ValueError("rows must not be empty")
    for block, arms in blocks.items():
        absent = [arm for arm in ARMS if arm not in arms]
        if absent:
            raise ValueError(f"block {block!r} missing arms: {', '.join(absent)}")
    return blocks


def summarize(rows: object, *, draws: int = 2000, seed: int = 735) -> dict:
    """Summarize off/rule/net contrasts per mode; raise ValueError on bad input."""
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive int")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    by_mode: dict[str, list[dict[str, dict]]] = {}
    for _, arms in sorted(_blocks(rows).items()):
        by_mode.setdefault(arms["off"]["mode"], []).append(arms)
    modes = {}
    for mode in sorted(by_mode):
        group = by_mode[mode]
        by_cluster: dict[str, list[int]] = {}
        for i, arms in enumerate(group):
            by_cluster.setdefault(arms["off"]["cluster"], []).append(i)
        clusters = sorted(by_cluster)
        deltas = {}
        for a, b in CONTRASTS:
            deltas[f"{a}-{b}"] = {k: [arms[a][k] - arms[b][k] for arms in group] for k in ("utility", "outcome")}
        boots = {name: {"utility": [], "outcome": []} for name in deltas}
        if len(clusters) > 1:
            rng = random.Random(f"{seed}:{mode}")
            for _ in range(draws):
                picked = [i for c in rng.choices(clusters, k=len(clusters)) for i in by_cluster[c]]
                for name, series in deltas.items():
                    for key, values in series.items():
                        boots[name][key].append(_mean([values[i] for i in picked]))
        contrasts = {}
        for a, b in CONTRASTS:
            name = f"{a}-{b}"
            entry = {"differing_blocks": sum(arms[a]["checksum"] != arms[b]["checksum"] for arms in group)}
            for key, values in deltas[name].items():
                ordered = sorted(boots[name][key])
                entry[f"{key}_mean"] = _mean(values)
                entry[f"{key}_ci95"] = [_percentile(ordered, q) for q in (0.025, 0.975)] if ordered else None
            contrasts[name] = entry
        modes[mode] = {
            "blocks": len(group),
            "clusters": len(clusters),
            "timeouts": {arm: sum(arms[arm]["status"] == "timeout" for arms in group) for arm in ARMS},
            "contrasts": contrasts,
        }
    return {
        "schema": SCHEMA,
        "convention": "first arm - second arm",
        "ci_method": CI_METHOD,
        "draws": draws,
        "seed": seed,
        "modes": modes,
    }
