"""Paired layout-bootstrap comparison of two fixed E03/E04 camp choice lists.

Validates both choice lists via ``camp_score.summarize``, then delegates paired
group-bootstrap intervals to ``paired.compare`` without resampling or picking
actions here (``build_rate`` counts choices other than ``"none"``). Pure stdlib,
no IO, no models, no real-game strength claims.
"""
from __future__ import annotations

from . import camp_score, paired

SCHEMA = "apprentice.camp_pair.v1"


def _float(value) -> float:
    try:
        return float(value)
    except OverflowError:
        raise ValueError("metric value exceeds finite float range") from None


def _metrics(item: dict, choice: str) -> dict[str, int | float]:
    net = item["evidence"]["original"]["arms"][choice]["net_vs_none"]
    row: dict[str, int | float] = {k: net[i] for i, k in enumerate(camp_score.KEYS)}
    row["build_rate"] = int(choice != "none")
    for key, weight in camp_score.ORE_WEIGHTS.items():
        val = net[0] + net[1] + weight * (net[2] + net[3])
        row[f"gain_vs_none:{key}"] = _float(val)
        row[f"strict_loss_rate:{key}"] = int(val < 0)
    return row


def compare(items, candidate, baseline, *, seed: int = 17, draws: int = 2000) -> dict:
    """Compare two pre-committed camp choice lists by layout bootstrap."""
    cand_sum = camp_score.summarize(items, candidate)
    base_sum = camp_score.summarize(items, baseline)
    groups = [item["row"]["group"] for item in items]
    cand_rows = [_metrics(item, choice) for item, choice in zip(items, candidate)]
    base_rows = [_metrics(item, choice) for item, choice in zip(items, baseline)]
    boot = paired.compare(groups, cand_rows, base_rows, seed=seed, draws=draws)
    m = boot["metrics"]
    by_weight = {
        key: {
            "gain_vs_none": m[f"gain_vs_none:{key}"],
            "strict_loss_rate": m[f"strict_loss_rate:{key}"],
        }
        for key in camp_score.ORE_WEIGHTS
    }
    return {
        "schema": SCHEMA,
        "topic": cand_sum["topic"],
        "groups": boot["groups"],
        "samples": cand_sum["samples"],
        "seed": boot["seed"],
        "draws": boot["draws"],
        "resources": list(camp_score.KEYS),
        "mean_net": {k: m[k] for k in camp_score.KEYS},
        "equal_value": by_weight["1"],
        "by_ore_weight": by_weight,
        "build_rate": m["build_rate"],
        "action_share": {
            "candidate": cand_sum["action_share"],
            "baseline": base_sum["action_share"],
        },
        "label_agreement": {
            "candidate": cand_sum["label_agreement"],
            "baseline": base_sum["label_agreement"],
        },
        "label_not_best_rate": {
            key: cand_sum["by_ore_weight"][key]["label_not_best_rate"]
            for key in camp_score.ORE_WEIGHTS
        },
    }
