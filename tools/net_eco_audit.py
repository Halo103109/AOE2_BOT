"""Pure-stdlib reward discordance audit for paired AB-Net 0.8.0 economy trials.

Descriptive correlation check only: compares recomputed 20m/25m mean auxiliary
rewards against economy outcomes on matched (seed, slot) pairs, and never
infers win rates or match outcomes from the auxiliary reward.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

from tools.net_eco_reward import score

HORIZONS = ("1200.0", "1500.0")
LATE_FEUDAL_S, MAX_WORST = 20.0, 3


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _num(value: object, label: str, *, non_negative: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(num) or (non_negative and num < 0.0):
        raise ValueError(f"{label} must be finite" + (" and non-negative" if non_negative else ""))
    return 0.0 if num == 0.0 else num


def audit(
    rows: Sequence[Mapping[str, object]], *, treatment: str = "D", baseline: str = "C"
) -> dict[str, object]:
    """Audit reward-vs-economy discordance on paired arena.play() rows."""
    treatment, baseline = _text(treatment, "treatment"), _text(baseline, "baseline")
    if treatment == baseline:
        raise ValueError("treatment and baseline must differ")
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise ValueError("rows must be a sequence of mappings")

    by_arm: dict[str, dict[tuple[int, int], tuple[str, Mapping[str, object]]]] = {treatment: {}, baseline: {}}
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"rows[{idx}] must be a mapping")
        arm = _text(row.get("arm"), f"rows[{idx}].arm")
        if arm not in by_arm:
            continue
        seed, slot = row.get("seed"), row.get("slot")
        if type(seed) is not int or type(slot) is not int or slot < 1:
            raise ValueError(f"rows[{idx}] requires int seed and positive int slot")
        start, checkpoints = _text(row.get("start"), f"rows[{idx}].start"), row.get("checkpoints")
        if not isinstance(checkpoints, Mapping):
            raise ValueError(f"rows[{idx}].checkpoints must be a mapping")
        key = (seed, slot)
        if key in by_arm[arm]:
            raise ValueError(f"duplicate ({seed}, {slot}) for arm {arm!r}")
        by_arm[arm][key] = (start, checkpoints)

    n_pairs = reward_up = less_delivered = fewer_workers = no_military = late_feudal = 0
    skipped: list[dict[str, object]] = []
    worst: list[dict[str, object]] = []
    for seed, slot in sorted(by_arm[treatment].keys() | by_arm[baseline].keys()):
        t_item, b_item = by_arm[treatment].get((seed, slot)), by_arm[baseline].get((seed, slot))
        if t_item is None or b_item is None:
            skipped.append({"seed": seed, "slot": slot, "reason": "missing_treatment" if t_item is None else "missing_baseline"})
            continue
        if t_item[0] != b_item[0]:
            raise ValueError(f"mismatched start for ({seed}, {slot})")
        t_cps, b_cps = t_item[1], b_item[1]
        if not all(h in t_cps and h in b_cps for h in HORIZONS):
            skipped.append({"seed": seed, "slot": slot, "reason": "missing_checkpoint"})
            continue

        t20, t25, b20, b25 = t_cps["1200.0"], t_cps["1500.0"], b_cps["1200.0"], b_cps["1500.0"]
        t_reward = _num(score(t20) / 2.0 + score(t25) / 2.0, "treatment reward")
        b_reward = _num(score(b20) / 2.0 + score(b25) / 2.0, "baseline reward")
        feudal_delta_s = _num(_num(t20.get("feudal_capped_s"), "t.feudal_capped_s", non_negative=True)
                              - _num(b20.get("feudal_capped_s"), "b.feudal_capped_s", non_negative=True), "feudal_delta_s")
        n_pairs += 1
        reward_delta = _num(t_reward - b_reward, "reward_delta")
        if reward_delta <= 0.0:
            continue
        reward_up += 1
        delivered_delta = _num(float(t25["delivered"]) - float(b25["delivered"]), "delivered_delta")
        villagers_delta = _num(float(t25["villagers"]) - float(b25["villagers"]), "villagers_delta")
        military_20_delta = _num(float(t20["military"]) - float(b20["military"]), "military_20_delta")
        if delivered_delta < 0.0:
            less_delivered += 1
            worst.append({"seed": seed, "slot": slot, "reward_delta": reward_delta, "delivered_delta": delivered_delta,
                          "villagers_delta": villagers_delta, "military_20_delta": military_20_delta, "feudal_delta_s": feudal_delta_s})
        fewer_workers += int(villagers_delta < 0.0)
        no_military += int(float(t20["military"]) == 0.0 and float(b20["military"]) > 0.0)
        late_feudal += int(feudal_delta_s > LATE_FEUDAL_S)

    worst.sort(key=lambda r: (r["delivered_delta"], -r["reward_delta"], r["seed"], r["slot"]))
    return {"treatment": treatment, "baseline": baseline, "n_pairs": n_pairs, "skipped": skipped, "reward_up": reward_up,
            "more_reward_less_delivered": less_delivered, "more_reward_fewer_workers": fewer_workers,
            "more_reward_no_military": no_military, "more_reward_late_feudal": late_feudal, "worst_delivered": worst[:MAX_WORST]}
