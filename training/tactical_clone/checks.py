"""Pre-registered diagnostics, kept out of fitting and tactical controls."""
from __future__ import annotations

from statistics import mean

from .archive import encoded
from .learner import score


def privacy(episodes):
    """A hidden crew must not affect any action through equal observation histories."""
    pairs = rounds = 0
    for empty, armed in (("empty", "occupied"), ("screen_empty", "screen_occupied")):
        if empty not in episodes:
            continue
        for policy, first in episodes[empty].items():
            for a, b in zip(first, episodes[armed][policy]):
                pairs += 1
                if a["steps"][0]["history"] != b["steps"][0]["history"]:
                    raise ValueError("crew changed the opening observation")
                for one, two in zip(a["steps"], b["steps"]):
                    if one["history"] != two["history"]:
                        break
                    if (one["x"], one["action"], one["orders"]) != (
                            two["x"], two["action"], two["orders"]):
                        raise ValueError("invisible garrison changed a decision")
                    rounds += 1
    if not pairs or rounds < pairs:
        raise ValueError("missing matched defenses")
    return pairs, rounds


def layout_means(games, policies):
    groups = {}
    for layout, _, episodes in games:
        groups.setdefault(layout, []).extend(episodes.values())
    return {
        name: {
            p: round(mean(r["result"]["utility"] for case in rows for r in case[p]), 5)
            for p in policies
        }
        for name, rows in groups.items()
    }


def holdout(model, shuffled, train, test, majority, audit):
    known = {encoded(row["x"]) for row in train}
    unseen = [row for row in test if encoded(row["x"]) not in known]
    return dict(
        agreement=score(model, test, majority), shuffled=score(shuffled, test, majority),
        unseen_vectors=score(model, unseen, majority), teacher=audit,
    )


def criteria(plan, result):
    limits = plan["acceptance"]
    test = result["holdout_teacher"]
    labels, sums = test["agreement"], result["overall"]["paired_utility"]
    controls = dict(majority=labels["majority_correct"], shuffled=test["shuffled"]["correct"])
    checks = {
        "accuracy_vs_" + k: (labels["correct"] - controls[k]) / labels["rows"]
        >= limits["teacher_accuracy_gain_at_least"] for k in limits["teacher_controls"]
    }
    checks.update({"utility_vs_" + k: sums[k]["mean"] >= limits["utility_gain_at_least"]
                   for k in limits["utility_controls"]})
    checks["utility_vs_manual"] = sums["manual"]["mean"] >= limits["minimum_gain_over_manual"]
    for condition, metric, label in [
        ("wall", "spear_damage", "wall_spear_damage"),
        ("occupied", "tc_received", "occupied_tc_damage"),
        ("screen", "spear_damage", "screen_spear_damage"),
    ]:
        means = result["by_condition"][condition]["means"]
        ref = means["blind"][metric]
        checks[label] = ref > 0 and means["clone"][metric] <= limits[f"maximum_{label}_ratio"] * ref
    for name in ("clear", "empty"):
        values = result["by_condition"][name]["means"]["clone"]
        checks[name + "_kills"] = values["worker_kills"] >= limits["minimum_clear_and_empty_worker_kill_rate"]
        checks[name + "_fires"] = values["never_fired"] <= limits["maximum_clear_and_empty_never_fired_rate"]
    checks["reflection"] = len(result["mirror_mismatch"]) <= limits["mirror_mismatches_allowed"]
    checks["orders"] = result["rejected"] <= limits["rejections_allowed"]
    return dict(passed=all(checks.values()), checks=checks)
