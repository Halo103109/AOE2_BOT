"""Post-selection diagnostics. Replay every full policy directly, without the rollout cache."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

from training.sim_lab.environment import Task, HIDDEN, cases
from training.sim_lab.__main__ import digest, encoded, local_path, publish, read
from . import study
from .__main__ import operate, settings


def uncached(task, case, genome, expected):
    raw = task.play(case, genome.__getitem__)
    raw.update(study.outcomes(task, case[0], raw))
    if raw != expected:
        raise ValueError("uncached replay differs at "+case[0]["id"])
    return raw


def replay(plan, folder, receipt):
    train = json.loads(read(folder/"train.json"))
    horizon = plan["arena"]["horizon_s"]
    task = Task(study.subset(plan, "train", horizon))
    scores = {k: [] for k in study.OBJECTIVES}
    train_games = 0
    for genome in product((0, 1), repeat=HIDDEN):
        results = [uncached(task, case, genome, train[study.sample_id(case, horizon, genome)])
                   for case in cases(task.plan, "train")]
        train_games += len(results)
        for key in scores:
            scores[key].append(sum(r["rewards"][key] for r in results))
    for key, values in scores.items():
        if (max(values) != receipt["search"][key]["optimum"]
                or values.count(max(values)) != receipt["search"][key]["tied_genomes"]):
            raise ValueError("search frontier differs")
    policies = json.loads(read(folder/"policies.json"))
    blind = json.loads(read(folder/"blind.json"))
    blind_games, pairs, direction_changes, prefix_changes = 0, 0, 0, 0
    previous = {}
    for duration in (horizon, plan["arena"]["extended_s"]):
        task = Task(study.subset(plan, "blind", duration))
        for name, genome in {**policies["controls"], **policies["selected"]}.items():
            refs = blind["references"][name][str(duration)]
            for case, ref in zip(cases(task.plan, "blind"), refs, strict=True):
                row = uncached(task, case, genome, blind["data"][ref])
                blind_games += 1
                signature = [(t["tick"], t["obs"], t["action"]) for t in row["transitions"]
                             if t["tick"] < horizon*plan["arena"]["hz"]]
                key = (name, row["family"], row["reverse"])
                if duration == horizon:
                    previous[key] = signature
                else:
                    prefix_changes += signature != previous[key]
                normalized = {k: v for k, v in row.items() if k != "reverse"}
                if not row["reverse"]:
                    original = normalized
                else:
                    pairs += 1
                    direction_changes += original != normalized
    return dict(train=train_games, blind=blind_games, mirrors=pairs, direction_changes=direction_changes,
                time_pairs=len(previous), prefix_changes=prefix_changes)


def crossing(first, second):
    """Descriptive indifference point for linear pricing of nonlethal wounds."""
    a = first["replacement"]-second["replacement"]
    b = first["weighted"][1]-second["weighted"][1]
    if a*b >= 0:
        return None
    return round(a/(a-b), 4)


def summarize(receipt, seed_metrics):
    results = {}
    for duration in seed_metrics["hp"]:
        by_policy = {n: m[duration]["opponents"] for n, m in receipt["metrics"].items()}
        pike = {n: group["pikeman"] for n, group in by_policy.items()}
        deltas = [a["weighted"][1]-b["weighted"][1] for a, b in zip(
            seed_metrics["attrition"][duration], seed_metrics["hp"][duration], strict=True)]
        results[duration] = dict(
            pikeman=pike, injury_weight_crossing=crossing(pike["hp"], pike["attrition"]),
            change_by_seed=[round(d, 3) for d in deltas], mean_change=round(mean(deltas), 3),
            other_kills={key: [group[k]["killed"] for k in ("crossbowman", "spearman", "idle_villager")]
                         for key, group in by_policy.items()},
            spear_sensitivity={k: by_policy[k]["spearman"]["weighted"] for k in study.OBJECTIVES})
    return results


def run(name):
    status = operate("status", name)
    if status["phase"] != "diagnostic_complete":
        raise ValueError("finish the diagnostic before auditing")
    folder = local_path(name)
    receipt = json.loads(read(folder/"receipt.json"))
    seeds = json.loads(read(folder/"seed_metrics.json"))
    code = Path(__file__).read_text(encoding="utf8").encode()
    checked = replay(settings(), folder, receipt)
    summary = dict(schema="reward-probe.audit.v1", source=digest(code), verified=status["receipt"],
                   uncached=checked, results=summarize(receipt, seeds))
    publish(folder/"audit-source.py", code)
    publish(folder/"audit.json", encoded(summary))
    return dict(uncached=checked, sha256=digest(encoded(summary)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    print(json.dumps(run(parser.parse_args().name), indent=2))
