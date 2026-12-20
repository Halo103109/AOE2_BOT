"""Fit on labeled training vectors before generating any holdout trajectories."""
from __future__ import annotations

from collections import Counter
from random import Random
from statistics import mean
from pathlib import Path

from .archive import ROOT, encoded, frozen, load, stamp, store
from .checks import criteria, holdout, layout_means, privacy
from .learner import fit, score


def summaries(records):
    return {k: round(mean(r[k] for r in records), 5) for k in records[0]}


def difference(deltas):
    return dict(mean=round(mean(deltas), 5), improved=sum(d > .001 for d in deltas),
                tied=sum(abs(d) <= .001 for d in deltas), worse=sum(d < -.001 for d in deltas))


def evaluate(plan, games):
    buckets = {}
    sym_failures, worst = [], {}
    for layout, count, episodes in games:
        for name, variants in episodes.items():
            bucket = buckets.setdefault(name, {key: [] for key in plan["policies"]})
            # Never treat seat swaps as independent measurements.
            for policy, (a, b) in variants.items():
                if a["result"] != b["result"] or a["normalized"] != b["normalized"]:
                    sym_failures.append([layout, count, name, policy])
                bucket[policy].append(summaries([a["result"], b["result"]]))
            delta = bucket["clone"][-1]["utility"] - bucket["blind"][-1]["utility"]
            if name not in worst or delta < worst[name]["delta"]:
                worst[name] = dict(layout=layout, riders=count, delta=round(delta, 5))

    def compare(bucket):
        values = [r["utility"] for r in bucket["clone"]]
        return dict(
            cases=len(values), means={k: summaries(v) for k, v in bucket.items()},
            paired_utility={k: difference([a-b["utility"] for a, b in zip(values, v)])
                            for k, v in bucket.items() if k != "clone"},
        )

    pooled = {k: [row for b in buckets.values() for row in b[k]] for k in plan["policies"]}
    return dict(overall=compare(pooled), by_condition={k: compare(v) for k, v in buckets.items()},
                worst_vs_blind=worst, mirror_mismatch=sym_failures,
                runs=2 * len(plan["policies"]) * len(pooled["clone"]))


def train_stats(model, train, audit):
    labels = Counter(r["label"] for r in train)
    majority = max(model["actions"], key=lambda k: labels[k])
    return dict(labels=dict(labels), agreement=score(model, train, majority),
                majority=majority, teacher=audit)


def shuffle(rows, seed):
    labels = [s["label"] for s in rows]
    Random(seed).shuffle(labels)
    return [dict(x=r["x"], label=y) for r, y in zip(rows, labels)]


def run(*, verify=False, stop="all"):
    plan, spec, identity = frozen()
    from sim import Rules, world
    from .battle import demonstrations, groups, episode, conditions

    if Path(world.__file__).resolve() != ROOT / "sim/world.py":
        raise ValueError("another simulator is loaded")
    rules = Rules.load()
    if rules.fingerprint != spec["fingerprint"]:
        raise ValueError("wrong reference rules")
    out = ROOT.parent
    files = {}

    def persist(path, data):
        files[path] = store(out/path, data, verify)
        return files[path]

    def checkpoint(path, make):
        receipt = path + ".receipt.json"
        if not verify and (out / receipt).exists():
            signature = stamp((out / path).read_bytes())
            if load(out / receipt) != dict(source=identity, payload=signature):
                raise ValueError(f"changed checkpoint: {path}")
            files[path] = signature
            value = load(out / path)
        else:
            value = make()
            signature = persist(path, value)
        persist(receipt, dict(source=identity, payload=signature))
        return value

    def samples(split):
        examples, stats = [], Counter()
        for scene, riders in groups(plan, split):
            item = checkpoint(
                f"{split}/branches/{scene.id}-{riders}.json.gz",
                lambda: demonstrations(plan, rules, scene, riders, split),
            )
            rows = [dict(x=r["x"], label=r["demonstration"])
                    for r in item["groups"] if r["demonstration"]]
            stats["groups"] += 1
            stats["matched_histories"] += len(item["groups"])
            stats["merged_hidden"] += sum(len(x["variants"]) > 1 for x in item["groups"])
            stats["empty_occupied_together"] += sum(
                {"empty", "occupied"}.issubset(x["variants"]) for x in item["groups"]
            )
            stats["counterfactuals"] += sum(len(x.get("branches", {}))
                                             for history in item["timelines"] for x in history)
            stats["discarded"] += len(item["groups"]) - len(rows)
            examples.extend(rows)
        persist(f"{split}/examples.json", examples)
        if not stats["empty_occupied_together"]:
            raise ValueError("missing identical observations for empty and staffed TCs")
        return examples, dict(stats)

    train, audit = samples("train")
    print("train", len(train), dict(Counter(row["label"] for row in train)), audit, flush=True)
    if stop == "collect":
        return
    model = fit(load(out / "train/examples.json"), plan["features"], plan["actions"], plan["learner"])
    train_report = train_stats(model, train, audit)
    weights = persist("fit/model.json", model)
    if plan["phase"] == "study":
        shuffled = fit(shuffle(train, plan["shuffle_seed"]), plan["features"],
                       plan["actions"], plan["learner"])
        train_report["shuffled_weights"] = persist("fit/shuffled.json", shuffled)
    persist("fit/lock.json", dict(inputs=files["train/examples.json"], weights=weights,
                                  environment=identity, train=train_report))
    if stop == "fit":
        return
    # Evaluate the serialized student. No branch labels are queried during its episodes.
    student = load(out / "fit/model.json")
    control = load(out / "fit/shuffled.json") if "shuffled" in plan["policies"] else None
    games = []
    pairs = turns = rejected = accepted = 0
    for scene, riders in groups(plan, "diagnostics"):
        def play_group():
            return {
                name: {p: [episode(plan, rules, scene, riders, name, p, mirrored,
                                   control if p == "shuffled" else student)
                           for mirrored in (False, True)] for p in plan["policies"]}
                for name in conditions(plan, "diagnostics")
            }

        sample = checkpoint(f"diagnostics/games/{scene.id}-{riders}.json.gz", play_group)
        fits, common = privacy(sample)
        pairs += fits
        turns += common
        for policies in sample.values():
            for pair in policies.values():
                for row in pair:
                    accepted += row["accepted"]
                    rejected += row["rejected"]
                    row.pop("steps")
                    row.pop("events")
        games.append((scene.id, riders, sample))
    result = evaluate(plan, games)
    result.update(accepted=accepted, rejected=rejected, hidden_pairs=pairs,
                  common_prefix_decisions=turns, layout_means=layout_means(games, plan["policies"]))
    if plan["phase"] == "study":
        test, test_audit = samples("diagnostics")
        result["holdout_teacher"] = holdout(student, control, train, test, train_report["majority"], test_audit)
        result["criteria"] = criteria(plan, result)
    else:
        gate = plan["acceptance"]
        retreat = train_report["labels"].get("withdraw", 0) / len(train)
        clear = result["by_condition"]["clear"]["means"]["clone"]
        idle = clear["never_fired"]
        wall = result["by_condition"]["wall"]["means"]
        lower_damage = wall["clone"]["spear_damage"] < wall["blind"]["spear_damage"]
        result["pilot_gate"] = dict(
            withdraw_label_rate=round(retreat, 5), clear_never_fired_rate=idle,
            passed=(gate["minimum_withdraw_label_rate"] <= retreat <= gate["maximum_withdraw_label_rate"]
                    and idle <= gate["maximum_clear_never_fired_rate"]
                    and clear["worker_kills"] >= gate.get("minimum_clear_worker_kill_rate", 0)
                    and (not gate.get("require_wall_damage_reduction") or lower_damage)),
        )
    if stamp((out / "fit/model.json").read_bytes()) != weights:
        raise ValueError("model changed during evaluation")
    report = dict(schema="tactical-clone.results.v1", phase=plan["phase"], native_trials=0,
                  calibrated=False, release=False, rules=rules.fingerprint,
                  engine=spec["revision"], environment=identity, model_sha256=weights,
                  plan_sha256=stamp(encoded(plan)), examples_sha256=files["train/examples.json"],
                  artifacts_sha256=stamp(encoded(files)), training=train_report, evaluation=result)
    persist("summary.json", report)
    persist("checksums.json", files)
    print("results", result["overall"]["paired_utility"], result.get("pilot_gate", {}),
          "mirror differences", len(result["mirror_mismatch"]), flush=True)
    return report
