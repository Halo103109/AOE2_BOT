"""Fit, select and then evaluate. Every split has its own write-once receipts."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum
from statistics import mean

from training import paired_runs as io
from . import PACKAGE, PIN, PLAN, model, rollouts


def choices(x, models):
    return dict(
        **{k: k for k in model.ACTIONS},
        manual=model.baseline(x),
        **{k: model.predict(v["tree"], x) for k, v in models.items()},
    )


def compare(rows, models, price):
    evaluated = rollouts.examples(rows, price)
    policies = list(choices(rows[0]["x"], models))
    stats = {}
    for name in policies:
        selected = [choices(r["x"], models)[name] for r in rows]
        results = [r["results"][k] for r, k in zip(rows, selected, strict=True)]
        returns = [d["values"][k] for d, k in zip(evaluated, selected, strict=True)]
        stats[name] = dict(
            n=len(returns),
            mean=round(mean(returns), 6),
            actions=dict(Counter(selected)),
            regret=round(mean(max(e["values"].values()) - v for e, v in zip(evaluated, returns)), 6),
            **{
                field: sum(m[field] for m in results)
                for field in (
                    "completed",
                    "surviving_completed",
                    "loss_workers",
                    "loss_reserve",
                    "wood",
                    "reserve_work_s",
                )
            },
        )
    return stats


def difference(group, base):
    return round(group["policy"]["mean"] - group[base]["mean"], 6)


def report(holdout, models, plan):
    price = plan["credit"]
    table = compare(holdout, models, price)
    alternative = [
        dict(price=price | e, results=compare(holdout, models, price | e)) for e in plan["sensitivity"]
    ]
    groups = {}
    for field in ("kind", "crew", "scenario", "layout"):
        split = defaultdict(list)
        for r in holdout:
            split[str(r[field])].append(r)
        groups[field] = {k: compare(v, models, price) for k, v in sorted(split.items())}
    layout_gains = [difference(g, "lower_hp") for g in groups["layout"].values()]
    targets = plan["targets"]
    checks = {
        "gain_vs_" + key: difference(table, arm) >= targets["gain_vs_" + key]
        for key, arm in (
            ("prior", "lower_hp"),
            ("keep", "keep"),
            ("manual", "manual"),
            ("shuffled", "shuffled"),
        )
    }
    checks.update(
        fewer_reserve_deaths_than_prior=table["policy"]["loss_reserve"]
        < table["lower_hp"]["loss_reserve"],
        completions_at_least_prior=table["policy"]["surviving_completed"]
        >= table["lower_hp"]["surviving_completed"],
        positive_vs_prior_layouts=sum(g > 0 for g in layout_gains)
        >= targets["positive_vs_prior_layouts"],
        positive_vs_prior_all_costs=all(difference(a["results"], "lower_hp") > 0 for a in alternative),
    )
    if set(checks) != set(targets):
        raise ValueError("missing comparison")
    return dict(
        pooled=table,
        by=groups,
        sensitivity=alternative,
        criteria=checks,
        passed=all(checks.values()),
        layout_gains=layout_gains,
    )


def run(*, workers=1, stop="all", verify=False):
    plan, phase, source = io.frozen(PACKAGE, PLAN, PIN)
    folder = io.ROOT.parent
    rollouts.validate(plan)
    if stop not in ("fit", "select", "all") or (verify and stop != "all"):
        raise ValueError("unknown phase")
    counts = {}

    def split(name, lock, models=None):
        rows = rollouts.collect(plan, phase, name, folder, lock, workers, verify, models)
        samples = rollouts.examples(rows, plan["credit"])
        counts[name] = len(rows)
        io.write(folder / name / "examples.json", samples, verify)
        io.write(folder / name / "audit.json", rows, verify)
        return rows, samples

    _, train = split("train", source)
    candidates = model.fit_all(train, plan, phase)
    candidate_hash = io.write(
        folder / "fit/candidates.json",
        dict(source=source, models=candidates, training_sha256=io.stamp(io.encode(train))),
        verify,
    )
    print("fitted", candidate_hash, flush=True)
    if stop == "fit":
        return
    _, validation = split("validation", candidate_hash)
    selected = model.select(candidates, validation)
    lock = io.write(
        folder / "fit/selected.json",
        dict(models=selected, fit=candidate_hash, validation_sha256=io.stamp(io.encode(validation))),
        verify,
    )
    print("selected", lock, flush=True)
    if stop == "select":
        return
    held, _ = split("holdout", lock, selected)
    result = report(held, selected, plan)
    decisions = [
        dict(
            layout=r["layout"],
            kind=r["kind"],
            scenario=r["scenario"],
            x=r["x"],
            actions=choices(r["x"], selected),
        )
        for r in held
    ]
    io.write(folder / "holdout/predictions.json", decisions, verify)
    total = sum(counts.values())
    records = dict(
        rows=counts,
        mirrored_pairs=total * len(plan["actions"]),
        directions=total * len(plan["actions"]) * 2,
        unchanged_observation_groups=total // len(plan["scenarios"]) * len(plan["views"]) * 2,
        model_calls_checked=counts["holdout"] * len(selected) * 2,
    )
    summary = dict(
        schema="site-policy.summary.v1",
        source=source,
        phase=phase,
        plan=PIN,
        teacher="own low-HP fallback plus paired simulated returns",
        records=records,
        model_depths={k: m["depth"] for k, m in selected.items()},
        fitted=candidate_hash,
        lock=lock,
        native_trials=0,
        calibrated=False,
        release=False,
        teacher_decisions_from_game=0,
        **result,
    )
    io.write(folder / "summary.json", summary, verify)
    meta = io.manifest(
        folder, ["environment.json", "train", "validation", "holdout", "fit", "summary.json"], verify
    )
    if io.frozen(PACKAGE, PLAN, PIN)[2] != source:
        raise ValueError("source changed")
    print("verified" if verify else "saved", meta, summary["records"], summary["criteria"], flush=True)
    return summary
