"""A shallow cost-sensitive policy tree. The prior is a same-kind low-HP assignment."""
from __future__ import annotations

from copy import deepcopy
from math import dist, fsum
from random import Random

from tools import site_agents as agents

METHODS = ("policy", "masked", "shuffled")
ACTIONS = ("lower_hp", "keep", "higher_hp")


def features(view, kind, rules):
    """Public facts only. Do not pass rival orders, an objective, or a start-state ID."""
    sites = sorted(
        (u for u in view.own if u.kind == kind and not u.finished), key=lambda s: (s.hp, s.id)
    )
    jobs = agents.woodcutters(view)
    crew = [u for u in view.own if u.id in jobs]
    if len(sites) != 2 or not crew:
        raise ValueError("outside paired project support")
    specs = rules.types
    knights = [u for u in agents.enemies(view) if u.kind == "knight"]
    out = dict(crew=len(crew), duration_s=specs[kind].seconds)
    for label, site in zip(("low", "high"), sites, strict=True):
        distance = fsum(dist(site.pos, w.pos) for w in crew) / len(crew)
        out[label + "_distance"] = round(distance, 2)
        out[label + "_hp"] = round(site.hp / specs[kind].hp, 3)
        out[label + "_danger"] = round(min((dist(site.pos, k.pos) for k in knights), default=99), 2)
    return out


def baseline(x):
    return "keep" if x["low_danger"] <= 7 else "lower_hp"


def utility(metrics, end_s, weights):
    usable = fsum(
        end_s - t
        for k, t in metrics["completion_s"].items()
        if t is not None and metrics["status"][k] == "completed"
    )
    return (
        weights["surviving_completed"] * metrics["surviving_completed"]
        + weights["usable_second"] * usable
        + weights["delivered_wood"] * metrics["wood"]
        - weights["worker_lost"] * metrics["loss_workers"]
    )


def predict(tree, x):
    while "feature" in tree:
        tree = tree["left"] if x[tree["feature"]] <= tree["cut"] else tree["right"]
    return tree["action"]


def intervene(view, kind, rules, tree):
    """Use only inside the two-foundation, woodcutter setting."""
    x = features(view, kind, rules)
    return agents.dispatch(view, kind, predict(tree, x))


def fit(samples, actions, depth, params, phase, control="policy"):
    """Maximize rollout return rather than matching the most frequent chosen action."""
    if (
        control not in METHODS
        or tuple(actions) != ACTIONS
        or depth not in params["depths"]
        or not samples
    ):
        raise ValueError("unknown model")
    if any(
        set(s) != {"x", "values"}
        or set(s["values"]) != set(actions)
        or set(s["x"]) != set(samples[0]["x"])
        for s in samples
    ):
        raise ValueError("unexpected trainer inputs")
    if control == "shuffled":
        samples = deepcopy(samples)
        targets = [s["values"] for s in samples]
        Random(params["shuffle_seed"]).shuffle(targets)
        for item, t in zip(samples, targets, strict=True):
            item["values"] = t
    fields = sorted(k for k in samples[0]["x"] if control != "masked" or not k.endswith("_danger"))
    minimum = params["pilot_min_cases" if phase == "pilot" else "min_cases"]

    def choice(rows):
        scores = {k: fsum(r["values"][k] for r in rows) for k in actions}
        best = max(actions, key=scores.get)
        if scores[best] - scores[actions[0]] <= len(rows) * params["prior_margin"]:
            best = actions[0]
        return best, scores[best], scores

    def grow(group, d):
        action, score, total = choice(group)
        node = dict(
            n=len(group), action=action, mean={k: round(n / len(group), 6) for k, n in total.items()}
        )
        if d == 0 or len(group) < minimum * 2:
            return node
        best = score + len(group) * params["improvement"]
        split = None
        for k in fields:
            ordered = sorted(group, key=lambda r: r["x"][k])
            for i in range(minimum, len(group) - minimum + 1):
                u, v = ordered[i - 1]["x"][k], ordered[i]["x"][k]
                if u == v:
                    continue
                left, right = ordered[:i], ordered[i:]
                value = choice(left)[1] + choice(right)[1]
                if value > best:
                    split = (k, (u + v) / 2, left, right)
                    best = value
        if split:
            k, cut, left, right = split
            node.update(feature=k, cut=cut, left=grow(left, d - 1), right=grow(right, d - 1))
        return node

    return grow(samples, depth)


def fit_all(examples, plan, phase):
    return {
        name: {
            str(depth): fit(examples, plan["actions"], depth, plan["model"], phase, name)
            for depth in plan["model"]["depths"]
        }
        for name in METHODS
    }


def select(candidates, validation):
    if not validation:
        raise ValueError("empty validation")
    selected = {}
    for name, pool in candidates.items():
        returns = {
            d: fsum(row["values"][predict(tree, row["x"])] for row in validation)
            for d, tree in pool.items()
        }
        d = max(returns, key=lambda d: (returns[d], -int(d)))
        selected[name] = dict(depth=int(d), totals=returns, tree=pool[d])
    return selected
