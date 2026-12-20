"""Generate direct counterfactual labels from paid projects in a pinned simulator."""
from __future__ import annotations

from dataclasses import asdict
from itertools import product

from sim import Grid, Slot, World, Order, Rules
from sim.economy import audit
from tools import site_agents as agents
from tools.sim_foundation_cases import Setup
from tools.sim_foundation_trial import play, replay
from training import paired_runs as io
from . import model


def validate(plan):
    seen = set()
    identifiers = set()
    if tuple(plan["actions"]) != model.ACTIONS or plan["source_records_used_as_training"]:
        raise ValueError("unexpected arm or dataset")
    if sorted(x for group in plan["views"] for x in group) != sorted(plan["scenarios"]):
        raise ValueError("invalid observation groups")
    for phase, splits in plan["layouts"].items():
        sizes = set()
        for stage in ("train", "validation", "holdout"):
            for r in splits[stage]:
                shape = tuple(r[k] for k in ("early_percent", "late_percent", "gap", "offset", "sign"))
                if r["id"] in identifiers or shape in seen:
                    raise ValueError("overlapping layout")
                if not 0 < r["late_percent"] < r["early_percent"] < 100 or r["sign"] not in (-1, 1):
                    raise ValueError("invalid work parameters")
                if stage == "holdout" and r["cutters"] in sizes:
                    raise ValueError("seen holdout staffing")
                if stage != "holdout":
                    sizes.add(r["cutters"])
                seen.add(shape)
                identifiers.add(r["id"])


def prepare(plan, rules, r, kind, scenario, mirror):
    home, away, axis = (7, 3, -1) if mirror else (3, 7, 1)
    w = World(
        Grid.plain(48, 48),
        [Slot(home, age=3, stock=(0, 1200, 0, 1400), facing=axis), Slot(away, age=3, facing=-axis)],
        seed=plan["seed"],
        rules=rules,
        hz=plan["hz"],
        limit_s=480,
    )
    s = Setup(dict(study="assist", kind=kind), mirror, w, home, away)
    location = {"early": 24 + r["sign"] * r["gap"] // 2, "late": 24 - r["sign"] * r["gap"] // 2}
    seconds = rules.types[kind].seconds
    elapsed = {k: r[k + "_percent"] * seconds / 100 for k in location}
    for name, y in location.items():
        u = s.spawn("villager", 19.5, y)
        s.start(name, s.point(22, y), u)
        if name == "early":
            s.wait(elapsed["early"] - elapsed["late"])
    s.wait(elapsed["late"] - 2)
    wy = 24 + r["offset"]
    s.spawn("lumber_camp", 14, wy)
    point = s.point(17.5, wy + 0.5)
    w.resource("wood", point, 2000)
    cutters = [
        s.spawn("villager", 17.25, wy + 0.5 + 0.55 * (i - (r["cutters"] - 1) / 2))
        for i in range(r["cutters"])
    ]
    supply = next(i for i, k, pos, *_ in w.observe(home).resources if pos == point and k == "wood")
    s.send(*(Order(i, "gather", supply) for i in cutters))
    mode, site = plan["scenarios"][scenario]
    if mode != "none":
        y = location[site]
        direction = 1 if y > 24 else -1
        s.spawn("knight", 20.5, y + direction * (9 if mode == "hidden" else 4), away=True)
        s.destination = (
            s.point(20.5, 47.5 if direction > 0 else 0.5) if mode == "feint" else s.point(22, y)
        )
    s.wait(2)
    obs = w.observe(home)
    if bool(agents.enemies(obs)) != (mode in ("feint", "attack")):
        raise ValueError("threat visibility")
    s.reserves = agents.woodcutters(obs)
    if len(s.reserves) != len(cutters):
        raise ValueError("incorrect volunteer count")
    for label, i in s.sites.items():
        if w.units[i].builders_needed != w.ticks(seconds - elapsed[label]):
            raise ValueError("project progress")
    for name in ("lower_hp", "higher_hp"):
        if len(agents.dispatch(obs, kind, name)) != len(cutters):
            raise ValueError("out of assignment range")
    if w.counts["foundation"] != 2 or w.counts["rejected"]:
        raise ValueError("unpaid or rejected setup")
    s.end = w.tick + w.ticks(seconds * plan["deadline_fraction"])
    audit(w)
    return s


def paired(plan, rules, layout, kind, name, verify, models=None):
    traces = []
    reference = None
    for mirror in (False, True):
        s = prepare(plan, rules, layout, kind, name, mirror)
        view = s.w.observe(s.home)
        x = model.features(view, kind, rules)
        outcomes = {k: play(s, plan, k) for k in plan["actions"]}
        if verify:
            for t in outcomes.values():
                replay(s, t)
        initial = {t["initial"] for t in outcomes.values()}
        if len(initial) != 1 or any(t["metrics"]["rejected"] for t in outcomes.values()):
            raise ValueError("different start or rejection")
        duration = (s.end - s.w.tick) / s.w.hz
        metrics = {k: v["metrics"] for k, v in outcomes.items()}
        if models:
            for m in models.values():
                choice = model.predict(m["tree"], x)
                orders = model.intervene(view, kind, rules, m["tree"])
                first = outcomes[choice]["orders"][0]["home"]
                if [asdict(o) for o in orders] != first:
                    raise ValueError("model did not issue the evaluated order")
        comparable = dict(
            x=x,
            duration=duration,
            results=metrics,
            commands={k: t["decision_sha256"] for k, t in outcomes.items()},
        )
        if reference is not None and reference != comparable:
            raise ValueError(("mirror mismatch", layout["id"], kind, name))
        reference = comparable
        traces.append(dict(view=asdict(view), setup=s.w.events, mirror=mirror, trials=outcomes))
    return reference, traces


def component(job):
    plan, split, r, kind, dest, source, verify, models = job
    key = r["id"] + "-" + kind
    path = dest / split / (key + ".json.gz")
    stored = io.resume(path, source, verify)
    if stored is None:
        rules = Rules.load()
        rows = []
        traces = {}
        for name in plan["scenarios"]:
            value, trace = paired(plan, rules, r, kind, name, verify, models)
            rows.append(dict(layout=r["id"], kind=kind, crew=r["cutters"], scenario=name, **value))
            traces[name] = trace
        for group in plan["views"]:
            for j in range(2):
                if len({io.stamp(io.encode(traces[name][j]["view"])) for name in group}) != 1:
                    raise ValueError(("distinguishable hidden intents", key, group))
        stored = dict(layout=r, split=split, rows=rows, traces=traces)
        io.save(path, stored, source, verify)
    if (
        stored["layout"] != r
        or stored["split"] != split
        or any(row["kind"] != kind for row in stored["rows"])
    ):
        raise ValueError("incorrect cached rows")
    return stored["rows"]


def collect(plan, phase, split, folder, source, workers, verify=False, models=None):
    from tools.sim_study import ordered

    groups = list(product(plan["layouts"][phase][split], plan["kinds"]))
    jobs = [(plan, split, r, kind, folder, source, verify, models) for r, kind in groups]
    rows = []
    for no, out in enumerate(ordered(component, jobs, workers), 1):
        rows.extend(out)
        if no % 4 == 0 or no == len(jobs):
            print(f"{split} {no}/{len(jobs)} groups, {len(rows)} paired examples", flush=True)
    return rows


def examples(rows, cost):
    return [
        dict(
            x=r["x"], values={k: model.utility(m, r["duration"], cost) for k, m in r["results"].items()}
        )
        for r in rows
    ]
