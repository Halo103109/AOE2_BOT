"""Offline branch interventions and outcome accounting, outside the policies."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from random import Random
from statistics import mean

from sim import Grid, Slot, World
from sim.rules import digest
from .tactics import actors, decide, defend, legal, orders, vector, visible


@dataclass(frozen=True)
class Layout:
    id: str
    seed: int
    tc_distance: float
    lane_offset: float
    villager_gap: float
    spear_gap_x: float
    spear_offset_y: float
    run_delay_s: int
    crew: int


def groups(plan, split):
    for values in plan[split]["layouts"]:
        layout = Layout(*values)
        for riders in plan[split]["riders"]:
            yield layout, riders


def conditions(plan, split):
    result = dict(plan["variants"])
    if split == "diagnostics":
        result.update(plan.get("challenge_only", {}))
    return result


@dataclass(frozen=True)
class Matchup:
    player: int
    opponent: int
    axis: int
    escape: tuple
    delay: int


def setup(plan, rules, layout, riders, condition, reverse):
    """Pair all treatments on identical geometry. Reverse both seat IDs and x."""
    m, timing, roles = plan["map"], plan["timing"], plan["roles"]
    width = m["width"]
    center, mid = m["tc"]
    lane = mid + layout.lane_offset
    start = center - layout.tc_distance
    owner, foe, axis = (2, 1, -1) if reverse else (1, 2, 1)
    slots = [Slot(owner, age=3, facing=axis), Slot(foe, age=3, facing=-axis)]
    w = World(Grid.plain(width, m["height"]), slots, seed=layout.seed, rules=rules,
              hz=timing["hz"], limit_s=timing["horizon_s"], trace=True)
    rng = Random(layout.seed)

    def point(x, y):
        return (width-x if reverse else x, y)

    def line(player, role, count, x, y, spacing):
        for i in range(count):
            jitter = m["jitter_sixteenths"]
            dx = rng.randint(-jitter, jitter) / 16 + 1 / 32
            dy = (i-(count-1)/2) * spacing + rng.randint(-jitter, jitter) / 16
            w.spawn(player, roles[role], point(x+dx, y+dy))

    line(owner, "mounted", riders, start, lane, m["knight_gap"])
    line(foe, "target", 1, start+layout.villager_gap, lane, 0)
    guards, fort = condition
    if guards != "none":
        count = 1 if guards == "light" else 2*riders
        line(foe, guards, count, start+layout.spear_gap_x, lane+layout.spear_offset_y,
             m["spear_gap"])
    if fort != "none":
        w.spawn(foe, roles["fort"], point(center, mid),
                garrison=layout.crew if fort == "crew" else 0)
    return w, Matchup(owner, foe, axis, point(center+5.25, lane), layout.run_delay_s)


def advance(w, pair, plan, view, action):
    """Produce both intents on the prior observation and validate every receipt."""
    cfg, roles = plan["map"], plan["roles"]
    other = w.observe(pair.opponent)
    moves = orders(view, action, roles, cfg["width"], cfg["rally_margin"], pair.axis)
    replies = defend(other, roles, pair.delay, pair.escape)
    legal(view, moves, cfg["width"], cfg["height"])
    legal(other, replies, cfg["width"], cfg["height"])
    receipts = w.advance({pair.player: moves, pair.opponent: replies},
                         until=w.time+plan["timing"]["decision_s"])
    if any(why for _, _, why in receipts) or len(receipts) != len(moves)+len(replies):
        raise ValueError("simulator rejected or omitted a command")
    return moves, replies


def outcome(w, roles, start=0):
    """Post-step outcomes never enter the policy feature function."""
    hits, weapons = Counter(), Counter()
    spawned = {e["actor"]: e["kind_name"] for e in w.events if e["event"] == "spawn"}
    deaths = Counter()
    fired = 0
    for e in w.events[start:]:
        if e["event"] == "damage":
            hits[spawned[e["target"]]] += e["damage"]
            if spawned[e["target"]] == roles["mounted"]:
                weapons[e["weapon"]] += e["damage"]
        elif e["event"] == "death":
            deaths[e["kind_name"]] += 1
        elif e["event"] == "fire" and spawned[e["actor"]] == roles["mounted"]:
            fired += 1

    def loss(role):
        spec = w.rules.types[roles[role]]
        return hits[spec.name] * sum(spec.cost) / spec.hp

    enemy = sum(loss(name) for name in ("target", "light", "heavy"))
    own = loss("mounted")
    return dict(
        utility=round(enemy-own, 6), own_loss=round(own, 6), enemy_loss=round(enemy, 6),
        rider_hp=hits[roles["mounted"]], rider_deaths=deaths[roles["mounted"]],
        worker_kills=deaths[roles["target"]], worker_damage=hits[roles["target"]],
        spear_damage=weapons[roles["light"]] + weapons[roles["heavy"]],
        tc_received=weapons[roles["fort"]], tc_inflicted=hits[roles["fort"]],
        swings=fired, never_fired=int(not fired),
    )


def observe_steps(w, pair, plan, policy, model=None):
    """The caller may fork a snapshot before resuming this iterator."""
    previous_hp = None
    while w.outcome is None:
        v = w.observe(pair.player)
        x = vector(v, previous_hp, plan["roles"])
        previous_hp = sum(u.hp for u in actors(v, plan["roles"]))
        action = decide(policy, x, model)
        yield v, x, action
        advance(w, pair, plan, v, action)


def counterfactuals(w, pair, plan):
    """Every continuation starts from the same world, not a newly seeded game."""
    origin = w.checksum()
    start = len(w.events)
    result = {}
    for action in plan["actions"]:
        branch = w.fork()
        instructions = []
        for step in range(plan["timing"]["teacher_s"] // plan["timing"]["decision_s"]):
            v = branch.observe(pair.player)
            mobile = any(u.kind != plan["roles"]["fort"] for u in visible(v))
            choice = action
            if step and plan["teacher"]["id"] == "local-forks-v2" and not mobile:
                choice = "withdraw"
            moves, replies = advance(branch, pair, plan, v, choice)
            instructions.append(dict(tick=v.tick, ours=[asdict(o) for o in moves],
                                     theirs=[asdict(o) for o in replies]))
        result[action] = dict(result=outcome(branch, plan["roles"], start),
                              commands=instructions, events=branch.events[start:])
    if w.checksum() != origin or len(w.events) != start:
        raise ValueError("a counterfactual changed the original state")
    return result


def aggregate(plan, key, records):
    """Give each compatible hidden variant equal weight before choosing a label."""
    variants = defaultdict(list)
    x = records[0]["x"]
    for rec in records:
        if rec["history"] != key or rec["x"] != x:
            raise ValueError("merged distinguishable observations")
        variants[rec["condition"]].append(rec)
    values = {}
    for action in plan["actions"]:
        per_variant = [
            mean(r["branches"][action]["result"]["utility"] for r in paths)
            for paths in variants.values()
        ]
        values[action] = round(mean(per_variant), 6)
    ties = plan["teacher"]["tie_break"]
    choice = max(ties, key=values.get)
    if max(values.values()) - min(values.values()) < plan["teacher"]["drop_score_spread_below"]:
        choice = None
    return dict(history=key, variants=sorted(variants), x=x, demonstration=choice, utility=values)


def demonstrations(plan, rules, layout, riders, split):
    timelines, matched = [], defaultdict(list)
    prefixes = plan["teacher"]["prefixes"] if split == "train" else ["blind"]
    for condition, params in conditions(plan, split).items():
        for policy in prefixes:
            w, pair = setup(plan, rules, layout, riders, params, False)
            history = ""
            path = []
            for v, x, action in observe_steps(w, pair, plan, policy):
                elapsed = v.tick / v.hz
                if elapsed > max(plan["timing"]["anchors_s"]):
                    break
                history = digest([history, asdict(v)])
                row = dict(condition=condition, prefix=policy, history=history, view=asdict(v),
                           x=x, chosen=action)
                path.append(row)
                if elapsed in plan["timing"]["anchors_s"] and x["riders"] and visible(v):
                    row["branches"] = counterfactuals(w, pair, plan)
                    matched[history].append(row)
            timelines.append(path)
    labels = [aggregate(plan, k, records) for k, records in matched.items()]
    return dict(layout=layout.id, riders=riders, split=split, timelines=timelines, groups=labels)


def episode(plan, rules, layout, riders, condition, policy, reverse, model):
    params = conditions(plan, "diagnostics")[condition]
    w, pair = setup(plan, rules, layout, riders, params, reverse)
    trace, canonical = [], []
    history = ""
    for v, x, action in observe_steps(w, pair, plan, policy, model):
        if not x["riders"]:
            continue
        moves = orders(v, action, plan["roles"], plan["map"]["width"],
                       plan["map"]["rally_margin"], pair.axis)
        history = digest([history, asdict(v)])
        trace.append(dict(view=asdict(v), x=x, action=action, history=history,
                          orders=[asdict(o) for o in moves]))
        normalized = []
        actors_by_index = {u.id: i for i, u in enumerate(v.own)}
        for o in moves:
            dest = o.point
            if dest:
                px, py = dest
                dest = (plan["map"]["width"]-px if reverse else px, py)
            normalized.append((actors_by_index[o.actor], o.verb, o.target, dest))
        canonical.append((v.tick, x, action, normalized))
    result = outcome(w, plan["roles"])
    actions = [row["action"] for row in trace]
    result.update(withdraw_only=int(all(a == "withdraw" for a in actions)),
                  first_withdraw=int(actions[0] == "withdraw"),
                  withdrew=int("withdraw" in actions), commands=sum(len(r["orders"]) for r in trace))
    return dict(condition=condition, policy=policy, reverse=reverse,
                accepted=w.counts["accepted"], rejected=w.counts["rejected"],
                steps=trace, normalized=digest(canonical), result=result, events=w.events)
