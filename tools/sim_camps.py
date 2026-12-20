"""Counterfactual camp decisions after a real depletion and delivery prefix."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from math import cos, dist, sin, tau
from pathlib import Path
from statistics import mean

from sim import Order, Rules, Slot, World
from sim.economy import audit
from sim.map import Grid
from sim.rules import RESOURCES, digest, number

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "experiments/camps/protocol-v1.json").read_text(encoding="utf8"))
CAMPS = {"wood": "lumber_camp", "gold": "mining_camp", "stone": "mining_camp"}
SIZE = 48
ZERO = (0,) * len(RESOURCES)


@dataclass(frozen=True)
class Layout:
    resource: str
    case: str = "far"
    offset: int = 0
    mirror: bool = False

    def __post_init__(self):
        if self.resource not in CAMPS or self.case not in PROTOCOL["cases"]:
            raise ValueError("unknown camp experiment")
        if type(self.offset) is not int or self.offset not in PROTOCOL["offsets"] or type(self.mirror) is not bool:
            raise ValueError("invalid geometry")

    @property
    def parameters(self):
        return {**PROTOCOL["defaults"], **PROTOCOL["cases"][self.case]}

    def point(self, x, y):
        return (SIZE-x if self.mirror else x, y)


def setup(layout, *, rules=None):
    """Finish harvesting the first patch, including return trips, before any treatment."""
    cfg, kind = layout.parameters, layout.resource
    rules = rules or Rules.load()
    worker, camp = rules.types["villager"], rules.types[CAMPS[kind]]
    if camp.footprint != 2 or worker.speed <= 0 or kind not in worker.gathers or kind not in camp.accepts:
        raise ValueError("layout requires a working two-tile camp and mobile gatherers")
    old_amount = cfg["crew"]*worker.capacity
    initial = cfg["wood"]-(old_amount if kind == "wood" else 0)
    world = World(Grid.plain(SIZE, 30), [Slot(2, age=3, stock={"wood": initial}), Slot(7, age=3)],
                  rules=rules, hz=PROTOCOL["hz"], limit_s=PROTOCOL["warmup_s"]+cfg["horizon"])
    at = layout.point
    world.spawn(2, camp.name, at(10, 14))
    world.spawn(2, "house", at(6, 9))
    world.spawn(2, "house", at(6, 19))
    old = world.resource(kind, at(12.5, 14.5), old_amount)
    x = 10+cfg["distance"]+layout.offset
    nodes = ((-1, 0), (0, 1.5), (1, -1.5)) if cfg.get("spread") else ((0, 0),)
    share, extra = divmod(cfg["amount"], len(nodes))
    for i, (dx, dy) in enumerate(nodes):
        world.resource(kind, at(x+dx, 14.5+dy), share+int(i < extra))
    if cfg["risk"] != "none":
        world.spawn(7, "castle", at(x-1.5, 4))
    # The scout either observes the fort while moving into place or starts on
    # the safer side. It ends on the same tile in every paired intervention.
    end = at(x+.5, 16.5)
    start = at(x-.5, 7.5) if cfg["risk"] == "known" else end
    scout = world.spawn(2, "scout", start)
    actions = [Order(scout, "move", point=end)] if start != end else []
    for i in range(cfg["crew"]):
        angle = i*tau/cfg["crew"]
        uid = world.spawn(2, "villager", at(12.5+.7*cos(angle), 14.5+.7*sin(angle)))
        actions.append(Order(uid, "gather", old))
    receipts = world.advance({2: actions}, until=PROTOCOL["warmup_s"])
    view = world.observe(2)
    if (any(error for _, _, error in receipts) or world.nodes[old].amount or
            any(u.cargo for u in view.own) or view.stock[1] != cfg["wood"] or
            world.players[2].totals.get("delivered", ZERO)[RESOURCES.index(kind)] != old_amount):
        raise ValueError("prefix did not finish the first patch and all deliveries")
    audit(world)
    return world


@dataclass(frozen=True)
class Decision:
    reason: str
    build: bool
    targets: tuple[int, ...]
    site: tuple[float, float]
    camp: str
    builder: int
    gain: float
    danger: bool


def decide(view, rules, kind, policy, seconds, *, price=None):
    """Use only remembered resources and contacts plus own stock, crew and public rates."""
    if policy not in PROTOCOL["policies"] or kind not in CAMPS:
        raise ValueError("unknown resource or policy")
    number(seconds, .001)
    price = PROTOCOL["illustrative_wood_prices"][kind] if price is None else number(price)
    camp, worker = rules.types[CAMPS[kind]], rules.types["villager"]
    nodes = [n for n in view.resources if n[1] == kind and n[3] > 0 and n[4] == "land"]
    crews = [u for u in view.own if u.kind == worker.name and not u.inside]
    depots = [u for u in view.own if u.finished and kind in rules.types[u.kind].accepts]
    if not nodes or not crews or not depots:
        raise ValueError("need a scouted resource, gatherer and deposit building")
    # Each scenario exposes a single new patch, either one node or a small
    # cluster. Assign the latter cyclically so it does not become one queue.
    targets = tuple(n[0] for n in nodes)
    pos = tuple(mean(n[2][i] for n in nodes) for i in (0, 1))
    amount = sum(n[3] for n in nodes)
    old = min(depots, key=lambda u: dist(pos, u.pos))
    site = pos[0]+(-1.5 if pos[0] > old.pos[0] else 1.5), pos[1]-2.5
    builder = min(crews, key=lambda u: (dist(site, u.pos), u.id))

    def rate(distance, width):
        walk = max(0, distance-1-width/2-worker.radius-.8)
        cycle = worker.capacity/rules.rates[kind]+2*walk/worker.speed
        return worker.capacity/cycle

    slow = rate(dist(old.pos, pos), rules.types[old.kind].footprint)
    fast = rate(dist(site, pos), camp.footprint)
    approach = mean(max(0, dist(pos, u.pos)-1)/worker.speed for u in crews)
    completion = camp.seconds+max(0, dist(site, builder.pos)-camp.footprint/2-worker.radius-.8)/worker.speed
    work = max(0, seconds-approach)
    waiting = min(work, max(0, completion-approach))
    before = min(amount, len(crews)*work*slow)
    after = min(amount, (len(crews)-1)*waiting*slow + len(crews)*(work-waiting)*fast)
    gain = after-before
    danger = any(u.owner not in view.allies and rules.types[u.kind].attack and
                 dist(u.pos, site) <= rules.types[u.kind].reach + rules.types[u.kind].footprint/2 + 2
                 for u in (*view.visible, *view.memory))
    if policy == "single":
        reason = "keep_original"
    elif any(have < cost for have, cost in zip(view.stock, camp.cost)):
        reason = "insufficient"
    elif policy == "depleted":
        reason = "build"
    elif danger:
        reason = "danger"
    elif view.stock[1]-camp.cost[1] < PROTOCOL["wood_reserve"]:
        reason = "budget"
    elif price*gain < camp.cost[1]*PROTOCOL["cost_margin"]:
        reason = "low_return"
    else:
        reason = "build"
    return Decision(reason, reason == "build", targets, site, camp.name, builder.id, round(gain, 3), danger)


def _commands(view, decision, sight, started):
    remaining = {n[0] for n in view.resources if n[3] > 0}
    for i, u in enumerate(v for v in view.own if v.kind == "villager"):
        target = decision.targets[i % len(decision.targets)]
        if decision.build and u.id == decision.builder and not started:
            if dist(u.pos, decision.site) <= sight:
                yield Order(u.id, "build", point=decision.site, item=decision.camp)
            elif u.order.verb != "move":
                yield Order(u.id, "move", point=(decision.site[0], decision.site[1]+1.5))
        elif u.order.verb == "idle" and target in remaining:
            yield Order(u.id, "gather", target)


def _labor(w, workers, counts):
    prior = {i: (u.pos, u.order.verb, u.work, u.cargo) for i, u in w.units.items() if i in workers}
    w.step()
    counts["dead"] += len(workers)-len(prior)
    for uid, (pos, order, work, cargo) in prior.items():
        u = w.units.get(uid)
        if order in ("move", "finish"):
            counts["building"] += 1
        elif order == "gather" and u and u.pos != pos:
            counts["walking"] += 1
        elif order == "gather" and u and (u.work != work or u.cargo > cargo):
            counts["gathering"] += 1
        else:
            counts["other"] += 1


def _measure(w, source, decision):
    workers = {u.id for u in w.observe(2).own if u.kind == "villager"}
    started = False
    counts = Counter()
    while w.tick < w.limit:
        if w.tick % (w.hz*PROTOCOL["control_s"]) == 0:
            actions = list(_commands(w.observe(2), decision, w.rules.types["villager"].sight, started))
            if any(error for _, _, error in w.issue({2: actions})):
                raise AssertionError("a planned worker order failed")
            started |= any(o.verb == "build" for o in actions)
        _labor(w, workers, counts)
    audit(w)
    if sum(counts.values()) != len(workers)*(w.tick-source.tick):
        raise AssertionError("unaccounted worker time")
    labor = {k: counts[k]/w.hz for k in ("building", "walking", "gathering", "other", "dead")}
    player, old = w.players[2], source.players[2]

    def delta(key):
        return [a-b for a, b in zip(player.totals.get(key, ZERO), old.totals.get(key, ZERO))]

    delivered, spent = delta("delivered"), delta("spent")
    cash = [v-c for v, c in zip(delivered, spent)]
    if cash != [v-b for v, b in zip(player.stock, old.stock)]:
        raise AssertionError("net delivery differs from inventory")
    lost = sum(i not in w.units for i in workers)
    adjusted = [net-lost*unit for net, unit in zip(cash, w.rules.types["villager"].cost)]
    held = sum(u.cargo for i, u in w.units.items() if i in workers)
    idle = sum(u.cargo for i, u in w.units.items() if i in workers and u.order.verb == "idle")
    if sum(delta("collected")) != sum(delivered)+sum(delta("lost"))+held:
        raise AssertionError("cargo movement does not balance")
    extra = sum(e["amount"] for e in w.events[len(source.events):]
                if e["event"] == "delivery" and e["target"] not in source.units)
    return dict(order=asdict(decision), paid=started, completed=w.constructed[2, decision.camp],
                destroyed=w.losses[2, decision.camp], delivered=delivered, spent=spent, cash=cash,
                to_new=extra, held=held, idle_cargo=idle,
                labor=labor, workers_lost=lost, cargo_lost=delta("lost"), adjusted=adjusted,
                final=w.checksum(), trace=digest(w.events))


def branches(layout, *, rules=None):
    source = setup(layout, rules=rules)
    if rules is not None and source.rules.fingerprint != rules.fingerprint:
        raise AssertionError("the world did not use the requested rules")
    before, view = source.checksum(), source.observe(2)
    outcomes = {}
    for policy in PROTOCOL["policies"]:
        decision = decide(view, source.rules, layout.resource, policy, layout.parameters["horizon"])
        w = source.fork()
        if w.checksum() != before:
            raise AssertionError("branch reset changed the opening")
        outcomes[policy] = _measure(w, source, decision)
    if source.checksum() != before:
        raise AssertionError("the shared opening was modified")
    return dict(layout=asdict(layout), initial=before, outcomes=outcomes)


def _dominance(before, after):
    plus = any(b > a for a, b in zip(before, after))
    minus = any(b < a for a, b in zip(before, after))
    if plus and minus:
        return "trade"
    return "better" if plus else "worse" if minus else "same"


def _mean(values):
    return round(mean(values), 3)


def aggregate(rows):
    panels, results = {}, {}
    for row in rows:
        layout = row["layout"]
        key = layout["resource"]+"/"+layout["case"]
        arms = panels.setdefault(key, {})
        geometry = layout["offset"], layout["mirror"]
        if geometry in arms:
            raise ValueError("duplicate geometry in camp results")
        arms[geometry] = row["outcomes"]
    policies = PROTOCOL["policies"]
    for key, arms in panels.items():
        if set(arms) != {(i, m) for i in PROTOCOL["offsets"] for m in PROTOCOL["mirror"]}:
            raise ValueError("incomplete camp sweep")
        groups = [[row[p] for row in arms.values()] for p in policies]
        index = RESOURCES.index(key.split("/")[0])

        def averages(read):
            return [_mean(read(row) for row in group) for group in groups]

        vector = [[_mean(row["adjusted"][i] for row in group) for i in range(len(RESOURCES))]
                  for group in groups]
        results[key] = dict(
            delivered=averages(lambda r: r["delivered"][index]),
            to_new=averages(lambda r: r["to_new"]), wood_paid=averages(lambda r: r["spent"][1]),
            held=averages(lambda r: r["held"]), idle_cargo=averages(lambda r: r["idle_cargo"]),
            cargo_lost=averages(lambda r: sum(r["cargo_lost"])),
            workers_lost=averages(lambda r: r["workers_lost"]), adjusted=vector,
            building_s=averages(lambda r: r["labor"]["building"]),
            walking_s=averages(lambda r: r["labor"]["walking"]),
            gathering_s=averages(lambda r: r["labor"]["gathering"]),
            dead_s=averages(lambda r: r["labor"]["dead"]),
            completed=averages(lambda r: r["completed"]), destroyed=averages(lambda r: r["destroyed"]),
            estimated_gain=_mean(row["order"]["gain"] for row in groups[-1]),
            decisions=dict(Counter(row["order"]["reason"] for row in groups[-1])),
            comparisons={p: dict(Counter(_dominance(r["single"]["adjusted"], r[p]["adjusted"])
                                         for r in arms.values())) for p in policies[1:]},
            mirror_delivery_differences=[sum(arms[i, False][p]["delivered"] != arms[i, True][p]["delivered"]
                                             for i in PROTOCOL["offsets"]) for p in policies])
    return results


def study(rules):
    sources = [ROOT/"sim"/(mod+".py") for mod in ("world", "model", "combat", "economy",
                                                  "map", "rules")]
    code = digest({p.name: p.read_text(encoding="utf8") for p in sources+[Path(__file__)]})
    rows = [branches(Layout(kind, case, offset, mirror), rules=rules)
            for kind in PROTOCOL["resources"] for case in PROTOCOL["cases"]
            for offset in PROTOCOL["offsets"] for mirror in PROTOCOL["mirror"]]
    report = dict(schema="camps.summary.v1", protocol=digest(PROTOCOL), implementation=code,
                  rules=rules.fingerprint, resources=RESOURCES, policies=PROTOCOL["policies"],
                  layouts=len(rows), games=len(rows)*len(PROTOCOL["policies"]), runs_sha256=digest(rows),
                  cases=aggregate(rows))
    return report, rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--output", type=Path, required=True, help="new local directory")
    args = cli.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        summary, rows = study(Rules.load(args.rules))
        args.output.mkdir(parents=True)
        for name, payload in (("runs", rows), ("summary", summary)):
            with (args.output / f"{name}.json").open("x", encoding="utf8", newline="\n") as f:
                json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)
                f.write("\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    except (ValueError, TypeError, OSError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
