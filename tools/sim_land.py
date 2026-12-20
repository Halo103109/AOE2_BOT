"""LAND-02/03 paired offline experiments, one fork per arm, no game or network."""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
from statistics import mean

from sim import Order, Rules, Slot, World
from sim.combat import can_fire
from sim.economy import audit
from sim.map import Grid
from tools.command_control import CommandControl
from tools.sim_land_control import Lane, Siege, category, micro

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/land/protocol-v1.json"
PLAN = json.loads(PROTOCOL.read_text(encoding="utf8"))
HZ = PLAN["hz"]


@dataclass(frozen=True)
class Trial:
    kind: str
    seed: int
    heading: str
    gap: int = 0
    screen: str = ""
    lag_ticks: int = 0
    blocked: bool = False
    defender: bool = False
    production: bool = False

    @property
    def lane(self):
        return Lane(self.heading, self.gap)

    @property
    def slots(self):
        return (3, 8) if self.heading == "east" else (8, 3)

    @property
    def duration(self):
        return PLAN[self.kind]["duration_s"]


def trials(kind, split):
    cfg = PLAN[kind]
    for seed, heading in product(PLAN[split], PLAN["heading"]):
        if kind == "micro":
            for gap, screen, lag in product(cfg["gap"], cfg["screen"], cfg["lag_ticks"]):
                yield Trial(kind, seed, heading, gap, screen, lag)
        else:
            for wall, guard, jobs in product(cfg["blocked"], cfg["defender"], cfg["production"]):
                yield Trial(kind, seed, heading, blocked=wall, defender=guard, production=jobs)


def install(world, orders):
    for slot, actor, error in world.issue(orders):
        if error:
            raise ValueError(f"fixture order failed at {world.tick}: {slot} {actor} {error}")


def setup(case, rules):
    left, right = case.slots
    lane = case.lane
    jitter = .12
    if case.kind == "micro":
        cells = [["."] * 40 for _ in range(25)]
        for y in range(len(cells)):
            if abs(y-12) > case.gap // 2:
                cells[y][17:21] = list("####")
    else:
        cells = [["."] * 40 for _ in range(30)]
        if case.blocked:
            for y in range(13, 18):
                for x in range(16, 21):
                    if x in (16, 20) or y in (13, 17):
                        cells[y][x] = "#"
    grid = Grid(["".join(row if case.heading == "east" else reversed(row)) for row in cells])
    w = World(grid, [Slot(left, age=3), Slot(right, age=3, stock=(1200, 1200, 800, 0))],
              rules=rules, seed=case.seed, hz=HZ, limit_s=case.duration + 5)
    rng = w.rng("land-layout")

    def mobile(slot, name, x, y):
        return w.spawn(slot, name, lane.point(x+rng.uniform(-jitter, jitter), y+rng.uniform(-jitter, jitter)))

    if case.kind == "micro":
        attackers = [mobile(left, "knight", 14.5, y) for y in (11.7, 13.3)]
        attackers += [mobile(left, "crossbowman", 13., y) for y in (11., 12., 13., 14.)]
        pikes = []
        if case.screen != "none":
            x = 17.5 if case.screen == "near" else 22.5
            pikes = [mobile(right, "pikeman", x, y) for y in (11.6, 12.5, 13.4)]
        for y in (11.5, 13.5):
            mobile(right, "villager", 24., y)
        # All arms already march when the first delayed observation arrives.
        install(w, {left: [Order(a, "assault", point=lane.point(27., 12.5)) for a in attackers],
                    right: [Order(a, "assault", point=lane.point(10., 12.5)) for a in pikes]})
    else:
        # Five ticks of optional prepaid production. The same warm-up runs in the idle control.
        w.spawn(right, "town_center", lane.point(32, 10))
        w.spawn(right, "house", lane.point(32, 16))
        w.spawn(right, "market", lane.point(14, 11))
        barracks = w.spawn(right, "barracks", lane.point(18.5, 15.5))
        w.spawn(right, "lumber_camp", lane.point(10, 17))
        for _ in range(5):
            if case.production:
                install(w, {right: [Order(barracks, "train", item="militia")]})
            w.step()
        worker = mobile(right, "villager", 13.2, 17.4)
        builder = mobile(right, "villager", 15., 17.4)
        wood = w.resource("wood", lane.point(13.2, 17.4), 400)
        ram = mobile(left, "ram", 14.5, 15.5)
        for y in (14., 15.2):
            mobile(left, "knight", 12.5, y)
        orders = [Order(worker, "gather", wood), Order(builder, "build", point=lane.point(15, 19), item="house")]
        if case.defender:
            defender = mobile(right, "knight", 15.3, 14.5)
            orders.append(Order(defender, "attack", ram))
        install(w, {right: orders})
        visible = {category(c) for c in w.observe(left).visible}
        if not {"site", "barracks", "market", "villager"} <= visible:
            raise ValueError("sight does not cover all initial target categories")
    audit(w)
    return w


def _drive(w, case, arm):
    """Dispatch delayed decisions. Reject stale targets rather than reveal their location."""
    attacker, _ = case.slots
    start = w.tick
    bus = CommandControl(w)
    history = deque(maxlen=1 + case.lag_ticks)
    for unit in w.observe(attacker).own:
        bus.grant(attacker, arm, [unit.id], kind="squad", ttl=case.duration*HZ + 1)
    siege = Siege(case.lane, arm, w.rules.types, PLAN["siege"]["stuck_s"])
    recall = start + PLAN["micro"]["recall_s"] * HZ
    contact = blocked = filtered = issued = 0
    returned_at = None
    for offset in range(case.duration * HZ):
        current = w.observe(attacker)
        history.append(current)
        if offset % PLAN["review_ticks"] == 0 and offset >= case.lag_ticks:
            past = history[0]
            intent = (micro(past, case.lane, arm, recall) if case.kind == "micro" else siege(past))
            own = {u.id: u for u in current.own}
            seen = {c.id for c in current.visible}
            for order in intent:
                actor = own.get(order.actor)
                if not actor:
                    filtered += 1
                    continue
                if order.verb == "attack" and order.target not in seen:
                    filtered += 1
                    order = Order(actor.id, "guard")
                if order != actor.order:
                    bus.send(bus.owner(attacker, actor.id), offset+1, [order], observed_tick=current.tick)
        for receipt in bus.step():
            if receipt.status in ("rejected", "unknown", "cancelled"):
                raise ValueError(f"invalid dispatch {receipt}")
            if receipt.status == "accepted":
                issued += 1
        # Judges alone read live positions, path status and fire ranges.
        if case.kind == "micro":
            knights = [u for u in w.units.values() if u.kind == "knight"]
            pikes = [u for u in w.units.values() if u.kind == "pikeman"]
            contact += any(can_fire(p, k, w.spec(p), w.spec(k)) for p in pikes for k in knights)
            if w.tick >= recall and returned_at is None and _home(w, case) == 6:
                returned_at = (w.tick-recall) / HZ
        else:
            blocked += any(u.blocked > 0 for u in w.units.values() if u.kind == "ram")
    audit(w)
    return dict(commands=issued, filtered=filtered, contact_s=contact/HZ,
                stuck_s=blocked/HZ, full_return_s=returned_at)


def _home(w, case):
    return sum(case.lane.x(u.pos[0]) <= 10.5 for u in w.units.values() if u.owner == case.slots[0])


def _pairs(count):
    return count * (count - 1) // 2


def _micro_score(w, case, events, initial, start):
    bows, bursts = Counter(), Counter()
    pike_damage = late_damage = overkill = misses = shots = 0
    recall = start + PLAN["micro"]["recall_s"] * HZ
    ours = {u.id for u in initial.units.values() if u.owner == case.slots[0]}
    pikes = {u.id for u in initial.units.values() if u.kind == "pikeman"}
    shooters = {u.id for u in initial.units.values() if u.kind == "crossbowman"}
    for e in events:
        if e["event"] == "death":
            pikes.discard(e["actor"])
        if e["event"] == "fire" and e["actor"] in shooters:
            shots += e["shots"]
            if len(pikes) >= 2 and e["target"] in pikes:
                bows[e["tick"]] += 1
                bursts[e["tick"], e["target"]] += 1
        if e["event"] == "miss" and e["actor"] in shooters:
            misses += 1
        if e["event"] != "damage":
            continue
        if e["weapon"] == "pikeman" and initial.units[e["target"]].kind == "knight":
            pike_damage += e["damage"]
        if e["target"] in ours and e["tick"] > recall:
            late_damage += e["damage"]
        if e["weapon"] == "crossbowman":
            overkill += e["overkill"]
    return dict(pike_to_knight_hp=pike_damage, bow_pairs=sum(map(_pairs, bows.values())),
                same_target_pairs=sum(map(_pairs, bursts.values())), bow_overkill=overkill,
                bow_shots=shots, bow_misses=misses,
                bow_inflight=sum(s.source in shooters for s in w.shots),
                returned=_home(w, case), after_recall_hp=late_damage,
                pikes_killed=w.losses[case.slots[1], "pikeman"])


def _siege_score(w, case, events, initial, start):
    _, defender = case.slots
    ram = next(u.id for u in initial.units.values() if u.kind == "ram")
    site = next(u.id for u in initial.units.values() if u.builders_needed)
    structures = {u.id for u in initial.units.values() if initial.spec(u).footprint}
    attacks = [e for e in events if e["event"] == "damage" and e["actor"] == ram and e["damage"] > 0]
    building_hits = [e for e in attacks if e["target"] in structures]
    accepted = [e for e in events if e["event"] == "accepted" and e["actor"] == ram and e["verb"] == "attack"]
    interrupted = sum(w.players[defender].totals.get("interrupted", ()))
    blocked = next((e["tick"] for e in events if e["actor"] == ram and e["event"] == "blocked"), None)
    previous = [e for e in accepted if blocked is not None and e["tick"] < blocked]
    change = [e for e in accepted if previous and e["tick"] >= blocked
              and e["target"] != previous[-1]["target"]]

    def first(rows):
        return (rows[0]["tick"]-start)/HZ if rows else None

    def label(rows):
        if not rows:
            return ""
        target = rows[0]["target"]
        return "site" if target == site else initial.units[target].kind

    return dict(first_order=label(accepted), first_damage=label(attacks), first_hit_s=first(attacks),
                first_structure_s=first(building_hits), hit_structure=int(bool(building_hits)),
                retask_s=first(change), retarget=label(change),
                ram_survived=int(ram in w.units), ram_hp=w.units[ram].hp if ram in w.units else 0,
                market_down=w.losses[defender, "market"], barracks_down=w.losses[defender, "barracks"],
                site_finished=int(any(e["event"] == "constructed" and e["actor"] == site for e in events)),
                site_down=int(site not in w.units), militia_trained=w.produced[defender, "militia"],
                wood_delivered=w.players[defender].totals.get("delivered", (0, 0))[1],
                interrupted_cost=interrupted)


def branch(snapshot, case, arm):
    if arm not in PLAN[case.kind]["arms"]:
        raise ValueError("unregistered arm")
    w = snapshot.fork()
    start, index = w.tick, len(w.events)
    metrics = _drive(w, case, arm)
    events = w.events[index:]
    if case.kind == "micro":
        del metrics["stuck_s"]
        metrics.update(_micro_score(w, case, events, snapshot, start))
    else:
        del metrics["contact_s"], metrics["full_return_s"]
        metrics.update(_siege_score(w, case, events, snapshot, start))
    attacker, defender = case.slots
    loss = sum(sum(snapshot.spec(u).cost) * (1 - (w.units[u.id].hp / u.hp if u.id in w.units else 0))
               for u in snapshot.units.values() if u.owner == attacker)
    return dict(arm=arm, own_loss=round(loss, 3), villager_kills=w.losses[defender, "villager"], **metrics)


def run(kind, split, rules):
    for case in trials(kind, split):
        snapshot = setup(case, rules)
        before = snapshot.checksum()
        for arm in PLAN[kind]["arms"]:
            yield dict(**asdict(case), snapshot=before, **branch(snapshot, case, arm))
        if snapshot.checksum() != before:
            raise ValueError("initial snapshot changed")


def contrast(rows, reference, candidate, metrics, **filters):
    """Paired, equal-weight contrasts, including counterexamples and missing measurements."""
    match = defaultdict(dict)
    for row in rows:
        if all(row[k] == v for k, v in filters.items()) and row["arm"] in (reference, candidate):
            key = tuple(row[k] for k in Trial.__dataclass_fields__)
            if row["arm"] in match[key]:
                raise ValueError("duplicate branch")
            match[key][row["arm"]] = row
    if not match or any(set(pair) != {reference, candidate}
                        or pair[reference]["snapshot"] != pair[candidate]["snapshot"] for pair in match.values()):
        raise ValueError("missing branch or mismatched initial state")
    result = {}
    for metric in metrics:
        values = [(pair[reference][metric], pair[candidate][metric]) for pair in match.values()]
        valid = [(x, y) for x, y in values if x is not None and y is not None]
        delta = [y-x for x, y in valid]
        result[metric] = dict(n=len(valid),
                              reference=round(mean(x for x, _ in valid), 4) if valid else None,
                              candidate=round(mean(y for _, y in valid), 4) if valid else None,
                              delta=round(mean(delta), 4) if valid else None,
                              increases=sum(d > 0 for d in delta), decreases=sum(d < 0 for d in delta))
    return dict(reference=reference, candidate=candidate, filters=filters, pairs=len(match), metrics=result)


def summarize(kind, rows):
    by_arm = {}
    for arm in PLAN[kind]["arms"]:
        subset = [r for r in rows if r["arm"] == arm]
        if not subset:
            raise ValueError("empty arm")
        if kind == "micro":
            den = sum(r["bow_pairs"] for r in subset)
            num = sum(r["same_target_pairs"] for r in subset)
            by_arm[arm] = dict(n=len(subset), focus_pairs=num, pairs=den,
                               focus_fraction=round(num/den, 4) if den else None,
                               fully_returned=sum(r["returned"] == 6 for r in subset))
        else:
            hits = [r["first_structure_s"] for r in subset if r["first_structure_s"] is not None]
            by_arm[arm] = dict(n=len(subset), effective=len(hits), first_s=round(mean(hits), 4) if hits else None)
    if kind == "micro":
        measures = ("pike_to_knight_hp", "contact_s", "own_loss", "villager_kills")
        comparisons = [contrast(rows, "assault", "avoid", measures, screen=screen, lag_ticks=lag)
                       for screen, lag in product(PLAN[kind]["screen"], PLAN[kind]["lag_ticks"])]
        comparisons.extend(contrast(rows, "assault", "avoid", measures, gap=gap) for gap in PLAN[kind]["gap"])
        comparisons += [
            contrast(rows, "avoid", "focus", ("pikes_killed", "bow_misses", "own_loss", "villager_kills")),
            contrast(rows, "focus", "withdraw", ("returned", "after_recall_hp", "own_loss", "villager_kills"))]
    else:
        comparisons = []
        for value in (False, True):
            comparisons += [
                contrast(rows, "alone", "barracks", ("ram_survived", "barracks_down"), defender=value),
                contrast(rows, "barracks", "reroute", ("hit_structure", "stuck_s"), blocked=value),
                contrast(rows, "market", "barracks", ("militia_trained", "interrupted_cost"),
                         blocked=False, production=value)]
        comparisons += [
            contrast(rows, "barracks", "site", ("site_finished", "barracks_down", "militia_trained")),
            contrast(rows, "barracks", "villager", ("villager_kills", "barracks_down", "wood_delivered")),
            contrast(rows, "barracks", "raid", ("villager_kills", "wood_delivered", "site_finished")),
            contrast(rows, "barracks", "coordinated", ("hit_structure", "wood_delivered", "militia_trained"))]
    return dict(branches=len(rows), arms=by_arm, comparisons=comparisons)


def csv_data(rows):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def fingerprint(path):
    return sha256(path.read_text(encoding="utf8").encode()).hexdigest()


def artifacts(split, rules):
    files = {}
    source = {name: fingerprint(ROOT/name) for name in (
        "experiments/land/protocol-v1.json", "tools/sim_land.py", "tools/sim_land_control.py",
        "tools/command_control.py", "sim/world.py", "sim/model.py", "sim/combat.py",
        "sim/economy.py", "sim/map.py", "sim/rules.py")}
    report = dict(version=PLAN["version"], split=split, seeds=PLAN[split], source=source,
                  rules=rules.label, rule_fingerprint=rules.fingerprint,
                  evidence="uncalibrated headless simulation only")
    for kind in ("micro", "siege"):
        rows = list(run(kind, split, rules))
        data = csv_data(rows)
        files[kind + ".csv"] = data
        report[kind] = dict(sha256=sha256(data.encode()).hexdigest(), **summarize(kind, rows))
    if any(fingerprint(ROOT/name) != digest for name, digest in source.items()):
        raise ValueError("source changed during evaluation")
    files["report.json"] = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    return files


def save(folder, files, check):
    for name, data in files.items():
        path = folder/name
        if check or path.exists():
            if path.read_text(encoding="utf8") != data:
                raise ValueError(f"changed evidence: {name}")
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            if not (folder/name).exists():
                with (folder/name).open("x", encoding="utf8", newline="\n") as handle:
                    handle.write(data)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--split", choices=("pilot", "panel"), default="pilot")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    rules = Rules.load(args.rules)
    files = artifacts(args.split, rules)
    save(args.output, files, args.check)
    print(args.split, rules.fingerprint, {k: value.count("\n")-1 for k, value in files.items() if k.endswith(".csv")})


if __name__ == "__main__":
    main()
