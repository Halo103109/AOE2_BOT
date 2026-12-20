"""Read-only 964f290 projectile diagnostics. No fitting, core edits or game access."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import hypot
from pathlib import Path

from tools.sim_landing_report import csv_text, digest, kernel_digest, pinned, save, verify_trace

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT/"experiments/aim/protocol-v1.json").read_text(encoding="utf8"))
DIRECTIONS = {"away": (1, 0), "across": (0, 1), "toward": (-1, 0), "still": (0, 0)}


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def distance(a, b):
    return hypot(a[0]-b[0], a[1]-b[1])


def identity(layout):
    return (int(layout["seed"]), layout["direction"], layout["wave"], str(layout["support"]))


def trace_digest(record):
    return sha256(encoded({k: record[k] for k in ("start", "events", "final")})).hexdigest()


def original_traces(path, report_path):
    verify_trace(path, report_path.read_text(encoding="utf8"))
    result = {}
    with gzip.open(path, "rt", encoding="utf8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["layout"]["stage"] == "landing" and record["row"]["arm"] == "block":
                key = identity(record["layout"])
                if key in result:
                    raise ValueError("duplicate archive record")
                result[key] = trace_digest(record)
    return result


def replay(snapshot, case):
    """Join actual fire events to impacts by due tick and pair, without changing the loop."""
    from sim.combat import damage
    from tools.sim_landing import _orders, controllers, issue, PLAN as LANDING

    w = snapshot.fork()
    start = w.tick
    attacker, defender = case.slots
    attack, defend = controllers(w, case, "block")
    targets = {u.id for u in w.units.values() if u.kind == "transport"}
    due, rows = defaultdict(list), []
    checks = Counter()
    for index in range(LANDING["landing"]["seconds"] * w.hz):
        if index % LANDING["review_ticks"] == 0:
            issue(w, {attacker: _orders(attack, w.observe(attacker)),
                      defender: _orders(defend, w.observe(defender))})
        # Keep references through impact in case combat removes the victim this tick.
        hulls = {k: w.units[k] for k in targets if k in w.units}
        before = {k: u.pos for k, u in w.units.items() if k in hulls or u.kind == "fire_ship"}
        old = len(w.events)
        w.step()
        events = w.events[old:]
        for e in events:
            if e["event"] != "fire" or e["target"] not in targets:
                continue
            source, target = e["actor"], e["target"]
            weapon, victim = w.rules.types["fire_ship"], w.rules.types["transport"]
            if (snapshot.units[source].kind != "fire_ship" or weapon.accuracy != 1
                    or e["shots"] != 1 or target not in hulls):
                raise ValueError("audit is restricted to single, certain fire-ship launches")
            origin, aim = before[source], before[target]
            gap = max(0., distance(origin, aim)-(weapon.radius+victim.radius))
            delay = max(1, w.ticks(gap/weapon.projectile)) if weapon.projectile else 0
            if e["impact"] != e["tick"] + delay:
                raise ValueError("flight does not agree with launch geometry")
            row = dict(seed=case.seed, direction=case.direction, wave=case.wave, support=case.support,
                       shooter=source, target=target, launch_tick=e["tick"]-start, gap=round(gap, 7),
                       delay=delay, full_damage=damage(weapon, victim))
            due[e["impact"]].append((row, aim))
        # Multiple shots from the same actor can share a due tick. Check the event
        # multiset rather than assigning an arbitrary ordering to simultaneous hits.
        observed = Counter((e["actor"], e["target"], e["event"]) for e in events
                           if e["event"] in ("damage", "miss") and e["target"] in targets)
        expected = Counter()
        for row, aim in due.pop(w.tick, ()):
            target = row["target"]
            unit = hulls.get(target)
            radius = w.rules.types["transport"].radius + .2 if row["delay"] else None
            prior = distance(aim, before[target]) if unit else None
            moved = distance(aim, unit.pos) if unit else None
            if not unit or unit.inside:
                cause = "gone"
            elif radius is None:
                cause = "instant"
            elif moved > radius:
                cause = "displaced"
            else:
                cause = "inside"
            hit = cause in ("instant", "inside")
            expected[row["shooter"], target, "damage" if hit else "miss"] += 1
            rows.append(dict(row, radius=radius, outcome=cause,
                             shift=None if moved is None else round(moved, 7),
                             previous_shift=None if prior is None else round(prior, 7),
                             prior_inside=int(bool(unit and (radius is None or prior <= radius)))))
        if expected != observed:
            raise ValueError("unexplained impact")
        checks["hits"] += sum(e["event"] == "damage" and e["target"] in targets
                              and e["damage"] > 0 for e in events)
        checks["hp"] += sum(e["damage"] for e in events if e["event"] == "damage" and e["target"] in targets)
    if due:
        raise ValueError("censored in-flight projectile")
    return rows, checks, trace_digest(dict(start=start, events=w.events, final=w.checksum()))


def replay_all(rules, profile, raw=None):
    from tools.sim_landing import fleet_setup, layouts
    base = ROOT / "experiments/landing" / (profile+"-v1")
    old = json.loads((base/"report.json").read_text(encoding="utf8"))
    csv_path = base/"landing.csv"
    if (old["rule_fingerprint"] != rules.fingerprint or old["kernel_sha256"] != PLAN["kernel_sha256"]
            or digest(csv_path) != old["landing"]["sha256"]
            or any(digest(ROOT/k) != v for k, v in old["source"].items())):
        raise ValueError("original profile, source or landing panel mismatch")
    historical = [row for row in csv.DictReader(csv_path.read_text(encoding="utf8").splitlines())
                  if row["arm"] == "block"]
    by_layout = {identity(row): row for row in historical}
    groups, all_rows, replays = defaultdict(Counter), [], {}
    for case in layouts("landing", "panel"):
        snapshot = fleet_setup(case, rules)
        key = identity(asdict(case))
        saved = by_layout[key]
        if snapshot.checksum() != saved["snapshot"]:
            raise ValueError("changed starting state")
        rows, values, replays[key] = replay(snapshot, case)
        if len(rows) != int(saved["ship_shots"]) or values["hits"] != int(saved["ship_hits"]):
            raise ValueError("failed to reproduce launch or damage count")
        stats = groups[case.wave]
        stats.update(values)
        stats["branches"] += 1
        stats["fired"] += len(rows)
        stats.update(r["outcome"] for r in rows)
        stats["shifted_on_last_step"] += sum(r["outcome"] == "displaced" and r["prior_inside"] for r in rows)
        all_rows.extend(rows)
    if len(historical) != len(replays) or (raw and original_traces(raw, base/"report.json") != replays):
        raise ValueError("archived branch inputs or events differ")
    signature = sha256(encoded(sorted(replays.items()))).hexdigest()
    return all_rows, dict(groups={k: dict(v) for k, v in groups.items()}, replay_digest=signature)


@lru_cache(maxsize=256)
def variant(rules, weapon, speed, mode):
    """In-memory experimental inputs. Hold accuracy at one for single-projectile tests."""
    from sim import Rules
    types = dict(rules.types)
    spec = replace(types[weapon], accuracy=1.)
    if mode == "instant":
        spec = replace(spec, projectile=0.)
    elif mode == "flight":
        spec = replace(spec, projectile=3.)
    elif mode == "flat":
        spec = replace(spec, attacks=(), bonus=())
    elif mode == "reload_025":
        spec = replace(spec, reload=.25)
    elif mode == "reload_050":
        spec = replace(spec, reload=.5)
    elif mode != "base":
        raise ValueError("unknown ablation")
    types[weapon] = spec
    if speed:
        types["transport"] = replace(types["transport"], speed=speed)
    return Rules("aim diagnostic", types.values(), rules.techs.values(), rules.rates, rules.supplies)


def range_world(rules, weapon, target, hz, band):
    from sim import Order, World, Slot
    from sim.map import Grid
    w = World(Grid.plain(60, 52, water_y=0), [Slot(2), Slot(7)], seed=PLAN["seed"], rules=rules, hz=hz)
    a, b = rules.types[weapon], rules.types[target]
    gap = (a.minimum + .5) if band == "near" else (a.reach - .25)
    origin = (21.5, 24.5)
    aim = origin[0]+a.radius+b.radius+gap, origin[1]
    shooter = w.spawn(2, weapon, origin)
    victim = w.spawn(7, target, aim)
    contact, = w.observe(2).visible
    if a.windup or a.accuracy != 1 or a.shots != 1:
        raise ValueError("expected one deterministic shot without windup")
    if w.issue({2: [Order(shooter, "attack", contact.id)]})[0][2]:
        raise ValueError("invalid initial target")
    return w, shooter, victim, gap


def probe(rules, weapon, hz, band, speed, direction, wait, *, target="transport", mode="base"):
    from sim import Order
    from sim.combat import damage

    if (not speed) != (direction == "still") or (target != "transport" and speed):
        raise ValueError("use a stationary target or moving transport")
    if wait < 0 or not float(wait*hz).is_integer():
        raise ValueError("wait must align to the clock")
    profile = variant(rules, weapon, speed, mode)
    w, shooter, victim, gap = range_world(profile, weapon, target, hz, band)
    attacker, defender = profile.types[weapon], profile.types[target]
    delay = max(1, w.ticks(gap/attacker.projectile)) if attacker.projectile else 0
    radius = defender.radius + .2 if delay else None
    aim = w.units[victim].pos
    dx, dy = DIRECTIONS[direction]
    for step in range(delay+1):
        orders = {}
        if step == 1:
            orders[2] = [Order(shooter, "idle")]  # never generate a second shot
        if speed and step == int(wait*hz):
            orders[7] = [Order(victim, "move", point=(aim[0]+dx*14, aim[1]+dy*14))]
        before = w.units[victim].pos
        if orders and any(reason for _, _, reason in w.issue(orders)):
            raise ValueError("invalid intervention")
        w.step()
    fire, = (e for e in w.events if e["event"] == "fire")
    result, = (e for e in w.events if e["event"] in ("damage", "miss"))
    shift, prior = distance(aim, w.units[victim].pos), distance(aim, before)
    hit = result["event"] == "damage"
    amount = result.get("damage", 0)
    if (fire["tick"] != 1 or fire["impact"] != delay+1 or result["tick"] != delay+1
            or hit != (radius is None or shift <= radius)
            or (hit and amount != damage(attacker, defender))):
        raise ValueError("shot timing or damage mismatch")
    linear = speed * max(0, delay+1-round(wait*hz))/hz
    formula = ("paired" if attacker.attacks and defender.armors else
               "group" if attacker.bonus else "base")
    return dict(weapon=weapon, target=target, mode=mode, formula=formula, hz=hz, band=band, gap=gap, speed=speed,
                direction=direction, wait_s=wait, delay=delay, shift=round(shift, 8), radius=radius,
                contact_effect=int(abs(linear-shift) > 1e-7),
                boundary=int(radius is not None and abs(shift-radius) < 1e-7),
                prior_inside=int(radius is None or prior <= radius), hit=int(hit), hp=amount)


def motion_grid(rules):
    for weapon, hz, band in product(PLAN["weapon"], PLAN["hz"], PLAN["range"]):
        yield probe(rules, weapon, hz, band, 0, "still", 0)
        for speed, direction, wait in product(PLAN["speed"], PLAN["direction"], PLAN["wait_s"]):
            yield probe(rules, weapon, hz, band, speed, direction, wait)


def class_grid(rules):
    for weapon, target, mode in product(PLAN["weapon"], PLAN["ships"], ("base", "flat")):
        yield probe(rules, weapon, 4, "near", 0, "still", 0, target=target, mode=mode)


def clock_grid(rules):
    """Hold the target still for a fixed duration. Alter one timing input at a time."""
    for mode, hz in product(("base", "instant", "flight", "reload_025", "reload_050"), PLAN["hz"]):
        variant_rules = variant(rules, "fire_ship", 0, mode)
        w, _, _, _ = range_world(variant_rules, "fire_ship", "transport", hz, "far")
        w.advance(until=PLAN["clock_seconds"])
        yield dict(mode=mode, hz=hz, reload_ticks=w.ticks(variant_rules.types["fire_ship"].reload),
                   launches=w.counts["fire"], impacts=w.counts["damage"],
                   missed=w.counts["miss"], inflight=len(w.shots),
                   hp=sum(e["damage"] for e in w.events if e["event"] == "damage"))


def projectile_grid(rules):
    for mode, hz, band, wait in product(("instant", "flight"), PLAN["hz"], PLAN["range"], (0, .25)):
        yield probe(rules, "fire_ship", hz, band, 1.45, "across", wait, mode=mode)


def breakdown(rows):
    """Descriptive only. Pauses, seeds, mirrors, and shots are not independent samples."""
    selected = [r for r in rows if r["wave"] == "delayed"]
    by_actor, delays = defaultdict(list), defaultdict(list)
    for row in selected:
        key = row["seed"], row["direction"], row["support"], row["shooter"]
        by_actor[key].append(row["launch_tick"])
        delays[row["delay"]].append(row)
    intervals = Counter()
    for launches in by_actor.values():
        ticks = sorted(launches)
        intervals.update(b-a for a, b in zip(ticks, ticks[1:]))
    bins = {}
    for delay, sample in delays.items():
        bins[delay] = dict(shots=len(sample), prior_inside=sum(r["prior_inside"] for r in sample),
                           min_shift=min(r["shift"] for r in sample),
                           max_shift=max(r["shift"] for r in sample))
    return dict(firing_units=len(by_actor), gaps_ticks=dict(intervals), flight_ticks=bins)


def measure(rules, profile, raw=None):
    import sim
    if kernel_digest(Path(sim.__file__).parent) != PLAN["kernel_sha256"]:
        raise ValueError("use the pinned kernel")
    replayed, replay_stats = replay_all(rules, profile, raw)
    tables = dict(replay=replayed, motion=list(motion_grid(rules)), classes=list(class_grid(rules)),
                  timing=list(clock_grid(rules)), projectiles=list(projectile_grid(rules)))
    source = ("experiments/aim/protocol-v1.json", "tools/sim_aim.py",
              "experiments/landing/"+profile+"-v1/report.json")
    old = json.loads((ROOT/source[-1]).read_text(encoding="utf8"))
    summary = dict(version=PLAN["version"], profile=profile, rule_fingerprint=rules.fingerprint,
                   kernel=PLAN["kernel_commit"], kernel_sha256=PLAN["kernel_sha256"],
                   source={p: digest(ROOT/p) for p in source},
                   initial_referee_jsonl=old["referee_jsonl"], replay=replay_stats,
                   straight=breakdown(replayed), tables={},
                   evidence="diagnostic only, no game calibration or policy labels")
    files = {}
    for name, rows in tables.items():
        text = csv_text(rows)
        files[name+".csv"] = text
        summary["tables"][name] = dict(rows=len(rows), sha256=sha256(text.encode()).hexdigest())
    files["report.json"] = json.dumps(summary, sort_keys=True, indent=2) + "\n"
    return files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", choices=PLAN["replay"]["profiles"])
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--events", type=Path, help="original local .jsonl.gz for event-by-event verification")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if bool(args.rules) != (args.profile == "imperial"):
        cli.error("supply --rules only for the imperial profile")
    pinned()
    from sim import Rules
    files = measure(Rules.load(args.rules), args.profile, args.events)
    save(args.output, files, args.check)
    print(args.profile, json.loads(files["report.json"])["replay"]["groups"]["delayed"])
    if args.events:
        print("All original block events and final world checksums agree.")


if __name__ == "__main__":
    main()
