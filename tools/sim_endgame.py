"""Offline skirmish diagnostics. Controller inputs remain seat-local throughout play."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import asdict, replace
import gzip
from hashlib import sha256
import json
from pathlib import Path

from sim import Rules
from sim.match import openings, setup
from sim.rules import digest
from sim.run import run
from tools.sim_matches import compare, fixtures, summarize


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/endgame/protocol-v1.json"


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def write(path, data):
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      indent=None if path.suffix == ".gz" else 2) + "\n"
    blob = text.encode()
    with path.open("xb") as stream:
        stream.write(gzip.compress(blob, compresslevel=4, mtime=0) if path.suffix == ".gz" else blob)


def source_hashes():
    return {p.name: sha256(p.read_text(encoding="utf8").encode()).hexdigest()
            for p in sorted((ROOT / "sim").iterdir()) if p.suffix in (".py", ".json") and p.is_file()}


def settings(plan, arm):
    checks = source_hashes()
    policy = checks.pop("settlement.py")
    if checks != plan["simulation_files"] or policy not in plan["policies"].values():
        raise ValueError("checkout does not match frozen endgame sources")
    if arm == "reserve" and policy != plan["policies"][arm]:
        raise ValueError("reserve branch needs the experimental controller")
    book = openings()
    book["economy"].update(plan["interventions"][arm])
    return book, policy


def observer(controller, series, book):
    """Log only fields derived from the View passed to the ordinary policy."""
    specs = controller.rules.types
    producers = {u.producer for u in specs.values() if u.producer}
    sites = {u.producer for u in specs.values() if u.group == "siege" and u.medium == "land"}
    price = min((specs[name].cost[1] for name in sites if name), default=None)

    def observe(v):
        actions = controller(v)
        enemy = [u for u in v.visible if u.owner not in v.allies]
        memory = [u for u in v.memory if u.owner not in v.allies]
        series.append(dict(
            tick=v.tick,
            in_sight=len(enemy),
            known_producer=any(u.kind in producers for u in enemy + memory),
            known_land_producer=any(u.kind in producers and specs[u.kind].medium == "land"
                                    for u in enemy + memory),
            workers=sum(u.kind == book["worker"] for u in v.own),
            inside=sum(u.kind == book["worker"] and u.inside != 0 for u in v.own),
            land_army=sum(bool(specs[u.kind].attack and specs[u.kind].speed and not u.inside
                               and not specs[u.kind].gathers and specs[u.kind].medium == "land")
                          for u in v.own),
            fielded_siege=sum(specs[u.kind].group == "siege" and specs[u.kind].medium == "land"
                              for u in v.own),
            has_factory=any(u.kind in sites and u.finished for u in v.own),
            factory_wood=price is not None and v.stock[1] >= price,
            known_wood=sum(n[3] for n in v.resources if n[1] == "wood" and n[4] == "land"),
            stock=v.stock,
        ))
        return actions

    return observe


def trial(cfg, seed, mirror, rules, book, seconds):
    world, bots = setup(cfg, seed=seed, rules=rules, book=book, reverse=mirror, trace=True)
    series = {slot: deque(maxlen=int(seconds / cfg.interval) + 1) for slot in bots}
    callbacks = {k: observer(bot, series[k], book) for k, bot in bots.items()}
    report = run(world, callbacks, interval=cfg.interval)
    for k, bot in bots.items():
        report["players"][str(k)]["strategy"] = bot.name
    report.update(mode="match", config=asdict(cfg), openings=digest(book), reverse=mirror,
                  trace=world.events)
    start = report["tick"] - seconds * cfg.hz
    return dict(report=report, width=world.grid.width,
                views={str(k): [d for d in rows if d["tick"] >= start] for k, rows in series.items()})


def tasks(plan):
    cases = {tag: cfg for tag, _, cfg in fixtures()}
    for case in plan["cases"]:
        for mirror in ([False, True] if case["mirror"] else [False]):
            name = case["key"] + ("-mirrored" if mirror else "")
            yield name, cases[case["fixture"]], case["seed"], mirror


def collect(folder, plan, arm, profile, rules_path=None, verify=False):
    rules = Rules.load(rules_path)
    if rules.fingerprint != plan["profiles"][profile]:
        raise ValueError("wrong rules profile")
    book, policy = settings(plan, arm)
    if not verify:
        folder.mkdir(exist_ok=False, parents=True)
    for name, cfg, seed, mirror in tasks(plan):
        data = trial(cfg, seed, mirror, rules, book, plan["tail_s"])
        data.update(protocol=digest(plan), source_policy=policy, arm=arm, profile=profile)
        row = summarize(data["report"])
        path = folder / f"{name}.json.gz"
        if verify:
            if digest(data) != digest(read(path)):
                raise ValueError(f"replay mismatch: {name}")
        else:
            write(path, data)
        print(arm, profile, name, row["status"], row["winners"], row["end_s"], flush=True)


def view_summary(rows, report, seconds):
    if rows is None:
        return None
    hz = report["config"]["hz"]
    ticks = [row["tick"] for row in rows]
    if any(t < report["tick"] - seconds * hz or t >= report["tick"] for t in ticks):
        raise ValueError("samples must be taken before decisions within the tail window")
    if any(b - a != report["config"]["interval"] * hz for a, b in zip(ticks, ticks[1:])):
        raise ValueError("samples must follow the decision cadence")
    return dict(
        decisions=len(rows),
        saw_enemy=sum(r["in_sight"] > 0 for r in rows),
        knew_producer=sum(r["known_producer"] for r in rows),
        knew_land_producer=sum(r["known_land_producer"] for r in rows),
        army_without_contact=sum(bool(r["land_army"] and not r["in_sight"]) for r in rows),
        factory_wood=sum(r["factory_wood"] for r in rows),
        had_factory=sum(r["has_factory"] for r in rows),
        had_land_siege=sum(r["fielded_siege"] > 0 for r in rows),
        last_known_wood=rows[-1]["known_wood"] if rows else None,
        peak_sheltered_workers=max((r["inside"] for r in rows), default=None),
    )


def target_changes(events):
    """Consecutive accepted attack intents. Exclude changes after the old target died."""
    current, dead = {}, set()
    orders = repeated = changed = 0
    for e in events:
        actor = e["actor"]
        if e["event"] == "death":
            dead.add(actor)
        elif e["event"] == "fire":
            current.pop(actor, None)
        elif e["event"] == "accepted":
            previous = current.pop(actor, None)
            if e["verb"] != "attack":
                continue
            orders += 1
            if previous is not None and previous not in dead:
                if previous == e["target"]:
                    repeated += 1
                else:
                    changed += 1
            current[actor] = e["target"]
    return dict(attack_orders=orders, same_before_fire=repeated, changed_before_fire=changed)


def diagnose(d, rules, *, views=None, seconds=600):
    """Referee-only analysis of a completed report. Nothing here can reach a Governor."""
    if d["fingerprint"] != rules.fingerprint:
        raise ValueError("mismatched rules")
    row = summarize(d)
    if row["status"] not in ("win", "draw", "timeout"):
        raise ValueError("expected a completed game")
    events = d["trace"]
    if not events or events[-1]["event"] != "ended" or events[-1]["tick"] != d["tick"]:
        raise ValueError("incomplete ending")
    if (events[-1]["status"], events[-1]["winners"]) != (d["status"], d["winners"]):
        raise ValueError("ending contradicts report")
    hz = d["config"]["hz"]
    start = d["tick"] - seconds * hz
    tail = [e for e in events if e["tick"] >= start]
    contacts = [e["tick"] for e in events if e["event"] == "damage" and e["damage"] > 0]
    specs = rules.types
    book = openings()
    producer = {u.producer for u in specs.values() if u.producer}
    siege = {name for name, u in specs.items() if u.group == "siege" and u.medium == "land"}
    factory = {specs[name].producer for name in siege}
    roster = {e["actor"]: e for e in events if e["event"] == "spawn"}
    finished = {uid for uid, e in roster.items() if not e["foundation"]}
    finished.update(e["actor"] for e in events if e["event"] == "constructed")
    finished.difference_update(e["actor"] for e in events if e["event"] == "death")
    seats = {}
    if views is not None and set(views) != set(d["players"]):
        raise ValueError("missing seat observations")
    for key, p in d["players"].items():
        seat = int(key)
        own = [e for e in tail if roster.get(e["actor"], {}).get("owner") == seat]
        active = sum(n for name, n in p["alive"].items() if not specs[name].footprint)
        production = Counter(roster[uid]["kind_name"] for uid in finished
                             if roster[uid]["owner"] == seat and roster[uid]["kind_name"] in producer)
        sites = sum(production.values())
        workers = p["alive"].get(book["worker"], 0)
        impacts = Counter()
        siege_impacts = Counter()
        blocked = Counter()
        paid = Counter()
        for e in own:
            if e["event"] == "damage":
                # Producing structures and workers keep their class through age upgrades.
                target = roster[e["target"]]["kind_name"]
                impacts[target] += e["damage"]
                if e["weapon"] in siege:
                    siege_impacts[target] += e["damage"]
            if e["event"] == "blocked":
                blocked[roster[e["actor"]]["kind_name"]] += 1
            if e["event"] == "delivery":
                paid[e["resource"]] += e["amount"]
        seats[key] = dict(
            mobile=active, workers=workers, producers=sites,
            producer_types=dict(production),
            sole_producer_hp=(p["remaining_hp"][next(iter(production))]
                              if not active and sites == 1
                              and p["alive"][next(iter(production))] == 1 else None),
            last_worker_only=workers == active == 1 and not sites,
            stock=p["stock"],
            completed_workshops=sum(p["built"].get(name, 0) for name in factory),
            trained_land_siege=sum(p["produced"].get(name, 0) for name in siege),
            tail=dict(
                delivered=dict(paid), trained=sum(e["event"] == "trained" for e in own),
                damage=round(sum(impacts.values()), 3),
                producer_damage=round(sum(impacts[k] for k in sorted(producer)), 3),
                farm_damage=round(impacts[book["field"]], 3),
                base_damage=round(impacts[book["base"]], 3),
                siege_damage=round(sum(siege_impacts.values()), 3),
                siege_to_producer=round(sum(siege_impacts[k] for k in sorted(producer)), 3),
                blocked=sum(blocked.values()),
                blocked_water=sum(n for k, n in blocked.items() if specs[k].medium == "water"),
                blocked_fire_ship=blocked["fire_ship"],
                view=view_summary(views[key] if views is not None else None, d, seconds),
            ),
        )
    return dict(
        run_sha256=row["run_sha256"], seed=d["seed"], status=d["status"], winners=d["winners"],
        end_s=d["time"], last_damage_gap_s=(d["tick"] - contacts[-1]) / hz if contacts else None,
        orders_in_tail=target_changes(tail), players=seats,
    )


def archive(inputs, profile, rules):
    """Check all 04 reports against the public manifest before summarizing normal games."""
    root = inputs / f"matches-{profile}-04"
    manifest = read(ROOT / f"experiments/matches/{profile}-04.json")
    if read(root / "summary.json") != manifest:
        raise ValueError("04 manifest differs from the published manifest")
    out = {}
    for name, expected in manifest["games"].items():
        d = read(root / f"{name}.json")
        if summarize(d) != expected:
            raise ValueError(f"04 raw report does not match: {name}")
        if not d["reverse"]:
            out[name] = diagnose(d, rules)
    return dict(manifest_sha256=digest(manifest), verified=len(manifest["games"]), games=out)


def validate(data, plan, arm, profile, cfg, seed, mirror):
    d = data["report"]
    book = openings()
    book["economy"].update(plan["interventions"][arm])
    if (
        data["source_policy"] != plan["policies"][arm] or data["arm"] != arm
        or data["profile"] != profile or data["protocol"] != digest(plan)
        or d["fingerprint"] != plan["profiles"][profile] or d["openings"] != digest(book)
        or digest(d["config"]) != digest(asdict(cfg)) or d["seed"] != seed
        or d["reverse"] is not mirror or d["mode"] != "match"
    ):
        raise ValueError("wrong intervention, source, rules or case")
    if set(data["views"]) != set(d["players"]):
        raise ValueError("missing observations")
    defeated = {str(e["owner"]): e["tick"] for e in d["trace"] if e["event"] == "defeated"}
    first = d["tick"] - cfg.hz * plan["tail_s"]
    for k, rows in data["views"].items():
        live = range(0, defeated.get(k, d["tick"]), int(cfg.hz * cfg.interval))
        if [r["tick"] for r in rows] != [t for t in live if t >= first]:
            raise ValueError("incomplete observations")


def panel(folder, plan, arm, profile, rules):
    games, mirrors = {}, {}
    for name, cfg, seed, mirror in tasks(plan):
        data = read(folder / f"{name}.json.gz")
        validate(data, plan, arm, profile, cfg, seed, mirror)
        d, views = data["report"], data["views"]
        row = diagnose(d, rules, views=views, seconds=plan["tail_s"])
        if mirror:
            tag = name.removesuffix("-mirrored")
            if initial["width"] != data["width"]:
                raise ValueError("different mirror widths")
            result = compare(initial["report"], d, data["width"])
            mirrors[tag] = dict(
                run_sha256=row["run_sha256"], sample_sha256=digest(views),
                same_samples=initial["views"] == views,
                same_outcome=result["same_outcome"], same_end_time=result["same_end_time"],
                same_players=result["same_players"], same_events=result["same_events"],
                first_diff=result["first_event_diff"][0] if result["first_event_diff"] else None,
            )
        else:
            initial = data
            games[name] = dict(row, sample_sha256=digest(views))
    return dict(games=games, mirrors=mirrors)


def counts(games):
    players = [p for g in games.values() for p in g["players"].values()]
    return dict(
        games=len(games), timeouts=sum(g["status"] == "timeout" for g in games.values()),
        last_worker_only=sum(p["last_worker_only"] for p in players),
        completed_workshops=sum(p["completed_workshops"] for p in players),
        trained_land_siege=sum(p["trained_land_siege"] for p in players),
        damaged_producers=sum(p["tail"]["producer_damage"] > 0 for p in players),
        seats=len(players),
    )


def audit(inputs, folder, castle):
    plan = read(PROTOCOL)
    profiles = {"reference": Rules.load(), "castle": Rules.load(castle)}
    if {k: v.fingerprint for k, v in profiles.items()} != plan["profiles"]:
        raise ValueError("wrong rules profile")
    code = source_hashes()
    if code["openings.json"] != plan["simulation_files"]["openings.json"]:
        raise ValueError("restore the frozen openings before recomputing the audit")
    rows = {}
    for key, rules in profiles.items():
        archived = archive(inputs, key, rules)
        archived["counts"] = counts(archived["games"])
        arms = {}
        for arm in plan["interventions"]:
            result = panel(folder / f"{arm}-{key}", plan, arm, key, rules)
            result["counts"] = counts(result["games"])
            arms[arm] = result
        rows[key] = dict(archive04=archived, **arms)
    return dict(schema="endgame.audit.v1", protocol_sha256=digest(plan),
                native_trials=0, calibrated=False, training=False, profiles=rows)


def extend(d, plan, name, extra_s, rules_path=None):
    """Post-hoc horizon check. The original experiment and its score stay unchanged."""
    arm, profile = d["arm"], d["profile"]
    choices = {tag: values for tag, *values in tasks(plan)}
    if name not in choices or type(extra_s) is not int or extra_s <= 0:
        raise ValueError("expected a frozen case and positive extension seconds")
    cfg, seed, mirror = choices[name]
    validate(d, plan, arm, profile, cfg, seed, mirror)
    short = d["report"]
    if short["status"] != "timeout":
        raise ValueError("extension needs a truncated report")
    book, source = settings(plan, arm)
    rules = Rules.load(rules_path)
    if source != d["source_policy"] or rules.fingerprint != short["fingerprint"]:
        raise ValueError("wrong frozen source or rules")
    longer = replace(cfg, limit_s=cfg.limit_s + extra_s)
    world, bots = setup(longer, seed=seed, rules=rules, book=book, reverse=mirror, trace=True)
    pre = run(world, bots, interval=cfg.interval, until=cfg.limit_s)
    for k, bot in bots.items():
        pre["players"][str(k)]["strategy"] = bot.name
    check = dict(
        same_tick=pre["tick"] == short["tick"],
        still_playing=pre["status"] == "running",
        same_players=digest(pre["players"]) == digest(short["players"]),
        same_events=short["trace"][-1]["event"] == "ended"
                    and digest(world.events) == digest(short["trace"][:-1]),
    )
    if not all(check.values()):
        raise ValueError(f"diverged before cutoff: {check}")
    count = len(world.events)
    result = run(world, bots, interval=cfg.interval)
    result["trace"] = world.events
    result.update(config=asdict(longer), openings=digest(book), reverse=mirror, mode="match")
    for k, bot in bots.items():
        result["players"][str(k)]["strategy"] = bot.name
    summary = dict(
        schema="endgame.extension.v1", post_hoc=True, calibrated=False, native_trials=0,
        protocol_sha256=digest(plan), case=name, arm=arm, profile=profile,
        original_status=short["status"], original_sha256=digest(short), cutoff_s=short["time"],
        extension_limit_s=extra_s, compared_events=count, prefix=check,
        extended_status=result["status"], extended_end_s=result["time"],
        extra_elapsed_s=result["time"] - short["time"], extended_winners=result["winners"],
        extended_sha256=digest(result),
    )
    return summary, result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    run_cmd = modes.add_parser("collect", help="run one frozen arm in its own source checkout")
    run_cmd.add_argument("folder", type=Path)
    run_cmd.add_argument("--arm", required=True, choices=("base", "reserve"))
    run_cmd.add_argument("--profile", required=True, choices=("reference", "castle"))
    run_cmd.add_argument("--rules", type=Path)
    check = modes.add_parser("audit", help="verify historical and paired panels and report diagnostics")
    check.add_argument("folder", type=Path, help="parent of base-reference, reserve-reference, etc.")
    check.add_argument("--inputs", type=Path, default=ROOT / "build/study-inputs")
    check.add_argument("--castle", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    follow = modes.add_parser("extend", help="post-hoc replay with an identical pre-cutoff prefix")
    follow.add_argument("input", type=Path)
    follow.add_argument("--case", required=True)
    follow.add_argument("--seconds", type=int, required=True)
    follow.add_argument("--rules", type=Path)
    follow.add_argument("--raw", type=Path, required=True, help="private extended report")
    follow.add_argument("--out", type=Path, required=True)
    for p in (run_cmd, check, follow):
        p.add_argument("--verify", action="store_true")
    args = cli.parse_args(argv)
    if args.mode == "collect":
        plan = read(PROTOCOL)
        if source_hashes()["settlement.py"] != plan["policies"][args.arm]:
            cli.error("use the frozen source tree for the requested arm")
        collect(args.folder, plan, args.arm, args.profile, args.rules, args.verify)
    elif args.mode == "extend":
        result, raw = extend(read(args.input), read(PROTOCOL), args.case, args.seconds, args.rules)
        if args.verify:
            if read(args.out) != result or digest(read(args.raw)) != digest(raw):
                raise ValueError("different extended game")
        else:
            if args.raw.exists() or args.out.exists() or args.raw.resolve() == args.out.resolve():
                raise FileExistsError("choose two distinct unused output paths")
            write(args.raw, raw)
            write(args.out, result)
        print(result)
    else:
        result = audit(args.inputs, args.folder, args.castle)
        if args.verify:
            if read(args.out) != result:
                raise ValueError("different endgame diagnostics")
        else:
            write(args.out, result)
        for profile, rows in result["profiles"].items():
            for name, row in rows.items():
                print(profile, name, row["counts"])


if __name__ == "__main__":
    main()
