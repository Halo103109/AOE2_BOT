"""Offline pursuit audit. Run the same driver beside each trusted simulator checkout."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from math import ceil, dist
from pathlib import Path

import sim
from sim import Grid, Order, Rules, Slot, World, arena
from sim.combat import separation

RATES = (2, 4, 8, 16)
WINDUPS = (0, 0.4, 1.15)
MOTION = ("still", "away", "diagonal", "equal", "faster")
PAIRS = {"land": ("knight", "skirmisher"), "water": ("galley", "transport")}
FILES = (
    "__init__.py",
    "scenario.py",
    "model.py",
    "rules.py",
    "map.py",
    "combat.py",
    "economy.py",
    "world.py",
    "run.py",
    "arena.py",
    "reference.json",
)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return sha256(encoded(value).encode()).hexdigest()


def sources():
    tree = Path(sim.__file__).parent
    files = {"sim/" + name: tree / name for name in FILES}
    files["tools/sim_pursuit.py"] = Path(__file__)
    return {
        key: sha256(file.read_text(encoding="utf8").encode()).hexdigest() for key, file in files.items()
    }


@dataclass(frozen=True)
class Trial:
    domain: str
    motion: str
    hz: int
    windup: float | None

    def __post_init__(self):
        if type(self.hz) is not int or self.hz not in RATES:
            raise ValueError("unknown simulation rate")
        if self.domain == "arena":
            if self.motion not in ("charge", "focus") or self.windup is not None:
                raise ValueError("arena uses the reference timings")
        elif (
            self.domain not in PAIRS
            or self.motion not in MOTION
            or type(self.windup) not in (float, int)
            or self.windup not in WINDUPS
        ):
            raise ValueError("unknown lane condition")


def trials():
    for tactic, hz in product(("charge", "focus"), RATES):
        yield Trial("arena", tactic, hz, None)
    for args in product(PAIRS, MOTION, RATES, WINDUPS):
        yield Trial(*args)


def setup(trial, reverse):
    if trial.domain == "arena":
        game = arena.Arena(
            arena.Army("knight", trial.motion),
            arena.Army("skirmisher", "focus"),
            distance=4.125,
            jitter=0.125,
            limit_s=16,
            hz=trial.hz,
            interval=2,
        )
        return arena.setup(game, seed=835001, reverse=reverse, trace=True)

    # No edge before timeout, no jitter, no shared seeds with the lure pilot.
    first, second = PAIRS[trial.domain]
    data = Rules.load().export()
    hunter, bait = data["types"][first], data["types"][second]
    hunter["windup"] = trial.windup
    if trial.motion in ("equal", "faster"):
        bait["speed"] = hunter["speed"] * (1 if trial.motion == "equal" else 1.2)
    rules = Rules.from_dict(data)
    sea = trial.domain == "water"
    grid = Grid.plain(152, 120, water_y=0 if sea else None)
    sign = -1 if reverse else 1
    slots = [Slot(1, facing=sign), Slot(2, facing=-sign)]
    w = World(
        grid,
        slots,
        rules=rules,
        seed=836002 if sea else 836001,
        hz=trial.hz,
        limit_s=32 if sea else 12,
        trace=True,
    )
    x, y = (grid.width - 24.5 if reverse else 24.5), 35.5
    offset = hunter["radius"] + bait["radius"] + hunter["reach"] + 0.75
    actor = w.spawn(1, first, (x, y))
    tx = x + sign * offset
    target = w.spawn(2, second, (tx, y))
    handle = w.observe(1).visible[0].id
    orders = {1: [Order(actor, "attack", handle)]}
    if trial.motion != "still":
        dx, dy = (65, 65) if trial.motion == "diagonal" else (95, 0)
        orders[2] = [Order(target, "move", point=(tx + sign * dx, y + dy))]
    if any(reason for _, _, reason in w.issue(orders)):
        raise ValueError("lane initialization rejected")
    return w, {}


def replay(trial, reverse=False):
    """Check eligibility before motion. Separate launch from later hits and misses."""
    w, bots = setup(trial, reverse)
    a, b = w.units.values()
    hunter, bait = w.spec(a), w.spec(b)
    trigger = None
    lock = longest = initial = 0
    in_range = first_reach = first_fire = first_hit = None
    result = None
    rows = []
    while not w.outcome:
        if bots and not w.tick % w.ticks(2):
            orders = {k: tuple(bot(w.observe(k))) for k, bot in bots.items()}
            if any(reason for _, _, reason in w.issue(orders)):
                raise ValueError("arena order rejected")
        if not trigger:
            trigger = a.order.verb
        before = separation(a, b, hunter, bait)
        eligible = hunter.minimum <= before <= hunter.reach + 1e-8
        if eligible:
            in_range = in_range or w.tick + 1
            first_reach = first_reach or w.tick + 1
        else:
            in_range = None
        x, y, ready = a.pos, b.pos, a.ready
        events = len(w.events)
        w.step()
        moved, retreated = dist(a.pos, x), dist(b.pos, y)
        if moved > hunter.speed / w.hz + 1e-7 or retreated > bait.speed / w.hz + 1e-7:
            raise ValueError("movement exceeded speed limit")
        fired = False
        for e in w.events[events:]:
            if e["actor"] != a.id:
                continue
            if e["event"] == "fire":
                if (
                    not eligible
                    or w.tick < ready
                    or w.tick < in_range + w.ticks(hunter.windup)
                    or moved > 1e-7
                ):
                    raise ValueError("invalid launch, movement, windup or cooldown")
                first_fire = first_fire or w.tick
                fired = True
                in_range = None
            if e["event"] in ("damage", "miss"):
                result = result or e["event"]
                if e["event"] == "damage":
                    first_hit = first_hit or w.tick

        after = separation(a, b, hunter, bait)
        # A plateau alone is legitimate for equal speeds. Count only cases
        # with a strictly faster pursuer and actual retreat at top speed.
        stuck = (
            bait.speed < hunter.speed
            and abs(retreated - bait.speed / w.hz) <= 1e-7
            and abs(after - hunter.reach - retreated) <= 1e-7
        )
        lock = lock + 1 if stuck else 0
        longest = max(longest, lock)
        if w.tick == 1:
            initial = round(before, 7)

        def position(u):
            return [round(w.grid.width - u.x if reverse else u.x, 7), round(u.y, 7)]

        rows.append(
            [
                w.tick,
                position(a),
                position(b),
                round(before, 7),
                round(after, 7),
                a.hp,
                b.hp,
                int(fired),
                a.ready,
                a.windup,
                a.order.verb,
                b.order.verb,
            ]
        )
        if not bots and result:
            break

    return (
        dict(
            **asdict(trial),
            seed=w.seed,
            rules=w.rules.fingerprint,
            command=trigger,
            initial_gap=initial,
            speed=hunter.speed,
            target_speed=bait.speed if trial.motion != "still" else 0,
            reach=hunter.reach,
            aim_s=hunter.windup,
            ticks=w.tick,
            first_eligible=first_reach,
            first_fire=first_fire,
            first_hit=first_hit,
            first_impact=result,
            plateau=longest,
            hp=[a.hp, b.hp],
            status=w.result()["status"],
            trace=digest(rows),
        ),
        rows,
    )


def paired(trial):
    left, a = replay(trial)
    right, b = replay(trial, True)
    if left != right or a != b:
        first = next((x[0] for x, y in zip(a, b) if x != y), None)
        raise ValueError(f"mirror mismatch in {trial} at tick {first}")
    return left, a


def straight_fire_tick(row):
    """Continuous closing time rounded to a whole step, then acquisition and windup."""
    if row["motion"] not in ("still", "away", "equal", "faster"):
        raise ValueError("only unobstructed straight lanes have this analytical control")
    speed = row["speed"] - row["target_speed"]
    if speed <= 0:
        return None
    entry = ceil((row["initial_gap"] - row["reach"]) * row["hz"] / speed - 1e-8)
    return entry + 1 + ceil(row["aim_s"] * row["hz"] - 1e-10)


def summarize(rows, code):
    expected = list(trials())
    if [{k: r[k] for k in asdict(t)} for t, r in zip(expected, rows, strict=True)] != [
        asdict(t) for t in expected
    ]:
        raise ValueError("missing, duplicate or reordered conditions")
    lanes = {}
    for domain, motion in product(PAIRS, MOTION):
        group = [r for r in rows if r["domain"] == domain and r["motion"] == motion]
        lanes[f"{domain}/{motion}"] = dict(
            launches=sum(r["first_fire"] is not None for r in group),
            analytical_matches=None
            if motion == "diagonal"
            else sum(r["first_fire"] == straight_fire_tick(r) for r in group),
            hits=sum(r["first_hit"] is not None for r in group),
            misses=sum(r["first_impact"] == "miss" for r in group),
            first_fire_ticks=[r["first_fire"] for r in group],
            plateau_max=max(r["plateau"] for r in group),
        )
    keys = ("hz", "command", "first_eligible", "first_fire", "first_hit", "plateau", "hp", "ticks")
    incidents = [{k: row[k] for k in keys} for row in rows if row["domain"] == "arena"]
    return dict(
        schema="sim.pursuit.v1",
        source="sim",
        calibrated=False,
        native_trials=0,
        plan=digest([asdict(t) for t in expected]),
        normalized_sources=code,
        paired_rows=digest(rows),
        pairs=len(rows),
        runs=2 * len(rows),
        mirror_mismatches=0,
        lane_rates=list(RATES),
        lane_windups=list(WINDUPS),
        lanes=lanes,
        arena=incidents,
    )


def audit(directory, *, verify=False):
    code = sources()
    rows, witness = [], None
    for trial in trials():
        row, trace = paired(trial)
        rows.append(row)
        if trial == Trial("arena", "charge", 4, None):
            witness = dict(
                columns=[
                    "tick",
                    "pursuer_xy",
                    "target_xy",
                    "before",
                    "after",
                    "pursuer_hp",
                    "target_hp",
                    "fired",
                    "ready",
                    "windup",
                    "pursuer_order",
                    "target_order",
                ],
                trace=trace,
            )
    if code != sources():
        raise ValueError("source changed while running the pursuit suite")
    report = summarize(rows, code)
    if not verify:
        directory.mkdir(parents=True, exist_ok=False)
    for name, data in (("cases", rows), ("witness", witness), ("summary", report)):
        path = directory / (name + ".json")
        rendered = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
        if verify:
            if path.read_text(encoding="utf8") != rendered:
                raise ValueError(f"replay mismatch in {name}")
        else:
            with path.open("x", encoding="utf8", newline="\n") as output:
                output.write(rendered)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="new local output folder")
    p.add_argument("--verify", action="store_true", help="replay a previous directory without writing")
    args = p.parse_args(argv)
    try:
        report = audit(args.directory, verify=args.verify)
    except (KeyError, OSError, ValueError) as exc:
        p.error(str(exc))
    print(encoded({k: report[k] for k in ("pairs", "runs", "mirror_mismatches", "paired_rows")}))


if __name__ == "__main__":
    main()
