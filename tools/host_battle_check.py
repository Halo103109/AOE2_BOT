"""Verify production and actual first volleys in the same headless PER profile."""
from argparse import ArgumentParser
import json
import re
from pathlib import Path

from tools import host_battle_profile as battle
from tools import host_opening_check as startup

RECEIPT = startup.RECEIPT.with_name("host-battle.json")
STARTS = {1: (7, 8), 2: (45, 24)}
CASES = {
    "standing": ("archer", 4, False, False, .85),
    "crossing": ("archer", 4, True, False, .85),
    "leading": ("archer", 4, True, True, .85),
    "skirmisher": ("skirmisher", 4, True, False, .85),
    "near": ("mangonel", 5, False, False, .85),
    "far": ("mangonel", 5, False, False, 2.5),
}


def scene(catalog, book, hz, lead=False):
    from sim import Grid, Slot, World

    slots = [Slot(1, age=3, civ="britons", stock=(1200,)*4, techs=("ballistics",) if lead else ()),
             Slot(2, age=3, civ="britons")]
    w = World(Grid.plain(56, 38), slots, hz=hz, seed=11, rules=catalog.rules, systems=book["systems"])
    for k, xy in STARTS.items():
        w.spawn(k, "town_center", xy)
    return w


def command(w, catalog, book, source):
    from sim.per import Seat
    from sim.per.host_controller import HostController
    from sim.per.host_loader import load
    from sim.per.sources import MappingSource

    script = load(MappingSource({"fixture": source.encode()}), "fixture")
    ai = HostController(script, Seat(1, w.grid.rows, STARTS), catalog=catalog, book=book)
    orders = ai(w.observe(1))
    receipts = w.issue({1: orders})
    if (not orders or ai.blocked or ai.state.approximations
            or len(orders) != len(receipts) or any(reason for _, _, reason in receipts)):
        raise ValueError("strict PER command was not executed")
    return orders, ai


def production(catalog, book):
    from sim.economy import audit

    w = scene(catalog, book, 2)
    for kind, pos in (("workshop", (12, 14)), ("university", (16, 7)), ("range", (18.5, 13.5))):
        w.spawn(1, kind, pos)
    before = w.observe(1)
    orders, _ = command(w, catalog, book, """
        (defrule (can-train 280) => (train 280) (disable-self))
        (defrule (can-research 93) => (research 93) (disable-self))
        (defrule (can-train 4) => (train 4) (disable-self))""")
    charged = w.observe(1)
    w.advance(until=90*w.hz)
    audit(w)
    after = w.observe(1)
    return dict(orders=[o.verb+"/"+o.item for o in orders],
                paid=[a-b for a, b in zip(before.stock, charged.stock, strict=True)],
                unchanged=charged.stock == after.stock,
                trained=sorted(u.kind for u in after.own if u.id not in {v.id for v in before.own}),
                researched=sorted(set(after.techs)-set(before.techs)), finished=w.counts["trained"]
                + w.counts["researched"])


def shot(catalog, book, hz, case):
    from sim import Order
    from sim.economy import audit

    shooter, distance, moving, lead, side = CASES[case]
    w = scene(catalog, book, hz, lead)
    archer = w.spawn(1, shooter, (18.5, 15.5))
    main = w.spawn(2, "knight", (18.5+distance, 15.5))
    near = w.spawn(2, "villager", (18.5+distance, 15.5-side))
    orders, ai = command(w, catalog, book, f"""
        (defrule (true) =>
          (set-strategic-number sn-focus-player-number 2)
          (up-full-reset-search) (up-find-local c: {catalog.ids[shooter]} c: 1)
          (up-set-target-object 1 c: 0)
          (up-get-object-data 58 51) (up-get-object-data 59 52)
          (up-get-object-data 70 53) (up-get-object-data 78 54)
          (up-get-object-data 90 55)
          (up-find-remote c: 38 c: 1)
          (up-target-objects 0 action-default -1 -1) (disable-self))""")
    if len(orders) != 1 or orders[0].actor != archer or orders[0].verb != "attack":
        raise ValueError("PER failed to target")
    if moving and w.issue({2: [Order(main, "move", point=(18.5+distance, 30.5))]})[0][-1]:
        raise ValueError("crossing order failed")
    hp = [w.units[k].hp for k in (main, near)]
    branch = None
    for _ in range(6*hz):
        w.step()
        if branch:
            branch.step()
        if w.counts["impact"]:
            break
        if not branch and w.counts["launch"]:
            branch = w.fork()
    audit(w)
    if branch is None or not w.counts["impact"] or branch.checksum() != w.checksum() or branch.events != w.events:
        raise ValueError("in-flight restart failed or no projectile")
    fire, impact = (next(e for e in w.events if e["actor"] == archer and e["event"] == k)
                    for k in ("fire", "impact"))
    if impact["intended"] != main or impact["tick"] <= fire["tick"]:
        raise ValueError("wrong target or flight interval")
    after = [w.units[k].hp if k in w.units else 0 for k in (main, near)]
    return dict(shooter=shooter, moving=moving, hz=hz, radius100=ai.goals[51], level=ai.goals[52],
                lead=ai.goals[53], frame_delay=ai.goals[54], windup_ms=ai.goals[55],
                release=fire["tick"], impact=impact["tick"], result=impact["result"],
                radius=impact["radius"], hp_loss=[a-b for a, b in zip(hp, after, strict=True)],
                splash=len(impact["splash"]), fork=True)


def collect(home):
    catalog, book = battle.profile(home)
    systems = book["systems"]
    return dict(schema="ab.host.battle.v1", training_eligible=False, calibrated=False, seed=11,
                source="synthetic-per", rules=catalog.rules.fingerprint, index=catalog.digest,
                settings=startup.digest(systems), units=len(catalog.rules.types), techs=len(catalog.rules.techs),
                missiles=len(systems["projectiles"]["weapons"]), areas=len(systems["battlefield"]["weapons"]),
                production=production(catalog, book),
                shots={f"{hz}/{case}": shot(catalog, book, hz, case) for hz in (2, 4) for case in CASES})


def check(row):
    if (row["schema"] != "ab.host.battle.v1" or row["training_eligible"] is not False
            or row["calibrated"] is not False or row["source"] != "synthetic-per" or row["seed"] != 11
            or [row[k] for k in ("units", "techs", "missiles", "areas")] != [143, 113, 64, 8]
            or row["production"] != dict(orders=["train/mangonel", "research/ballistics", "train/archer"],
                                         paid=[0, 485, 355, 0], unchanged=True, trained=["archer", "mangonel"],
                                         researched=["ballistics"], finished=3)):
        raise ValueError("changed battle profile or simultaneous production")
    shots = row["shots"]
    if set(shots) != {f"{hz}/{case}" for hz in (2, 4) for case in CASES}:
        raise ValueError("missing paired shots")
    for key, sample in shots.items():
        hz, case = key.split("/")
        name, _, moves, aim, _ = CASES[case]
        is_rock = name == "mangonel"
        if (sample["hz"] != int(hz) or sample["shooter"] != name or sample["moving"] != moves
                or sample["lead"] != int(aim) or not 0 < sample["release"] < sample["impact"]
                or sample["radius"]*100 != sample["radius100"] or sample["fork"] is not True
                or sample["radius"] != int(is_rock) or sample["level"] != (2 if is_rock else 3)
                or sample["splash"] != int(case == "near") or (sample["hp_loss"][1] > 0) != (case == "near")
                or (sample["hp_loss"][0] > 0) != (sample["result"] == "hit")):
            raise ValueError("wrong projectile response for "+key)
    if (shots["4/crossing"]["result"] != "miss" or shots["4/leading"]["result"] != "hit"
            or shots["4/near"]["hp_loss"][0] != shots["4/far"]["hp_loss"][0]):
        raise ValueError("crossing or area controls changed")


def strict(home, releases, game, seconds=8, *, reference=False, managers=False):
    """Stop before guessing the first unmodeled fact for each fixed package."""
    from sim.match import Match
    from sim.per.host_probe import probe

    catalog, base = battle.profile(home, reference=reference)
    systems = base["systems"]
    systems["construction"]["independent_rally"] = True
    systems["shelter"] = battle.work.shelter(home, catalog)
    systems["posture"] = {"defensive_radius": 4}
    systems["incoming"] = {"threats": "damage"} if reference else {}
    if managers:
        if not reference:
            raise ValueError("manager probe requires reference profile")
        systems["incoming"]["reactions"] = True
        base["script_groups"] = True
    case = battle.progress.CASES["k-official"]
    book, _ = battle.progress.split_herd(catalog, base, case, seconds+1)
    cfg = Match(teams=case.teams, civs=("britons",)*len(case.teams), limit_s=seconds+1, cap=100)
    rows = {}
    for key in ("net075", "core060", "mirror010f", "official", "rehoboam180k"):
        script = startup.expand(key, cfg, releases=releases, game=game, civ="britons", owner=1)
        sample = probe(script, config=cfg, seed=11, seat=1, civ="britons", every=2, catalog=catalog,
                       book=book, seconds=seconds, auto_gather=False, between_scans=False, allow_approximate=False)
        if (sample["training_eligible"] is not False or sample["approximations"]
                or sample["auto_gather"] or sample["allow_approximate"]):
            raise ValueError("unexpected assisted scan")
        row = {k: sample[k] for k in ("ok", "end_tick", "scans", "steps", "digest", "accepted", "rejected")}
        if not sample["ok"]:
            # Keep locations within the package. Never copy script bodies or absolute paths.
            m = re.search(r"#(\d+) ([\w-]+): approximate service required: ([\w:-]+)$", sample["error"])
            if not m:
                raise ValueError(f"unrecognized stop for {key} at tick {sample['end_tick']}")
            row.update(rule=int(m[1]), operation=m[2], reason=m[3])
        rows[key] = row
    schema = "ab.host.strict-reference.v1" if reference else "ab.host.strict-openings.v1"
    if managers:
        schema = "ab.host.strict-managers.v1"
    return dict(schema=schema, calibrated=False, training_eligible=False, seed=11,
                fixture="single-active-seat", seconds=seconds, rules=catalog.rules.fingerprint,
                index=catalog.digest, settings=startup.digest(book), samples=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--strict", action="store_true", help="probe each original script separately")
    parser.add_argument("--reference", action="store_true", help="include extra object fields and damage alerts")
    parser.add_argument("--releases", type=Path)
    parser.add_argument("--game", type=Path)
    args = parser.parse_args()
    startup.use_sim(args.sim)
    if args.reference and not args.strict:
        parser.error("--reference needs --strict")
    if args.strict:
        if not args.releases or not args.game:
            parser.error("strict package checks need --game and --releases")
        path = RECEIPT.with_name("host-strict-ref.json" if args.reference else "host-strict.json")
        result = strict(args.profiles, args.releases, args.game, reference=args.reference)
    else:
        path = RECEIPT
        result = collect(args.profiles)
        check(result)
    if args.check:
        if result != json.loads(path.read_bytes()):
            raise ValueError("battle results changed")
        print("Verified", startup.digest(result))
    else:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
