"""Check an original official initialization rule against paired, in-flight controls."""
from argparse import ArgumentParser
from pathlib import Path
import json

from tools import host_battle_profile as battle
from tools import host_opening_check as startup
from tools import host_posture_check as pose

RECEIPT = startup.RECEIPT.with_name("host-reactions.json")
PROJECTILES = ("archer", "skirmisher", "scorpion", "mangonel")


def origin(catalog, book, hz, kind):
    from sim import Order
    from tools import host_battle_check as ranged

    w = ranged.scene(catalog, book, hz)
    shooter = w.spawn(1, kind, (18.5, 15.5))
    victim = w.spawn(2, "archer", (22.5, 15.5))
    order = Order(shooter, "attack", w.observe(1).visible[0].id)
    if w.issue({1: [order]})[0][2]:
        raise ValueError("no shot")
    for _ in range(5*hz):
        w.step()
        v = w.observe(2)
        if v.warnings:
            if len(v.warnings) != 1 or v.warnings[0] != (w.tick, victim, kind, (18.5, 15.5)):
                raise ValueError("not paired")
            return w, victim
    raise ValueError("missing public cue")


def intervene(branch, uid, catalog, book, program, setting):
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services
    from sim.economy import audit
    from tools.host_battle_check import STARTS

    class Control(Services):
        def finish(self, frame):
            if self.mem.get("difficulty") != {0: 75, 1: 0}:
                raise ValueError("incorrect original configuration")
            if setting is not None:
                self.mem["difficulty"][1] = setting
            super().finish(frame)

    view = branch.observe(2)
    ai = HostController(program, Seat(2, branch.grid.rows, STARTS), catalog=catalog,
                        book=book, seed=11, allow_approximate=True)
    service = Control(Scan(ai, view), ai)
    scan = ai.machine.scan(view.tick*1000//view.hz, service, pc=12, stop=13)
    orders = [o for o in service.bank.sent.values() if o]
    reasons = [reason for _, _, reason in branch.issue({2: orders})]
    before = branch.units[uid].hp
    for _ in range(3*branch.hz):
        branch.step()
        if not branch.observe(2).warnings:
            break
    if branch.observe(2).warnings or any(o.actor != uid for o in orders):
        raise ValueError("unresolved flight or extraneous orders")
    audit(branch)
    return dict(fired=list(scan.fired), settings=[service.mem["difficulty"][i] for i in (0, 1)],
                orders=[o.verb for o in orders], response=service.reaction_orders.get(uid),
                tags=sorted(scan.state.approximations), reasons=reasons,
                loss=before-(branch.units[uid].hp if uid in branch.units else 0),
                elapsed=branch.tick-view.tick)


def collect(home, releases, game):
    from sim.match import Match

    catalog, book = battle.profile(home, reference=True)
    systems = book["systems"]
    systems["shelter"] = battle.work.shelter(home, catalog)
    systems["construction"]["independent_rally"] = True
    systems["posture"] = {"defensive_radius": 4}
    systems["incoming"] = {"threats": "damage", "reactions": True}
    cfg = Match(teams=(None, None), cap=100, limit_s=1201, civs=("britons", "britons"))
    program = startup.expand("official", cfg, civ="britons", game=game, releases=releases, owner=2)
    if program.digest != pose.SCRIPTS["official"]:
        raise ValueError("wrong official initialization rule")
    samples = {}
    for hz in (2, 8):
        for kind in PROJECTILES:
            w, uid = origin(catalog, book, hz, kind)
            checksum = w.checksum()
            samples[f"{hz}/{kind}"] = dict(
                state=checksum, release=w.tick,
                original=intervene(w.fork(), uid, catalog, book, program, None),
                late=intervene(w.fork(), uid, catalog, book, program, 100))
            if w.checksum() != checksum:
                raise ValueError("flight mutated")
    return dict(schema="ab.host.reactions.v1", calibrated=False, training_eligible=False,
                script=program.digest, isolated=True, seat=2, seed=11, rules=catalog.rules.fingerprint,
                index=catalog.digest, settings=startup.digest(systems), samples=samples)


def check(data):
    cases = data["samples"]
    if (data["schema"] != "ab.host.reactions.v1" or data["script"] != pose.SCRIPTS["official"]
            or data["calibrated"] is not False or data["training_eligible"] is not False
            or data["isolated"] is not True or data["seat"] != 2 or data["seed"] != 11
            or set(cases) != {f"{hz}/{kind}" for hz in (2, 8) for kind in PROJECTILES}):
        raise ValueError("unexpected inputs or scope")
    for key, sample in cases.items():
        heavy = key.endswith("/mangonel")
        if not sample["state"] or sample["release"] < 1:
            raise ValueError("not an in-flight fork")
        for name, param in (("original", 0), ("late", 100)):
            r = sample[name]
            move = param == 0 or heavy
            if (r["fired"] != [12] or r["settings"] != [75, param]
                    or r["reasons"] != ([""] if move else [])
                    or r["response"] != ("dodge" if move else None)
                    or r["tags"] != (["reaction:dodge"] if move else [])
                    or r["orders"] != (["move"] if move else []) or r["elapsed"] <= 0):
                raise ValueError("incorrect scan or response for "+key)
        normal, late = sample["original"]["loss"], sample["late"]["loss"]
        if not (normal == late > 0 if heavy else normal == 0 < late):
            raise ValueError("unexpected paired damage for "+key)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--releases", type=Path, default=Path("build/releases"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    startup.use_sim(args.sim)
    data = collect(args.profiles, args.releases, args.game)
    check(data)
    if args.check:
        if data != json.loads(RECEIPT.read_bytes()):
            raise ValueError("changed public reaction probe")
        print("Verified", startup.digest(data))
    else:
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
