"""Check priority writes and resulting attack orders on controlled public contacts."""
from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_battle_check as ranged
from tools import host_opening_check as startup

RECEIPT = startup.RECEIPT.with_name("host-groups.json")
SAMPLES = {"official": (15, "4d33eb6a03a4a7489edb8da72a89a575762dd596134daf741cb122445a6159a5"),
           "rehoboam180k": (2051, "d4099208e9e5092946b87eae4d2a57b37a6fa6702df52abd8fcf30445635c40e")}


def branch(catalog, book, program, name, mode):
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services
    from sim.economy import audit

    w = ranged.scene(catalog, book, 4)
    actor = w.spawn(1, "archer", (18.5, 15.5))
    first = w.spawn(2, "house", (20, 14))
    kind = "palisade" if name == "official" else "lumber_camp"
    last = w.spawn(2, kind, (22.5, 15.5) if name == "official" else (22, 16))
    rule = SAMPLES[name][0]

    class Control(Services):
        def finish(self, frame):
            self.original = frame.sn[254]
            if mode != "base":
                frame.sn[254] = int(mode == "on")
                frame.sn[16] = frame.sn[36] = 1
            super().finish(frame)

    view = w.observe(1)
    state = w.checksum()
    ai = HostController(program, Seat(1, w.grid.rows, ranged.STARTS), catalog=catalog,
                        book=book, seed=11, allow_approximate=True)
    service = Control(Scan(ai, view), ai)
    frame = ai.machine.scan(0, service, pc=rule, stop=rule+1)
    orders = [o for o in service.bank.sent.values() if o]
    reasons = [reason for _, _, reason in w.issue({1: orders})]
    if any(o.actor != actor for o in orders):
        raise ValueError("unexpected issuing actor")
    initial = [w.units[k].hp for k in (first, last)]
    for _ in range(16):
        w.step()
        if w.counts["impact"]:
            break
    audit(w)
    if not w.counts["impact"]:
        raise ValueError("no impact")
    after = [w.units[k].hp for k in (first, last)]
    return dict(state=state, rule=rule, fired=list(frame.fired), sn=service.original, orders=[o.verb for o in orders],
                targets=[next(c.kind for c in view.visible if c.id == o.target) for o in orders],
                reasons=reasons, role=service.group_orders.get(actor), loss=[a-b for a, b in zip(initial, after, strict=True)],
                tags=sorted(frame.state.approximations))


def collect(home, releases, game):
    from sim.match import Match

    catalog, book = ranged.battle.profile(home, reference=True)
    book["systems"].update(posture={"defensive_radius": 4},
                           incoming={"threats": "damage", "reactions": True})
    book["script_groups"] = True
    cfg = Match(teams=(None, None), civs=("britons", "britons"), cap=100, limit_s=1201)
    samples = {}
    for name, (_, digest) in SAMPLES.items():
        p = startup.expand(name, cfg, civ="britons", game=game, releases=releases, owner=1)
        if p.digest != digest:
            raise ValueError("unexpected script")
        samples[name] = {mode: branch(catalog, book, p, name, mode) for mode in ("base", "off", "on")}
    return dict(schema="ab.host.groups.v1", isolated=True, calibrated=False, training_eligible=False,
                scripts={k: h for k, (_, h) in SAMPLES.items()}, rules=catalog.rules.fingerprint,
                settings=startup.digest(book), samples=samples,
                strict=ranged.strict(home, releases, game, reference=True, managers=True))


def check(data):
    strict = data["strict"]
    if (data["schema"] != "ab.host.groups.v1" or data["isolated"] is not True
            or data["training_eligible"] is not False or data["calibrated"] is not False
            or data["scripts"] != {k: h for k, (_, h) in SAMPLES.items()}
            or set(data["samples"]) != set(SAMPLES) or strict["schema"] != "ab.host.strict-managers.v1"
            or strict["training_eligible"] is not False or strict["rules"] != data["rules"]
            or set(strict["samples"]) != {*SAMPLES, "core060", "net075", "mirror010f"}):
        raise ValueError("unexpected manager diagnostic scope")
    if (strict["calibrated"] is not False or strict["fixture"] != "single-active-seat"
            or strict["seconds"] != 8 or strict["seed"] != 11
            or any(s["ok"] is not False or s["end_tick"] or s["scans"] or s["steps"]
                   or s["accepted"] or s["rejected"] or not s["operation"] or not s["reason"] or s["rule"] < 1
                   for s in strict["samples"].values())):
        raise ValueError("expected the five original first-scan blockers")
    for name, (pc, digest) in SAMPLES.items():
        if strict["samples"][name]["digest"] != digest:
            raise ValueError("strict mode used a different script")
        rows = data["samples"][name]
        if set(rows) != {"base", "on", "off"} or len({v["state"] for v in rows.values()}) != 1:
            raise ValueError("unpaired observations")
        for mode, r in rows.items():
            baseline = mode == "base"
            de = name == "official"
            role = "group" if not baseline else "town" if de else None
            first = mode == "off" or (baseline and not de)
            target = "house" if first else "palisade" if de else "lumber_camp"
            if (r["rule"] != pc or r["fired"] != [pc] or r["role"] != role or r["sn"] != int(de)
                    or r["orders"] != (["attack"] if role else []) or r["reasons"] != ([""] if role else [])
                    or r["tags"] != (["groups:"+role] if role else [])
                    or r["targets"] != ([target] if role else [])
                    or r["loss"] != ([1, 0] if first else [0, 1])):
                raise ValueError("changed targeting behavior for "+name+" "+mode)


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
            raise ValueError("changed group or strict receipt")
        print("Verified", startup.digest(data))
    else:
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
