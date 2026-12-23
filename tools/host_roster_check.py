"""Two-AI opening diagnostics of the optional public roster. Never award a win."""
from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_battle_profile as battle
from tools import host_development_check as dev
from tools.host_posture_audit import SCRIPTS, MAP

startup = dev.multi.startup
SCHEMA = "ab.host.roster.v1"
RECEIPT = startup.RECEIPT.with_name("host-roster.json")
FACTS = ("private:unknown:19", "private:unknown:21", "private:unknown:50")
CASES = dev.CASES
SECONDS = 12
LIMIT = 1201


def scenario(key, home, releases, game, *, announced=True, routes=False):
    """Freeze all shared settings once. Both programs still make every decision."""
    case = CASES[key]
    catalog, book = battle.profile(home, reference=True)
    book["systems"]["construction"]["independent_rally"] = True
    book["systems"]["shelter"] = dev.multi.economy.shelter(home, catalog)
    book["systems"]["posture"] = {"defensive_radius": 4}
    book["systems"]["incoming"] = {"threats": "damage", "reactions": True}
    book["script_groups"] = book["rotate_orders"] = True
    prepared, control = dev.progress.split_herd(catalog, book, case, LIMIT)
    if control["base_map_sha256"] != MAP:
        raise ValueError("map changed")
    if announced:
        prepared["public_roster"] = True
    if routes:
        prepared["public_routes"] = True
    common = {k: v for k, v in prepared.items() if k != "public_roster"}
    layout = startup.digest([catalog.rules.fingerprint, catalog.digest, common, control])

    def factory():
        host = dev.multi.for_layout(case, catalog, prepared, releases=releases, game=game,
                                    limit_s=LIMIT, seed=11)
        info = host.report()["inputs"]
        if info["humans"] or info["idle"] or set(info["scripts"]) != {"1", "2"}:
            raise ValueError("spectator must not get a player slot")
        for i, name in enumerate(case.scripts, 1):
            identity = info["scripts"][str(i)]
            flags = set(identity["defines"])
            if (identity["script"] != SCRIPTS[name] or identity["player"] != i
                    or not {"up-2-player-game", "up-computer-enemy"} <= flags
                    or flags & {"up-human-in-game", "up-human-enemy", "up-human-ally"}):
                raise ValueError("script or player roles changed")
            view = host.observe(i)
            if (view.hz != 2 or view.tick != 0 or bool(getattr(view, "public_roster", ())) != announced
                    or announced and view.public_roster != ((1, "britons", 1, 0), (2, "britons", 1, 0))):
                raise ValueError("unexpected opening clock or announcements")
        return host

    return factory, layout


def seat(host, index, data):
    trace = host.approximation_counts(index)
    ordered = sorted(trace, key=lambda key: (-trace[key]["scans"], -trace[key]["calls"], key))
    first = {k: trace.get(k, {}).get("calls", 0) for k in FACTS}
    # Only publish host-defined reason categories and numeric operands.
    # Keep dynamic line names out of the shared repository.
    top = [["unavailable:line" if name.startswith("unavailable:line:") else name,
            tr["scans"], tr["calls"], tr["first_tick"], tr["first_rule"]]
           for name in ordered[:6] for tr in (trace[name],)]
    return dict(scans=data["scans"], helpers=data["manager_passes"], steps=data["steps"],
                calls=sum(x["calls"] for x in trace.values()), reasons=len(trace), unavailable_facts=first,
                digest=startup.digest(trace), top=top, orders=data["accepted"],
                rejected=data["rejected"], completed=data["completed"], xs_calls=data["xs_calls"])


def run(key, home, releases, game, announced):
    create, layout = scenario(key, home, releases, game, announced=announced)
    host = create()
    host.run(2*SECONDS)
    result = host.report()
    return dict(input=result["input_digest"], session=result["session_digest"], layout=layout,
                tick=host.turn.tick, status=host.turn.status, announced=announced,
                seats={sample: seat(host, i, result["scripts"][str(i)])
                       for i, sample in enumerate(CASES[key].scripts, 1)})


def check(data):
    if (data["schema"] != SCHEMA or data["training_eligible"] is not False
            or data["calibrated"] is not False or data["scripts"] != SCRIPTS
            or data["seconds"] != SECONDS or set(data["cases"]) != set(CASES)):
        raise ValueError("unexpected scope")
    for key, pair in data["cases"].items():
        if (set(pair) != {"off", "on"} or pair["off"]["layout"] != pair["on"]["layout"]
                or pair["off"]["input"] == pair["on"]["input"]):
            raise ValueError("missing control or unpaired layout")
        for mode, branch in pair.items():
            if (branch["announced"] is not (mode == "on") or branch["tick"] != 2*SECONDS
                    or branch["status"] != "running" or set(branch["seats"]) != set(CASES[key].scripts)):
                raise ValueError("incorrect diagnostic window")
            for row in branch["seats"].values():
                if (row["scans"] != SECONDS or row["helpers"] != SECONDS or row["steps"] <= 0
                        or set(row["unavailable_facts"]) != set(FACTS) or row["calls"] < sum(row["unavailable_facts"].values())
                        or any(not 0 < n <= min(m, SECONDS) or not 0 <= t < 2*SECONDS or t % 2
                               for _, n, m, t, _ in row["top"])):
                    raise ValueError("invalid diagnostic count")
                if mode == "on" and any(row["unavailable_facts"].values()):
                    raise ValueError("missing announced facts")
        if not any(sum(row["unavailable_facts"].values()) for row in pair["off"]["seats"].values()):
            raise ValueError("test did not exercise the missing facts")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path, default=Path("build/releases"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    startup.use_sim(args.sim)
    cases = {key: {name: run(key, args.profiles, args.releases, args.game, name == "on")
                   for name in ("off", "on")} for key in CASES}
    data = dict(schema=SCHEMA, cases=cases, scripts=SCRIPTS, seconds=SECONDS, calibrated=False,
                training_eligible=False)
    check(data)
    if args.check:
        if data != json.loads(RECEIPT.read_bytes()):
            raise ValueError("roster responses changed")
        print("Verified", startup.digest(data))
    else:
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
