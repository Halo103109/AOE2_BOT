"""Audit local, fixed headless windows without treating the cutoff as a draw."""
from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_posture_window as windows
from tools.host_opening_check import digest

RECEIPT = windows.dev.progress.RECEIPT.with_name("host-long-windows.json")
SCHEMA = "ab.host.long-windows.v1"
SIMS = {"posture": "81078a43a7256872ecc2c2df863abb83dbd906a1",
        "supply": "81078a43a7256872ecc2c2df863abb83dbd906a1",
        "battle": "226cb39e3f2fafbd0225c293d5d0f35783dba95d"}
PREFIXES = {"posture": "motion28", "supply": "wood35", "battle": "motion33"}
SCRIPTS = {
    "net075": "ba6131cd21fad9ceae1876c48e55e7eec634322ef254321ef952a7a4d275ddd6",
    "core060": "fbb74b24adb9916b0dca303b849da7ed1a39051ea7826de34910b4562bccbaf1",
    "official": "6f6ff5e0cf5ca279d065aa17c517e938d03c46a359e38adefaa82152471c587d",
    "mirror010f": "ff412faaab922dd348c5cc547275a002388992fb896b33e4495e7f9db136b42f",
    "rehoboam180k": "d4099208e9e5092946b87eae4d2a57b37a6fa6702df52abd8fcf30445635c40e"}
BASE = {"food": 7396, "gold": 12170, "stone": 5550, "wood": 16610}
EXTRA = BASE | {"wood": 30016}
GEOMETRY = "ba554034af434a2412334f86be3fba695b70de8a7920dfe1b6077c9614d116bf"
MAP = "3ef810ec1347e160ce0f4543ce8ba86977f6e0a0c7b0df23210102895b2ab30b"
CASES = {f"{mode}/{case}": f"{stem}-{case}.json" for mode, stem in PREFIXES.items()
         for case in (*windows.CASES, "k-official-legacy")
         if (mode, case) not in (("supply", "core-immortal"), ("battle", "k-official-legacy"))}


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer count")
    return value


def check_end(end):
    tick = count(end["tick"])
    status, winners = end["status"], end["winners"]
    if (not 0 < tick <= 8400 or end["index"] != tick or end["time"] != tick/2
            or status not in ("running", "win", "draw")
            or not isinstance(winners, list) or any(type(k) is not int for k in winners)
            or (winners not in ([1], [2]) if status == "win" else bool(winners))
            or status == "running" and tick != 8400):
        raise ValueError("unknown outcome or premature cutoff")
    return "unresolved" if status == "running" else status


def seat(row, expected, tick):
    h, p, end, ledger = row["host"], row["posture"], row["end"], row["ledger"]
    if (row["sample"] != expected or h["script"] != SCRIPTS[expected]
            or h["stock"] != end["stock"] or h["population"] != end["used"]
            or h["scans"] != (tick+1)//2 or h["manager_passes"] != tick//2
            or h["delivered"] != ledger["delivered"] or not h["approximation_tags"]):
        raise ValueError("unmatched program, schedule or ledger")
    commands = {key: sum(map(count, h[key].values())) for key in ("accepted", "rejected")}
    if sum(p["accepted"].values()) > commands["accepted"]:
        raise ValueError("more observed orders than accepted commands")
    events = row["events"]
    if any(not 0 < count(v) <= tick for v in events.values()):
        raise ValueError("event outside the window")
    finished = h["completed"]
    return dict(sample=expected, population=h["population"], age=end["age"],
                age_ticks=[events.get(f"reached_age/{i}") for i in (2, 3, 4)],
                contact_tick=events.get("contact"), first_attack_tick=p["first"].get("attack"),
                workers=end["finished"].get("villager", 0), idle=end["workers"].get("idle", 0),
                wood_gathered=ledger["collected"][1], wood_delivered=ledger["delivered"][1],
                wood_left=end["stock"][1], scans=h["scans"], helpers=h["manager_passes"],
                steps=h["steps"], xs_calls=h["calls"], **commands,
                completed={verb: sum(count(n) for k, n in finished.items() if k.startswith(verb+"/"))
                           for verb in ("trained", "constructed", "researched")},
                resignations=h["accepted"].get("resign", 0),
                first_patrol=p["first"].get("patrol"), patrols=p["accepted"].get("patrol", 0),
                patrol_unit_ticks=sum(v for k, v in p["action_ticks"].items() if k.endswith("/patrol")),
                first_2991=p["first"].get("rule/2991"),
                rule_2991=p["rule_hits"].get("2991", 0) if expected in ("core060", "net075") else None)


def projectiles(battle):
    t = battle["trajectories"]
    g = t["global"]
    u = count(g["unfinished"])
    outcomes = g["outcomes"]
    if (t["enabled"] is not True or t["complete"] is not (u == 0)
            or set(outcomes) != {"miss", "primary_hit", "stray_hit", "indirect_only", "unresolved"}
            or count(outcomes["unresolved"]) != u or count(g["incomplete"]) != u
            or any(count(n) != (u if k in ("incomplete_missiles", "unresolved_missiles") else 0)
                   for k, n in t["issues"].items())
            or sum(map(count, outcomes.values())) != count(g["launched"])):
        raise ValueError("missile totals or terminal accounting disagree")
    return dict(launched=g["launched"], **outcomes)


def extract(key, data):
    raw = dict(data)
    h = raw.pop("sha256")
    mode, case = key.split("/")
    legacy = case.endswith("-legacy")
    name = case.removesuffix("-legacy")
    r = raw["result"]
    ctrl = r["control"]
    if (digest(raw) != h or raw["schema"] != f"ab.host.{mode}-window.v1" or raw["key"] != name
            or raw["posture"] is not (not legacy) or r["manual_empty"] != [] or set(r["seats"]) != {"1", "2"}
            or r["training_eligible"] is not False or r["failure"] is not None or r["hz"] != 2
            or r["seed"] != 11 or r["seconds"] != 4200 or r["end"]["tick"] != r["tick"]
            or r["status"] != r["end"]["status"] or r["finished_window"] is not (r["tick"] == 8400)
            or ctrl["base_map_sha256"] != MAP or ctrl["herd_food"] != [676, 676]
            or ("battle" in r) != (mode == "battle") or ("supply" in ctrl) != (mode == "supply")):
        raise ValueError("changed raw receipt, configuration or clock for "+key)
    budget = BASE["wood"]
    if mode == "supply":
        if (raw["battle"] is not False or raw["wood_factor"] != 2
                or ctrl["supply"] != dict(factor=2, geometry=GEOMETRY, baseline=BASE, stock=EXTRA)):
            raise ValueError("unpaired supply")
        budget = EXTRA["wood"]
    out = dict(raw_sha256=h, input_digest=r["input_digest"], session_digest=r["session_digest"],
               report_sha256=r["report_sha256"], tick=r["tick"], result=check_end(r["end"]),
               winners=r["end"]["winners"], initial_wood=budget,
               seats={str(i): seat(r["seats"][str(i)], sample, r["tick"])
                      for i, sample in enumerate(windows.CASES[name].scripts, 1)})
    if mode == "battle":
        if any(r["battle"]["players"][k]["pop"] != s["population"] for k, s in out["seats"].items()):
            raise ValueError("battle accounting differs")
        out["missiles"] = projectiles(r["battle"])
    return out


def packet(rows):
    return dict(schema=SCHEMA, calibrated=False, training_eligible=False, seed=11, hz=2, seconds=4200,
                simulations=SIMS, scripts=SCRIPTS, map_sha256=MAP, supply_geometry=GEOMETRY,
                windows=rows, windows_sha256=digest(rows))


def check(data):
    rows = data["windows"]
    if set(rows) != set(CASES) or data != packet(rows):
        raise ValueError("expected all ten frozen diagnostic windows")
    for key, row in rows.items():
        mode, case = key.split("/")
        expected = windows.CASES[case.removesuffix("-legacy")].scripts
        tick, seats = row["tick"], row["seats"]
        if (type(tick) is not int or not 0 < tick <= 8400
                or row["result"] not in ("unresolved", "win", "draw")
                or (row["result"] == "unresolved" and tick != 8400)
                or (row["winners"] not in ([1], [2]) if row["result"] == "win" else bool(row["winners"]))
                or set(seats) != {"1", "2"} or tuple(seats[str(i)]["sample"] for i in (1, 2)) != expected
                or ("missiles" in row) != (mode == "battle")
                or row["initial_wood"] != (EXTRA if mode == "supply" else BASE)["wood"]
                or sum(count(s["wood_gathered"]) for s in seats.values()) > row["initial_wood"]):
            raise ValueError("unexpected long-window configuration or result")
        for s in seats.values():
            if (s["scans"] != (tick+1)//2 or s["helpers"] != tick//2 or s["steps"] <= 0
                    or not 0 <= s["idle"] <= s["workers"] <= s["population"] <= 100
                    or not 0 <= s["wood_delivered"] <= s["wood_gathered"]
                    or s["age"] != 1+sum(i is not None for i in s["age_ticks"])
                    or (s["first_patrol"] is None) != (s["patrols"] == 0)
                    or (s["resignations"] and row["result"] == "unresolved")):
                raise ValueError("unexpected population, ledger or timing")
        if "missiles" in row:
            shots = dict(row["missiles"])
            if count(shots.pop("launched")) != sum(map(count, shots.values())):
                raise ValueError("missiles not accounted for")
    if len({x["input_digest"] for x in rows.values()}) != len(rows):
        raise ValueError("reused treatment input")


def collect(root):
    raw = {k: json.loads((root/file).read_bytes()) for k, file in CASES.items()}
    result = packet({key: extract(key, item) for key, item in raw.items()})
    for key, data in raw.items():
        control = raw["posture/"+key.split("/")[1]]["result"]
        actual = data["result"]
        if (any(actual["seats"][k]["initial"] != control["seats"][k]["initial"] for k in ("1", "2"))
                or {k: v for k, v in actual["control"].items() if k != "supply"} != control["control"]):
            raise ValueError("changed starting state or layout")
    check(result)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = collect(args.folder)
    if args.check:
        if data != json.loads(RECEIPT.read_bytes()):
            raise ValueError("long-window receipt changed")
        print("Verified", digest(data))
    else:
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
