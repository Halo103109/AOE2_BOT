"""Pre-registered shot-v2. Offline only. Never issues game commands or training labels."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from math import dist
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/shot-calibration/protocol-v2.json"
STAMP = "04106b571aff3a8a54c8f015ed88810cae606c12f74d57dfafb1518bb259ce9e"
SPLITS = ("pilot", "dev", "holdout")
SOURCES = ("sim", "native")
FAILED = ("unsupported", "rejected", "unobserved", "interrupted", "script_error")
FIXED = ("study", "protocol", "split", "source", "run", "family", "seed", "stage", "condition",
         "direction", "shooter_slot", "transport_slot", "build", "civ", "age", "research",
         "limit_ms", "shooters", "riders", "gate_x", "lane_y", "offset_y", "goal_x",
         "moving", "pause_at_ms", "pause_for_ms")
TIMES = ("ack_ms", "shooter_move_ms", "release_ms", "repeat_ms", "hit_ms", "stop_ms",
         "resume_ms", "unload_ms", "sink_ms")
DETAIL = ("range_mt", "crossing_error_mt", "speed_mt_s") + TIMES + (
    "fire_count", "hp0", "hp_end", "first_loss_hp", "unloaded")
PROOFS = ("runner", "sim_trace", "native_capture", "fixture")
OBS = ("status",) + PROOFS + DETAIL
HEADER = FIXED + OBS


def protocol():
    text = PROTOCOL.read_text(encoding="utf8")
    if sha256(text.encode()).hexdigest() != STAMP:
        raise ValueError("shot-v2 protocol changed; assign a new version")
    spec = json.loads(text)
    if tuple(spec["events"]) != TIMES:
        raise ValueError("unexpected shot event schema")
    return spec


def plan(split="pilot", source="sim", *, synthetic=False):
    if split not in SPLITS or source not in SOURCES:
        raise ValueError("unknown split or source")
    spec, rows = protocol(), []
    label = "fixture-"+source if synthetic else source
    for values in spec["layouts"]:
        cfg = dict(zip(spec["layout_columns"], values, strict=True))
        if cfg["split"] != split:
            continue
        for east in (True, False):
            # Reverse the intervention order and swap both seats on the mirror.
            slots = (1, 2) if east else (2, 1)
            cases = spec["conditions"] if east else reversed(spec["conditions"])
            edge = spec["water_to_x_exclusive"] - .5
            width = spec["size"][0]
            gate = cfg["gate_x"] if east else width-cfg["gate_x"]
            for case, stage, band, moving, pause in cases:
                params = spec["stages"][stage]
                goal = (edge if east else width-edge) if moving else gate
                data = (spec["study"], STAMP, split, label, len(rows)+1, cfg["family"], cfg["seed"],
                        stage, case, "east" if east else "west", *slots, spec["build"], spec["civ"],
                        spec["age"], spec["research"], params["limit_ms"], params["shooters"],
                        params["riders"], gate, cfg["lane_y"], cfg[band], goal, int(moving),
                        spec["pause_at_ms"] if pause else 0, pause)
                rows.append(dict(zip(FIXED, map(str, data), strict=True)) | dict.fromkeys(OBS, ""))
    return rows


def layout(row):
    gate, lane, offset = (float(row[k]) for k in ("gate_x", "lane_y", "offset_y"))
    return dict(gate=(gate, lane), goal=(float(row["goal_x"]), lane),
                shooters=[(gate, lane+sign*offset) for sign in (1, -1)[:int(row["shooters"])]],
                heading=1 if row["direction"] == "east" else -1)


def create(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError("unexpected columns")
        return list(reader)


def number(value, upper, lower=0):
    if not re.fullmatch(r"0|[1-9][0-9]{0,8}", value) or not lower <= int(value) <= upper:
        raise ValueError(f"expected integer in {lower}..{upper}")
    return int(value)


def interval(value, limit):
    """Closed in-window interval. '-' = not seen during complete observation, '?' = unresolved."""
    if value in ("-", "?"):
        return value
    a, sep, b = value.partition("..")
    lo = number(a, limit)
    return lo, number(b, limit, lo) if sep else lo


def known(t):
    return isinstance(t, tuple)


def lag(t, start):
    if t == "-" or start == "-":
        return "-"
    if not (known(t) and known(start)):
        return "?"
    return max(0, t[0]-start[1]), t[1]-start[0]


def measurement(row, resolution_ms=1):
    """Validate observable facts, preserving censoring and timing bounds."""
    upper = int(row["limit_ms"])
    t = {k: interval(row[k], upper) for k in TIMES}
    optional = protocol()["unknown_allowed"]
    if t["ack_ms"] == "-" or any(t[k] == "?" for k in TIMES if k not in optional):
        raise ValueError("unknown required event; use unobserved")
    if any(known(v) and v[1]-v[0]+1 < resolution_ms and v[0] > 0 and v[1] < upper for v in t.values()):
        raise ValueError("time interval exceeds observation precision")
    ordered = (("ack_ms", "shooter_move_ms"), ("ack_ms", "release_ms", "repeat_ms", "sink_ms"),
               ("ack_ms", "release_ms", "hit_ms", "sink_ms"),
               ("stop_ms", "resume_ms", "unload_ms", "sink_ms"))
    for chain in ordered:
        earliest = 0
        for k in chain:
            if known(t[k]):
                earliest = max(earliest, t[k][0])
                if earliest > t[k][1]:
                    raise ValueError("impossible event order at "+k)

    started = number(row["hp0"], 10000, 1)
    end = number(row["hp_end"], started)
    lost = started-end
    if bool(lost) != known(t["hit_ms"]) or (end == 0) != known(t["sink_ms"]):
        raise ValueError("HP contradicts hit or sinking")
    first = row["first_loss_hp"]
    if (first == "-") != (lost == 0):
        raise ValueError("first positive loss inconsistent with total")
    if first not in ("-", "?"):
        number(first, lost, 1)
    fired = None if row["fire_count"] == "?" else number(row["fire_count"], 5000)
    if t["release_ms"] == "-" and (lost or fired != 0 or t["repeat_ms"] != "-"):
        raise ValueError("shot or damage without release")
    if fired == 0 and t["release_ms"] != "-":
        raise ValueError("zero confirmed releases require '-'")
    if row["shooters"] == "1":
        if known(t["repeat_ms"]) and fired is not None and fired < 2:
            raise ValueError("second release without enough shots")
        if t["repeat_ms"] == "-" and fired is not None and fired > 1:
            raise ValueError("missing second release")
    elif t["repeat_ms"] != "-":
        raise ValueError("do not infer one weapon's cycle from two shooters")

    landed = number(row["unloaded"], int(row["riders"]))
    if bool(landed) != known(t["unload_ms"]):
        raise ValueError("missing or impossible disembarkation")
    if row["pause_for_ms"] == "0":
        if t["stop_ms"] != "-" or t["resume_ms"] != "-":
            raise ValueError("unscheduled stop")
    else:
        if not known(t["stop_ms"]):
            raise ValueError("did not observe the intervention")
        if not known(t["resume_ms"]) and (end or landed):
            raise ValueError("missing resumption on a surviving route")

    speed = number(row["speed_mt_s"], 5000)
    if bool(speed) != bool(int(row["moving"])):
        raise ValueError("pre-roll speed contradicts assigned condition")
    gap = number(row["range_mt"], 10000, 1)
    error = number(row["crossing_error_mt"], 10000)
    t["first_loss_lag_ms"] = lag(t["hit_ms"], t["release_ms"])
    t["cycle_ms"] = lag(t["repeat_ms"], t["release_ms"])
    return dict(times=t, speed_mt_s=speed, range_mt=gap, crossing_error_mt=error,
                nominal_range_mt=round(float(row["offset_y"])*1000),
                loss_bp=(lost*10000+started//2)//started, hp0=started, fired=fired,
                first_loss_hp=None if first in ("-", "?") else int(first),
                landed=landed, lost_aboard=int(row["riders"])-landed if not end else 0,
                still_aboard=int(row["riders"])-landed if end else 0)


def _digest(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("missing or empty evidence "+path.name)
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _runner(folder, source, split):
    path = Path(folder)/"runner.json"
    signature = _digest(path)
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    spec = protocol()
    fixed = dict(study=spec["study"], protocol=STAMP, split=split, source=source, build=spec["build"])
    if not isinstance(cfg, dict) or any(cfg.get(k) != v for k, v in fixed.items()):
        raise ValueError("runner disagrees with source, build or registration")
    if source == "native":
        if (cfg.get("origin") != "local-game-observation" or not isinstance(cfg.get("method"), str)
                or not cfg["method"].strip() or type(cfg.get("resolution_ms")) is not int
                or not 1 <= cfg["resolution_ms"] <= 1000):
            raise ValueError("unconfirmed observation method or resolution")
    elif (cfg.get("hz") not in spec["hz"] or cfg.get("profile") not in ("reference", "imperial")
          or cfg.get("rules") != spec["baseline"][cfg["profile"]]
          or cfg.get("baseline") != (cfg.get("core") == spec["baseline"]["kernel_sha256"])
          or cfg.get("calibrated") is not False or cfg.get("civilization_effects") is not False
          or not all(re.fullmatch("[0-9a-f]{64}", str(cfg.get(k))) for k in ("core", "driver"))):
        raise ValueError("missing simulator settings")
    return signature, cfg.get("resolution_ms", 1)


def _proof(source, synthetic):
    return "fixture" if synthetic else {"sim": "sim_trace", "native": "native_capture"}[source]


def _trial(folder, source, run):
    suffix = "capture" if source == "native" else "trace.json"
    path = Path(folder) / f"{int(run):03d}.{suffix}"
    digest = _digest(path)
    if source == "native":
        with path.open("rb") as f:
            if f.read(64).startswith(b'{"origin":"shot-v2-sim"'):
                raise ValueError("a simulation trace cannot be a native capture")
    return digest


def _receipt(rows):
    # Bind a transcription to its captures without depending on CSV line endings.
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return dict(study=rows[0]["study"], source=rows[0]["source"], protocol=STAMP,
                split=rows[0]["split"], sheet_sha256=sha256(payload).hexdigest())


def check(rows, split="pilot", source="sim", *, folder=None, synthetic=False):
    expected = plan(split, source, synthetic=synthetic)
    if len(rows) != len(expected):
        raise ValueError("wrong number of trials")
    if synthetic and folder is not None:
        raise ValueError("fixtures cannot use observation evidence")
    key = _proof(source, synthetic)
    statuses, runners, traces = Counter(), set(), set()
    runner, resolution = None, 1
    for row, ref in zip(rows, expected, strict=True):
        if (set(row) != set(HEADER) or not all(isinstance(v, str) for v in row.values())
                or any(row[k] != ref[k] for k in FIXED)):
            raise ValueError("altered or reordered run "+ref["run"])
        if not any(row[k] for k in OBS):
            continue
        if (any(row[k] for k in PROOFS[1:] if k != key)
                or not all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("runner", key))):
            raise ValueError("wrong or mixed evidence at run "+row["run"])
        if row[key] in traces or row[key] == row["runner"]:
            raise ValueError("duplicate evidence")
        if folder is not None:
            if not runner:
                runner, resolution = _runner(folder, source, split)
            if runner != row["runner"] or _trial(folder, source, row["run"]) != row[key]:
                raise ValueError("evidence changed at run "+row["run"])
        if row["status"] == "ok":
            try:
                measurement(row, resolution)
            except ValueError as exc:
                raise ValueError("run "+row["run"]+" "+str(exc)) from exc
        elif row["status"] not in FAILED or any(row[k] for k in DETAIL):
            raise ValueError("incomplete, unknown, or scored failure at run "+row["run"])
        statuses[row["status"]] += 1
        runners.add(row["runner"])
        traces.add(row[key])
    if len(runners) > 1:
        raise ValueError("mixed runners")
    if runner:
        receipt = Path(folder)/"receipt.json"
        if not receipt.is_file() or json.loads(receipt.read_text(encoding="utf8")) != _receipt(rows):
            raise ValueError("unbound or altered transcription")
    return dict(study=expected[0]["study"], protocol=STAMP, source=expected[0]["source"], split=split,
                rows_ok=statuses["ok"], expected=len(rows), pending=len(rows)-len(traces),
                statuses=dict(statuses), runner=next(iter(runners), None),
                evidence_checked=runner is not None, training_eligible=False)


def bind_native(draft, folder, split="pilot"):
    """Bind measured fields to existing local evidence. Never fills observations."""
    rows = []
    runner, resolution = _runner(folder, "native", split)
    for row in draft:
        if any(row.get(k) for k in PROOFS) or not re.fullmatch("[1-9][0-9]?", row.get("run") or ""):
            raise ValueError("use an unbound native draft")
        if row.get("status"):
            row = dict(row, runner=runner, native_capture=_trial(folder, "native", row["run"]))
        rows.append(row)
    check(rows, split, "native")
    for row in rows:
        if row["status"] == "ok":
            measurement(row, resolution)
    return rows


def _difference(a, b):
    if "?" in (a, b):
        return {"state": "unresolved"}
    if "-" in (a, b):
        return {"state": "absent" if a == b else "event_mismatch"}
    low, high = a[0]-b[1], a[1]-b[0]
    return dict(state="bounded", sim_minus_native_ms=[low, high],
                abs_ms=[max(0, low, -high), max(abs(low), abs(high))])


def _pair(sim, native, limits):
    flags, uncertain = [], []
    timing = {}
    for key, a in sim["times"].items():
        diff = timing[key] = _difference(a, native["times"][key])
        if diff["state"] == "unresolved":
            uncertain.append(key)
        elif diff["state"] == "event_mismatch":
            flags.append(key)
        elif key in limits and "abs_ms" in diff:
            lower, upper = diff["abs_ms"]
            if lower > limits[key]:
                flags.append(key)
            elif upper > limits[key]:
                uncertain.append(key)
    delta = {}
    for k in ("loss_bp", "hp0", "landed", "lost_aboard", "still_aboard", "speed_mt_s", "range_mt",
              "fired", "first_loss_hp"):
        if sim[k] is None or native[k] is None:
            delta[k] = None
            if k == "fired" or sim[k] != native[k] or known(native["times"]["hit_ms"]):
                uncertain.append(k)
            continue
        delta[k] = sim[k]-native[k]
        if abs(delta[k]) > limits.get(k, 0):
            flags.append(k)
    if (max(sim["crossing_error_mt"], native["crossing_error_mt"]) > limits["max_crossing_error_mt"]
            or any(abs(x["range_mt"]-x["nominal_range_mt"]) > limits["range_mt"] for x in (sim, native))):
        flags.append("layout")
    if any(x["fired"] == 0 for x in (sim, native)):
        flags.append("no_fire")
    if any(known(x["times"]["shooter_move_ms"]) for x in (sim, native)):
        flags.append("shooter_moved")
    return dict(sim=sim, native=native, timing=timing, sim_minus_native=delta,
                flags=flags, uncertain=uncertain)


def compare(sim_rows, native_rows, split="pilot", *, sim_folder=None, native_folder=None, synthetic=False):
    sim = check(sim_rows, split, "sim", folder=sim_folder, synthetic=synthetic)
    native = check(native_rows, split, "native", folder=native_folder, synthetic=synthetic)
    a, b = (_proof(s, synthetic) for s in SOURCES)
    if ({r[a] for r in sim_rows if r[a]} & {r[b] for r in native_rows if r[b]}
            or sim["runner"] and sim["runner"] == native["runner"]):
        raise ValueError("cross-source evidence reuse")
    summary = dict(sim=sim, native=native, verdict="incomplete", training_eligible=False)
    if sim["pending"] or native["pending"]:
        return summary
    if any(x["rows_ok"] != x["expected"] for x in (sim, native)):
        return dict(summary, verdict="trial_failure")
    if not synthetic and not (sim["evidence_checked"] and native["evidence_checked"]):
        return dict(summary, verdict="unverified")
    limits, cells = protocol()["thresholds"], {}
    for s, n in zip(sim_rows, native_rows, strict=True):
        name = "/".join(s[k] for k in ("family", "stage", "condition"))
        cell = cells.setdefault(name, {})
        cell[s["direction"]] = _pair(measurement(s), measurement(n), limits)
    contrasts = {}
    for name, cell in cells.items():
        # One mirror failure is a flag for the family even when signed errors cancel.
        cell["flags"] = sorted(set(cell["east"]["flags"]+cell["west"]["flags"]))
        cell["uncertain"] = sorted(set(cell["east"]["uncertain"]+cell["west"]["uncertain"]))
        family = name.split("/")[0]
        if family in contrasts:
            continue
        contrasts[family] = {}
        for stage, changed, base in (("shot", "cross_near", "static_near"),
                                     ("shot", "cross_far", "static_far"),
                                     ("shot", "pause_far", "cross_far"),
                                     ("landing", "rally", "direct")):
            x, y = [cells["/".join((family, stage, arm))] for arm in (changed, base)]
            delta = {}
            for d in ("east", "west"):
                delta[d] = {k: x[d][k]["loss_bp"]-y[d][k]["loss_bp"] for k in SOURCES}
                delta[d]["absolute_error_bp"] = abs(delta[d]["sim"]-delta[d]["native"])
            contrasts[family][changed+"-"+base] = delta
    return dict(summary, verdict="synthetic_only" if synthetic else split+"_diagnostic_only",
                cells=cells, loss_contrasts_bp=contrasts)


def _issue(w, owner, orders):
    denied = [reason for _, _, reason in w.issue({owner: orders}) if reason]
    if denied:
        raise ValueError("invalid simulation setup "+str(denied))


def _prepare(row, rules, hz):
    from sim import Grid, Order, Slot, World
    p, cfg = protocol(), layout(row)
    width, height = p["size"]
    line = "".join("~" if p["water_from_x"] <= x < p["water_to_x_exclusive"] else "."
                   for x in range(width))
    side, route, dx = int(row["shooter_slot"]), int(row["transport_slot"]), cfg["heading"]
    w = World(Grid([line]*height), [Slot(side, age=p["age"], facing=-dx), Slot(route, age=p["age"], facing=dx)],
              seed=int(row["seed"]), rules=rules, hz=hz)
    fleet = [w.spawn(side, "fire_ship", point) for point in cfg["shooters"]]
    x, y = cfg["gate"]
    speed = rules.types["transport"].speed if int(row["moving"]) else 0
    start = x-dx*speed*p["preroll_ms"]/1000
    origin = width-cfg["goal"][0] if int(row["riders"]) else start
    boat = w.spawn(route, "transport", (origin, y))
    for _ in range(int(row["riders"])):
        passenger = w.spawn(route, "knight", (origin-dx, y))
        _issue(w, route, [Order(passenger, "board", boat)])
        w.step()
        if w.units[passenger].inside != boat:
            raise ValueError("could not board")
    if origin != start:
        _issue(w, route, [Order(boat, "move", point=(start, y))])
        for _ in range(30*hz):
            w.step()
            if dist(w.units[boat].pos, (start, y)) < 1e-6:
                break
        else:
            raise ValueError("could not reach pre-roll start")
    before = w.units[boat].pos
    if speed:
        _issue(w, route, [Order(boat, "move", point=cfg["goal"])])
    for _ in range(hz*p["preroll_ms"]//1000):
        w.step()
    if w.counts["fire"] or w.counts["damage"] or dist(w.units[boat].pos, cfg["gate"]) > 1e-6:
        raise ValueError("pre-roll drift or early firing")
    return w, fleet, boat, before


def simulate_one(row, rules, hz):
    """Use the working simulator for a controlled physical probe. No policy labels."""
    from sim import Order
    spec = protocol()
    if row not in plan(row["split"], "sim") or hz not in spec["hz"]:
        raise ValueError("need a blank sim row and registered physics frequency")
    cfg, side, route = layout(row), int(row["shooter_slot"]), int(row["transport_slot"])
    w, fleet, boat, prior = _prepare(row, rules, hz)
    start, snapshot = w.tick, w.checksum()
    unit = w.units[boat]
    initial = unit.pos
    gap = dist(w.units[fleet[0]].pos, initial)
    stats = dict(range_mt=round(gap*1000), crossing_error_mt=round(dist(initial, cfg["gate"])*1000),
                 speed_mt_s=round(dist(initial, prior)*1_000_000/spec["preroll_ms"]), hp0=int(unit.hp))
    _issue(w, side, [Order(ship, "guard") for ship in fleet])
    t = dict.fromkeys(TIMES, "-")
    acks = [e["tick"] for e in w.events if e["event"] == "accepted" and e["actor"] in fleet]
    if len(acks) != len(fleet):
        raise ValueError("missing guard receipt")
    t["ack_ms"] = round((min(acks)-start)*1000/hz)
    points = [initial]
    stop = hz*int(row["pause_at_ms"])//1000
    restart = stop + hz*int(row["pause_for_ms"])//1000
    beach = (cfg["goal"][0]+cfg["heading"], cfg["goal"][1])
    for i in range(hz*int(row["limit_ms"])//1000):
        if boat in w.units:
            if stop and i == stop:
                _issue(w, route, [Order(boat, "idle")])
            if stop and i == restart:
                _issue(w, route, [Order(boat, "move", point=cfg["goal"])])
            if unit.capacity_used and dist(unit.pos, cfg["goal"]) < 1e-6:
                _issue(w, route, [Order(boat, "unload", point=beach)])
        w.step()
        if t["shooter_move_ms"] == "-" and any(
                dist(w.units[key].pos, pos) > 1e-7 for key, pos in zip(fleet, cfg["shooters"], strict=True)):
            t["shooter_move_ms"] = round(1000*(i+1)/hz)
        if boat in w.units:
            points.append(unit.pos)
            if stop and i >= stop:
                moved = dist(points[-1], points[-2]) > 1e-7
                if t["stop_ms"] == "-" and not moved:
                    t["stop_ms"] = round(1000*(i+1)/hz)
                if t["resume_ms"] == "-" and t["stop_ms"] != "-" and moved:
                    t["resume_ms"] = round(1000*(i+1)/hz)
    events = w.events
    def when(e):
        return round((e["tick"]-start)*1000/hz)
    fired = [e for e in events if e["event"] == "fire" and e["target"] == boat]
    damage = [e for e in events if e["event"] == "damage" and e["target"] == boat and e["damage"] > 0]
    landed = [e for e in events if e["event"] == "unloaded" and e["carrier"] == boat]
    sunk = [e for e in events if e["event"] == "death" and e["actor"] == boat]
    for key, group in (("release_ms", fired), ("hit_ms", damage), ("unload_ms", landed), ("sink_ms", sunk)):
        if group:
            t[key] = when(group[0])
    if len(fleet) == 1 and len(fired) >= 2:
        t["repeat_ms"] = when(fired[1])
    first = sum(e["damage"] for e in damage if e["tick"] == damage[0]["tick"]) if damage else "-"
    details = dict(stats, **t, fire_count=len(fired), hp_end=int(unit.hp),
                   first_loss_hp=first, unloaded=len(landed))
    data = dict(row, status="ok", **{k: str(v) for k, v in details.items()})
    measurement(data)
    trace = dict(origin="shot-v2-sim", design={k: row[k] for k in FIXED}, start=start,
                 initial=snapshot, prior=prior, positions=points, events=events,
                 inflight=len(w.shots), final=w.checksum())
    return data, trace


def _write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as file:
        json.dump(data, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    return _digest(path)


def _bundle(folder, rows, split, source):
    if (folder/"receipt.json").exists() or (folder/"observations.csv").exists():
        raise FileExistsError("keep the original bundle; choose a fresh directory")
    check(rows, split, source)
    _write(folder/"receipt.json", _receipt(rows))
    create(folder/"observations.csv", rows)
    return check(rows, split, source, folder=folder)


def kernel_digest(folder):
    # Same eight normalized files as the SEA-05 trajectory archives.
    names = ("__init__.py", "world.py", "combat.py", "economy.py", "rules.py", "map.py", "model.py",
             "reference.json")
    hashes = {k: sha256((folder/k).read_text(encoding="utf8").encode()).hexdigest() for k in names}
    return sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def pinned():
    base = protocol()["baseline"]
    folder = ROOT / "build/study-inputs/shot-v2" / ("core-"+base["kernel_commit"][:7])
    if "sim" in sys.modules or kernel_digest(folder/"sim") != base["kernel_sha256"]:
        raise ValueError("need a fresh process and the archived shot-v2 baseline")
    sys.path.insert(0, str(folder))


def simulate(folder, *, split="pilot", hz=4, rules_path=None):
    import sim
    rows = plan(split)
    cfg = protocol()
    if hz not in cfg["hz"]:
        raise ValueError("unregistered physics frequency")
    rules = sim.Rules.load(rules_path)
    core = kernel_digest(Path(sim.__file__).parent)
    baseline = cfg["baseline"]
    profile = "imperial" if rules_path else "reference"
    if rules.fingerprint != baseline[profile]:
        raise ValueError("expected registered "+profile+" profile")
    audit_sha = None
    if rules_path:
        audit_path = Path(rules_path).with_suffix(".audit.json")
        audit_sha = _digest(audit_path)
        audit = json.loads(audit_path.read_bytes())
        required = dict(schema="sim.profile.audit.v1", mode="overlay", age=cfg["age"], build=cfg["build"],
                        calibrated=False, civilization_effects=False, fingerprint=rules.fingerprint,
                        rules_sha256=_digest(Path(rules_path)))
        if any(audit.get(k) != v for k, v in required.items()) or any(
                audit["types"][k]["form_id"] != v for k, v in cfg["unit_ids"].items()):
            raise ValueError("profile audit mismatch")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    runner = _write(folder/"runner.json", dict(
        study=cfg["study"], protocol=STAMP, build=cfg["build"], source="sim", split=split,
        hz=hz, rules=rules.fingerprint, profile=profile, profile_audit=audit_sha, core=core,
        baseline=core == baseline["kernel_sha256"], calibrated=False, civilization_effects=False,
        driver=sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest()))
    filled, snapshots = [], {}
    for row in rows:
        data, trace = simulate_one(row, rules, hz)
        # The pause intervention is scheduled after the common starting line.
        pair = row["family"], row["stage"], row["direction"], row["offset_y"], row["moving"]
        if snapshots.setdefault(pair, trace["initial"]) != trace["initial"]:
            raise ValueError("different initial states across the stop intervention")
        token = _write(folder/f"{int(row['run']):03d}.trace.json", trace)
        filled.append(dict(data, runner=runner, sim_trace=token))
    return _bundle(folder, filled, split, "sim")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "check", "simulate", "bind", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--split", choices=SPLITS, default="pilot")
        if name in ("plan", "check"):
            p.add_argument("path", type=Path)
            p.add_argument("--source", choices=SOURCES, required=True)
            if name == "check":
                p.add_argument("--verify", action="store_true")
        if name == "simulate":
            p.add_argument("folder", type=Path)
            p.add_argument("--rules", type=Path)
            p.add_argument("--pinned", action="store_true")
            p.add_argument("--hz", type=int, choices=protocol()["hz"], default=4)
        if name == "bind":
            p.add_argument("draft", type=Path)
        if name == "compare":
            p.add_argument("sim", type=Path)
            p.add_argument("native", type=Path)
    args = parser.parse_args(argv)
    if args.command == "plan":
        rows = plan(args.split, args.source)
        create(args.path, rows)
        report = check(rows, args.split, args.source)
    elif args.command == "check":
        report = check(read(args.path), args.split, args.source, folder=args.path.parent if args.verify else None)
    elif args.command == "simulate":
        if args.pinned:
            pinned()
        report = simulate(args.folder, split=args.split, hz=args.hz, rules_path=args.rules)
    elif args.command == "bind":
        parent = args.draft.parent
        rows = bind_native(read(args.draft), parent, args.split)
        report = _bundle(parent, rows, args.split, "native")
    else:
        report = compare(read(args.sim), read(args.native), args.split,
                         sim_folder=args.sim.parent, native_folder=args.native.parent)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
