"""Exercise script-controlled production and interaction, without training or scoring."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from tools import host_progress_check as progress
from tools import host_match_check as multi

SCHEMA = "ab.host.development.v1"
RECEIPT = progress.RECEIPT.with_name("host-development.json")
CASES = {
    "k-official": multi.CASES["k-official"],
    "core-immortal": multi.CASES["core-immortal"],
    "rehoboam-official": multi.Case((None, None), ("rehoboam180k", "official")),
}
WINDOW = 1800
TRACK = ("up-projectile-target", "up-projectile-detected", "up-get-projectile-player",
         "up-retreat-now", "up-assign-builders", "up-reset-placement", "up-set-placement-data",
         "up-build", "up-build-line", "up-target-objects", "up-target-point", "train", "up-train",
         "up-send-scout", "attack-now", "xs-script-call")


def packet(samples):
    return dict(schema=SCHEMA, samples=samples, samples_sha256=multi.startup.digest(samples))


# Frozen negative controls. Only the historical check may reproduce these.
# Normal runs still return nonzero for any incomplete window.
STOPS = {
    "core-immortal": (3150, "#1813 up-get-object-data: unsupported object data field 79 for 448"),
    "rehoboam-official": (3330, "#1152 up-remove-objects: unsupported object data field 70 for 448"),
}


def verify(ref, current, *, historical=False):
    rows = ref.get("samples", {})
    if not current or ref != packet(rows) or set(rows) != set(CASES):
        raise ValueError("invalid development reference")
    for key, actual in current.items():
        if (actual != rows.get(key) or actual.get("training_eligible") is not False
                or actual.get("seconds") != WINDOW or actual.get("hz") != 2):
            raise ValueError(f"changed observation window: {key}")
        if historical and key in STOPS:
            tick, reason = STOPS[key]
            error = actual.get("failure")
            if (actual["tick"] != tick or actual["finished_window"] is not False
                    or not isinstance(error, str) or not error.startswith(f"seat 1, tick {tick}: ")
                    or not error.endswith(reason)):
                raise ValueError(f"changed historical stop: {key}")
        elif (actual.get("failure") is not None or actual.get("finished_window") is not True
              or actual["tick"] != WINDOW*actual["hz"]):
            raise ValueError(f"incomplete observation window: {key}")


def measure(previous, view, tick, row):
    """Times are post-step ticks. A full food stock is not a test of all prerequisites."""
    metrics = row.setdefault("timing", dict(max_tc_queue=0, idle_outside=0, sheltered=0,
                                          return_idle=0, total_workers=0, outside_peak=0,
                                          sheltered_peak=0, readings=0))
    if previous.age == 1 and previous.stock[0] >= 500:
        metrics.setdefault("first_500_food", tick-1)
    if tick % view.hz == 0:
        workers = [u for u in view.own if u.kind == "villager" and u.finished]
        sheltered = sum(bool(u.inside) for u in workers)
        outside = sum(not u.inside and not u.cargo and u.order.verb == "idle" for u in workers)
        metrics["idle_outside"] += outside
        metrics["return_idle"] += sum(not u.inside and bool(u.cargo) and u.order.verb == "idle"
                                      for u in workers)
        metrics["sheltered"] += sheltered
        metrics["total_workers"] += len(workers)
        metrics["sheltered_peak"] = max(metrics["sheltered_peak"], sheltered)
        metrics["outside_peak"] = max(metrics["outside_peak"], outside)
        metrics["readings"] += 1
    for u in view.own:
        if u.kind != "town_center":
            continue
        metrics["max_tc_queue"] = max(metrics["max_tc_queue"], len(u.queue))
        if "feudal" in u.queue:
            metrics.setdefault("feudal_ahead", u.queue.index("feudal"))
            if u.queue[0] == "feudal":
                metrics.setdefault("feudal_front", tick)


def measure_shelter(previous, view, tick, row, frame):
    """Separate script orders, actual boarding, release, casualties and worker returns."""
    stats = row.setdefault("shelter", dict(settings={}, boarded=0, recruited_inside=0,
                           exited=0, lost_inside=0, exited_to_resource=0, inside_peak=0))
    for o, reply in zip(frame.orders, frame.receipts, strict=True):
        if reply.accepted and o.verb in ("hold_inside", "return_work"):
            key = o.verb + ("/"+str(o.target) if o.verb == "hold_inside" else "")
            stats["settings"][key] = stats["settings"].get(key, 0)+1
            row["events"].setdefault(key, tick)
    before = {u.id: u for u in previous.own}
    now = {u.id: u for u in view.own}
    sheltered = 0
    for uid, u in now.items():
        old = before.get(uid)
        if u.inside:
            sheltered += 1
            if old is None:
                stats["recruited_inside"] += 1
            elif not old.inside:
                stats["boarded"] += 1
        elif old is not None and old.inside:
            stats["exited"] += 1
            if u.order.verb == "gather":
                stats["exited_to_resource"] += 1
    stats["inside_peak"] = max(stats["inside_peak"], sheltered)
    stats["lost_inside"] += sum(bool(u.inside) and uid not in now for uid, u in before.items())


def run(key, catalog, base, seconds, releases, game, *, timing=False):
    case = CASES[key]
    prepared, control = progress.split_herd(catalog, base, case, seconds+1)
    book = dict(prepared, systems=dict(prepared["systems"], incoming={}))
    host = multi.for_layout(case, catalog, book, releases=releases, game=game, limit_s=seconds+1)
    prior = {str(k): {} for k in range(1, len(case.teams)+1)}
    shelter = "shelter" in book["systems"]

    def observed(seat, tick, view, row, previous):
        if timing:
            measure(previous, view, tick, row)
        if shelter:
            measure_shelter(previous, view, tick, row, host.frame(int(seat)))
        if tick % (view.hz*300) == 0:
            print(key, row["sample"], tick//view.hz, view.age, view.pop,
                  "stock", *view.stock, file=sys.stderr, flush=True)
        for launched, _, source, _ in view.incoming:
            if launched > prior[seat].get(source, -1):
                prior[seat][source] = launched
                row["events"].setdefault("incoming/"+source, launched)

    row = progress.run(host, case, seconds, observer=observed)
    row["control"] = control
    for seat, stats in row["seats"].items():
        counts = host.operation_counts(int(seat))
        extra = ("up-gather-inside", "up-ungarrison") if shelter else ()
        stats["operations"] = {op: counts.get(op, 0) for op in TRACK + extra}
    return row


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", required=True, type=Path)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path)
    p.add_argument("--game", type=Path)
    p.add_argument("--seconds", type=int, default=WINDOW)
    p.add_argument("--case", action="append", choices=CASES)
    p.add_argument("--check", action="store_true")
    p.add_argument("--timing", action="store_true", help="Collect additional queue and staffing facts")
    p.add_argument("--shelter", action="store_true", help="Apply retention settings and trace worker exits")
    p.add_argument("--independent-rally", action="store_true",
                   help="Let PER issue a rally setting beside a building order")
    args = p.parse_args()
    if args.check and (args.timing or args.shelter or args.independent_rally):
        p.error("the historical reference predates these observation options")
    if not 1 <= args.seconds <= 7200 or args.check and args.seconds != WINDOW:
        p.error("expected 1..7200 seconds; --check requires the frozen window")
    multi.startup.use_sim(args.sim)
    catalog, book = progress.profile(args.profiles)
    if args.independent_rally:
        book["systems"]["construction"]["independent_rally"] = True
    if args.shelter:
        book["systems"]["shelter"] = multi.economy.shelter(args.profiles, catalog)
    samples = {}
    for key in dict.fromkeys(args.case or CASES):
        row = samples[key] = run(key, catalog, book, args.seconds, args.releases, args.game, timing=args.timing)
        print(key, row["tick"], row["failure"] or row["status"], file=sys.stderr, flush=True)
    if args.check:
        verify(json.loads(RECEIPT.read_bytes()), samples, historical=True)
        print("Verified historical records", len(samples), "including",
              sum(k in STOPS for k in samples), "expected interruptions", multi.startup.digest(samples))
        return 0
    else:
        print(json.dumps(packet(samples), sort_keys=True, indent=2, allow_nan=False))
    return int(any(x["failure"] or not x["finished_window"] for x in samples.values()))


if __name__ == "__main__":
    raise SystemExit(main())
