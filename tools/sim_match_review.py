"""Read-only diagnostics bound to a specific ordinary game in an acceptance panel."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from sim import Rules, acceptance, accounting, match, raid_report, timeout_report
from sim.rules import digest
from sim.run import run
from tools.sim_release_review import PROFILES, check


def camp_activity(events, end_tick):
    """Only completed camps, counting on-site deliveries after completion in event order.

    Keep destroyed and zero-delivery camps in the denominator. Initial buildings
    placed by the scenario are not part of a player's construction history.
    """
    camps = {}
    totals = Counter()
    for ev in events:
        tag = ev["event"]
        if tag == "constructed" and ev["kind_name"] in ("lumber_camp", "mining_camp"):
            owner, kind = ev["owner"], ev["kind_name"]
            uid = ev["actor"]
            check(uid not in camps, "duplicate completed camp")
            totals[owner, kind] += 1
            camps[uid] = dict(uid=uid, owner=owner, kind=kind, number=totals[owner, kind],
                              completed=ev["tick"], removed=None, first=None, last=None,
                              deliveries=0, resources=Counter())
        elif tag == "delivery" and ev["target"] in camps:
            camp = camps[ev["target"]]
            check(camp["removed"] is None and camp["completed"] <= ev["tick"] <= end_tick,
                  "delivery outside camp lifetime")
            check(ev["amount"] > 0, "invalid delivery amount")
            if not camp["deliveries"]:
                camp["first"] = ev["tick"]
            camp["last"] = ev["tick"]
            camp["deliveries"] += 1
            camp["resources"][ev["resource"]] += ev["amount"]
        elif tag in ("death", "removed") and ev["actor"] in camps:
            camps[ev["actor"]]["removed"] = ev["tick"]
    return list(camps.values())


def rejections(events):
    """Record a subsequent accepted order of the same kind, without inferring intent."""
    out = []
    pending = {}
    for ev in events:
        if ev["event"] not in ("rejected", "accepted"):
            continue
        key = ev["owner"], ev["verb"], ev["item"]
        if ev["event"] == "rejected":
            item = dict(rejected=ev, next_accepted=None)
            pending.setdefault(key, []).append(item)
            out.append(item)
        else:
            for item in pending.pop(key, ()):
                item["next_accepted"] = ev
    return out


def replay(game, row, seed, rules, book):
    """Recompute a panel member before attributing a single delivery or loss."""
    check(row["mode"] == "match" and digest(asdict(game)) == digest(row["config"]),
          "different game configuration")
    world, bots = match.setup(game, seed=seed, reverse=row["reverse"], trace=True,
                             rules=rules, book=book)
    check(world.rules.fingerprint == row["rules"] and world.checksum() == row["initial"],
          "different initial state")
    sampler = raid_report.RaidSampler()
    result = run(world, bots, interval=game.interval, sample=sampler)
    check(digest(result) == row["result"] and world.checksum() == row["final"]
          and digest(world.events) == row["events"], "match diverged from panel")
    check(accounting.summarize(world)["reconciliation"]["ok"], "accounting failed")
    timeout = timeout_report.summarize(world)
    raid = raid_report.summarize(world, samples=sampler)
    check(world.checksum() == row["final"] and digest(world.events) == row["events"],
          "diagnostic changed match")
    return dict(tick=world.tick, hz=world.hz, interval=game.interval, status=result["status"],
                hashes={k: row[k] for k in ("rules", "initial", "final", "events", "result")},
                camps=camp_activity(world.events, world.tick), rejections=rejections(world.events),
                attribution=timeout["attribution"], raid=raid)


def review(panel, root, profile, seed, index, reverse):
    data = json.loads(panel)
    check(type(index) is int and 0 <= index < 4, "invalid scenario")
    check(type(seed) is int and seed >= 0 and data["seed"] == seed, "wrong panel seed")
    check(data["mirror"] and data["full"] and type(reverse) is bool, "wrong panel type")
    rows = [r for r in data["rows"] if r["mode"] == "match" and r["reverse"] is reverse]
    check(data["ok"] and len(rows) == 4, "expected a passing mirrored acceptance panel")
    row = rows[index]
    game = list(acceptance.skirmishes(row["config"]["limit_s"]))[index]
    path, opening = PROFILES[profile]
    rules = Rules.load(root / path)
    book = match.openings(root / opening)
    check(data["match_openings"] == digest(book) and data["match_rules"] == rules.fingerprint,
          "mismatched panel inputs")
    metrics = replay(game, row, seed, rules, book)
    return dict(schema=1, source=sha256(panel).hexdigest(), profile=profile, seed=seed,
                index=index, reverse=reverse, **metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--index", type=int, choices=range(4), required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("output already exists")
    record = review(args.panel.read_bytes(), args.root, args.profile, args.seed, args.index, args.reverse)
    text = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf8", newline="\n") as target:
        target.write(text)
    camps = [c for c in record["camps"] if c["number"] > 1]
    print(args.profile, args.index, record["attribution"]["primary_category"],
          "later camps receiving deliveries", sum(bool(c["deliveries"]) for c in camps),
          "of", len(camps), "rejections", len(record["rejections"]))


if __name__ == "__main__":
    main()
