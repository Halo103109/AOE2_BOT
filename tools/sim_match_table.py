"""Compact paired controller diagnostics. No individual unit positions or game data."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from tools.sim_release_review import PROFILES, check


def _camps(items):
    counts = {}
    for kind in ("lumber_camp", "mining_camp"):
        groups = counts[kind] = {}
        for label, first in (("initial", True), ("later", False)):
            rows = [c for c in items if c["kind"] == kind and (c["number"] == 1) == first]
            resources = Counter()
            for row in rows:
                resources.update(row["resources"])
            groups[label] = dict(built=len(rows), used=sum(c["deliveries"] > 0 for c in rows),
                                 visits=sum(c["deliveries"] for c in rows), cargo=dict(resources))
    return counts


def _rejected(pair, hz):
    a, b = pair["rejected"], pair["next_accepted"]
    return dict(verb=a["verb"], item=a["item"], owner=a["owner"], reason=a["reason"],
                tick=a["tick"], next_accepted_s=None if b is None else (b["tick"] - a["tick"]) / hz,
                same_actor=None if b is None else b["actor"] == a["actor"],
                moved_site=None if b is None else b["point"] != a["point"])


def _combat(players):
    def total(metric):
        return sum(metric(p) for p in players.values())

    fire = [p["building_fire_taken"]["deaths"] for p in players.values()]
    hits = [p["raid_damage_dealt"]["enemy"] for p in players.values()]
    return dict(
        deaths=total(lambda p: p["death_attribution"]["total"]),
        direct_tc=sum(f["direct_by_building_kind"].get("town_center", 0) for f in fire),
        direct_building=sum(f["direct_by_enemy_building"] for f in fire),
        direct_building_with_worker_order=sum(f["direct_enemy_with_active_attack_worker_order"] for f in fire),
        rams=total(lambda p: p["rams"]["total"]),
        rams_hit_building=total(lambda p: p["rams"]["with_enemy_building_damage"]),
        villagers_killed=sum(h["kills_by_kind"].get("villager", 0) for h in hits),
        military_production_damage=sum(h["by_category"].get("military_production_building", {}).get("actual", 0)
                                       for h in hits),
        market_damage=sum(h["by_kind"].get("market", {}).get("actual", 0) for h in hits),
    )


def summarize(d, panel, row, profile, index):
    raid = d["raid"]
    check(d["schema"] == 1 and d["source"] == panel["source_report"] and d["profile"] == profile
          and d["index"] == index and d["reverse"] is row["reverse"]
          and d["tick"] == row["tick"] and d["status"] == row["status"]
          and d["hz"] == row["config"]["hz"], "review header changed")
    check(d["hashes"] == {k: row[k] for k in ("rules", "initial", "final", "events", "result")},
          "wrong panel member")
    check(raid["trace"]["complete"] and raid["sampling"]["provided"] and not raid["errors"]
          and not raid["unknowns"] and set(raid["players"]) == set(row["players"]), "incomplete events")
    check(len(d["rejections"]) == row["counts"].get("rejected", 0), "wrong rejection count")
    for owner, p in row["players"].items():
        for kind in ("lumber_camp", "mining_camp"):
            actual = [c for c in d["camps"] if str(c["owner"]) == owner and c["kind"] == kind]
            check([c["number"] for c in actual] == list(range(1, p["built"].get(kind, 0) + 1)),
                  "camp count changed")
    return dict(camps=_camps(d["camps"]), combat=_combat(raid["players"]),
                rejections=[_rejected(x, d["hz"]) for x in d["rejections"]],
                tick=d["tick"], status=d["status"], primary=d["attribution"]["primary_category"])


def collect(folder, release, stage="v8", prefix="q8"):
    seed = release["seed"]
    out = {}
    for profile in PROFILES:
        name = f"{stage}-{profile}-s{seed}.json"
        raw = (folder / name).read_bytes()
        panel = release["panels"][profile]
        check(sha256(raw).hexdigest() == panel["source_report"], "unverified acceptance panel")
        rows = [r for r in json.loads(raw)["rows"] if r["mode"] == "match"]
        check(len(rows) == 8, "missing game")
        games = out[profile] = []
        for n in range(4):
            pair, sources = [], []
            for reverse, label in ((False, "fwd"), (True, "rev")):
                raw = (folder / f"{prefix}-{profile}-{label}-{n}.json").read_bytes()
                d = json.loads(raw)
                check(d["seed"] == seed, "different seed")
                row = [r for r in rows if r["reverse"] is reverse][n]
                pair.append(summarize(d, panel, row, profile, n))
                sources.append(sha256(raw).hexdigest())
            check(pair[0] == pair[1], f"direction mismatch at {profile} {n}")
            cfg = row["config"]
            games.append(dict(index=n, terrain=cfg["terrain"], teams=cfg["teams"],
                              source_sha256=sources, **pair[0]))
    return dict(schema="sim.match.table.v1", seed=seed, paired=True, games=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("--folder", type=Path, default=Path("build/field-trials"))
    p.add_argument("--stage", default="v8")
    p.add_argument("--prefix", default="q8")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not all(s.isascii() and s.replace("-", "").isalnum() for s in (args.stage, args.prefix)):
        p.error("use simple names")
    raw = args.release.read_bytes()
    table = collect(args.folder, json.loads(raw), args.stage, args.prefix)
    table["release_sha256"] = sha256(raw).hexdigest()
    blob = (json.dumps(table, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.check:
        check(args.output.read_bytes() == blob, "summary changed")
    else:
        with args.output.open("xb") as f:
            f.write(blob)
    print(sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
