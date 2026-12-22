"""Freeze tiny outcome summaries and digests of development-only site windows."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_resource_check as source


SCHEMA = "ab.host.site-audit.v1"
RECEIPT = source.dev.RECEIPT.with_name("host-sites.json")
digest = source.digest


def audit_layouts(layouts):
    if [(v["teams"], v["seed"]) for v in layouts] != [
            (list(t), s) for t in source.TEAMS for s in source.SEEDS]:
        raise ValueError("unpaired seeds or slots")
    for trial in layouts:
        n = len(trial["teams"])
        nodes, obstacles = trial["nodes"], trial["obstacles"]
        if (set(nodes) != set(source.CONDITIONS) or set(obstacles) != set(nodes)
                or len(trial["resource_totals"]) != 9 or min(trial["resource_totals"]) <= 0):
            raise ValueError("incomplete resource controls")
        for label, delta in zip(("coarse", "trees", "berries", "both", "blocking"),
                                (0, 62, 5, 67, 67), strict=True):
            if (nodes[label] != nodes["coarse"]+n*delta
                    or obstacles[label] != obstacles["coarse"]+n*(65 if label == "blocking" else 0)):
                raise ValueError("unexpected object or obstacle difference")


def audit_probes(cuts):
    if cuts["script"] != source.programs()["1"] or cuts["isolated"] is not True:
        raise ValueError("wrong isolated probe")
    for name, counts, hits in (
            ("forest", [1, 6, 7, 8, 7], [0, 0, 1, 1, 0]),
            ("berry", [1, 2, 6], [0, 0, 0]), ("herd", [1, 2, 6], [0, 1, 1])):
        for index, (p, count, hit) in enumerate(zip(cuts["rows"][name], counts, hits, strict=True)):
            far = name == "forest" and index == 4
            if (p["count"] != count or p["supply"] != 840 or p["visible"] != count-int(far)
                    or p["far"] is not far or p["wood"] != (hit if name == "forest" else 0)
                    or p["food"] != (hit if name != "forest" else 0)
                    or p["last_food_count"] != (count if name == "herd" else 0)):
                raise ValueError("changed resource search boundary")


def window(observation, expected):
    run = observation["run"]
    if (observation["kind"] != expected or run["status"] != "running"
            or run["failure"] is not None or run["manual_empty"] or run["seed"] != 11
            or run["training_eligible"] is not False or run["finished_window"] is not True
            or (run["tick"], run["hz"], run["seconds"]) != (2400, 2, 1200)
            or set(run["seats"]) != {"1", "2"}
            or set(observation["hits"]) != {"756", "888", "3869", "3877", "6150"}):
        raise ValueError("incomplete or different observation window")
    out = {}
    for k, pin in source.programs().items():
        seat = run["seats"][k]
        h = seat["host"]
        if (seat["sample"] != source.CASE.scripts[int(k)-1] or h["script"] != pin
                or h["scans"] != 1200 or h["manager_passes"] != 1200):
            raise ValueError("wrong controller, schedule or package")
        items = ("lumber_camp", "mill", "mining_camp", "farm", "range")
        out[k] = dict(pop=h["population"], delivered=h["delivered"],
                      built={s: h["completed"].get("constructed/"+s, 0) for s in items},
                      trained={s[8:]: n for s, n in h["completed"].items() if s.startswith("trained/")},
                      first={s: seat["events"].get(s) for s in (
                          "build/lumber_camp", "observed/lumber_camp", "reached_age/2",
                          "train/archer", "observed/archer")},
                      helper=h["accepted"].get("helper/gather", 0), tags=h["approximation_tags"])
    return dict(seats=out, hits=observation["hits"], peaks=observation["peaks"],
                raw_sha256=digest(observation), input_digest=run["input_digest"],
                session_digest=run["session_digest"])


def collect(root):
    def read(label):
        sample = json.loads((root/(label+".json")).read_bytes())
        if sample["schema"] != source.SCHEMA or sample["training_eligible"] is not False:
            raise ValueError("unrecognized or mislabeled diagnostic")
        return sample

    layouts = read("layouts")["layouts"]
    cuts = read("thresholds")["thresholds"]
    audit_layouts(layouts)
    audit_probes(cuts)
    windows = {}
    for kind in source.CONDITIONS:
        sample = read(kind)
        if sample["control"] != layouts[0]:
            raise ValueError("different opening controls")
        windows[kind] = window(sample["observation"], kind)
    if len({w["input_digest"] for w in windows.values()}) != len(windows):
        raise ValueError("duplicated world")
    return dict(schema=SCHEMA, training_eligible=False, seed=11, hz=2, seconds=1200,
                scripts=source.programs(), layouts=layouts, thresholds=cuts, windows=windows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = collect(args.root)
    if args.check:
        if data != json.loads(RECEIPT.read_bytes()):
            raise ValueError("changed resource outcomes")
        print("Verified", digest(data))
    else:
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
