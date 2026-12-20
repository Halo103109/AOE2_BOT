"""Isolated CPU arena run. Reads a frozen plan and our simulation only, no teacher scores."""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import stat
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "build/study-inputs/teacher-counters-v1"
DESIGN = ROOT / "experiments/teachers/counters-plan.json"
REPORT = ROOT / "experiments/teachers/counters-v1.json"
PIN = "acf926d5f3a2d562900fb338e3ab03145715bec68ff4c3e498b2c8b78132e9e8"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def raw_line(data):
    return (json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def hashfile(path):
    with path.open("rb") as stream:
        h = sha256()
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
        return h.hexdigest()


def trusted_path(path):
    info = path.lstat()
    check(path.resolve() == path and not stat.S_ISLNK(info.st_mode)
          and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT, "unexpected link")


def frozen_plan():
    path = BASE / "plan.json"
    trusted_path(path)
    data = path.read_bytes()
    spec = json.loads(DESIGN.read_bytes())
    check(sha256(data).hexdigest() == PIN == spec["private_plan_sha256"], "plan changed")
    plan = json.loads(data)
    for key in ("sim_commit", "conditions", "arena", "seeds", "expected_games"):
        check(plan[key] == spec[key], "public plan disagrees")
    check(plan["group_pairs"] == spec["pair_counts"] and plan["rules_sha256"] == spec["profile_sha256"]
          and plan["build"] == spec["profile_build"], "profile or pair count changed")
    for name, key in (("source.zip", "archive_sha256"), ("rules.json", "rules_sha256"),
                      ("rules.audit.json", "audit_sha256")):
        trusted_path(BASE / name)
        check(hashfile(BASE / name) == plan[key], "pinned input mismatch")
    with ZipFile(BASE / "source.zip") as source:
        check(source.comment.decode() == plan["sim_commit"], "wrong archive revision")
        tree = {i.filename: sha256(source.read(i)).hexdigest() for i in source.infolist() if not i.is_dir()}
    check(tree == plan["tree"], "archive contents changed")
    base = BASE / "frozen"
    paths, tree = [base], {}
    while paths:
        item = paths.pop()
        trusted_path(item)
        if item.is_dir():
            paths.extend(item.iterdir())
        else:
            tree[item.relative_to(base).as_posix()] = hashfile(item)
    check(tree == plan["tree"], "simulator content changed")
    return plan


def count(cost, condition):
    check(sum(cost) > 0 and len(cost) == 4 and min(cost) >= 0, "invalid unit cost")
    if "members" in condition:
        return condition["members"]
    n = condition["budget"] // sum(cost)
    if "gold_limit" in condition and cost[2]:
        n = min(n, condition["gold_limit"] // cost[2])
    check(n > 0, "unaffordable army")
    return n


def design(plan):
    for group, units in plan["groups"].items():
        for condition in plan["conditions"]:
            yield group, [number for _, number in units], condition


def keys(numbers, seeds):
    for i in numbers:
        for j in numbers:
            for seed in seeds:
                for reverse in (False, True):
                    yield i, j, seed, reverse


def records(arena, rules, plan, numbers, condition):
    armies = {}
    for i in numbers:
        name = f"id{i}"
        n = count(rules.types[name].cost, condition)
        armies[i] = arena.Army({name: n}, tactic=condition["tactic"])
    for i, j, seed, reverse in keys(numbers, plan["seeds"]):
        game = arena.Arena(armies[i], armies[j], **plan["arena"])
        row = arena.play(game, seed=seed, reverse=reverse, rules=rules, trace=True)
        yield raw_line(row)


def execute(write):
    check(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode, "use -I -B -S")
    plan = frozen_plan()
    check("sim" not in sys.modules, "fresh interpreter required")
    sys.path.append(str(BASE / "frozen"))
    from sim import Rules, arena
    check(Path(arena.__file__).resolve() == BASE / "frozen/sim/arena.py", "unexpected core")
    rules = Rules.load(BASE / "rules.json")
    receipt = dict(schema="teacher.counters.games.v1", plan=PIN, python=list(sys.version_info[:3]),
                   simulator=plan["sim_commit"], games=0, parts={})
    target = BASE / "arena"
    if write:
        target.mkdir(exist_ok=False)
        (target / "runner.py").write_bytes(Path(__file__).read_bytes())
    else:
        check((target / "runner.py").read_text(encoding="utf8") == Path(__file__).read_text(encoding="utf8"),
              "runner changed")
    for group, numbers, condition in design(plan):
        name = f"{group}-{condition['tag']}.jsonl.gz"
        path = target / name
        stream = records(arena, rules, plan, numbers, condition)
        counter, digest = 0, sha256()
        if write:
            with path.open("xb") as file, gzip.GzipFile(filename="", mode="wb", fileobj=file,
                                                       compresslevel=3, mtime=0) as out:
                for row in stream:
                    out.write(row)
                    digest.update(row)
                    counter += 1
        else:
            with gzip.open(path, "rb") as stored:
                for row, original in zip(stream, stored, strict=True):
                    check(row == original, "arena replay mismatch")
                    digest.update(row)
                    counter += 1
        check(counter == len(numbers) ** 2 * 2 * len(plan["seeds"]), "incomplete part")
        receipt["games"] += counter
        receipt["parts"][name] = dict(games=counter, raw=digest.hexdigest(), gzip=hashfile(path))
        print(group, condition["tag"], counter, "games", flush=True)
    check(receipt["games"] == plan["expected_games"] and frozen_plan() == plan, "changed run")
    if write:
        with (target / "receipt.json").open("xb") as handle:
            handle.write(raw_line(receipt))
    check(json.loads((target / "receipt.json").read_bytes()) == receipt, "receipt mismatch")
    print("Complete", receipt["games"], "games")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="first run only, otherwise recompute and compare")
    execute(parser.parse_args().write)
