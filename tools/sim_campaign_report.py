"""Record, verify and view one continuous naval campaign or a paired development panel."""
import argparse
from dataclasses import astuple
import gzip
from hashlib import sha256
import json
from pathlib import Path
from collections import Counter

from sim import Rules
from sim.run import run
from tools.sim_campaign import ROOT, PLAN, setup, protocol
from tools.sim_campaign_referee import sample, summarize

SOURCE = [
    ROOT / f"sim/{name}.py"
    for name in ("__init__", "rules", "run", "world", "model", "map", "combat", "economy")
]
SOURCE += [PLAN, ROOT / "sim/reference.json"] + [
    ROOT / f"tools/sim_campaign{suffix}.py" for suffix in ("", "_control", "_referee", "_report")
]


def canonical(data, *, pretty=False):
    return (
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
        + "\n"
    ).encode()


def sources():
    return {
        p.relative_to(ROOT).as_posix(): sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        for p in SOURCE
    }


def persist(path, payload, verify, compressed=False):
    checksum = sha256(payload).hexdigest()
    if verify:
        if compressed:
            with gzip.open(path, "rb") as stream:
                actual = stream.read(len(payload) + 1)
        else:
            actual = path.read_bytes()
        if payload != actual:
            raise ValueError(f"trace or metadata drift in {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(gzip.compress(payload, compresslevel=4, mtime=0) if compressed else payload)
    return checksum


def trial(case, seed, mirror, swap, rules, *, plan=None, **overrides):
    plan = plan or protocol()
    w, bots, attack, defend, chart, cfg = setup(
        case, seed=seed, mirror=mirror, swap=swap, rules=rules, plan=plan, **overrides
    )
    history, decisions = [], []
    start = w.checksum()

    def record(state):
        history.append(sample(state, attack, defend, chart, plan["referee"]))

    def logged(bot):
        def invoke(view):
            orders = bot(view)
            decisions.append((view.tick, view.owner, [astuple(cmd) for cmd in orders]))
            return orders

        return invoke

    result = run(w, {k: logged(v) for k, v in bots.items()}, interval=cfg["interval"], sample=record)
    row = summarize(w, attack, defend, chart, history, plan["referee"], result)
    params = dict(case=case, seed=seed, mirror=mirror, swap=swap, attack_slot=attack, hz=w.hz)
    raw = dict(
        schema="coast.trial.v1",
        params=params,
        initial=start,
        final=w.checksum(),
        chart=astuple(chart),
        config=cfg,
        snapshots=history,
        actions=decisions,
        logs={str(k): v.log for k, v in bots.items()},
        events=w.events,
        outcome=result,
        metrics=row,
    )
    return dict(**params, **row), raw


def replay_actions(raw, rules, *, plan=None):
    """Rebuild from the same orders without executing either recorded policy."""
    p = raw["params"]
    w, _, _, _, _, _ = setup(
        p["case"],
        seed=p["seed"],
        mirror=p["mirror"],
        swap=p["swap"],
        plan=plan,
        rules=rules,
        **raw["config"],
    )
    if w.checksum() != raw["initial"]:
        raise ValueError("opening differs")
    from sim import Order

    iterator = iter(raw["actions"])
    every = w.ticks(raw["config"]["interval"])
    while w.outcome is None:
        batch = {}
        for k in sorted(w.players):
            if w.players[k].defeated:
                continue
            tick, owner, commands = next(iterator, (None, None, None))
            if (tick, owner) != (w.tick, k):
                raise ValueError("missing or out-of-order decision")
            batch[k] = [
                Order(actor, verb, target, tuple(xy) if xy is not None else None, item)
                for actor, verb, target, xy, item in commands
            ]
        w.advance(batch, until=min(w.limit, w.tick + every) / w.hz)
    if (
        next(iterator, None) is not None
        or canonical(w.events) != canonical(raw["events"])
        or w.checksum() != raw["final"]
    ):
        raise ValueError("action replay drift")
    return w.result()


def paired(rows, plan, split):
    indexed = {(r["case"], r["seed"], r["mirror"], r["swap"]): r for r in rows}
    cases = list(plan["cases"]) if split == "panel" else ["pursue", "reserve"]
    expected = {
        (case, seed, m, s)
        for case in cases
        for seed in plan[split]
        for m in (False, True)
        for s in (False, True)
    }
    if set(indexed) != expected or len(rows) != len(expected):
        raise ValueError("unpaired or duplicate observations")
    skip = {"mirror", "trial_sha256"}
    same = sum(
        all(indexed[case, seed, True, swap][k] == v for k, v in r.items() if k not in skip)
        for (case, seed, m, swap), r in indexed.items()
        if not m
    )
    results = {}
    for case in cases:
        group = [r for r in rows if r["case"] == case]
        results[case] = dict(
            trials=len(group),
            outcomes=dict(Counter(r["result"] for r in group)),
            capital_down=sum(r["capital_down_s"] is not None for r in group),
            first_wave=sum(r["vanguard_s"] is not None for r in group),
            main_wave=sum(r["main_s"] is not None for r in group),
            control=sum(r["pressure"]["first_window"] is not None for r in group),
            quiet_end=sum(r["quiet_end"] for r in group),
            intercepted=sum(r["intercepted"] for r in group),
            trained=sum(len(r["exits"]) for r in group),
            siege_lost=sum(r["attack"]["lost"].get("ram", 0) for r in group),
            ships_lost=sum(r["attack"]["lost"].get("galley", 0) for r in group),
            knights_lost=sum(r["attack"]["lost"].get("knight", 0) for r in group),
            pikes_lost_after_landing=sum(r["sea_kills_after_landing"] for r in group),
            pikes_lost_before_main=sum(r["sea_kills_before_main"] for r in group),
            castle_sinks=sum(r["castle_sinks"] for r in group),
        )
    return dict(mirrored_pairs=len(expected) // 2, same_metrics=same, cases=results)


def panel(output, rules, *, split="pilot", verify=False, replay=False):
    if split not in ("pilot", "panel"):
        raise ValueError("unknown split")
    plan, locked = protocol(), sources()
    if len(set(plan["pilot"] + plan["panel"])) != len(plan["pilot"]) + len(plan["panel"]):
        raise ValueError("overlapping seeds")
    if not verify:
        output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in plan["cases"] if split == "panel" else ["pursue", "reserve"]:
        for seed in plan[split]:
            for swap in (False, True):
                for mirror in (False, True):
                    stem = f"{case}-{seed}-s{int(swap)}-m{int(mirror)}"
                    row, raw = trial(case, seed, mirror, swap, rules, plan=plan)
                    data = canonical(raw)
                    row["trial_sha256"] = persist(output / (stem + ".json.gz"), data, verify, True)
                    if replay:
                        replay_actions(json.loads(data), rules, plan=plan)
                    rows.append(row)
        print(case, len(rows), "complete", flush=True)
    if locked != sources():
        raise ValueError("runner updated during experiment")
    results = dict(
        schema="coast.panel.v1",
        split=split,
        seeds=plan[split],
        calibrated=False,
        native_trials=0,
        training_eligible=False,
        source=locked,
        rules=rules.fingerprint,
        summary=paired(rows, plan, split),
        rows=rows,
    )
    persist(output / "summary.json", canonical(results, pretty=True), verify)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--split", choices=("pilot", "panel"), default="pilot")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--replay", action="store_true", help="also replay every saved action without bots"
    )
    parser.add_argument("--view", choices=tuple(protocol()["cases"]))
    parser.add_argument("--seed", type=int, default=protocol()["pilot"][0])
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--seat", type=int)
    parser.add_argument("--every", type=int, default=2)
    args = parser.parse_args(argv)
    rules = Rules.load(args.rules)
    if args.view:
        from sim.viewer import capture, save

        if args.verify or args.replay:
            parser.error("choose a new view path or verify a panel")
        w, bots, _, _, _, cfg = setup(
            args.view, seed=args.seed, mirror=args.mirror, swap=args.swap, rules=rules
        )
        record = capture(w, bots, interval=cfg["interval"], every=args.every, seat=args.seat)
        save(record, args.output)
        print(w.result()["status"], w.time)
    else:
        if not args.output.resolve().is_relative_to((ROOT / "build").resolve()):
            parser.error("store private traces under build/")
        summary = panel(args.output, rules, split=args.split, verify=args.verify, replay=args.replay)
        print(
            summary["summary"]["mirrored_pairs"],
            "paired runs",
            summary["summary"]["same_metrics"],
            "with equal metrics",
        )


if __name__ == "__main__":
    main()
