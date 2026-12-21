"""Fixed-winner sensitivity checks. Runs the simulator directly, never a payoff table."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from time import perf_counter

from training.tactical_clone import frozen_policy as fp
from . import assess, corpus, protocol as pr, selection as sel, shards
from .protocol import require


def run_group(group, out, warm, chosen, idx, study):
    """Save event fingerprints, observations and actual command windows for every direction."""
    cfg = pr.plan()
    blocks = cfg["stress"][idx]["blocks"]
    ctrls = sel.controllers(fp.load(warm), chosen, cfg["stress_controls"])
    key = f"stress-{idx}-" + group["family"]
    reused = shards.exists(out, "final", key, study=study)
    if not reused:
        rows = []
        for spec in pr.scenarios(group):
            for name, ctrl in ctrls.items():
                record = corpus.direct(spec, ctrl, blocks)
                rows.append(sel.row(spec, name, **record))
        shards.save(out, "final", key, dict(rows=rows, blocks=blocks), study=study)
    data = shards.load(out, "final", key, study=study)
    require(data["blocks"] == blocks, "cadence mismatch")
    sel.verify_rows(data, group, ctrls)
    for row in data["rows"]:
        steps, metrics = row["steps"], row["metrics"]
        require(len(steps) == metrics["decisions"] <= sum(blocks)
                and sum(x["orders"] for x in steps) == metrics["orders"]
                and not row["events"]["counts"].get("rejected", 0),
                "inconsistent decisions or rejected commands")
    return key, sel.digest(data), reused


def probe(groups, out, warm, chosen, idx, selection, workers):
    cfg = pr.plan()["stress"][idx]
    require(cfg["horizon_s"] == pr.plan()["decision_s"] * sum(cfg["blocks"]), "wrong horizon")
    study = sel.digest(dict(selection=selection, stress=cfg))
    name, = chosen
    rows, refs = [], {}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, ref, reused in pool.map(run_group, groups, repeat(out), repeat(warm),
                                         repeat(chosen), repeat(idx), repeat(study)):
            data = shards.load(out, "final", key, study=study)
            require(sel.digest(data) == ref, "changed evaluation")
            refs[key] = ref
            rows.extend(data["rows"])
            print(f"{key} {len(refs)}/{len(groups)} {'verified' if reused else 'saved'} "
                  f"{perf_counter()-start:.1f}s", flush=True)
    result = dict(schema="knight.stress.v1", selection=selection, selected=name,
                  config=cfg, groups=refs, episodes=len(rows), **assess.compare(rows, name, "stress"))
    shards.save(out, "final", f"stress-{idx}", result, study=selection)
    return result


def run(root, out, warm, results, workers=1):
    require(type(workers) is int and 1 <= workers <= 16, "choose 1 to 16 workers")
    pr.verify_engine()
    receipt = shards.load(out, "validation", "selection", study=pr.PLAN_HASH)
    chosen = assess.unlock(receipt, sel.contenders(results), json.loads(assess.LOCK.read_bytes()))
    selection = sel.digest(receipt)
    final = shards.load(out, "final", "comparison", study=selection)
    require(final["selection"] == selection and final["selected"] in chosen
            and final["inventory"] == sel.digest(shards.load(root, "final", "inventory",
                                                             study=pr.generator_id())),
            "final assessment required")
    groups = pr.groups("final", final_lock=pr.plan()["layouts_sha256"])
    require(list(final["groups"]) == sorted(g["family"] for g in groups), "missing final groups")
    reports = []
    for idx in range(len(pr.plan()["stress"])):
        report = probe(groups, out, warm, chosen, idx, selection, workers)
        print(idx, report["episodes"], sel.digest(report), report["gate"]["failed"])
        reports.append(report)
    return reports


if __name__ == "__main__":
    run(**vars(assess.arguments().parse_args()))
