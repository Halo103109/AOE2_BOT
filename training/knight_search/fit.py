"""Deterministic multi-prior fitting with full negative history and replayed checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter

from training.tactical_clone.archive import encoded, stamp
from . import arrays, evolution, inputs, protocol as pr, shards
from .protocol import require


def environment(backend):
    d = dict(backend=backend, python=platform.python_version(), platform=platform.system())
    if backend in ("cuda", "torch-cpu"):
        import torch
        d.update(torch=str(torch.__version__), cuda=torch.version.cuda)
        if backend == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("requested CUDA device unavailable")
            mem = torch.cuda.get_device_properties(0)
            d.update(device=mem.name, device_count=torch.cuda.device_count(),
                     memory_bytes=mem.total_memory)
    if backend == "numpy":
        import numpy
        d["numpy"] = str(numpy.__version__)
    return d


def schedule(split):
    if split == "smoke":
        s = pr.plan()["smoke"]
        return [s["seed"]], s["population"], s["generations"], s["restart_after"]
    require(split == "train", "training cannot read a held-out split")
    s = pr.plan()["study"]
    return s["seeds"], s["population"], s["generations"], s["checkpoint_every"]


def run_key(prior, seed, n):
    return f"fit-{prior}-s{seed}-g{n:03}"


def fingerprint():
    home = Path(__file__).parent
    return pr.source_id(home, [home / (name + ".py") for name in
                               ("actions", "arrays", "evolution", "fit", "inputs", "protocol", "shards")])


def manifest(expected, split):
    seeds, size, n, every = schedule(split)
    return dict(schema="knight.fit.v1", plan=pr.PLAN_HASH, source=fingerprint(),
                training_data=expected, split=split, seeds=seeds, population=size, generations=n,
                checkpoint_every=every, priors=pr.plan()["search"])


def _continue(batch, state, n, prior, previous=None):
    """Check the submitted population and its integer scores on every restored round."""
    records = []
    for _ in range(n):
        scores = batch.score(state["population"])
        records.append(dict(generation=state["generation"],
                            population=state["population"], scores=scores))
        state = evolution.advance(state, scores)
    block = dict(prior=prior, evaluations=records, next=state)
    if previous is not None:
        require(encoded(previous) == encoded(block), "invalid checkpoint or fitness changed")
    return block


def _pilot(batch, seed, size, n, every, prior):
    """All pilot generations and all 385 codes must agree, even following restart."""
    state = evolution.start(seed, size)
    for _ in range(n):
        state = evolution.advance(state, batch.preflight(state["population"]))
    return state


def fit(folder, out, split, expected, backend, *, verify=False, log=print, stop=None):
    """Run a phase. A replay can use a different backend but cannot write evidence."""
    cfg = manifest(expected, split)
    key = stamp(encoded(cfg))
    job = inputs.load(folder, split, expected=expected)
    trials = {}
    log(environment(backend))
    n, every = cfg["generations"], cfg["checkpoint_every"]
    require(n % every == 0, "incomplete checkpoint schedule")
    if stop is not None:
        require(not verify and type(stop) is int and 0 < stop < n and stop % every == 0,
                "stop at a valid early checkpoint")
    if split == "train" and not verify:
        # No training unless this *same backend* has passed the independent pilot.
        receipt = shards.load(out, "smoke", "passed-" + backend, study=pr.PLAN_HASH)
        require(receipt["source"] == cfg["source"] and receipt["backend"] == backend
                and receipt["validated"] and receipt["plan"] == pr.PLAN_HASH, "pilot mismatch")
        smoke = shards.load(out, "smoke", "finish", study=receipt["experiment"])
        require(stamp(encoded(smoke)) == receipt["result"], "pilot results changed")
    started = perf_counter()
    for prior in cfg["priors"]:
        batch = arrays.Batch(inputs.cases(job, prior), backend)
        trials[prior] = []
        for seed in cfg["seeds"]:
            state = evolution.start(seed, cfg["population"])
            if split == "smoke":
                reference = _pilot(batch, seed, cfg["population"], n, every, prior)
            else:
                batch.preflight(state["population"][:8])
            history = []
            for end in range(every, n + 1, every):
                name = run_key(prior, seed, end)
                existing = shards.exists(out, split, name, study=key)
                if verify and not existing:
                    raise ValueError("missing checkpoint: " + name)
                previous = shards.load(out, split, name, study=key) if existing else None
                block = _continue(batch, state, every, prior, previous)
                if not existing:
                    shards.save(out, split, name, block, study=key)
                restored = shards.load(out, split, name, study=key)
                require(encoded(restored) == encoded(block), "checkpoint failed to reload")
                state = restored["next"]
                evolution.validate(state)
                history.append(stamp(encoded(restored)))
                log(f"{split} {prior} seed={seed} {end}/{n} "
                    f"mean={state['score']/len(batch.cases)/pr.plan()['fitness_scale']:.6f} "
                    f"{'replay' if existing else 'new'} t={perf_counter()-started:.2f}s")
                if stop == end:
                    return None
            if split == "smoke":
                require(state == reference, "restart changed pilot")
            trials[prior].append(dict(seed=seed, genes=state["best"], train_score=state["score"],
                                      checkpoints=history))
    final = dict(manifest=cfg, winners=trials)
    if not verify:
        shards.save(out, split, "finish", final, study=key)
    saved = shards.load(out, split, "finish", study=key)
    require(saved == final, "final differs from replay")
    result = stamp(encoded(saved))
    if split == "smoke" and not verify:
        receipt = dict(plan=pr.PLAN_HASH, source=cfg["source"], backend=backend, experiment=key,
                       validated=True, result=result)
        shards.save(out, split, "passed-" + backend, receipt, study=pr.PLAN_HASH)
    log(f"{split} verified {result}")
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=("smoke", "train"), required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--backend", choices=("python", "numpy", "cuda", "torch-cpu"), required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--stop", type=int)
    args = ap.parse_args()
    fit(**vars(args), log=lambda msg: print(msg, flush=True))


if __name__ == "__main__":
    main()
