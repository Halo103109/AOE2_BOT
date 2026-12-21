"""Fit independent masked MLPs on one CUDA device. Inputs are precommitted public panels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sys
import time

from . import batch_data as bd, oracle, student

NAMES = ("w1", "b1", "w2", "b2")
STATES = ("p", "m", "v")
ROOT = bd.HERE
OUT = ROOT / "results"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def put(path, data):
    """Atomic on the runtime disk, no code- or pickle-loading checkpoints."""
    payload = bd.raw(data)
    buf = path.with_suffix(path.suffix + ".tmp")
    buf.write_bytes(gzip.compress(payload, compresslevel=2, mtime=0) if path.suffix == ".gz" else payload)
    buf.replace(path)


def read(path):
    b = path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix == ".gz" else b)


def connect():
    global torch, np
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import numpy as np
    import torch
    bd.require(torch.cuda.is_available(), "This experiment requires a CUDA device.")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    return dict(device=torch.cuda.get_device_name(0), memory=torch.cuda.get_device_properties(0).total_memory,
                cuda=torch.version.cuda, torch=str(torch.__version__), numpy=np.__version__,
                python=sys.version.split()[0])


def upload(values, dtype=None):
    return torch.as_tensor(values, dtype=dtype or torch.float64, device="cuda:0")


def unpad(topic, p, params, index):
    f, a = len(p["features"]), len(p["actions"])
    core = {name: p[name] for name in ("actions", "features", "mean", "scale")}
    model = dict(core, schema=student.SCHEMA, topic=topic,
                 w1=params["w1"][index, :, :f].tolist(), b1=params["b1"][index].tolist(),
                 w2=params["w2"][index, :a, :].tolist(), b2=params["b2"][index, :a].tolist())
    student.check(model)
    return model


def normalized(p, split):
    d = p[split]
    matrix = (np.asarray(d["x"], dtype="float64") - p["mean"]) / p["scale"]
    return matrix, np.array(d["y"], dtype="int64"), np.array(d["mask"], dtype="int64")


class Arena:
    """One immutable training table per skill. No state shared between learner slices."""

    def __init__(self, panels, cfg):
        self.cfg = cfg
        self.data = panels["topics"]
        self.jobs = [(t, s) for t in cfg["topics"] for s in cfg["seeds"]]
        self.width = max(len(p["features"]) for p in self.data.values())
        self.actions = max(len(p["actions"]) for p in self.data.values())
        self.bits = upload([1 << a for a in range(self.actions)], torch.long)
        self.samples = self._samples()
        self.train = self._padded("train")
        self.validation = self._padded("validation")

    @staticmethod
    def _rng(name, seed, purpose):
        key = int(bd.digest(["parallel-imitation", name, seed, purpose])[:16], 16)
        return np.random.Generator(np.random.PCG64(key))

    def _samples(self):
        cfg = self.cfg
        draws = []
        for t, seed in self.jobs:
            data = self.data[t]["train"]
            weight = bd.probabilities(data, cfg["max_group_reweight"])
            rng = self._rng(t, seed, "indices")
            draws.append(rng.choice(len(weight), (cfg["steps"], cfg["batch"]), p=weight))
        return upload(np.stack(draws), torch.long)

    def _padded(self, split):
        shape = (len(self.jobs), max(len(p[split]["y"]) for p in self.data.values()))
        x = np.zeros((*shape, self.width), dtype=np.float64)
        y = np.zeros(shape, dtype=np.int64)
        m = np.ones(shape, dtype=np.int64)
        for j, (name, _) in enumerate(self.jobs):
            features, labels, masks = normalized(self.data[name], split)
            n, d = features.shape
            x[j, :n, :d] = features
            y[j, :n] = labels
            m[j, :n] = masks
        return upload(x), upload(y, torch.long), upload(m, torch.long)

    def initial(self, ids):
        h = self.cfg["hidden"]
        shape = (len(ids), h)
        w1, w2 = np.zeros((*shape, self.width)), np.zeros((len(ids), self.actions, h))
        for j, i in enumerate(ids):
            name, seed = self.jobs[i]
            p = self.data[name]
            f, a = len(p["features"]), len(p["actions"])
            rng = self._rng(name, seed, "init")
            w1[j, :, :f] = rng.normal(0, (2/f)**0.5, (h, f))
            w2[j, :a] = rng.normal(0, h**-0.5, (a, h))
        params = dict(w1=upload(w1), b1=upload(np.zeros(shape)), w2=upload(w2),
                      b2=upload(np.zeros((len(ids), self.actions))))
        return dict(step=0, p={k: v.requires_grad_(True) for k, v in params.items()},
                    m={k: torch.zeros_like(v) for k, v in params.items()},
                    v={k: torch.zeros_like(v) for k, v in params.items()}, history=[], best={})

    def forward(self, state, x, y, mask):
        p = state["p"]
        z = torch.bmm(x, p["w1"].transpose(1, 2)) + p["b1"][:, None, :]
        logits = torch.bmm(z.relu(), p["w2"].transpose(1, 2)) + p["b2"][:, None, :]
        legal = (mask[:, :, None] & self.bits) != 0
        logits = logits.masked_fill(~legal, -torch.inf)
        losses = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        return losses.view_as(y), logits

    def update(self, state, ids, target):
        cfg = self.cfg
        a, b = cfg["betas"]
        lanes = upload(ids, torch.long)
        bd.require(state["step"] < target <= cfg["steps"], "wrong step range")
        for step in range(state["step"] + 1, target + 1):
            ix = self.samples[lanes, step-1]
            batch = [table[lanes[:, None], ix] for table in self.train]
            loss, _ = self.forward(state, *batch)
            means = loss.mean(1)
            # Sum separate objectives. Averaging across lanes would change the gradients.
            means.sum().backward()
            with torch.no_grad():
                for k, p in state["p"].items():
                    g = p.grad
                    m, v = state["m"][k], state["v"][k]
                    m.mul_(a).add_(g, alpha=1-a)
                    v.mul_(b).addcmul_(g, g, value=1-b)
                    denom = (v / (1 - b**step)).sqrt().add_(cfg["epsilon"])
                    p.addcdiv_(m, denom, value=-cfg["learning_rate"] / (1-a**step))
                    p.grad = None
            state["step"] = step
        bd.require(torch.isfinite(means).all().item(), "non-finite loss")
        return means.detach().tolist()

    def validate(self, state, train_loss):
        with torch.no_grad():
            losses, logits = self.forward(state, *self.validation)
            decisions = logits.argmax(2).tolist()
            costs = losses.tolist()
        summary = []
        for i, (topic, seed) in enumerate(self.jobs):
            p = self.data[topic]
            split = p["validation"]
            count = len(split["y"])
            score = bd.scores(split, decisions[i][:count], costs[i][:count], self.cfg["min_recall_support"])
            rec = dict(score, topic=topic, seed=seed, step=state["step"], train_loss=train_loss[i])
            summary.append(rec)
            key = f"{topic}-{seed}"
            best = state["best"].get(key)
            if not best or bd.rank(rec) > bd.rank(best["score"]):
                model = unpad(topic, p, state["p"], i)
                state["best"][key] = dict(score=rec, model=model, choices=decisions[i][:count])
        state["history"].append(summary)
        return summary

    def independent_check(self):
        """Compare autodiff with an independent scalar implementation, one job per topic."""
        ids = [self.jobs.index((name, self.cfg["seeds"][0])) for name in self.cfg["topics"]]
        lanes = upload(ids, torch.long)
        state = self.initial(ids)
        loss, _ = self.forward(state, *(data[lanes, :7] for data in self.train))
        loss.mean(1).sum().backward()
        results = {}
        for j, index in enumerate(ids):
            topic = self.jobs[index][0]
            p = self.data[topic]
            model = unpad(topic, p, state["p"], j)
            d = p["train"]
            rows = [dict(topic=topic, group=f"local:{d['groups'][i]}",
                         x=dict(zip(p["features"], d["x"][i], strict=True)),
                         legal=[a for k, a in enumerate(p["actions"]) if d["mask"][i] & (1 << k)],
                         label=p["actions"][d["y"][i]]) for i in range(7)]
            truth = oracle.evaluate(model, rows)
            errors = [abs(truth["loss"] - loss[j].mean().item())]
            for name in NAMES:
                ref = np.asarray(truth["gradient"][name])
                actual = state["p"][name].grad[j].cpu().numpy()
                sl = tuple(slice(n) for n in ref.shape)
                errors.append(float(np.max(abs(actual[sl] - ref))))
            bd.require(all(np.isfinite(errors)) and max(errors) <= self.cfg["numerical_tolerance"],
                       f"reference failed for {topic}: {errors}")
            results[topic] = max(errors)
        return results


def save(path, state, identity):
    checkpoint = dict(identity=identity, step=state["step"], history=state["history"], best=state["best"])
    for block in STATES:
        checkpoint[block] = {k: a.detach().tolist() for k, a in state[block].items()}
    put(path, dict(data=checkpoint, digest=bd.digest(checkpoint)))


def restore(path, arena, identity, ids):
    payload = read(path)
    d = payload["data"]
    bd.require(payload["digest"] == bd.digest(d) and d["identity"] == identity,
               "checkpoint was damaged or used incompatible inputs, code, or runtime")
    state = arena.initial(ids)
    with torch.no_grad():
        for block in STATES:
            for k, p in state[block].items():
                loaded = upload(d[block][k])
                bd.require(loaded.shape == p.shape and torch.isfinite(loaded).all().item(),
                           "invalid checkpoint state")
                p.copy_(loaded)
    state.update(step=d["step"], history=d["history"], best=d["best"])
    return state


def compare(left, right, rows):
    return max((left[b][k][rows].detach() - right[b][k].detach()).abs().max().item()
               for b in STATES for k in NAMES)


def pilot(arena, identity):
    cfg = arena.cfg
    ids = list(range(len(arena.jobs)))
    checks = arena.independent_check()
    n = cfg["pilot_steps"]
    torch.cuda.reset_peak_memory_stats()
    state = arena.initial(ids)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    costs = arena.update(state, ids, n)
    torch.cuda.synchronize()
    parallel_s = time.perf_counter()-t0
    serial = []
    t0 = time.perf_counter()
    for i in ids:
        single = arena.initial([i])
        arena.update(single, [i], n)
        serial.append(compare(state, single, slice(i, i+1)))
    serial_s = time.perf_counter()-t0
    bd.require(all(v <= cfg["numerical_tolerance"] for v in serial), f"serial mismatch {serial}")
    piece = arena.initial(ids)
    arena.update(piece, ids, cfg["restart_step"])
    path = OUT / "pilot-state.json.gz"
    save(path, piece, identity)
    resumed = restore(path, arena, identity, ids)
    arena.update(resumed, ids, n)
    gap = compare(state, resumed, slice(None))
    bd.require(gap == 0, f"inexact restart {gap}")
    report = arena.validate(state, costs)
    data = dict(identity=identity, time=utc(), jobs=len(ids), steps=n, serial_max=max(serial),
                serial_seconds=serial_s, parallel_seconds=parallel_s, restart_max=gap, oracle=checks,
                peak_bytes=torch.cuda.max_memory_allocated(), validation=report)
    put(OUT / "pilot.json", data)
    print(f"pilot OK jobs={len(ids)} steps={n} oracle={max(checks.values()):.2g} "
          f"serial_max={max(serial):.2g} restart={gap} serial_s={serial_s:.3f} "
          f"parallel_s={parallel_s:.3f} peak_MiB={data['peak_bytes']/2**20:.1f}", flush=True)


def train(arena, identity):
    cfg = arena.cfg
    proof = read(OUT / "pilot.json")
    bd.require(proof["identity"] == identity and proof["restart_max"] == 0 and
               proof["serial_max"] <= cfg["numerical_tolerance"] and proof["steps"] == cfg["pilot_steps"]
               and max(proof["oracle"].values()) <= cfg["numerical_tolerance"], "pilot required")
    ids = list(range(len(arena.jobs)))
    path = OUT / "checkpoint.json.gz"
    if path.exists():
        state = restore(path, arena, identity, ids)
    else:
        state = arena.initial(ids)
    steps = cfg["steps"]
    start = state["step"]
    bd.require(start % cfg["checkpoint"] == 0 and 0 <= start <= steps
               and len(state["history"]) * cfg["interval"] == start, "incompatible step")
    print(f"formal start step={start}/{steps} jobs={len(ids)} device={identity['device']}", flush=True)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(start + cfg["interval"], steps+1, cfg["interval"]):
        costs = arena.update(state, ids, step)
        summary = arena.validate(state, costs)
        if step % cfg["checkpoint"] == 0:
            save(path, state, identity)
        elapsed = time.perf_counter()-t0
        eta = elapsed / (step-start) * (steps-step)
        acc = {t: max(s["group_accuracy"] for s in summary if s["topic"] == t) for t in cfg["topics"]}
        now = utc()
        put(OUT / "progress.json", dict(time=now, step=step, target=steps, current=summary,
                                        elapsed=elapsed, eta=eta, peak=torch.cuda.max_memory_allocated()))
        print(now, f"step={step}/{steps} loss={sum(costs)/len(ids):.5f}",
              " ".join(f"{t}={v:.4f}" for t, v in acc.items()), f"eta_s={eta:.1f}", flush=True)
    restored = restore(path, arena, identity, ids)
    bd.require(compare(state, restored, slice(None)) == 0 and restored["best"] == state["best"] and
               restored["history"] == state["history"], "final checkpoint reload mismatch")
    selected = {name: max((k for k, v in state["best"].items() if v["score"]["topic"] == name),
                          key=lambda k: bd.rank(state["best"][k]["score"])) for name in cfg["topics"]}
    result = dict(identity=identity, time=utc(), step=steps, start=start,
                  elapsed=time.perf_counter()-t0, selected=selected, best=state["best"],
                  history=state["history"], peak=torch.cuda.max_memory_allocated(),
                  checkpoint=bd.sha256(path.read_bytes()).hexdigest(), pilot=bd.digest(proof))
    put(OUT / "models.json.gz", result)
    print(f"completed jobs={len(ids)} selected={selected} elapsed={result['elapsed']:.2f}s", flush=True)


def main():
    from .parcel import fingerprint
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "train"))
    args = parser.parse_args()
    cfg = bd.plan()
    panel = read(ROOT / "input" / "panels.json")
    bd.require(panel["plan"] == bd.digest(cfg), "mismatched plan")
    identity = dict(connect(), source=fingerprint(), plan=panel["plan"], data=bd.digest(panel))
    print(utc(), identity, flush=True)
    arena = Arena(panel, cfg)
    OUT.mkdir(exist_ok=True)
    (pilot if args.stage == "pilot" else train)(arena, identity)


if __name__ == "__main__":
    main()
