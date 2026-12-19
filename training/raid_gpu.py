"""Colab CUDA experiment. All encounters and rewards are synthetic."""
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch import nn


VERSION = "raid-v1"
MIXED = "raid-v2"
CAPS = (16, 24, 32, 64)
WAIT = list(range(0, 20, 2))
FEATURES = ["enemy_eta_s", "return_s", "narrow", "engaged", "workers",
            "spear_pressure", "gold_urgency", "home_exposure"]


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sample(n, rng, shift=False):
    """Features available to the policy. Reserve narrow + engaged for stress testing."""
    u = torch.rand(n, 8, generator=rng, device=rng.device)
    narrow = (u[:, 2] < 0.45).float()
    engaged = (u[:, 3] < 0.55).float() * (1 - narrow)
    if shift:
        narrow = torch.ones_like(narrow)
        engaged = torch.ones_like(engaged)
    return torch.stack((18 + u[:, 0]*37, 12 + u[:, 1]*22, narrow, engaged,
                        2 + (u[:, 4]*11).floor(), u[:, 5], u[:, 6], u[:, 7]), 1)


def returns(x, waits, rng, draws=4, caps=None):
    """[batch, actions] expected utility estimate. Same shocks across evaluation arms."""
    eta, road, narrow, engaged, workers, spears, urgency, exposed = (
        v[:, None, None] for v in x.unbind(1))
    t = waits[:, :, None]
    z = torch.rand(4, x.shape[0], 1, draws, device=x.device, generator=rng)
    delay = (1 + 5*narrow + 3*engaged) * (0.35 + z[0])
    arrival = eta + (z[1]-0.5)*8
    late = (t + road + delay - arrival).clamp(min=0)
    # Stratify the unobserved duration of damage across draws. Every action
    # receives identical shocks, and no horizon is exposed to the agent.
    late = late.clamp(max=16) if caps is None else torch.minimum(late, caps)
    blocked = (z[2] < (0.04 + 0.5*narrow*spears)).float()
    lost = (z[3] < (t/18)*spears*(0.25 + 0.3*engaged + 0.3*blocked)).float()
    denial = workers * (t - 0.023*t*t) / 110
    losses = lost*0.9 + t*spears*0.012
    damage = late * (0.035 + 0.07*urgency + 0.06*exposed)
    return (denial - losses - damage).mean(-1)


class RaidQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([55., 34., 1., 1., 12., 1., 1., 1.]))
        self.net = nn.Sequential(nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 128),
                                 nn.SiLU(), nn.Linear(128, len(WAIT)))

    def forward(self, x):
        return self.net(x / self.scale)


@torch.no_grad()
def evaluation_set(seed, n, device, shift=False, caps=None):
    rng = torch.Generator(device=device).manual_seed(seed)
    x = sample(n, rng, shift)
    waits = torch.tensor(WAIT, device=device).expand(n, -1)
    return x, returns(x, waits, rng, draws=64, caps=None if caps is None else caps.repeat(16))


@torch.no_grad()
def evaluate(model, data):
    x, payoff = data
    choice = model(x).argmax(1)
    # Travel margin heuristic with a fixed safety buffer and terrain corrections.
    safe = x[:, 0] - x[:, 1] - 2 - 5*x[:, 2] - 3*x[:, 3]
    rule = (safe / 2).floor().long().clamp(0, len(WAIT)-1)
    def score(index):
        return payoff.gather(1, index[:, None]).mean().item()
    learned, heuristic = score(choice), score(rule)
    return dict(samples=len(x), policy=learned, rule=heuristic,
                wait10=payoff[:, WAIT.index(10)].mean().item(),
                now=payoff[:, 0].mean().item(), gain=learned-heuristic,
                regret=payoff.max(1).values.mean().item()-learned)


def replace(path, value, binary=False):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if binary:
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def train(folder, steps=3000, batch=8192, seed=20261219, interval=200, resume=False, mixed=False):
    """Run a bounded contextual bandit job. Resume only from your own checkpoint."""
    if min(steps, batch, interval) <= 0:
        raise ValueError("steps, batch and interval must be positive")
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    state, ckpt, weights = root/"status.json", root/"last.pt", root/"best.pt"
    history = root/"metrics.jsonl"
    config = dict(version=VERSION, seed=seed, batch=batch, actions=WAIT, features=FEATURES)
    if mixed:
        config.update(version=MIXED, caps=list(CAPS))
    if not resume and any(p.exists() for p in (state, ckpt, weights, history)):
        raise FileExistsError("Set resume=True or choose an empty run directory")
    if resume and not (ckpt.is_file() and weights.is_file()):
        raise FileNotFoundError("Both last.pt and best.pt are required")
    report = dict(run=root.name, config=config, target=steps, step=0, source="synthetic")

    def publish(phase, **values):
        report.update(phase=phase, updated=utc(), **values)
        replace(state, report)

    publish("starting")
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime in Colab. CPU fallback disabled.")
        device = torch.device("cuda:0")
        torch.manual_seed(seed)
        torch.set_float32_matmul_precision("high")
        gpu = torch.cuda.get_device_properties(device)
        publish("initializing", torch=str(torch.__version__), gpu=gpu.name,
                cuda=torch.version.cuda, vram_mib=gpu.total_memory//2**20)
        print("AOE2", config["version"], gpu.name, "CUDA", torch.version.cuda, "PyTorch",
              torch.__version__, "run", root, flush=True)
        model = RaidQ().to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=0.002)
        rng = torch.Generator(device=device).manual_seed(seed)
        waits = torch.tensor(WAIT, device=device)
        start, best, best_step = 0, -math.inf, 0
        if resume:
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            if saved["config"] != config or saved["step"] >= steps:
                raise ValueError("Keep config unchanged and increase target beyond saved step")
            model.load_state_dict(saved["model"])
            optim.load_state_dict(saved["optimizer"])
            rng.set_state(saved["rng"])
            start, best, best_step = saved["step"], saved["best"], saved["best_step"]
            print("RESUMED", start, flush=True)
        caps = torch.tensor(CAPS, device=device, dtype=torch.float32) if mixed else None
        valid = evaluation_set(seed+1, 4096, device, caps=caps)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        began, last = time.monotonic(), start
        losses = torch.zeros((), device=device)
        publish("running", step=start, resumed_from=start)
        for step in range(start+1, steps+1):
            x = sample(batch, rng)
            q = model(x)
            # One action observed per state. Retain exploration for less frequent waits.
            explore = torch.rand(batch, device=device, generator=rng) < 0.6
            a = torch.where(explore, torch.randint(len(WAIT), (batch,), device=device,
                                                   generator=rng), q.detach().argmax(1))
            y = returns(x, waits[a, None], rng, caps=caps)
            loss = (q.gather(1, a[:, None])-y).square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses += loss.detach()
            if step % interval and step != steps and step != start+1:
                continue
            mse = losses.item() / (step-last)
            losses.zero_()
            last = step
            val = evaluate(model, valid)
            if not math.isfinite(mse) or not all(map(math.isfinite, val.values())):
                raise FloatingPointError("non-finite training metrics")
            if val["policy"] > best:
                best, best_step = val["policy"], step
                replace(weights, dict(config=config, step=step, model=model.state_dict()), True)
            replace(ckpt, dict(config=config, step=step, model=model.state_dict(),
                               optimizer=optim.state_dict(), rng=rng.get_state(),
                               best=best, best_step=best_step), True)
            elapsed = time.monotonic()-began
            rate = (step-start)/elapsed
            publish("running", step=step, examples=step*batch, loss=mse, validation=val,
                    best_step=best_step, peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                    samples_s=round(batch*rate), eta_s=round((steps-step)/rate, 1))
            with history.open("a", encoding="utf-8") as f:
                print(json.dumps(report, allow_nan=False), file=f)
            print(f"RUN {step}/{steps}  loss={mse:.5f}  val={val['policy']:.4f}  "
                  f"rule={val['rule']:.4f}  best={best_step}  "
                  f"{report['samples_s']:,} cases/s  ETA {report['eta_s']}s", flush=True)

        chosen = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(chosen["model"])
        if chosen["step"] != best_step or chosen["config"] != config:
            raise ValueError("checkpoint mismatch")
        if abs(evaluate(model, valid)["policy"]-best) > 1e-5:
            raise ValueError("best checkpoint validation mismatch")
        test = evaluate(model, evaluation_set(seed+2, 8192, device, caps=caps))
        stress = evaluate(model, evaluation_set(seed+3, 8192, device, True, caps=caps))
        publish("completed", test=test, stress=stress, checkpoint_verified=True,
                session_s=round(time.monotonic()-began, 2))
        print("TEST", json.dumps(test), flush=True)
        print("STRESS", json.dumps(stress), flush=True)
        print("COMPLETED", step, "best", best_step, "peak MiB", report["peak_mib"],
              "session seconds", report["session_s"], "checkpoint verified", flush=True)
        return report
    except BaseException as exc:
        publish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=f"{type(exc).__name__}: {str(exc)[:300]}")
        raise


def bundle(folder):
    root = Path(folder)
    archive = root.parent / (root.name + ".zip")
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        for name in ("best.pt", "last.pt", "metrics.jsonl", "status.json"):
            out.write(root/name, arcname=name)
    print("BUNDLE", archive, archive.stat().st_size, "bytes", flush=True)
    return archive
