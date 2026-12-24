"""Resumable fitting on one frozen dataset. Importing this module runs nothing."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from math import isfinite
import os
from random import Random

import torch
from torch.nn import functional as F

from training.loop.protocol import digest, require

from .contract import weights
from .inputs import VIEWS, encode, sizes
from .model import ARCHITECTURES, Referee, export, restore, tensors

CHECKPOINT = 'aoe2.referee.fit.v1'


@dataclass(frozen=True)
class Fit:
    architecture: str
    view: str
    seed: int
    epochs: int
    batch: int
    width: int = 32
    lr: float = .001
    weight_decay: float = .01
    norm: float = 1.
    every: int = 5
    device: str = 'cpu'

    def __post_init__(self):
        require(self.architecture in ARCHITECTURES and self.view in VIEWS and self.device in ('cpu', 'cuda'),
                'unknown referee variant')
        require(all(type(n) is int and n > 0 for n in (self.epochs, self.batch, self.width, self.every))
                and type(self.seed) is int and 0 <= self.seed < 2**63, 'invalid size or seed')
        require(all(isfinite(v) for v in (self.lr, self.weight_decay, self.norm)) and 0 < self.lr <= 1
                and self.weight_decay >= 0 and self.norm > 0, 'invalid optimizer settings')


def order(seed, epoch, n):
    """Batch order depends on the seed and epoch, never on the view or architecture."""
    rows = list(range(n))
    Random(digest(['referee', seed, epoch])).shuffle(rows)
    return rows


@contextmanager
def _repeatable(device):
    if device == 'cuda':
        require(torch.cuda.is_available(), 'CUDA requested but unavailable')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8', ':16:8'),
                'set CUBLAS_WORKSPACE_CONFIG=:4096:8 before a repeatable CUDA fit')
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before)


def objective(net, x, target, weight):
    # Weights average one over the whole dataset, not per batch.
    loss = (F.cross_entropy(net(x), target, reduction='none')*weight).mean()
    require(bool(torch.isfinite(loss)), 'non-finite objective')
    return loss


def _dump(opt, params):
    return [{k: t.detach().cpu().tolist() for k, t in opt.state[p].items()} for p in params]


def _load(opt, params, rows, updates):
    require(len(rows) == len(params), 'optimizer length')
    for p, row in zip(params, rows, strict=True):
        require(set(row) == {'step', 'exp_avg', 'exp_avg_sq'} and row['step'] == updates, 'bad AdamW counter')
        state = dict(step=torch.tensor(float(updates), dtype=torch.float32))
        for k in ('exp_avg', 'exp_avg_sq'):
            state[k] = torch.tensor(row[k], device=p.device, dtype=p.dtype)
            require(state[k].shape == p.shape and bool(torch.isfinite(state[k]).all()), 'bad AdamW moment')
        opt.state[p] = state


def fit(train, spec, settings, binding, *, resume=None, checkpoint=None):
    """Run a fixed number of epochs. There is no early stop, so budgets stay equal."""
    require(len(train) and bool((train.target >= 0).all()) and {r['split'] for r in train.meta} == {'train'},
            'only natural training outcomes can be fitted')
    plan = dict(schema=CHECKPOINT, settings=asdict(settings), binding=binding, spec=digest(spec),
                torch=str(torch.__version__), rows=len(train))
    n, per = len(train), (len(train)+settings.batch-1)//settings.batch
    data = tensors(encode(spec, train, settings.view), settings.device)
    target = torch.as_tensor(train.target, device=settings.device)
    weight = torch.as_tensor(weights(train.meta)*n, dtype=torch.float32, device=settings.device)
    with _repeatable(settings.device):
        net = Referee(sizes(spec), architecture=settings.architecture, width=settings.width, seed=settings.seed)
        initial = digest({k: t.tolist() for k, t in net.state_dict().items()})
        begin, curve = 0, []
        if resume is not None:
            require(resume['plan'] == plan and resume['initial'] == initial, 'different fit protocol')
            begin, curve = resume['epoch'], list(resume['curve'])
            require(type(begin) is int and 0 < begin <= settings.epochs and len(curve) == begin
                    and resume['updates'] == begin*per, 'invalid continuation')
            net = restore(resume['model'])
            if begin == settings.epochs:
                return resume
        net = net.to(settings.device).train()
        params = list(net.parameters())
        opt = torch.optim.AdamW(params, lr=settings.lr, weight_decay=settings.weight_decay, foreach=False)
        if resume is not None:
            _load(opt, params, resume['optimizer'], begin*per)
        for epoch in range(begin+1, settings.epochs+1):
            rows, total = order(settings.seed, epoch, n), 0.
            for i in range(0, n, settings.batch):
                pick = torch.as_tensor(rows[i:i+settings.batch], device=settings.device)
                opt.zero_grad(set_to_none=True)
                loss = objective(net, {k: v[pick] for k, v in data.items()}, target[pick], weight[pick])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, settings.norm, error_if_nonfinite=True)
                opt.step()
                total += loss.item()*len(pick)
            curve.append(total/n)
            if epoch % settings.every == 0 or epoch == settings.epochs:
                trained = dict(epochs=epoch, updates=epoch*per, rows=n, initial=initial)
                state = dict(plan=plan, initial=initial, epoch=epoch, updates=epoch*per, curve=list(curve),
                             optimizer=_dump(opt, params),
                             model=export(net, view=settings.view, width=settings.width, seed=settings.seed,
                                          spec=spec, binding=binding, trained=trained))
                if checkpoint is not None:
                    checkpoint(state)
    return state
