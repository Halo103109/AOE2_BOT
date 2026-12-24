"""Explicit off-line fitting and resumable, pickle-free checkpoints.

This module has no execution at import. A fit works on one fixed dataset.
PPO can only consume data sampled by its exact initial actor. Running another
update with the new actor requires regenerating trajectories.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from random import Random

import torch

from . import comparison, integrity
from .data import validate as validate_data
from .networks import Networks
from .rich import Structured, vocabulary, SCHEMA as RICH
from .predict import validate
from .shards import batches, dataset_id
from .protocol import digest, fingerprint, require

PART = dict(clone='actor', ppo='actor', value='reference', q='intervention')
CHECKPOINT = 'ab.loop.fit.v2'


class InsufficientSupport(ValueError):
    """Valid records, but the requested estimator cannot learn from them."""


def _support(ok, message):
    if not ok:
        raise InsufficientSupport(message)


def support_q(counts, split, settings):
    """The Q admission shared with the read-only forecast and the head exchange."""
    reasons = comparison.holds(counts, split, min_families=settings.min_families,
                               max_censored=settings.max_censored)
    _support(not reasons, '; '.join(f'{comparison.MESSAGES[r]} in {split}' for r in reasons))


@dataclass(frozen=True)
class Fit:
    epochs: int
    batch: int
    seed: int
    width: int = 64
    lr: float = .0003
    clip: float = .2
    entropy: float = .01
    critic: float = .5
    norm: float = 1.
    max_kl: float = .03
    max_censored: float = .1
    min_families: int = 2
    device: str = 'cpu'
    architecture: str = 'structured'

    def __post_init__(self):
        require(all(type(n) is int and n > 0 for n in (self.epochs, self.batch, self.min_families))
                and type(self.seed) is int and 0 <= self.seed < 2**63
                and type(self.width) is int and 2 <= self.width <= 512, 'invalid size or seed')
        require(self.architecture in ('structured', 'summary') and
                (self.architecture != 'structured' or 8 <= self.width <= 256), 'invalid architecture')
        require(self.device in ('cpu', 'cuda') and 0 < self.lr <= 1 and 0 < self.clip < 1
                and min(self.entropy, self.critic) >= 0 and self.norm > 0 and self.max_kl > 0
                and 0 <= self.max_censored <= 1 and all(isfinite(v) for v in (
                    self.norm, self.entropy, self.critic, self.max_kl)), 'invalid optimizer settings')


def _parts(model, phase):
    # The separate structured critic is not part of imitation loss. AdamW
    # creates no moments for grad=None, so don't expect them on clone resume.
    head = getattr(model, PART[phase])
    return [v for k, v in head.named_parameters() if phase != 'clone' or not k.startswith('baseline.')]


def _dump_optimizer(opt, params):
    out = []
    for p in params:
        state = opt.state.get(p, {})
        out.append({name: t.detach().cpu().tolist() for name, t in state.items()})
    return out


def _restore_optimizer(opt, params, rows, updates):
    require(len(params) == len(rows), 'optimizer length')
    for p, row in zip(params, rows, strict=True):
        if not updates:
            require(row == {}, 'unexpected optimizer state')
            continue
        require(set(row) == {'step', 'exp_avg', 'exp_avg_sq'} and row['step'] == updates,
                'bad AdamW counter')
        state = {'step': torch.tensor(float(updates), dtype=torch.float32, device='cpu')}
        for k in ('exp_avg', 'exp_avg_sq'):
            a = torch.tensor(row[k], device=p.device, dtype=p.dtype)
            require(a.shape == p.shape and bool(torch.isfinite(a).all())
                    and (k != 'exp_avg_sq' or bool((a >= 0).all())), 'bad AdamW moment')
            state[k] = a
        opt.state[p] = state


def _normalized(rows, offsets=None):
    """Center once. A leave-family-out zero must remain zero after scaling."""
    def raw(r):
        if offsets is None:
            return r['advantage']
        require(r['match'] in offsets and abs(r['value']) <= 1e-7, 'invalid first-update baseline')
        return r['advantage'] - offsets[r['match']]

    mass = total = squares = 0.
    for r in rows:
        w, a = r['weight'], raw(r)
        mass += w
        total += w*a
        squares += w*a*a
    mu = total/mass if offsets is None else 0.
    var = squares/mass - mu*mu
    require(isfinite(var), 'invalid advantage')
    _support(var > 1.e-12, 'constant advantage, review terminal coverage')
    class Normalized:
        def __iter__(self):
            return self.stream()

        def stream(self, rng=None):
            source = rows.stream(rng) if hasattr(rows, 'stream') else iter(rows)
            for r in source:
                yield dict(r, advantage=(raw(r)-mu)/sqrt(var))

        def __len__(self):
            return len(rows)
    return Normalized()


def _ppo_check(net, rows, device, size, *, origin):
    """Check all propensities. Forced moves never dilute the decision KL."""
    estimates = mass = 0.
    with torch.no_grad():
        for b in batches(rows, size):

            def col(name, dtype=torch.float32):
                return torch.tensor([r[name] for r in b], device=device, dtype=dtype)

            out = net.outputs(b, 'ppo')
            logp = out['logits'].log_softmax(-1)
            new = logp.gather(1, col('action', torch.long)[:, None]).squeeze(1)
            log_ratio = new-col('probability').log()
            before = torch.tensor([r['distribution']+[0.]*(logp.size(1)-len(r['distribution'])) for r in b],
                                  dtype=logp.dtype, device=device)
            if origin:
                require(bool((log_ratio.abs() <= 1.e-4).all())
                        and torch.allclose(logp.exp(), before, atol=1.e-5, rtol=1.e-5)
                        and torch.allclose(out['critic'], col('value'), atol=1.e-5, rtol=1.e-5),
                        'behavior does not reproduce sampling probabilities or critic')
            w = col('weight') * torch.isfinite(logp).sum(1).gt(1)
            kl = torch.where(before > 0., before*(before.log()-logp), 0.).sum(1)
            estimates += (kl*w).sum().item()
            mass += w.sum().item()
    require(mass > 0 and isfinite(estimates), 'invalid policy shift')
    return max(0., estimates/mass)


def protocol(data, settings, initial):
    """Freeze all choices that affect the gradient path, including input bytes."""
    return dict(schema=CHECKPOINT, data=dataset_id(data), phase=data['task'],
                settings=asdict(settings), torch=str(torch.__version__),
                initial=digest(initial) if initial is not None else None)


def prepare(data, settings, initial=None, *, games=None):
    """Validate the training boundary. Does not allocate an optimizer or fit.

    games are the summaries behind an in-memory Q set. A sharded one reads its own.
    """
    counts = validate_data(data, for_fit=True)
    task = data['task']
    if task == 'q':
        support_q(counts, data['split'], settings)
    _support(counts['families'] >= settings.min_families, 'too few independent openings')
    # Imitation learns recorded orders, which exist whether or not the match
    # ended. Its censoring stays in counts. Every outcome label needs coverage.
    _support(task == 'clone' or counts['censored'] <= settings.max_censored*counts['episodes'],
            'insufficient terminal coverage')
    if task == 'q':
        integrity.admit(data, games)
    if initial is not None:
        validate(initial)
        require(initial['width'] == settings.width and initial['reference'] == data['reference']
                and (initial['schema'] == RICH) == (settings.architecture == 'structured'),
                'incompatible warm start')
    if task == 'ppo':
        require(initial is not None and digest(initial) == data['behavior']
                and 'clone' in initial['phases'], 'PPO requires the exact sampled imitation lineage')
        _support(any(sum(r['mask']) > 1 for r in data['rows']), 'no controllable action')
        _support(len({a['target'] for a in data['audits']} - {'unresolved'}) > 1,
                 'on-policy results do not separate outcomes')
    if task == 'value':
        _support(len({a['target'] for a in data['audits']} - {'unresolved'}) > 1,
                'value labels do not separate outcomes')
    if task == 'clone':
        _support(any(sum(r['mask']) > 1 and r['expert'] != 0 for r in data['rows']),
                'no actionable demonstration')
    if settings.device == 'cuda':
        require(torch.cuda.is_available(), 'CUDA requested but unavailable')
    return counts


def _fresh_start(data, settings, rows, factory):
    """Identical deterministic initialization for fitting and read-only verification."""
    args = [vocabulary(rows)] if factory is Structured else []
    fresh = factory(settings.width, *args, seed=settings.seed)
    if data['task'] == 'clone':
        # No artificial advantage variance from a randomly initialized
        # critic. For the first full-return update the baseline is zero.
        with torch.no_grad():
            layer = fresh.actor.baseline if factory is Structured else fresh.actor[-1]
            layer.weight[-1].zero_()
            layer.bias[-1].zero_()
    return fresh.export(data['reference'])


def _resume_identity(data, settings, rows, plan, counts, start, phases, temperature, offset, resume):
    """The ordinary fit resume checks, with no optimizer or update step."""
    task = data['task']
    require(resume['plan'] == plan and resume['counts'] == counts, 'different fit protocol')
    begin = resume['epoch']
    updates = resume['updates']
    curve = deepcopy(resume['curve'])
    require(type(begin) is int and 0 < begin <= settings.epochs and len(curve) == begin
            and updates == offset+begin*((len(rows)+settings.batch-1)//settings.batch)
            and resume['model']['reference'] == data['reference']
            and resume['model']['width'] == settings.width and resume['model']['temperature'] == temperature
            and resume['model']['phases'] == sorted(phases), 'invalid continuation')
    validate(resume['model'])
    for k, value in start['tensors'].items():
        if not k.startswith(PART[task]+'.'):
            require(value == resume['model']['tensors'][k], 'unrelated weights changed')
    return begin, updates, curve


def verify_completed_clone(data, settings, final, resume, source):
    """Authenticate an existing completed clone without fitting or writing.

    The normal fit would validate the latest resume against a deterministic
    start and would publish that exact checkpoint as final and then model.
    A published gate must satisfy the same identity checks, never invoke
    fitting to fill in missing evidence. Clone cannot stop early on PPO KL.
    """
    require(data['task'] == 'clone' and isinstance(final, dict) and isinstance(resume, dict),
            'invalid published clone fit record')
    require(digest(final) == digest(resume), 'mismatched immutable final checkpoint')
    require(digest(final['model']) == digest(source), 'mismatched published final model')
    counts = prepare(data, settings)
    plan = protocol(data, settings, None)
    factory = Structured if settings.architecture == 'structured' else Networks
    rows = data['rows']
    start = _fresh_start(data, settings, rows, factory)
    phases = set(start['phases']) | {'clone'}
    begin, _, _ = _resume_identity(data, settings, rows, plan, counts, start, phases,
                                   start['temperature'], 0, resume)
    require(begin == settings.epochs and resume.get('finished') is True
            and resume.get('kl_stop') is False, 'published clone checkpoint not finished')


def fit(data, settings, *, initial=None, previous=None, resume=None, checkpoint=None, offsets=None,
        games=None):
    """Optimize a single phase, yielding a recoverable state after each epoch."""
    counts = prepare(data, settings, initial, games=games)
    plan = protocol(data, settings, initial)
    task = data['task']
    offset = 0
    if previous is not None:
        require(task == 'ppo' and previous['plan']['phase'] == 'ppo' and previous['finished']
                and digest(previous['model']) == data['behavior']
                and previous['plan']['data'] != plan['data'], 'stale optimizer or reused trajectories')
        offset = previous['updates']
        plan['prior_update'] = digest(previous)
    if offsets is not None:
        require(task == 'ppo' and previous is None
                and all(a['gamma'] == a['lam'] == 1 for a in data['audits'])
                and set(offsets) == {a['match'] for a in data['audits'] if a['target'] != 'unresolved'},
                'offsets require initial undiscounted on-policy batch')
    rows = _normalized(data['rows'], offsets) if task == 'ppo' else data['rows']
    factory = Structured if settings.architecture == 'structured' else Networks
    if initial is not None:
        start = initial
    else:
        start = _fresh_start(data, settings, rows, factory)
    phases = set(start['phases']) | {task}
    temperature = 1. if task == 'value' else start['temperature']
    curve, updates, begin = [], offset, 0
    if task == 'ppo':
        behavior = factory.restore(start).to(settings.device)
        _ppo_check(behavior, rows, settings.device, settings.batch, origin=True)
        del behavior
    if resume is not None:
        begin, updates, curve = _resume_identity(data, settings, rows, plan, counts, start,
                                                  phases, temperature, offset, resume)
        if resume['finished']:
            return resume
        require(begin < settings.epochs, 'resume past final epoch')
    model = factory.restore(start if resume is None else resume['model']).to(settings.device)
    params = _parts(model, task)
    opt = torch.optim.AdamW(params, lr=settings.lr, foreach=False)
    if resume is not None:
        _restore_optimizer(opt, params, resume['optimizer'], updates)
    elif previous is not None:
        _restore_optimizer(opt, params, previous['optimizer'], updates)
    for epoch in range(begin+1, settings.epochs+1):
        rng = Random(digest([settings.seed, task, epoch]))
        loss_sum = norm_max = 0.
        for batch in batches(rows, settings.batch, rng):
            opt.zero_grad(set_to_none=True)
            loss = model.objective(task, batch, epsilon=settings.clip, entropy=settings.entropy,
                                   critic=settings.critic)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, settings.norm, error_if_nonfinite=True)
            opt.step()
            updates += 1
            loss_sum += loss.detach().item()*len(batch)
            norm_max = max(norm_max, norm.item())
        kl = _ppo_check(model, rows, settings.device, settings.batch, origin=False) if task == 'ppo' else None
        stop = kl is not None and kl > settings.max_kl
        curve.append(dict(epoch=epoch, updates=updates, loss=loss_sum/len(rows),
                          grad_norm_max=norm_max, decision_kl=kl))
        exported = model.export(data['reference'], phases=phases, temperature=temperature)
        validate(exported)
        state = dict(plan=plan, counts=counts, epoch=epoch, updates=updates, curve=list(curve),
                     model=exported, optimizer=_dump_optimizer(opt, params),
                     finished=epoch == settings.epochs or stop, kl_stop=stop)
        if checkpoint is not None:
            checkpoint(state)
        if state['finished']:
            return state
    raise AssertionError('missing final checkpoint')


def combine(policy, value, q):
    """Assemble disjoint modules. Never average unrelated models or critics."""
    for m in (policy, value, q):
        validate(m)
    require(len({(m['reference'], m['width'], m['schema']) for m in (policy, value, q)}) == 1
            and fingerprint(policy['reference']), 'incompatible head provenance')
    require('clone' in policy['phases'] and 'value' in value['phases'] and 'q' in q['phases'],
            'untrained component')
    out = deepcopy(policy)
    out.update(temperature=value['temperature'],
               phases=sorted(set(policy['phases']).intersection({'clone', 'ppo'}) | {'value', 'q'}))
    for prefix, src in (('reference.', value), ('intervention.', q)):
        if out['schema'] == RICH:
            key = prefix[:-1]
            out['vocab'][key] = deepcopy(src['vocab'][key])
        for k, v in src['tensors'].items():
            if k.startswith(prefix):
                out['tensors'][k] = deepcopy(v)
    validate(out)
    return out
