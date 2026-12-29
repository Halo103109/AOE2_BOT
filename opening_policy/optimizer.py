"""One frozen on-policy batch. No rollout, scheduler, promotion or historical model imports.

The learner consumes verified training records. It never decides whether an
external resource receipt is trustworthy. The caller supplies that verifier.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import exp, fsum, isfinite, sqrt
import sys
from types import MappingProxyType

import numpy as np

from training.loop.protocol import digest, fingerprint
from training.loop.rewards import REWARD

from . import archive
from .batch import inspect_batch
from .choice import choose, replay
from .credit import CLOCK, SCHEDULES, review
from .features import VERSION as FEATURES
from .memory import Recurrent
from .menu import check
from .network import ActorCritic

VERSION = "campaign-adam-2"
# Pre-registered numerical guard, independent of archived log-probability tolerance.
CHANGE_FLOOR = 1e-6  # strict absolute probability difference, one part per million
NUMERIC = ("float64", np.__version__, tuple(sys.version_info[:2]))


def number(x):
    return type(x) in (float, int) and isfinite(x)


@dataclass(frozen=True)
class Settings:
    epochs: int = 2
    rate: float = .0003
    beta1: float = .9
    beta2: float = .999
    adam_epsilon: float = 1e-8
    norm: float = 1.
    ppo_clip: float = .2
    entropy: float = .01
    critic: float = .5
    max_kl: float = .02
    schedule: str = CLOCK
    span: int = 64

    def __post_init__(self):
        check(all(type(k) is int and k > 0 for k in (self.epochs, self.span))
              and self.schedule in SCHEDULES
              and all(number(x) for x in (self.rate, self.beta1, self.beta2,
                      self.adam_epsilon, self.norm, self.ppo_clip, self.entropy,
                      self.critic, self.max_kl))
              and 0 < self.rate <= 1 and 0 < self.beta1 < 1 and 0 < self.beta2 < 1
              and 0 < self.ppo_clip < 1 and self.entropy >= 0
              and min(self.adam_epsilon, self.norm, self.critic, self.max_kl) > 0,
              "invalid update settings")


@dataclass(frozen=True)
class Input:
    registration: archive.Registration
    seal: archive.Seal
    qualification: str = ""  # opaque digest supplied by a separate verifier

    def __post_init__(self):
        r, s = self.registration, self.seal
        check(type(r) is archive.Registration and type(s) is archive.Seal
              and r.key == s.key and fingerprint(s.digest) and fingerprint(r.model)
              and type(s.wakes) is type(s.end_tick) is int
              and 0 < s.wakes <= s.end_tick <= r.conditions.horizon
              and s.target in ("win", "draw", "loss", "unresolved"), "invalid sealed input")


@dataclass(frozen=True)
class Contract:
    """Exactly which data and update rule the next checkpoint is allowed to use."""
    mode: str
    entries: tuple[Input, ...]
    held_out: tuple[tuple[str, str], ...]
    settings: Settings = Settings()

    def __post_init__(self):
        check(self.mode in ("fixture", "ordinary") and type(self.settings) is Settings
              and type(self.entries) is tuple and self.entries and all(type(x) is Input for x in self.entries)
              and type(self.held_out) is tuple and all(type(p) is tuple and len(p) == 2
              and all(type(x) is str and x for x in p) for p in self.held_out), "invalid contract")
        check(self.entries == tuple(sorted(self.entries, key=lambda x: x.registration.key)),
              "noncanonical sample order")
        regs = [e.registration for e in self.entries]
        check(len({r.match for r in regs}) == len(regs)
              and len({r.fixture for r in regs}) == len(regs)
              and len({(r.plan, r.model, r.exclusive, r.conditions) for r in regs}) == 1,
              "duplicate or mixed behavior")
        families = {x for x, _ in self.held_out}
        openings = {x for _, x in self.held_out}
        seen, reverse, outcomes = {}, {}, defaultdict(set)
        for e in self.entries:
            f = e.registration.fixture
            check(f.family not in families and f.opening not in openings
                  and seen.setdefault(f.family, f.opening) == f.opening
                  and reverse.setdefault(f.opening, f.family) == f.family, "partition overlap or alias")
            if e.seal.target != "unresolved":
                outcomes[f.opponent].add(e.seal.target)
        check(any(len(x) >= 2 for x in outcomes.values()), "no within-opponent contrast")
        if self.mode == "fixture":
            check(all(e.qualification == "" for e in self.entries), "mixed fixture evidence")
        else:
            known = [e.registration.fixture for e in self.entries if e.seal.target != "unresolved"]
            check(len(regs) == len(seen) == 12 and len(known) >= 11 and len(outcomes) == 2
                  and min(Counter(f.opponent for f in known).values()) >= 2
                  and all(fingerprint(e.qualification) for e in self.entries)
                  and len({e.qualification for e in self.entries}) == len(regs)
                  and all(r.generation == 1 and r.conditions.inference.startswith("sample/")
                          for r in regs), "ineligible ordinary batch")

    @property
    def behavior(self):
        return self.entries[0].registration.model

    @property
    def identity(self):
        return digest((VERSION, CHANGE_FLOOR, NUMERIC, FEATURES, REWARD, archive.VERSION, asdict(self)))

    @classmethod
    def fixtures(cls, pairs, *, held_out=(), settings=Settings()):
        entries = (Input(r, s) for r, s in pairs)
        return cls("fixture", tuple(sorted(entries, key=lambda x: x.registration.key)),
                   tuple(sorted(held_out)), settings)

    @classmethod
    def ordinary(cls, plan, pairs, *, expected, verifier, settings=Settings()):
        """Use a complete, frozen plan only. No resource verdict is inferred from files."""
        from .small_batch import FirstBatch
        check(type(plan) is FirstBatch and expected == plan.digest and callable(verifier),
              "unverified training plan")
        slots = {row.slot.fixture: row.slot for row in plan.train}
        entries = []
        for r, s in pairs:
            check(type(r) is archive.Registration and type(s) is archive.Seal
                  and r.plan == expected and r.model == plan.before and r.fixture in slots,
                  "unregistered source")
            slot = slots.pop(r.fixture)
            check(slot.conditions == r.conditions and slot.exclusive == r.exclusive,
                  "changed permissions or execution")
            entries.append(Input(r, s, verifier(r, s)))
        check(not slots, "missing training source")
        reserved = plan.exposed + tuple((d.slot.fixture.family, d.slot.fixture.opening)
                                        for d in plan.dev)
        return cls("ordinary", tuple(sorted(entries, key=lambda x: x.registration.key)),
                   tuple(sorted(set(reserved))), settings)

    def verify(self, verifier):
        if self.mode == "ordinary":
            check(callable(verifier) and all(verifier(e.registration, e.seal) == e.qualification
                  for e in self.entries), "missing or changed qualification")


def frozen(arrays, model, *, nonnegative=False):
    check(set(arrays) == set(model.weights), "optimizer parameter names")
    out = {}
    for name, w in model.weights.items():
        x = np.asarray(arrays[name])
        check(x.shape == w.shape and x.dtype.kind in "fiu" and np.isfinite(x).all()
              and (not nonnegative or (x >= 0).all()), "invalid optimizer tensor")
        out[name] = np.frombuffer(x.astype("<f8").tobytes(), dtype="<f8").reshape(w.shape)
    return MappingProxyType(out)


def rebuild(model, arrays):
    arrays = dict(arrays)
    recurrent = type(model) is Recurrent
    gate = arrays.pop("gru") if recurrent else None
    base = ActorCritic(model.width, arrays)
    return Recurrent(base, gate) if recurrent else base


def model_ok(model):
    check(type(model) in (ActorCritic, Recurrent) and sha256(model.export()).hexdigest()
          == model.version, "invalid checkpoint model")


@dataclass(frozen=True)
class Shift:
    """Only reachable multi-option prefixes. Counts are per visit, not unique maps."""
    choices: int
    kl: float  # archived behavior against C, retained for the original safety check
    replay_kl: float  # freshly scored B against C on the same device
    clip_fraction: float
    max_probability_change: float
    mean_probability_change: float
    compared_probabilities: int
    choice_prefixes: int
    changed_prefixes: int
    changed_wakes: int

    def validate_shift(self, limit):
        check(all(type(n) is int for n in (self.choices, self.compared_probabilities,
                  self.choice_prefixes, self.changed_prefixes, self.changed_wakes))
              and 0 < self.changed_wakes <= self.choices <= self.choice_prefixes
              and self.changed_wakes <= self.changed_prefixes <= self.choice_prefixes
              and self.choices - self.changed_wakes <= self.choice_prefixes - self.changed_prefixes
              and 2 * self.choice_prefixes <= self.compared_probabilities
              and all(number(x) for x in (self.kl, self.replay_kl, self.clip_fraction,
                      self.max_probability_change, self.mean_probability_change))
              and 0 <= self.kl <= limit and 0 <= self.replay_kl <= limit
              and 0 <= self.clip_fraction <= 1
              and CHANGE_FLOOR < self.max_probability_change <= 1
              and 0 < self.mean_probability_change <= self.max_probability_change,
              "invalid probability shift")


class NoPolicyChange(ValueError):
    """Diagnostics for a rejected update. No candidate or optimizer state is returned."""
    def __init__(self, shift):
        self.shift = shift
        super().__init__(f"no policy shift above {CHANGE_FLOOR:g}: "
                         f"max={shift.max_probability_change:g} mean={shift.mean_probability_change:g} "
                         f"changed={shift.changed_wakes}/{shift.choices}")


@dataclass(frozen=True)
class Report(Shift):
    epoch: int
    before: str
    after: str
    loss: float
    norm: float
    scale: float
    actor_delta: float
    critic_delta: float
    memory_delta: float
    wakes: int
    unresolved: int


@dataclass(frozen=True, eq=False)
class State:
    contract: Contract
    behavior: ActorCritic | Recurrent
    candidate: ActorCritic | Recurrent
    first: object
    second: object
    history: tuple[Report, ...]
    parent: str

    @property
    def epoch(self):
        return len(self.history)

    @property
    def complete(self):
        return self.epoch == self.contract.settings.epochs

    def validate(self):
        model_ok(self.behavior)
        model_ok(self.candidate)
        check(type(self.contract) is Contract and self.behavior is not self.candidate
              and self.behavior.version == self.contract.behavior
              and type(self.behavior) is type(self.candidate)
              and self.behavior.width == self.candidate.width, "wrong behavior or architecture")
        opt = self.contract.settings
        check(type(self.history) is tuple and self.epoch <= opt.epochs and
              (fingerprint(self.parent) if self.epoch else self.parent == ""), "bad step cursor")
        before = self.behavior.version
        for i, h in enumerate(self.history, 1):
            check(type(h) is Report and type(h.epoch) is int and h.epoch == i
                  and h.before == before and fingerprint(h.after) and h.after != before
                  and all(type(n) is int for n in (h.wakes, h.choices, h.unresolved))
                  and 0 < h.choices <= h.wakes and 0 <= h.unresolved < len(self.contract.entries)
                  and all(number(x) for x in (h.loss, h.norm, h.scale, h.actor_delta,
                                               h.critic_delta, h.memory_delta))
                  and 0 < h.scale <= 1 and min(h.actor_delta, h.critic_delta, h.norm) > 0
                  and h.memory_delta >= 0, "invalid update history")
            h.validate_shift(opt.max_kl)
            before = h.after
        check(before == self.candidate.version, "wrong candidate")
        for moments in (self.first, self.second):
            check(type(moments) is MappingProxyType and set(moments) == set(self.candidate.weights),
                  "invalid optimizer tensors")
            for key, x in moments.items():
                check(x.shape == self.candidate.weights[key].shape and not x.flags.writeable
                      and x.dtype == np.dtype("<f8") and np.isfinite(x).all()
                      and (moments is self.first or (x >= 0).all())
                      and (self.epoch or not x.any()), "bad moment")


def start(contract, behavior, *, verifier=None):
    check(type(contract) is Contract, "invalid data contract")
    contract.verify(verifier)
    model_ok(behavior)
    candidate = rebuild(behavior, behavior.weights)
    zeros = {k: np.zeros_like(w) for k, w in behavior.weights.items()}
    state = State(contract, behavior, candidate, frozen(zeros, behavior),
                  frozen(zeros, behavior), (), "")
    state.validate()
    return state


def _read(root, e, behavior):
    ep = archive.restore(root, e.registration, behavior, expected=e.seal)
    if e.registration.conditions.inference.startswith("sample/"):
        check(all("sample/" + float(d.trace.temperature).hex() == e.registration.conditions.inference
                  for d in ep.decisions), "wrong recorded temperature")
    return ep


def _mass(contract):
    counts = Counter(e.registration.fixture.family for e in contract.entries
                     if e.seal.target != "unresolved")
    return {family: 1. / len(counts) / n for family, n in counts.items()}


def _gradient(root, state):
    """One episode resident at a time. Every digest is verified before a step."""
    contract = state.contract
    cfg = contract.settings
    settings = dict(epsilon=cfg.ppo_clip, critic=cfg.critic, entropy=cfg.entropy)
    if type(state.candidate) is Recurrent:
        settings["span"] = cfg.span
    mass = _mass(contract)
    gradients = {k: np.zeros_like(w) for k, w in state.candidate.weights.items()}
    loss = 0.
    choices = wakes = 0
    low, high = float("inf"), -float("inf")
    for entry in contract.entries:
        reg = entry.registration
        ep = _read(root, entry, state.behavior)
        if ep.target == "unresolved":
            del ep
            continue
        facts = review((d.wake for d in ep.decisions), target=ep.target, stop_tick=ep.stop_tick,
                       schedule=cfg.schedule)
        for c in facts.rows:
            if c.choice:
                low, high = min(low, c.advantage), max(high, c.advantage)
        r = inspect_batch(state.candidate, state.behavior, (ep,), roster={reg.match: ep.family},
                          held_out=tuple(f for f, _ in contract.held_out), schedule=cfg.schedule,
                          exclusive=reg.exclusive, **settings)
        choices += r.choices
        wakes += r.wakes
        loss += mass[ep.family] * r.loss
        for key, g in r.gradient.items():
            gradients[key] += mass[ep.family] * g
        del ep
    check(choices > 0 and high > low and isfinite(loss), "no choices or advantage contrast")
    return gradients, float(loss), wakes, choices


def _length(vectors):
    return sqrt(fsum(float(x.ravel() @ x.ravel()) for x in vectors))


def _adam(state, gradients):
    cfg, t = state.contract.settings, state.epoch + 1
    norm = _length(gradients.values())
    check(isfinite(norm) and norm > 0, "empty or non-finite gradient")
    scale = min(1., cfg.norm / norm)
    first, second, weights = {}, {}, {}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for key, old in state.candidate.weights.items():
            g = gradients[key] * scale
            m = cfg.beta1 * state.first[key] + (1-cfg.beta1) * g
            v = cfg.beta2 * state.second[key] + (1-cfg.beta2) * g*g
            mhat, vhat = m / (1-cfg.beta1**t), v / (1-cfg.beta2**t)
            first[key], second[key] = m, v
            weights[key] = old - cfg.rate * mhat / (np.sqrt(vhat) + cfg.adam_epsilon)
    candidate = rebuild(state.behavior, weights)
    return candidate, frozen(first, candidate), frozen(second, candidate, nonnegative=True), norm, scale


def _pairs(episode, behavior, candidate):
    """Rebuild both CPU float64 histories. A forced wake still advances both memories."""
    check(type(behavior) in (ActorCritic, Recurrent) and type(candidate) is type(behavior)
          and behavior.width == candidate.width, "incompatible shift models")
    recurrent = type(behavior) is Recurrent
    if recurrent:
        prior, current = behavior.zero(), candidate.zero()
    for decision in episode.decisions:
        t = decision.trace
        if t.trainable:
            b = behavior.bind(prior) if recurrent else behavior
            c = candidate.bind(current) if recurrent else candidate
            # _read has already authenticated the saved probabilities and sampler.
            # Re-run B's actual draw too: near a CDF boundary tiny tolerated differences
            # must not redirect evaluation onto a prefix that B would never have taken.
            old = choose(t.opening, b.score, seed=t.seed, temperature=t.temperature)
            check(old.actions == t.actions and len(old.picks) == len(t.picks)
                  and all((a.field, a.options, a.index) == (p.field, p.options, p.index)
                          and exp(a.log_probs[a.index]) > 0
                          for a, p in zip(old.picks, t.picks, strict=True)),
                  "unreachable behavior prefix")
            yield t, old, replay(t, t.opening, c.score)
        if recurrent:
            prior, _ = behavior.advance(prior, t)
            current, _ = candidate.advance(current, t)


def _shift(root, state, candidate):
    """A fixed per-option floor, never a comparison of rounded archive values to C."""
    mass = _mass(state.contract)
    kl = replay_kl = weight = clipped = biggest = mean = 0.
    choices = prefixes = probabilities = changed_wakes = changed_prefixes = 0
    cfg = state.contract.settings
    for e in state.contract.entries:
        if e.seal.target == "unresolved":
            continue
        ep = _read(root, e, state.behavior)
        mult = mass[ep.family] / len(ep.decisions)
        for t, old, new in _pairs(ep, state.behavior, candidate):
            lr = new.log_prob - t.log_prob  # original recorded PPO denominator
            check(isfinite(lr) and -700 < lr < 700, "unstable candidate ratio")
            weight += mult
            clipped += mult * (abs(exp(lr)-1.) > cfg.ppo_clip)
            choices += 1
            before = changed_prefixes
            for saved, a, b in zip(t.picks, old.picks, new.picks, strict=True):
                if len(a.options) == 1:
                    continue
                prefixes += 1
                local = 0.
                for lp, lb, lc in zip(saved.log_probs, a.log_probs, b.log_probs, strict=True):
                    p = exp(lb)
                    kl += mult * exp(lp) * (lp - lc)
                    replay_kl += mult * p * (lb - lc)
                    change = abs(p - exp(lc))
                    probabilities += 1
                    mean += (change - mean) / probabilities
                    local = max(local, change)
                biggest = max(biggest, local)
                changed_prefixes += int(local > CHANGE_FLOOR)
            changed_wakes += int(changed_prefixes > before)
        del ep
    check(weight > 0 and probabilities > 0, "no reachable multi-option prefix")
    for value in (kl, replay_kl):
        check(isfinite(value) and value / weight >= -1e-10, "invalid KL")
        check(value / weight <= cfg.max_kl, "candidate KL limit")
    shift = Shift(choices, max(0., kl / weight), max(0., replay_kl / weight),
                  clipped / weight, biggest, mean, probabilities,
                  prefixes, changed_prefixes, changed_wakes)
    if not changed_wakes:
        raise NoPolicyChange(shift)
    shift.validate_shift(cfg.max_kl)
    return shift


def advance(root, state, *, verifier=None):
    """Return a new, uncommitted state. Rejection leaves the input untouched."""
    from .snapshots import stamp
    state.validate()
    state.contract.verify(verifier)
    check(not state.complete, "batch exhausted")
    gradients, loss, wakes, choices = _gradient(root, state)
    model, m, v, norm, scale = _adam(state, gradients)

    def delta(k):
        if k not in model.weights:
            return 0.
        return _length([model.weights[k] - state.candidate.weights[k]])

    check(model.version != state.behavior.version and min(delta("policy"), delta("critic")) > 0,
          "missing actor or critic change")
    shift = _shift(root, state, model)
    check(shift.choices == choices, "inconsistent multi-option wake count")
    h = Report(**asdict(shift), epoch=state.epoch+1, before=state.candidate.version,
               after=model.version, loss=loss, norm=norm, scale=scale, actor_delta=delta("policy"),
               critic_delta=delta("critic"), memory_delta=delta("gru"), wakes=wakes,
               unresolved=sum(e.seal.target == "unresolved" for e in state.contract.entries))
    state.contract.verify(verifier)
    result = State(state.contract, state.behavior, model, m, v,
                   (*state.history, h), stamp(state).digest)
    result.validate()
    return result
