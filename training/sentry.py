"""How much of a short attack warning reaches a 15-second production decision?"""
from dataclasses import dataclass

import numpy as np

from training.campaign import PERIOD, STEP, STEPS
from training.lines import HP, IDLE, Lines
from training.lines_eval import RESERVE
from training.lines_stress import TRAINED
from training.matches import award
from training.waves import CONTACTS, Waves
from training.waves_eval import moves

MINUTE = PERIOD*STEP
SCENARIOS = ('short', 'sparse', 'sustained', 'noisy', 'noise_only')
DEFENSE = ('gap', 'incoming', 'exposed', 'losses', 'orders', 'points', 'contacts',
           'detected', 'used', 'extra', 'spurious')
FREE = DEFENSE[3:]


def pulse(begin, width):
    """An integer second belongs to [begin, begin + width)."""
    seconds = np.arange(MINUTE)[:, None]
    return (seconds >= begin) & (seconds < begin+width)


def sampled(history, when, memory, spacing):
    """The current scan is always visible. The left boundary of memory is open."""
    if memory == 'once':
        if not 0 <= when < len(history) or spacing <= 0 or when % STEP or STEP % spacing:
            raise ValueError('bad receipt clock')
        window = history[max(0, when-STEP):when+1:spacing]
        # A still-live signal is actionable. Only a fresh rising edge can otherwise justify recall.
        return window[-1] | (window[1:] & ~window[:-1]).any(axis=0)
    if memory < 0 or not 0 <= when < len(history) or spacing <= 0 or when % spacing:
        raise ValueError('bad clock')
    return history[:when+1][-max(1, memory):][::-spacing].any(axis=0)


@dataclass
class Windows:
    """Draw exogenous durations independently of the simulated decisions and outcomes."""
    seed: int
    n: int
    kind: str

    def __post_init__(self):
        if self.kind not in SCENARIOS:
            raise ValueError(self.kind)
        rng = np.random.default_rng([self.seed, 716])
        shape = (CONTACTS-1, self.n)
        self.onset = rng.integers(STEP, size=shape)
        self.width = rng.integers(1, 11, size=shape)
        self.incidental = rng.integers(STEP, size=shape)
        self.span = rng.integers(1, 11, size=shape)*(rng.random(shape) < .5)
        self.spacing = 5 if self.kind == 'sparse' else 1
        self.truth = np.zeros((STEPS*STEP, self.n), dtype=bool)
        self.raw = np.zeros_like(self.truth)
        self.count = np.zeros(self.n, dtype=int)
        self.detected = np.zeros_like(self.count)
        self.used = np.zeros_like(self.count)
        self.extra = np.zeros_like(self.count)
        self.spurious = np.zeros_like(self.count)

    def observe(self, turn, incoming, memory):
        """Called only *after* resolving a wave. No future target or army is inspected."""
        if turn % PERIOD or not PERIOD <= turn < STEPS or incoming.shape != (self.n,):
            raise ValueError('no completed wave, or no later production decision')
        i = turn//PERIOD-1
        lo = turn*STEP
        span = slice(lo, lo+MINUTE)
        signal = pulse(self.onset[i], self.width[i]) & incoming
        if self.kind == 'sustained':
            signal[:] = incoming
        if self.kind == 'noise_only':
            signal[:] = False
        self.truth[span] = signal
        self.raw[span] = signal
        if self.kind in ('noisy', 'noise_only'):
            self.raw[span] |= pulse(self.incidental[i], self.span[i])
        self.count += signal.any(axis=0)
        # Detectability within this minute, excluding any help from unrelated incidents.
        for_decisions = range(0, MINUTE, STEP)
        self.detected += np.logical_or.reduce([sampled(signal, t, memory, self.spacing)
                                               for t in for_decisions])

    def decide(self, turn, memory):
        now = turn*STEP
        active = sampled(self.raw, now, memory, self.spacing)
        self.used += active
        self.extra += active & ~self.raw[now]
        self.spurious += active & ~sampled(self.truth, now, memory, self.spacing)
        return active

    def statistics(self):
        return self.count, self.detected, self.used, self.extra, self.spurious


def incoming_armies(env, focus, nonempty):
    """Filter absent armies. An army destroyed by this volley still made contact."""
    participated = nonempty
    if isinstance(env, Waves):
        participated = nonempty & env.present[env.turn//PERIOD-1]
    sights = env.contacts.reshape(env.players, env.n) == (focus//env.n)[None, :]
    return sights & participated.reshape(env.players, env.n)


def contact(env, focus, nonempty):
    return incoming_armies(env, focus, nonempty).any(axis=0)


def play(seed, n, opponent, scenario, memory, *, group='normal', mode=None, defender=None,
         selection=None, trace=None, controller=None):
    """One paired arm. Defense uses Waves and FFA uses the unmodified Lines winner calculation."""
    options = dict(group=group, source=RESERVE, traces=tuple(RESERVE))
    defense = mode is not None
    if defense:
        teams = tuple(int(i != defender) for i in range(3))
        env = Waves(n, seed, teams=teams, defender=defender, mode=mode, **options)
        focus = env.focus
    else:
        env = Lines(n, seed, teams=(None,)*3, **options)
        focus = (np.arange(n) % env.players)*n+np.arange(n)
        seats = np.arange(env.size)//n
        ring = np.where(env._hostile[:, :, None], env.priority, env.players).argmin(1).ravel()
        rng = np.random.default_rng([seed, 202])
    clock = Windows(seed, n, scenario)
    if controller is not None:
        controller.start(seed, env, focus)
    orders = np.zeros(n)
    waves = []
    for t in range(STEPS):
        alarm = clock.decide(t, memory)
        action = moves(env, opponent, TRAINED, focus, alarm)
        if controller is not None:
            # The receiver sees only elapsed seconds, never the end of an ongoing signal.
            history = clock.raw[max(0, (t-1)*STEP+1):t*STEP+1]
            action[focus] = controller.production(env, history, alarm, action[focus])
        orders += action[focus] != IDLE
        meets = (t+1) % PERIOD == 0
        if trace is not None:
            trace.append((alarm.copy(), action[focus].copy()))
        target = None
        if meets:
            prior = np.ceil(env.hp/HP).sum(1)
            recruited = env.trained.sum(1)
            if not defense:
                if selection == 'ring':
                    target = ring
                elif selection == 'random':
                    target = (seats+rng.integers(1, env.players, env.size)) % env.players
                elif selection != 'strongest':
                    raise ValueError(selection)
        if defense:
            env.step(action)
        else:
            env.step(action, target)
        if meets:
            if t+1 != STEPS:
                nonempty = prior+env.trained.sum(1)-recruited > 0
                present = incoming_armies(env, focus, nonempty)
                clock.observe(t+1, present.any(axis=0), memory)
                if controller is not None:
                    controller.observe(env, present)
            if defense:
                own = env.front[focus]
                gap = env.gap[focus]
                waves.append(np.column_stack((gap, own-gap, (own == 0) & (gap < 0))))
    if defense:
        score = env.score[focus]
        points = (score > 1.e-9)+.5*(np.abs(score) <= 1.e-9)
    else:
        points = award(env, focus)
    tail = np.column_stack((env.losses[focus].sum(1), orders, points, *clock.statistics()))
    result = np.column_stack((np.mean(waves, axis=0), tail)) if defense else tail
    if not np.isfinite(result).all():
        raise ValueError('invalid evaluation')
    return result
