"""Seven-unit production and research. Shares the six-minute Campaign clock and layouts."""
import json

import numpy as np

from training.campaign import Campaign, EXP, PERIOD, STEP, STEPS, TRAIN
from training.production import COLUMNS, LABELS as V3_FEATURES, SCALE, TESTS, from_file, warm_start

FOLDER = EXP/'lines-v1'
PRIOR = EXP/'campaign-v3/policy.json'
KERNEL = json.loads((FOLDER/'kernel.json').read_text())
ROSTER = KERNEL['roster']
NAMES = [x['name'] for x in ROSTER]
ACTIONS = NAMES+['wait']
IDLE = len(NAMES)
HP = np.array([x['hp'] for x in ROSTER])
COST = np.array([x['cost'] for x in ROSTER])
UPGRADE = np.array([x['upgrade'] for x in ROSTER])
VALUE = COST.sum(axis=1)/HP
TIME = np.array([x['time'] for x in ROSTER])
RESEARCH = np.array([x['research'] for x in ROSTER])
BUILDINGS = ('barracks', 'archery-range', 'stable')
SLOT = np.array([2, 0, 1, 1, 0, 1, 1])
SHOTS = tuple(np.asarray(KERNEL['events'][t]).T for t in sorted(KERNEL['events'], key=float))
GROUPS = ('normal', 'short_gold', 'construction', 'range_only', 'missing_tech')
SEEDS = (8101, 8201, 8301, 8401, 8501)
BATCH, UPDATES = 2048, 360
DISABLED = 99
BASE_COUNTS = [kind+'_'+unit for kind in ('own', 'seen') for unit in NAMES[4:]]
INDICATORS = [kind+'_'+b for kind in ('complete', 'foundation') for b in BUILDINGS]
INDICATORS += ['available_'+k for k in NAMES]
FIELDS = COLUMNS+BASE_COUNTS+INDICATORS
CUTS = TESTS+[(k, v) for k in BASE_COUNTS for v in (1, 3, 6)]+[(k, 1) for k in INDICATORS]
INDEX = np.array([FIELDS.index(k) for k, _ in CUTS])
THRESHOLDS = np.array([n for _, n in CUTS])
FEATURES = ['bias']+[f'{k}>={v}' for k, v in CUTS]


def initial_weights():
    """Retain v3's preferences. Use the old counter prior for newly available actions."""
    old = from_file(PRIOR)
    w = np.zeros((len(FEATURES), len(ACTIONS)))
    w[:len(old), :4] = old[:, :4]
    w[:len(old), IDLE] = old[:, 4]
    # A weak, finite prior lets the new base units be sampled even when the
    # upgraded unit's research would be legal but expensive.
    w[:len(old), 4:7] = .45*old[:, 1:4]+.55*warm_start()[:, 1:4]
    w[0, 4:7] -= .8
    for k, (label, cut) in enumerate(CUTS, 1):
        for a, b in zip(NAMES[1:4], NAMES[4:]):
            if label in ('own_'+b, 'seen_'+b):
                origin = label.split('_')[0]+'_'+a
                w[k] = w[V3_FEATURES.index(f'{origin}>={cut}')]
    return w


def quantize(w):
    if w.shape != (len(FEATURES), len(ACTIONS)) or not np.isfinite(w).all():
        raise ValueError('invalid seven-unit policy')
    fixed = np.rint(w*SCALE)
    if np.abs(fixed).sum(axis=0).max() >= 2**30:
        raise ValueError('unsafe goal sum')
    return fixed.astype(np.int32)


def load_actor(path):
    data = json.loads(path.read_text())
    if data['features'] != FEATURES or data['actions'] != ACTIONS or data['scale'] != SCALE:
        raise ValueError('unexpected actor schema')
    return quantize(np.asarray(data['weights']))


def combat(hp, targets):
    rows = np.arange(len(hp))
    for damage in SHOTS:
        group = (hp*VALUE).argmax(axis=1)
        outgoing = (np.ceil(hp/HP) * damage[group[targets]]).sum(axis=1)
        incoming = np.bincount(targets, weights=outgoing, minlength=len(hp))
        hp[rows, group] = np.maximum(hp[rows, group]-incoming, 0)


class Lines(Campaign):
    def __init__(self, n, seed, *, teams=(0, 1), traces=TRAIN, source=None, group='train'):
        setup, scenario = np.random.SeedSequence(seed).spawn(2)
        super().__init__(n, setup, traces=traces, source=source, teams=teams)
        rng = np.random.default_rng(scenario)
        self.opens = np.zeros((self.size, 3), dtype=int)
        self.enabled = np.ones((self.size, 4), dtype=bool)
        self.hp = np.column_stack((self.hp, np.zeros((self.size, 3))))
        self.last_seen = np.zeros_like(self.hp)
        self.trained = np.zeros_like(self.hp)
        self.losses = np.zeros_like(self.hp)
        self.converted = np.zeros((self.size, 3), dtype=int)
        if group == 'train':
            mode = rng.choice(6, n, p=[.40, .16, .14, .08, .12, .10])
            self.flow *= np.tile(rng.uniform(.7, 1.35, (n, 1, 3)), (self.players, 1, 1))
            lag = rng.integers(3, 10, n)
        else:
            mode = np.full(n, GROUPS.index(group))
            lag = np.full(n, 6)
        mode = np.tile(mode, self.players)
        low = (mode == 1) | (mode == 5)
        self.stock[low, 2] *= .10
        self.flow[low, :, 2] *= .10
        delayed = (mode == 2) | (mode == 5)
        duration = np.where(mode == 3, DISABLED, np.where(delayed, np.tile(lag, self.players), 0))
        self.opens[:, 0] = self.opens[:, 2] = duration
        without = np.tile(rng.integers(1, 4, n), self.players)
        missing = (mode == 4) | (mode == 5)
        self.enabled[missing, without[missing]] = False
        self.enabled[missing & np.tile(rng.random(n) < .5, self.players), 0] = False
        if group == 'train':
            empty = np.tile(rng.random(n) < .08, self.players)
        else:
            empty = np.zeros(self.size, dtype=bool)
        self.hp[empty | (duration > 0)] = 0
        self.tech[empty | (duration > 0), 1:] = False
        # Avoid an initially upgraded army of a type the scenario has disabled.
        self.hp[~self.enabled[:, 0], 0] = 0
        for i in range(1, 4):
            downgrade = ~self.enabled[:, i]
            if group == 'train':
                downgrade |= rng.random(self.size) < .20
            self.tech[downgrade, i] = False
            self.hp[downgrade, i+3] = (self.hp[downgrade, i]/HP[i])*HP[i+3]
            self.hp[downgrade, i] = 0

    @property
    def enemy(self):
        if self._duel:
            return self._rival
        power = (self.hp*VALUE).sum(axis=1).reshape(self.players, self.n)
        ok = np.where(self._hostile[:, :, None], power[None, :, :], -np.inf)
        chosen = ok == ok.max(axis=1, keepdims=True)
        rank = np.where(chosen, self.priority, self.players).argmin(axis=1)
        return (rank*self.n + np.arange(self.n)).ravel()

    def legal(self):
        available = (self.eta[:, SLOT] == 0) & (self.opens[:, SLOT] <= self.turn)
        available[:, :4] &= self.enabled
        available[:, 4:] &= ~self.tech[:, 1:]
        prices = np.where(self.tech[:, :, None], COST[:4], UPGRADE[:4])
        available[:, :4] &= (self.stock[:, None, :] >= prices).all(axis=2)
        available[:, 4:] &= (self.stock[:, None, :] >= COST[4:]).all(axis=2)
        return np.column_stack((available, np.ones(self.size, dtype=bool)))

    def observed(self, legal=None):
        """No completion time, opponent queue, future gathering or hidden army."""
        legal = self.legal() if legal is None else legal
        troops = np.ceil(self.hp/HP)
        return np.column_stack((np.floor(self.stock), troops[:, :4], self.last_seen[:, :4],
                                self.tech[:, 1:], troops[:, 4:], self.last_seen[:, 4:],
                                self.opens <= self.turn, (self.opens > self.turn) & (self.opens < DISABLED),
                                legal[:, :IDLE])).astype(np.int32)

    def features(self, legal):
        raw = self.observed(legal)
        return np.column_stack((np.ones(self.size, dtype=bool), raw[:, INDEX] >= THRESHOLDS))

    def _accept(self, actions):
        rows = np.flatnonzero(actions != IDLE)
        units = actions[rows]
        production = (units >= 4) | self.tech[rows, units % 4]
        bill = np.where(production[:, None], COST[units], UPGRADE[units])
        self.stock[rows] -= bill
        self.investment[rows] += bill*(~production[:, None])
        self.researches[rows] += ~production
        self.job[rows, SLOT[units]] = np.where(production, units+1, -units-1)
        self.eta[rows, SLOT[units]] = np.where(production, TIME[units], RESEARCH[units])

    def _advance(self):
        self.eta = np.maximum(self.eta-STEP, 0)
        rows, slots = np.where((self.eta == 0) & (self.job != 0))
        jobs = self.job[rows, slots]
        self.job[rows, slots] = 0
        new, kind = rows[jobs > 0], jobs[jobs > 0]-1
        self.hp[new, kind] += HP[kind]
        self.trained[new, kind] += 1
        finish, line = rows[jobs < 0], -jobs[jobs < 0]-1
        self.tech[finish, line] = True
        base = line+3
        living = np.ceil(self.hp[finish, base]/HP[base]).astype(int)
        self.converted[finish, line-1] += living
        self.hp[finish, line] += self.hp[finish, base] + living*(HP[line]-HP[base])
        self.hp[finish, base] = 0

    def step(self, actions, target_seats=None):
        actions = np.asarray(actions)
        if (self.turn >= STEPS or actions.shape != (self.size,) or actions.dtype.kind not in 'iu'
                or (actions < 0).any() or (actions > IDLE).any()
                or not self.legal()[np.arange(self.size), actions].all()):
            raise ValueError('invalid or late order')
        if target_seats is not None and (self.turn+1) % PERIOD:
            raise ValueError('targets only on contact')
        targets = self.target_rows(target_seats) if target_seats is not None else None
        self._accept(actions)
        self.stock += self.flow[:, self.turn]*self.efficiency[:, None]
        self.turn += 1
        self._advance()
        if self.turn % PERIOD:
            return np.zeros(self.size)
        targets = self.enemy if targets is None else targets
        before = np.ceil(self.hp / HP)
        self.last_seen = before[targets].copy()
        self.contacts = targets//self.n
        combat(self.hp, targets)
        self.losses += before-np.ceil(self.hp/HP)
        reward = np.tanh(self._margin((self.hp*VALUE).sum(axis=1))/300)
        self.score += reward
        self.efficiency = 1+.15*np.minimum(reward, 0)
        return reward
