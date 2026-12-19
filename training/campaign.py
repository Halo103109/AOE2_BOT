"""Batched Castle Age skirmishes. Row seat*n + game belongs to one active player."""
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1] / 'experiments'
DATA = EXP / 'campaign-v2'
TABLE = json.loads((DATA / 'inputs.json').read_text())
V1 = json.loads((EXP / 'counters-v1' / 'policy.json').read_text())
NAMES = [row['name'] for row in TABLE['roster']]
COUNTER = np.array([NAMES.index(V1['policies']['learned']['reply'][u]) for u in NAMES])
WAIT = len(NAMES)
STEP, STEPS = TABLE['step'], TABLE['steps']
PERIOD = 4
TRAIN = ('fast-castle-classic', 'maa-into-archer-old')
TEST = ('fast-castle-deer', 'market-castle-rush')
SHOTS = [np.asarray(TABLE['events'][key]).T for key in sorted(TABLE['events'], key=float)]


def column(name):
    return np.array([row[name] for row in TABLE['roster']])


HP, COST, TIME = column('hp'), column('cost'), column('time')
UPGRADE, RESEARCH = column('upgrade'), column('research')
BUILDINGS, SLOT = np.unique(column('building'), return_inverse=True)
VALUE = COST.sum(axis=1) / HP


def clash(hp, enemy):
    """Focus one opposing player per contact. Each volley retargets a unit group."""
    rows = np.arange(len(hp))
    for damage in SHOTS:
        target = (hp * VALUE).argmax(axis=1)
        outgoing = (np.ceil(hp / HP) * damage[target[enemy]]).sum(axis=1)
        # Several attackers may focus the same opponent. Count each army once.
        incoming = np.bincount(enemy, weights=outgoing, minlength=len(hp))
        hp[rows, target] = np.maximum(0, hp[rows, target] - incoming)


class Campaign:
    """Pass one team label per occupied seat. Each None is an independent player.

    Seats may receive orders from any controller. All n games share a layout,
    but resources, armies, production and research belong to individual seats.
    """

    def __init__(self, n, seed, traces=TRAIN, swap=False, *, teams=(None, None), source=None):
        rng = np.random.default_rng(seed)
        self.n = n
        self.teams = tuple(teams)
        self.players = len(self.teams)
        self.size = self.players * n
        groups = {}
        for seat, team in enumerate(self.teams):
            groups.setdefault(object() if team is None else team, []).append(seat)
        if n < 1 or len(groups) < 2:
            raise ValueError('need at least one game and two opposing sides')
        self.sides = list(groups.values())
        self._duel = self.players == 2
        if swap and not self._duel:
            raise ValueError('swap is a paired duel option, reorder seats for other layouts')
        if self._duel:
            self._rival = (np.arange(self.size) + n) % self.size
        else:
            self._hostile = np.ones((self.players, self.players), dtype=bool)
            for allies in self.sides:
                self._hostile[np.ix_(allies, allies)] = False
        self.turn = 0
        trace_source = TABLE['traces'] if source is None else source
        flows = np.array([trace_source[t]['income'] for t in traces])
        if flows.shape != (len(traces), STEPS, COST.shape[1]) or not np.isfinite(flows).all() or (flows < 0).any():
            raise ValueError('invalid income stream')
        self.trace = rng.integers(len(traces), size=n)
        # Split gross gathering with an abstract civilian sector.
        self.flow = flows[np.tile(self.trace, self.players)] * 0.5
        stocks = rng.integers([120, 120, 75], [360, 361, 301], (n, 3))
        self.stock = np.tile(stocks, (self.players, 1)).astype(float)
        self.efficiency = np.ones(self.size)
        self.eta = np.zeros((self.size, len(BUILDINGS)), dtype=int)
        # Negative jobs research, positive jobs train, zero is idle.
        self.job = np.zeros_like(self.eta)
        self.hp = np.zeros((self.size, WAIT))
        self.tech = np.zeros_like(self.hp, dtype=bool)
        self.tech[:, 0] = True
        start = rng.integers(WAIT, size=self.size)
        if swap:
            start = start[self.enemy]
        rows = np.arange(self.size)
        self.hp[rows, start] = HP[start] * np.array([2, 4, 4, 4])[start]
        self.tech[rows, start] = True
        self.losses = np.zeros_like(self.hp)
        self.trained = np.zeros_like(self.hp)
        self.investment = np.zeros_like(self.stock)
        self.researches = np.zeros(self.size, dtype=int)
        self.score = np.zeros(self.size)
        self.last_seen = np.zeros_like(self.hp)
        self.contacts = np.zeros(self.size, dtype=int)
        if not self._duel:
            # Give each game a random circular order. Equal armies in an FFA
            # then each receive exactly one attack instead of all targeting P1.
            ranks = rng.random((self.players, n)).argsort(axis=0)
            self.priority = (ranks[None, :, :] - ranks[:, None, :]) % self.players

    @property
    def enemy(self):
        """Strongest opposing army per player, within the same simulated game."""
        if self._duel:
            return self._rival
        power = (self.hp * VALUE).sum(axis=1).reshape(self.players, self.n)
        choices = np.where(self._hostile[:, :, None], power[None, :, :], -np.inf)
        tied = choices == choices.max(axis=1, keepdims=True)
        seats = np.where(tied, self.priority, self.players).argmin(axis=1)
        return (seats * self.n + np.arange(self.n)).ravel()

    def target_rows(self, seats):
        """An order specifies a seat, never a packed row in another game."""
        seats = np.asarray(seats)
        if (seats.shape != (self.size,) or seats.dtype.kind not in 'iu'
                or np.any(seats >= self.players) or np.any(seats < 0)):
            raise ValueError('invalid target seat')
        rows = np.arange(self.size)
        own = rows // self.n
        legal = seats != own if self._duel else self._hostile[own, seats]
        if not legal.all():
            raise ValueError('allied or own target')
        return seats.astype(int)*self.n + rows % self.n

    def _margin(self, power):
        if self._duel:
            return power - power[self._rival]
        by_seat = power.reshape(self.players, self.n)
        totals = np.stack([by_seat[side].sum(axis=0) for side in self.sides])
        margin = np.empty_like(by_seat)
        for i, side in enumerate(self.sides):
            margin[side] = totals[i] - np.delete(totals, i, axis=0).max(axis=0)
        return margin.ravel()

    def legal(self):
        prices = np.where(self.tech[:, :, None], COST, UPGRADE)
        ready = (self.eta[:, SLOT] == 0) & (self.stock[:, None, :] >= prices).all(axis=2)
        return np.column_stack((ready, np.ones(self.size, dtype=bool)))

    def step(self, actions, target_seats=None):
        if self.turn >= STEPS:
            raise RuntimeError('episode complete')
        actions = np.asarray(actions)
        if (actions.shape != (self.size,) or actions.dtype.kind not in 'iu'
                or np.any(actions > WAIT) or np.any(actions < 0)
                or not self.legal()[np.arange(self.size), actions].all()):
            raise ValueError('invalid, unaffordable or busy order')
        targets = None
        if target_seats is not None:
            if (self.turn+1) % PERIOD:
                raise ValueError('target orders are accepted on contact turns only')
            targets = self.target_rows(target_seats)

        rows, = np.where(actions != WAIT)
        unit = actions[rows].astype(int)
        slot = SLOT[unit]
        produce = self.tech[rows, unit]
        self.stock[rows] -= np.where(produce[:, None], COST[unit], UPGRADE[unit])
        self.investment[rows] += (~produce[:, None]) * UPGRADE[unit]
        self.researches[rows] += ~produce
        self.job[rows, slot] = np.where(produce, unit + 1, -unit - 1)
        self.eta[rows, slot] = np.where(produce, TIME[unit], RESEARCH[unit])

        self.stock += self.flow[:, self.turn] * self.efficiency[:, None]
        self.turn += 1
        self.eta = np.maximum(self.eta - STEP, 0)
        rows, slots = np.where((self.eta == 0) & (self.job != 0))
        jobs = self.job[rows, slots]
        self.job[rows, slots] = 0
        self.tech[rows[jobs < 0], -jobs[jobs < 0] - 1] = True
        recruits, types = rows[jobs > 0], jobs[jobs > 0] - 1
        self.hp[recruits, types] += HP[types]
        self.trained[recruits, types] += 1

        if self.turn % PERIOD:
            return np.zeros(self.size)
        before = np.ceil(self.hp / HP)
        if targets is None:
            targets = self.enemy
        self.last_seen = before[targets].copy()
        self.contacts = targets // self.n
        clash(self.hp, targets)
        self.losses += before - np.ceil(self.hp / HP)
        power = (self.hp * VALUE).sum(axis=1)
        reward = np.tanh(self._margin(power) / 300)
        self.score += reward
        # An exposed economy loses at most 15% of the next minute's income.
        self.efficiency = 1 + 0.15 * np.minimum(reward, 0)
        return reward
