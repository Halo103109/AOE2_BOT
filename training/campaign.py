"""Batched Castle Age skirmishes. Rows 0..n-1 play rows n..2n-1."""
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
    """Simultaneous fire at the largest remaining enemy investment per volley."""
    rows = np.arange(len(hp))
    for damage in SHOTS:
        target = (hp * VALUE).argmax(axis=1)
        outgoing = (np.ceil(hp / HP) * damage[target[enemy]]).sum(axis=1)
        hp[rows, target] = np.maximum(0, hp[rows, target] - outgoing[enemy])


class Campaign:
    def __init__(self, n, seed, traces=TRAIN, swap=False):
        rng = np.random.default_rng(seed)
        self.n = n
        self.enemy = (np.arange(2*n) + n) % (2*n)
        self.turn = 0
        flows = np.array([TABLE['traces'][t]['income'] for t in traces])
        self.trace = rng.integers(len(traces), size=n)
        # Split gross gathering with an abstract civilian sector.
        self.flow = flows[np.tile(self.trace, 2)] * 0.5
        self.stock = np.tile(rng.integers([120, 120, 75], [360, 361, 301], (n, 3)), (2, 1)).astype(float)
        self.efficiency = np.ones(2*n)
        self.eta = np.zeros((2*n, len(BUILDINGS)), dtype=int)
        # Negative jobs research, positive jobs train, zero is idle.
        self.job = np.zeros_like(self.eta)
        self.hp = np.zeros((2*n, WAIT))
        self.tech = np.zeros_like(self.hp, dtype=bool)
        self.tech[:, 0] = True
        start = rng.integers(WAIT, size=2*n)
        if swap:
            start = start[self.enemy]
        rows = np.arange(2*n)
        self.hp[rows, start] = HP[start] * np.array([2, 4, 4, 4])[start]
        self.tech[rows, start] = True
        self.losses = np.zeros_like(self.hp)
        self.trained = np.zeros_like(self.hp)
        self.investment = np.zeros_like(self.stock)
        self.researches = np.zeros(2*n, dtype=int)
        self.score = np.zeros(2*n)

    def legal(self):
        prices = np.where(self.tech[:, :, None], COST, UPGRADE)
        ready = (self.eta[:, SLOT] == 0) & (self.stock[:, None, :] >= prices).all(axis=2)
        return np.column_stack((ready, np.ones(2*self.n, dtype=bool)))

    def step(self, actions):
        if self.turn >= STEPS:
            raise RuntimeError('episode complete')
        actions = np.asarray(actions)
        if (actions.shape != (2*self.n,) or actions.dtype.kind not in 'iu'
                or np.any(actions > WAIT) or np.any(actions < 0)
                or not self.legal()[np.arange(2*self.n), actions].all()):
            raise ValueError('invalid, unaffordable or busy order')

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
            return np.zeros(2*self.n)
        before = np.ceil(self.hp / HP)
        clash(self.hp, self.enemy)
        self.losses += before - np.ceil(self.hp / HP)
        power = (self.hp * VALUE).sum(axis=1)
        reward = np.tanh((power - power[self.enemy]) / 300)
        self.score += reward
        # An exposed economy loses at most 15% of the next minute's income.
        self.efficiency = 1 + 0.15 * np.minimum(reward, 0)
        return reward
