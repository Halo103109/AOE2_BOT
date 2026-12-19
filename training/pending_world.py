"""A finite decision window above the existing woodline simulation. No future state in features."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from training.field_economy import RATES
from training.lines import TIME
from training.marshal_eval import ledger
from training.rescue import (ARMS, HIT, HP, RELOAD, SPEAR, SPEED, UNIT, VALUE, Encounter,
                             remaining, sample)

STATES = 12
HORIZON = 180
NATIVE = tuple(UNIT)
RISK = 60
PULSE = 15


def code(soldiers, total, guards):
    """Twelve eligible public states within a single unit line. All others have no delay."""
    legal = (soldiers >= 3) & (soldiers < 6) & (total >= 8) & (total < 12) & (guards >= 3)
    return np.where(legal, 4*(soldiers-3)+2*(total >= 9)+(guards >= 4), -1)


@dataclass
class Opportunity:
    world: Encounter
    layer: int
    due: np.ndarray
    visible: np.ndarray

    @property
    def native(self):
        return NATIVE[self.layer]

    def at(self, turn):
        seconds = PULSE*turn
        complete = (self.due > 0) & (self.due <= seconds)
        queue = self.due > seconds
        fighters = self.world.soldiers+complete
        army = fighters+self.world.garrison
        now = self.visible[turn]
        guards = np.where(now, self.world.guards, 0)
        state = np.where(queue, code(fighters, army, guards), -1)
        party = np.minimum(fighters, np.where(army < 9, 3, 6))
        return dict(soldiers=fighters, total=army, queue=queue, visible=now, guards=guards,
                    state=state, size=party)


def draw(seed, n, layer, *, balanced=False, loss=.12):
    if not 0 <= loss <= 1 or layer not in range(len(ARMS)) or n <= 0:
        raise ValueError('invalid scenario')
    base, extra = np.random.SeedSequence(seed).spawn(2)
    b = sample(layer, n, seed=base)
    rng = np.random.default_rng(extra)
    if balanced:
        if n % STATES:
            raise ValueError('unbalanced bucket sizes')
        states = rng.permutation(np.arange(n) % STATES)
        b.soldiers = 3+states//4
        total = np.where((states//2) % 2 == 1, rng.integers(9, 12, n), 8)
        dense = states % 2 == 1
        queued = np.ones(n, bool)
    else:
        total = rng.integers(b.soldiers+3, 12)
        dense = rng.random(n) < .5
        queued = rng.random(n) < .5
    b.garrison = total-b.soldiers
    b.guards = np.where(dense, rng.integers(4, 7, n), 3)
    b.raiders.fill(0)
    b.defence.fill(0)
    b.sight.fill(True)
    # The initial ledger is after payment. No order made by this policy can spawn a recruit.
    due = rng.integers(1, int(TIME[UNIT[NATIVE[layer]]])+1, n)*queued
    views = rng.random((4, n)) >= loss
    views[0] = True
    scene = Opportunity(b, layer, due, np.logical_and.accumulate(views))
    if balanced:
        np.testing.assert_equal(scene.at(0)['state'], states)
    if scene.at(2)['queue'].any() or (b.garrison < 3).any():
        raise ValueError('invalid queue or reserve')
    return scene


@lru_cache(None)
def table(native):
    """Exact combat paths by initial count. Samples reuse them at different contact times."""
    u = UNIT[native]
    fighters, guards = np.indices((7, 7))
    hp, enemy = fighters*HP[u], guards*HP[SPEAR]
    idle = np.zeros_like(hp)
    closed = np.zeros_like(hp)
    timeline = [np.stack((hp, enemy, idle))]
    for t in range(HORIZON):
        our_count, their_count = remaining(hp, u), remaining(enemy, SPEAR)
        closed = np.where(our_count > their_count, t+6, closed)
        idle = idle+(closed > t)
        hp = np.maximum(0, hp-their_count*(t % 3 == 0)*HIT[u, SPEAR])
        enemy = np.maximum(0, enemy-our_count*(t % RELOAD[native] == 0)*HIT[SPEAR, u])
        timeline.append(np.stack((hp, enemy, idle)))
    return np.stack(timeline)


def payoff(scene, clocks, count, horizon=HORIZON):
    """Read the exact volley ledger and truncate income at the last complete delivery."""
    b, native = scene.world, scene.native
    if not 1 <= horizon <= HORIZON or (count > 6).any() or (count < 0).any():
        raise ValueError('unsupported horizon or number')
    if ((count > 0) != (clocks >= 0)).any() or (b.guards > 6).any():
        raise ValueError('invalid assignment')
    u = UNIT[native]
    reach = np.ceil(np.linalg.norm(b.wood-64, axis=1)/SPEED[native]).astype(int)
    contact = np.maximum(0, clocks)+reach+b.delay[:, 1]
    completed = (horizon//b.cycle[:, 1])*b.cycle[:, 1]
    paths = table(native)
    rem = paths[np.maximum(horizon-contact, 0), :, count, b.guards]
    blocked = paths[np.maximum(completed-contact, 0), 2, count, b.guards]
    rate = b.workers[:, 1]*RATES[1]
    lost = (completed*rate)//100-((completed-blocked)*rate)//100
    died = count-remaining(rem[:, 0], u)
    damage = (count*HP[u]-rem[:, 0])*VALUE[u]
    dealt = (b.guards*HP[SPEAR]-rem[:, 1])*VALUE[SPEAR]
    personal = dealt+lost-damage
    return dict(sent=count, launched=(count > 0)*1, wood_loss=lost, died=died, damage=damage, dealt=dealt,
                wood_idle=rem[:, 2]*b.workers[:, 1], personal=personal, reward=personal-RISK*died)


def release(scene, turn):
    obs = scene.at(turn)
    clock = np.where(obs['visible'], turn*PULSE, -1)
    return clock, obs['size']*obs['visible']


def check(seed=994918, n=192):
    examples = 0
    for layer in range(len(ARMS)):
        scene = draw(seed+layer, n, layer)
        for t in range(4):
            clock, count = release(scene, t)
            for h in (90, 180):
                fast = payoff(scene, clock, count, h)
                slow = ledger(scene.world, layer, (clock, count), h)
                for k, v in slow.items():
                    np.testing.assert_array_equal(fast[k], v)
                examples += n
    return examples
