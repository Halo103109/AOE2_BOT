"""Two simultaneous fronts of one observed raid, with an explicit marching clock."""
from dataclasses import dataclass, fields

import numpy as np

from training.field_economy import Depot, Gathering
from training.lines import HP, SHOTS, STEP, VALUE

DURATION = 120
CELLS = [(terrain, reserve, road) for terrain in ('open', 'choke', 'poor')
         for reserve in (False, True) for road in ('near', 'far')]
# Knight, pikeman, crossbow, elite skirmisher, spearman, archer, skirmisher.
# Extra column 7 retains an independent wounded knight after the group
# returns. Combining two partially damaged stacks can silently lose one unit.
KINDS = np.array([0, 1, 2, 3, 4, 5, 6, 0])
CAPACITY = HP[KINDS]
COVER = np.array([1., 1.5, .5, .3, 1., .3, .2, 1.])
MELEE = (0, 7, 1, 4)
RELOAD = np.array([2, 3, 2, 3, 3, 2, 3, 2])
PRIMARY = SHOTS[0]


@dataclass
class Scene:
    # First dimension is always the game. In paired fields the second is
    # owner of the gold mine, then owner of the lumber camp.
    observed: np.ndarray
    stock: np.ndarray
    workers: np.ndarray
    delivery: np.ndarray
    travel: np.ndarray
    forces: np.ndarray
    guards: np.ndarray
    guard_eta: np.ndarray
    release: np.ndarray
    blocked: np.ndarray
    invasion: np.ndarray
    feint: np.ndarray
    duration: np.ndarray

    def __len__(self):
        return len(self.observed)

    def take(self, order):
        return Scene(*(getattr(self, f.name)[order].copy() for f in fields(self)))


def draw(n, seed, terrain='open', reserve=False, road='near'):
    if n <= 0 or (terrain, reserve, road) not in CELLS:
        raise ValueError('unknown raid condition')
    rng = np.random.default_rng(seed)
    eta = rng.integers(18, 56, n)
    road_s = rng.integers(12, 23, n) if road == 'near' else rng.integers(23, 35, n)
    choke = np.full(n, terrain == 'choke')
    guards = np.column_stack((np.full(n, 2 if reserve else 0), rng.integers(0, 4, n)))
    engaged = (guards[:, 1] > 0) & (rng.random(n) < .50)
    forces = rng.integers(2, 6, (n, 2))
    relief = rng.integers(17, 35, n)
    guard_eta = np.column_stack((relief, np.where(engaged, 0, rng.integers(5, 14, n))))
    stock = rng.integers([75, 55, 55], [240, 231, 176], (n, 2, 3))
    if terrain == 'poor':
        stock[:, 0, 2] %= 25
    workers = rng.integers([9, 6, 4], [16, 13, 11], (n, 2, 3))
    workers[:, 1, 1] = rng.integers(2, 13, n)
    urgency = 1-np.minimum(stock[:, 0, 2]/175, 1)
    exposure = 1-guards[:, 0]/4
    pressure = guards[:, 1]/3
    local = np.column_stack((eta, road_s, choke, engaged, workers[:, 1, 1], pressure, urgency, exposure))
    delay = np.ceil((1+5*choke+3*engaged)*(.35+rng.random(n))).astype(int)
    jammed = rng.random(n) < (.04+.50*choke*pressure)
    blocked = jammed * rng.integers(3, 10, n)
    return Scene(local, stock, workers, rng.integers(8, 13, (n, 2)), rng.integers(6, 12, (n, 2)),
                 forces, guards, guard_eta, delay, blocked, eta+rng.integers(-4, 5, n),
                 rng.random(n) < .15, rng.choice([24, 48, 72], n))


def stack(x):
    return np.concatenate((x[:, 0], x[:, 1]))


def swap(x):
    return np.concatenate((x[len(x)//2:], x[:len(x)//2]))


class World:
    """At each node a local defending army faces one opposing mobile knight group.

    Rows :n describe the mine; rows n: describe the lumber camp. No state
    from a different game can be an eligible target or provide reinforcements.
    """
    def __init__(self, scene, wait, *, invest=True, shift=True, train=True):
        self.scene = s = scene
        self.n = n = len(s)
        self.wait = np.broadcast_to(wait, (n,)).copy()
        if self.wait.dtype.kind not in 'iu' or (self.wait < 0).any() or (self.wait > 18).any():
            raise ValueError('wait must be an integer from 0 to 18')
        self.invest, self.shift, self.train = invest, shift, train
        self.road = s.observed[:, 1].astype(int)
        self.depart = self.wait+s.release
        self.cross = self.depart+(self.road+1)//2
        self.reach = self.depart+self.road+s.blocked
        self.arrived = np.full(n, -1)
        self.gone = np.full(n, -1)
        self.gather = Gathering(stack(s.workers), stack(s.delivery),
                                np.repeat([2, 1], n))
        self.depot = Depot(stack(s.stock), stack(s.travel))
        self.reserves = stack(s.guards)
        self.reserve_eta = stack(s.guard_eta)
        self.knights = stack(s.forces[:, ::-1])*HP[0]
        self.returned = np.zeros(2*n)
        self.initial = stack(s.forces)+self.reserves
        self.dead = np.zeros(n*2, dtype=int)
        self.hurt = np.zeros(n*2)
        self.limit = np.tile(np.where(s.observed[:, 2] > 0, 2, 100), 2)
        self.clock = 0
        self.checked = False
        self.records = []

    def phase(self, t):
        """An exclusive position per home-bound group. Only surviving groups can arrive."""
        lost_here = (self.arrived >= 0) & (self.returned[:self.n] == 0)
        return np.select((lost_here, self.arrived >= 0, self.gone >= 0, t < self.wait, t < self.depart,
                          t < self.cross, t < self.cross+self.scene.blocked),
                         ('lost_at_mine', 'mine', 'lost', 'lumber', 'disengage', 'track', 'junction'), 'return')

    def movement(self, t):
        n = self.n
        # Transfer one whole group between ledgers. No cloning or respawn.
        rows = np.flatnonzero((self.reach == t) & (self.knights[n:] > 0))
        self.returned[rows] = self.knights[n+rows]
        self.knights[n+rows] = 0
        self.arrived[rows] = t
        join = np.flatnonzero((self.reserve_eta == t) & (self.reserves > 0))
        self.depot.place(join, np.full(len(join), 4), self.reserves[join])
        self.reserves[join] = 0

    def encounters(self, t):
        s = self.scene
        at_mine = ~s.feint & (s.invasion <= t) & (t < s.invasion+s.duration)
        at_wood = t < self.depart
        present = np.concatenate((at_mine, at_wood)) & (self.knights > 0)
        pressing = present.copy()
        pressing[self.n:] &= t < self.wait
        return present, pressing

    def observe(self, t, present):
        """Only report direct contact and the initial scout report."""
        n = self.n
        count = np.ceil(self.knights/HP[0])
        if t == 0:
            self.depot.last_seen[:n, 0] = self.scene.forces[:, 1]
            self.depot.last_seen[:n, 4] = self.scene.guards[:, 1]
        self.depot.last_seen[present, 0] = count[present]
        observed = swap(present)
        # Retain the last contact once the detachment leaves sight.
        self.depot.last_seen[observed, 1:] = swap(np.ceil(self.depot.hp/HP))[observed, 1:]
        return count

    def observation(self, t):
        """Local extension for later optimal stopping. Never includes latent route shocks."""
        n = self.n
        remaining = np.ceil(self.knights[n:]/HP[0])
        opposition = np.ceil(self.depot.hp[n:]/HP)
        on_site = (remaining > 0) & (t < self.depart)
        seen = np.where(on_site[:, None], opposition, self.depot.last_seen[:n])
        return np.column_stack((self.scene.observed, np.full(n, t), remaining,
                                self.knights[n:]/HP[0], seen[:, 1]+seen[:, 4],
                                seen[:, [2, 3, 5, 6]].sum(axis=1),
                                self.scene.forces[:, 1], self.depot.stock[:n, 2],
                                self.gather.active[:n, 2], self.reserves[:n],
                                np.where(self.reserves[:n] > 0, self.reserve_eta[:n]-t, 0),
                                np.ceil(self.depot.hp[:n]/HP).sum(axis=1)+np.ceil(self.returned[:n]/HP[0])))

    def hit(self, t, present, pressing, mounted):
        """Compute both salvos before applying either. Fighting on the road is impossible."""
        n = self.n
        defenders = np.column_stack((self.depot.hp, self.returned))
        before = np.ceil(defenders/CAPACITY)
        covered = (before*COVER).sum(axis=1)
        suppressed = pressing & (mounted > covered)
        ranks = before.copy()
        space = self.limit.copy()
        for u in MELEE:
            ranks[:, u] = np.minimum(ranks[:, u], space)
            space -= ranks[:, u].astype(int)
        attacks = PRIMARY[0, KINDS]*(t % RELOAD == 0)
        against_raider = np.minimum(self.knights, (ranks*attacks).sum(axis=1)*present)
        against_home = np.zeros(2*n)
        losses = np.zeros(2*n, dtype=int)
        if t % RELOAD[0] == 0:
            target = (defenders*VALUE[KINDS]).argmax(axis=1)
            idx = np.arange(n*2), target
            damage = np.minimum(self.limit, mounted)*PRIMARY[KINDS[target], 0]*pressing
            actual = np.minimum(defenders[idx], damage)
            defenders[idx] -= actual
            self.depot.hp[:] = defenders[:, :-1]
            self.returned[:] = defenders[:, -1]
            against_home = actual*VALUE[KINDS[target]]
            losses = (before[idx]-np.ceil(defenders[idx]/CAPACITY[target])).astype(int)
        self.knights -= against_raider.astype(int)
        mounted_dead = (mounted-np.ceil(self.knights/HP[0])).astype(int)
        self.dead += losses+swap(mounted_dead)
        self.hurt += against_home+swap(against_raider)*VALUE[0]
        self.gone[mounted_dead[n:].astype(bool) & (self.knights[n:] == 0)] = t
        return suppressed

    def audit(self):
        self.gather.audit()
        self.depot.audit(self.gather)
        current = np.ceil(self.depot.hp/HP).sum(axis=1) + self.reserves
        current += (self.depot.enroute >= 0).sum(axis=1)
        current += swap(np.ceil(self.knights/HP[0]))
        current += np.ceil(self.returned/HP[0])
        np.testing.assert_array_equal(current+self.dead, self.initial+self.depot.trained.sum(axis=1))
        if (self.knights < 0).any() or (self.depot.hp < 0).any() or (self.returned < 0).any():
            raise AssertionError('negative hp')
        if np.any((self.arrived >= 0) & (self.gone >= 0)):
            raise AssertionError('a destroyed group reached its destination')
        if np.any((self.arrived >= 0) & (self.arrived != self.reach)):
            raise AssertionError('impossible travel time')
        self.checked = True

    def simulate(self, seconds=DURATION, *, verify=False, trace=None, record=False, capture=None):
        if self.clock != 0 or not 1 <= seconds <= DURATION:
            raise ValueError('use a new world for each intervention')
        gather, depot, n = self.gather, self.depot, self.n
        for t in range(seconds+1):
            self.clock = t
            if t:
                gather.deliver(t, depot.stock)
            gather.arrive(t)
            depot.arrive(t)
            self.movement(t)
            if t == seconds:
                break
            present, pressing = self.encounters(t)
            mounted = self.observe(t, present)
            if record and t <= 18 and t % 2 == 0:
                obs = self.observation(t)
                self.records.append(obs if capture is None else obs[capture])
            choices = None
            if t % STEP == 0:
                gather.allocate(t, depot.stock, self.invest, self.shift)
                if self.train:
                    choices = depot.decision(swap(mounted)+np.ceil(self.returned/HP[0]), self.reserves)
                    depot.produce(choices)
            stopped = self.hit(t, present, pressing, mounted)
            gather.work(t, stopped)
            depot.tick()
            if verify:
                self.audit()
            if trace is not None:
                trace.append(self.snapshot(0, choices))
        if verify:
            self.audit()
        advantage = gather.delivered.sum(axis=1)-self.hurt
        return dict(utility=advantage[:n]-advantage[n:], arrived=self.arrived.copy(),
                    lost_enroute=self.gone >= 0, mine_idle=gather.idle[:n], lumber_idle=gather.idle[n:],
                    own_damage=self.hurt[:n], enemy_damage=self.hurt[n:],
                    losses=self.dead[:n], enemy_losses=self.dead[n:], gold=gather.delivered[:n, 2],
                    own_income=gather.delivered[:n].sum(axis=1), enemy_income=gather.delivered[n:].sum(axis=1),
                    trained=depot.trained[:n].sum(axis=1), idle_lanes=depot.idle[:n],
                    gold_hold=depot.stable_gold_short[:n], villagers=gather.births[:n])

    def snapshot(self, i, choices):
        n, t = self.n, self.clock
        return dict(t=t, phase=str(self.phase(t)[i]), hp=int(self.knights[i+n]),
                    relief_hp=int(self.returned[i]),
                    home_hp=self.depot.hp[i].astype(int).tolist(), mine_idle=int(self.gather.idle[i]),
                    lumber_idle=int(self.gather.idle[n+i]), stock=self.depot.stock[i].tolist(),
                    delivered=self.gather.delivered[i].tolist(), pending=self.gather.haul[i].tolist(),
                    action=None if choices is None else int(choices[i]),
                    queue=self.depot.eta[i].tolist(), losses=int(self.dead[i]))
