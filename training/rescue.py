"""One commitment, two fronts, three independent players, a single issued detachment."""
from dataclasses import dataclass, fields

import numpy as np

from tools.per_vm import Machine
from tools.relations import book
from training.field_economy import Gathering, RATES
from training.lines import HP, SHOTS, VALUE
from training.per_eval import setup

N = 1024
T = 90
SEED = 930500
ARMS = ('knights', 'crossbows', 'pikes')
UNIT = {38: 0, 24: 2, 358: 1}
SPEED = {38: 1.35, 24: .96, 358: .90}
RELOAD = {38: 2, 24: 2, 358: 3}
HIT = SHOTS[0]
SPEAR = 4


@dataclass
class Encounter:
    # Ordered seats and resources here denote roles for this one three-party test.
    seats: np.ndarray
    allied: np.ndarray
    wood: np.ndarray
    delay: np.ndarray
    gift: np.ndarray
    sight: np.ndarray
    guards: np.ndarray
    raiders: np.ndarray
    defence: np.ndarray
    duration: np.ndarray
    workers: np.ndarray
    cycle: np.ndarray
    soldiers: np.ndarray
    garrison: np.ndarray

    def __len__(self):
        return len(self.seats)

    def take(self, indices):
        return Encounter(*(getattr(self, f.name)[indices].copy() for f in fields(self)))


def sample(layer, n=N, *, seed=None):
    rng = np.random.default_rng(SEED+layer if seed is None else seed)
    role = rng.random((n, 8)).argsort(axis=1)[:, :3]+1
    distances = rng.integers(16, 71, (n, 2))
    allied = np.column_stack((64+distances[:, 0], np.full(n, 64)))
    wood = np.column_stack((np.full(n, 64), 64+distances[:, 1]))
    delay = rng.integers(8, 19, (n, 2))*(rng.random((n, 2)) < .20)
    return Encounter(role, allied, wood, delay, rng.random(n) < .25, rng.random(n) < .80,
                     rng.integers(0, 5, n), rng.integers(3, 7, n), rng.integers(0, 3, n),
                     rng.choice([24, 48, 72], n), rng.integers(5, 13, (n, 2)),
                     rng.integers(8, 13, (n, 2)), rng.integers(3, 7, n), rng.integers(3, 8, n))


@dataclass
class Mission:
    unit: int
    aid: np.ndarray
    count: np.ndarray
    destination: np.ndarray
    promised: np.ndarray
    broken: np.ndarray

    def take(self, indices):
        return Mission(self.unit, *(getattr(self, f.name)[indices].copy() for f in fields(self)[1:]))


def dispatch(reader, battle, layer, requested):
    """Replay positions and private inputs in the actual compiled script."""
    n = len(battle)
    rows = np.arange(n)
    me, friend, enemy = battle.seats.T
    native = tuple(UNIT)[layer]
    vm = Machine(reader, n)
    x = setup(n, me, (enemy,), (friend,))
    x['game-time',] = 300
    x['current-age',] = 1
    for i in range(1, 9):
        x['taunt-detected', str(i), '231'] = requested & (friend == i)
    vm.scan(x)
    x = setup(n, me, (enemy,), (friend,))
    x['game-time',] = 315
    for i in range(1, 9):
        x['taunt-detected', str(i), '232'] = friend == i
    x['military-population',] = battle.soldiers+battle.garrison
    x['unit-type-count', str(native)] = battle.soldiers
    x['unit-type-count', '274'] = 1
    x['home-xy',] = np.full((n, 2), 64)
    x['flare-xy',] = np.full((n, 9, 2), -1)
    x['flare-xy',][rows, friend] = battle.allied
    x['worker-xy',] = np.full((n, 9, 2), -1)
    x['worker-xy',][rows, enemy] = battle.wood
    for feature, seen in ((('worker-visible',), battle.sight),
                          (('players-unit-type-count', 'villager'), battle.sight),
                          (('players-unit-type-count', '93'), battle.guards),
                          (('food-given',), battle.gift*100)):
        x[feature] = np.zeros((n, 9), dtype=seen.dtype)
        x[feature][rows, enemy if feature != ('food-given',) else friend] = seen
    vm.scan(x)
    order = vm.signals
    aid = (order.point == battle.allied).all(axis=1)
    raid = (order.point == battle.wood).all(axis=1)
    if not (aid ^ raid).all() or (raid & ~battle.sight).any():
        raise ValueError('missing, ambiguous or invisible target')
    if not (order.sent == native).all() or (order.troops > battle.soldiers).any():
        raise ValueError('unavailable troops')
    if ((order.troops < 3) | (x['military-population',]-order.troops < 3)).any():
        raise ValueError('invalid recruitment')
    if vm.orders[('attack-now',)].any():
        raise ValueError('simultaneous direct and engine orders')

    def ledger(key):
        log = np.stack([vm.goals[getattr(book(i), key)] for i in range(1, 9)], axis=1)
        np.testing.assert_array_equal(log.sum(axis=1), log[rows, friend-1])
        return log[rows, friend-1].astype(bool)

    honored, broken = ledger('honored'), ledger('broken')
    if (honored & raid).any() or (broken & aid).any():
        raise ValueError('diplomatic account does not match actual order')
    return Mission(int(order.sent[0]), aid, order.troops.copy(), order.point.copy(), honored | broken, broken)


def remaining(hit_points, unit):
    return (hit_points+HP[unit]-1)//HP[unit]


def run(battle, mission, trace=None, *, horizon=T):
    """Simultaneous damage. A team cannot redirect the same soldiers to the other front."""
    n = len(battle)
    a, u = mission.aid, UNIT[mission.unit]
    dest = np.where(a[:, None], battle.allied, battle.wood)
    np.testing.assert_array_equal(dest, mission.destination)
    travel = np.ceil(np.linalg.norm(dest-64, axis=1)/SPEED[mission.unit]).astype(int)
    eta = travel+np.where(a, battle.delay[:, 0], battle.delay[:, 1])
    our = mission.count*HP[u]
    raid = battle.raiders*HP[0]
    friendly = battle.defence*HP[SPEAR]
    defence = battle.guards*HP[SPEAR]
    dealt = np.zeros(n)
    caught = np.zeros(n, bool)
    idle = np.zeros((n*2, 3), int)
    idle[:n, 2] = battle.workers[:, 0]
    idle[n:, 1] = battle.workers[:, 1]
    interval = battle.cycle.T.reshape(-1)
    economy = Gathering(idle, interval, np.repeat([2, 1], n))
    stock = np.zeros((n*2, 3), int)
    for t in range(horizon):
        force = remaining(our, u)*(t >= eta)
        help_here, at_wood = force*a, force*~a
        soldiers = remaining(raid, 0)*(t < battle.duration)
        home, guard = remaining(friendly, SPEAR), remaining(defence, SPEAR)
        combat = (soldiers > 0) & (help_here > 0)
        caught |= combat
        attacks = (t-eta) % RELOAD[mission.unit] == 0
        # Pressure is decided with pre-salvo counts on both fronts.
        economy.work(t, np.concatenate((soldiers > home+help_here, at_wood > guard)))
        economy.deliver(t+1, stock)
        # At the mine the local spears were engaged before the relief arrived.
        dealt_here = help_here*attacks*HIT[0, u]
        allied_shots = home*(t % 3 == 0)*HIT[0, SPEAR]
        total = (dealt_here+allied_shots)*(soldiers > 0)
        damage = np.minimum(raid, total)
        dealt += damage*dealt_here/np.maximum(1, total)
        raid -= damage
        hit_local = np.minimum(friendly, soldiers*(t % 2 == 0)*HIT[SPEAR, 0])
        hit_aid = np.minimum(our, soldiers*(t % 2 == 0)*(home == 0)*combat*HIT[u, 0])
        friendly -= hit_local
        # At the woodline both sides' clocks begin at first contact.
        hit_guard = np.minimum(defence, at_wood*attacks*HIT[SPEAR, u])
        hit_raid = np.minimum(our, guard*((t-eta) % 3 == 0)*(at_wood > 0)*HIT[u, SPEAR])
        defence -= hit_guard
        if (hit_aid*hit_raid).any():
            raise AssertionError('double presence')
        our -= hit_aid+hit_raid
        if trace is not None:
            trace.append(dict(t=t, location='road' if t < eta[0] else 'mine' if a[0] else 'wood',
                              hp=int(our[0]), attackers=int(raid[0]), attackers_present=bool(soldiers[0]),
                              allies=int(friendly[0]), guards=int(defence[0]),
                              mine_idle=int(economy.idle[0]), wood_idle=int(economy.idle[n])))
    economy.audit()
    np.testing.assert_array_equal(stock, economy.delivered)
    if np.minimum.reduce([our, friendly, defence, raid]).min() < 0:
        raise AssertionError('negative strength')
    # A shadow ledger measures only complete loads that would have been available by T.
    potential = (idle*RATES*((horizon//interval)*interval)[:, None])//100
    loss = (potential-stock).sum(axis=1)
    if loss.min() < 0 or loss[n:][a].any() or (dealt[~a] != 0).any():
        raise AssertionError('inconsistent accounting across fronts')
    raid_damage = battle.raiders*HP[0]-raid
    guard_damage = (battle.guards*HP[SPEAR]-defence)*VALUE[SPEAR]
    ally_damage = (battle.defence*HP[SPEAR]-friendly)*VALUE[SPEAR]
    paid = (mission.count*HP[u]-our)*VALUE[u]
    personal = dealt*VALUE[0]+guard_damage+loss[n:]-paid
    other = (raid_damage-dealt)*VALUE[0]-ally_damage-loss[:n]
    team = personal+other
    np.testing.assert_allclose(team, raid_damage*VALUE[0]+guard_damage+loss[n:]-loss[:n]-paid-ally_damage,
                               atol=1e-8)
    return dict(aid=a.astype(int), broken=mission.broken.astype(int), promised=mission.promised.astype(int),
                sent=mission.count, arrived=(a & (eta < horizon)).astype(int), caught=caught.astype(int),
                transit=(eta >= horizon).astype(int), travel=eta, died=mission.count-remaining(our, u),
                damage=paid, dealt=dealt*VALUE[0]+guard_damage, ally_damage=ally_damage,
                mine_idle=economy.idle[:n], wood_idle=economy.idle[n:],
                gold_loss=loss[:n], wood_loss=loss[n:], personal=personal, ally=other, team=team)
