"""A paired relief counterfactual with screen, staggered ranged contact and mine income."""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from tools.escort import VARIANTS
from tools.generals import SALADIN
from tools.per_program import PULSE
from tools.per_vm import Machine, Reader
from tools.relations import book
from tools.relay import render
from training.field_economy import Gathering, RATES
from training.per_eval import setup
from training.relay import inbox, scenario
from training.rescue import Encounter, HIT, HP, Mission, RELOAD, SPEAR, SPEED, T, UNIT, VALUE, remaining, run

TYPES = ('knights', 'pikes', 'crossbows', 'knights_and_crossbows')
K, P, X = 0, 1, 2
NATIVE = np.array([38, 358, 24])
RELOADS = np.asarray([RELOAD[i] for i in NATIVE])
SPEEDS = np.asarray([SPEED[i] for i in NATIVE])


@dataclass
class Field:
    battle: Encounter
    force: np.ndarray
    intelligence: np.ndarray
    stock: np.ndarray
    leave: np.ndarray
    slow: np.ndarray
    fast: np.ndarray
    throws: np.ndarray

    def __len__(self):
        return len(self.force)


def army(kind, size):
    out = np.column_stack([(kind == i)*size for i in (K, P, X)])
    mixed = kind == 3
    out[mixed, K] = (size[mixed]+1)//2
    out[mixed, X] = size[mixed]//2
    np.testing.assert_equal(out.sum(axis=1), size)
    return out


def draw(seed, n, kind, misplaced=False):
    a, b, c = np.random.SeedSequence(seed).spawn(3)
    world, bus = scenario(1, a.generate_state(1)[0], n)
    rng = np.random.default_rng(b)
    force = army(np.full(n, kind), world.raiders)
    observed = army(rng.integers(0, 4, n), rng.integers(3, 7, n))
    category = rng.integers(0, 4, n)
    if not misplaced:
        observed[category <= 1] = force[category <= 1]
        observed[category == 2] = 0
    stock = np.column_stack((np.zeros(n, int), rng.integers(3, 7, n), world.soldiers))
    leave = rng.integers(0, 3, n)
    fast = np.maximum(bus.message, bus.marker)
    received = bus.source_phase+fast
    slow = received+(bus.target_phase-received) % 15
    throws = np.random.default_rng(c).integers(0, 100, size=(T, 2, n, 6), dtype=np.int8)
    return Field(world, force, observed, stock, leave, slow, fast, throws)


@lru_cache(None)
def script(key):
    return Reader(render(SALADIN, priority=VARIANTS[key]))


def order(field, key, urgent, *, extra=(), eligible=None):
    """Ask a real generated controller. It only sees its own army and the public report."""
    n = len(field)
    rows = np.arange(n)
    b = field.battle
    me, ally, enemy = b.seats.T
    vm = Machine(script(key), n)
    before = setup(n, me, (enemy,), (ally,))
    before['game-time',] = 1200
    inbox(before, ally, True, 231)
    vm.scan(before)
    x = setup(n, me, (enemy, *extra), (ally,))
    x['home-xy',] = np.full((n, 2), 64)
    x['game-time',] = 1204 if urgent else 1215
    x['military-population',] = total = field.stock.sum(axis=1)+field.leave
    x['unit-type-count', '274'] = 1
    inbox(x, ally, True, 232)
    x['flare-xy',] = np.full((n, 9, 2), -1)
    x['flare-xy',][rows, ally] = b.allied
    for j, unit in enumerate(NATIVE):
        x['unit-type-count', str(unit)] = field.stock[:, j]
        seen = np.zeros((n, 9), int)
        seen[rows, enemy] = field.intelligence[:, j]
        x['players-unit-type-count', str(unit)] = seen
        if eligible is not None:
            x['eligible', str(unit)] = eligible[:, j]
    vm.scan(x)
    out = vm.signals
    np.testing.assert_equal(vm.goals[PULSE], int(not urgent))
    np.testing.assert_equal(out.point, b.allied)
    if not np.isin(out.sent, NATIVE).all() or np.any(vm.orders['attack-now',]):
        raise ValueError('incorrect command')
    if np.any(total-out.troops < 3) or np.any(out.troops < 3):
        raise ValueError('inadequate guard or detachment')
    for i in range(1, 9):
        np.testing.assert_equal(vm.goals[book(i).honored], (ally == i))
    index = np.array([UNIT[i] for i in out.sent])
    if (out.troops > field.stock[rows, index]).any():
        raise ValueError('invented soldiers')
    return index, out.troops.copy()


def dispatch(field):
    results = {}
    mask = (field.intelligence[:, K] >= 3) & (field.intelligence[:, X] < 3)
    for key, condition in (('original', False), ('pikes', True), ('reported', mask)):
        a = order(field, key, False)
        d = order(field, key, True)
        np.testing.assert_equal(a, d)
        unit, count = a
        np.testing.assert_equal(unit, np.where(condition, P, X))
        cap = np.where(field.stock.sum(axis=1)+field.leave < 9, 3, 6)
        np.testing.assert_equal(count, np.minimum(cap, field.stock[np.arange(len(field)), unit]))
        results[key] = a
    return results


def duel(field, units, issued, radius=5, accuracy=85, extra=0):
    """Both forces start on opposite sides of the mine. One volley never spills to a second type."""
    if radius < 0 or not 0 <= accuracy <= 100 or extra < 0:
        raise ValueError('invalid sensitivity setting')
    b = field.battle
    n = len(b)
    rows = np.arange(n)
    u, count = units
    if not (np.isin(u, np.arange(3)).all() and ((count >= 3) & (count <= 6)).all()):
        raise ValueError('unsupported force')
    dist = np.linalg.norm(b.allied-64, axis=1)
    start = issued+b.delay[:, 0]
    # March to weapon range. A stationary ranged unit can be engaged by local melee only
    # after the latter has dealt with the home guard and covered the remaining gap.
    reach = radius*(u == X)
    opens = start+np.ceil(np.maximum(0, dist-reach)/SPEEDS[u]).astype(int)
    ranged_in = start+np.ceil(np.maximum(0, dist-radius)/SPEEDS[u]).astype(int)
    close = np.ceil(np.minimum(dist, reach)[:, None]/SPEEDS[:2]).astype(int)
    close += extra*(reach[:, None] > 0)
    melee_eta = opens[:, None]+close
    enemy = field.force*HP[:3]
    ours = count*HP[u]
    local = b.defence*HP[SPEAR]
    farmers = np.zeros((n, 3), int)
    farmers[:, 2] = b.workers[:, 0]
    interval = b.cycle[:, 0]
    econ = Gathering(farmers, interval, np.full(n, 2))
    vault = np.zeros_like(farmers)
    dealt = np.zeros((n, 3))
    caught = np.zeros(n, bool)
    first = np.full(n, T)
    for t in range(T):
        alive = remaining(ours, u)
        local_count = remaining(local, SPEAR)
        present = (t < b.duration)
        army_count = ((enemy+HP[:3]-1)//HP[:3])*present[:, None]
        targets = army_count.sum(axis=1)
        target = (army_count > 0).argmax(axis=1)
        # A guard still fighting blocks further melee approach across the last few tiles.
        delayed = (local_count > 0) & (t >= opens) & (reach > 0)
        melee_eta[delayed] += 1
        in_range = np.column_stack((t >= melee_eta, t >= ranged_in))
        contact = (in_range & (army_count > 0)).any(axis=1) & (alive > 0)
        can_fire = (t >= opens) & (alive > 0) & present & (targets > 0)
        engaged = contact | can_fire
        first[engaged & ~caught] = t
        caught |= engaged
        econ.work(t, targets > local_count+contact*alive)
        econ.deliver(t+1, vault)
        # Use the same uniforms for shared soldiers in every counterfactual.
        attempts = alive*can_fire*((t-opens) % RELOADS[u] == 0)
        home = local_count*(t % 3 == 0)
        incoming = army_count*(t % RELOADS == 0)
        if accuracy != 100:
            ranks = np.arange(6)
            hits = (field.throws[t, 0] < accuracy) & (ranks < attempts[:, None])
            attempts = np.where(u == X, hits.sum(axis=1), attempts)
            shots = (field.throws[t, 1] < accuracy) & (ranks < incoming[:, X, None])
            incoming[:, X] = shots.sum(axis=1)
        ours_total = attempts*HIT[target, u]
        attack = (ours_total+home*HIT[target, SPEAR])*(targets > 0)
        damage = np.minimum(attack, enemy[rows, target])
        dealt[rows, target] += damage*ours_total/np.maximum(1, attack)
        enemy[rows, target] -= damage
        to_guard = (incoming*HIT[SPEAR, :3]).sum(axis=1)
        to_relief = (incoming*in_range*HIT[u, :3]).sum(axis=1)
        local -= np.minimum(local, to_guard)
        ours -= np.minimum(ours, to_relief*(local_count == 0))
    econ.audit()
    np.testing.assert_array_equal(vault, econ.delivered)
    max_gold = farmers[:, 2]*RATES[2]*((T//interval)*interval)//100
    loss = max_gold-vault[:, 2]
    if any(v.min() < 0 for v in (ours, local, enemy, loss)):
        raise AssertionError('negative survivors or lost income')
    damage = (count*HP[u]-ours)*VALUE[u]
    ally = (b.defence*HP[SPEAR]-local)*VALUE[SPEAR]
    removed = field.force*HP[:3]-enemy
    if (dealt > removed+1e-8).any():
        raise AssertionError('damage exceeded target HP')
    personal = (dealt*VALUE[:3]).sum(axis=1)-damage
    other = ((removed-dealt)*VALUE[:3]).sum(axis=1)-ally-loss
    team = personal+other
    final = (enemy*VALUE[:3]).sum(axis=1)-(field.force*HP[:3]*VALUE[:3]).sum(axis=1)
    np.testing.assert_allclose(team+final+loss+damage+ally, 0, atol=1e-8)
    return dict(caught=caught.astype(int), mine_idle=econ.idle, damage=damage, gold_loss=loss,
                died=count-remaining(ours, u), personal=personal, ally=other, team=team, first=first, sent=count)


def legacy(field, units, issued):
    """Independent old, pure-knight accounting. Refuse to compare different worlds."""
    u, count = units
    if field.force[:, 1:].any() or np.any(u != u[0]):
        raise ValueError('legacy needs knights and a homogeneous response')
    b = field.battle
    delay = b.delay.copy()
    delay[:, 0] += issued
    yes = np.ones(len(b.seats), bool)
    mission = Mission(int(NATIVE[u[0]]), yes, count, b.allied, yes.copy(), ~yes)
    expected = run(replace(b, delay=delay), mission)
    observed = duel(field, units, issued, 0, 100)
    for k in observed.keys() & expected.keys():
        np.testing.assert_array_equal(observed[k], expected[k])
