"""Blind action traces. A dossier consists of independent public situations with private history."""
from dataclasses import dataclass

import numpy as np

from tools.per_vm import Machine
from tools.roster import COMMANDERS
from training.per_eval import setup

SCENES = ('pledge', 'near', 'distant', 'betrayal', 'recent_danger', 'known_waypoint',
          'unknown_waypoint', 'guards', 'small_army', 'siege', 'gifts', 'reinforcement')
EVENTS = ('hold', 'regular', 'worker_a', 'worker_b', 'ally_a', 'ally_b', 'waypoint')
KITS = ('38', '24', '93')
S = len(SCENES)


@dataclass
class Witness:
    history: dict
    board: dict
    points: np.ndarray
    slots: np.ndarray
    scene: np.ndarray


def situations(n, seed, kit='38', solo=False):
    if kit not in KITS or n < 1:
        raise ValueError('unknown formation or empty dossier')
    rng = np.random.default_rng(seed)
    total = n*S
    rows = np.arange(total)
    scene = rows % S
    seats = rng.random((total, 8)).argsort(axis=1)+1
    me, ea, eb, fa, fb = seats[:, :5].T
    ally = np.isin(scene, (0, 1, 2, 10)) & (not solo)
    two_friends = (scene == 10) & (not solo)
    two_foes = np.isin(scene, (3, 11))
    former = (scene == 3) & (not solo)
    x = setup(total, me, (ea,))
    active = x['player-in-game',]
    rel = x['stance-toward',]
    for flag, slot, value in ((two_foes, eb, 1), (ally, fa, 2), (two_friends, fb, 2)):
        active[rows[flag], slot[flag]] = True
        rel[rows[flag], slot[flag]] = value
    # All roles are sampled without replacement. Unfilled seats may be neutral or absent.
    size = rng.integers(active.sum(axis=1), 9)
    for j in range(2, 8):
        slot = seats[:, j]
        neutral = (~active[rows, slot]) & (active.sum(axis=1) < size)
        active[rows[neutral], slot[neutral]] = True
        rel[rows[neutral], slot[neutral]] = 3
    np.testing.assert_equal(active.sum(axis=1), size)
    x['players-stance',] = rel.copy()
    x['game-time',] = 1200
    previous = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in x.items()}
    previous['game-time',] = 1185
    for key in ('stance-toward', 'players-stance'):
        previous[key,][rows[former], ea[former]] = 2
    previous['town-under-attack',] = scene == 4
    x['town-under-attack',] = np.zeros(total, bool)

    home = rng.integers(80, 103, size=(total, 2))
    x['home-xy',] = previous['home-xy',] = home
    direction = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])
    rotation = rng.integers(0, 4, total)
    arms = direction[(rotation[:, None]+np.arange(4)) % 4]
    d = rng.integers(13, 24, (total, 4))
    distant = np.isin(scene, (5, 6))
    d[distant, 0] = rng.integers(30, 70, distant.sum())
    far_call = scene != 1
    d[far_call, 2] = rng.integers(33, 71, far_call.sum())
    points = home[:, None, :]+arms*d[:, :, None]
    waypoint = home+arms[:, 0]*12
    landmarks = np.concatenate((points, waypoint[:, None]), axis=1)
    x['visible-xy',] = np.where((scene == 5)[:, None, None], waypoint[:, None, :], -1)

    def field(name, arg=None):
        key = (name,) if arg is None else (name, arg)
        x[key] = a = np.zeros((total, 9), int)
        return a

    report = field('players-unit-type-count', 'villager')
    guards = field('players-unit-type-count', '93')
    guarded = np.isin(scene, (3, 7, 9, 11))
    guards[rows[guarded], ea[guarded]] = rng.integers(3, 6, guarded.sum())
    previous['players-unit-type-count', 'villager'] = report.copy()
    earlier = scene == 11
    previous['players-unit-type-count', 'villager'][rows[earlier], ea[earlier]] = 1
    threats = np.full((total, 4), -1)
    threats[earlier, 0] = 500
    threats[earlier, 1] = ea[earlier]
    x['threat',] = threats
    coords = x['worker-xy',] = np.full((total, 9, 2), -1)
    visible = x['worker-visible',] = np.zeros((total, 9), bool)
    for index, slot, sees in ((0, ea, ~np.isin(scene, (8, 9, 10))), (1, eb, two_foes)):
        report[rows[sees], slot[sees]] = 1
        visible[rows[sees], slot[sees]] = True
        coords[rows[sees], slot[sees]] = points[sees, index]

    flare = x['flare-xy',] = np.full((total, 9, 2), -1)
    for enabled, slot, index in ((ally, fa, 2), (two_friends, fb, 3)):
        flare[rows[enabled], slot[enabled]] = points[enabled, index]
    x['unit-type-count', '274'] = ally.astype(int)+two_friends
    gifts = field('food-given')
    reward = ally & ((scene == 10) | ((scene == 2) & (rng.random(total) < .75)))
    gifts[rows[reward], fa[reward]] = 100
    for seat in range(1, 9):
        previous['taunt-detected', str(seat), '231'] = ally & (scene == 0) & (fa == seat)
        x['taunt-detected', str(seat), '232'] = (ally & (fa == seat)) | (two_friends & (fb == seat))

    counts = rng.integers(6, 19, total)
    for which, low, high in ((7, 8, 17), (8, 8, 13), (9, 13, 22)):
        affected = scene == which
        counts[affected] = rng.integers(low, high, affected.sum())
    x['military-population',] = counts
    x['unit-type-count', kit] = np.minimum(counts-3, rng.integers(3, 7, total))
    return Witness(previous, x, landmarks, seats, scene)


def observe(reader, witness):
    """Do not use logs, goals, message contents, strategic numbers or script metadata."""
    m = Machine(reader, len(witness.scene))
    m.scan(witness.history)
    m.scan(witness.board)
    assault = m.orders['attack-now',]
    directed = m.signals.troops > 0
    matches = (m.signals.point[:, None] == witness.points).all(axis=-1)
    if ((assault+directed > 1).any() or not np.array_equal(matches.sum(axis=1), directed)):
        raise AssertionError('no unambiguous public action')
    if np.any(directed & ((m.signals.troops < 3) |
                          (witness.board['military-population',]-m.signals.troops < 3))):
        raise AssertionError('no detachment or insufficient guard')
    return np.where(directed, 2+matches.argmax(axis=1), assault).reshape(-1, S)


def collect(readers, n, seed, kit='38', solo=False, batch=256):
    """Reuse identical situations across all six identities, grouping by observed dossier."""
    if len(readers) != len(COMMANDERS):
        raise ValueError('unexpected identity count')
    labels = np.random.SeedSequence(seed).spawn((n+batch-1)//batch)
    chunks = []
    for offset, stream in enumerate(labels):
        w = situations(min(batch, n-offset*batch), stream, kit, solo)
        chunks.append(np.stack([observe(reader, w) for reader in readers], axis=1))
    return np.concatenate(chunks, axis=0)
