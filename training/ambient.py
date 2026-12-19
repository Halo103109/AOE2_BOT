"""Observe anonymous orders in random situations without knowing their position in a script."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from tools.package_roster import FOLDER, bundles, read
from tools.per_vm import Machine
from training.per_eval import setup
from training.roster_eval import LABELS
from training.series_check import save

REPORT = FOLDER/'ambient.json'
GROUPS = ('mixed', 'no_allies', 'duel')
EVENTS = ('hold', 'regular', 'raid', 'help', 'patrol')
KIT = ('38', '24', '358', '93')
LENGTH = 24
PUBLIC = 48
RAYS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, -1), (-1, 1)])


@dataclass
class Situation:
    previous: dict
    now: dict
    context: np.ndarray
    boxes: tuple


def random_scene(n, seed, group):
    if group not in GROUPS or n < 1:
        raise ValueError('missing or unknown situation')
    rng = np.random.default_rng(seed)
    row = np.arange(n)
    slots = np.arange(9)
    seats = rng.random((n, 8)).argsort(axis=1)+1
    own = seats[:, 0]
    many = np.full(n, 2) if group == 'duel' else rng.integers(2, 9, n)
    now = setup(n, own, (seats[:, 1],))
    active = now['player-in-game',]
    relation = now['stance-toward',]
    for k in range(2, 8):
        taken = many > k
        places = row[taken], seats[taken, k]
        active[places] = True
        relation[places] = (rng.choice([1, 2, 3], taken.sum(), p=[.45, .40, .15])
                            if group == 'mixed' else 1)
    np.testing.assert_equal(active.sum(axis=1), many)
    now['players-stance',] = relation.copy()
    now['game-time',] = 1200
    previous = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in now.items()}
    previous['game-time',] = 1185
    enemy = relation == 1
    ally = (relation == 2) & (slots != own[:, None])
    betrayal = enemy & (rng.random((n, 9)) < .16) & (group == 'mixed')
    for key in ('stance-toward', 'players-stance'):
        previous[key,][betrayal] = 2
    previous['town-under-attack',] = threatened = rng.random(n) < .2
    now['town-under-attack',] = rng.random(n) < .06
    shape = (n, 9)
    claims = (ally | betrayal) & (rng.random(shape) < .5)
    call = ally & (rng.random(shape) < .55)
    beacon = ally & (rng.random(shape) < .8)
    for seat in range(1, 9):
        previous['taunt-detected', str(seat), '231'] = claims[:, seat]
        now['taunt-detected', str(seat), '232'] = call[:, seat]
    now['food-given',] = (ally & (rng.random(shape) < .25))*100
    previous['players-unit-type-count', 'villager'] = (enemy & ~betrayal & (rng.random(shape) < .30))*1
    previous['players-unit-type-count', '93'] = (enemy & ~betrayal & (rng.random(shape) < .15))*3
    sees = enemy & (rng.random(shape) < .49)
    stale = enemy & ~sees & (rng.random(shape) < .35)
    guards = enemy & (rng.random(shape) < .37)
    now['players-unit-type-count', 'villager'] = (sees | stale)*1
    now['players-unit-type-count', '93'] = guards*3
    now['worker-visible',] = sees
    threat = np.full((n, 4), -1)
    recent = rng.random(n) < .25
    threat[recent, 0] = rng.integers(0, 15001, recent.sum())
    threat[recent, 1] = seats[recent, 1]
    now['threat',] = threat
    previous['home-xy',] = now['home-xy',] = home = rng.integers(72, 96, size=(n, 2))
    # Unique direction for every possible operator. No two allies and foes can share a mark.
    rays = np.zeros((n, 9, 2), int)
    rays[row[:, None], seats] = RAYS
    d = rng.integers(13, 66, size=shape)
    marks = home[:, None]+d[..., None]*rays
    now['worker-xy',] = np.where((sees | stale)[..., None], marks, -1)
    now['flare-xy',] = np.where(beacon[..., None], marks, -1)
    now['unit-type-count', '274'] = beacon.sum(axis=1)
    delta = rays/np.maximum(1., np.linalg.norm(rays, axis=2, keepdims=True))
    staging = home[:, None]+np.rint(delta*12).astype(int)
    way_seen = enemy & (rng.random(shape) < .55)
    now['visible-xy',] = np.where(way_seen[..., None], staging, -1)
    count = now['military-population',] = rng.integers(5, 23, n)
    native = rng.integers(0, len(KIT), n)
    numbers = np.minimum(rng.integers(2, 8, n), count)
    for j, name in enumerate(KIT):
        now['unit-type-count', name] = numbers*(native == j)
    # A bystander can see the public situation, never a controller's selected target or scores.
    sight = (sees & ~guards).any(axis=1)*1+(sees & guards).any(axis=1)*2
    strength = (count >= 8)*1+(count >= 13)*1
    context = strength+3*sight+12*call.any(axis=1)+24*threatened
    return Situation(previous, now, context, (marks, staging, call & beacon, sees, way_seen))


def actions(reader, scene):
    vm = Machine(reader, len(scene.context))
    vm.scan(scene.previous)
    vm.scan(scene.now)
    regular = vm.orders['attack-now',]
    sent = vm.signals.troops > 0
    marks, midway, aid, visible, observed = scene.boxes
    hit = (vm.signals.point[:, None, :] == marks).all(axis=-1)
    step = (vm.signals.point[:, None, :] == midway).all(axis=-1)
    raid = (hit & visible).any(axis=1)
    help_ally = (hit & aid).any(axis=1)
    patrol = (step & observed & visible).any(axis=1)
    matched = raid*1+help_ally*1+patrol*1
    np.testing.assert_equal(matched, sent)
    if np.any(regular+sent > 1) or np.any((regular+sent > 0) & scene.now['town-under-attack',]):
        raise AssertionError('conflicting or unsafe advance')
    return regular+raid*2+help_ally*3+patrol*4


def collect(readers, n, seed, group, batch=128):
    results, context = [], []
    seeds = np.random.SeedSequence(seed).spawn((n+batch-1)//batch)
    for i, stream in enumerate(seeds):
        count = min(batch, n-i*batch)
        scene = random_scene(count*LENGTH, stream, group)
        result = [actions(script, scene).reshape(count, LENGTH) for script in readers]
        results.append(np.stack(result, axis=1))
        context.append(scene.context.reshape(count, LENGTH))
    return np.concatenate(results), np.concatenate(context)


def probabilities(train, public):
    events, state = train
    contexts = state if public else np.zeros_like(state)
    model = np.ones((PUBLIC if public else 1, len(EVENTS), events.shape[1]))
    for j in range(events.shape[1]):
        np.add.at(model[:, :, j], (contexts, events[:, j]), 1)
    return model/model.sum(axis=1, keepdims=True)


def identify(model, observations, seed, shuffle=False, *, paired=False):
    sample, context = observations
    rng = np.random.default_rng(seed)
    n, actors, length = sample.shape
    if length != LENGTH or actors != len(LABELS) or model.shape[-1] != actors:
        raise ValueError('unexpected observation shape')
    if shuffle:
        order = rng.random((n, actors)).argsort(axis=1)
        sample = sample[np.arange(n)[:, None], order]
    state = np.zeros_like(context) if len(model) == 1 else context
    increments = np.log(model[state[:, None, :], sample])
    cumulative = increments.cumsum(axis=2)
    truth = np.broadcast_to(np.arange(actors), (n, actors))
    out = {}
    for length in (1, 6, 12, 24):
        scores = cumulative[:, :, length-1]
        winners = np.isclose(scores, scores.max(axis=2, keepdims=True), rtol=0, atol=1e-12)
        predicted = np.where(winners, rng.random(scores.shape), -1).argmax(axis=2)
        matrix = np.zeros((actors, actors), int)
        np.add.at(matrix, (truth.ravel(), predicted.ravel()), 1)
        p = float((predicted == truth).mean())
        half = np.sqrt(np.log(40)/(2*n))
        out[str(length)] = dict(accuracy=round(p, 6), confusion=matrix.tolist(),
                                bounds=np.round([max(0, p-half), min(1, p+half)], 6).tolist(),
                                recalls=np.round(matrix.diagonal()/n, 6).tolist())
    if paired:
        return out, (predicted == truth).mean(axis=1)
    return out


def study(learn, test, seed):
    signals = test[0].transpose(1, 0, 2)
    result = dict(counts=[np.bincount(person.ravel(), minlength=len(EVENTS)).tolist()
                          for person in signals],
                  differences=(signals[:, None] != signals[None]).sum(axis=(2, 3)).tolist())
    for public, label in enumerate(('order', 'context')):
        model = probabilities(learn, public)
        rates = identify(model, test, seed)
        control = identify(model, test, seed+2000, True)
        result[label] = dict(real=rates, permutation={k: v['accuracy'] for k, v in control.items()})
        if max(result[label]['permutation'].values()) > .21:
            raise ValueError('inspect negative control')
        print(label, [v['accuracy'] for v in rates.values()], result[label]['permutation'], flush=True)
    return result


def evaluate(readers):
    details = {}
    for j, group in enumerate(GROUPS):
        a, b = 993001+j, 993101+j
        print(group, flush=True)
        train = collect(readers, 512, a, group)
        test = collect(readers, 1024, b, group)
        details[group] = dict(train_seed=a, test_seed=b, **study(train, test, b+10000))
    return dict(groups=details, labels=LABELS, events=EVENTS, train_size=512, test_size=1024, batch=128)


if __name__ == '__main__':
    plain, _ = read()
    result = evaluate(plain[:-1])
    save(REPORT, dict(archive_sha256=sha256(bundles()[0].read_bytes()).hexdigest(), **result))
