"""Independent random-action transfer and matched woodline costs for a short defensive pause."""
from dataclasses import replace
from hashlib import sha256

import numpy as np

from tools.marshal import NAME, readers
from tools.package_roster import FOLDER, OUT, bundles, read
from tools.per_vm import Machine
from training.ambient import GROUPS, collect, identify, probabilities
from training.per_eval import setup
from training.rescue import ARMS, Mission, UNIT, run, sample
from training.roster_eval import LABELS
from training.series_check import save
from training.waves_eval import difference

PATH = FOLDER/'marshal.json'
HORIZONS = (90, 180)
METRICS = ('died', 'wood_loss', 'wood_idle', 'personal', 'damage', 'dealt')
SEAT = LABELS.index('AB-Saladin')


def action_pair(combined, n, seed, group):
    # Collect the old six identities and the new Saladin in the same world.
    obs, public = collect(combined, n, seed, group)
    baseline = obs[:, :-1]
    candidate = baseline.copy()
    candidate[:, SEAT] = obs[:, -1]
    return [(v, public) for v in (baseline, candidate)]


def recognition(combined, j, train_seed, test_seed, development=512, n=1024):
    group = GROUPS[j]
    train = action_pair(combined, development, train_seed, group)
    test = action_pair(combined, n, test_seed, group)
    output = dict(train_seed=train_seed, test_seed=test_seed, n=n, development=development)
    for public, label in enumerate(('orders', 'context')):
        rates, matches = {}, []
        for name, learn, check in zip(('original', 'candidate'), train, test):
            model = probabilities(learn, public)
            results, cases = identify(model, check, test_seed+10000, paired=True)
            control = identify(model, check, test_seed+12000, shuffle=True)
            null = {k: v['accuracy'] for k, v in control.items()}
            if n >= 1024 and max(null.values()) > .21:
                raise AssertionError('inspect label leakage')
            signals = check[0]
            rates[name] = dict(results=results, permutation=null,
                               different=int((signals[:, 0] != signals[:, SEAT]).sum()))
            matches.append(cases)
        rates['paired'] = difference([matches[1]-matches[0]])
        output[label] = rates
    return output


def woodline(layer, n, seed):
    base, extra = np.random.SeedSequence(seed).spawn(2)
    world = sample(layer, n, seed=base)
    rng = np.random.default_rng(extra)
    world.garrison = np.minimum(world.garrison, 11-world.soldiers)
    world.guards = rng.integers(3, 5, n)
    world.sight = rng.integers(0, 3, n) != 0  # Whether the worker is still visible after the first pulse.
    world.raiders.fill(0)
    world.defence.fill(0)
    return world


def issue(reader, world, layer):
    n = len(world)
    me, _, enemy = world.seats.T
    native = tuple(UNIT)[layer]
    row = np.arange(n)
    board = setup(n, me, (enemy,))
    board['military-population',] = total = world.soldiers+world.garrison
    board['unit-type-count', str(native)] = world.soldiers
    board['home-xy',] = np.full((n, 2), 64)
    coords = board['worker-xy',] = np.full((n, 9, 2), -1)
    coords[row, enemy] = world.wood
    seen = board['worker-visible',] = np.zeros((n, 9), bool)
    defenders = board['players-unit-type-count', '93'] = np.zeros((n, 9), int)
    workers = board['players-unit-type-count', 'villager'] = np.zeros((n, 9), int)
    clock = np.full(n, -1)
    count = np.zeros(n, int)
    vm = Machine(reader, n)
    for t in range(0, 46, 15):
        board['game-time',] = 1200+t
        seen[row, enemy] = (t == 0) | world.sight
        workers[row, enemy] = seen[row, enemy]
        defenders[row, enemy] = world.guards*seen[row, enemy]
        vm.scan(board)
        sent = vm.signals.troops > 0
        if (sent & (clock != -1)).any() or vm.orders['attack-now',].any():
            raise ValueError('overlapping or unexpected offensive order')
        np.testing.assert_equal(vm.signals.point[sent], world.wood[sent])
        np.testing.assert_equal(vm.signals.sent[sent], native)
        np.testing.assert_equal(seen[row, enemy][sent], True)
        clock[sent] = t
        count[sent] = vm.signals.troops[sent]
    active = clock >= 0
    expected = np.minimum(world.soldiers, np.where(total < 9, 3, 6))
    np.testing.assert_equal(count, expected*active)
    return clock, count


def ledger(world, layer, instructions, horizon):
    clock, count = instructions
    no = np.zeros(len(world), bool)
    delay = world.delay.copy()
    delay[:, 1] += np.maximum(0, clock)
    # A zero-sized party is an empty ledger. Never put it into arrival counts.
    order = Mission(tuple(UNIT)[layer], no, count, world.wood, no.copy(), no.copy())
    scored = run(replace(world, delay=delay), order, horizon=horizon)
    for k in METRICS:
        np.testing.assert_equal(scored[k][clock < 0], 0)
    return {k: scored[k] for k in METRICS}


def summarize(cells, condition):
    values = []
    for old, new, shown in cells:
        keep = {'visible': shown, 'lost': ~shown, 'all': np.ones_like(shown)}[condition]
        values.append(({k: v[keep] for k, v in old.items()}, {k: v[keep] for k, v in new.items()}))
    output = dict(n=sum(len(p[0]['died']) for p in values))
    for side, j in (('original', 0), ('candidate', 1)):
        output[side] = {k: round(float(np.mean([p[j][k].mean() for p in values])), 5) for k in METRICS}
    output['difference'] = {k: difference([b[k]-a[k] for a, b in values]) for k in METRICS}
    net = np.concatenate([b['personal']-a['personal'] for a, b in values])
    output.update(costly=int((net < -1e-8).sum()), beneficial=int((net > 1e-8).sum()))
    return output


def raid_cost(pair, seed=994201, n=1024):
    results = dict(seed=seed, n=n*len(ARMS), per_arm={})
    matched = {t: [] for t in HORIZONS}
    for layer, key in enumerate(ARMS):
        world = woodline(layer, n, seed+layer)
        old, new = [issue(reader, world, layer) for reader in pair]
        np.testing.assert_equal(old[0], 0)
        np.testing.assert_equal(new[0], np.where(world.sight, 45, -1))
        info = dict(n=n, lost=int((~world.sight).sum()))
        for t in HORIZONS:
            cell = (ledger(world, layer, old, t), ledger(world, layer, new, t), world.sight)
            matched[t].append(cell)
            info[str(t)] = summarize([cell], 'all')
        results['per_arm'][key] = info
    for t in HORIZONS:
        results[str(t)] = {k: summarize(matched[t], k) for k in ('all', 'lost', 'visible')}
    return results


def decide(scores, cost):
    a = scores['duel']['context']
    b = scores['mixed']['context']
    per_class = a['candidate']['results']['24']['recalls']
    gates = dict(duel=a['paired']['ci95'][0] > .02, individual=min(per_class[:2]) >= .65,
                 mixed=b['paired']['ci95'][0] >= -.04,
                 losses=cost['90']['all']['difference']['died']['ci95'][1] <= -.20)
    return dict(gates=gates, passed=all(gates.values()))


def evaluate():
    old, _ = read()
    new, _ = readers()
    combined = old[:-1]+[new[SEAT]]
    scores = {}
    for j, group in enumerate(GROUPS):
        scores[group] = info = recognition(combined, j, 994001+j, 994101+j)
        print(group, info['context']['paired'], info['context']['candidate']['results']['24']['recalls'],
              flush=True)
    cost = raid_cost((old[SEAT], new[SEAT]))
    hashes = [sha256(path.read_bytes()).hexdigest() for path in (bundles()[0], bundles(OUT, NAME)[0])]
    return dict(labels=LABELS, archives=hashes, recognition=scores, cost=cost, **decide(scores, cost))


if __name__ == '__main__':
    report = evaluate()
    save(PATH, report)
    print(report['gates'])
