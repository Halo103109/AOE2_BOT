"""Check every learned action in PER, then compare with preregistered deployment alternatives."""
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np

from tools.pending import leader
from tools.per_vm import Machine, Reader
from tools.relay import render
from training.pending_fit import FOLDER, POLICY
from training.pending_world import ARMS, PULSE, draw, payoff, release
from training.per_eval import setup
from training.series_check import save
from training.waves_eval import difference

REPORT = FOLDER/'evaluation.json'
MODES = ('original', 'fixed', 'queue', 'learned')
TESTS = {'regular': (995101, 2048, .12), 'clear': (995201, 1024, 0.), 'uncertain': (995301, 1024, .35)}
MEASURES = ('reward', 'personal', 'died', 'damage', 'wood_loss', 'sent', 'launched')


@lru_cache(None)
def script(mode):
    return Reader(render(leader(mode)))


def forecast(scene, mode):
    """Reference policy independent of the generator. Death of the sighting ends this opportunity."""
    n = len(scene.world)
    ready = np.full(n, -1)
    count = np.zeros(n, int)
    table = json.loads(POLICY.read_text())['policy']
    for turn in range(4):
        obs = scene.at(turn)
        state = obs['state']
        pending = (state >= 0) & (turn < 2)
        if mode in ('original', 'blind'):
            wait = np.zeros(n, bool)
        elif mode == 'fixed':
            wait = (obs['total'] < 12) & (turn < 3)
        elif mode == 'queue':
            wait = pending
        elif mode == 'learned':
            mask = np.array(table[str(min(1, turn))][ARMS[scene.layer]]['wait'])
            wait = pending & mask[np.maximum(0, state)]
        else:
            raise ValueError('unknown mode')
        action = (ready < 0) & ~wait & obs['visible']
        count[action] = obs['size'][action]
        ready[action] = turn*PULSE
    return ready, count


def run_orders(scene, mode, *, reader=None):
    me, _, enemy = scene.world.seats.T
    n, unit = len(me), str(scene.native)
    x = setup(n, me, (enemy,))
    idx = np.arange(n), enemy
    vm = Machine(script(mode) if reader is None else reader, n)
    x['home-xy',] = np.full((n, 2), 64)
    x['worker-xy',] = np.full((n, 9, 2), -1)
    x['worker-xy',][idx] = scene.world.wood
    x['worker-visible',] = np.zeros((n, 9), bool)
    for label in ('villager', '93'):
        x['players-unit-type-count', label] = np.zeros((n, 9), int)
    issued, count = np.full(n, -1), np.zeros(n, int)
    expected, strength = forecast(scene, mode)
    for t in range(4):
        obs = scene.at(t)
        x['game-time',] = 1200+PULSE*t
        x['worker-visible',][idx] = obs['visible']
        x['players-unit-type-count', 'villager'][idx] = obs['visible']
        x['players-unit-type-count', '93'][idx] = obs['guards']
        x['military-population',] = obs['total']
        x['unit-type-count', unit] = obs['soldiers']
        x['unit-type-count-total', unit] = obs['soldiers']+obs['queue']
        vm.scan(x)
        send = vm.signals.troops > 0
        np.testing.assert_equal(send, expected == PULSE*t)
        np.testing.assert_equal(vm.signals.troops[send], strength[send])
        np.testing.assert_equal(vm.signals.sent[send], scene.native)
        np.testing.assert_equal(vm.signals.point[send], scene.world.wood[send])
        if (vm.orders['attack-now',].any() or ((issued >= 0) & send).any()
                or (send & ~obs['visible']).any() or (vm.signals.troops > obs['soldiers']).any()
                or (obs['total']-vm.signals.troops < 3).any()):
            raise AssertionError('unsafe or duplicated order')
        issued[send] = PULSE*t
        count[send] = vm.signals.troops[send]
    np.testing.assert_equal(issued, expected)
    np.testing.assert_equal(count, strength)
    return issued, count


def report(cells):
    table = {}
    for mode in MODES:
        table[mode] = {k: round(float(np.mean([c[mode][k].mean() for c in cells])), 5) for k in MEASURES}
    contrasts = {base: {k: difference([c['learned'][k]-c[base][k] for c in cells])
                        for k in MEASURES} for base in MODES[:-1]}
    return dict(values=table, learned_minus=contrasts,
                foresight=round(float(np.mean([c['upper'].mean() for c in cells])), 5))


def group(seed, n, loss):
    hands = {}
    whole = {90: [], 180: []}
    for layer, key in enumerate(ARMS):
        scene = draw(seed+layer, n, layer, loss=loss)
        orders = {k: run_orders(scene, k) for k in MODES}
        counts = {m: [int((orders[m][0] == i).sum()) for i in (-1, 0, 15, 30, 45)] for m in MODES}
        hands[key] = dict(departures=counts)
        for length in whole:
            cell = {k: payoff(scene, *a, length) for k, a in orders.items()}
            best = np.maximum(0, np.stack([payoff(scene, *release(scene, t), length)['reward']
                                           for t in range(4)]).max(axis=0))
            for d in cell.values():
                if (d['reward'] > best+1e-8).any():
                    raise AssertionError('unachievable return')
            cell['upper'] = best
            whole[length].append(cell)
            hands[key][str(length)] = report([cell])
        print(seed+layer, key, counts['learned'], flush=True)
    return dict(seed=seed, n=n*len(ARMS), per_turn_loss=loss, arms=hands,
                summaries={str(t): report(cells) for t, cells in whole.items()})


def decide(results):
    delta = results['regular']['summaries']['180']['learned_minus']
    tests = dict(queue=delta['queue']['reward']['ci95'][0] > 2,
                 original=delta['original']['reward']['ci95'][0] >= -4,
                 fixed=delta['fixed']['reward']['ci95'][0] > 0)
    for k in ('clear', 'uncertain'):
        tests[k] = results[k]['summaries']['180']['learned_minus']['original']['reward']['delta'] >= -15
    return dict(gates=tests, chosen='learned' if all(tests.values()) else 'blind')


def evaluate():
    scripts = {k: sha256(render(leader(k)).encode()).hexdigest() for k in (*MODES, 'blind')}
    groups = {k: group(*spec) for k, spec in TESTS.items()}
    return dict(per_sha256=scripts, policy_sha256=sha256(POLICY.read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
                groups=groups, **decide(groups))


if __name__ == '__main__':
    result = evaluate()
    save(REPORT, result)
    print(result['gates'], result['chosen'])
