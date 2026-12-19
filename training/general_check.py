"""Read finished PER files and compare two successive pulses with an independent oracle."""
from collections import Counter
import json

import numpy as np

from tools.export_per import AI
from tools.generals import (CAPTAINS, CONTROL, KHAN, LAB, LOG, PROBES, ROOT, SALADIN, assemble)
from tools.per_vm import Machine, Reader
from tools.read_probe import read_records
from tools.relations import book
from training.campaign import EXP
from training.series_check import save

DEST = EXP/'commanders-v1'
NUMBER = 4096
SLOTS = np.arange(9)
UNIT_IDS = np.array([38, 24, 358, 93, 4, 6, 7])


def load(item, directory=None):
    folder = directory if directory is not None else LAB if item.probe else ROOT
    return Reader((folder/AI/(item.name+'.per')).read_text(encoding='ascii'))


def random_fixture(n=NUMBER, seed=930080):
    rng = np.random.default_rng(seed)
    me = rng.integers(1, 9, n)
    row = np.arange(n)
    size = (n, 9)
    own = SLOTS == me[:, None]
    active = (rng.random(size) < .72) & (SLOTS > 0)
    active[own] = True
    outgoing = rng.choice([1, 2, 3], size, p=[.46, .44, .1])
    outgoing[own] = 2
    incoming = np.where(rng.random(size) < .17, rng.integers(1, 4, size), outgoing)
    pledge = rng.random(size) < .65
    history = {('player-number',): me, ('game-time',): 300, ('current-age',): 1,
               ('player-in-game',): active, ('stance-toward',): outgoing, ('players-stance',): incoming}
    for i in range(1, 9):
        history['taunt-detected', str(i), '231'] = pledge[:, i]
    changed = rng.random(size) < .20
    enemy = np.where(changed, rng.integers(1, 4, size), outgoing)
    toward = np.where(changed, rng.integers(1, 4, size), incoming)
    current = active & (rng.random(size) < .91)
    current[row, me] = True
    # No zero-length games are counted as wins. An empty opposition is an invariant test.
    acts = {('player-number',): me, ('game-time',): 315, ('current-age',): 2,
            ('player-in-game',): current, ('stance-toward',): enemy, ('players-stance',): toward,
            ('workers-visible',): rng.random(size) < .5,
            ('players-unit-type-count', 'villager'): rng.integers(0, 3, size),
            ('players-unit-type-count', '93'): rng.integers(0, 4, size),
            ('players-unit-type-count', '358'): rng.integers(0, 4, size),
            ('food-given',): rng.choice([0, 99, 100], size, p=[.60, .10, .30]),
            ('town-under-attack',): rng.random(n) < .07}
    threat = np.zeros((n, 4), int)
    threat[:, 0] = rng.choice([-1, 0, 15000, 15001], n)
    threat[:, 1] = rng.integers(1, 9, n)
    acts['threat',] = threat
    home = rng.integers(57, 72, (n, 2))
    flares = rng.integers(0, 145, (n, 9, 2))
    flares[rng.random(size) < .2] = -1
    workers = rng.integers(10, 130, (n, 9, 2))
    workers[rng.random(size) < .15] = -1
    acts['worker-xy',] = workers
    acts['worker-visible',] = acts.pop(('workers-visible',))
    acts['flare-xy',] = flares
    acts['unit-type-count', '274'] = (flares[..., 0] >= 0).sum(axis=1)
    acts['home-xy',] = home
    counts = rng.integers(0, 8, (n, 7))*(rng.random((n, 7)) < .34)
    for col, unit in enumerate(UNIT_IDS):
        acts['unit-type-count', str(unit)] = counts[:, col]
        acts['eligible', str(unit)] = np.maximum(0, counts[:, col]-rng.integers(0, 3, n))
    acts['military-population',] = counts.sum(axis=1)+rng.integers(0, 5, n)
    for i in range(1, 9):
        acts['taunt-detected', str(i), '232'] = rng.random(n) < .61
        acts['taunt-detected', str(i), '233'] = rng.random(n) < .07
    return history, acts


def expected(captain, history, info):
    """Pure array computation. No reading PER scores, hidden opponent state or prior machine goals."""
    me = history['player-number',]
    n = len(me)
    row = np.arange(n)
    other = (SLOTS > 0) & (SLOTS != me[:, None])

    def allies(s):
        return other & s['player-in-game',] & (s['stance-toward',] == 2) & (s['players-stance',] == 2)

    def foes(s):
        return other & s['player-in-game',] & (s['stance-toward',] == 1)

    def received(s, number):
        return np.column_stack([np.zeros(n, bool)]+
                               [s['taunt-detected', str(i), str(number)] for i in range(1, 9)])

    # Rank ties by the first active slot clockwise after the owner.
    clockwise = (SLOTS-me[:, None]) % 8
    before = np.where(foes(history), clockwise, 100).argmin(axis=1)
    before[~foes(history).any(axis=1)] = 0
    danger = (info['threat',][:, 1:2] == SLOTS) & ((info['threat',][:, 0:1] >= 0)
                                                  & (info['threat',][:, 0:1] <= 15000))
    feud = allies(history) & info['player-in-game',] & (info['players-stance',] == 1)
    guard = ((info['players-unit-type-count', '93'] >= 3)
             | (info['players-unit-type-count', '358'] >= 3))
    workers = info['players-unit-type-count', 'villager'] > 0
    # Independent ranking specification for the three variants.
    raid, avoid, revenge, base, honor = {
        KHAN.name: (8, 5, 3, 2, 2), SALADIN.name: (5, 2, 7, 3, 6), CONTROL.name: (6, 3, 0, 3, 0)
    }[captain.name]
    scores = 3*workers-avoid*guard+revenge*feud+4*danger+(before[:, None] == SLOTS)
    used = foes(info)
    target = np.where(used, scores*10-clockwise, -999).argmax(axis=1)
    target[~used.any(axis=1)] = 0
    danger_line = guard[row, target] & (target != 0)
    canceled = received(info, 233)
    bond = (allies(history) & allies(info) & received(history, 231) & ~canceled & (honor != 0))
    requests = allies(info) & received(info, 232) & ~canceled
    gift = (info['food-given',] >= 100) & allies(info)
    mark = info['flare-xy',]
    exists = (mark >= 0).all(axis=2)
    distance = np.linalg.norm(mark-info['home-xy',][:, None], axis=2).astype(int)
    valid = requests & exists & (distance <= 96)
    rank = base + gift + 2*(distance <= 28) + honor*bond
    ally = np.where(valid, rank*10-clockwise, -999).argmax(axis=1)
    ally[~valid.any(axis=1)] = 0
    pressure = np.where(ally != 0, rank[row, ally], 0)
    total = info['military-population',]
    available = (total >= 6) & ~info['town-under-attack',]
    position = info['worker-xy',][row, target]
    seen = info['worker-visible',][row, target] & (position >= 0).all(axis=1) & (target > 0)
    strike = np.where(seen & available, raid-avoid*danger_line, 0)
    want = np.where(available & (pressure > 0) & (pressure >= strike), 2, np.where(strike > 0, 1, 0))
    waiting = (requests & bond & ~exists).any(axis=1)
    want[(ally == 0) & waiting] = 0
    troops = np.stack([info['eligible', str(u)] for u in UNIT_IDS], axis=1)
    first = (troops >= 3).argmax(axis=1)
    direct = (want > 0) & (troops.max(axis=1) >= 3)
    unit = np.where(direct, UNIT_IDS[first], 0)
    size = np.where(direct, np.minimum(troops[row, first], np.where(total >= 9, 6, 3)), 0)
    normal = (available & (target > 0) & (want == 0) & ~requests.any(axis=1)
              & (total >= np.where(danger_line, 13, 8)))
    mission = np.where(normal, 3, np.where(direct, want, 0))
    xy = np.where(direct[:, None], np.where((mission == 2)[:, None], mark[row, ally], position), -1)
    return dict(target=target, covered=danger_line, ally=ally, vow=bond[row, ally], trust=gift[row, ally],
                prefer=want, mission=mission, size=size, unit=unit, x=xy[:, 0], y=xy[:, 1],
                to=np.where(mission == 2, ally, np.where(mission > 0, target, 0)),
                declined=np.where(mission == 1, ally, 0))


def check(item, reader, history, info):
    n = len(info['player-number',])
    actual = Machine(reader, n)
    actual.scan(history)
    actual.scan(info)
    observed = {key: actual.goals[g] for key, g in LOG}
    desired = expected(item, history, info)
    for name, arr in desired.items():
        np.testing.assert_array_equal(observed[name], arr, err_msg=f'{item.name} {name}')
    signals = actual.signals
    np.testing.assert_array_equal(signals.sent, desired['unit'])
    np.testing.assert_array_equal(signals.troops, desired['size'])
    np.testing.assert_array_equal(signals.point, np.column_stack([desired['x'], desired['y']]))
    np.testing.assert_array_equal(actual.orders[('attack-now',)], desired['mission'] == 3)
    if ((signals.troops > 0) & (info['military-population',]-signals.troops < 3)).any():
        raise ValueError('home guard depleted')
    for seat in range(1, 9):
        m = book(seat)
        np.testing.assert_array_equal(actual.goals[m.honored],
                                      desired['vow'] & (desired['mission'] == 2) & (desired['to'] == seat))
        np.testing.assert_array_equal(actual.goals[m.broken],
                                      desired['vow'] & (desired['declined'] == seat))
    return observed


def verify_log(probe, history, info, expected_packet):
    n = len(info['player-number',])
    machine = Machine(load(probe), n)
    machine.scan(history)
    machine.scan(info)
    for key, value in expected_packet.items():
        np.testing.assert_array_equal(machine.logs[key], value)
    lines = (f'ABP5 {k}={machine.logs[k][i]}' for i in range(n) for k, _ in LOG)
    count = sum(1 for _ in read_records(lines))
    if count != n:
        raise AssertionError('truncated packets')


def evaluate():
    report = assemble()
    history, info = random_fixture()
    report['random'] = dict(n=NUMBER, seed=930080)
    for item, probe in zip(CAPTAINS, PROBES):
        packet = check(item, load(item), history, info)
        verify_log(probe, history, info, packet)
        report['random'][item.name] = {
            k: {int(i): n for i, n in sorted(Counter(packet[k]).items())}
            for k in ('mission', 'size', 'vow', 'mode', 'others', 'declined')}
    return report


if __name__ == '__main__':
    report = evaluate()
    DEST.mkdir(exist_ok=True, parents=True)
    save(DEST/'validation.json', report)
    print({key: report['random'][key]['mission'] for key in report['play']['scripts']})
