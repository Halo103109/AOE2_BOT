"""Two independent compiled controllers, with delayed public signals in game time."""
from dataclasses import dataclass, replace

import numpy as np

from tools.generals import KHAN, SALADIN
from tools.per_program import PULSE
from tools.per_vm import Machine, Reader
from tools.relay import render
from tools.relations import HOME, book
from training.per_eval import setup
from training.rescue import Mission, UNIT, run, sample

ZERO = 1200
STOP = 35
ARMS = {'A': (False, False), 'B': (True, False), 'C': (False, True), 'D': (True, True)}


@dataclass
class Network:
    source_phase: np.ndarray
    target_phase: np.ndarray
    message: np.ndarray
    marker: np.ndarray


def scenario(layer, seed, n, sync=False, screened=True):
    # Spawn distinct random streams for the world and the transport model.
    a, b = np.random.SeedSequence(seed).spawn(2)
    btl = sample(layer, n, seed=a)
    if screened:
        btl.garrison = np.minimum(btl.garrison, 12-btl.soldiers)
    rng = np.random.default_rng(b)
    left, right = rng.integers(0, 15, (2, n))
    text, point = rng.integers(1, 5, (2, n))
    return btl, Network(left, left.copy() if sync else right, text, point)


def inbox(board, sender, mask, code):
    for i in range(1, 9):
        board['taunt-detected', str(i), str(code)] = mask & (sender==i)


def office(owner, friend, enemy, home):
    data = setup(len(owner), owner, (enemy,), (friend,))
    data['player-computer',] = data['player-in-game',].copy()
    data['home-xy',] = home
    return data


def invitation(vm, friend):
    received = np.zeros(len(friend), int)
    for key, mask in vm.commands:
        if key[0] == 'chat-to-player' and key[2] == '"231"':
            if np.any(friend[mask] != int(key[1])):
                raise ValueError('wrong addressee')
            received += mask
    np.testing.assert_equal(received, 1)
    return received == 1


def introduce(battle, bus, caller, helper):
    n = len(battle)
    me, ally, enemy = battle.seats.T
    s = office(ally, me, enemy, battle.allied)
    r = office(me, ally, enemy, np.full((n, 2), 64))
    s['game-time',] = ZERO-45+bus.source_phase
    caller.scan(s)
    request = invitation(caller, me)
    inbox(r, ally, request, 231)
    r['game-time',] = ZERO-30+bus.target_phase
    helper.scan(r)
    response = invitation(helper, ally)
    inbox(s, me, response, 231)
    s['game-time',] = ZERO-15+bus.source_phase
    caller.scan(s)
    inbox(r, ally, False, 231)
    inbox(s, me, False, 231)
    r['game-time',] = ZERO-15+bus.target_phase
    helper.scan(r)
    for party, expected in ((caller, me), (helper, ally)):
        for i in range(1, 9):
            np.testing.assert_equal(party.goals[book(i).oath] > ZERO, expected == i)
    return s, r


def transmit(battle, bus, layer, version, screened=True, probe=False):
    """All combat state lives outside the controllers. Transport only the taunt and point."""
    send_fast, help_fast = ARMS[version]
    n = len(battle)
    caller = Machine(Reader(render(KHAN, send_fast, False)), n)
    helper = Machine(Reader(render(replace(SALADIN, probe=probe), False, help_fast)), n)
    source, target = introduce(battle, bus, caller, helper)
    _, ally, enemy = battle.seats.T
    native = tuple(UNIT)[layer]
    rows = np.arange(n)
    target['military-population',] = battle.soldiers+battle.garrison
    target['unit-type-count', str(native)] = battle.soldiers
    if screened:
        report = np.zeros((n, 9), int)
        report[rows, enemy] = 3
        target['players-unit-type-count', '93'] = report
    marker = target['flare-xy',] = np.full((n, 9, 2), -1)
    sent, issued, diverted = (np.full(n, -1) for _ in range(3))
    point, delivery = np.full((n, 2), -1), np.full((n, 2), -1)
    strength, direct = np.zeros(n, int), np.zeros(n, bool)
    for t in range(STOP):
        source['game-time',] = target['game-time',] = ZERO+t
        source['town-under-attack',] = battle.duration > t
        caller.scan(source)
        alerts = caller.orders[('taunt', '232')]
        flares = caller.orders[('up-send-flare', str(HOME))]
        np.testing.assert_equal(alerts, flares)
        flag = alerts > 0
        if np.any(alerts > 1) or (sent[flag] >= 0).any():
            raise ValueError('duplicate alarm')
        sent[flag] = t
        delivery[flag] = caller.signals.point_at(HOME)[flag]
        # Transport is tied to the actual sender. A missing signal has no effect.
        text_here = (sent >= 0) & (sent+bus.message == t)
        point_here = (sent >= 0) & (sent+bus.marker == t)
        inbox(target, ally, text_here, 232)
        marker.fill(-1)
        marker[rows[point_here], ally[point_here]] = delivery[point_here]
        target['unit-type-count', '274'] = point_here.astype(int)
        helper.scan(target)
        for machine, phase in ((caller, bus.source_phase), (helper, bus.target_phase)):
            np.testing.assert_equal(machine.goals[PULSE], (t-phase)%15 == 0)
        order = helper.signals.troops > 0
        attack = helper.orders[('attack-now',)] > 0
        if np.any((issued >= 0) & order) or np.any((diverted >= 0) & attack) or np.any(order & attack):
            raise ValueError('conflicting missions')
        diverted[attack] = t
        if np.any(helper.signals.sent[order] != native):
            raise ValueError('wrong unit')
        direct[order] = helper.goals[PULSE][order] == 0
        if probe and direct[order].any():
            np.testing.assert_equal(helper.logs['utime'][order & direct], ZERO+t)
            np.testing.assert_equal(helper.logs['uto'][order & direct], ally[order & direct])
        issued[order] = t
        strength[order] = helper.signals.troops[order]
        point[order] = helper.signals.point[order]
    received = sent+np.maximum(bus.message, bus.marker)
    wanted = received if help_fast else received+(bus.target_phase-received)%15
    np.testing.assert_equal(sent, np.zeros(n, int) if send_fast else bus.source_phase)
    np.testing.assert_equal(delivery, battle.allied)
    ok = issued >= 0
    if (screened and not ok.all()) or np.any(ok == (diverted >= 0)):
        raise ValueError('unexplained missing or double response')
    np.testing.assert_equal(issued[ok], wanted[ok])
    np.testing.assert_equal(point[ok], battle.allied[ok])
    limit = np.where(battle.soldiers+battle.garrison < 9, 3, 6)
    np.testing.assert_equal(strength[ok], np.minimum(battle.soldiers, limit)[ok])
    if np.any(battle.soldiers+battle.garrison-strength < 3):
        raise ValueError('no reserve')
    for i in range(1, 9):
        np.testing.assert_equal(helper.goals[book(i).honored], ok & (ally==i))
    return dict(sent=sent, received=received, issued=issued, diverted=diverted,
                strength=strength, point=point, direct=direct)


def fight(battle, layer, transcript):
    if np.any(transcript['issued'] < 0):
        raise ValueError('unresolved order')
    # Costs start at the actual intrusion, even when the detachment is still waiting.
    delay = battle.delay.copy()
    delay[:, 0] += transcript['issued']
    promised = np.ones(len(battle), bool)
    mission = Mission(tuple(UNIT)[layer], promised, transcript['strength'], transcript['point'],
                      promised.copy(), ~promised)
    data = run(replace(battle, delay=delay), mission)
    return {**data, **{k: transcript[k] for k in ('sent', 'received', 'issued', 'direct')},
            'sent_units': transcript['strength']}
