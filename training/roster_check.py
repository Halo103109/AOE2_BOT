"""Run the archived six commanders in shared rooms, with a separate PER machine for every player."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from tools.generals import LOG6
from tools.package_roster import FOLDER, PACKING, bundles, read
from tools.per_vm import Machine
from tools.read_probe import read_records
from tools.relations import HOME, TO, book
from tools.roster import COMMANDERS, PLAY
from training.commanders_check import active_defense
from training.general_check import random_fixture
from training.per_eval import setup
from training.series_check import save


@dataclass(frozen=True)
class Room:
    teams: tuple[int, ...]
    people: tuple[int, ...] = ()
    alarm: tuple[int, ...] = ()


ROOMS = {
    'duel': Room((0, 1), (0,), (1,)),
    'two_vs_one': Room((0, 0, 1), (0, 1), (2,)),
    'partner': Room((0, 1, 0), (0,), (0,)),
    'two_pairs': Room((0, 1, 0, 1), (), (1, 2)),
    'unequal': Room((0, 1, 1, 0, 1), (2,), (2, 3)),
    'three_sides': Room((0, 2, 1, 1, 0, 0), (), (1, 2, 4)),
    'seven_free': Room(tuple(range(7)), (), (0, 2)),
    'eight_free': Room(tuple(range(8)), (), (0,)),
    'eight_teams': Room((0, 1)*4, (), (0, 2, 3, 5)),
}
REPORT = FOLDER/'verification-053.json'


def room(readers, layout, n, seed, offset=0):
    rng = np.random.default_rng(seed)
    occupied = len(layout.teams)
    if not 2 <= occupied <= 8:
        raise ValueError('unsupported number of slots')
    roles = range(occupied)
    rows = np.arange(n)
    seats = rng.random((n, 8)).argsort(axis=1)[:, :occupied]+1
    # Sample unique home positions, all within the relief distance limit.
    lattice = np.stack(np.meshgrid(np.arange(5), np.arange(5)), axis=2).reshape(-1, 2)
    home = 36+12*lattice[rng.random((n, len(lattice))).argsort(axis=1)[:, :occupied]]
    actors = {a: (a+offset) % len(COMMANDERS) for a in roles if a not in layout.people}
    machines = {a: Machine(readers[actors[a]], n) for a in actors}
    companions, rivals, boards = {}, {}, {}
    invites = np.zeros((n, occupied, occupied), bool)
    flares = np.full((n, 9, 2), -1)
    send = np.zeros((n, 9), bool)
    received = np.zeros((n, occupied), int)
    fast = 0
    for a in roles:
        companions[a] = [j for j in roles if j != a and layout.teams[j] == layout.teams[a]]
        rivals[a] = [j for j in roles if layout.teams[j] != layout.teams[a]]
        if a not in actors:
            # A human role is just a scripted external test input.
            for j in companions[a]:
                invites[:, a, j] = True
            continue
        board = setup(n, seats[:, a], seats[:, rivals[a]].T, seats[:, companions[a]].T)
        cpu = board['player-in-game',].copy()
        for j in layout.people:
            cpu[rows, seats[:, j]] = False
        board['player-computer',] = cpu
        board['home-xy',] = home[:, a]
        boards[a] = board
    # First exchange the private requests for a pledge. Then transport each actual
    # broadcast, making its text arrive before its point. Nobody sees another ledger.
    for t in (0, 1, 15, 16, 18, 30, 45):
        for a, vm in machines.items():
            data = boards[a]
            own = seats[:, a]
            data['game-time',] = 1200+t
            data['town-under-attack',] = t >= 15 and a in layout.alarm
            data['military-population',] = 12 if t >= 18 else 0
            data['unit-type-count', '38'] = 6 if t >= 18 else 0
            for i in range(1, 9):
                flags = (seats == i) & invites[:, :, a] if t == 1 else None
                data['taunt-detected', str(i), '231'] = flags.any(axis=1) if t == 1 else False
                data['taunt-detected', str(i), '232'] = send[:, i] & (own != i) if t == 16 else False
            data['unit-type-count', '274'] = send.sum(axis=1) if t == 18 else 0
            data['flare-xy',] = flares if t == 18 else np.full_like(flares, -1)
            vm.scan(data)
            if t == 0:
                for k, mask in vm.commands:
                    if k[0] == 'chat-to-player' and k[2] == '"231"':
                        invites[:, a, :] |= (seats == int(k[1])) & mask[:, None]
                for b in roles:
                    np.testing.assert_equal(invites[:, a, b], b in actors and b in companions[a])
            if t == 1:
                for i in range(1, 9):
                    pledged = ((seats == i) & invites[:, :, a]).any(axis=1)
                    np.testing.assert_equal(vm.goals[book(i).oath] > 1201, pledged)
            alert = vm.orders['taunt', '232']
            np.testing.assert_equal(alert, int(t == 15 and a in layout.alarm and bool(companions[a])))
            np.testing.assert_equal(vm.orders['up-send-flare', str(HOME)], alert)
            if alert.any():
                send[rows, own] = True
                flares[rows, own] = vm.signals.point_at(HOME)
                np.testing.assert_equal(flares[rows, own], home[:, a])
            chosen = vm.signals.troops > 0
            sources = [j for j in companions[a] if j in layout.alarm]
            allowed = a not in layout.alarm and bool(sources)
            pledged_fast = COMMANDERS[actors[a]].honor >= 5
            np.testing.assert_equal(chosen, allowed and t == (18 if pledged_fast else 30))
            if chosen.any():
                fast += int(chosen.sum()) if t == 18 else 0
                rank = np.floor(np.linalg.norm(home[:, sources]-home[:, a, None], axis=2)) <= 28
                scores = rank*16-(seats[:, sources]-own[:, None]) % 8
                winner = np.array(sources)[scores.argmax(axis=1)]
                np.testing.assert_equal(vm.goals[TO], seats[rows, winner])
                np.testing.assert_equal(vm.signals.point, home[rows, winner])
                np.testing.assert_equal(vm.signals.troops, 6)
                np.testing.assert_equal(vm.orders['attack-now',], 0)
                received[:, a] += 1
                for i in range(1, 9):
                    np.testing.assert_equal(vm.goals[book(i).honored], seats[rows, winner] == i)
            if t == 15 and len(rivals[a]) == 2 and occupied == 3 and a in layout.alarm:
                np.testing.assert_equal(vm.goals[109], 2)
        if t == 15:
            for j in layout.people:
                if j in layout.alarm and companions[j]:
                    send[rows, seats[:, j]] = True
                    flares[rows, seats[:, j]] = home[:, j]
    if (received > 1).any():
        raise ValueError('duplicate response')
    return dict(seed=seed, n=n, teams=layout.teams, external=layout.people, attacked=layout.alarm,
                commanders={j: COMMANDERS[actors[j]].name for j in actors}, probes=n*len(actors)*7,
                alarms=int(send.sum()), orders=int(received.sum()), between=fast)


def random_decisions(plain, diagnostic, seed=992401, n=2048, *, fields=LOG6, tag='ABP6'):
    history, state = random_fixture(n, seed)
    result = {}
    rows = np.arange(n)
    for item, base, log in zip(PLAY, plain, diagnostic):
        left, right = Machine(base, n), Machine(log, n)
        for data in (history, state):
            left.scan(data)
            right.scan(data)
            if set(left.orders) != set(right.orders):
                raise AssertionError('unexpected additional command in probe')
            for k in left.orders:
                np.testing.assert_equal(left.orders[k], right.orders[k])
            for k in set(left.goals) | set(right.goals):
                np.testing.assert_equal(left.goals[k], right.goals[k])
            np.testing.assert_equal(left.signals.point, right.signals.point)
        if set(right.logs) != {key for key, _ in fields}:
            raise AssertionError('unexpected diagnostic fields')
        for key, g in fields:
            np.testing.assert_equal(right.logs[key], left.goals[g])
        stream = (f'{tag} {k}={right.logs[k][j]}' for j in range(n) for k, _ in fields)
        if sum(1 for _ in read_records(stream)) != n:
            raise AssertionError('incomplete diagnostic stream')
        to, kind = right.logs['to'], right.logs['mission']
        aid, raid = kind == 2, kind == 1
        np.testing.assert_equal(left.signals.troops > 0, raid | aid)
        np.testing.assert_equal(left.orders['attack-now',], kind == 3)
        np.testing.assert_equal(left.signals.point[aid], state['flare-xy',][rows, to][aid])
        np.testing.assert_equal(left.signals.point[raid], state['worker-xy',][rows, to][raid])
        for k in ('stance-toward', 'players-stance'):
            np.testing.assert_equal(state[k,][rows, to][aid], 2)
        np.testing.assert_equal(state['worker-visible',][rows, to][raid], True)
        np.testing.assert_equal(state['stance-toward',][rows, to][raid], 1)
        np.testing.assert_equal(state['player-in-game',][rows, to][kind > 0], True)
        result[item.name] = np.bincount(kind, minlength=4).tolist()
    return dict(n=n, seed=seed, orders=result)


def integrity(packing=PACKING, parser='parser-053.json', paths=None):
    inventory = json.loads(packing.read_text())
    checked = json.loads((FOLDER/parser).read_text())
    if len(checked) != 2:
        raise ValueError('both packages need independent parsing')
    for path, role, audit in zip(paths or bundles(), ('play', 'probes'), checked, strict=True):
        digest = sha256(path.read_bytes()).hexdigest()
        if (digest != inventory[role]['archive_sha256'] or digest != audit['sha256']
                or audit['totals']['finding_count'] or audit['suppressed']
                or set(audit['roots']) != set(inventory[role]['scripts'])):
            raise ValueError('archive or external evidence mismatch')
    return [p['sha256'] for p in checked]


def evaluate():
    plain, logs = read()
    hashes = integrity()
    trials = random_decisions(plain, logs)
    rooms = {}
    for i, (key, layout) in enumerate(ROOMS.items()):
        rooms[key] = room(plain, layout, 128, 992501+i, i)
        print(key, rooms[key]['orders'], flush=True)
    defense = {c.name: active_defense(reader, 992601) for c, reader in zip(PLAY, plain)}
    return dict(archives=hashes, random=trials, rooms=rooms, two_attackers=defense)


if __name__ == '__main__':
    results = evaluate()
    save(REPORT, results)
    print(results['archives'])
