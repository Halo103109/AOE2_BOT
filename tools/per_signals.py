"""Validation and offline fixtures for the subset of direct control in AB 0.5."""
from collections import defaultdict
import re

import numpy as np

CHECKS = {'player-computer': 1, 'taunt-detected': 2, 'players-tribute-memory': 4,
          'up-point-explored': 3}
ORDERS = {
    'acknowledge-taunt': 2, 'chat-to-player': 2, 'taunt': 1,
    'clear-tribute-memory': 2, 'up-get-threat-data': 4, 'up-find-player-flare': 2,
    'up-send-flare': 1, 'up-get-point': 2, 'up-get-point-distance': 3,
    'up-lerp-tiles': 4, 'up-bound-point': 2,
    'up-full-reset-search': 0, 'up-find-local': 4, 'up-find-remote': 4,
    'up-get-search-state': 1, 'up-set-target-object': 3, 'up-target-point': 4,
}
SIGNALS = {**CHECKS, **ORDERS}
SEND = {'chat-to-player', 'up-target-point', 'taunt', 'up-send-flare'}
UNITS = {'38', '358', '24', '6', '93', '4', '7'}


def validate(op, args, number, goal):
    """Whitelist exactly the supported parameters. Register every implicit goal write."""
    def require(condition):
        if not condition:
            raise ValueError(f'unsupported {op} parameters {args}')

    def span(raw, length=2):
        base = number(raw)
        for i in range(length):
            goal(str(base+i))

    if op in ('player-computer', 'taunt-detected', 'acknowledge-taunt', 'chat-to-player',
              'players-tribute-memory', 'clear-tribute-memory', 'up-find-player-flare'):
        require(1 <= number(args[0]) <= 8)
    if op in ('taunt-detected', 'acknowledge-taunt', 'taunt'):
        require(1 <= number(args[-1]) <= 255)
    if op == 'chat-to-player':
        require(re.fullmatch(r'"[a-zA-Z0-9 .,!?-]{1,120}"', args[1]) is not None)
    if op in ('players-tribute-memory', 'clear-tribute-memory'):
        require(args[1] == 'food')
        if op == 'players-tribute-memory':
            require(args[2] == '>=' and number(args[3]) > 0)
    if op == 'up-get-threat-data':
        require(len(set(args)) == 4)
        for arg in args:
            goal(arg)
    if op in ('up-find-player-flare', 'up-get-point'):
        if op == 'up-get-point':
            require(args[0] in ('9', '12'))
        span(args[1])
    if op in ('up-send-flare', 'up-point-explored', 'up-target-point'):
        span(args[0])
        if op == 'up-point-explored':
            require(args[1:] == ('==', '15'))
        if op == 'up-target-point':
            require(args[1:] == ('2', '-1', '0'))
    if op == 'up-get-point-distance':
        span(args[0])
        span(args[1])
        goal(args[2])
    if op in ('up-lerp-tiles', 'up-bound-point'):
        span(args[0])
        span(args[1])
        if op == 'up-lerp-tiles':
            require(args[0] != args[1] and args[2:] == ('c:', '12'))
    if op == 'up-get-search-state':
        span(args[0], 4)
    if op == 'up-set-target-object':
        require(args == ('2', 'c:', '0'))
    if op == 'up-find-local':
        require(args[0] == args[2] == 'c:' and args[1] in UNITS and 1 <= number(args[3]) <= 6)
    if op == 'up-find-remote':
        require(args == ('c:', '904', 'c:', '1'))


class Signals:
    """Input arrays are event deliveries, not other players' private state.

    Coordinates have shape (n, 9, 2) for flares and reported worker positions,
    or (n, 2) for one's oldest town. A negative coordinate is missing. The
    worker's current visibility is provided separately from an old sighting.
    Only one distinct unit type may be selected at a time in this fixture.
    """
    def __init__(self, machine):
        self.vm = machine
        n = machine.n
        self.mail = defaultdict(lambda: np.zeros(n, dtype=bool))
        self.food = np.zeros((n, 9), dtype=np.int64)
        self.pool = np.zeros((n, 4), dtype=np.int64)
        self.unit = machine.zeros()
        self.object = np.full((n, 2), -1)
        self.sent = machine.zeros()
        self.troops = machine.zeros()
        self.point = np.full((n, 2), -1)
        self.missing = np.full((n, 9, 2), -1)
        self.hidden = np.zeros((n, 9), dtype=bool)

    def begin(self, values):
        self.sent.fill(0)
        self.troops.fill(0)
        self.point.fill(-1)
        for k, v in values.items():
            if k[0] == 'taunt-detected':
                self.mail[k[1:]] |= np.asarray(v, dtype=bool)
        if ('food-given',) in values:
            self.food += values['food-given',]

    def point_at(self, raw):
        return np.stack([self.vm.goals[int(raw)+j] for j in range(2)], axis=-1)

    def set_point(self, raw, value, mask):
        for j in range(2):
            self.vm.write(self.vm.goals[int(raw)+j], mask, value[:, j])

    def selected(self):
        return self.vm.rows, self.vm.sns['sn-focus-player-number']

    def worker(self):
        return self.vm.values.get(('worker-xy',), self.missing)[self.selected()]

    def fact(self, op, args):
        vm = self.vm
        if op == 'player-computer':
            return vm.values.get((op,), self.hidden)[:, int(args[0])]
        if op == 'taunt-detected':
            return self.mail[args]
        if op == 'players-tribute-memory':
            return self.food[:, int(args[0])] >= int(args[-1])
        if op == 'up-point-explored':
            seen = vm.values.get(('worker-visible',), self.hidden)[self.selected()]
            xy = self.point_at(args[0])
            here = seen & (xy == self.worker()).all(axis=1)
            # Additional currently visible tiles, supplied separately from remembered positions.
            tiles = vm.values.get(('visible-xy',))
            if tiles is not None:
                here |= (xy[:, None, :] == tiles).all(axis=-1).any(axis=1)
            return here & (xy >= 0).all(axis=1)
        raise ValueError(op)

    def apply(self, op, args, mask):
        vm = self.vm
        if op == 'acknowledge-taunt':
            self.mail[args][mask] = False
        elif op == 'clear-tribute-memory':
            self.food[mask, int(args[0])] = 0
        elif op == 'up-get-threat-data':
            signal = vm.values.get(('threat',))
            for j, k in enumerate(args):
                vm.write(vm.goals[int(k)], mask, -1 if signal is None else signal[:, j])
        elif op == 'up-find-player-flare':
            flare = vm.values.get(('flare-xy',), self.missing)[:, int(args[0])]
            self.set_point(args[1], flare, mask)
        elif op == 'up-get-point':
            xy = vm.values.get(('home-xy',), self.missing[:, 0]) if args[0] == '9' else self.object
            self.set_point(args[1], xy, mask)
        elif op == 'up-get-point-distance':
            delta = self.point_at(args[0])-self.point_at(args[1])
            vm.write(vm.goals[int(args[2])], mask, np.sqrt((delta**2).sum(axis=1)).astype(int))
        elif op == 'up-lerp-tiles':
            origin = self.point_at(args[0])
            delta = self.point_at(args[1])-origin
            length = np.linalg.norm(delta, axis=1)
            if (length[mask] < int(args[3])).any():
                raise ValueError('fixture expects an interior waypoint')
            shift = delta*int(args[3])/np.maximum(1, length[:, None])
            self.set_point(args[0], np.rint(origin+shift).astype(int), mask)
        elif op == 'up-bound-point':
            # A segment between two valid map points remains in bounds. Explicit map
            # sizes are available for edge-case tests. Native rounding needs a playtest.
            xy = np.maximum(0, self.point_at(args[1]))
            if ('map-size',) in vm.values:
                xy = np.minimum(xy, np.asarray(vm.values['map-size',])-1)
            self.set_point(args[0], xy, mask)
        elif op == 'up-full-reset-search':
            self.pool[mask] = 0
            self.unit[mask] = 0
        elif op == 'up-find-remote':
            if self.pool[mask, 2].any():
                raise ValueError('repeated remote search needs a reset')
            count = (self.worker()[mask] >= 0).all(axis=1)
            self.pool[mask, 2:] = count[:, None]
        elif op == 'up-set-target-object':
            if (self.pool[mask, 2] == 0).any():
                raise ValueError('selecting an absent remote worker')
            self.object[mask] = self.worker()[mask]
        elif op == 'up-get-search-state':
            for j in range(4):
                vm.write(vm.goals[int(args[0])+j], mask, self.pool[:, j])
        elif op == 'up-find-local':
            if self.pool[mask, 0].any():
                raise ValueError('repeated local search needs a reset')
            number = vm.at(('unit-type-count', args[1]))
            available = vm.values.get(('eligible', args[1]), number)
            count = np.minimum(np.minimum(number, available), int(args[3]))
            self.pool[mask, :2] = np.broadcast_to(count, vm.n)[mask, None]
            self.unit[mask] = int(args[1])
        elif op == 'up-target-point':
            xy = self.point_at(args[0])
            if (self.pool[mask, 0] < 1).any() or self.troops[mask].any() or (xy[mask] < 0).any():
                raise ValueError('empty, duplicate or invalid mission')
            self.point[mask] = xy[mask]
            self.troops[mask] = self.pool[mask, 0]
            self.sent[mask] = self.unit[mask]
        elif op not in SEND:
            raise ValueError(op)
        return op in SEND
