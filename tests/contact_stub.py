"""Small strict command double for K1's generated PER. No match simulation or XS execution."""
from collections import defaultdict
import math
import operator

from tools import net_contact_per as c, teacher_flow

ADDRESSES = c.program().labels
ROWS, _, _ = teacher_flow.parse(c.program().render())
RECHECK = c.program(recheck=True).labels, teacher_flow.parse(c.program(recheck=True).render())[0]
OPS = {'==': operator.eq, '>=': operator.ge, '<=': operator.le, '!=': operator.ne,
       '>': operator.gt, '<': operator.lt, '=': lambda a, b: b, '+': operator.add,
       '-': operator.sub, '/': lambda a, b: int(a/b), '*': operator.mul, 'max': max, 'min': min}
CONSTS = dict(zip(('class-cavalry', 'class-scout', 'class-tower', 'class-villager', 'class-archery',
                    'class-infantry', 'class-siege-weapon', 'class-monk', 'class-hand-cannoneer',
                    'class-cavalry-archer', 'actionid-attack', 'my-player-number',
                    'skirmisher', 'elite-skirmisher', 'spearman', 'pikeman', 'halberdier'),
                   (912, 947, 952, 904, 900, 906, 913, 918, 944, 936, 600, 1, 7, 6, 93, 358, 359),
                   strict=True))
CONSTS.update({'donjon-spearman': 1786, 'donjon-pikeman': 1787, 'donjon-halberdier': 1788,
               'imperial-skirmisher': 1155, 'class-spearman': 950, 'class-pikeman': 946,
               'class-conquistador': 923, 'class-elephant-archer': 926})
PAIRS = {'vec223': 363, 'vec22': 82, 'vec2tmp317': 84}
for key, value in list(PAIRS.items()):
    PAIRS[key+'_x'] = value
    PAIRS[key+'_y'] = value+1


def key(x):
    return PAIRS.get(x, int(x) if str(x).lstrip('-').isdigit() else x)


def obj(uid, cls, pos, base=4, player=2, **details):
    return {'unique-id': uid, 'base-type': base, 'class-id': cls, 'player': player, 'hitpoints': 50,
            'precise-x': pos[0], 'precise-y': pos[1], **details}


class Field:
    def __init__(self, ranged=True, size=12, group=6, recheck=False):
        self.recheck = recheck
        self.labels, self.rows = RECHECK if recheck else (ADDRESSES, ROWS)
        self.g = defaultdict(int, {'var103': group, 'var104': size, 'var121': int(ranged),
                                   'var108': 900 if ranged else 912, 'var110': 7 if ranged else 0,
                                   'var93': 7, 'var122': 2, 'var154': 9999, 'timemilli': 10000,
                                   '___ra2___': c.RANGED if ranged else c.MELEE})
        self.pos(363, (3000, 3000))
        self.pos(82, (10, 30))
        self.sn = {'sn-target-point-adjustment': 5, 'sn-focus-player': 7}
        self.focus_enemy = {2}
        self.targets, self.selected, self.visible = {}, {}, True
        self.visible_tiles = {}  # Tile-specific overrides, not global enemy visibility.
        self.local, self.rams, self.orders, self.calls = [], [], [], []
        self.soldiers = [obj(111+j, self.g['var108'], self.pos(363), player=1,
                             **{'target-unique-id': -1}) for j in range(size)]
        self.paths = []
        self.actions(c.reset())

    def pos(self, index, value=None):
        i = key(index)
        if value is not None:
            self.g[i], self.g[i+1] = value
        return self.g[i], self.g[i+1]

    def rhs(self, kind, value):
        if kind.startswith('g:'):
            return self.g[key(value)]
        if kind.startswith('s:'):
            return self.sn[value]
        assert kind.startswith('c:'), kind
        return CONSTS[value] if value in CONSTS else int(value)

    def fact(self, expr):
        op, *a = expr
        if op == 'true':
            return True
        if op == 'or':
            assert len(a) == 2
            return self.fact(a[0]) or self.fact(a[1])
        if op == 'not':
            return not self.fact(a[0])
        if op in ('up-compare-goal', 'up-object-data'):
            x = self.g[key(a[0])] if op == 'up-compare-goal' else self.selected[a[0][12:]]
            return OPS[a[1][2:]](x, self.rhs(a[1], a[2]))
        if op == 'up-point-explored':
            return self.visible_tiles.get(self.pos(a[0]), self.visible)
        if op in ('player-valid', 'stance-toward'):
            return self.sn['sn-focus-player'] in self.focus_enemy
        raise AssertionError(expr)

    def act(self, expr):
        op, *a = expr
        g = self.g
        if op == 'up-jump-direct':
            return self.rhs(*a)
        if op in ('up-modify-goal', 'up-modify-sn'):
            table = self.g if op == 'up-modify-goal' else self.sn
            idx = key(a[0])
            table[idx] = OPS[a[1][2:]](table[idx], self.rhs(a[1], a[2]))
        elif op == 'up-get-indirect-goal':
            g[key(a[2])] = g[self.rhs(*a[:2])]
        elif op == 'up-set-indirect-goal':
            dst = self.rhs(*a[:2])
            assert (c.SLOT <= dst < c.SCOUT_ID or self.recheck and
                    (c.ROUTE <= dst < c.OLD or c.ROUTE_MORE <= dst <= c.ROUTE_GOALS[-1]))
            g[dst] = self.rhs(*a[2:])
        elif op == 'up-copy-point':
            self.pos(a[0], self.pos(a[1]))
        elif op == 'up-add-point':
            assert a[2:] == ['c:', '1']
            self.pos(a[0], [x+y for x, y in zip(self.pos(a[0]), self.pos(a[1]))])
        elif op == 'up-get-point-distance':
            g[key(a[2])] = round(math.dist(self.pos(a[0]), self.pos(a[1])))
        elif op in ('up-lerp-tiles', 'up-cross-tiles'):
            x, y = self.pos(a[0])
            u, v = self.pos(a[1])
            dx, dy = u-x, v-y
            k = self.rhs(*a[2:])/math.hypot(dx, dy)
            if op == 'up-cross-tiles':
                dx, dy = dy, -dx
            self.pos(a[0], (round(x+k*dx), round(y+k*dy)))
        elif op == 'up-bound-precise-point':
            assert a[1:] == ['_true', 'c:', '100']
            self.pos(a[0], [min(11900, max(100, x)) for x in self.pos(a[0])])
        elif op == 'up-get-path-distance':
            assert a[1] == '_true'
            g[key(a[2])] = self.paths.pop(0) if self.paths else 4
        elif op == 'up-get-object-data':
            g[key(a[1])] = self.selected[a[0][12:]]
        elif op == 'up-get-point':
            self.pos(a[1], (self.selected['precise-x']//100, self.selected['precise-y']//100))
        elif op == 'up-set-target-by-id':
            self.selected = self.targets.get(self.rhs(*a), self.selected)
        elif op == 'up-get-search-state':
            g[key(a[0])] = len(self.local)
        elif op == 'up-reset-search':
            assert a == ['_true', '_true', '_false', '_false']
            self.local.clear()
        elif op == 'up-set-target-object':
            assert a[0] == 'search-local'
            self.selected = self.local[self.rhs(*a[1:])]
        elif op == 'up-find-local':
            self.local.extend(o for o in self.rams if o['type'] == a[1])
        elif op == 'up-add-object-by-id':
            self.local.append(self.targets[self.rhs(*a[1:])])
        elif op == 'up-remove-objects':
            assert a[:3] == ['search-local', 'object_data-target-unique-id', 'g:==']
            self.local[:] = [o for o in self.local if o['target-unique-id'] != g[key(a[3])]]
        elif op == 'up-target-objects':
            assert a == ['_true', 'action-default', 'formation-ignore', 'stance-stand-ground']
            self.orders.append(('attack', self.selected['unique-id'], len(self.local)))
        elif op == 'up-target-point':
            self.orders.append((a[1], self.pos(a[0]), len(self.local)))
        elif op == 'xs-script-call':
            self.calls.append(a[0])
        elif op != 'up-reset-filters':
            raise AssertionError(expr)

    def actions(self, actions):
        row = teacher_flow.parse(c.p.rule([c.p.TRUE], *actions))[0][0]
        for expr in row[1]:
            assert self.act(expr) is None

    def run(self, label):
        pc = self.labels[label]
        for _ in range(500):
            if pc < c.START:
                return pc
            facts, actions = self.rows[pc-c.START]
            pc += 1
            if all(self.fact(f) for f in facts):
                for cmd in actions:
                    dest = self.act(cmd)
                    if dest is not None:
                        pc = dest
                        break
        raise AssertionError('nonterminating branch')

    def tower(self, x=3900, y=3000, uid=77, reach=10, cls=952, visible=None, hp=50):
        self.selected = self.targets[uid] = obj(uid, cls, (x, y), base=79, hitpoints=hp)
        if visible is not None:
            self.visible_tiles[x//100, y//100] = visible
        self.g.update(vartmp3264=uid, vartmp3265=reach)
        assert self.run('tower') == 2078

    def cover(self, *rams):
        self.rams = rams
        assert self.run('cover') == 2095
        assert not self.local
        self.local = list(self.soldiers)

    def target(self, enemy, filtered=True):
        self.selected = enemy
        self.targets[enemy['unique-id']] = enemy
        self.g['vartmp3356'] = enemy['class-id']
        for entry in ([2293, 2306] if filtered else [2293]):
            self.g['___ra3___'] = entry
            assert self.run('unit') == 9205
