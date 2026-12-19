"""Small independent PER reader and batched evaluator for the generated subset.

This checks emitted syntax, ordering, state and masks. Engine-owned facts are
supplied by a fixture. It is not an implementation of the native AI engine.
"""
from collections import defaultdict, namedtuple
import operator
import re

import numpy as np
from tools import per_signals


Rule = namedtuple('Rule', 'facts orders')
TOKEN = re.compile(r'\(|\)|"[^"\r\n]*"|[^\s()"]+')
COMPARE = {'==': operator.eq, '!=': operator.ne, '<': operator.lt, '>': operator.gt,
           '<=': operator.le, '>=': operator.ge}
CALC = {'=': lambda _, y: y, '+': operator.add, '-': operator.sub}
AGES = dict(zip(('dark-age', 'feudal-age', 'castle-age', 'imperial-age'), range(4)))
QUANTITIES = {'unit-type-count-total', 'unit-type-count', 'building-type-count-total',
              'building-type-count', 'food-amount', 'wood-amount', 'gold-amount',
              'military-population', 'housing-headroom', 'population-headroom',
              'current-age', 'strategic-number', 'players-unit-type-count'}
FACTS = {
    **per_signals.CHECKS,
    'true': 0, 'player-number': 1, 'player-in-game': 1, 'stance-toward': 2, 'players-stance': 2,
    'players-unit-type-count': 4, 'goal': 2, 'up-compare-goal': 3, 'current-age': 2,
    'unit-type-count': 3, 'unit-type-count-total': 3, 'building-type-count': 3,
    'building-type-count-total': 3, 'food-amount': 2, 'wood-amount': 2, 'gold-amount': 2,
    'military-population': 2, 'housing-headroom': 2, 'population-headroom': 2, 'can-train': 1,
    'can-build': 1, 'can-research': 1, 'research-completed': 1, 'town-under-attack': 0,
    'strategic-number': 3, 'not': 1,
}
ACTIONS = {
    **per_signals.ORDERS,
    'set-goal': 2, 'up-get-fact': 3, 'up-modify-goal': 3, 'set-strategic-number': 2,
    'up-log-data': 4, 'disable-self': 0, 'train': 1, 'research': 1, 'build': 1, 'attack-now': 0,
}
STANCES = {'enemy': 1, 'ally': 2, 'neutral': 3}
UNITS = {'villager', 'spearman', 'battering-ram', '38', '358', '24', '6', '93', '4', '7', '274'}
BUILDINGS = {'town-center', 'mill', 'house', 'farm', 'barracks', 'market', 'lumber-camp',
             'mining-camp', 'archery-range', 'stable', 'blacksmith', 'monastery', 'siege-workshop'}
TECH = {'feudal-age', 'castle-age', 'imperial-age', 'ri-loom', 'ri-wheel-barrow', 'ri-fletching',
        'ri-horse-collar', 'ri-bloodlines', 'ri-bow-saw', 'ri-bodkin-arrow', 'ri-forging',
        'ri-double-bit-axe', 'ri-crossbow', 'ri-pikeman', 'ri-elite-skirmisher'}


def number(raw):
    if not re.fullmatch(r'-?[0-9]+', raw) or not -(2**31) <= int(raw) < 2**31:
        raise ValueError('expected a signed 32-bit integer: '+raw)
    return int(raw)


def splitop(raw):
    return tuple(raw.split(':', 1)) if ':' in raw else ('c', raw)


def read_tree(body):
    """Parse each byte apart from whitespace and full-line comments."""
    if not body.isascii() or any(len(line) > 255 for line in body.splitlines()):
        raise ValueError('invalid encoding or line length')
    stack = [[]]
    for line in body.splitlines():
        if line.strip().startswith(';'):
            continue
        pos = 0
        for match in TOKEN.finditer(line):
            if line[pos:match.start()].strip():
                raise ValueError('unreadable token')
            token = match.group()
            pos = match.end()
            if token == '(':
                stack.append([])
            elif token == ')':
                if len(stack) == 1 or not stack[-1]:
                    raise ValueError('extra closing parenthesis or empty expression')
                node = tuple(stack.pop())
                stack[-1].append(node)
            else:
                stack[-1].append(token)
        if line[pos:].strip():
            raise ValueError('unterminated string')
    if len(stack) != 1 or not stack[0]:
        raise ValueError('empty or incomplete script')
    return stack[0]


class Reader:
    def __init__(self, body):
        self.goals = set()
        self.sns = set()
        self.rules = []
        self.max_length = 0
        self.signals = False
        for node in read_tree(body):
            if not isinstance(node, tuple) or node[0] != 'defrule' or node.count('=>') != 1:
                raise ValueError('expected defrule')
            i = node.index('=>')
            facts, actions = node[1:i], node[i+1:]
            count = sum(self.validate(f, FACTS) for f in facts)
            count += sum(self.validate(a, ACTIONS) for a in actions)
            if not facts or not actions or count > 32:
                raise ValueError('invalid rule length')
            self.max_length = max(self.max_length, count)
            self.rules.append(Rule(facts, actions))

    def summary(self):
        return dict(rules=len(self.rules), max_clauses=self.max_length, goals=len(self.goals),
                    first=min(self.goals), last=max(self.goals), strategic_numbers=len(self.sns))

    def goal(self, raw):
        value = number(raw)
        if not 41 <= value <= 16000:
            raise ValueError('unallocated goal')
        self.goals.add(value)

    def validate(self, node, known):
        if not isinstance(node, tuple) or known.get(node[0]) != len(node)-1:
            raise ValueError('unsupported command or wrong argument count: '+repr(node))
        op, args = node[0], node[1:]
        if op == 'not':
            return 1+self.validate(args[0], FACTS)
        if any(not isinstance(x, str) for x in args):
            raise ValueError('unexpected expression')
        if op in per_signals.SIGNALS:
            self.signals = True
            per_signals.validate(op, args, number, self.goal)
            return 1
        if op in ('train', 'can-train', 'unit-type-count', 'unit-type-count-total') and args[0] not in UNITS:
            raise ValueError('unmapped unit')
        if op == 'players-unit-type-count' and args[1] not in UNITS:
            raise ValueError('unmapped observed unit')
        if op in ('build', 'can-build', 'building-type-count', 'building-type-count-total') and args[0] not in BUILDINGS:
            raise ValueError('unmapped building')
        if op in ('research', 'can-research', 'research-completed') and args[0] not in TECH:
            raise ValueError('unmapped technology')
        if op in ('goal', 'set-goal', 'up-modify-goal', 'up-compare-goal'):
            self.goal(args[0])
        if op in ('set-strategic-number', 'strategic-number'):
            if not re.fullmatch(r'sn-[a-z0-9-]+', args[0]):
                raise ValueError('bad strategic number')
            self.sns.add(args[0])
        if op in ('goal', 'set-goal', 'set-strategic-number'):
            number(args[1])
        if op in QUANTITIES or op in ('up-compare-goal', 'up-modify-goal'):
            prefix, operation = splitop(args[-2])
            if operation not in (CALC if op == 'up-modify-goal' else COMPARE):
                raise ValueError('invalid operation')
            if prefix == 'g':
                self.goal(args[-1])
            elif prefix == 'c':
                if op != 'current-age' or args[-1] not in AGES:
                    number(args[-1])
            else:
                raise ValueError('unsupported value source')
        if op == 'up-get-fact':
            if tuple(args[:2]) not in (('0', '0'), ('28', 'house')):
                raise ValueError('unmapped fact ID')
            self.goal(args[2])
        if op == 'up-log-data':
            if args[0] != '0' or not re.fullmatch(r'"ABP[34567] [a-z0-9_]+=%d"', args[1]) or args[2] != 'g:':
                raise ValueError('invalid decision log')
            self.goal(args[3])
        if op in ('player-number', 'player-in-game', 'players-stance', 'stance-toward',
                  'players-unit-type-count'):
            if args[0] != 'target-player' and not 1 <= number(args[0]) <= 8:
                raise ValueError('unknown player')
            if op in ('players-stance', 'stance-toward') and args[1] not in STANCES:
                raise ValueError('unknown stance')
        return 1


class Machine:
    """Execute one scan at a time for multiple independent seats.

    values maps tuples such as ('can-train','38') to scalars or row arrays.
    Relations and known enemy counts have one column per player, plus column zero.
    Orders and logs are reset before each scan. Goal and SN arrays are persistent.
    """
    def __init__(self, reader, n):
        self.reader, self.n = reader, n
        self.rows = np.arange(n)
        self.goals = defaultdict(self.zeros)
        self.sns = defaultdict(self.zeros)
        self.disabled = defaultdict(lambda: np.zeros(n, dtype=bool))
        self.values = {}
        self.orders = defaultdict(self.zeros)
        self.logs = {}
        self.commands = []
        self.signals = per_signals.Signals(self) if reader.signals else None

    def zeros(self):
        return np.zeros(self.n, dtype=np.int64)

    def at(self, key):
        return self.values.get(key, 0)

    def player(self, raw):
        return self.sns['sn-target-player-number'] if raw == 'target-player' else int(raw)

    def compare(self, lhs, op, rhs):
        prefix, code = splitop(op)
        rhs = self.goals[int(rhs)] if prefix == 'g' else AGES[rhs] if rhs in AGES else int(rhs)
        return COMPARE[code](lhs, rhs)

    def test(self, node):
        k, args = node[0], node[1:]
        if k in per_signals.CHECKS:
            return self.signals.fact(k, args)
        if k == 'not':
            return np.logical_not(self.test(args[0]))
        if k == 'true':
            return True
        if k == 'goal':
            return self.goals[int(args[0])] == int(args[1])
        if k == 'up-compare-goal':
            return self.compare(self.goals[int(args[0])], *args[1:])
        if k == 'player-number':
            return self.at((k,)) == self.player(args[0])
        if k == 'player-in-game':
            return self.values[(k,)][self.rows, self.player(args[0])]
        if k in ('players-stance', 'stance-toward'):
            return self.values[(k,)][self.rows, self.player(args[0])] == STANCES[args[1]]
        if k == 'players-unit-type-count':
            v = self.values.get((k, args[1]))
            return self.compare(0 if v is None else v[self.rows, self.player(args[0])], *args[-2:])
        if k == 'strategic-number':
            return self.compare(self.sns[args[0]], *args[1:])
        if k in QUANTITIES:
            return self.compare(self.at(node[:-2]), *args[-2:])
        return self.at(node)

    def write(self, target, mask, value):
        items = value if np.isscalar(value) else value[mask]
        if np.any(np.asarray(items) < -(2**31)) or np.any(np.asarray(items) >= 2**31):
            raise OverflowError('goal arithmetic overflow')
        target[mask] = items

    def apply(self, key, cmd, mask):
        k, args = cmd[0], cmd[1:]
        if k in per_signals.ORDERS and not self.signals.apply(k, args, mask):
            return
        if k == 'set-goal':
            self.write(self.goals[int(args[0])], mask, int(args[1]))
        elif k == 'up-get-fact':
            name = ('game-time',) if args[0] == '0' else ('building-type-count', args[1])
            self.write(self.goals[int(args[2])], mask, self.at(name))
        elif k == 'up-modify-goal':
            dest = self.goals[int(args[0])]
            prefix, code = splitop(args[1])
            value = self.goals[int(args[2])] if prefix == 'g' else int(args[2])
            self.write(dest, mask, CALC[code](dest, value))
        elif k == 'set-strategic-number':
            self.write(self.sns[args[0]], mask, int(args[1]))
        elif k == 'disable-self':
            self.disabled[key][mask] = True
        elif k == 'up-log-data':
            name = args[1].split()[1].split('=')[0]
            self.logs[name] = np.where(mask, self.goals[int(args[3])], -1)
        else:
            self.orders[cmd][mask] += 1
            self.commands.append((cmd, mask.copy()))

    def scan(self, values):
        self.values = values
        if self.signals is not None:
            self.signals.begin(values)
        self.commands.clear()
        self.orders.clear()
        self.logs.clear()
        for i, rule in enumerate(self.reader.rules):
            active = ~self.disabled[i]
            for clause in rule.facts:
                active &= np.asarray(self.test(clause), dtype=bool)
                if not active.any():
                    break
            if active.any():
                for cmd in rule.orders:
                    self.apply(i, cmd, active)
        return self
