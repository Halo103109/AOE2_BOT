"""Offline micro validator for generated integer PER scoring and decision rules.

It runs each defrule once, in order, over a copy of the goals. Only goal facts,
goal writes and boolean logic are executed. Every other fact must be supplied
by the caller as normalized text such as ``(food-amount >= 60)``. The whole
program is checked before the first rule runs, so a rejected construct fails
even when its rule would not fire. This is not an implementation of the AoE
engine and it never evaluates text as Python.
"""
from functools import lru_cache
import operator
import re


LOW, HIGH = -2**31, 2**31-1
GOALS = 16000  # DE, same range as the linked ABI
COMPARE = {'==': operator.eq, '!=': operator.ne, '<': operator.lt, '>': operator.gt,
           '<=': operator.le, '>=': operator.ge}
MODIFY = {'=': lambda _, y: y, '+': operator.add, '-': operator.sub}
INTEGER = re.compile(r'-?[0-9]{1,10}\Z')
ATOM = re.compile(r'[!-~]+\Z')


class PerError(ValueError):
    """The program is outside the supported subset, or an input is invalid."""


def _tokens(program):
    if not isinstance(program, str):
        raise PerError('program must be a string')
    if not program.isascii():
        raise PerError('program must be ASCII')
    tokens = []
    for number, line in enumerate(program.splitlines(), 1):
        code = line.split(';', 1)[0]
        if '"' in code:
            raise PerError(f'line {number}: strings are not supported')
        tokens += code.replace('(', ' ( ').replace(')', ' ) ').split()
    return tokens


def _parse(tokens):
    stack = [[]]
    for token in tokens:
        if token == '(':
            stack.append([])
        elif token == ')':
            if len(stack) == 1:
                raise PerError('unbalanced )')
            done = stack.pop()
            stack[-1].append(done)
        elif ATOM.fullmatch(token):
            stack[-1].append(token)
        else:
            raise PerError(f'invalid token {token!r}')
    if len(stack) != 1:
        raise PerError('unbalanced (')
    return stack[0]


def _text(node):
    return '(' + ' '.join(map(_text, node)) + ')' if isinstance(node, list) else node


def _bound(value):
    if not LOW <= value <= HIGH:
        raise PerError(f'{value} is outside the signed 32-bit range')
    return value


def _int(token):
    if not isinstance(token, str) or not INTEGER.fullmatch(token):
        raise PerError(f'expected an integer literal, got {_text(token)}')
    return _bound(int(token))


def _goal(token):
    goal = _int(token)
    if not 1 <= goal <= GOALS:
        raise PerError(f'goal {goal} is outside 1..{GOALS}')
    return goal


def _args(node, count):
    if len(node) != count+1:
        raise PerError(f'{node[0]} takes {count} argument(s): {_text(node)}')
    return node[1:]


def _op(token, table):
    kind, colon, op = token.rpartition(':') if isinstance(token, str) else ('', '', '')
    if not colon or kind not in ('c', 'g') or op not in table:
        raise PerError(f'unsupported operator {_text(token)}')
    return kind, table[op]


def _operand(kind, token):
    """Return a reader for a constant or a goal operand."""
    if kind == 'c':
        value = _int(token)
        return lambda goals: value
    source = _goal(token)
    return lambda goals: goals.get(source, 0)


def _head(node, what):
    if not isinstance(node, list) or not node or not isinstance(node[0], str):
        raise PerError(f'expected {what}, got {_text(node)}')
    return node[0]


def _condition(node, facts):
    head = _head(node, 'a fact')
    if head == 'true':
        _args(node, 0)
        return lambda goals, values: True
    if head == 'not':
        inner = _condition(_args(node, 1)[0], facts)
        return lambda goals, values: not inner(goals, values)
    if head in ('and', 'or'):
        a, b = (_condition(x, facts) for x in _args(node, 2))
        if head == 'and':
            return lambda goals, values: a(goals, values) and b(goals, values)
        return lambda goals, values: a(goals, values) or b(goals, values)
    if head == 'goal':
        goal, value = _args(node, 2)
        goal, value = _goal(goal), _int(value)
        return lambda goals, values: goals.get(goal, 0) == value
    if head == 'up-compare-goal':
        goal, op, operand = _args(node, 3)
        goal, (kind, compare) = _goal(goal), _op(op, COMPARE)
        read = _operand(kind, operand)
        return lambda goals, values: compare(goals.get(goal, 0), read(goals))
    key = _text(node)
    facts.add(key)
    return lambda goals, values: values[key]


def _action(node):
    head = _head(node, 'an action')
    if head == 'set-goal':
        goal, value = _args(node, 2)
        goal, value = _goal(goal), _int(value)

        def act(goals):
            goals[goal] = value
        return act
    if head == 'up-modify-goal':
        goal, op, operand = _args(node, 3)
        goal, (kind, modify) = _goal(goal), _op(op, MODIFY)
        read = _operand(kind, operand)

        def act(goals):
            goals[goal] = _bound(modify(goals.get(goal, 0), read(goals)))
        return act
    raise PerError(f'unsupported action {_text(node)}: only goal writes are allowed')


def _rule(form, facts):
    if _head(form, 'a defrule') != 'defrule':
        raise PerError(f'only defrule forms are supported, got {_text(form)}')
    body = form[1:]
    if body.count('=>') != 1:
        raise PerError('a defrule needs exactly one =>')
    cut = body.index('=>')
    conditions, actions = body[:cut], body[cut+1:]
    if not conditions or not actions:
        raise PerError('a defrule needs at least one fact and one action')
    return [_condition(x, facts) for x in conditions], [_action(x) for x in actions]


def _check_inputs(goals, facts):
    if not isinstance(goals, dict) or not isinstance(facts, dict):
        raise PerError('goals and facts must be dicts')
    for goal, value in goals.items():
        if type(goal) is not int or not 1 <= goal <= GOALS:
            raise PerError(f'invalid goal id {goal!r}')
        if type(value) is not int:
            raise PerError(f'goal {goal} must hold an int')
        _bound(value)


@lru_cache(maxsize=12)
def _program(program):
    # Cache only syntax and external names. Never retain observations or state.
    required = set()
    rules = [_rule(form, required) for form in _parse(_tokens(program))]
    return rules, frozenset(required)


def run(program: str, goals: dict[int, int], facts: dict[str, bool]) -> dict[int, int]:
    """Run every defrule once in order and return the new goals; inputs stay unchanged."""
    _check_inputs(goals, facts)
    if not isinstance(program, str):
        raise PerError('program must be a string')
    rules, required = _program(program)
    for key in required:
        if key not in facts:
            raise PerError(f'fact {key} needs an explicit boolean value')
        if not isinstance(facts[key], bool):
            raise PerError(f'fact {key} must be True or False')
    state = dict(goals)
    for tests, actions in rules:
        if all(test(state, facts) for test in tests):
            for act in actions:
                act(state)
    return state
