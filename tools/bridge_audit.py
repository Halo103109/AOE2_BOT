"""Read-only whitelist audit of the PER observation rules appended by AB-Core 0.6.3.

Standard library only, no IO. Input is just the appended ASCII text (LF or CRLF)
and the zero-based ID of its first rule. Comments and strings are lexed before
any check, so neither can hide or forge a command. Anything not listed below is
rejected: orders, chat, building, queues, flags, resign, files, loads, indirect
addresses and every other SN or Goal write.
"""
from __future__ import annotations

import re

GOALS = range(12200, 14000)  # Only local scratch Goals may be written.
FOCUS = ('sn-focus-player-number', 'sn-focus-player')  # The only SN that may change (save/restore).
LOG = ('0', '"AB63 %d"', 'g:', '12208')
CALL_RE = re.compile(r'"ab[A-Za-z0-9_]*"')
MATH_RE = re.compile(r'[cgs]:(=|\+|-|\*|/|z/|mod|min|max|neg|%\*|%/)')

# Argument kinds after the head: a = any plain atom (read only), m = math op,
# digit n = constant Goal written together with the next n-1 Goals.
ACTIONS = {
    'do-nothing': '',
    'up-full-reset-search': '',
    'up-reset-search': 'aaaa',
    'up-reset-filters': '',
    'up-find-local': 'aaaa',
    'up-find-remote': 'aaaa',
    'up-find-resource': 'aaaa',
    'up-find-status-local': 'aaaa',
    'up-find-status-remote': 'aaaa',
    'up-filter-distance': 'aaaa',
    'up-filter-status': 'aaaa',
    'up-filter-include': 'aaaa',
    'up-filter-exclude': 'aaaa',
    'up-filter-range': 'aaaa',
    'up-remove-objects': 'aaaa',
    'up-clean-search': 'aaa',
    'up-set-target-object': 'aaa',
    'up-set-target-point': 'a', 'up-set-precise-target-point': 'a',
    'up-get-object-data': 'a1',
    'up-get-object-target-data': 'a1',
    'up-get-target-fact': 'aa1',
    'up-get-search-state': '4',
    'up-get-fact': 'aa1',
    'up-get-player-fact': 'aaa1',
    'up-get-point': 'a2',
    'set-goal': '1a',
    'up-modify-goal': '1ma',
}
# Read-only facts: head -> arity (all plain atoms).
FACTS = {
    'true': 0, 'false': 0, 'goal': 2, 'up-compare-goal': 3, 'up-compare-sn': 3,
    'up-compare-const': 3, 'game-time': 2, 'current-age': 2,
    'player-in-game': 1, 'stance-toward': 2, 'up-set-target-object': 3, 'up-point-explored': 3,
}
LOGIC = {'and', 'or', 'nand', 'nor'}

_TOKEN_RE = re.compile(
    r'(?P<ws>[ \t\n]+)|(?P<comment>;[^\n]*)|(?P<string>"[^"\\\n]*")'
    r'|(?P<lparen>\()|(?P<rparen>\))|(?P<atom>[^\s();"\\]+)'
)


class _Str(str):
    """A string literal, kept with its quotes so it never equals an atom."""


def _parse(text):
    stack, line, pos = [[]], 1, 0
    for m in _TOKEN_RE.finditer(text):
        if m.start() != pos:
            break
        pos, kind, tok = m.end(), m.lastgroup, m.group()
        if kind == 'ws':
            line += tok.count('\n')
        elif kind == 'lparen':
            stack.append([])
            stack[-1].append(line)  # first slot: line of the form
        elif kind == 'rparen':
            if len(stack) == 1:
                raise ValueError(f'extra closing parenthesis at line {line}')
            done = stack.pop()
            stack[-1].append(done)
        elif kind == 'string':
            stack[-1].append(_Str(tok))
        elif kind == 'atom':
            stack[-1].append(tok.lower())
    if pos != len(text):
        raise ValueError(f'unexpected syntax at line {line}')
    if len(stack) != 1:
        raise ValueError(f'unclosed parenthesis opened at line {stack[-1][0]}')
    return stack[0]


def _atom(x):
    return isinstance(x, str) and not isinstance(x, _Str)


def _head(form, where):
    if not isinstance(form, list) or len(form) < 2 or not _atom(form[1]):
        raise ValueError(f'{where}: expected (command ...) at line {form[0] if isinstance(form, list) else "?"}')
    return form[0], form[1], form[2:]


def _goal(arg, width, line):
    if not _atom(arg) or not arg.isdigit() or int(arg) not in GOALS or int(arg) + width - 1 not in GOALS:
        raise ValueError(f'goal write {arg!r} outside {GOALS.start}..{GOALS.stop - 1} at line {line}')
    return list(range(int(arg), int(arg) + width))


def _fact(form):
    line, head, args = _head(form, 'fact')
    if head == 'not' and len(args) == 1 or head in LOGIC and len(args) >= 2:
        for sub in args:
            _fact(sub)
        return
    if FACTS.get(head) != len(args) or not all(map(_atom, args)):
        raise ValueError(f'fact not allowed: {head} at line {line}')


def _action(form, out):
    line, head, args = _head(form, 'action')
    if head == 'xs-script-call' and len(args) == 1 and isinstance(args[0], _Str) and CALL_RE.fullmatch(args[0]):
        out['calls'].append(args[0][1:-1])
    elif head == 'up-log-data' and tuple(args) == LOG:
        pass
    elif head == 'up-jump-direct' and len(args) == 2 and args[0] == 'c:' and _atom(args[1]) and args[1].isdigit():
        out['jumps'].append((int(args[1]), line))
    elif head == 'up-modify-sn' and len(args) == 3 and args[0] in FOCUS and args[1] in ('c:=', 'g:=', 's:=') and _atom(args[2]):
        out['focus'] += 1
    elif head == 'set-strategic-number' and len(args) == 2 and args[0] in FOCUS and _atom(args[1]):
        out['focus'] += 1
    elif head in ACTIONS and len(ACTIONS[head]) == len(args) and all(map(_atom, args)):
        for kind, arg in zip(ACTIONS[head], args):
            if kind.isdigit():
                out['writes'].update(_goal(arg, int(kind), line))
            elif kind == 'm' and not MATH_RE.fullmatch(arg):
                raise ValueError(f'bad math op {arg!r} at line {line}')
    else:
        raise ValueError(f'action not allowed: {head} at line {line}')


def audit(text: str, start: int) -> dict:
    """Audit appended observation rules; raise ValueError on anything outside the whitelist."""
    if not isinstance(text, str) or type(start) is not int or start < 0:
        raise ValueError('need text: str and start: non-negative int')
    if not text.isascii():
        raise ValueError('non-ASCII input')
    text = text.replace('\r\n', '\n')
    if '\r' in text:
        raise ValueError('bare CR line ending')
    out = {'jumps': [], 'calls': [], 'writes': set(), 'focus': 0}
    top = _parse(text)
    for rule in top:
        line, head, body = _head(rule, 'top level')
        if head != 'defrule' or body.count('=>') != 1:
            raise ValueError(f'only (defrule facts => actions) allowed at line {line}')
        cut = body.index('=>')
        facts, actions = body[:cut], body[cut + 1:]
        if not facts or not actions:
            raise ValueError(f'empty facts or actions at line {line}')
        for form in facts:
            _fact(form)
        for form in actions:
            _action(form, out)
    if not top:
        raise ValueError('no defrule')
    end = start + len(top)
    for target, line in out['jumps']:
        if not start <= target < end:
            raise ValueError(f'jump {target} outside {start}..{end - 1} at line {line}')
    return {
        'rules': len(top),
        'jumps': [t for t, _ in out['jumps']],
        'calls': out['calls'],
        'writes': sorted(out['writes']),
        'focus': out['focus'],
    }
