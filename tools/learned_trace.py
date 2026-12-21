"""Walk only the added rules read back from a linked file, using synthetic facts.

The queue reader follows the original indirect indices as far as the input to
the native train function. No unit movement, production or fight is simulated.
"""
from __future__ import annotations

from math import isqrt
import re

from tools import learned_guard as guard, learned_link as link, learned_vm as vm

# Private keys in the OFFLINE interpreter, never allocated in linked game code.
CLOCK, TARGET, ENEMY, EXIT, FLAG, RANGE = range(11000, 11006)
ABI = guard.SYMBOLS
BACK = {link.RESUME, guard.OBSERVE + 1, guard.APPLY + 1}


def need(ok, label):
    if not ok:
        raise ValueError('linked path: ' + label)


def translate(form):
    """Convert a strict subset of control operations to private VM state."""
    head = form[0]
    if head == 'up-jump-direct':
        need(len(form) == 3 and form[1] == 'c:', 'jump operand')
        return f'(set-goal {EXIT} {int(form[2])})'
    if head == 'up-get-fact':
        need(form[1:3] == ['0', '0'], 'only the game clock is bound')
        return f'(up-modify-goal {form[3]} g:= {CLOCK})'
    if head == 'up-get-point-distance':
        need(form[1:3] == ['vec223', 'vec2Tmp446'], 'unbound vector')
        return f'(up-modify-goal {form[3]} g:= {RANGE})'
    if head == 'up-modify-flag':
        need(form[1:] == ['boolvar807', 'c:+', '4'], 'unexpected flag write')
        return f'(set-goal {FLAG} 4)'
    if head in ('up-modify-sn', 'up-compare-sn'):
        dest = {'sn-target-player': TARGET, '363': ENEMY}[form[1]]
        head = head.replace('-sn', '-goal')
        form = [head, str(dest), *form[2:]]
    if head in ('up-compare-goal', 'up-modify-goal') and form[2] == 's:=':
        form = [head, form[1], 'g:=', str({'sn-target-player': TARGET, '363': ENEMY}[form[3]])]
    def atom(t):
        if isinstance(t, list):
            return translate(t)
        if head in ('goal', 'up-compare-goal', 'up-modify-goal'):
            return str(ABI.get(t, t))
        return t
    return '(' + ' '.join(atom(t) for t in form) + ')'


class Trace:
    @staticmethod
    def _source(raw):
        return link.unlink(raw), raw.split(link.BEGIN)[1].split(link.FINISH)[0].decode('ascii')

    @staticmethod
    def _execute(code, state, facts):
        return vm.run(code, state, facts)

    def __init__(self, raw):
        self.base, extra = self._source(raw)
        forms = vm._parse(vm._tokens(extra))
        self.last = link.RULES + len(forms) - 1
        self.blocks = {}
        start = link.RULES
        code = []
        for address, form in enumerate(forms, start):
            need(form[0] == 'defrule', 'non-rule')
            if address == self.last:
                need(form == ['defrule', ['true'], '=>', ['do-nothing']], 'fallthrough terminator')
                break
            code.append(translate(form))
            if form[-1][0] == 'up-jump-direct':
                self.blocks[start] = ('\n'.join(code), address + 1)
                code = []
                start = address + 1
        need(not code, 'unterminated subroutine')
        self.calls = {}
        for n in (link.ENTRY, guard.OBSERVE, guard.APPLY):
            block = self.rule(raw, n)
            m = re.search(r'\(up-jump-direct c: (\d+)\)\)$', block)
            need(m and int(m[1]) in self.blocks, 'invalid call')
            self.calls[n] = int(m[1])
        need(f'(set-goal {guard.SIGNAL} 0))' in self.rule(raw, guard.RESET), 'group reset')
        need(self.calls[link.ENTRY] == link.RULES + 1, 'start after skip')
        need('(up-modify-goal var4989 c:= 16)' in self.rule(raw, link.ENTRY), 'loop index')
        self.read = re.findall(r'\((up-modify-goal|up-get-indirect-goal) ([^()]+)\)',
                               self.rule(raw, 6778))
        need(len(self.read) == 7, 'queue reads')
        self.ids = dict(re.findall(r'\(defconst (\w+) (\d+)\)', self.base.decode('utf8')))
        for n, term in ((6777, 'var4989 c:<= 0'), (6779, 'up-train-site-ready g: varTmp2502'),
                        (6781, 'var4994 g:= varTmp2502'), (6781, 'c: _fcn_DUC_train'),
                        (689, 'up-can-train _true_ g: var1275'),
                        (711, 'up-target-point 0 action-train g: var1275'),
                        (2472, 'boolvar807 c:- 4'), (2475, 'boolvar807 c:!= 4')):
            need(term in self.rule(raw, n), 'native operand ' + str(n))

    @staticmethod
    def rule(raw, n):
        data = raw.split(f'; Rule #{n}\r\n'.encode(), 1)[1].split(b'; Rule #', 1)[0]
        return ' '.join(data.decode('utf8').split())

    def run(self, caller, goals, facts):
        pc = link.RULES if caller is None else self.calls[caller]
        state = dict(goals)
        if caller == guard.OBSERVE:
            dx = state[363] - state[15950]
            dy = state[364] - state[15951]
            state[RANGE] = isqrt(dx * dx + dy * dy)
        for _ in range(len(self.blocks) + 1):
            code, fall = self.blocks[pc]
            if 'target-player ' in code and '(players-unit-type-count ' in code:
                need(state[TARGET] == state[ENEMY], 'incorrect opponent during scoring')
            state[EXIT] = fall
            state = self._execute(code, state, facts)
            pc = state.pop(EXIT)
            if pc == self.last or pc in BACK:
                need(pc == (self.last if caller is None else caller + 1), 'bad return')
                return state
        raise ValueError('loop in added code')

    def first(self, goals):
        """Apply the original #6778, then the argument copy in #6781 if eligible."""
        state = dict(goals)
        ident = lambda name: int(self.ids[name])
        state[ident('var4989')] = 16
        for op, args in self.read:
            a, b, c = args.split()
            if op == 'up-get-indirect-goal':
                need(a == 'g:', 'unexpected pointer')
                state[ident(c)] = state[state[ident(b)]]
            elif b == 'g:=':
                state[ident(a)] = state[ident(c)]
            else:
                need(b in ('c:+', 'c:-'), 'bad index math')
                state[ident(a)] += int(c) if b == 'c:+' else -int(c)
        need(state[ident('var4989')] == 15, 'first slot')
        state[ident('var4994')] = state[ident('varTmp2502')]
        return state[ident('var1275')], state[ident('varTmp2503')]
