"""Parse once and interpret a tiny integer XS subset used to migrate static scoring.

Grammar (whitespace free-form, nothing else accepted):
    program := func+
    func    := 'void' NAME '(' ')' block
    block   := '{' stmt* '}'
    stmt    := 'int' NAME '=' SIGNED ';'
             | NAME '=' NAME ('+' | '-') POSITIVE ';'     (same NAME on both sides)
             | 'if' '(' 'xsGetGoal' '(' GOAL ')' '==' SIGNED ')' block
             | 'xsSetGoal' '(' GOAL ',' (NAME | SIGNED) ')' ';'
             | NAME '(' ')' ';'                          (a function defined earlier)
Values are 32-bit signed; goals are 1..16000. Every invalid input raises ValueError.
"""
import re

GOALS = range(1, 16001)
INT_MIN, INT_MAX = -2**31, 2**31 - 1
MAX_SOURCE = 1 << 20      # characters
MAX_TOKENS = 200_000
MAX_NEST = 32             # nested blocks inside one function
MAX_DEPTH = 96            # blocks plus calls alive at run time
MAX_STEPS = 100_000       # statements executed per run
TOKEN = re.compile(r'[ \t\r\n]+|(?P<name>[A-Za-z][A-Za-z0-9]*)|(?P<num>[0-9]+)|(?P<op>==|[{}();=+,-])')
RESERVED = frozenset('void int if else return xsGetGoal xsSetGoal while for do switch case default '
                     'break continue rule const static extern bool float string vector true false '
                     'include mutable export'.split())


def _tokens(source):
    if type(source) is not str or len(source) > MAX_SOURCE:
        raise ValueError('source must be a str within limits')
    out, at = [], 0
    while at < len(source):
        m = TOKEN.match(source, at)
        if m is None:
            raise ValueError(f'unknown character at offset {at}')
        at = m.end()
        if m.lastgroup:
            out.append((m.lastgroup, m.group()))
            if len(out) > MAX_TOKENS:
                raise ValueError('too many tokens')
    return out


class _Parser:
    def __init__(self, source):
        self.toks, self.at = _tokens(source), 0
        self.funcs = {}

    def peek(self, k=0):
        i = self.at + k
        return self.toks[i] if i < len(self.toks) else ('end', '')

    def take(self, value=None, kind=None):
        tok = self.peek()
        if (value is not None and tok[1] != value) or (kind is not None and tok[0] != kind) or tok[0] == 'end':
            raise ValueError(f'unexpected {tok[1]!r} at token {self.at}')
        self.at += 1
        return tok[1]

    def name(self):
        word = self.take(kind='name')
        if word in RESERVED:
            raise ValueError(f'reserved word {word!r}')
        return word

    def number(self, signed=True):
        sign = -1 if signed and self.peek()[1] == '-' and self.take('-') else 1
        digits = self.take(kind='num')
        if len(digits) > 1 and digits[0] == '0':
            raise ValueError(f'leading zero in {digits!r}')
        value = sign * int(digits)
        if not INT_MIN <= value <= INT_MAX or (not signed and value < 1):
            raise ValueError(f'integer out of range: {value}')
        return value

    def goal(self):
        value = self.number(signed=False)
        if value not in GOALS:
            raise ValueError(f'goal out of range: {value}')
        return value

    def program(self):
        while self.peek()[0] != 'end':
            self.take('void')
            fname = self.name()
            if fname in self.funcs:
                raise ValueError(f'function redefined: {fname}')
            self.take('(')
            self.take(')')
            self.scopes, self.locals = [], set()
            body = self.block()
            self.funcs[fname] = (body, frozenset(self.locals))
        if not self.funcs:
            raise ValueError('no function')
        clash = {n for _, names in self.funcs.values() for n in names} & set(self.funcs)
        if clash:
            raise ValueError(f'variable shares a function name: {sorted(clash)}')
        return {k: body for k, (body, _) in self.funcs.items()}

    def visible(self, var):
        if not any(var in s for s in self.scopes):
            raise ValueError(f'undefined variable: {var}')
        return var

    def block(self):
        if len(self.scopes) >= MAX_NEST:
            raise ValueError('blocks nested too deeply')
        self.take('{')
        self.scopes.append(set())
        body = []
        while self.peek()[1] != '}':
            body.append(self.statement())
        self.take('}')
        self.scopes.pop()
        return tuple(body)

    def statement(self):
        word = self.peek()[1]
        if word == 'int':
            self.take('int')
            var = self.name()
            if any(var in s for s in self.scopes):
                raise ValueError(f'variable redefined: {var}')
            self.take('=')
            value = self.number()
            self.take(';')
            self.scopes[-1].add(var)
            self.locals.add(var)
            return ('decl', var, value)
        if word == 'if':
            self.take('if'), self.take('('), self.take('xsGetGoal'), self.take('(')
            goal = self.goal()
            self.take(')'), self.take('==')
            value = self.number()
            self.take(')')
            return ('if', goal, value, self.block())
        if word == 'xsSetGoal':
            self.take('xsSetGoal'), self.take('(')
            goal = self.goal()
            self.take(',')
            var = self.visible(self.name()) if self.peek()[0] == 'name' else None
            value = 0 if var else self.number()
            self.take(')'), self.take(';')
            return ('set', goal, var, value)
        target = self.name()
        if self.peek()[1] == '(':
            self.take('('), self.take(')'), self.take(';')
            if target not in self.funcs:
                raise ValueError(f'undefined or recursive function: {target}')
            return ('call', target)
        self.take('=')
        if self.name() != target:
            raise ValueError(f'assignment must update {target} itself')
        self.visible(target)
        op = self.take(kind='op')
        if op not in ('+', '-'):
            raise ValueError(f'unexpected {op!r} in assignment')
        delta = self.number(signed=False) * (1 if op == '+' else -1)
        self.take(';')
        return ('add', target, delta)


class Program:
    """Parsed XS subset; run() may be called any number of times."""

    def __init__(self, source: str):
        self._funcs = _Parser(source).program()

    def run(self, entry: str, goals: dict[int, int]) -> dict[int, int]:
        if type(entry) is not str or entry not in self._funcs:
            raise ValueError(f'unknown entry: {entry!r}')
        if type(goals) is not dict or any(
                type(k) is not int or k not in GOALS or type(v) is not int or not INT_MIN <= v <= INT_MAX
                for k, v in goals.items()):
            raise ValueError('goals must map ints in 1..16000 to 32-bit ints')
        state, budget = dict(goals), [MAX_STEPS]
        self._block(self._funcs[entry], {}, state, budget, 0)
        return state

    def _block(self, body, env, state, budget, depth):
        if depth >= MAX_DEPTH:
            raise ValueError('run too deep')
        for stmt in body:
            budget[0] -= 1
            if budget[0] < 0:
                raise ValueError('step limit exceeded')
            op = stmt[0]
            if op == 'add':
                value = env[stmt[1]] + stmt[2]
                if not INT_MIN <= value <= INT_MAX:
                    raise ValueError(f'overflow in {stmt[1]}')
                env[stmt[1]] = value
            elif op == 'decl':
                env[stmt[1]] = stmt[2]
            elif op == 'set':
                state[stmt[1]] = env[stmt[2]] if stmt[2] else stmt[3]
            elif op == 'if':
                if state.get(stmt[1], 0) == stmt[2]:
                    self._block(stmt[3], env, state, budget, depth + 1)
            else:
                self._block(self._funcs[stmt[1]], {}, state, budget, depth + 1)
