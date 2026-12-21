"""Offline execution of the two XS calls inside the actual PER rule sequence.

Only the pinned, reversible addition to AB-Core is interpreted. The base trace
uses the same native queue offsets and return checks as the 0.6.1 control.
"""
from functools import lru_cache

from tools import learned_link as legacy, learned_trace as tr, learned_vm as vm
from tools import xs_eval, xs_link

# A private key in the offline VM. This is never a Goal in the game.
CALLBACK = 11006
NAMES = {1: 'abPpoReset', 2: 'abPpoScore'}


@lru_cache(maxsize=16)
def _sections(code):
    """Each recognized call is the last action of one rule. Keep its guard."""
    sections = []
    pending = []
    for rule in code.splitlines():
        pending.append(rule)
        if f'(set-goal {CALLBACK} ' in rule:
            tr.need(any(rule.endswith(f'(set-goal {CALLBACK} {n}))') for n in NAMES),
                    'XS call must end a rule')
            sections.append('\n'.join(pending))
            pending = []
    if pending:
        sections.append('\n'.join(pending))
    return tuple(sections)


def _callbacks(extra):
    """Leave ordinary quoted strings forbidden by the integer VM."""
    tr.need(str(CALLBACK) not in extra, 'reserved offline callback key')
    for n, name in NAMES.items():
        call = f'(xs-script-call "{name}")'
        tr.need(extra.count(call) == 1, 'missing or duplicate call')
        extra = extra.replace(call, f'(set-goal {CALLBACK} {n})')
    return extra


def execute(code, state, facts, invoke):
    tr.need(CALLBACK not in state, 'stale callback')
    for section in _sections(code):
        state = vm.run(section, state, facts)
        key = state.pop(CALLBACK, None)
        if key is not None:
            state = invoke(NAMES[key], state)
    return state


class Trace(tr.Trace):
    def __init__(self, raw, xs):
        self.program = xs_eval.Program(xs.decode('ascii'))
        super().__init__(raw)

    @staticmethod
    def _source(raw):
        base = xs_link.unlink(raw)
        extra = raw.split(legacy.BEGIN)[1].split(legacy.FINISH)[0].decode('ascii')
        return base, _callbacks(extra)

    def _execute(self, code, state, facts):
        return execute(code, state, facts, self.program.run)


def fragment(text):
    """Translate just the self-contained PER fragment for source-only tests."""
    forms = vm._parse(vm._tokens(_callbacks(text)))
    return '\n'.join(tr.translate(form) for form in forms)
