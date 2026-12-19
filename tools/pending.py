"""Compile an optional two-step stopping table for a single guarded woodline raid."""
from dataclasses import dataclass, replace
import json

from tools.field import ALLIES
from tools.generals import ENEMY, READY, SALADIN, Tactics
from tools.marshal import GUARD, HOLD, close, pause
from tools.per_program import DUE, TARGET, schedule, setg
from tools.relations import BUSY, COVERED, SENT, WANT, compare, copy, isg, live, test
from tools.roster import PLAY
from training.pending_fit import ARMS, HORIZON, NATIVE, POLICY, PULSE, RISK, STATES, digest, reduce_rows

WATCH, UNTIL, LINE, DEFER = range(388, 392)


def learned(path=POLICY):
    source = json.loads(path.read_text())
    entries = json.loads(path.with_name('traces.json').read_text())
    cfg = source['config']
    if (digest(entries) != source['checkpoint'] or source['complete'] != 10 or len(entries) != 10
            or cfg['native'] != list(NATIVE) or cfg['arms'] != list(ARMS)
            or (cfg['interval'], cfg['horizon'], cfg['risk']) != (PULSE, HORIZON, RISK)):
        raise ValueError('invalid queue table')
    enabled = []
    for t in (0, 1):
        group = [s for s in entries if s['turn'] == t]
        if [g['seed'] for g in group] != cfg['seeds']:
            raise ValueError('missing training stream')
        for name, unit in zip(ARMS, NATIVE):
            v = reduce_rows([s['results'][name] for s in group])
            if v != source['policy'][str(t)][name] or len(v['wait']) != STATES:
                raise ValueError('unverified policy cell')
            for code, wait in enumerate(v['wait']):
                if wait:
                    enabled.append((t, unit, code))
    return tuple(enabled)


def blind(program):
    pause(program, guarded=False)


def finish(program):
    close(program)
    program.rule([DUE, test(SENT, '>', 0)], [setg(WATCH, 0), setg(UNTIL, 0)])


@dataclass(frozen=True)
class Stopping:
    rules: tuple

    def __call__(self, program):
        blind(program)
        program.section('One possible reinforcement. Recheck sight and the queue after each pulse.')
        program.rule([DUE], [setg(LINE, 0), setg(DEFER, 0)])
        for reset in (compare(TARGET, '!=', WATCH), test(ALLIES, '>', 0)):
            program.rule([DUE, test(WATCH, '>', 0), reset], [setg(WATCH, 0), setg(UNTIL, 0)])
        valid = [*READY, *ENEMY, isg(ALLIES, 0), isg(BUSY, 0), isg(COVERED, 1), isg(WANT, 1),
                 '(military-population >= 8)', '(military-population < 12)']
        for unit in NATIVE:
            others = [f'(unit-type-count {v} < 3)' for v in NATIVE if v != unit]
            program.rule([*valid, *others, f'(unit-type-count {unit} >= 3)'], [setg(LINE, unit)])
        for turn, unit, code in self.rules:
            amount = 3+code//4
            army = '>= 9' if code % 4 >= 2 else '== 8'
            guards = '>= 4' if code % 2 else '== 3'
            when = [isg(WATCH, 0)] if not turn else [compare(WATCH, '==', TARGET), live(UNTIL)]
            program.rule([DUE, isg(LINE, unit), *when, f'(unit-type-count {unit} == {amount})',
                          f'(unit-type-count-total {unit} >= {amount+1})', f'(military-population {army})',
                          f'(players-unit-type-count target-player 93 {guards})'], [setg(DEFER, 1)])
        program.rule([DUE, isg(DEFER, 1), isg(WATCH, 0)], [copy(WATCH, TARGET), *schedule(UNTIL, 2*PULSE)])
        program.rule([DUE, isg(DEFER, 1)], [setg(WANT, 0), setg(HOLD, 1)])


def leader(mode):
    if mode == 'original':
        return SALADIN
    if mode == 'fixed':
        return GUARD
    if mode == 'blind':
        choice = Tactics(gate=(isg(HOLD, 0),), choose=blind, finish=close)
    elif mode in ('queue', 'learned'):
        rules = learned() if mode == 'learned' else tuple(
            (turn, unit, code) for turn in (0, 1) for unit in NATIVE for code in range(STATES))
        choice = Tactics(gate=(isg(HOLD, 0),), choose=Stopping(rules), finish=finish)
    else:
        raise ValueError('unrecognized order policy')
    return replace(SALADIN, tactics=choice)


def roster(mode):
    commander = leader(mode)
    plain = tuple(commander if c == SALADIN else c for c in PLAY)
    probes = tuple(replace(c, name=c.name+'Log', probe=True) for c in plain)
    return plain, probes
