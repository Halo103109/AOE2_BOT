"""Original PER rules for the native AoE II AI. This module never reads game files."""
from dataclasses import dataclass

from training.campaign import EXP, NAMES, WAIT
from training.production import TESTS, from_file, quantize, warm_start

# These are *slot numbers*, not colours. The engine's address space has eight
# entries. The current set of participants and diplomacy are read each pulse.
SLOTS = range(1, 9)
CLOCK, PULSE, NEXT, OWNER, OTHERS, FOES, MUTUAL, TARGET, MODE = range(101, 110)
PICK, BEST, ISSUED = range(110, 113)
SCORES = tuple(range(113, 118))
HOUSE_COUNT, FARM_TIME, ATTACK_TIME, SKIPS = range(121, 125)
UNITS = dict(knight='38', pikeman='358', crossbowman='24', elite_skirmisher='6')
TECHS = dict(pikeman='ri-pikeman', crossbowman='ri-crossbow', elite_skirmisher='ri-elite-skirmisher')
AGE = '(current-age >= castle-age)'
DUE = f'(goal {PULSE} 1)'
DECIDE = (DUE, AGE)
STRATEGIES = {'general': EXP/'campaign-v3/policy.json', 'crowd': EXP/'crowd-v1/policy.json'}


@dataclass(frozen=True)
class Variant:
    name: str
    prior: bool = False
    probe: bool = False
    guard: bool = False


VARIANTS = (Variant('AB-General'), Variant('AB-Counter', prior=True), Variant('AB-Probe', probe=True))


class Program:
    def __init__(self):
        self.lines = ['; AOE2_BOT offline candidate. No external scripts or runtime services.']

    def section(self, label):
        self.lines.extend(('', '; ' + label))

    def rule(self, facts, actions):
        clauses = list(facts)+['=>']+list(actions)
        if len(clauses) > 33 or not facts or not actions:
            raise ValueError('invalid rule length')
        self.lines.extend(['(defrule'] + ['    ' + p for p in clauses] + [')'])

    def text(self):
        body = '\n'.join(self.lines)+'\n'
        if not body.isascii() or max(map(len, self.lines)) > 255:
            raise ValueError('output must use short ASCII lines')
        return body


def setg(k, value):
    return f'(set-goal {k} {value})'


def increment(k, n=1):
    return f'(up-modify-goal {k} c:{"+" if n >= 0 else "-"} {abs(n)})'


def schedule(k, seconds):
    return [f'(up-modify-goal {k} g:= {CLOCK})', increment(k, seconds)]


def sn(name, value):
    return f'(set-strategic-number sn-{name} {value})'


def start(program):
    program.section('Clock and turn gate. Fact 0 = game-time, in game seconds.')
    program.rule(['(true)'], [f'(up-get-fact 0 0 {CLOCK})', setg(PULSE, 0)])
    program.rule([f'(up-compare-goal {CLOCK} g:>= {NEXT})'],
                 [setg(PULSE, 1)] + schedule(NEXT, 15) +
                 [setg(x, 0) for x in (OTHERS, FOES, MUTUAL, TARGET, MODE, ISSUED)])
    for seat in SLOTS:
        program.rule([f'(player-number {seat})'], [setg(OWNER, seat), '(disable-self)'])


def roster(program):
    program.section('Count only active slots. Wrap around if there is no later enemy.')
    for seat in reversed(SLOTS):
        other = [DUE, f'(player-in-game {seat})', f'(not (player-number {seat}))']
        enemy = other + [f'(stance-toward {seat} enemy)']
        program.rule(other, [increment(OTHERS)])
        program.rule(enemy, [increment(FOES), setg(TARGET, seat)])
        program.rule(enemy+[f'(players-stance {seat} enemy)'], [increment(MUTUAL)])
    for seat in reversed(SLOTS):
        program.rule([DUE, f'(up-compare-goal {OWNER} c:< {seat})', f'(player-in-game {seat})',
                      f'(stance-toward {seat} enemy)'], [setg(TARGET, seat)])
    program.rule([DUE, f'(up-compare-goal {MUTUAL} c:>= 4)',
                  f'(up-compare-goal {OTHERS} g:== {MUTUAL})'], [setg(MODE, 1)])


def set_target(program):
    for seat in (0, *SLOTS):
        program.rule([DUE, f'(goal {TARGET} {seat})'], [sn('target-player-number', seat)])


def predicate(name, threshold):
    if name in ('food', 'wood', 'gold'):
        return [f'({name}-amount >= {threshold})']
    kind, unit = name.split('_', 1)
    if kind == 'own':
        return [f'(unit-type-count {UNITS[unit]} >= {threshold})']
    if kind == 'seen':
        return [f'(up-compare-goal {TARGET} c:> 0)',
                f'(players-unit-type-count target-player {UNITS[unit]} >= {threshold})']
    if kind == 'ready' and threshold == 1:
        return [f'(research-completed {TECHS[unit]})']
    raise ValueError('unsupported production input')


def compile_weights(program, mode, weights):
    gates = list(DECIDE)
    if mode is not None:
        gates.append(f'(goal {MODE} {mode})')
    w = quantize(weights)
    program.rule(gates, [setg(k, v) for k, v in zip(SCORES, w[0])] +
                 [setg(BEST, -(2**30)), setg(PICK, WAIT)])
    for feature, row in zip(TESTS, w[1:]):
        operations = [increment(k, v) for k, v in zip(SCORES, row) if v]
        if operations:
            program.rule(gates+predicate(*feature), operations)


def options():
    """Each condition is checked again before issuing a command."""
    for i, name in enumerate(NAMES):
        unit = UNITS[name]
        ready = []
        if name in TECHS:
            tech = TECHS[name]
            ready = [f'(research-completed {tech})']
            yield i, [f'(not {ready[0]})', f'(can-research {tech})'], f'(research {tech})', 10+i
        yield i, ready+[f'(can-train {unit})'], f'(train {unit})', 1+i
    yield WAIT, [], None, 0


def production(program, variant):
    program.section('Production scores. A positive switch requires a fully hostile FFA.')
    if variant.prior:
        compile_weights(program, None, warm_start())
    else:
        for index, name in enumerate(('general', 'crowd')):
            compile_weights(program, index, from_file(STRATEGIES[name]))
    program.section('Stable argmax over feasible orders. Wait is always legal.')
    for i, labels, _, _ in options():
        if variant.guard and i == WAIT:
            program.section('Break a third consecutive avoidable wait if military population is below four.')
            for reset in ('(military-population >= 4)', f'(goal {BEST} {-2**30})',
                          f'(up-compare-goal {SCORES[WAIT]} g:<= {BEST})'):
                program.rule([*DECIDE, reset], [setg(SKIPS, 0)])
            program.rule([*DECIDE, '(military-population < 4)',
                          f'(up-compare-goal {BEST} c:> {-2**30})',
                          f'(up-compare-goal {SCORES[WAIT]} g:> {BEST})'], [increment(SKIPS)])
            labels = [f'(up-compare-goal {SKIPS} c:< 3)']
        program.rule([*DECIDE, *labels, f'(up-compare-goal {SCORES[i]} g:> {BEST})'],
                     [f'(up-modify-goal {BEST} g:= {SCORES[i]})', setg(PICK, i)])
    if variant.guard:
        program.rule([*DECIDE, f'(up-compare-goal {SKIPS} c:>= 3)'], [setg(SKIPS, 0)])
    for i, labels, command, code in options():
        if command:
            program.rule([*DECIDE, f'(goal {PICK} {i})', f'(goal {ISSUED} 0)', *labels],
                         [command, setg(ISSUED, code)])
    if variant.probe:
        program.section('Log order requests only. Engine acceptance requires separate observation.')
        fields = [('start', OWNER), ('time', CLOCK), ('target', TARGET), ('others', OTHERS),
                  ('enemies', FOES), ('mode', MODE)] + [('s'+str(i), k) for i, k in enumerate(SCORES)]
        fields += [('choice', PICK), ('sent', ISSUED), ('end', OWNER)]
        program.rule(DECIDE, [f'(up-log-data 0 "ABP3 {label}=%d" g: {k})' for label, k in fields])
