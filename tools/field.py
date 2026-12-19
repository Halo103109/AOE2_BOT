"""Route the validated seven-unit policy only to appropriate battle layouts."""
import json

from tools.export_per import build
from tools.per_economy import economy, late_economy, launch
from tools.per_program import (BEST, CLOCK, DECIDE, DUE, FOES, ISSUED, MODE, MUTUAL,
                               OTHERS, OWNER, PICK, SLOTS, TARGET, TECHS, Program,
                               Variant, increment, options, predicate, production, roster,
                               set_target, setg, start)
from training.lines import CUTS, EXP, FOLDER, IDLE, NAMES, load_actor

ROOT = EXP.parent/'build/AOE2_BOT-Field'
CANDIDATES = (Variant('AB-Field'), Variant('AB-FieldProbe', probe=True))
ALLIES = 130
LINE_SCORES = tuple(range(131, 139))
BASE = {'spearman': '93', 'archer': '4', 'skirmisher': '7'}
ROUTE = (*DECIDE, f'(goal {MODE} 2)')


class Gate:
    def __init__(self, program, fact):
        self.program = program
        self.fact = fact

    def section(self, label):
        self.program.section(label)

    def rule(self, facts, orders):
        self.program.rule([self.fact, *facts], orders)


def classify(program):
    program.section('Mutual allies and enemies. Route 2 is reserved for duel and two teams of two.')
    program.rule([DUE], [setg(ALLIES, 0)])
    for slot in SLOTS:
        program.rule([DUE, f'(player-in-game {slot})', f'(not (player-number {slot}))',
                      f'(stance-toward {slot} ally)', f'(players-stance {slot} ally)'],
                     [increment(ALLIES)])
    for others, allies, foes in ((1, 0, 1), (3, 1, 2)):
        program.rule([DUE, f'(goal {OTHERS} {others})', f'(goal {ALLIES} {allies})',
                      f'(goal {MUTUAL} {foes})'], [setg(MODE, 2)])


def choices():
    for i, tests, order, code in options():
        if order:
            yield i, tests, order, code
    for i, (item, superior) in enumerate(zip(NAMES[4:], NAMES[1:4]), 4):
        unit = BASE[item]
        yield i, [f'(not (research-completed {TECHS[superior]}))', f'(can-train {unit})'], f'(train {unit})', 1+i
    yield IDLE, [], None, 0


def tests_for(key, amount):
    kind, _, label = key.partition('_')
    if kind == 'complete':
        return [[f'(building-type-count {label} >= 1)']]
    if kind == 'foundation':
        return [[f'(building-type-count {label} < 1)', f'(building-type-count-total {label} >= 1)']]
    if kind == 'available':
        return [test for i, test, _, _ in choices() if i == NAMES.index(label)]
    if kind == 'own' and label in BASE:
        return [[f'(unit-type-count {BASE[label]} >= {amount})']]
    if kind == 'seen' and label in BASE:
        return [[f'(up-compare-goal {TARGET} c:> 0)',
                 f'(players-unit-type-count target-player {BASE[label]} >= {amount})']]
    return [predicate(key, amount)]


def lines(program):
    w = load_actor(FOLDER/'policy.json')
    program.section('Seven-unit scores. Feasibility flags are part of the actor input.')
    program.rule(ROUTE, [setg(k, v) for k, v in zip(LINE_SCORES, w[0])] +
                 [setg(BEST, -(2**30)), setg(PICK, IDLE)])
    for (key, amount), row in zip(CUTS, w[1:]):
        ops = [increment(k, v) for k, v in zip(LINE_SCORES, row) if v]
        if ops:
            for facts in tests_for(key, amount):
                program.rule([*ROUTE, *facts], ops)
    for i, labels, _, _ in choices():
        program.rule([*ROUTE, *labels, f'(up-compare-goal {LINE_SCORES[i]} g:> {BEST})'],
                     [f'(up-modify-goal {BEST} g:= {LINE_SCORES[i]})', setg(PICK, i)])
    for i, labels, order, code in choices():
        if order:
            program.rule([*ROUTE, f'(goal {PICK} {i})', f'(goal {ISSUED} 0)', *labels],
                         [order, setg(ISSUED, code)])


def dispatch(program, probe=False):
    production(Gate(program, f'(up-compare-goal {MODE} c:!= 2)'), Variant('reference'))
    lines(program)
    if probe:
        fields = [('start', OWNER), ('time', CLOCK), ('target', TARGET), ('others', OTHERS),
                  ('enemies', FOES), ('allies', ALLIES), ('mode', MODE), ('best', BEST),
                  ('choice', PICK), ('sent', ISSUED), ('end', OWNER)]
        program.rule(DECIDE, [f'(up-log-data 0 "ABP4 {label}=%d" g: {k})' for label, k in fields])


def render(item):
    script = Program()
    start(script)
    roster(script)
    classify(script)
    set_target(script)
    economy(script)
    dispatch(script, item.probe)
    late_economy(script)
    launch(script)
    return script.text()


if __name__ == '__main__':
    print(json.dumps(build(ROOT, CANDIDATES, render), indent=2))
