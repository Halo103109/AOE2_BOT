"""Handle two time-critical signals between the normal 15-second decision pulses."""
from tools.generals import acknowledge, detach, render as commander
from tools.opening_plan import Plan
from tools.per_program import AGE, ATTACK_TIME, CLOCK, DUE, OWNER, PULSE, SLOTS, Program, schedule, setg, sn
from tools.relations import (ALLY, ASK_NEXT, CALL, FOUND, HELP_POINT, HOME, MOVE, RAID, REFUSED, REMOTE,
                             SENT, SIZE, TO, TROOP, VOW, WANT, allied, book, copy_xy, expired, isg, live,
                             select_ally, test, valid)

RAPID, RETRY = 187, 188
FAST = isg(RAPID, 1)
BETWEEN = isg(PULSE, 0)
RELIEF_LOG = (('urgent', OWNER), ('utime', CLOCK), ('uto', TO), ('uunit', TROOP), ('usize', SIZE),
              ('ux', MOVE), ('uy', MOVE+1), ('udone', OWNER))


class Edition(Program):
    """Avoid an optional setting whose effect in DE is unverified."""
    def rule(self, facts, actions):
        super().rule(facts, [action for action in actions if action != sn('number-defend-groups', 1)])


class Immediate:
    """Use the same helper rules, changing only the condition that authorizes their turn."""
    def __init__(self, program):
        self.p = program

    def section(self, title):
        self.p.section(title)

    def rule(self, facts, actions):
        if DUE not in facts:
            raise ValueError('unguarded helper rule')
        self.p.rule([FAST if f == DUE else f for f in facts], actions)


def early_call(program):
    program.section('Raise the alarm once even if the attack started between decisions.')
    danger = [BETWEEN, AGE, '(town-under-attack)', expired(ASK_NEXT)]
    program.rule(danger, [f'(up-get-point 9 {HOME})'])
    for i in SLOTS:
        program.rule([*danger, *allied(i), *valid(HOME)],
                     [f'(taunt {CALL})', f'(up-send-flare {HOME})', *schedule(ASK_NEXT, 180)])


def early_help(program, captain, priority=None, *, tag='ABP6'):
    if not captain.promise or captain.honor < 5:
        return
    program.section('Act on a complete, pledged request. Never train or attack on an interrupt.')
    program.rule(['(true)'], [setg(RAPID, 0)])
    conditions = [BETWEEN, AGE, '(not (town-under-attack))', '(military-population >= 6)',
                  expired(ATTACK_TIME), expired(RETRY)]
    for i in SLOTS:
        m = book(i)
        program.rule([*conditions, *allied(i), live(m.oath), live(m.heard), live(m.point_end), *valid(m.x)],
                     [setg(RAPID, 1), *schedule(RETRY, 3), f'(up-get-point 9 {HOME})'])
    urgent = Immediate(program)
    select_ally(urgent, captain)
    program.rule([FAST], [setg(g, 0) for g in (WANT, RAID, SENT, TO, TROOP, SIZE, REFUSED, FOUND, REMOTE)]
                 + [setg(MOVE, -1), setg(MOVE+1, -1)])
    program.rule([FAST, isg(VOW, 1), test(ALLY, '>', 0)], [setg(WANT, 2), *copy_xy(MOVE, HELP_POINT)])
    detach(urgent, priority)
    acknowledge(urgent, captain)
    if captain.probe:
        program.rule([FAST, isg(SENT, 2)],
                     [f'(up-log-data 0 "{tag} {k}=%d" g: {g})' for k, g in RELIEF_LOG])


def render(captain, call=True, help_now=True, *, priority=None, sentry=False, once=False):
    base = commander(captain, Plan('BF'), emergency=True, program_factory=Edition, priority=priority,
                     sentry=sentry, once=once)
    if not call and not help_now:
        return base
    program = Program()
    if call:
        early_call(program)
    if help_now:
        early_help(program, captain, priority, tag='ABP7' if sentry else 'ABP6')
    return base+'\n'+program.text()
