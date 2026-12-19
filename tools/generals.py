"""Original, standalone two-personality PER candidates and an unpledged control."""
from dataclasses import dataclass, replace
import json
from typing import Callable

from tools.export_per import build
from tools.field import ALLIES, classify, dispatch
from tools.per_economy import economy, late_economy
from tools.per_program import (AGE, ATTACK_TIME, BEST, CLOCK, DECIDE, DUE, FOES, ISSUED, MODE, MUTUAL,
                               OTHERS, OWNER, PICK, PULSE, SLOTS, TARGET, Program, increment, roster,
                               schedule, set_target, setg, sn, start)
from tools.relations import (AID, ALLY, ASK_NEXT, BUSY, CALL, CHANGED, COVERED, FOUND,
                             HELP_POINT, HOME, MOVE, PAST_DUE, RAID, REFUSED, REMOTE, SENT,
                             SIZE, STRIDE, TIPPED, TO, TROOP, UNDER_VOW, VOW, WAIT_FOR_POINT, WANT, WOOD,
                             allied, book, compare, copy, copy_xy, expired, hostile, isg,
                             live, record, say, select_ally, select_foe, test, valid)
from training.campaign import EXP

ROOT = EXP.parent/'build/AOE2_BOT-Commanders'
LAB = EXP.parent/'build/AOE2_BOT-Commanders-Probe'


@dataclass(frozen=True)
class Tactics:
    # Open and defended targets may require different numbers in the main army.
    thresholds: tuple[int, int] = (8, 13)
    gate: tuple[str, ...] = ()
    gratitude: int = 1
    choose: Callable[[Program], None] | None = None
    record: Callable[[Program], None] | None = None
    finish: Callable[[Program], None] | None = None


@dataclass(frozen=True)
class Captain:
    name: str
    raid: int
    avoid: int
    revenge: int
    help: int
    honor: int
    attack_pct: int
    promise: str
    grudge: str
    aid: str
    broken: str
    probe: bool = False
    tactics: Tactics = Tactics()


KHAN = Captain('AB-Khan', 8, 5, 3, 2, 2, 79,
               'I pledge aid for four minutes. Send 232 and a flare when needed.',
               'You turned against my camp. I remember.',
               'I sent a band toward your signal.',
               'I broke my word. My troops took the opening.')
SALADIN = Captain('AB-Saladin', 5, 2, 7, 3, 6, 68,
                  'My word holds for four minutes. Send 232 and a flare when needed.',
                  'You cast aside our pact. I will remember it.',
                  'Your signal was heard. I have sent a detachment.',
                  'I owe you a debt. I did not send the promised guard.')
CONTROL = Captain('AB-Control', 6, 3, 0, 3, 0, 72, '', '',
                  'Detachment ordered to the signal.', '')
CAPTAINS = (KHAN, SALADIN, CONTROL)
PROBES = tuple(replace(c, name=c.name+'Log', probe=True) for c in CAPTAINS)
# Native unit IDs; pick one type per task, with a real fallback if an ID is unavailable.
DETACHMENTS = ('38', '24', '358', '93', '4', '6', '7')
READY = (*DECIDE, expired(ATTACK_TIME), '(military-population >= 6)', '(not (town-under-attack))')
ENEMY = (test(TARGET, '>', 0), '(player-in-game target-player)', '(stance-toward target-player enemy)')
LOG = (('start', OWNER), ('time', CLOCK), ('target', TARGET), ('others', OTHERS), ('enemies', FOES),
       ('allies', ALLIES), ('mode', MODE), ('best', BEST), ('choice', PICK), ('sent', ISSUED),
       ('ally', ALLY), ('vow', VOW), ('trust', TIPPED), ('covered', COVERED), ('raid', RAID),
       ('aid', AID), ('prefer', WANT), ('mission', SENT), ('to', TO), ('unit', TROOP), ('size', SIZE),
       ('x', MOVE), ('y', MOVE+1), ('declined', REFUSED), ('expired', PAST_DUE), ('switch', CHANGED),
       ('end', OWNER))
ALARM = 186
LOG6 = (*LOG[:-1], ('alarm', ALARM), ('mutual', MUTUAL), LOG[-1])
SENTRY_UNTIL, RECALLED, HANDLED = 392, 393, 394
LOG7 = (*LOG6[:-1], ('recalled', RECALLED), LOG6[-1])


def emergency_line(program, *, sentry=False, once=False):
    program.section('Two mutual foes and no other players. Use basic troops while the town is attacked.')
    program.rule([DUE], [setg(ALARM, 0)])
    program.rule([*DECIDE, '(town-under-attack)'], [setg(ALARM, 1)])
    alone = [isg(OTHERS, 2), isg(FOES, 2), isg(MUTUAL, 2), isg(ALLIES, 0)]
    program.rule([*DECIDE, isg(ALARM, 1), *alone], [setg(MODE, 2)])
    if sentry:
        program.section('Remember only a missed alert. Recheck the roster before using it once for production.')
        fresh = []
        if once:
            program.section('A warning already observed on duty stays handled until a clear scan.')
            program.rule(['(not (town-under-attack))'], [setg(HANDLED, 0)])
            program.rule([*DECIDE, isg(ALARM, 1)], [setg(HANDLED, 1)])
            fresh.append(isg(HANDLED, 0))
        program.rule([isg(PULSE, 0), AGE, '(town-under-attack)', *alone, *fresh], schedule(SENTRY_UNTIL, 15))
        program.rule([DUE], [setg(RECALLED, 0)])
        program.rule([*DECIDE, isg(ALARM, 0), *alone, live(SENTRY_UNTIL)],
                     [setg(RECALLED, 1), setg(MODE, 2)])
        program.rule([DUE], [setg(SENTRY_UNTIL, 0)])


def ask(program, captain):
    program.section('Hold a larger reserve while bound. Ask allied players for help during a siege.')
    program.rule([DUE, isg(UNDER_VOW, 0)], [sn('percent-attack-soldiers', captain.attack_pct)])
    program.rule([DUE, isg(UNDER_VOW, 1)], [sn('percent-attack-soldiers', 48 if captain.honor >= 5 else 65)])
    program.rule([*DECIDE, '(town-under-attack)', test(ALLIES, '>', 0), expired(ASK_NEXT), *valid(HOME)],
                 [f'(taunt {CALL})', f'(up-send-flare {HOME})', *schedule(ASK_NEXT, 180)])


def opportunity(program, captain):
    program.section('Freshly visible worker position only. Reject hidden or stale points.')
    program.rule([DUE], [setg(g, 0) for g in (RAID, WANT, SENT, TO, TROOP, SIZE, REFUSED, FOUND, REMOTE)]
                 + [setg(g, -1) for g in (WOOD, WOOD+1, MOVE, MOVE+1)])
    for i in SLOTS:
        program.rule([*READY, isg(TARGET, i), *hostile(i)], [sn('focus-player-number', i)])
    program.rule([*READY, *ENEMY],
                 ['(up-full-reset-search)', '(up-find-remote c: 904 c: 1)', f'(up-get-search-state {FOUND})'])
    program.rule([*READY, *ENEMY, test(REMOTE, '>', 0)],
                 ['(up-set-target-object 2 c: 0)', f'(up-get-point 12 {WOOD})'])
    program.rule([*READY, *ENEMY, test(REMOTE, '>', 0), *valid(WOOD), f'(up-point-explored {WOOD} == 15)'],
                 [setg(RAID, captain.raid*STRIDE)])
    program.rule([*READY, test(RAID, '>', 0), isg(COVERED, 1)],
                 [increment(RAID, -captain.avoid*STRIDE)])
    # The attack order carries one destination. An outstanding request can remain pending.
    program.rule([*READY, test(RAID, '>', 0)], [setg(WANT, 1), *copy_xy(MOVE, WOOD)])
    program.rule([*READY, test(ALLY, '>', 0), compare(AID, '>=', RAID)],
                 [setg(WANT, 2), *copy_xy(MOVE, HELP_POINT)])
    program.rule([*READY, isg(WAIT_FOR_POINT, 1), isg(WANT, 1), isg(ALLY, 0)], [setg(WANT, 0)])


def detach(program, priority=None):
    program.section('Reserve at least three other soldiers. Count the actual eligible local results.')
    task = [*READY, test(WANT, '>', 0)]
    program.rule(task, [setg(FOUND, 0)])

    def search(unit, extra=()):
        for band, cap in (('< 9', 3), ('>= 9', 6)):
            facts = [*task, *extra, test(FOUND, '<', 3), f'(military-population {band})',
                     f'(unit-type-count {unit} >= 3)']
            program.rule(facts, ['(up-full-reset-search)', f'(up-find-local c: {unit} c: {cap})',
                                 f'(up-get-search-state {FOUND})', setg(TROOP, int(unit))])

    for unit in DETACHMENTS:
        if unit == '24' and priority:
            search('358', priority(program, task))
        search(unit)
    for i in SLOTS:
        for option, who, conditions in ((1, TARGET, hostile(i)), (2, ALLY, allied(i))):
            facts = [*READY, isg(WANT, option), isg(who, i), *conditions, *valid(MOVE),
                     isg(SENT, 0), test(FOUND, '>=', 3)]
            program.rule(facts, [f'(up-target-point {MOVE} 2 -1 0)', setg(SENT, option),
                                 copy(SIZE, FOUND), setg(TO, i), *schedule(ATTACK_TIME, 90)])
    program.rule([DUE, isg(SENT, 0)], [setg(TROOP, 0), setg(MOVE, -1), setg(MOVE+1, -1)])
    program.rule([DUE, test(WANT, '>', 0)], ['(up-full-reset-search)'])


def acknowledge(program, captain):
    program.section('Never promise an arrival. Send feedback only after an order.')
    for i in SLOTS:
        m = book(i)
        sent = [DUE, isg(SENT, 2), isg(TO, i)]
        denied = [DUE, isg(SENT, 1), isg(ALLY, i)]
        done = [setg(m.heard, 0), setg(m.point_end, 0), setg(m.oath, 0), *schedule(m.denied_until, 45)]
        program.rule([*sent, live(m.oath)], [increment(m.honored)])
        program.rule(sent, [*done, say(i, captain.aid)])
        if captain.broken:
            program.rule([*denied, isg(VOW, 1)], [increment(m.broken), say(i, captain.broken)])
        program.rule([*denied, isg(VOW, 0)], [say(i, 'I am striking their rear. No guard sent.')])
        program.rule(denied, [setg(REFUSED, i), *done])


def advance(program, tactics):
    program.section('No direct mission. Let the engine assemble a regular attack.')
    for cover, troops in enumerate(tactics.thresholds):
        program.rule([*READY, *ENEMY, isg(WANT, 0), isg(SENT, 0), isg(BUSY, 0),
                      *tactics.gate, isg(COVERED, cover), f'(military-population >= {troops})'],
                     ['(attack-now)', setg(SENT, 3), copy(TO, TARGET), *schedule(ATTACK_TIME, 75)])


def render(captain, plan=None, *, emergency=False, program_factory=Program, priority=None, sentry=False,
           once=False):
    if once and not sentry:
        raise ValueError('receipt requires the short alarm branch')
    if sentry and not emergency:
        raise ValueError('sentry needs the emergency production branch')
    program = program_factory()
    program.section(captain.name+' / experimental land maps')
    start(program)
    roster(program)
    classify(program)
    if emergency:
        emergency_line(program, sentry=sentry, once=once)
    record(program, captain)
    select_foe(program, captain)
    set_target(program)
    select_ally(program, captain)
    economy(program, plan)
    dispatch(program)
    late_economy(program)
    ask(program, captain)
    opportunity(program, captain)
    if captain.tactics.choose:
        captain.tactics.choose(program)
    detach(program, priority)
    if captain.tactics.record:
        captain.tactics.record(program)
    acknowledge(program, captain)
    advance(program, captain.tactics)
    if captain.tactics.finish:
        captain.tactics.finish(program)
    if captain.probe:
        prefix, fields = ('ABP6', LOG6) if emergency else ('ABP5', LOG)
        if sentry:
            prefix, fields = 'ABP7', LOG7
        program.rule(DECIDE, [f'(up-log-data 0 "{prefix} {label}=%d" g: {g})' for label, g in fields])
    return program.text()


def assemble():
    return dict(play=build(ROOT, CAPTAINS, render), probes=build(LAB, PROBES, render))


if __name__ == '__main__':
    print(json.dumps(assemble(), indent=2))
