"""Shared PER fragments for matched treatment arms on top of AB-NetI.

The signature is written every scan; a missing or invalid arm cannot take over
a queue row. Only the full treatment keeps the original row ranking authority.
"""
from tools import learned_priority as q, net_range as opt, net_per as p, net_house_wire as wire
from tools.net_fire_per import jump

ARMS = ('off', 'rule', 'net', 'full')
(ARM, BOOT, LAST, ALLOW, HEADROOM, LEFT, QUEUED, HOUSES, TOTAL, WOOD, CAN, ATTEMPTS,
 FAILURES, DENIED, RETRIES, USED, ADMITTED, ALERT, RECHECK) = range(12700, 12719)
STAMP = 74021603
TRACE = (p.SELF, p.NOW, ARM, HEADROOM, LEFT, QUEUED, HOUSES, TOTAL, WOOD, CAN,
         ATTEMPTS, FAILURES, DENIED, RETRIES)
CLOCK, OPTION, END = 8718, 8978, 9219
CAN_BUILD = '(up-can-build _true_ c: house)'
NATIVE = '(up-jump-direct c: _fcn_buildIf)'
SHORT, NORMAL, ALERT_PERIOD = 8, 35, 120


def number(name):
    if name not in ARMS:
        raise ValueError('unrecognized ablation arm')
    return ARMS.index(name)


def logger():
    return p.logger(head=wire.HEAD, foot=wire.TAIL, trace=TRACE, name='abHouseRecord')


def room():
    return ['(up-get-fact ' + fact + ' ' + str(goal) + ')' for fact, goal in
            [('housing-headroom 0', HEADROOM), ('population-cap 0', LEFT),
             ('population 0', USED), ('resource-amount amount-total-queued-count', QUEUED)]
            ] + [f'(up-modify-goal {LEFT} g:- {USED})']


def sample(arm):
    back = jump(CLOCK + 1)
    return ''.join([
        p.rule([p.TRUE], p.put(ARM, number(arm))),
        p.rule([p.eq(BOOT, STAMP, '!=')], p.put(BOOT, STAMP), p.put(LAST, -1),
               *[p.put(goal, 0) for goal in (ATTEMPTS, FAILURES, DENIED, RETRIES, ALERT, RECHECK)]),
        p.rule([p.eq(p.HEALTH, 1, '!=')], back),
        p.rule([p.same(LAST, p.NOW, '>=')], back),
        p.rule([p.TRUE], q.copy(LAST, p.NOW), *room(),
               f'(up-get-fact building-type-count house {HOUSES})',
               f'(up-get-fact building-type-count-total house {TOTAL})',
               f'(up-get-fact resource-amount amount-wood {WOOD})', p.put(CAN, 0)),
        p.rule([CAN_BUILD], p.put(CAN, 1)),
        p.rule([p.TRUE], '(xs-script-call "abHouseRecord")', back)])


def choose():
    """Preserve both scores even if they cannot affect action or row selection."""
    favor = p.same(p.SCORES[3], p.SCORES[2], '>')
    feudal = p.eq(p.INPUTS[-1], 0)
    return ''.join([
        p.rule([p.TRUE], p.put(ALLOW, 0)),
        p.rule([p.eq(ARM, 3, '!=')], q.copy(p.WIN, p.FIRST), q.copy(p.WANT, p.OLD)),
        p.rule([p.eq(ARM, 1), feudal], p.put(ALLOW, 1)),
        p.rule([p.eq(ARM, 2), feudal, favor], p.put(ALLOW, 1)),
        p.rule([p.eq(ARM, 3), favor], p.put(ALLOW, 1)),
        p.rule([p.TRUE], jump(OPTION+1))])


def attempt():
    """Run after the native call arguments and return address have been set."""
    return ''.join([
        p.rule([p.TRUE], p.inc(ATTEMPTS), p.put(ADMITTED, 0)),
        p.rule([CAN_BUILD], p.put(ADMITTED, 1)),
        p.rule([p.TRUE], NATIVE)])


def fail():
    """Only a double failure reaches this code. Keep both native placement tries."""
    back = jump(5981)
    return ''.join([
        p.rule([p.TRUE], p.inc(FAILURES), *room()),
        p.rule([p.eq(ADMITTED, 0)], p.inc(DENIED)),
        p.rule([p.same(p.NOW, ALERT, '>=')], q.copy(ALERT, p.NOW),
               f'(up-modify-goal {ALERT} c:+ {ALERT_PERIOD})',
               '(chat-to-all "Housing: build request deferred")'),
        p.rule([p.eq(ADMITTED, 0), p.eq(LEFT, 0, '>'), p.same(HEADROOM, QUEUED, '<='),
                p.same(p.NOW, RECHECK, '>=')], p.inc(RETRIES), q.copy(RECHECK, p.NOW),
               f'(up-modify-goal {RECHECK} c:+ {NORMAL})',
               f'(up-set-timer c: 21 c: {SHORT})', back),
        p.rule([p.TRUE], f'(up-set-timer c: 21 c: {NORMAL})', back)])


def guarded_option():
    """Offline test fixture uses the same fragments as the byte patch."""
    parts = opt.option()
    check = p.same(p.SCORES[3], p.SCORES[2], '>')
    if parts[-1].count(check) != 1:
        raise ValueError('unknown score gate')
    parts[-1] = parts[-1].replace(check, p.eq(ALLOW, 1))
    return parts
