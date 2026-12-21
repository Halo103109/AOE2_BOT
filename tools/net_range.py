"""AB-NetC: a bounded, same-range option for an existing archer request.

The shared collector observes current intelligence before every decision. The
new option can redirect the argument to an existing DUC call. It cannot create
a new call or alter the native demand list. A failed guard keeps the old unit.
"""
from tools import net_per as p, learned_priority as q

ACTION, RESUME, DOUBLE, DUE, PREVIOUS, EXPECTED = range(12071, 12077)
TOP_ARCH, BOTH, FUNDS, CONTACT, OPTIONS, REDIRECTED = range(12077, 12083)
ARG, UNIT, ROW = 15855, 84, 40
NATIVE = '(up-jump-direct c: _fcn_DUC_train)'
COOLDOWN = 45

TOP = [p.eq(q.TYPE + q.TOP, 4), p.eq(q.WEIGHTED + q.TOP, 0, '>=')]
RESOURCES = ['(food-amount >= 75)', '(wood-amount >= 35)']


def init():
    return [p.put(g, 0) for g in (ACTION, RESUME, PREVIOUS, TOP_ARCH, BOTH,
                                  FUNDS, CONTACT, OPTIONS, REDIRECTED)]


def pace():
    """Catch transient production openings between normal five-second samples."""
    return [p.rule([p.TRUE], p.put(ACTION, 0), p.put(DUE, 0)),
            p.rule([p.same(p.NOW, p.NEXT, '>=')], p.put(DUE, 1)),
            p.rule([p.eq(DUE, 0), p.same(p.NOW, PREVIOUS, '>'),
                    p.same(p.NOW, RESUME, '>='), *TOP, *RESOURCES,
                    *q.can_order(4), *q.can_order(7)], p.put(DUE, 1)),
            p.rule([p.eq(DUE, 0)], p.BACK),
            p.rule([p.TRUE], q.copy(PREVIOUS, p.NOW))]


def option():
    """Permit one alternative when the best row is the top native archer."""
    archer, skirm = p.INPUTS[2:4]
    return [
        p.rule([p.TRUE], q.copy(DOUBLE, skirm), f'(up-modify-goal {DOUBLE} c:* 2)'),
        p.rule(TOP, p.inc(TOP_ARCH)),
        p.rule([*TOP, p.eq(p.READY[2], 1), p.eq(p.READY[3], 1)], p.inc(BOTH)),
        p.rule([*TOP, p.eq(p.READY[2], 1), p.eq(p.READY[3], 1), *RESOURCES], p.inc(FUNDS)),
        p.rule([p.eq(p.INPUTS[7], 2, '>='), p.eq(archer, 4, '>='),
                p.same(DOUBLE, archer, '<')], p.inc(CONTACT)),
        p.rule([p.eq(p.FIRST, q.TOP), p.eq(p.WIN, q.TOP), p.eq(p.OLD, 4),
                p.eq(p.READY[3], 1), *RESOURCES, p.eq(p.INPUTS[7], 2, '>='),
                p.eq(archer, 4, '>='), p.same(DOUBLE, archer, '<'),
                p.same(p.NOW, RESUME, '>=')], p.put(ACTION, 1), p.inc(OPTIONS), p.put(p.CHECKED, 1)),
        # A tie keeps the archer. Existing alternatives still use regular sorting.
        p.rule([p.eq(ACTION, 1), p.same(p.SCORES[3], p.SCORES[2], '>')],
               p.put(ACTION, 2), p.put(p.WANT, 7), p.put(p.CHANGED, 1), p.inc(p.CHANGES))]


def before_duc():
    """The argument is volatile. Keep the caller's row index and unit intact."""
    return (p.rule([p.eq(p.ARMED, 1), p.eq(ACTION, 2), p.eq(ROW, q.TOP),
                    p.eq(UNIT, 4), p.eq(ARG, 4), p.eq(p.WANT, 7)],
                   p.put(ARG, 7), p.put(ACTION, 3), p.inc(REDIRECTED),
                   q.copy(RESUME, p.NOW), f'(up-modify-goal {RESUME} c:+ {COOLDOWN})')
            + p.rule([p.TRUE], NATIVE))


def match():
    """Only an actually redirected argument can receive credit for this option."""
    return [p.rule([p.eq(ACTION, 2)], p.put(p.ARMED, 0), p.AFTER),
            p.rule([p.TRUE], q.copy(EXPECTED, p.WANT)),
            p.rule([p.eq(ACTION, 3)], q.copy(EXPECTED, p.OLD)),
            p.rule([p.same(UNIT, EXPECTED, '!=')], p.put(p.ARMED, 0), p.AFTER)]
