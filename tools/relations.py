"""One private, time-bounded dossier for every native player slot."""
from dataclasses import dataclass

from tools.per_program import AGE, CLOCK, DUE, OWNER, SLOTS, TARGET, increment, schedule, setg, sn

# Scalar temporaries, then disjoint point pairs and search results.
LAST_TARGET, KEEP_UNTIL, BEST_FOE, POWER, COVERED, ALLY, AID, DISTANCE = range(141, 149)
RAID, WANT, SENT, TO, VOW, REFUSED, UNDER_VOW, BUSY, ASK_NEXT = range(149, 158)
THREAT, ATTACKER, SOURCE, VICTIM = range(158, 162)
HOME, HELP_POINT, WOOD, FLARE, MOVE = 162, 164, 166, 168, 170
FOUND, LAST_FOUND, REMOTE, RECENT = range(172, 176)
TROOP, SIZE, TIPPED, PAST_DUE, CHANGED = range(176, 181)
TREATY, CALL, CANCEL = 231, 232, 233
STRIDE = 16
WAIT_FOR_POINT = 181


@dataclass(frozen=True)
class Dossier:
    """Seventeen fields, including two for the last signal point."""
    ally: int
    trust: int
    trust_end: int
    oath: int
    feud: int
    danger: int
    heard: int
    point_end: int
    x: int
    y: int
    workers: int
    guards: int
    honored: int
    broken: int
    expired: int
    asked: int
    denied_until: int


def book(seat):
    if seat not in SLOTS:
        raise ValueError('not a player slot')
    start = 200+(seat-1)*20
    return Dossier(*range(start, start+17))


def test(g, op, value):
    return f'(up-compare-goal {g} c:{op} {value})'


def compare(g, op, other):
    return f'(up-compare-goal {g} g:{op} {other})'


def live(g):
    return compare(g, '>', CLOCK)


def expired(g):
    return compare(g, '<=', CLOCK)


def isg(k, v):
    return f'(goal {k} {v})'


def copy(dst, src):
    return f'(up-modify-goal {dst} g:= {src})'


def copy_xy(dst, src):
    return [copy(dst, src), copy(dst+1, src+1)]


def valid(point):
    return [test(point, '>=', 0), test(point+1, '>=', 0)]


def participant(i):
    return [f'(player-in-game {i})', f'(not (player-number {i}))']


def allied(i):
    return [*participant(i), f'(stance-toward {i} ally)', f'(players-stance {i} ally)']


def hostile(i):
    return [*participant(i), f'(stance-toward {i} enemy)']


def say(i, text):
    return f'(chat-to-player {i} "{text}")'


def unbind(m):
    return [setg(g, 0) for g in (m.ally, m.oath, m.heard, m.point_end, m.asked)]


def record(program, captain):
    """Capture short-lived inputs on every scan. Ranking happens at most once per pulse."""
    program.section('Private diplomatic history. Expiry is exclusive, in game seconds.')
    program.rule([DUE], [f'(up-get-threat-data {THREAT} {ATTACKER} {SOURCE} {VICTIM})',
                         f'(up-get-point 9 {HOME})', setg(UNDER_VOW, 0), setg(BUSY, 0),
                         setg(PAST_DUE, 0), setg(WAIT_FOR_POINT, 0)])
    for i in SLOTS:
        m = book(i)
        program.section(f'Player {i}. A change in the other player stance can be a betrayal.')
        # A neutral interval or elimination simply ends the agreement.
        program.rule([*participant(i), isg(m.ally, 1), f'(players-stance {i} enemy)'],
                     [*schedule(m.feud, 300), setg(m.trust, 0), setg(m.trust_end, 0),
                      *unbind(m), *([say(i, captain.grudge)] if captain.grudge else [])])
        for fact in (f'(player-in-game {i})', f'(stance-toward {i} ally)', f'(players-stance {i} ally)'):
            program.rule([isg(m.ally, 1), f'(not {fact})'], unbind(m))
        program.rule(allied(i), [setg(m.ally, 1)])
        program.rule([expired(m.trust_end), test(m.trust, '>', 0)], [setg(m.trust, 0)])
        program.rule([DUE, *hostile(i), isg(ATTACKER, i), test(THREAT, '>=', 0),
                      test(THREAT, '<=', 15000)], schedule(m.danger, 90))
        for unit, minimum, field in (('villager', 1, m.workers), ('93', 3, m.guards), ('358', 3, m.guards)):
            program.rule([DUE, *hostile(i), f'(players-unit-type-count {i} {unit} >= {minimum})'],
                         schedule(field, 75))
        # A single delivery buys at most one step of trust. Clear foreign receipts
        # even on non-allies to avoid reusing old gifts after a change of stance.
        receipt = f'(players-tribute-memory {i} food >= 100)'
        program.rule([isg(m.ally, 1), receipt, test(m.trust, '<', 2)],
                     [increment(m.trust), *schedule(m.trust_end, 360)])
        program.rule([receipt], [f'(clear-tribute-memory {i} food)'])
        program.rule([isg(m.ally, 0), f'(players-tribute-memory {i} food >= 1)'],
                     [f'(clear-tribute-memory {i} food)'])

        def request(code):
            return [isg(m.ally, 1), f'(taunt-detected {i} {code})']

        if captain.promise:
            program.rule([*request(TREATY), expired(m.feud), expired(m.oath), expired(m.denied_until),
                          f'(not (taunt-detected {i} {CANCEL}))'],
                         [*schedule(m.oath, 240), say(i, captain.promise)])
            program.rule([*request(TREATY), live(m.feud), expired(m.denied_until)],
                         [say(i, 'Our truce is too new. I give no oath.'), *schedule(m.denied_until, 45)])
            # Allied AIs receive a private numeric request once per alliance.
            program.rule([DUE, AGE, isg(m.ally, 1), f'(player-computer {i})',
                          isg(m.asked, 0), expired(m.feud)],
                         [say(i, '231'), setg(m.asked, 1)])
        program.rule([*request(CALL), expired(m.heard), expired(m.denied_until), expired(m.feud)],
                     schedule(m.heard, 35))
        program.rule([isg(m.ally, 1), '(unit-type-count 274 > 0)'],
                     [f'(up-find-player-flare {i} {FLARE})'])
        program.rule([isg(m.ally, 1), '(unit-type-count 274 > 0)', *valid(FLARE)],
                     [*copy_xy(m.x, FLARE), *schedule(m.point_end, 25)])
        program.rule(request(CANCEL), [setg(m.oath, 0), setg(m.point_end, 0), setg(m.heard, 0)])
        for code in (TREATY, CALL, CANCEL):
            program.rule([f'(taunt-detected {i} {code})'], [f'(acknowledge-taunt {i} {code})'])
        program.rule([DUE, isg(m.ally, 1), test(m.heard, '>', 0), expired(m.heard)],
                     [increment(m.expired), setg(m.heard, 0), setg(m.point_end, 0),
                      *schedule(m.denied_until, 30), setg(PAST_DUE, i),
                      say(i, 'No detachment sent. Signal again when the road is clear.')])
        program.rule([DUE, isg(m.ally, 1), live(m.oath)], [setg(UNDER_VOW, 1)])
        program.rule([DUE, isg(m.ally, 1), live(m.heard)], [setg(BUSY, 1)])
        program.rule([DUE, isg(m.ally, 1), live(m.heard), live(m.oath), expired(m.point_end)],
                     [setg(WAIT_FOR_POINT, 1)])


def tie_break(program, facts, slot):
    # Lower clockwise distance wins a tie, regardless of which player is number one.
    program.rule([*facts, test(OWNER, '<', slot)], [increment(POWER, 8)])


def select_foe(program, captain):
    program.section('Known economic targets, recent attacks, previous betrayal and short focus retention.')
    program.rule([DUE], [setg(BEST_FOE, -500), setg(COVERED, 0), setg(CHANGED, 0)])
    for i in SLOTS:
        m = book(i)
        facts = [DUE, *hostile(i)]
        program.rule(facts, [setg(POWER, 8-i)])
        tie_break(program, facts, i)
        for goal, points in ((m.workers, 3), (m.guards, -captain.avoid),
                             (m.feud, captain.revenge), (m.danger, 4)):
            if points:
                program.rule([*facts, live(goal)], [increment(POWER, points*STRIDE)])
        program.rule([*facts, isg(LAST_TARGET, i), live(KEEP_UNTIL)], [increment(POWER, STRIDE)])
        program.rule([*facts, compare(POWER, '>', BEST_FOE)], [copy(BEST_FOE, POWER), setg(TARGET, i)])
    for i in SLOTS:
        program.rule([DUE, isg(TARGET, i), live(book(i).guards)], [setg(COVERED, 1)])
    program.rule([DUE, compare(TARGET, '!=', LAST_TARGET)],
                 [copy(LAST_TARGET, TARGET), *schedule(KEEP_UNTIL, 60), setg(CHANGED, 1)])


def select_ally(program, captain):
    program.section('Only pair a request with a recent point from the same mutual ally.')
    program.rule([DUE], [setg(ALLY, 0), setg(AID, 0), setg(VOW, 0), setg(TIPPED, 0)])
    for i in SLOTS:
        m = book(i)
        call = [DUE, isg(m.ally, 1), live(m.heard), live(m.point_end), *valid(HOME), *valid(m.x)]
        program.rule(call, [f'(up-get-point-distance {HOME} {m.x} {DISTANCE})'])
        facts = [*call, test(DISTANCE, '>=', 0), test(DISTANCE, '<=', 96)]
        program.rule(facts, [setg(POWER, captain.help*STRIDE+8-i)])
        tie_break(program, facts, i)
        program.rule([*facts, test(DISTANCE, '<=', 28)], [increment(POWER, 2*STRIDE)])
        for trust in (1, 2):
            program.rule([*facts, isg(m.trust, trust)],
                         [increment(POWER, trust*STRIDE*captain.tactics.gratitude)])
        if captain.honor:
            program.rule([*facts, live(m.oath)], [increment(POWER, captain.honor*STRIDE)])
        program.rule([*facts, compare(POWER, '>', AID)],
                     [copy(AID, POWER), setg(ALLY, i), *copy_xy(HELP_POINT, m.x)])
    for i in SLOTS:
        program.rule([DUE, isg(ALLY, i), live(book(i).oath)], [setg(VOW, 1)])
        program.rule([DUE, isg(ALLY, i)], [copy(TIPPED, book(i).trust)])
