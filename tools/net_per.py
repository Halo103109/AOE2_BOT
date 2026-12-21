"""Static, single-player AB-Net trial. Rank only trainable, active native rows.

The two hooks outside the production loop check the engine and observe the
native DUC return. No direct orders are added. A missed call cannot reuse a
previous score. All private state lives in this AI's goals.
"""
from tools import learned_priority as queue, net_emit

UNITS = (38, 93, 4, 7)
LINES = ('knight-line', 'spearman-line', 'archer-line', 'skirmisher-line')
TECHS = ('ri-pikeman', 'ri-crossbowman', 'ri-elite-skirmisher')
SCORES = tuple(range(12010, 12014))
INPUTS = tuple(range(12100, 12112))
READY = tuple(range(12014, 12018))
HEALTH, SELF, NOW, NEXT, SAVE, TARGET, KIND, CALLS, CHANGES, ISSUED = range(12000, 12010)
FIRST, WIN, OLD, WANT, BEST, ARMED, SEEN, STAMP, COUNT, ACK = range(12018, 12028)
CHANGED, TICK, PACK, MISSED, ISSUED_ALL = range(12028, 12033)
VISITS, IN_AGE, HAS_TARGET, CHECKED, ELIGIBLE, MULTIPLE = range(12033, 12039)
INITIALIZED = 64021604
LAST = 12050
SCRATCH = 12040
COPY = 12044
PROBES = ((0, 1, 11, 0, 0, 0, 0, 3, 0, 0, 0, 0),
          (0, 0, 0, 13, 0, 0, 11, 12, 0, 8, 0, 8))
# event, seat, seconds, opponent, result / status, input, raw scores, queue, counters
TRACE = (KIND, SELF, NOW, TARGET, ACK, *INPUTS, *SCORES, FIRST, WIN, OLD, WANT,
         CHANGED, COUNT, CALLS, CHANGES, ISSUED, ISSUED_ALL)
MAGIC, FOOT = 64021601, 64021602
INTERVAL = 5
RETURN = '(up-jump-direct c: _fcn_script_body_)'
BACK = '(up-jump-direct c: 6777)'
AFTER = '(up-jump-direct c: 6782)'
TRUE = '(true)'


def rule(facts, *actions):
    return '(defrule\n    ' + '\n    '.join([*facts, '=>', *actions]) + '\n)\n'


def put(g, value):
    return f'(up-modify-goal {g} c:= {value})'


def inc(g):
    return f'(up-modify-goal {g} c:+ 1)'


def eq(g, number, op='=='):
    return f'(up-compare-goal {g} c:{op} {number})'


def same(g, value, op='=='):
    return f'(up-compare-goal {g} g:{op} {value})'


def tell(message, goal):
    return f'(up-chat-data-to-all "N64 {message} %d" g: {goal})'


def write(kind):
    # Keep metadata, inputs and scores for saves even when file logging is off.
    # Queue fields and cumulative counters already persist in their own goals.
    return (put(KIND, kind), *[queue.copy(LAST + i, g) for i, g in enumerate(TRACE[:21])],
            '(xs-script-call "abRecord")')


def logger(*, extra=(), head=MAGIC, foot=FOOT, trace=TRACE, name='abRecord'):
    """Append only the numeric trace. Neither model nor PER ever read a file."""
    ops = [f'xsWriteInt({head});', *[f'xsWriteInt(xsGetGoal({g}));' for g in trace],
           f'xsWriteInt({foot});', *extra]
    return '\n'.join([f'void {name}() {{', f'    int ownerId = xsGetGoal({SELF});',
                      '    if ((ownerId > 0) && (ownerId < 9)) {',
                      '        xsSetContextPlayer(ownerId);',
                      '        if (xsCreateFile(true)) {',
                      *['            ' + line for line in ops],
                      '            xsSetContextPlayer(-1);',
                      '            xsCloseFile();',
                      '        } else {', '            xsSetContextPlayer(-1);',
                      '        }', '    }', '}', ''])


def bootstrap(model, *, init=(), extra=()):
    """Called from rule 0. Keep the experiment disabled after any bad test."""
    cp = queue.copy
    # In DE build 188329 untouched goals read -1, also used for a failed test.
    # A separate tag disambiguates a cold start from a latched failure.
    chunks = [rule([eq(STAMP, INITIALIZED, '!=')],
                   put(STAMP, INITIALIZED), put(HEALTH, 0), put(ARMED, 0), put(ACK, 0),
                   *[put(g, 0) for g in range(VISITS, MULTIPLE + 1)]),
              *([rule([eq(HEALTH, 0)], *init)] if init else []),
              rule([TRUE], f'(up-get-fact game-time 0 {NOW})'),
              rule([eq(NOW, 3, '<')], RETURN),
              rule([eq(HEALTH, 1), same(NOW, TICK, '>=')],
                   cp(PACK, CALLS), f'(up-modify-goal {PACK} c:* 1000)',
                   f'(up-modify-goal {PACK} g:+ {CHANGES})',
                   f'(up-modify-goal {PACK} c:* 1000)',
                   f'(up-modify-goal {PACK} g:+ {ISSUED})',
                   tell('calls/moves/orders', PACK), cp(TICK, NOW),
                   f'(up-modify-goal {TICK} c:+ 480)'),
              rule([eq(HEALTH, 0, '!=')], RETURN),
              rule([TRUE], put(SELF, 'my-player-number'), put(HEALTH, -1),
                   put(TICK, 960), put(CALLS, 0), put(CHANGES, 0), put(ISSUED, 0),
                   put(ISSUED_ALL, 0), put(MISSED, 0), put(NEXT, 0), put(TARGET, 0))]
    for n, probe in enumerate(PROBES):
        chunks.append(rule([TRUE], *[put(g, v) for g, v in zip(INPUTS, probe)],
                           put(ACK, 1), '(xs-script-call "abNet")'))
        expected = net_emit.score(model, probe)
        chunks.append(rule([eq(ACK, 2, '!=')], tell('XS no reply', ACK), RETURN))
        for i, (g, value) in enumerate(zip(SCORES, expected)):
            chunks.append(rule([eq(g, value, '!=')], tell(f'XS fail {n}-{i}', g), RETURN))
    chunks.extend(extra)
    chunks.append(rule([TRUE], put(HEALTH, 1), tell('XS ready seat', SELF),
                       *write(1), put(ACK, 0), RETURN))
    return ''.join(chunks)


def collect(*, pace=None, intel=()):
    cp = queue.copy
    restore = f'(up-modify-sn sn-target-player g:= {SAVE})'
    chunks = [rule([TRUE], put(ARMED, 0), inc(VISITS)),
              rule([eq(HEALTH, 1, '!=')], BACK),
              *(pace if pace is not None else [rule([same(NOW, NEXT, '<')], BACK)]),
              rule(['(current-age c:< feudal-age)'], BACK),
              rule(['(current-age c:> castle-age)'], BACK),
              rule([TRUE], inc(IN_AGE)),
              rule(['(or (up-compare-sn 363 c:< 1) (up-compare-sn 363 c:> 8))'], BACK),
              rule([TRUE], f'(up-modify-goal {SAVE} s:= sn-target-player)',
                   f'(up-modify-goal {TARGET} s:= 363)', '(up-modify-sn sn-target-player s:= 363)'),
              rule(['(not (and (player-in-game target) (and (stance-toward target diplomacy_stance-enemy) '
                    '(players-stance target diplomacy_stance-enemy))))'], restore, BACK),
              rule([TRUE], inc(HAS_TARGET), cp(NEXT, NOW), f'(up-modify-goal {NEXT} c:+ {INTERVAL})',
                   put(SEEN, 0), put(ACK, 0), *[put(g, 0) for g in INPUTS[8:]])]
    for j, line in enumerate(LINES):
        a, b = INPUTS[j], INPUTS[4 + j]
        chunks.append(rule([TRUE], put(a, 0), put(b, 0),
                           f'(up-get-fact unit-type-count {line} {a})',
                           f'(up-get-player-fact target unit-type-count {line} {b})',
                           f'(up-modify-goal {a} c:max 0)', f'(up-modify-goal {a} c:min 15)',
                           f'(up-modify-goal {b} c:max 0)', f'(up-modify-goal {b} c:min 15)',
                           f'(up-modify-goal {SEEN} g:+ {b})'))
    chunks += [*intel, rule([TRUE], restore), rule([eq(SEEN, 0)], BACK)]
    for g, tech in zip(INPUTS[8:11], TECHS):
        chunks.append(rule([f'(up-research-status c: {tech} c:== research-complete)'], put(g, 8)))
    chunks += [rule(['(current-age c:== castle-age)'], put(INPUTS[-1], 8)),
               rule([TRUE], put(ACK, 1), '(xs-script-call "abNet")'),
               rule([eq(ACK, 2, '!=')], inc(MISSED), BACK),
               rule([TRUE], inc(CALLS), put(FIRST, -1), put(WIN, -1), put(WANT, 0),
                    put(OLD, 0), put(CHANGED, 0), put(BEST, -500000000),
                    put(COUNT, 0), put(CHECKED, 0), *[put(g, 0) for g in READY])]
    return ''.join(chunks)

def decide(*, option=()):
    """Keep the first row on a tie. Copy all three columns for any change."""
    cp = queue.copy
    chunks = []
    for j, unit in enumerate(UNITS):
        gates = queue.can_order(unit)
        if j == 0:
            gates.append(eq(INPUTS[-1], 8))
        chunks.append(rule(gates, put(READY[j], 1)))
    for i in reversed(range(queue.TOP + 1)):
        for j, unit in enumerate(UNITS):
            valid = [eq(READY[j], 1), eq(queue.TYPE + i, unit),
                     eq(queue.WEIGHTED + i, 0, '>=')]
            chunks.append(rule([*valid, eq(FIRST, -1)], put(FIRST, i), put(OLD, unit)))
            chunks.append(rule([*valid, eq(CHECKED, 0), eq(OLD, unit, '!=')], put(CHECKED, 1)))
            chunks.append(rule([*valid, same(SCORES[j], BEST, '>')],
                               cp(BEST, SCORES[j]), put(WIN, i), put(WANT, unit)))
    chunks += [*option, rule([eq(CALLS, 1)], tell('live foe units', SEEN)),
               rule([eq(FIRST, -1)], *write(2), BACK),
               rule([TRUE], put(ARMED, 1), inc(ELIGIBLE)),
               rule([eq(CHECKED, 1)], inc(MULTIPLE)),
               rule([same(FIRST, WIN)], *write(2), BACK)]
    # For a non-tie, FIRST and WIN are guaranteed different valid row indices.
    for i in range(queue.TOP + 1):
        chunks.append(rule([eq(FIRST, i)], *[cp(SCRATCH + j, col + i)
                                             for j, col in enumerate(queue.COLUMNS)]))
    for i in range(queue.TOP + 1):
        chunks.append(rule([eq(WIN, i)], *[cp(COPY + j, col + i)
                                           for j, col in enumerate(queue.COLUMNS)],
                           *[cp(col + i, SCRATCH + j) for j, col in enumerate(queue.COLUMNS)]))
    for i in range(queue.TOP + 1):
        chunks.append(rule([eq(FIRST, i)], *[cp(col + i, COPY + j)
                                             for j, col in enumerate(queue.COLUMNS)]))
    chunks += [rule([TRUE], put(CHANGED, 1), inc(CHANGES), *write(2)),
               rule([eq(CHANGES, 1)], tell('new first unit', WANT)), rule([TRUE], BACK)]
    return ''.join(chunks)


def observe_order(*, match=None):
    """DUC returns 1 after action-train. This is not evidence of completion."""
    return ''.join([
        rule([eq(ARMED, 1, '!=')], AFTER),
        rule([same(40, FIRST, '!=')], AFTER),
        *(match if match is not None else [rule([same(84, WANT, '!=')], put(ARMED, 0), AFTER)]),
        rule([TRUE], put(ARMED, 0), queue.copy(COUNT, 15861)),
        rule([eq(COUNT, 1)], inc(ISSUED_ALL)),
        rule([eq(COUNT, 1), eq(CHANGED, 1)], inc(ISSUED)),
        rule([eq(COUNT, 1), eq(CHANGED, 1), eq(ISSUED, 1)], tell('train command', WANT)),
        rule([TRUE], *write(3), AFTER),
    ])
