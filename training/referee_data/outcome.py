"""What really ended a game. A clock, a score or an error never becomes a win, loss or draw."""
from __future__ import annotations

from training.loop.protocol import require

NATURAL = ('conquest', 'last_standing', 'resign')
CLOCK = dict(timeout='time_limit', score='time_limit_score', time='time_limit_draw')
AT_LIMIT = dict(timeout='timeout', score='score', draw='time')  # rules.at_time_limit -> engine reason
EVIDENCE = frozenset(('status', 'winners', 'engine_reason', 'session', 'world'))


def ending(world):
    """Status, winners and the engine's own reason, also when the public outcome omits it."""
    if world.outcome is None:
        return dict(status='running', winners=[], reason=None)
    status, endgame = world.outcome['status'], world.systems.endgame if world.systems else None
    if endgame is not None:
        reason = endgame.reason
    else:
        # Without an endgame module only elimination and the plain clock can settle a world.
        reason = 'timeout' if status == 'timeout' else world.victory
    return dict(status=status, winners=list(world.outcome['winners']), reason=reason)


def outcomes(end, sides):
    """{side: (outcome, reason)}. Only a natural ending gives a win, loss or draw."""
    status, winners, reason = end['status'], end['winners'], end['reason']
    if status == 'running':
        return {k: ('unresolved', 'recording_truncated') for k in sides}
    if reason in CLOCK and (status == 'timeout') == (reason == 'timeout'):
        return {k: ('unresolved', CLOCK[reason]) for k in sides}
    if reason in NATURAL and status == 'win' and len(winners) == 1 and winners[0] in sides:
        return {k: ('win' if k in winners else 'loss', reason) for k in sides}
    if reason in NATURAL and status == 'draw' and not winners:
        return {k: ('draw', reason) for k in sides}
    return {k: ('invalid', 'terminal_unverified') for k in sides}


def check(pair, match):
    """Derive both labels again from the engine's ending and compare every identity with the manifest.

    This finds a label, ending or identity that disagrees with the others. It cannot find an
    archive in which all of them were invented together.
    """
    require(len(pair) == 2, 'need a label for each player')
    a, b = pair.values()
    end = a['evidence']
    require(isinstance(end, dict) and set(end) == EVIDENCE and b['evidence'] == end, 'contradictory label evidence')
    require(all(end[k] == match[k] for k in ('session', 'world')), 'label evidence belongs to another recording')
    require(a['end_tick'] == b['end_tick'] == match['end_tick'], 'label ends at another tick than its recording')
    winners = end['winners']
    require(end['status'] in ('win', 'draw', 'timeout', 'running') and isinstance(winners, list)
            and all(type(k) is int and k in pair for k in winners) and len(set(winners)) == len(winners),
            'invalid engine ending')
    real = outcomes(dict(status=end['status'], winners=winners, reason=end['engine_reason']), pair)
    require(all((row['outcome'], row['reason']) == real[side] for side, row in pair.items()),
            'contradictory label: the engine ending says otherwise')


def check_clock(label, rules):
    """The engine settles every tick, so a clock ending falls exactly on the limit and no game outlives it."""
    limit, tick, reason = round(rules['limit_s']*rules['hz']), label['end_tick'], label['reason']
    require(tick <= limit, 'game outlives its time limit')
    if reason in CLOCK.values():
        require(tick == limit and label['evidence']['engine_reason'] == AT_LIMIT.get(rules['at_time_limit']),
                'clock ending contradicts the match rules')
    elif reason == 'recording_truncated':
        require(tick < limit, 'a recording cut at the time limit has an ending')
    elif reason in NATURAL:
        require(reason in ('resign', rules['victory']), 'natural ending contradicts the match rules')
