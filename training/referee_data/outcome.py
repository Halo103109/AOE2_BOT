"""What really ended a game. A clock, a score or an error never becomes a win, loss or draw."""
from __future__ import annotations

NATURAL = ('conquest', 'last_standing', 'resign')
CLOCK = dict(timeout='time_limit', score='time_limit_score', time='time_limit_draw')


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
