"""Optimistic foot-archer capacity bound: ranges finished late vs. capacity unrealized.

Only for synthetic runs with no starting archers, upgrades, conversions, speedups
or any other archer source. The caller supplies the unit's training time.
"""


def _whole(value, name, low=0):
    if type(value) is not int or value < low:
        raise ValueError(f'{name} must be an int >= {low}')
    return value


def estimate(*, end_tick, hz, completed_ticks, trained, alive, seconds):
    """Split missing archers at ``end_tick`` against an ideal production ceiling.

    ``completed_ticks`` lists the completion tick of every range ever finished, in
    any order; equal ticks mean several ranges. ``trained`` counts archers finished
    by ``end_tick`` and ``alive`` those still living. Each range is assumed to start
    at once and train archers back to back, so an unfinished archer adds nothing.

    ceiling: most archers these completion times allow; late ranges lower it.
    unused:  ceiling - trained. This mixes destroyed ranges, other units queued,
             population or resource limits and scheduling loss. It must not be
             attributed to idle ranges, nor read as a verdict on unit choice in
             the real game.
    lost:    trained - alive.

    Raises ValueError on malformed input or when ``trained`` exceeds ``ceiling``.
    """
    _whole(end_tick, 'end_tick')
    _whole(hz, 'hz', 1)
    _whole(seconds, 'seconds', 1)
    _whole(trained, 'trained')
    _whole(alive, 'alive')
    if type(completed_ticks) is not list:
        raise ValueError('completed_ticks must be a list')
    for tick in completed_ticks:
        if _whole(tick, 'completed tick') > end_tick:
            raise ValueError('completed tick is after end_tick')
    if alive > trained:
        raise ValueError('alive exceeds trained')
    ceiling = sum((end_tick-tick)//(hz*seconds) for tick in completed_ticks)
    if trained > ceiling:
        raise ValueError('trained exceeds the production ceiling')
    return dict(ceiling=ceiling, unused=ceiling-trained, lost=trained-alive, alive=alive)
