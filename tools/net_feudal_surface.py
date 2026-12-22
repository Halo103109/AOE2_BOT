"""Exhaust the Feudal archer-to-skirmisher choice of one integer model offline.

Every input that passes the unit-count guard of ``net_range`` is scored with no
knights and no upgrades on either side. The reference policy redirects whenever
that guard holds, so a difference ``outputs[3] - outputs[2] <= 0`` disagrees with
it. A tie keeps the archer: it is a disagreement and is also counted on its own.

Counts weigh every grid point equally. They are NOT probabilities of meeting a
position in a real game, and they say nothing about which choice is better.
"""
from tools import net_decode, net_emit

INPUTS, TOP = 12, 15
ARCHER, SKIRM = 2, 3
OWN_SPEAR, FOE_SPEAR = 1, 5
FREE = (2, 3, 6, 7)  # own_bow, own_skirm, foe_bow, foe_skirm
NOTE = 'share of an equally weighted input grid, not a real-game probability'


def cells():
    """Return all guarded (own_bow, own_skirm, foe_bow, foe_skirm) counts."""
    return [(bow, skirm, foe_bow, foe_skirm)
            for bow in range(4, TOP + 1) for skirm in range(TOP + 1) if bow > 2 * skirm
            for foe_bow in range(TOP + 1) for foe_skirm in range(2, TOP + 1)]


def vector(own_spear, foe_spear, cell):
    bow, skirm, foe_bow, foe_skirm = cell
    return [0, own_spear, bow, skirm, 0, foe_spear, foe_bow, foe_skirm, 0, 0, 0, 0]


def _batcher(model, grid):
    """Return (backend, function giving one spear pair's differences in grid order)."""
    w1, b1 = model['w1'], model['b1']
    gain = [s - a for s, a in zip(model['w2'][SKIRM], model['w2'][ARCHER])]
    bias = model['b2'][SKIRM] - model['b2'][ARCHER]
    try:
        import numpy as np
    except ImportError:
        base = [[b + sum(row[i] * v for i, v in zip(FREE, cell)) for row, b in zip(w1, b1)]
                for cell in grid]

        def batch(own, foe):
            shift = [own * row[OWN_SPEAR] + foe * row[FOE_SPEAR] for row in w1]
            return [bias + sum(g * (h + s) for g, h, s in zip(gain, hidden, shift) if h + s > 0)
                    for hidden in base]
        return 'python', batch

    w = np.array(w1, dtype=np.int64)
    base = np.array(grid, dtype=np.int64) @ w[:, FREE].T + np.array(b1, dtype=np.int64)
    gain = np.array(gain, dtype=np.int64)

    def batch(own, foe):
        hidden = np.maximum(base + own * w[:, OWN_SPEAR] + foe * w[:, FOE_SPEAR], 0)
        return (hidden @ gain + bias).tolist()
    return 'numpy', batch


def audit(model, *, spear_max=TOP):
    """Count disagreements over the grid, one batch per (own, foe) spear pair.

    Both extremes of every batch are rescored by ``net_decode.score``. Without
    numpy the result is identical but slow, so use a small ``spear_max`` there.
    """
    width, _ = net_emit.validate(model)
    if width != INPUTS:
        raise ValueError(f'model must have {INPUTS} inputs, got {width}')
    if type(spear_max) is not int or not 0 <= spear_max <= TOP:
        raise ValueError(f'spear_max must be an int in [0, {TOP}]')

    grid = cells()
    backend, batch = _batcher(model, grid)
    total = {'inputs': 0, 'different': 0, 'ties': 0}
    no_spears, pairs, low, high, checked = None, [], None, None, 0
    for own in range(spear_max + 1):
        for foe in range(spear_max + 1):
            diffs = batch(own, foe)
            counts = {'inputs': len(diffs), 'different': sum(d <= 0 for d in diffs),
                      'ties': diffs.count(0)}
            for key, value in counts.items():
                total[key] += value
            if own == foe == 0:
                no_spears = counts
            if counts['different']:
                pairs.append({'own_spear': own, 'foe_spear': foe,
                              'different': counts['different'], 'ties': counts['ties']})
            ends = []
            for diff in (min(diffs), max(diffs)):
                x = vector(own, foe, grid[diffs.index(diff)])
                scores = net_decode.score(model, x)
                if scores[SKIRM] - scores[ARCHER] != diff:
                    raise RuntimeError(f'batch difference {diff} disagrees with scores {scores} at {x}')
                ends.append({'diff': diff, 'x': x, 'scores': scores})
                checked += 1
            if low is None or ends[0]['diff'] < low['diff']:
                low = ends[0]
            if high is None or ends[1]['diff'] > high['diff']:
                high = ends[1]
    return {'note': NOTE, 'backend': backend, 'spear_max': spear_max, 'total': total,
            'no_spears': no_spears, 'min': low, 'max': high, 'pairs': pairs,
            'cross_checked': checked}
