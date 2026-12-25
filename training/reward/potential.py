"""Bounded potentials from the asset ledger, and the arithmetic that proves they change no objective.

    m       = (own - enemy) / (own + enemy + K)        K = both sides' assets at the opening
    phi     = c * m                                    |phi| < c <= 1, exchanged seats change the sign
    g_step  = gamma ** (real seconds of this step / 60)
    reward  = [z at a natural end] + g_step*phi(next) - phi(now)        phi(natural end) = 0

z stays +1, 0 or -1 and comes only from a natural end. A clock, a score, an error or an unknown cause has
no z. Such a trajectory keeps its place in every count, gets no reward for its last step and is no sample.

Pure functions on plain numbers. They need no simulator and choose no coefficient.
"""
from __future__ import annotations

from math import isfinite, prod

from training.loop.protocol import OUTCOMES, digest, fingerprint, require
from training.loop.rewards import REWARD, gae, terminal

from .assets import LEDGER, RESOURCES

TERMINAL = REWARD                               # A, the reward every study uses today
ASSET = 'terminal-asset-potential-v1'           # B
REFEREE = 'terminal-referee-potential-v1'       # C, an interface without an implementation
SPEC = 'aoe2.reward.spec.v1'
PRICES = dict.fromkeys(RESOURCES, 1)
CANDIDATES = (.25, .5, 1.)
CLOSE = 1e-9


def spec(c, evidence, *, gamma=1., lam=1.):
    """Everything that decides a number of variant B. evidence is the digest of the ledgers it was applied to."""
    require(c in CANDIDATES, 'not a registered candidate')
    require(0 < gamma <= 1 and 0 <= lam <= 1, 'invalid discount')
    require(fingerprint(evidence), 'a potential names the evidence it was applied to')
    return dict(schema=SPEC, reward=ASSET, terminal=TERMINAL, ledger=LEDGER, prices=PRICES, c=c,
                scale='assets of both sides at the opening', gamma=gamma, lam=lam, evidence=evidence)


def version(body):
    """The full name of one reward. The terminal reward keeps its name and has no specification."""
    return TERMINAL if body is None else f'{body["reward"]}/{digest(body)}'


def worth(amounts, prices=None):
    prices = PRICES if prices is None else prices
    return sum(v*prices[r] for v, r in zip(amounts, RESOURCES, strict=True))


def margin(own, enemy, scale):
    require(all(isfinite(v) and v >= 0 for v in (own, enemy)) and isfinite(scale) and scale > 0,
            'assets are never negative and the opening is never empty')
    return (own-enemy)/(own+enemy+scale)


def result(label):
    """z, or None where the game proves no result."""
    require(label in OUTCOMES, 'technical failures are not outcomes')
    score = terminal(label)
    return None if score is None else 2*score-1


def discounts(seconds, gamma):
    require(all(isfinite(s) and s > 0 for s in seconds), 'every step needs its real, positive duration')
    return [gamma**(s/60) for s in seconds]


def rewards(potentials, seconds, z, gamma=1.):
    """(A, B) for one seat. potentials[i] belongs to decision i, before its order.

    Without a result the last entry of both is None: nobody knows what came after the clock.
    """
    require(len(potentials) == len(seconds) > 0, 'one potential and one duration for each decision')
    steps = discounts(seconds, gamma)
    after = [*potentials[1:], 0. if z is not None else None]
    plain = [0.]*(len(steps)-1)+[None if z is None else float(z)]
    return plain, [None if a is None else a+g*b-now for a, g, b, now in
                   zip(plain, steps, after, potentials, strict=True)]


def telescoped(potentials, seconds, z, gamma=1.):
    """How far the discounted sum of all shaping terms is from what must be left of it.

    With a result that is -phi(0). Without one the known part ends at the last decision.
    """
    steps = discounts(seconds, gamma)
    plain, shaped = rewards(potentials, seconds, z, gamma)
    known = len(steps) if z is not None else len(steps)-1
    total = sum(prod(steps[:t])*(shaped[t]-plain[t]) for t in range(known))
    left = 0. if z is not None else prod(steps[:known])*potentials[-1]
    return abs(total-(left-potentials[0]))


def equivalence(potentials, seconds, z, critic, *, gamma, lam):
    """Largest difference between the advantages of (shaped reward, V) and (terminal reward, V + phi)."""
    require(z is not None and len(critic) == len(potentials), 'only a finished game has advantages')
    steps = discounts(seconds, gamma)
    plain, shaped = rewards(potentials, seconds, z, gamma)
    one, _ = gae(shaped, [*critic, 0.], steps, lam=lam)
    two, _ = gae(plain, [*(v+p for v, p in zip(critic, potentials)), 0.], steps, lam=lam)
    return max(abs(a-b) for a, b in zip(one, two))


# --- C: what a later referee potential has to bring. Nothing below computes one. ---

REFEREE_ROW = frozenset(('match', 'snapshot', 'seat', 'tick', 'hz', 'seconds', 'controller', 'state',
                         'probabilities', 'missing', 'model', 'calibration'))


def referee_row(row, decision):
    """Check the form of one future prediction against the decision it is meant for.

    It must have been made from the state at exactly this decision, before its order. A minute grid is
    no substitute and nothing is interpolated. What the referee could not know is listed in 'missing',
    and then there are no probabilities, instead of a guess or a default.
    """
    require(isinstance(row, dict) and set(row) == REFEREE_ROW, 'invalid referee row')
    require(all(row[k] == decision[k] for k in ('match', 'snapshot', 'seat', 'tick', 'hz')),
            'the prediction belongs to another decision, it is never interpolated')
    require(row['seconds'] == decision['seconds'] and row['seconds'] > 0, 'the step needs its real duration')
    require(row['state'] == 'before-order', 'a prediction after the order would leak its effect')
    require(all(fingerprint(row[k]) for k in ('controller', 'model', 'calibration')),
            'unversioned continuation policy, weights or calibration')
    require(isinstance(row['missing'], list) and all(isinstance(m, str) and m for m in row['missing']),
            'missing state is named')
    p = row['probabilities']
    if row['missing']:
        require(p is None, 'no prediction from an incomplete state')
        return row
    require(isinstance(p, dict) and set(p) == {'win', 'draw', 'loss'} and all(isfinite(v) and 0 <= v <= 1
            for v in p.values()) and abs(sum(p.values())-1) <= 1e-6, 'invalid probabilities')
    return row


def referee_potential(*_, **__):
    """Variant C is closed. No referee model has passed an independent calibration."""
    raise ValueError('the referee potential is not available: no independently calibrated model is registered')
