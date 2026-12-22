"""Time-aware returns for a current policy and an independent anti-stalling review."""
from math import isfinite
from .protocol import require, OUTCOMES

REWARD = 'terminal-signed-v1'
CASES = ('attack', 'defend', 'withdraw', 'idle', 'spam', 'reengage')


def terminal(label):
    require(label in OUTCOMES, 'technical failures are not outcomes')
    return {'win': 1., 'draw': .5, 'loss': 0., 'unresolved': None}[label]


def bounds(label):
    s = terminal(label)
    return (0., 1.) if s is None else (s, s)


def gae(rewards, values, discounts, *, lam=.95):
    require(len(rewards) > 0 and len(values) == len(rewards)+1 and len(discounts) == len(rewards),
            'trajectory length mismatch')
    require(all(isfinite(x) for x in (*rewards, *values, *discounts, lam))
            and all(0 <= d <= 1 for d in (*discounts, lam)), 'invalid trajectory')
    advantages, carry = [], 0.
    for t in reversed(range(len(rewards))):
        error = rewards[t] + discounts[t]*values[t+1] - values[t]
        carry = error + discounts[t]*lam*carry
        advantages.append(carry)
    advantages.reverse()
    return advantages, [v+a for v, a in zip(values[:-1], advantages, strict=True)]


def audit(rows):
    cases = {k: [] for k in CASES}
    for r in rows:
        k = r['case']
        require(k in cases, 'unregistered reward case')
        lo, hi = bounds(r['candidate'])
        a, b = bounds(r['reference'])
        cases[k].append((lo-b, hi-a, lo != hi or a != b))
    out = {}
    for k, batch in cases.items():
        n = len(batch)
        out[k] = dict(n=n, unresolved=sum(c for _, _, c in batch),
                      low=sum(x for x, _, _ in batch)/n if n else None,
                      high=sum(y for _, y, _ in batch)/n if n else None)
    return dict(cases=out, complete=all(cases.values()),
                noninferior=all(r['n'] and r['low'] >= 0 for r in out.values()))
