"""Pure PER bridge from one raw production snapshot to the offline abFork scorer.

The caller fills RAW in ``net_fork.observe`` order right before these rules.
The fragment reproduces ``net_fork.encode`` on private copies, calls abFork once
and leaves two flags: VALID (this call was answered) and ADVICE (the skirmisher
score is strictly higher, so a tie keeps the archer). It never reads the world,
issues an order, jumps or logs.

RAW values must be real observations. ``encode`` rejects a negative value other
than housing room, whereas these rules can only clamp it to zero.
"""
from tools import net_fork, net_fork_xs as xs, net_per as p
from tools.learned_priority import copy
from tools.net_divider import chunks

RAW = tuple(range(13017, 13029))
VALID, ADVICE = 13029, 13030
BOW, SKIRMISHER = xs.SCORES[2:]
CALL = '(xs-script-call "abFork")'
START = 600  # encode() counts seconds from here
MAX_ACTIONS = 16
# Rosters and scouts, stock, then housing room, queue and time.
GROUPS = (slice(0, 6), slice(6, 9), slice(9, 12))


def _rule(facts, *actions):
    if len(actions) > MAX_ACTIONS:
        raise ValueError(f'{len(actions)} actions in one rule')
    return p.rule(facts, *actions)


def rules() -> list[str]:
    """Return the rules in order. They run top to bottom in a single pass."""
    bins = list(zip(xs.INPUTS, net_fork.DIV, strict=True))
    return [
        # Drop the previous answer first, so a silent call leaves nothing behind.
        _rule([p.TRUE], *[p.put(g, 0) for g in (VALID, ADVICE, *xs.SCORES)]),
        _rule([p.TRUE], *[copy(g, raw) for g, raw in zip(xs.INPUTS, RAW, strict=True)],
              f'(up-modify-goal {xs.INPUTS[-1]} c:- {START})'),
        # chunks() clamps to 0..15 bins and is exact under nearest rounding.
        *[_rule([p.TRUE], *[op for g, d in bins[part] for op in chunks(g, d)])
          for part in GROUPS],
        # abFork only answers ACK 1, and only a completed call sets it to 2.
        _rule([p.TRUE], p.put(xs.ACK, 1), CALL),
        _rule([p.eq(xs.ACK, 2)], p.put(VALID, 1)),
        _rule([p.eq(VALID, 1), p.same(SKIRMISHER, BOW, '>')], p.put(ADVICE, 1)),
    ]
