"""Which siblings of one intervention may be compared, and how much support that gives Q.

A menu action is only a name. Two names can send the same orders, and then one game is
recorded twice. The rule here follows the pinned engine's compare_forks (docs/sim-evidence.md):
the arms must differ in what was actually paid at the first turn whose orders differ, every
order of that turn must have been accepted, and every game must have ended by a real result.
Equal endings are fine. They are real evidence that two different payments did not matter.

Everything is derived from the recorded attempts, never from a score, so a filter cannot
prefer an outcome. The lowest action number stands for a set of equal arms.
"""
from __future__ import annotations

from .protocol import digest, encode
from .rewards import terminal

SCHEMA = 'ab.loop.q-comparison.v1'
EXECUTION = 'ab.loop.q-execution.v2'
# Verbs and endings as the pinned engine classifies them. Anything else stays unknown.
PRICED = frozenset(('train', 'research', 'build', 'renew'))
FREE = frozenset(('attack', 'assault', 'board', 'cancel', 'cancel_build', 'cancel_job', 'drop',
                  'finish', 'gather', 'guard', 'idle', 'move', 'patrol', 'rally', 'retire',
                  'stance', 'unload'))
SETTLED = frozenset(('conquest', 'last_standing', 'resign', 'wonder', 'objective', 'wonder+objective'))
NOTES = ('rejected-order', 'unpriced-order', 'refunded-payment')
NOTHING = digest([])
COUNTS = ('comparable', 'refused', 'undecided', 'unverified', 'contrasts', 'contrast_families')
MESSAGES = {
    'unverified-comparison': 'intervention evidence cannot prove an executed difference, record it again',
    'no-labeled-rows': 'no labeled rows',
    'too-few-openings': 'too few independent openings',
    'unresolved-over-limit': 'insufficient terminal coverage',
    'no-branch-difference': 'no branch outcome differences',
    'few-contrast-openings': 'too few independent openings with different branch outcomes',
}


def ending(session):
    """Why the game stopped. A win on points at the clock is not a natural ending."""
    world = session._world
    endgame = world.systems.endgame if world.systems else None
    if endgame is not None:
        return endgame.reason
    status = session.turn.status
    return world.victory if status in ('win', 'draw') else 'timeout' if status == 'timeout' else None


def turns(rows, jobs, start):
    """One seat's turns as [ticks since the choice, orders, payments, notes].

    Payments are the multiset of attributed train and research debits. Buildings carry
    no price here, so they can never create a difference.
    """
    out = []
    for row in rows:
        notes, paid = set(), []
        for order, receipt in zip(row['issued'], row['receipts'], strict=True):
            if not receipt['accepted']:
                notes.add('rejected-order')
            elif order['verb'] not in PRICED | FREE:
                notes.add('unpriced-order')
        for job in (jobs[k] for k in row['jobs']):
            if job['paid'] is not None:
                paid.append([job['item'], job['verb'], job['cost']])
                if job['cancelled'] is not None:
                    notes.add('refunded-payment')
        out.append([row['tick']-start, digest(row['issued']), digest(sorted(paid, key=encode)), sorted(notes)])
    return out


def valid_turns(e, span):
    """The turns must fit their window and agree with its order and payment totals."""
    rows = e['turns']
    if not (isinstance(rows, list) and rows and all(
            isinstance(r, list) and len(r) == 4 and type(r[0]) is int and isinstance(r[3], list)
            and all(isinstance(k, str) and len(k) == 64 for k in r[1:3])
            and r[3] == sorted(set(r[3])) and set(r[3]) <= set(NOTES) for r in rows)):
        return False
    clocks = [r[0] for r in rows]
    return (clocks[0] == 0 and clocks == sorted(set(clocks)) and clocks[-1] < span
            and (e['submitted'] == 0) == all(r[1] == NOTHING for r in rows)
            and (e['rejected'] == 0) == all('rejected-order' not in r[3] for r in rows)
            and (e['paid'] == 0) == all(r[2] == NOTHING for r in rows)
            and (e['ending'] is None or isinstance(e['ending'], str)))


def _divergence(executions):
    """The first turn where any two arms sent different orders, or None if that is not proven."""
    for turn in zip(*(e['turns'] for e in executions)):
        if len({r[0] for r in turn}) > 1:
            return None
        if len({r[1] for r in turn}) > 1:
            return turn
    return None


def compare(attempts):
    """Judge one start from its recorded attempts, which must already be structurally valid."""
    rows = sorted(attempts, key=lambda t: t['action'])
    out = dict(schema=SCHEMA, status='undecided', turn=None, actions=[], refused={})
    if any(t['target'] == 'unresolved' for t in rows):
        return out
    executions = [t.get('execution') for t in rows]
    if not all(isinstance(e, dict) and e.get('schema') == EXECUTION and e['complete'] for e in executions):
        return dict(out, status='unverified')
    if any(e['ending'] not in SETTLED for e in executions):
        return out
    split = _divergence(executions)
    kept, refused, recordings, payments = [], {}, set(), set()
    for i, t in enumerate(rows):
        paid, notes = split[i][2:] if split else (None, [])
        if t['final'] in recordings:
            reason = 'duplicate-recording'
        elif notes:
            reason = notes[0]
        elif paid in payments:
            reason = 'no-executed-difference'
        else:
            reason = None
            kept.append(t['action'])
            payments.add(paid)
        recordings.add(t['final'])
        if reason:
            refused[str(t['action'])] = reason
    if len(kept) < 2:
        refused.update({str(k): 'no-comparable-alternative' for k in kept})
        kept = []
    return dict(out, status='comparable' if kept else 'refused', turn=split[0][0] if split else None,
                actions=kept, refused=refused)


def labelled(audit):
    """Actions that carry a formal label. Old audits without a comparison carry none."""
    return audit['comparison']['actions'] if 'comparison' in audit else []


def status(audit):
    if 'comparison' in audit:
        return audit['comparison']['status']
    return 'undecided' if audit['censored'] else 'unverified'


def separated(audit):
    kept = set(labelled(audit))
    return len({terminal(t['target']) for t in audit['attempts'] if t['action'] in kept}) > 1


def counts(audits):
    """Support recomputed from structurally valid audits, whatever an index or a row claims."""
    out, families = dict.fromkeys(COUNTS, 0), set()
    for a in audits:
        out[status(a)] += 1
        if separated(a):
            out['contrasts'] += 1
            families.add(a['family'])
    return dict(out, contrast_families=len(families))


def holds(support, split, *, min_families, max_censored):
    """Why this partition cannot support Q. The forecast, the fit and the handoff all ask here.

    A refused start proves nothing, so it leaves the denominator of the unresolved share.
    Every unresolved start stays in it, even if its arms were equal.
    """
    out = []
    if support['unverified']:
        out.append('unverified-comparison')
    if not support['samples']:
        out.append('no-labeled-rows')
    if split == 'train' and support['families'] < min_families:
        out.append('too-few-openings')
    if support['undecided'] > max_censored*(support['comparable']+support['undecided']):
        out.append('unresolved-over-limit')
    if not support['contrasts']:
        out.append('no-branch-difference')
    elif split == 'train' and 'too-few-openings' not in out and support['contrast_families'] < min_families:
        out.append('few-contrast-openings')
    return out
