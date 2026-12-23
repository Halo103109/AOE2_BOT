"""Compare single legal interventions under the same continuation policy."""
from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from .actions import LINES
from .protocol import digest, fingerprint, require
from .rewards import bounds, terminal


def production_effect(runner, seat, choices):
    """Compare new line purchases before the next decision, not nominal labels.

    This is a post-decision audit only. It never appears in an observation. A
    contact without any variation in paid production cannot supervise a
    production contrast. Keep its receipt even when no continuation is run.
    """
    start, trace = runner.session.tick, []
    for index in choices:
        child = runner.fork()
        first = len(child.ledger.jobs)
        child.step({seat: index})
        while (not child.session.done and seat in child.session.active
               and child.session.tick < child.next_tick[seat]):
            child.step()
        paid = [[j['tick']-start, j['paid']-start, j['item'], j['actor']]
                for j in child.ledger.jobs[first:] if j['owner'] == seat and j['tick'] >= start
                and j['verb'] == 'train' and j['item'] in LINES and j['paid'] is not None]
        trace.append(dict(action=index, paid=paid, stop=child.session.tick))
        del child
    variants = len({digest(x['paid']) for x in trace})
    return dict(variants=variants, choices=trace)


def intervene(runner, seat, choices, *, until=None):
    """Each sibling starts at exactly the same pre-decision observation.

    A finite horizon is for diagnostics. The model never turns a censored
    difference into a Q label. All other seats recompute their own responses.
    """
    preview = runner.preview(seat)
    mask = preview['mask']
    choices = list(choices)
    require(len(choices) >= 2 and all(type(k) is int and 0 <= k < len(mask) and mask[k]
            for k in choices) and len(choices) == len(set(choices)), 'need distinct legal branches')
    initial = runner.snapshot()['sha256']
    now = runner.session.tick
    require(until is None or type(until) is int and until > now, 'invalid branch clock')
    rows = []
    for k in choices:
        child = runner.fork()
        start = len(child.decisions)
        while not child.session.done and (until is None or child.session.tick < until):
            ticks = None if until is None else min(child.session.interval_ticks, until-child.session.tick)
            child.step({seat: k} if child.session.tick == now else {}, ticks=ticks)
        first = next(d for d in child.decisions[start:] if d['seat'] == seat)
        require(first['x'] == preview['x'] and first['state'] == preview['state']
                and first['mask'] == mask and first['action'] == k
                and first['forced'], 'intervention mismatch')
        label = child.label(seat) if child.session.done else 'unresolved'
        rows.append(dict(start=initial, tick=now, seat=seat, family=runner.family, seed=runner.seed,
                         parent=runner.branch, match=child.branch,
                         source='sim-branch' if runner.source == 'sim' else runner.source,
                         split=runner.partition, action=k, target=label, score=terminal(label),
                         x=preview['x'], state=preview['state'], mask=mask, stop=child.session.tick,
                         decision=first['id'], expert=preview['expert'], suggested=preview['suggested'],
                         continuation=digest(runner._header()),
                         order_digest=digest([first['issued'], first['mandate']]), final=child.session.checksum))
    require(initial == runner.snapshot()['sha256'], 'parent mutated')
    return rows


def conflicts(trials):
    """Contradictory endings of one recording, as (reason, checksum, members).

    Session.checksum covers the opening and every frame, so equal checksums are
    the same finished session. It has one stop, one ending per seat and one kind
    of ending overall. Different actions may share it, and seats may win and lose.
    Trials without a checksum prove nothing here. A None stop is not compared.
    """
    sessions = defaultdict(list)
    for t in trials:
        if fingerprint(t.get('final')):
            sessions[t['final']].append(t)
    found = []
    for final, batch in sessions.items():
        seats = defaultdict(set)
        for t in batch:
            seats[t['seat']].add(t['target'])
        kinds = {'decided' if t['target'] in ('win', 'loss') else t['target'] for t in batch}
        if any(len(v) > 1 for v in seats.values()):
            found.append(('different-result-for-one-seat', final, batch))
        elif len(kinds) > 1:
            found.append(('different-kind-of-ending', final, batch))
        if len({t['stop'] for t in batch if t.get('stop') is not None}) > 1:
            found.append(('different-stop', final, batch))
    return found


def consistent(trials):
    """Refuse every group involved. No side of a contradiction can be trusted."""
    found = conflicts(trials)
    if found:
        reason, final, batch = found[0]
        seen = ', '.join(sorted({f"seat {t['seat']} action {t.get('action')} {t['target']}@{t.get('stop')}"
                                 for t in batch}))
        require(False, f'contradictory terminal evidence/{reason}/{final[:12]}: {seen}')


def paired_labels(rows):
    """Use only complete paired sets; report discarded uncertainty separately."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['start'], row['seat']].append(row)
    require(groups, 'no counterfactuals')
    consistent(rows)
    labels, reports = [], []
    for (start, seat), batch in groups.items():
        keys = ('parent', 'tick', 'family', 'seed', 'split', 'x', 'state', 'mask', 'continuation',
                'source', 'expert', 'suggested')
        require(len({digest([r[k] for k in keys]) for r in batch}) == 1, 'incomparable branches')
        require(len(batch) >= 2 and len({r['action'] for r in batch}) == len(batch)
                and len({r['match'] for r in batch}) == len(batch)
                and len({r['order_digest'] for r in batch}) == len(batch),
                'duplicated or missing alternative')
        for r in batch:
            a = r['action']
            require(type(a) is int and 0 <= a < len(r['mask']) and r['mask'][a] and
                    terminal(r['target']) == r['score'] and fingerprint(r['final']),
                    'invalid branch label')
        censored = any(r['score'] is None for r in batch)
        reports.append(dict(start=start, seat=seat, censored=censored,
                            bounds={str(r['action']): list(bounds(r['target'])) for r in batch}))
        if not censored:
            labels.extend(dict(r, weight=1/len(batch)) for r in batch)
    return labels, reports


def regret(rows, scorer):
    labels, reports = paired_labels(rows)
    by_start = defaultdict(list)
    for r in labels:
        by_start[r['start'], r['seat']].append(r)
    losses = []
    for batch in by_start.values():
        scores = scorer.infer(batch[0]['x'], batch[0]['mask'], state=batch[0]['state'])['q']
        best = max(batch, key=lambda r: (scores[r['action']], -r['action']))
        losses.append(max(r['score'] for r in batch)-best['score'])
    return dict(starts=len(reports), resolved=len(losses), mean_sample_regret=fmean(losses) if losses else None)
