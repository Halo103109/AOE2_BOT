"""Diagnostics over checked parent tapes, including decisions with no terminal credit."""
from collections import Counter
from math import log

from training.loop import actions, predict, proof
from training.loop.protocol import digest, require

from .policy import check_mask


def payments(doc, summary, alternatives):
    """Join train/research jobs to each receipt, including refills between decisions."""
    seat = summary['job']['seat']
    jobs = [j for j in doc['jobs'] if j['owner'] == seat]
    pending = iter(jobs)
    paid = []
    lines = Counter(issued=0, accepted=0, paid=0, completed=0)
    other = lines.copy()
    for row in doc['execution']:
        if row['seat'] != seat:
            continue
        keys = []
        for i, (order, receipt) in enumerate(zip(row['issued'], row['receipts'], strict=True)):
            if order['verb'] not in ('train', 'research'):
                continue
            j = next(pending, None)
            require(j and j['tick'] == row['tick'] and j['order'] == i and j['decision'] == row['decision']
                    and j['accepted'] is receipt['accepted'] and j['reason'] == receipt['reason']
                    and all(j[k] == order[k] for k in ('verb', 'actor', 'item')), 'unmatched production receipt')
            keys.append(j['id'])
            charged = j['paid'] is not None
            require(charged == j['accepted'] and (charged or j['cost'] is None)
                    and (j['completed'] is None or charged and j['completed'] >= j['paid'])
                    and (not charged or type(j['paid']) is int and j['paid'] >= j['tick']
                         and len(j['cost']) == 4 and min(j['cost']) >= 0),
                    'unmatched production payment')
            if charged:
                paid.append([j['paid'], j['actor'], j['item'], j['verb'], j['cost']])
            if j['verb'] == 'train' and j['item'] in actions.LINES:
                require(not charged or sum(j['cost']) > 0, 'empty line payment')
                for counts in (lines, other) if j['decision'] in alternatives else (lines,):
                    counts.update(issued=1, accepted=int(receipt['accepted']), paid=int(charged),
                                  completed=int(j['completed'] is not None))
        require(keys == row['jobs'], 'wrong production job sequence')
    require(next(pending, None) is None and digest(paid) == summary['subject']['paid_trace'],
            'unbound payment evidence')
    return dict(lines=lines, non_top_lines=other, paid_jobs=len(paid))


def diagnostics(root, pool, rows, receipts, *, sample, budget):
    """Native parents.collect already verified the complete draw stream, rescore and tape."""
    actions_seen, offered, totals = Counter(), Counter(), Counter()
    per_game, starts = [], []
    for s, receipt in zip(rows, receipts, strict=True):
        budget.room()
        _, doc = proof.evidence(root, pool, s)
        job, alternatives = s['job'], set()
        for d in doc['decisions']:
            if d['seat'] != job['seat']:
                continue
            mask, a, out = d['mask'], d['action'], d['outputs']
            check_mask(mask)
            top = predict.policy_choice(out, mask)
            pi = out['pi']
            require(type(a) is int and 0 <= a < len(mask) and mask[a]
                    and (d['probability'] == pi[a] > 0 if sample else a == top and d['probability'] == 1),
                    'incorrect action propensity')
            if d['tick'] == 0:
                starts.append(dict(top=top, mass=pi[top], legal=sum(mask), selected=a))
            totals['decisions'] += 1
            if sum(mask) == 1:
                continue
            actions_seen[str(a)] += 1
            offered.update(str(i) for i, ok in enumerate(mask) if ok)
            totals.update(multi=1, top_mass=pi[top], non_top=int(a != top), confident=int(pi[top] >= .99),
                          entropy=-sum(p*log(p) for p in pi if p))
            if a != top:
                alternatives.add(d['id'])
        charges = payments(doc, s, alternatives)
        per_game.append(dict(family=job['family'], opponent=job['opponent'], reverse=job['reverse'],
                             subject=job['subject'], target=s['subject']['target'], ending=s['ending'],
                             status=s['status'], winners=s['winners'], seconds=s['seconds'],
                             accepted=receipt['accepted'], rejected=receipt['rejected'],
                             refused_lines=receipt['refused_lines'], non_top=len(alternatives),
                             economy=s['economy'], **charges))
    n = totals['multi']
    require(len(starts) == len(rows), 'missing opening decision')
    return dict(games=per_game, starts=starts, decisions=totals['decisions'], multi=n, single=totals['decisions']-n,
                offered=offered, selected=actions_seen, non_top=totals['non_top'], confident=totals['confident'],
                distinct_selected=len(actions_seen), distinct_offered=len(offered),
                mean_top=totals['top_mass']/n if n else None, mean_entropy=totals['entropy']/n if n else None,
                non_top_rate=totals['non_top']/n if n else None)


def training_comparison(samples):
    """Same initial observations and clocks. Later states can and should diverge."""
    a, b = (samples[name] for name in ('control', 'explore'))
    for left, right in zip(a['receipts'], b['receipts'], strict=True):
        require(left['opening'] == right['opening'], 'unmatched training opening or menu')
    require(a['behavior'] == b['behavior'] and a['stream'] == b['stream'], 'unmatched behavior or RNG')
    delta = {k: b['coverage'][k]-a['coverage'][k]
             if None not in (b['coverage'][k], a['coverage'][k]) else None
             for k in ('multi', 'mean_top', 'mean_entropy', 'non_top', 'non_top_rate')}
    # Only the opening is guaranteed to be the same visible state. Later
    # coverage also reflects which situations each trajectory visited.
    starts = list(zip(a['coverage']['starts'], b['coverage']['starts'], strict=True))
    require(len(starts) == 8 and all(x['legal'] == y['legal'] and x['top'] == y['top']
                                    and y['mass'] <= x['mass'] + 1.e-6 for x, y in starts),
            'temperature changed the greedy opening or increased confidence')
    return dict(delta, opening_top_mass=sum(y['mass']-x['mass'] for x, y in starts)/len(starts),
                opening_draw_changes=sum(x['selected'] != y['selected'] for x, y in starts))
