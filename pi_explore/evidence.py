"""Diagnostics over checked parent tapes, including decisions with no terminal credit."""
from collections import Counter
from math import log

from training.loop import actions, predict, proof
from training.loop.protocol import digest, require
from training.loop.representation import TABLES

from .policy import check_mask


def _mandate(d, row):
    """Only a selected, visible standing order can start in a waiting state."""
    index = d['action']
    name = actions.PRODUCTION[index]
    expected = 'delegate' if not index else name if name.endswith('_full') else 'defer'
    state = d['state']
    values, tags = state['tables']['options'][state['choices'].index(index)]
    cols = TABLES['options'].columns
    waiting = values[cols.index('waiting_for_site')] > 0
    require(d['mandate'] == row['mandate'] == expected and tuple(tags[:2]) == actions.ACTIONS[index]
            and d['waiting'] is row['waiting'] is waiting
            and (not waiting or expected.endswith('_full') and not values[cols.index('immediate_line')]),
            'unbound mandate or waiting evidence')
    return expected


def payments(doc, summary, alternatives):
    """Join train/research jobs to each receipt, including refills between decisions."""
    seat = summary['job']['seat']
    decisions = {d['id']: d for d in doc['decisions'] if d['seat'] == seat}
    jobs = [j for j in doc['jobs'] if j['owner'] == seat]
    require(len({j['id'] for j in jobs}) == len(jobs), 'duplicate production job')
    pending = iter(jobs)
    paid = []
    lines = Counter(issued=0, accepted=0, paid=0, completed=0)
    other, delegated, policy = lines.copy(), lines.copy(), lines.copy()
    accepted, charged_ids, waiting, delegate_ids = set(), set(), set(), set()
    current = None
    for row in doc['execution']:
        if row['seat'] != seat:
            continue
        key = row['decision']
        if row['suggested'] is not None:
            current = decisions[key]
            mandate = _mandate(current, row)
            if mandate == 'delegate':
                delegate_ids.add(key)
            if row['waiting']:
                waiting.add(key)
        else:
            require(current is not None, 'period before decision')
            delegate = current['id'] in delegate_ids
            require(row['tick'] > current['tick'] and key == (None if delegate else current['id'])
                    and row['action'] == (None if delegate else current['action'])
                    and row['permission'] == ('delegate' if delegate else 'period'),
                    'unbound period mandate')
        owned = key is not None and key not in delegate_ids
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
                         and len(j['cost']) == 4 and all(type(n) is int and n >= 0 for n in j['cost'])),
                    'unmatched production payment')
            if charged:
                paid.append([j['paid'], j['actor'], j['item'], j['verb'], j['cost']])
            if j['verb'] == 'train' and j['item'] in actions.LINES:
                require(not charged or sum(j['cost']) > 0, 'empty line payment')
                require(not row['waiting'] and (not owned or actions.PRODUCTION[current['action']] != 'bank'
                        and (row['suggested'] is not None or current['mandate'].endswith('_full'))),
                        'line issued while waiting or deferring')
                groups = [lines, policy if owned else delegated]
                if owned:
                    if receipt['accepted']:
                        accepted.add(key)
                    if charged:
                        charged_ids.add(key)
                    if key in alternatives:
                        groups.append(other)
                for counts in groups:
                    counts.update(issued=1, accepted=int(receipt['accepted']), paid=int(charged),
                                  completed=int(j['completed'] is not None))
        require(keys == row['jobs'], 'wrong production job sequence')
    require(next(pending, None) is None and digest(paid) == summary['subject']['paid_trace'],
            'unbound payment evidence')
    paid_alternatives = charged_ids & alternatives
    return dict(lines=lines, policy_lines=policy, delegated_lines=delegated, non_top_lines=other, paid_jobs=len(paid),
                policy_accepted_decisions=len(accepted), policy_paid_decisions=len(charged_ids),
                policy_extra_payments=policy['paid']-len(charged_ids),
                waiting_decisions=len(waiting), non_top_waiting=len(waiting & alternatives),
                non_top_waiting_paid=len(waiting & paid_alternatives), non_top_delegated=len(delegate_ids & alternatives),
                non_top_accepted_decisions=len(accepted & alternatives), non_top_paid_decisions=len(paid_alternatives),
                non_top_extra_payments=other['paid']-len(paid_alternatives),
                non_top_paid_counters=sorted(decisions[k]['counter'] for k in paid_alternatives))


def diagnostics(root, pool, rows, receipts, *, sample, budget):
    """Native parents.collect already verified the complete draw stream, rescore and tape."""
    actions_seen, offered, totals, non_top_actions = Counter(), Counter(), Counter(), Counter()
    per_game, starts = [], []
    for s, receipt in zip(rows, receipts, strict=True):
        budget.room()
        _, doc = proof.evidence(root, pool, s)
        job, alternatives, choices = s['job'], set(), []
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
            choices.append(a)
            if sum(mask) == 1:
                continue
            actions_seen[str(a)] += 1
            offered.update(str(i) for i, ok in enumerate(mask) if ok)
            totals.update(multi=1, top_mass=pi[top], non_top=int(a != top), confident=int(pi[top] >= .99),
                          entropy=-sum(p*log(p) for p in pi if p))
            if a != top:
                alternatives.add(d['id'])
                non_top_actions[str(a)] += 1
        charges = payments(doc, s, alternatives)
        per_game.append(dict(family=job['family'], opponent=job['opponent'], reverse=job['reverse'],
                             subject=job['subject'], target=s['subject']['target'], ending=s['ending'],
                             status=s['status'], winners=s['winners'], seconds=s['seconds'],
                             accepted=receipt['accepted'], rejected=receipt['rejected'],
                             refused_lines=receipt['refused_lines'], non_top=len(alternatives),
                             economy=s['economy'], choices=choices, **charges))
    n = totals['multi']
    require(len(starts) == len(rows), 'missing opening decision')
    support = {}
    for key in ('policy_accepted_decisions', 'policy_paid_decisions', 'policy_extra_payments',
                'non_top', 'non_top_delegated', 'non_top_accepted_decisions', 'non_top_paid_decisions',
                'non_top_extra_payments', 'waiting_decisions', 'non_top_waiting', 'non_top_waiting_paid'):
        support[key] = dict(count=sum(g[key] for g in per_game),
                            families=len({g['family'] for g in per_game if g[key]}))
    return dict(games=per_game, starts=starts, decisions=totals['decisions'], multi=n, single=totals['decisions']-n,
                families=len({g['family'] for g in per_game}), support=support, non_top_actions=non_top_actions,
                distinct_non_top_actions=len(non_top_actions),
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
    # Decision IDs include the arm salt. Compare the same family and counter,
    # never count repeated debits or an unmatched suffix as additional draws.
    changed = Counter()
    for x, y in zip(a['coverage']['games'], b['coverage']['games'], strict=True):
        require(x['family'] == y['family'], 'unmatched training family')
        for i in y['non_top_paid_counters']:
            if i < len(x['choices']) and x['choices'][i] != y['choices'][i]:
                changed[y['family']] += 1
    return dict(delta, changed_paid_decisions=sum(changed.values()), changed_paid_families=len(changed),
                opening_top_mass=sum(y['mass']-x['mass'] for x, y in starts)/len(starts),
                opening_draw_changes=sum(x['selected'] != y['selected'] for x, y in starts))
