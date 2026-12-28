"""Referee-side measurements. Controller identities never enter the compared traces."""
from __future__ import annotations

from collections import Counter
from itertools import combinations

from training.loop import actions, predict
from training.loop.protocol import OUTCOMES, digest, recorded, require

from .contract import ARMS, FLAGS


def _lines(commands):
    return sum(o['verb'] == 'train' and o['item'] in actions.LINES for _, o in commands)


def measure(summary, evidence, behavior):
    """Keep intent, engine receipts and train/research debits on separate clocks."""
    job, subject = summary['job'], summary['subject']
    seat = job['seat']
    decisions = [r for r in evidence['decisions'] if r['seat'] == seat]
    require(decisions and len(decisions) == subject['decisions'], 'missing subject decisions')
    suggestions = []
    for row in decisions:
        choice = row['suggested']
        require(row['behavior'] == behavior and not row['forced'] and row['source'] == 'diagnostic'
                and row['probability'] == 1 and row['family'] == job['family']
                and row['match'] == summary['match'], 'other controller or forced decision')
        if behavior == 'base':
            require(row['outputs'] is None and choice == 0, 'base invoked a policy')
        else:
            require(predict.policy_choice(row['outputs'], row['mask']) == choice,
                    'suggestion differs from legal greedy action')
        suggestions.append([row['tick'], choice])

    issued, accepted, rejected = [], [], Counter()
    production = []
    for row in evidence['execution']:
        if row['seat'] != seat:
            continue
        for order, receipt in zip(row['issued'], row['receipts'], strict=True):
            require((receipt['actor'], receipt['verb']) == (order['actor'], order['verb']),
                    'wrong command receipt')
            issued.append([row['tick'], order])
            if order['verb'] in ('train', 'research'):
                production.append((row['tick'], order['actor'], order['verb'],
                                   order['item'], receipt['accepted']))
            if receipt['accepted']:
                accepted.append(issued[-1])
            else:
                rejected[str(receipt['reason'])] += 1

    # The native archive records actual queued events for train/research only.
    # Never substitute a quote, a successful command or an inventory delta.
    paid, by_item, costs = [], Counter(), [0, 0, 0, 0]
    assigned = [j for j in evidence['jobs'] if j['owner'] == seat]
    for j, order in zip(assigned, production, strict=True):
        require((j['tick'], j['actor'], j['verb'], j['item'], j['accepted']) == order,
                'production job differs from its receipt')
        if j['paid'] is None:
            require(not j['accepted'] and j['cost'] is None, 'unproven production payment')
            continue
        require(j['accepted'] and type(j['paid']) is int and j['paid'] >= j['tick']
                and len(j['cost']) == 4, 'inconsistent production debit')
        paid.append([j['paid'], j['actor'], j['item'], j['verb'], j['cost']])
        by_item[j['verb']+'/'+j['item']] += 1
        costs = [a+b for a, b in zip(costs, j['cost'], strict=True)]

    traces = dict(suggestions=suggestions, issued=issued, accepted=accepted, paid=paid)
    hashes = {k: digest(v) for k, v in traces.items()}
    require(hashes['accepted'] == subject['accepted_trace'] and hashes['paid'] == subject['paid_trace'],
            'execution or debit trace mismatch')
    outcome = recorded(summary, seat)
    require(outcome == subject['target'] and recorded(summary, job['against']) == summary['opponent']['target'],
            'unproven terminal label')
    starts = [[r['seat'], r['state'], r['mask'], r['x']] for r in evidence['decisions'] if r['tick'] == 0]
    require([s[0] for s in starts] == [1, 2], 'missing initial seat views')

    counts = dict(decisions=len(decisions), non_delegate=sum(a != 0 for _, a in suggestions),
                  changes=subject['changes'], waiting=sum(r['waiting'] for r in decisions),
                  issued=len(issued), accepted=len(accepted), rejected=sum(rejected.values()),
                  paid=len(paid), line_issued=_lines(issued), line_accepted=_lines(accepted),
                  line_paid=sum(v == 'train' and item in actions.LINES for _, _, item, v, _ in paid))
    return dict(arm=job['subject'], opponent=job['opponent'], reverse=job['reverse'], pair=job['pair'],
                opening=digest([evidence['snapshot']['body']['specification'], starts]),
                counts=counts, traces=hashes, suggested=dict(Counter(str(a) for _, a in suggestions)),
                rejected=dict(rejected), train_research_cost=costs, paid_by_item=dict(by_item),
                seconds=summary['seconds'], status=summary['status'], winners=summary['winners'],
                ending=summary['ending'], result=outcome, economy=summary['economy'],
                military=subject['military'], losses=subject['losses'], workers=subject['workers'])


def compare(plan, rows):
    """One triplet per (opening, opponent, orientation). No rate or significance estimate."""
    require(len(rows) == len(plan['jobs']) == 12, 'incomplete diagnostic')
    totals = {arm: Counter(dict.fromkeys(OUTCOMES, 0)) for arm in ARMS}
    groups = {}
    for job, row in zip(plan['jobs'], rows, strict=True):
        arm = job['subject']
        require(row['arm'] == arm and row['pair'] == job['pair'] and row['opponent'] == job['opponent']
                and row['reverse'] is job['reverse'] and row['result'] in OUTCOMES, 'wrong paired row')
        group = groups.setdefault(row['pair'], {})
        require(arm not in group, 'repeated arm')
        group[arm] = row
        totals[arm][row['result']] += 1
    pairs = []
    for key, group in groups.items():
        require(set(group) == set(ARMS) and len({r['opening'] for r in group.values()}) == 1,
                'paired arms did not share the opening')
        deltas = {}
        for left, right in combinations(ARMS, 2):
            a, b = group[left], group[right]
            deltas[left+'-'+right] = dict(
                different={k: a['traces'][k] != b['traces'][k] for k in a['traces']},
                counts={k: a['counts'][k]-b['counts'][k] for k in a['counts']},
                results=[a['result'], b['result']])
        pairs.append(dict(pair=key, opponent=group['base']['opponent'],
                          reverse=group['base']['reverse'], comparisons=deltas))
    require(len(pairs) == 4, 'missing opponent or orientation')
    changed = {contrast: {field: sum(p['comparisons'][contrast]['different'][field] for p in pairs)
                          for field in rows[0]['traces']} for contrast in pairs[0]['comparisons']}
    return dict(schema='ab.pi-match.report.v1', **FLAGS, plan=digest(plan), smoke=plan['smoke'],
                scope='software-only' if plan['smoke'] else 'one-public-family',
                payment_scope='gross-train-research-debits', natural_and_unresolved=totals,
                pairs_changed=changed, pairs=pairs, games=rows)
