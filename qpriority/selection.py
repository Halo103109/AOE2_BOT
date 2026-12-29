"""Freeze a paired allocation using only the acting seat's legal menu and visible context."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import qdiagnose
import qprefix
from qprefix.plan import RESEARCH, frozen
from training.loop import actions, data, games, observation, pool, representation, response
from training.loop.protocol import digest, require

FLAGS = dict(**RESEARCH, training_eligible=False, new_updates=0, new_games=0)
LIMITS = dict(parents=8, branches=24, cpu_seconds=7200, memory_mib=8192)
VISIBLE = ('tick', 'seat', 'x', 'state', 'mask', 'expert', 'suggested')


def protocol(sheet_id=None):
    return dict(schema='ab.qpriority.protocol.v2', split='train', sheet=sheet_id or digest(frozen()),
                dependencies={m.__name__: pool._tree(Path(m.__file__).parent) for m in (qprefix, qdiagnose)},
                code=pool._tree(Path(__file__).parent), actions=actions.ACTIONS_ID,
                structured=representation.SCHEMA_ID, limits=LIMITS, cpu_cores=1,
                control='native-clock-alternatives', change='replace-one-keep-suggested',
                eligibility=['untried', 'immediate-line', 'new-payment-intent'],
                priority=['least-used-family', 'least-used-challenge', 'most-distinct-intents',
                          'most-reasons', 'fewest-original-attempts', 'registered-order'],
                cap='ceil(eligible-budget-slots/2) per family and challenge',
                execution='one-native-pair-per-start', grouping='opening-family',
                authorization='bound-plan-and-independent-batch-record',
                ranking='independent-dev-required', **FLAGS)


def budget(**values):
    require(set(values) == set(LIMITS) and all(type(n) is int and 0 < n <= LIMITS[k]
                                               for k, n in values.items()), 'invalid small-batch limits')
    require(values['branches'] >= 2 and values['cpu_seconds'] >= values['parents'],
            'insufficient budget for paired forks')
    return values


def visible(row):
    return {k: row[k] for k in VISIBLE}


def describe(row, seed, width):
    """An intention signature approximates a debit. Never consult a receipt here."""
    row = visible(row)
    data._features(row)
    for key in ('expert', 'suggested'):
        data._legal(row, key)
    require(len(row['mask']) == len(actions.ACTIONS), 'other action version')
    fixed = games._alternatives(row, width, seed)
    fields = dict(zip(observation.FIELDS, row['x'][-len(observation.FIELDS):], strict=True))
    scene = ('home-pressure' if fields['home_pressure'] > 0 else 'screens' if response.visible(row)
             else 'contact' if fields['has_contact'] else 'no-contact')
    switch = response.alternatives(row)
    items = []
    state = row['state']
    for k, (values, tags) in zip(state['choices'], state['tables']['options'], strict=True):
        require(type(k) is int and tuple(tags[:2]) == actions.ACTIONS[k], 'action descriptor mismatch')
        features = dict(zip(representation.TABLES['options'].columns, values, strict=True))
        immediate = features['immediate_line'] > 0
        waiting = features['waiting_for_site'] > 0
        require(not immediate or (not waiting and tags[3] == 'train' and tags[4] in actions.LINES),
                'inconsistent production intent')
        # A _full variant can be exactly the same order today. Ignore the mandate,
        # posture, producer id and busy-site name when predicting today's debit.
        costs = [features['cost_'+name] for name in representation.RESOURCES]
        intent = digest([costs, tags[4] if immediate else '',
                         *[features[name] for name in ('immediate_line', 'bows', 'screens', 'horses')]])
        items.append(dict(action=k, category='/'.join(actions.ACTIONS[k]), intent=intent,
                          immediate=immediate, waiting=waiting, fixed=k in fixed, counter=k in switch[1:]))
    return dict(visible=digest(row), scene=scene, fixed=fixed, menu=items)


def _offers(point):
    """Keep the anchor, test one unseen order, reuse all remaining original arms."""
    fixed = point['fixed']
    items = {o['action']: o for o in point['menu']}
    known = {items[k]['intent'] for k in fixed}
    for item in items.values():
        if item['fixed'] or not item['immediate'] or item['intent'] in known:
            continue
        for drop in fixed[1:]:
            keep = [k for k in fixed if k != drop]
            distinct = len({items[k]['intent'] for k in keep}) + 1
            reasons = ['untried', 'immediate-line', 'new-payment-intent']
            if len(known) < len(fixed):
                reasons.append('fixed-intent-collision')
            if item['counter']:
                reasons.append('visible-counter')
            if point['scene'] == 'home-pressure':
                reasons.append('home-pressure')
            if items[drop]['waiting']:
                reasons.append('replace-waiting')
            yield dict(start=point['start'], parent=point['parent'], family=point['family'],
                       choices=keep+[item['action']], challenge=item['action'], dropped=drop,
                       category=item['category'], distinct_intents=distinct, reasons=reasons)


def allocate(points, limits):
    """One start per parent. Hard ceilings can leave unused budget, even for an easy menu."""
    budget(**limits)
    options = [(p, o) for p in points for o in _offers(p)]
    width = min((len(p['fixed']) for p, _ in options), default=2)
    n = min(limits['parents'], limits['branches']//width, len({o['parent'] for _, o in options}))
    cap = (n+1)//2
    original = Counter(o['category'] for p in points for o in p['menu'] if o['fixed'])
    used, families, actions_used = set(), Counter(), Counter()
    remaining, selected = limits['branches'], []

    def rank(pair):
        p, o = pair
        return (families[o['family']], actions_used[o['category']], -o['distinct_intents'],
                -len(o['reasons']), original[o['category']], p['position'], p['tick'], o['challenge'], -o['dropped'])

    while len(selected) < n:
        eligible = [(p, o) for p, o in options if o['parent'] not in used and len(p['fixed']) <= remaining
                    and families[o['family']] < cap and actions_used[o['category']] < cap]
        if not eligible:
            break
        p, o = min(eligible, key=rank)
        selected.append(dict(o, rank=len(selected)+1, previous_family=families[o['family']],
                             original_category_attempts=original[o['category']],
                             previous_category=actions_used[o['category']]))
        used.add(o['parent'])
        families[o['family']] += 1
        actions_used[o['category']] += 1
        remaining -= len(p['fixed'])
    eligible_starts = {o['start'] for _, o in options}
    scheduled = {o['start'] for o in selected}
    skipped = {p['start']: 'budget-or-diversity' if p['start'] in eligible_starts else 'no-new-immediate-intent'
               for p in points if p['start'] not in scheduled}
    return dict(selected=selected, skipped=skipped, cap_per_family_and_challenge=cap, unused_branches=remaining,
                branches_per_policy=limits['branches']-remaining, native_branches=2*len(selected),
                cpu_seconds_per_pair=limits['cpu_seconds']//limits['parents'] if selected else 0,
                eligible_starts=len(eligible_starts))
