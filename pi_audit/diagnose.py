"""Score two frozen actors on the SAME legal options, then audit the logged actions separately."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, groupby
from statistics import fmean

from pi_match import contract as c
from training.loop import actions, observation, predict, response
from training.loop.protocol import digest, require

from . import verified


def _policy(actor, state, mask):
    # Exactly StructuredScorer.many's policy path, one row on CPU. Skip the V/Q heads.
    import torch
    with torch.inference_mode():
        logits = actor.net([dict(state=state, mask=mask)], phase='clone')['logits']
        pi = logits.softmax(-1)[0].tolist()
    choice = predict.policy_choice(dict(pi=pi), mask)
    ranked = sorted(state['choices'], key=pi.__getitem__, reverse=True)
    second = ranked[1] if len(ranked) > 1 else None
    return pi, dict(top1=choice, confidence=pi[choice], runner_up=second,
                    margin=None if second is None else pi[choice]-pi[second])


def _point(row, arm, actors, cache):
    state, mask = row['state'], row['mask']
    key = digest([state, mask, row['x']])
    if key not in cache:
        cache[key] = {k: _policy(actors[k], state, mask) for k in ('warm', 'cold')}
    scores = cache[key]
    if arm != 'base':
        require(scores[arm][0] == row['outputs']['pi'] and scores[arm][1]['top1'] == row['suggested'],
                'deployed policy probabilities or action not reproduced')
    warm, cold = scores['warm'][0], scores['cold'][0]
    now, intent = response.alternatives(row), response.intents(row)
    return dict(tick=row['tick'], view=key, legal=state['choices'], blocked=row['blocked'],
                actual=row['suggested'], waiting=row['waiting'], now=now, intent=intent,
                warm=scores['warm'][1], cold=scores['cold'][1],
                tv=sum(abs(a-b) for a, b in zip(warm, cold, strict=True))/2,
                distributions=digest([warm, cold]))


def _stats(points):
    values = list(points)

    def line(p, arm):
        return actions.ACTIONS[p[arm]['top1']][0].removesuffix('_full')

    out = dict(n=len(values), top1_different=sum(p['warm']['top1'] != p['cold']['top1'] for p in values),
               production_different=sum(line(p, 'warm') != line(p, 'cold') for p in values),
               probabilities_different=sum(p['tv'] > 0 for p in values),
               mean_tv=fmean(p['tv'] for p in values) if values else None)
    for arm in ('warm', 'cold'):
        predictions = [p[arm] for p in values]
        margins = [s['margin'] for s in predictions if s['margin'] is not None]
        out[arm] = dict(top1=Counter(str(s['top1']) for s in predictions),
                        immediate_counter=sum(p[arm]['top1'] in p['now'][1:] for p in values),
                        counter_including_wait=sum(p[arm]['top1'] in p['intent'][1:] for p in values),
                        mean_confidence=fmean(s['confidence'] for s in predictions) if predictions else None,
                        mean_margin=fmean(margins) if margins else None,
                        min_margin=min(margins, default=None), ties=margins.count(0.))
    return out


def _example(point):
    if point is None:
        return None
    return {k: point[k] for k in ('tick', 'legal', 'actual', 'waiting', 'now', 'intent', 'warm', 'cold', 'tv')}


def _menus(points):
    multi = [p for p in points if len(p['legal']) > 1]
    first = next((p for p in points if p['warm']['top1'] != p['cold']['top1']), None)
    # The posture controls are disabled for this study. Count the production slots separately.
    blocked = {prod: Counter(p['blocked'][str(i)] for p in points if i not in p['legal'])
               for i, prod in enumerate(actions.PRODUCTION)}
    return dict(legal_counts=Counter(str(len(p['legal'])) for p in points),
                offered=Counter(str(i) for p in points for i in p['legal']), blocked_production=blocked,
                singleton=len(points)-len(multi), multi=_stats(multi),
                screen_switch_now=_stats(p for p in points if p['now']),
                screen_switch_including_wait=_stats(p for p in points if p['intent']),
                all=_stats(points), first_disagreement=_example(first),
                largest_multi_tv=_example(max(multi, key=lambda p: p['tv'], default=None)),
                score_trace=digest([[p['tick'], p['view'], p['distributions']] for p in points]))


def _spend(paid, start, stop):
    selected = [j for j in paid if start <= j['paid'] < stop]
    return dict(items=Counter(j['verb']+'/'+j['item'] for j in selected),
                cost=[sum(j['cost'][i] for j in selected) for i in range(4)])


def _visible(row):
    # A short, interpretable last pre-action observation on the common clock.
    features = dict(zip(observation.FIELDS, row['x'][-len(observation.FIELDS):], strict=True))
    return dict(tick=row['tick'], **{name: round(features[name]*scale) for name, scale in
                [('workers', 100), ('army', 60), ('visible_army', 60), ('home_pressure', 20)]})


def _paid_switches(lines):
    # An upgrade within a line (e.g. archer to crossbowman) is not a switch.
    baskets = ['+'.join(sorted({response._line(j) for j in batch}))
               for _, batch in groupby(lines, key=lambda j: j['paid'])]
    return Counter(a+'>'+b for a, b in zip(baskets, baskets[1:]) if a != b)


def _actual(summary, evidence, row, trace):
    seat = summary['job']['seat']
    steps = [s for s in evidence['execution'] if s['seat'] == seat]
    jobs = [j for j in evidence['jobs'] if j['owner'] == seat]
    hz = trace[0]['hz']
    stop = round(hz*row['seconds'])
    screens = response.execution(trace, jobs, stop=stop)
    require(screens == summary['subject']['screen_response'], 'changed switch accounting')
    paid = sorted((j for j in jobs if j['paid'] is not None), key=lambda j: j['paid'])
    lines = [j for j in paid if j['verb'] == 'train' and j['item'] in actions.LINES]
    waiting = {r['id']: r['tick'] for r in trace if r['waiting']}
    linked = {j['decision'] for j in lines if j['decision'] in waiting and j['paid'] > waiting[j['decision']]}
    choices = [r['selected'][0].removesuffix('_full') for r in trace]
    changes = Counter(a+'>'+b for a, b in zip(choices, choices[1:]) if a != b)
    facts = {k: row[k] for k in ('position', 'arm', 'seconds', 'result', 'ending', 'counts', 'rejected',
                                  'paid_by_item', 'train_research_cost', 'economy', 'workers', 'military', 'losses')}
    facts.update(screen_contact=screens, production_transitions=changes,
                 waiting_beats=sum(s['waiting'] for s in steps), waiting_decisions=len(waiting),
                 waiting_with_later_linked_line_debit=len(linked),
                 paid_line_transitions=_paid_switches(lines))
    # Keep compact event indexes for cross-arm comparisons, without full orders or views.
    accepted, debits = {}, defaultdict(list)
    for step in steps:
        orders = [o for o, receipt in zip(step['issued'], step['receipts'], strict=True) if receipt['accepted']]
        if orders:
            accepted[step['tick']] = digest(orders)
    for j in paid:
        debits[j['paid']].append([j['actor'], j['verb'], j['item'], j['cost']])
    return facts, dict(hz=hz, stop=stop, paid=paid, accepted=accepted, debits=debits,
                       visible={r['tick']: _visible(r) for r in trace})


def _first(a, b, stop):
    return next((t for t in sorted(a.keys() | b.keys()) if t < stop and a.get(t) != b.get(t)), None)


def _contrast(a, b):
    """Clock-aligned observations, not a substitution of actions on different trajectories."""
    require(a['hz'] == b['hz'], 'different clocks')
    hz, stop = a['hz'], min(a['stop'], b['stop'])
    left, right = ([p for p in run['points'] if p['tick'] < stop] for run in (a, b))
    pairs = list(zip(left, right, strict=True))
    require(pairs and all(x['tick'] == y['tick'] for x, y in pairs)
            and left[0]['view'] == right[0]['view'], 'unaligned opening or common clock')
    first = {k: next((x['tick'] for x, y in pairs if x[k] != y[k]), None)
             for k in ('view', 'legal', 'actual', 'waiting')}
    first.update({k: _first(a[k], b[k], stop) for k in ('accepted', 'debits')})
    advice = next(([x, y] for x, y in pairs if x['actual'] != y['actual']), None)
    debit = first['debits']
    start = max(0, stop-120*hz)
    return dict(seconds_delta=(a['stop']-b['stop'])/hz, common_end_tick=stop,
                aligned=len(pairs), identical_inputs=sum(x['view'] == y['view'] for x, y in pairs),
                different_legal_sets=sum(x['legal'] != y['legal'] for x, y in pairs),
                left_choice_blocked_on_right=Counter(y['blocked'][str(x['actual'])] for x, y in pairs
                                                     if x['actual'] not in y['legal']),
                right_choice_blocked_on_left=Counter(x['blocked'][str(y['actual'])] for x, y in pairs
                                                     if y['actual'] not in x['legal']),
                first_difference_tick=first,
                first_advice=None if not advice else dict(same_input=advice[0]['view'] == advice[1]['view'],
                                                          sides=[_example(p) for p in advice]),
                first_debits=None if debit is None else [_spend(r['paid'], debit, debit+1) for r in (a, b)],
                last_common_observations=[run['visible'][left[-1]['tick']] for run in (a, b)],
                common_spend=[_spend(run['paid'], 0, stop) for run in (a, b)],
                trailing_start_tick=start, trailing_spend=[_spend(run['paid'], start, stop) for run in (a, b)])


def audit(root, publication, actors):
    plan, report, marker = publication
    require({name: model.sha256 for name, model in actors.items()} == c.MODELS
            and all(m.phases == {'clone'} for m in actors.values()), 'unapproved actors')
    groups = []
    for pair, batch in groupby(report['games'], key=lambda r: r['pair']):
        cache, arms, runs = {}, {}, {}
        for row in batch:
            arm = row['arm']
            require(row['position'] == 3*len(groups)+len(arms)+1 and c.ARMS[len(arms)] == arm,
                    'reordered publication')
            try:
                summary, evidence = verified.parent(root, plan, marker, row)
                trace = [r for r in evidence['decisions'] if r['seat'] == summary['job']['seat']]
                points = [_point(r, arm, actors, cache) for r in trace]
                facts, events = _actual(summary, evidence, row, trace)
            except (ValueError, KeyError, OSError, EOFError) as exc:
                reason = str(exc) if type(exc) is ValueError else type(exc).__name__
                raise ValueError(f"parent {row['position']}: {reason}") from exc
            arms[arm] = dict(actual=facts, same_menu=_menus(points))
            runs[arm] = dict(events, points=points)
            del summary, evidence, trace
        contrasts = {x+'-'+y: _contrast(runs[x], runs[y]) for x, y in combinations(c.ARMS, 2)}
        # A repeated view on both learned trajectories is still just one actor comparison.
        learned = {p['view']: p for k in ('warm', 'cold') for p in runs[k]['points']}
        base_only = {p['view']: p for p in runs['base']['points'] if p['view'] not in learned}
        groups.append(dict(pair=pair, opponent=row['opponent'], reverse=row['reverse'], hz=events['hz'],
                           distinct_inputs=len(cache), learned_inputs=_stats(learned.values()),
                           base_only_inputs=_stats(base_only.values()), arms=arms, comparisons=contrasts))
    return dict(schema='ab.pi-audit.v1', **c.FLAGS, plan=verified.PLAN, comparison=verified.COMPARISON,
                binding=report['binding'], family=plan['jobs'][0]['family'], split='dev', parents=12,
                played=0, replayed=0, trained=False, scope='one-public-family-mirrors-dependent',
                actor_inputs=['state', 'mask'], on_policy_pi='exact', pre_mask_disagreement=None,
                totals=report['natural_and_unresolved'], recorded_trace_changes=report['pairs_changed'],
                limitation='No scores for unavailable options or outcomes for unexecuted actions.',
                payment_scope=report['payment_scope'], resources=['food', 'wood', 'gold', 'stone'],
                actions={str(i): list(a) for i, a in enumerate(actions.ACTIONS)}, groups=groups)
