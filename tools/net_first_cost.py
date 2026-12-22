"""Post-game feasibility checks. No real order becomes an optimization label."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from tools import net_first_delivery as delivery, net_first_stress as stress
from tools.net_first_budget import HOUSE_WOOD, TIMES

RECORD = Path(__file__).resolve().parents[1]/'experiments/teachers/ab-net-071-opportunities.json'
INTERRUPTION = (0, 15, 30)
DELIVERY = ((1, 1), (6, 1), (6, 6), (12, 1), (12, 12))


def batches(stock, income, *, phases=stress.DEFAULT_PHASES, busy=stress.DEFAULT_BACKLOG,
            due=stress.DEFAULT_DUE):
    cases = 0
    samples, worst = defaultdict(list), None
    for outage, (period, offset) in product(INTERRUPTION, DELIVERY):
        schedule = delivery.schedules(income, period=period, offset=offset, wood_stop=outage)
        for phase, backlog, when in product(phases, busy, due):
            pair = [delivery.simulate(stock, schedule, action, phase=phase, busy=backlog,
                                      house_due=when) for action in (4, 7)]
            bow, skirm = pair
            cases += 1
            for name in ('tc_idle', 'villagers', 'followup'):
                samples[name].append(skirm[name]-bow[name])
            if when is not None:
                diff = skirm['house_delay']-bow['house_delay']
                samples['house_delay'].append(diff)
                if worst is None or diff > worst['delta']:
                    worst = dict(delta=diff, phase=phase, busy=backlog, due=when,
                                 period=period, offset=offset, wood_stop=outage,
                                 archer=bow['house_delay'], skirmisher=skirm['house_delay'])
    return dict(cases=cases, deltas={k: stress._stats(v) for k, v in samples.items()},
                worst_house_delay=worst)


def assess(record=RECORD):
    data = record.read_bytes()
    games = []
    for match in json.loads(data)['matches']:
        first = match['first']
        costs = []
        for row in first['requests']:
            reasons = set(row['blockers'])
            if 'reserve' not in reasons or reasons-{'reserve', 'unsampled'}:
                continue
            x = row['raw']
            continuous = stress.summarize(x)
            if not continuous['affordable']:
                raise ValueError('stock does not cover both choices')
            costs.append(dict(seconds=row['seconds'], sampled=bool(row['active']),
                              continuous=continuous,
                              batched=batches(continuous['stock'], continuous['income'])))
        games.append(dict(orders=len(first['requests']), low_stock=costs))
    return dict(schema='ab.first.cashflow.v1', record=sha256(data).hexdigest(),
                purpose='sensitivity only, not observed causal effects or training',
                payments={'house': HOUSE_WOOD, 'archer_s': TIMES[4], 'skirmisher_s': TIMES[7]},
                stop_s=list(INTERRUPTION), interval_first_s=list(map(list, DELIVERY)),
                games=games)
