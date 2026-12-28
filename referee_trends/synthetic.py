"""Controlled public numbers. Only the temperature is estimated. No learned weights or real inputs."""
from __future__ import annotations

from random import Random

import numpy as np
import torch

from training.loop.protocol import digest, require
from training.referee_data import sampling, schema
from training.referee_value import contract, evaluate, fixture, inputs, model

# Signs of the static food gap, population change and economic/military change,
# then the invented outcome index. Each family has a second, reversed match.
CASES = ((1, 1, 1, 0), (-1, 1, 1, 0), (1, -1, 1, 0), (1, -1, -1, 2),
         (-1, -1, -1, 2), (-1, -1, 1, 1), (1, 1, -1, 1), (1, -1, -1, -1))
VIEWS = ('snapshot', 'population', 'economy_army', 'history')
NAMES = schema.V4.names
HZ = fixture.HZ


def _state(food, pop, economy, second):
    # At ten minutes both sides have 100 people. They had 60 and 160 at five minutes.
    remaining = (600-second)/300
    values = {'clock.elapsed': second, 'clock.remaining': fixture.LIMIT_S-second,
              'stock.food': 350+food*25, 'population.used': 100-(40 if pop > 0 else -60)*min(1, remaining),
              'asset.price': 4000-200*economy*remaining,
              'unit.military.surviving_value': 600-80*economy*remaining}
    return [values.get(k) for k in schema.NAMES]


def _example(family, split, signs):
    history = []
    for second in range(0, 601, 60):
        now = {i: _state(*(x*sign for x in signs), second) for i, sign in ((1, 1), (2, -1))}
        history.append((second*HZ, now))
    plane = [[0]*schema.GRID for _ in range(schema.GRID)]
    missing = [plane for _ in schema.GRID_CHANNELS]
    players = []
    for i in (1, 2):
        for tick, current in history:
            values, mask = sampling.features(current[i], current[3-i], history[:tick//(60*HZ)],
                                             i, 3-i, tick, HZ)
            for w in schema.WINDOWS_S:
                col = NAMES.index(f'per_s_{w}.population.used')
                require(mask[col] == int(tick >= w*HZ) and (mask[col] or values[col] == 0),
                        'missing history became a measurement')
        rate = values[NAMES.index('per_s_300.population.used')]*60
        require(abs(rate-(8 if signs[1]*(3-2*i) > 0 else -12)) <= 0.000031, 'population units')
        players.append(dict(side=i, values=values, mask=mask, grid=missing, grid_mask=missing))
    frame = dict(match_id=digest([family, 0]), split=split, family=family, players=players,
                 tick=tick, hz=HZ, sample_reason='minute', context=fixture._context(['alpha', 'beta']))
    schema.check_frame(frame, schema.V4)
    return frame


def examples():
    """At the same fixed pre-terminal minute in each match. No package or production provenance."""
    fields = contract.Fields()
    manifest = contract.Manifest(digest(CASES), {'purpose': 'fixture'}, NAMES, schema.V4.channels,
                                 fixture.SALT, None, {}, frozenset(), True)
    columns, meta, target = [], [], []
    for split, n, family in fixture.openings(dict.fromkeys(contract.OPEN, len(CASES))):
        food, pop, economy, y = CASES[n]
        # Each family gets its own magnitudes, shared only by its two mirrored matches.
        rng = Random(family)
        frame = _example(family, split, (food*rng.uniform(.4, 1.6), pop, economy*rng.uniform(.4, 1.6)))
        for reverse, state in enumerate((frame, schema.swapped(frame))):
            row, key = contract.frame(manifest, dict(state, match_id=digest([family, reverse])), fields)
            columns.append(row)
            meta.append(key)
            target.append(2-y if reverse and y >= 0 else y)
    arrays = {k: np.stack([r[k] for r in columns]) for k in ('values', 'mask', 'grid', 'grid_mask')}
    return contract.Examples(manifest, fields, **arrays, shared=[r['shared'] for r in columns],
                             own=[r['own'] for r in columns], target=np.array(target), meta=meta, coverage={})


def _network(spec):
    """An untrained production linear referee with fixed coefficients for the software experiment."""
    net = model.Referee(inputs.sizes(spec), architecture='linear', width=8)
    with torch.no_grad():
        net.edge.weight[0, NAMES.index('stock.food')] = .18
        net.edge.weight[0, NAMES.index('population.used')] = .25
        net.tie.bias.fill_(.3)
        for w in schema.WINDOWS_S:
            for name, weight in [('population.used', .20), ('asset.price', .12),
                                 ('unit.military.surviving_value', .12)]:
                net.edge.weight[0, NAMES.index(f'per_s_{w}.{name}')] = weight
    return net.eval()


def _forward(net, spec, part, view):
    require(part.manifest.synthetic and view in VIEWS, 'only public controls can be scored')
    view_name = 'snapshot' if view == 'snapshot' else 'history'
    if view in ('population', 'economy_army'):
        # Hide both absolute and relative rates, including masks. Static columns never change.
        spec = dict(spec, excluded=[t and (n.endswith('.population.used') != (view == 'population'))
                                    for t, n in zip(spec['trend'], spec['names'], strict=True)])
    return model.logits(net, inputs.encode(spec, part, view_name))


def compare():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _compare()
    finally:
        torch.set_num_threads(before)


def _compare():
    data = examples()
    groups = [data.split(s) for s in ('train', 'dev', 'calibration')]
    families = [{r['family'] for r in part.meta} for part in groups]
    require(sum(map(len, families)) == len(set.union(*families)), 'overlapping synthetic families')
    signatures = [{v.tobytes() for v in part.values} for part in groups]
    require(sum(map(len, signatures)) == len(set.union(*signatures)), 'duplicated synthetic inputs')
    train, dev, cal = (part.natural() for part in groups)
    spec = inputs.fit_spec(train)
    for part in (train, dev, cal):
        require(inputs.REFUSED not in inputs.support(spec, part, 'history')[0]
                and evaluate.on_schedule(part).all(), 'unmatched control support')
    net = _network(spec)
    # Swap only the growth histories at a fixed 100/100. Keep the two current snapshots,
    # all other trends, the temperature and the outcome of every row fixed.
    changed = dev.take(np.ones(len(dev), bool))
    for j, name in enumerate(NAMES):
        if name.startswith('per_s_') and name.endswith('.population.used'):
            changed.values[:, :, j] = dev.values[:, ::-1, j]
    prior = evaluate.score(np.tile(inputs.prior(train), (len(dev), 1)), dev, {}, draws=200)
    results, scores = {}, {'prior': prior}
    for view in VIEWS:
        cal_logits = _forward(net, spec, cal, view)
        temperature = evaluate.temperature(cal_logits, cal.target, cal.meta)
        require(temperature['after'] <= temperature['before'], 'calibration regressed')
        t = temperature['temperature']
        logits = _forward(net, spec, dev, view)
        pred = evaluate.probabilities(logits, t)
        reverse = evaluate.probabilities(_forward(net, spec, dev.swapped(), view), t)
        require(np.allclose(pred, reverse[:, ::-1], rtol=0, atol=1.e-10), 'asymmetric probabilities')
        altered = evaluate.probabilities(_forward(net, spec, changed, view), t)
        effect = float(np.mean(abs(pred[:, 0]-altered[:, 0])))
        require((effect > 1.e-9) == (view in ('population', 'history')), 'population ablation drift')
        scores[view] = evaluate.score(pred, dev, {}, draws=200)
        report = scores[view]
        results[view] = dict(calibration=temperature, brier=report['brier'], log_loss=report['log_loss'],
                             ece={k: v['ece'] for k, v in report['reliability'].items()},
                             mean_abs_win_shift_on_growth_swap=effect,
                             max_sum_error=float(abs(pred.sum(1)-1).max()),
                             max_swap_error=float(abs(pred-reverse[:, ::-1]).max()))
    pairs = [('snapshot', 'prior'), ('history', 'snapshot'), ('population', 'snapshot'), ('economy_army', 'snapshot'),
             ('history', 'economy_army')]
    contrasts = {a+'-minus-'+b: evaluate.contrast([scores[a]], [scores[b]], draws=200) for a, b in pairs}
    now = dev.values[0, :, NAMES.index('population.used')].tolist()
    rates = [round(float(r)*60, 4) for r in dev.values[0, :, NAMES.index('per_s_300.population.used')]]
    return dict(status='SOFTWARE_ONLY', synthetic=True, weights='fixed-linear', optimizer_steps=0,
                device='cpu', torch=str(torch.__version__), threads=torch.get_num_threads(),
                per_split=dict(families=len(CASES), matches=len(data)//3, scorable_matches=len(dev),
                               scorable_families=len({r['family'] for r in dev.meta}), unresolved=len(data)//3-len(dev)),
                sample_second=600, history_seconds=list(schema.WINDOWS_S), population_now=now,
                population_300s_ago=[v-5*r for v, r in zip(now, rates)], population_per_minute=rates,
                prior={k: prior[k] for k in ('brier', 'log_loss')},
                scales='train', temperature='calibration', scored='dev', metrics=results, paired=contrasts)
