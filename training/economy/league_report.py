"""Publish a per-match ledger and recomputable comparisons from the full-match trials."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from tools import net_eco_conversion, net_eco_pairs, net_eco_series
from . import batch, league

COLUMNS = ('seed', 'players', 'status', 'winners', 'seconds', 'start', 'checksum',
           'delivered25', 'villagers25', 'loss25', 'military20', 'castle_s', 'loss_end')
CONTRASTS = ('D-C', 'D2-C', 'D-B', 'D2-B', 'C-B', 'C-C0', 'B-A')


def compact(row):
    def values(what, selector):
        frames = row['end']['players'] if what == 'end' else row['checkpoints'].get(what)
        if frames is not None:
            return [selector(frames[k]) for k in ('1', '2')]

    data = {k: row[k] for k in COLUMNS[:7]}
    data.update(
        delivered25=values('25', lambda p: sum(p['totals'].get('delivered', ()))),
        villagers25=values('25', lambda p: p['alive'].get('villager', 0)),
        loss25=values('25', lambda p: p['loss_value']),
        # Open land only. No ships or civilian production other than villagers.
        military20=values('20', lambda p: sum(p['produced'].values()) - p['produced'].get('villager', 0)),
        castle_s=values('end', lambda p: p['era_s'].get('3')),
        loss_end=values('end', lambda p: p['loss_value']))
    return [data[k] for k in COLUMNS]


def ledger(base, stage):
    rows = league.records(base, stage)
    return dict(schema='ab.eco.matches.v1', stage=stage, columns=list(COLUMNS),
                plan=batch.digest(batch.read(base/stage/'plan.json')),
                records=batch.read(base/stage/'summary.json')['hashes'],
                games=list(map(compact, rows)))


def scores(row, seat):
    if row['status'] == 'timeout':
        return 0, 1
    score = 0.5 if row['status'] == 'draw' else int(row['winners'] == [seat])
    return score, score


def contrast(rows, opponent, label):
    """Pair the same opponent and seat. Treat a timeout on either side as unknown."""
    treatment, baseline = label.split('-')
    inputs = []
    matches = defaultdict(dict)
    for row in rows:
        if opponent not in row['players']:
            continue
        seat = 2 - row['players'].index(opponent)
        arm = row['players'][seat-1]
        if arm not in (baseline, treatment):
            continue
        lo, hi = scores(row, seat)
        # Pessimistic treatment minus optimistic baseline, then the reverse.
        lower, upper = (lo, hi) if arm == treatment else (hi, lo)
        inputs.append(dict(seed=row['seed'], slot=seat, arm=arm, metrics=dict(low=lower, high=upper)))
        matches[row['seed'], seat][arm] = (lo, hi, row['checksum'])
    stats = net_eco_pairs.summarize(inputs, treatment=treatment, baseline=baseline)
    low, high = (stats['metrics'][name] for name in ('low', 'high'))
    counts = Counter()
    for group in matches.values():
        t, c = group[treatment], group[baseline]
        if t[2] == c[2]:
            counts['same_world'] += 1
        if t[0] != t[1] or c[0] != c[1]:
            counts['unresolved'] += 1
        elif t[0] > c[0]:
            counts['better'] += 1
        elif t[0] < c[0]:
            counts['worse'] += 1
        else:
            counts['same'] += 1
    return dict(n=stats['n_pairs'], seeds=stats['n_seeds'], lower=low['delta'], upper=high['delta'],
                lower_lo=low['lo'], upper_hi=high['hi'],
                **{k: counts[k] for k in ('better', 'worse', 'same', 'unresolved', 'same_world')})


def summarize(data, protocol):
    pilot, stage = protocol['pilot'], data['stage']
    if data['columns'] != list(COLUMNS) or data['plan'] != batch.digest(league.stage_plan(protocol, stage)):
        raise ValueError('ledger does not match protocol')
    rows = [dict(zip(COLUMNS, r, strict=True)) for r in data['games']]
    starts, buckets = {}, defaultdict(list)
    for job, row in zip(league.schedule(stage, pilot), rows, strict=True):
        if (any(job[k] != row[k] for k in job) or
                starts.setdefault(row['seed'], row['start']) != row['start']):
            raise ValueError('mismatched ledger game or opening')
        buckets[frozenset(row['players'])].append(row)
    table = {}
    for left, right in league.pairs(stage, pilot):
        if stage == 'mutual':
            left, right = right, left
        games = buckets[frozenset((left, right))]
        summary = net_eco_series.summarize(games, left, right)
        summary['median_seconds'] = median(r['seconds'] for r in games)
        summary['conversion'] = net_eco_conversion.summarize(games)
        table[f'{left}-{right}'] = summary
    opponents = {'common': league.COMMON, 'teachers': league.TEACHERS, 'mutual': ()}[stage]
    paired = {} if pilot else {opp: {label: contrast(rows, opp, label) for label in CONTRASTS}
                               for opp in opponents}
    return dict(schema='ab.eco.series.v1', stage=stage, ledger=batch.digest(data),
                seeds=len(starts), n=len(rows), opening_digest=batch.digest(starts),
                outcomes=dict(Counter(r['status'] for r in rows)),
                wins_by_seat={str(k): sum(r['winners'] == [k] for r in rows) for k in (1, 2)},
                pairs=table, paired=paired)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path, help='league/formal or league/pilot in the local archive')
    p.add_argument('stage', choices=league.STAGES)
    p.add_argument('dest', type=Path, help='public output directory')
    args = p.parse_args()
    protocol = batch.read(args.base/'protocol.json')
    body = ledger(args.base, args.stage)
    result = summarize(body, protocol)
    batch.save(args.dest/'league.json', protocol)
    batch.save(args.dest/f'league-{args.stage}-games.json', body)
    batch.save(args.dest/f'league-{args.stage}.json', result)
    print(args.stage, result['n'], result['outcomes'], result['ledger'])
