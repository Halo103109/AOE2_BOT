"""A public, deterministic package with invented numbers. It says nothing about real matches."""
from __future__ import annotations

import gzip
from hashlib import sha256
from pathlib import Path
from random import Random

from training.loop.protocol import digest, encode

from .contract import FILES, GRID, HORIZONS, SCHEMA

HZ = 20
STOCK = ('food', 'wood', 'gold', 'stone', 'pop', 'pop_cap', 'villagers', 'military_count', 'military_value',
         'siege_count', 'siege_value', 'production_count', 'production_hp', 'tc_count', 'tc_hp', 'age', 'techs',
         'delivered', 'paid', 'completed', 'refunded', 'died_value', 'map_control')
MOVING = ('delivered', 'military_value')
NAMES = STOCK + tuple(f'{k}_{kind}_{h}s' for k in MOVING for kind in ('rate', 'rel_rate') for h in HORIZONS)
CHANNELS = ('army', 'buildings', 'economy')
ANALYSIS = dict(growth='delivered_rate_300s', collapse='military_value_rate_60s')


def _stock(rng, minute, strength):
    army = max(0., 40*minute*strength + rng.uniform(-60, 60))
    vill = 6 + min(90, 2.2*minute*(.6+.4*strength))
    got = 380*minute*(.5+.5*strength)
    row = dict(food=rng.uniform(50, 400), wood=rng.uniform(50, 400), gold=rng.uniform(0, 300), stone=100.,
               pop=vill+army/60, pop_cap=min(200., 10+5*minute), villagers=vill, military_count=army/60,
               military_value=army, siege_count=0., siege_value=0., production_count=float(minute//4),
               production_hp=1200.*(minute//4), tc_count=1., tc_hp=2400., age=float(min(4, 1+minute//10)),
               techs=float(minute//3), delivered=got, paid=.9*got, completed=.8*got, refunded=0.,
               died_value=.3*army, map_control=min(1., .5*strength))
    return {k: round(v, 3) for k, v in row.items()}


def _grid(rng, corner):
    out = []
    for _ in CHANNELS:
        cells = [[0]*GRID for _ in range(GRID)]
        for _ in range(3):
            r, c = rng.randrange(4), rng.randrange(4)
            r, c = (r, c) if corner == 0 else (GRID-1-r, GRID-1-c)
            cells[r][c] += rng.randrange(1, 5)
        out.append(cells)
    return out


def frames(match, family, split, rng, strengths, minutes, policies):
    past = []
    ones = [[[1]*GRID for _ in range(GRID)] for _ in CHANNELS]
    for minute in range(minutes+1):
        now = [_stock(rng, minute, s) for s in strengths]
        past.append(now)
        rates = {}
        for h in HORIZONS:
            if minute*60 >= h:
                old = past[minute-h//60]
                for k in MOVING:
                    for i in (0, 1):
                        rates[k, h, i] = (now[i][k]-old[i][k])/h
        rows = []
        for i in (0, 1):
            values, mask = [now[i][k] for k in STOCK], [1]*len(STOCK)
            for k in MOVING:
                for kind in ('rate', 'rel_rate'):
                    for h in HORIZONS:
                        known = (k, h, i) in rates
                        v = rates[k, h, i] - (rates[k, h, 1-i] if kind == 'rel_rate' else 0) if known else 0
                        values.append(round(v, 5))
                        mask.append(int(known))
            rows.append(dict(side=i+1, values=values, mask=mask, grid=_grid(rng, i), grid_mask=ones))
        yield dict(match_id=match, family=family, split=split, tick=minute*60*HZ, hz=HZ,
                   sample_reason='minute', players=rows,
                   context=dict(shared=dict(map='open-land', map_size='tiny', rules='standard', start='dark-age'),
                                players=[dict(civ='generic', policy=p, policy_version='v1') for p in policies]))


def build(sizes, *, minutes=11, seed=0):
    """(manifest without file digests, frames, labels). Two seat-swapped matches per family."""
    rng = Random(seed)
    records, families, rows, labels = [], {}, [], []
    for split, count in sizes.items():
        for n in range(count):
            family = f'synthetic-{split}-{n}'
            families[family] = split
            for reverse in (0, 1):
                match = f'{family}-{"ba" if reverse else "ab"}'
                strengths = [rng.uniform(.4, 1.6), rng.uniform(.4, 1.6)]
                policies = ['alpha', 'beta'][::-1 if reverse else 1]
                rows.extend(frames(match, family, split, rng, strengths, minutes, policies))
                gap = strengths[0]-strengths[1]+rng.gauss(0, .3)
                ends, reason = (('win', 'loss') if gap > 0 else ('loss', 'win')), 'conquest'
                if n % 9 == 5:
                    ends, reason = ('draw', 'draw'), 'mutual-destruction'
                elif n % 11 == 7 and reverse:
                    ends, reason = ('unresolved', 'unresolved'), 'time-limit'
                end = (minutes+2)*60*HZ
                for side, outcome in zip((1, 2), ends):
                    labels.append(dict(match_id=match, perspective=side, outcome=outcome, reason=reason,
                                       end_tick=end, evidence=digest(['end', match])))
                records.append(dict(match_id=match, family=family, split=split, recording=digest(['tape', match])))
    head = dict(schema=SCHEMA, feature_schema='synthetic.fixture.v1', feature_names=list(NAMES), grid_size=GRID,
                grid_channels=list(CHANNELS), engine='synthetic', rule='synthetic', controller='synthetic',
                producer='referee_value.fixture', synthetic=True, families=families, records=records)
    return head, rows, labels


def write(folder, head, rows, labels):
    """Publish into a new folder. Rows may already be encoded bytes."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    files = {}
    for name, items in zip(FILES, (rows, labels)):
        with open(folder/name, 'xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0,
                                                           compresslevel=3) as f:
            for r in items:
                f.write((r if isinstance(r, bytes) else encode(r))+b'\n')
        files[name] = sha256((folder/name).read_bytes()).hexdigest()
    (folder/'manifest.json').write_bytes(encode(dict(head, files=files)))
    return folder
