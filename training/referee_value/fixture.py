"""A public, deterministic package with invented numbers. It says nothing about real matches."""
from __future__ import annotations

import gzip
from hashlib import sha256
from pathlib import Path
from random import Random

from training.loop.protocol import digest, encode
from training.loop.splits import RESERVED_SEEDS, partition

from .contract import FILES, GRID, HORIZONS, LAYOUT, SCHEMA

HZ = 20
SALT = 'referee-value-fixture'
STOCK = ('clock.elapsed', *(f'stock.{r}' for r in ('food', 'wood', 'gold', 'stone')), 'population.used',
         'population.limit', 'age.current', 'tech.completed', 'unit.worker.count', 'unit.military.count',
         'unit.military.surviving_value', 'unit.siege.count', 'unit.siege.surviving_value',
         'structure.town_center.count', 'structure.town_center.hp', 'structure.production.count',
         'structure.production.hp', 'asset.price', 'ledger.delivered.food', 'ledger.paid.food',
         'ledger.refunded.food', 'finished.military.count', 'lost.military.price', 'control.exclusive_cells')
MOVING = ('asset.price', 'ledger.delivered.food', 'unit.military.surviving_value')
NAMES = (*STOCK, *(f'relative.{k}' for k in MOVING),
         *(f'per_s_{h}.{kind}{k}' for h in HORIZONS for kind in ('', 'relative.') for k in MOVING))
CHANNELS = ('military.count', 'structure.count', 'worker.count')
ANALYSIS = dict(growth='per_s_300.asset.price', collapse='per_s_60.unit.military.surviving_value')


def _stock(rng, minute, strength):
    army = round(max(0., 40*minute*strength + rng.uniform(-60, 60)), 3)
    workers = 6 + min(90, round(2.2*minute*(.6+.4*strength)))
    got = round(380*minute*(.5+.5*strength), 3)
    row = (60*minute, *(round(rng.uniform(50, 400), 3) for _ in range(3)), 100, workers+army//60,
           min(200, 10+5*minute), min(4, 1+minute//10), minute//3, workers, army//60, army, 0, 0, 1, 2400,
           minute//4, 1200*(minute//4), round(50*workers+army, 3), got, round(.9*got, 3), 0, army//50,
           round(.3*army, 3), round(min(1., .5*strength), 3))
    return dict(zip(STOCK, row, strict=True))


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


def _context(controllers):
    return dict(map=dict(width=48, height=48),
                rules=dict(fingerprint='invented', hz=HZ, limit_s=1800., victory='conquest', at_time_limit='timeout'),
                players=[dict(side=i, civ='generic', age=1, stock=[200, 200, 100, 100], population_cap=200, techs=[],
                              controller=dict(type='fixed', version=v)) for i, v in enumerate(controllers, 1)])


def frames(match, family, split, rng, strengths, minutes, controllers):
    past, ones = [], [[[1]*GRID for _ in range(GRID)] for _ in CHANNELS]
    for minute in range(minutes+1):
        now = [_stock(rng, minute, s) for s in strengths]
        past.append(now)
        rows = []
        for i in (0, 1):
            values = [*now[i].values(), *(round(now[i][k]-now[1-i][k], 6) for k in MOVING)]
            mask = [1]*len(values)
            for h in HORIZONS:
                known = minute*60 >= h
                rate = [[(now[p][k]-past[minute-h//60][p][k])/h if known else 0 for k in MOVING] for p in (i, 1-i)]
                values += [round(v, 6) for v in (*rate[0], *(a-b for a, b in zip(*rate)))]
                mask += [int(known)]*2*len(MOVING)
            rows.append(dict(side=i+1, values=values, mask=mask, grid=_grid(rng, i), grid_mask=ones))
        yield dict(match_id=match, family=family, split=split, tick=minute*60*HZ, hz=HZ,
                   sample_reason='minute' if minute else 'opening', players=rows, context=_context(controllers))


def openings(sizes):
    """The first opening seeds that the project's own partition rule sends to each split."""
    left, seed = dict(sizes), 0
    while any(left.values()):
        split = partition(f'opening-{seed}', SALT)
        if seed not in RESERVED_SEEDS and left.get(split):
            left[split] -= 1
            yield split, sizes[split]-left[split]-1, f'opening-{seed}'
        seed += 1


def build(sizes, *, minutes=11, seed=0):
    """(manifest without file digests, frames, labels). Two seat-swapped matches per family."""
    rng = Random(seed)
    matches, rows, labels = [], [], []
    for split, n, family in openings(sizes):
        for reverse in (0, 1):
            name = f'{family}-{"ba" if reverse else "ab"}'
            match = digest(['match', name])
            strengths = [rng.uniform(.4, 1.6), rng.uniform(.4, 1.6)]
            part = list(frames(match, family, split, rng, strengths, minutes, ['alpha', 'beta'][::1-2*reverse]))
            gap = strengths[0]-strengths[1]+rng.gauss(0, .3)
            ends, reason = (('win', 'loss') if gap > 0 else ('loss', 'win')), 'conquest'
            if n % 9 == 5:
                ends, reason = ('draw', 'draw'), 'conquest'
            elif n % 11 == 7 and reverse:
                ends, reason = ('unresolved', 'unresolved'), 'time_limit'
            labels.extend(dict(match_id=match, perspective=side, outcome=outcome, reason=reason,
                               end_tick=(minutes+2)*60*HZ, evidence=dict(world=digest(['world', name])))
                          for side, outcome in zip((1, 2), ends))
            matches.append(dict(match_id=match, family=family, split=split, opening=digest(['opening', family]),
                                frames=len(part), **{k: digest([k, name]) for k in ('recording', 'session', 'world')}))
            rows.extend(part)
    head = dict(schema=SCHEMA, feature_schema='synthetic.fixture.v1', feature_names=list(NAMES),
                windows_s=list(HORIZONS), grid_size=GRID, grid_channels=list(CHANNELS), grid_layout=LAYOUT,
                purpose='fixture', split_salt=SALT, engine='synthetic', rule='synthetic', controller='synthetic',
                producer='referee_value.fixture', matches=matches)
    return head, rows, labels


def write(folder, head, rows, labels):
    """Publish into a new folder. Rows may already be encoded bytes."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    files = {}
    for (kind, name), items in zip(FILES.items(), (rows, labels)):
        with open(folder/name, 'xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0,
                                                           compresslevel=3) as f:
            for r in items:
                f.write((r if isinstance(r, bytes) else encode(r))+b'\n')
        files[kind] = dict(name=name, records=len(items), sha256=sha256((folder/name).read_bytes()).hexdigest())
    families = [dict(family=f, split=s) for f, s in sorted({(m['family'], m['split']) for m in head['matches']})]
    body = dict(dict(families=families), **head, files=files)
    (folder/'manifest.json').write_bytes(encode(dict(body, package=digest(body))))
    return folder
