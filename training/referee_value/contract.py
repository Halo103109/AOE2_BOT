"""Reader for one immutable aoe2.referee package, v1 or v2.

The data side owns the contract: manifest, labels and frames are checked by the code that wrote
them. This module turns accepted frames into arrays. Model inputs are built from a whitelist:
values, mask, grid, grid_mask and the declared context fields. Everything else in a frame is
identity or bookkeeping and stays in `meta`.

There are two entries. The formal one takes purpose=data only. The synthetic one takes
purpose=fixture only, from the pinned engine's public scenes or the invented package in fixture.py.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import re

import numpy as np

from training.loop.protocol import digest, encode, require
from training.loop.splits import PARTITIONS as SPLITS
from training.referee_data import package, schema

from . import fixture

SCHEMA, GRID, HORIZONS, SEALED = schema.SCHEMA, schema.GRID, schema.WINDOWS_S, schema.SEALED
PROFILES = (*package.REGISTERED, fixture.PROFILE)
NATURAL = ('win', 'draw', 'loss')
OPEN = tuple(s for s in SPLITS if s != SEALED)
# What a model must share with a package. Policies are context and are judged per frame.
SHARED_IDENTITY = ('schema', 'feature_schema', 'input_schema', 'feature_names', 'grid_channels', 'engine', 'rule',
                   'producer')

# Context categories the model may use.
SHARED = ('map.width', 'map.height', 'rules.fingerprint', 'rules.hz', 'rules.limit_s', 'rules.victory',
          'rules.at_time_limit')
OWN = ('civ', 'age', 'stock', 'population_cap', 'techs', 'controller.type', 'controller.version')
CHANGE = frozenset(('rate', 'trend', 'delta', 'change', 'growth', 'slope', 'history'))
WINDOW = re.compile(r'(?<![0-9])(60|300|600)_?(?:s|sec|seconds)?(?![0-9a-z])')


def words(name):
    return [w for w in re.split(r'[^a-z0-9]+', name.lower()) if w]


@lru_cache(maxsize=4096)
def window(name):
    """Seconds of real past behind a trend feature, None for a snapshot one."""
    found = {int(n) for n in WINDOW.findall(name.lower())}
    require(len(found) <= 1, f'feature mixes time windows: {name}')
    require(found or not CHANGE.intersection(words(name)), f'trend without a 60/300/600 s window: {name}')
    return found.pop() if found else None


def _once(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), 'duplicate JSON key')
    return out


def _constant(token):
    raise ValueError(f'non-finite number: {token}')


def decode(raw):
    return json.loads(raw, object_pairs_hook=_once, parse_constant=_constant)


@dataclass(frozen=True)
class Manifest:
    id: str
    raw: dict           # accepted by package.manifest
    names: tuple
    channels: tuple
    salt: str
    seal: str | None
    matches: dict       # match_id -> its manifest record
    identities: frozenset
    synthetic: bool

    def identity(self):
        return {k: self.raw[k] for k in SHARED_IDENTITY}


UNIQUE = ('match_id', 'recording', 'session', 'world')


def manifest(folder, *, synthetic=False):
    """Checked metadata of one package. It opens no frame or label file."""
    m = package.manifest(folder, **(dict(purposes=('fixture',), profiles=PROFILES)
                                    if synthetic else dict(purposes=('data',))))
    return Manifest(m['package'], m, tuple(m['feature_names']), tuple(m['grid_channels']), m['split_salt'], m['seal'],
                    {r['match_id']: r for r in m['matches']},
                    frozenset(r[k] for r in m['matches'] for k in (*UNIQUE, 'family', 'opening')), synthetic)


@dataclass(frozen=True)
class Fields:
    """Context categories a plan admits, chosen from the registered ones."""
    shared: tuple = SHARED
    own: tuple = OWN

    def __post_init__(self):
        for group, known in ((self.shared, SHARED), (self.own, OWN)):
            require(isinstance(group, tuple) and len(set(group)) == len(group) and set(group) <= set(known),
                    'forbidden or repeated context category')


def _leaves(value, prefix=''):
    """Nested settings as dotted categories. Lists and numbers are kept as exact text."""
    out = {}
    for k, v in value.items():
        if isinstance(v, dict):
            out.update(_leaves(v, prefix+k+'.'))
        else:
            out[prefix+k] = v if isinstance(v, str) else encode(v).decode()
    return out


def _context(raw, fields, identities):
    shared = _leaves({k: v for k, v in raw.items() if k != 'players'})
    own = [_leaves({k: v for k, v in p.items() if k != 'side'}) for p in raw['players']]
    for group, allowed in ((shared, fields.shared), *((p, fields.own) for p in own)):
        extra = set(group) - set(allowed)
        require(not extra, 'undeclared context category: '+', '.join(sorted(extra)))
        for k, v in group.items():
            require(v not in identities, f'context carries a match identity: {k}')
    return shared, own


def _array(value, what):
    a = np.array(value).astype(np.float32)
    require(bool(np.isfinite(a).all()), f'{what} is not finite')
    return a


def frame(m, raw, fields=Fields()):
    """Split one accepted frame into (inputs, meta). Inputs hold no identity, time or sample reason."""
    shared, own = _context(raw['context'], fields, m.identities)
    inputs = {k: np.stack([_array(r[k], k) for r in raw['players']]) for k in ('values', 'mask', 'grid', 'grid_mask')}
    inputs.update(mask=inputs['mask'] > 0, grid_mask=inputs['grid_mask'] > 0, shared=shared, own=own)
    meta = dict(match=raw['match_id'], family=raw['family'], split=raw['split'], tick=raw['tick'], hz=raw['hz'],
                reason=raw['sample_reason'], sides=tuple(r['side'] for r in raw['players']))
    return inputs, meta


@dataclass
class Examples:
    """One row per frame, in the player order of the file. target is player 0's."""
    manifest: Manifest
    fields: Fields
    values: np.ndarray      # N,2,F
    mask: np.ndarray
    grid: np.ndarray        # N,2,C,12,12
    grid_mask: np.ndarray
    shared: list
    own: list
    target: np.ndarray      # index in NATURAL, -1 unresolved
    meta: list
    coverage: dict

    def __len__(self):
        return len(self.meta)

    def take(self, keep):
        i = np.flatnonzero(keep)
        return Examples(self.manifest, self.fields, self.values[i], self.mask[i], self.grid[i],
                        self.grid_mask[i], [self.shared[k] for k in i], [self.own[k] for k in i],
                        self.target[i], [self.meta[k] for k in i], self.coverage)

    def split(self, name):
        return self.take(np.array([r['split'] == name for r in self.meta], bool))

    def natural(self):
        return self.take(self.target >= 0)

    def swapped(self):
        """The same frames with the two players in the other order."""
        t = self.target
        return Examples(self.manifest, self.fields, self.values[:, ::-1].copy(), self.mask[:, ::-1].copy(),
                        self.grid[:, ::-1].copy(), self.grid_mask[:, ::-1].copy(), self.shared,
                        [p[::-1] for p in self.own], np.where(t < 0, t, 2-t),
                        [dict(r, sides=r['sides'][::-1]) for r in self.meta], self.coverage)


def weights(meta):
    """Every opening family counts once, then its matches, then their frames. Sums to one."""
    frames = Counter(r['match'] for r in meta)
    matches = defaultdict(set)
    for r in meta:
        matches[r['family']].add(r['match'])
    return np.array([1/(len(matches)*len(matches[r['family']])*frames[r['match']]) for r in meta], float)


PHASES = ((600, '00-10min'), (1200, '10-20min'), (2100, '20-35min'), (None, '35min+'))


def scheduled(row):
    """Taken at the opening or a fixed game minute. Other frames were picked after a later event was known."""
    return bool({'opening', 'minute'}.intersection(row['reason'].split('+')))


def phase(row):
    seconds = row['tick']/row['hz']
    return next(name for end, name in PHASES if end is None or seconds < end)


def unresolved_rate(rows):
    """Family-weighted unresolved share of (family, match, outcome) rows, invalid ones excluded."""
    groups = defaultdict(list)
    for family, outcome in rows:
        if outcome != 'invalid':
            groups[family].append(outcome == 'unresolved')
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else None


def _coverage(m, wanted, labels, meta, dropped):
    out = {}
    for split in wanted:
        keys = [k for k, r in m.matches.items() if r['split'] == split]
        family = {k: m.matches[k]['family'] for k in keys}
        ends = {k: next(iter(labels[k].values()))['outcome'] for k in keys}
        ends = {k: 'decided' if v in ('win', 'loss') else v for k, v in ends.items()}
        rows = [r for r in meta if r['split'] == split]
        phases = {}
        for _, name in PHASES:
            seen = {r['match'] for r in rows if phase(r) == name}
            phases[name] = dict(matches=len(seen), unresolved=unresolved_rate([(family[k], ends[k]) for k in seen]))
        out[split] = dict(
            families=len({family[k] for k in keys}), matches=len(keys), frames=len(rows),
            natural_families=len({family[k] for k in keys if ends[k] in ('decided', 'draw')}),
            draw_families=len({family[k] for k in keys if ends[k] == 'draw'}),
            outcomes={k: sum(v == k for v in ends.values()) for k in ('decided', 'draw', 'unresolved', 'invalid')},
            unresolved=unresolved_rate([(family[k], v) for k, v in ends.items()]),
            phases=phases, dropped=dict(dropped[split]))
    return out


def _check_relative(names, values, mask):
    """relative.X must be this row's X minus the other row's, so swapping rows is a true swap."""
    where = {n: i for i, n in enumerate(names)}
    for n, i in where.items():
        j = where.get(n.replace('relative.', '', 1)) if 'relative.' in n else None
        if j is None:
            continue
        own, other = values[:, :, j].astype(float), values[:, ::-1, j].astype(float)
        both = mask[:, :, j] & mask[:, ::-1, j]
        near = np.abs(own-other-values[:, :, i]) <= 1.e-3+1.e-5*np.maximum(np.abs(own), np.abs(other))
        require(bool((mask[:, :, i] <= both).all()) and bool(near[mask[:, :, i]].all()),
                f'relative feature disagrees with the two rows: {n}')


def load(folder, splits=OPEN, *, fields=Fields(), synthetic=False, registry=None, receipt=None):
    """Read the named splits of an open package, or a sealed one with a receipt from its own registry."""
    wanted = tuple(splits)
    require(wanted and len(set(wanted)) == len(wanted) and set(wanted) <= set(SPLITS), 'unknown split')
    m = manifest(folder, synthetic=synthetic)
    # Everything up to here came from the manifest. A refusal below still leaves both row files unopened.
    if m.seal is not None or SEALED in wanted:
        require(m.seal is not None and wanted == (SEALED,) and registry is not None and receipt is not None,
                'final holdout is sealed')
        registry.open(m.raw, receipt)
    labels = package.labels(folder, m.raw)
    dropped = defaultdict(Counter)
    columns = {k: [] for k in ('values', 'mask', 'grid', 'grid_mask', 'shared', 'own')}
    target, meta = [], []
    for raw in package.frames(folder, m.raw, labels, package.profile_of(m.raw, PROFILES)):
        split = raw['split']
        if split not in wanted:
            continue
        inputs, row = frame(m, raw, fields)
        first = labels[row['match']][row['sides'][0]]
        if first['outcome'] == 'invalid' or row['tick'] == first['end_tick']:
            dropped[split]['invalid' if first['outcome'] == 'invalid' else 'terminal'] += 1
            continue
        for k, column in columns.items():
            column.append(inputs[k])
        target.append(NATURAL.index(first['outcome']) if first['outcome'] in NATURAL else -1)
        meta.append(row)
    require(meta, 'no usable frame in the requested splits')
    coverage = dict(splits=_coverage(m, wanted, labels, meta, dropped))
    arrays = {k: np.stack(columns[k]) for k in ('values', 'mask', 'grid', 'grid_mask')}
    _check_relative(m.names, arrays['values'], arrays['mask'])
    return Examples(m, fields, **arrays, shared=columns['shared'], own=columns['own'],
                    target=np.array(target, np.int64), meta=meta, coverage=coverage)


def content_id(examples):
    """Identity of the exact tensors, order and targets a fit will see."""
    h = sha256(digest([examples.manifest.id, [[r['match'], r['tick'], str(r['sides'])] for r in examples.meta],
                       examples.shared, examples.own]).encode())
    for a in (examples.values, examples.mask, examples.grid, examples.grid_mask, examples.target):
        h.update(str(a.shape).encode()+np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
