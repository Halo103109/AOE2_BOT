"""Reader for one immutable aoe2.referee.v1 package.

Model inputs are built from a whitelist: values, mask, grid, grid_mask and the
declared context fields. Everything else in a frame is identity or bookkeeping
and stays in `meta`. Lines of a split nobody asked for are never decoded. They
only pass through the file digest and a byte scan for match_id and split.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from training.loop.protocol import digest, encode, fingerprint, require
from training.loop.splits import PARTITIONS as SPLITS, partition

from .store import file_sha256

SCHEMA = 'aoe2.referee.v1'
GRID = 12
HORIZONS = (60, 300, 600)
NATURAL = ('win', 'draw', 'loss')
LABELS = NATURAL + ('unresolved', 'invalid')
SEALED = 'test'
OPEN = tuple(s for s in SPLITS if s != SEALED)
VERSIONS = ('engine', 'rule', 'controller', 'producer')
FILES = dict(frames='frames.jsonl.gz', labels='labels.jsonl.gz')
LAYOUT = ['channel', 'row_y', 'column_x']

# Context categories the model may use. A plan may choose others by name, but
# identity words stay forbidden wherever they appear.
SHARED = ('map.width', 'map.height', 'rules.fingerprint', 'rules.hz', 'rules.limit_s', 'rules.victory',
          'rules.at_time_limit')
OWN = ('civ', 'age', 'stock', 'population_cap', 'techs', 'controller.type', 'controller.version')
FORBIDDEN = frozenset((
    'match', 'family', 'split', 'seed', 'record', 'recording', 'hash', 'sha256', 'digest', 'outcome',
    'winner', 'result', 'reason', 'label', 'perspective', 'terminal', 'future', 'final', 'unresolved',
    'holdout', 'evidence', 'side', 'seat'))
CHANGE = frozenset(('rate', 'trend', 'delta', 'change', 'growth', 'slope', 'history'))
WINDOW = re.compile(r'(?<![0-9])(60|300|600)_?(?:s|sec|seconds)?(?![0-9a-z])')
# A result decided by the clock is unresolved, whatever the score said.
CLOCK = frozenset(('time', 'timeout', 'limit', 'score', 'truncated', 'truncation', 'horizon', 'cap', 'budget'))


def words(name):
    return [w for w in re.split(r'[^a-z0-9]+', name.lower()) if w]


@lru_cache(maxsize=4096)
def window(name):
    """Seconds of real past behind a trend feature, None for a snapshot one."""
    found = {int(n) for n in WINDOW.findall(name.lower())}
    require(len(found) <= 1, f'feature mixes time windows: {name}')
    require(found or not CHANGE.intersection(words(name)), f'trend without a 60/300/600 s window: {name}')
    return found.pop() if found else None


def _names(value, what):
    require(isinstance(value, list) and value and all(isinstance(n, str) and n.strip() for n in value)
            and len(set(value)) == len(value), f'{what} must be ordered unique names')
    for name in value:
        require(not FORBIDDEN.intersection(words(name)), f'identity or outcome used as input: {name}')
        window(name)
    return tuple(value)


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
    feature_schema: str
    names: tuple
    channels: tuple
    versions: dict
    salt: str
    matches: dict       # match_id -> its manifest record
    identities: frozenset
    files: dict
    synthetic: bool
    ignored: tuple      # manifest keys this reader does not know, never used

    def identity(self):
        """What a model must share with a package. Controllers are context, checked per frame."""
        return dict(schema=SCHEMA, feature_schema=self.feature_schema, feature_names=list(self.names),
                    grid_channels=list(self.channels),
                    **{k: self.versions[k] for k in VERSIONS if k != 'controller'})

    def splits(self):
        return {r['split'] for r in self.matches.values()}


UNIQUE = ('match_id', 'recording', 'session', 'world')


def parse_manifest(raw):
    m = decode(raw)
    require(isinstance(m, dict) and m.get('schema') == SCHEMA, 'unknown package schema')
    known = {'schema', 'feature_schema', 'feature_names', 'windows_s', 'grid_size', 'grid_channels', 'grid_layout',
             'purpose', 'split_salt', *VERSIONS, 'families', 'matches', 'files', 'package'}
    missing = known - set(m)
    require(not missing, 'manifest lacks '+', '.join(sorted(missing)))
    require(m['package'] == digest({k: v for k, v in m.items() if k != 'package'}), 'manifest digest mismatch')
    require(isinstance(m['feature_schema'], str) and m['feature_schema'].strip(), 'missing feature schema')
    require(m['grid_size'] == GRID and m['grid_layout'] == LAYOUT, 'unsupported grid size or layout')
    require(m['windows_s'] == list(HORIZONS), 'unsupported trend windows')
    require(m['purpose'] in ('data', 'fixture'), 'unknown package purpose')
    for k in VERSIONS:
        require(isinstance(m[k], (str, dict)) and m[k], f'missing {k} version')
    names, channels = _names(m['feature_names'], 'feature_names'), _names(m['grid_channels'], 'grid_channels')
    for k, name in FILES.items():
        f = m['files'].get(k)
        require(isinstance(f, dict) and f.get('name') == name and fingerprint(f.get('sha256'))
                and type(f.get('records')) is int, f'missing {k} digest')
    require(isinstance(m['matches'], list) and m['matches'], 'no recorded matches')
    matches, owners = {}, {}
    for r in m['matches']:
        require(isinstance(r, dict) and {*UNIQUE, 'family', 'split', 'opening', 'frames'} <= set(r)
                and all(isinstance(r[k], str) and r[k].strip() for k in (*UNIQUE, 'family', 'opening'))
                and type(r['frames']) is int and r['frames'] >= 0, 'incomplete match record')
        require(r['split'] == partition(r['family'], m['split_salt']), f'opening family crosses splits: {r["family"]}')
        # A renamed copy of an opening would otherwise count as independent evidence.
        require(owners.setdefault(r['opening'], r['family']) == r['family'], 'one opening under two families')
        matches[r['match_id']] = r
    for k in UNIQUE:
        require(len({r[k] for r in m['matches']}) == len(m['matches']), f'reused {k}')
    require(m['families'] == [dict(family=f, split=s) for f, s in sorted(
        {(r['family'], r['split']) for r in m['matches']})], 'family list differs from the matches')
    return Manifest(m['package'], m['feature_schema'], names, channels, {k: m[k] for k in VERSIONS},
                    m['split_salt'], matches,
                    frozenset(r[k] for r in m['matches'] for k in (*UNIQUE, 'family', 'opening')),
                    {k: m['files'][k] for k in FILES}, m['purpose'] == 'fixture',
                    tuple(sorted(set(m)-known-{'feature_units'})))


def manifest(folder):
    return parse_manifest((Path(folder)/'manifest.json').read_bytes())


@dataclass(frozen=True)
class Fields:
    """Context categories a plan admits."""
    shared: tuple = SHARED
    own: tuple = OWN

    def __post_init__(self):
        for group in (self.shared, self.own):
            require(isinstance(group, tuple) and len(set(group)) == len(group)
                    and all(isinstance(k, str) and k and not FORBIDDEN.intersection(words(k)) for k in group),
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


def _context(raw, sides, fields, identities):
    require(isinstance(raw, dict) and isinstance(raw.get('players'), list) and len(raw['players']) == 2
            and all(isinstance(p, dict) for p in raw['players']), 'context needs two player entries')
    require([p.get('side') for p in raw['players']] == sides, 'context order differs from the rows')
    shared = _leaves({k: v for k, v in raw.items() if k != 'players'})
    own = [_leaves({k: v for k, v in p.items() if k != 'side'}) for p in raw['players']]
    for group, allowed in ((shared, fields.shared), *((p, fields.own) for p in own)):
        extra = set(group) - set(allowed)
        require(not extra, 'undeclared context category: '+', '.join(sorted(extra)))
        for k, v in group.items():
            require(v not in identities, f'context carries a match identity: {k}')
    return shared, own


def _array(value, shape, what):
    try:
        a = np.array(value)
    except ValueError as e:
        raise ValueError(f'{what} is ragged') from e
    require(a.shape == shape and a.dtype.kind in 'iuf', f'{what} has a wrong shape or type')
    a = a.astype(np.float32)
    require(bool(np.isfinite(a).all()), f'{what} is not finite')
    return a


def frame(m, raw, fields=Fields()):
    """Validate one decoded frame. Returns (inputs, meta); inputs hold no identity."""
    need = {'match_id', 'family', 'split', 'tick', 'hz', 'sample_reason', 'players', 'context'}
    require(isinstance(raw, dict) and need <= set(raw), 'incomplete frame')
    key, tick, hz = raw['match_id'], raw['tick'], raw['hz']
    record = m.matches.get(key)
    require(record and (record['family'], record['split']) == (raw['family'], raw['split']),
            f'frame does not match its record: {key}')
    require(type(tick) is int and tick >= 0 and type(hz) is int and hz > 0, 'invalid frame time')
    why = raw['sample_reason']
    require(why and (isinstance(why, str) or isinstance(why, list) and all(isinstance(w, str) for w in why)),
            'missing sample reason')
    rows = raw['players']
    require(isinstance(rows, list) and len(rows) == 2, 'only 1v1 is supported')
    n, c = len(m.names), len(m.channels)
    out = {k: [] for k in ('values', 'mask', 'grid', 'grid_mask')}
    sides = []
    for r in rows:
        require(isinstance(r, dict) and set(r) == {'side', *out}, 'player row differs from the whitelist')
        require(type(r['side']) in (str, int), 'invalid side')
        sides.append(r['side'])
        for k, shape in (('values', (n,)), ('mask', (n,)), ('grid', (c, GRID, GRID)),
                         ('grid_mask', (c, GRID, GRID))):
            a = _array(r[k], shape, k)
            if k.endswith('mask'):
                require(bool(((a == 0) | (a == 1)).all()), f'{k} must be 0 or 1')
                a = a.astype(bool)
            out[k].append(a)
    require(sides[0] != sides[1], 'both rows name the same side')
    for i, name in enumerate(m.names):
        past = window(name)
        require(past is None or tick >= past*hz or not (out['mask'][0][i] or out['mask'][1][i]),
                f'trend claims more past than the match has: {name}')
    shared, own = _context(raw['context'], sides, fields, m.identities)
    inputs = {k: np.stack(v) for k, v in out.items()}
    inputs.update(shared=shared, own=own)
    meta = dict(match=key, family=raw['family'], split=raw['split'], tick=tick, hz=hz, reason=why,
                sides=tuple(sides), extra=tuple(sorted(set(raw)-need)))
    return inputs, meta


MATCH = re.compile(rb'"match_id"\s*:\s*"([^"\\]*)"')
SPLIT = re.compile(rb'"split"\s*:\s*"([^"\\]*)"')


def _scan(line, pattern, what):
    found = pattern.findall(line)
    require(len(found) == 1, f'line needs exactly one plain {what}')
    return found[0].decode('utf8')


def _lines(folder, m, kind, wanted, skipped):
    path, count = Path(folder)/FILES[kind], Counter()
    require(file_sha256(path) == m.files[kind]['sha256'], f'{kind} file differs from the manifest')
    with gzip.open(path, 'rb') as f:
        for line in f:
            key = _scan(line, MATCH, 'match_id')
            count[key] += 1
            require(key in m.matches, f'unlisted match in {kind}')
            split = m.matches[key]['split']
            if kind == 'frames':
                require(_scan(line, SPLIT, 'split') == split, f'opening family crosses splits: {key}')
            if split not in wanted:
                skipped[split] += 1
                continue
            # NumPy would silently turn a stray boolean into a number.
            require(kind != 'frames' or not re.search(rb'[:,\[]\s*(true|false)\b', line),
                    'frames hold numbers and categories only')
            yield decode(line)
    require(count.total() == m.files[kind]['records']
            and all(count[k] == (r['frames'] if kind == 'frames' else 2) for k, r in m.matches.items()),
            f'missing or extra {kind}')


def _labels(rows, m, wanted):
    out = defaultdict(dict)
    for r in rows:
        require(isinstance(r, dict) and {'match_id', 'perspective', 'outcome', 'reason', 'end_tick',
                                         'evidence'} <= set(r), 'incomplete label')
        key, side = r['match_id'], r['perspective']
        require(side not in out[key], f'duplicate label: {key}')
        require(r['outcome'] in LABELS and isinstance(r['reason'], str) and r['reason'].strip()
                and type(r['end_tick']) is int and r['end_tick'] >= 0 and r['evidence'], f'invalid label: {key}')
        require(r['outcome'] not in NATURAL or not CLOCK.intersection(words(r['reason'])),
                f'clock or score result labelled as natural: {key}')
        out[key][side] = r
    require(set(out) == {k for k, r in m.matches.items() if r['split'] in wanted}, 'match without a label')
    for key, pair in out.items():
        require(len(pair) == 2 and len({r['end_tick'] for r in pair.values()}) == 1, f'unpaired label: {key}')
        require(sorted(r['outcome'] for r in pair.values()) in (
            ['loss', 'win'], ['draw']*2, ['unresolved']*2, ['invalid']*2), f'contradictory label: {key}')
    return dict(out)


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


def phase(row):
    seconds = row['tick']/row['hz']
    return next(name for end, name in PHASES if end is None or seconds < end)


def _rate(rows):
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
            phases[name] = dict(matches=len(seen), unresolved=_rate([(family[k], ends[k]) for k in seen]))
        out[split] = dict(
            families=len({family[k] for k in keys}), matches=len(keys), frames=len(rows),
            natural_families=len({family[k] for k in keys if ends[k] in ('decided', 'draw')}),
            draw_families=len({family[k] for k in keys if ends[k] == 'draw'}),
            outcomes={k: sum(v == k for v in ends.values()) for k in ('decided', 'draw', 'unresolved', 'invalid')},
            unresolved=_rate([(family[k], v) for k, v in ends.items()]),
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


def load(folder, splits=OPEN, *, fields=Fields(), receipt=None):
    """Read the named splits. The sealed one also needs a receipt from study.open_holdout."""
    wanted = tuple(splits)
    require(wanted and len(set(wanted)) == len(wanted) and set(wanted) <= set(SPLITS), 'unknown split')
    m = manifest(folder)
    if SEALED in wanted:
        require(isinstance(receipt, dict) and receipt.get('package') == m.id and receipt.get('selection'),
                'final holdout is sealed')
    skipped, dropped = Counter(), defaultdict(Counter)
    labels = _labels(_lines(folder, m, 'labels', wanted, Counter()), m, wanted)
    columns = {k: [] for k in ('values', 'mask', 'grid', 'grid_mask', 'shared', 'own')}
    target, meta, times, rates = [], [], set(), {}
    for raw in _lines(folder, m, 'frames', wanted, skipped):
        inputs, row = frame(m, raw, fields)
        key, split = row['match'], row['split']
        pair = labels[key]
        require(set(row['sides']) == set(pair), f'label names another side: {key}')
        require((key, row['tick']) not in times, f'duplicate frame: {key}')
        times.add((key, row['tick']))
        require(rates.setdefault(key, row['hz']) == row['hz'], f'clock changes inside a match: {key}')
        first = pair[row['sides'][0]]
        require(row['tick'] <= first['end_tick'], f'frame after the end of its match: {key}')
        if first['outcome'] == 'invalid' or row['tick'] == first['end_tick']:
            # The last state already shows the result.
            dropped[split]['invalid' if first['outcome'] == 'invalid' else 'terminal'] += 1
            continue
        for k, column in columns.items():
            column.append(inputs[k])
        target.append(NATURAL.index(first['outcome']) if first['outcome'] in NATURAL else -1)
        meta.append(row)
    require(meta, 'no usable frame in the requested splits')
    coverage = dict(splits=_coverage(m, wanted, labels, meta, dropped), undecoded_frames=dict(skipped),
                    ignored=dict(manifest=list(m.ignored),
                                 frame=sorted({k for r in meta for k in r['extra']})))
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
