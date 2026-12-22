"""Explicit, lossless import of additive v2 schema revisions.

The training run retains the original checkpoint. Never silently change a
population ID, normalization, time basis, or the meaning of an existing field.
"""
from __future__ import annotations

from copy import deepcopy

from .protocol import digest, require
from .representation import SCHEMA_ID, schema


def _projection(previous, current):
    require(len(set(previous)) == len(previous) and set(previous) <= set(current),
            'removed or ambiguous input column')
    return [current.index(k) for k in previous]


def _columns(name, desc, width):
    scales = dict(zip(desc['columns'], desc['scales'], strict=True))
    return [(name, 'num', tag, scales[tag]) for tag in desc['columns']]+[
        (name, 'tag', tag, i) for tag in desc['tags'] for i in range(width)]


def _project_weights(matrix, old, new, zero):
    indices = _projection(old, new)
    result = []
    for row in matrix:
        require(len(row) == len(old), 'incompatible projection matrix')
        fresh = [deepcopy(zero) for _ in new]
        for j, x in zip(indices, row, strict=True):
            fresh[j] = deepcopy(x)
        result.append(fresh)
    return result


# The first v2 export predates layout['sets']. Canonical JSON sorts map
# keys, so dictionary order cannot tell us the original fusion layout.
_ORIGINAL = ('seats', 'entities', 'jobs', 'nodes', 'technology', 'lines',
             'matchups', 'modifiers', 'economy', 'objectives')


def _fusion(sets, width):
    channels = [(name, i) for name in ('context', 'history', 'spatial') for i in range(width)]
    for table in (*sets, 'options'):
        channels.extend((table, i) for i in range(2*width+1))
    return channels


def upgrade(spec, *, add_words=None):
    """Expand named columns, set tables, channels and training-only vocabularies.

    A new table initially has no influence through the fusion projection.
    New words inherit the old unknown-token vector. The caller is responsible
    for choosing words solely from that head's permitted training split.

    This is a warm start. Calibration and league approval stay with the original.
    The caller must separately validate the revised simulator and protocol.
    """
    from .rich import COMPONENTS, SCHEMA, TAG_SIZE, Structured
    previous, current = spec['layout'], schema()
    require(spec['schema'] == SCHEMA and digest(previous) == spec['features'], 'stale input layout')
    old_sets, new_sets = previous.get('sets', _ORIGINAL), current['sets']
    require(previous.get('memory', current['memory']) == current['memory']
            and set(previous['tables']) == {'context', 'history', 'options', *old_sets}
            and set(old_sets) <= set(new_sets)
            and len(set(old_sets)) == len(old_sets)
            and all(previous[k] == current[k] for k in ('version', 'grid', 'lags_s', 'normalize', 'context')),
            'incompatible temporal or table structure')
    out = deepcopy(spec)
    tensors = out['tensors']
    words = {} if add_words is None else add_words
    require(isinstance(words, dict) and set(words) <= set(COMPONENTS), 'unexpected vocabulary')
    missing = set(new_sets)-set(old_sets)
    template = Structured(spec['width'], spec['vocab']).state_dict() if missing else {}
    for component in COMPONENTS:
        prefix = component+'.encode.'
        if component in words:
            prev = spec['vocab'][component]
            extra = words[component]
            require(isinstance(extra, (list, tuple)) and all(isinstance(s, str) and s for s in extra)
                    and prev == sorted(set(prev)), 'invalid vocabulary')
            nxt = sorted(set(prev) | set(extra))
            key = prefix+'symbols.weight'
            w = tensors[key]
            require(len(w) == len(prev)+2, 'vocabulary size mismatch')
            existing = dict(zip(prev, w[2:], strict=True))
            tensors[key] = w[:2]+[deepcopy(existing.get(name, w[1])) for name in nxt]
            out['vocab'][component] = nxt
        if list(old_sets) != list(new_sets):
            key = prefix+'fuse.0.weight'
            width = spec['width']
            tensors[key] = _project_weights(tensors[key], _fusion(old_sets, width),
                                            _fusion(new_sets, width), 0.)
        for name, desc in current['tables'].items():
            if name in missing:
                prefixes = (prefix+'projections.'+name+'.', prefix+'attend.'+name+'.')
                for key, value in template.items():
                    if key.startswith(prefixes):
                        require(key not in tensors, 'conflicting table weights')
                        tensors[key] = value.tolist()
                continue
            key = f'{component}.encode.projections.{name}.0.weight'
            old = _columns(name, previous['tables'][name], TAG_SIZE)
            new = _columns(name, desc, TAG_SIZE)
            tensors[key] = _project_weights(tensors[key], old, new, 0.)
        key = f'{component}.encode.spatial.0.weight'
        tensors[key] = _project_weights(tensors[key], previous['channels'], current['channels'],
                                        [[0.]*3 for _ in range(3)])
    out.update(features=SCHEMA_ID, layout=current)
    Structured.restore(out)
    return out
