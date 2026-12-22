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


def upgrade(spec):
    """Expand named columns and channels. New inputs contribute zero until retrained.

    This is a warm start. Calibration and league approval stay with the original.
    The caller must separately validate the revised simulator and protocol.
    """
    from .rich import COMPONENTS, SCHEMA, TAG_SIZE, Structured
    previous, current = spec['layout'], schema()
    require(spec['schema'] == SCHEMA and digest(previous) == spec['features'], 'stale input layout')
    require(set(previous['tables']) == set(current['tables'])
            and all(previous[k] == current[k] for k in ('version', 'grid', 'lags_s', 'normalize', 'context')),
            'incompatible temporal or table structure')
    out = deepcopy(spec)
    tensors = out['tensors']
    for component in COMPONENTS:
        for name, desc in current['tables'].items():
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
