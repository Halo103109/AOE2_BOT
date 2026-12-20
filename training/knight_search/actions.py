"""Pure-integer indexing and 3-step leaf aggregation for knight tactical search.

Encodes a validated observation plus one zero-delta prior call into 0..384
(128 * prior_action_index + 7-bit bucket mask, or sentinel 384 for None),
compiles 21 bucket-major integer deltas in [-3, 3] into a 385-entry action
table reusing search_policy's BASE, BUCKETS, TIE and frozen_policy.ACTIONS,
walks 13 BFS-encoded nodes in three steps to leaf 0..26, and sums exact signed
integer utilities across candidate populations without floats or randomness.
"""
from __future__ import annotations

from math import isfinite

from training.tactical_clone import frozen_policy as fp, search_policy as sp

ACTIONS = fp.ACTIONS
BASE = sp.BASE
LIMIT = sp.LIMIT
BUCKETS = sp.BUCKETS
TIE = sp.TIE

N_ACTIONS = len(ACTIONS)
N_BUCKETS = len(BUCKETS)
MASKS = 1 << N_BUCKETS
SENTINEL = N_ACTIONS * MASKS
TABLE_SIZE = SENTINEL + 1
GENES = N_BUCKETS * N_ACTIONS
STEPS = 3
NODES = (N_ACTIONS ** STEPS - 1) // (N_ACTIONS - 1)
LEAVES = N_ACTIONS ** STEPS
_LEAF_BIAS = NODES - 1

_ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
_TIE_CODES = tuple(_ACTION_INDEX[a] for a in TIE)
_PRIOR_ORDER = tuple((p, *(a for a in _TIE_CODES if a != p)) for p in range(N_ACTIONS))
_BUCKET_TESTS = tuple((1 << i, test) for i, (_, test) in enumerate(BUCKETS))
_BUCKET_KEYS = (
    "spears_per_rider", "spear_range", "pikes", "tc_range",
    "recent_loss", "mean_hp", "workers",
)


def _check_choose(choose):
    if not callable(choose):
        raise ValueError("choose must be callable")
    cfg = getattr(choose, "config", None)
    if cfg is not None:
        deltas = cfg.get("deltas") if isinstance(cfg, dict) else None
        if (not isinstance(deltas, list) or len(deltas) != N_BUCKETS
                or any(not isinstance(row, list) or len(row) != N_ACTIONS
                       or any(type(d) is not int or d != 0 for d in row)
                       for row in deltas)):
            raise ValueError("encode requires a zero-delta prior choose policy")


def _check_genes(genes):
    if not isinstance(genes, (list, tuple)) or len(genes) != GENES:
        raise ValueError(f"genes must be a list or tuple of {GENES} integers")
    for g in genes:
        if type(g) is not int or g < -LIMIT or g > LIMIT:
            raise ValueError(f"each gene must be a plain int in [-{LIMIT}, {LIMIT}]")


def _check_nodes(nodes):
    if not isinstance(nodes, (list, tuple)) or len(nodes) != NODES:
        raise ValueError(f"nodes must be a list or tuple of {NODES} integers")
    for code in nodes:
        if type(code) is not int or code < 0 or code > SENTINEL:
            raise ValueError(f"each node code must be a plain int in [0, {SENTINEL}]")


def _check_lut(lut):
    if not isinstance(lut, (list, tuple)) or len(lut) != TABLE_SIZE:
        raise ValueError(f"lut must be a list or tuple of {TABLE_SIZE} action codes")
    for code in lut:
        if type(code) is not int or code < 0 or code >= N_ACTIONS:
            raise ValueError(f"each lut entry must be a plain int in [0, {N_ACTIONS - 1}]")
    if lut[SENTINEL] != 0:
        raise ValueError(f"lut[{SENTINEL}] sentinel action must be 0")


def encode(x, choose):
    """Encode (x, prior choose) into 0..383, or SENTINEL (384) for None/no riders."""
    _check_choose(choose)
    if x is None:
        return SENTINEL
    if not isinstance(x, dict):
        raise ValueError("x must be a feature dict or None")
    for key in _BUCKET_KEYS:
        if key not in x:
            raise ValueError(f"missing bucket feature: {key}")
        val = x[key]
        if type(val) not in (int, float) or not isfinite(val) or val < 0:
            raise ValueError(f"invalid bucket feature {key}: {val!r}")
    action = choose(x)
    if action is None:
        return SENTINEL
    if type(action) is not str or action not in _ACTION_INDEX:
        raise ValueError(f"choose returned unknown action: {action!r}")
    mask = 0
    for bit, test in _BUCKET_TESTS:
        if test(x):
            mask |= bit
    return MASKS * _ACTION_INDEX[action] + mask


def _table(genes):
    s0, s1, s2 = [0], [0], [0]
    for b in range(0, GENES, N_ACTIONS):
        d0, d1, d2 = genes[b], genes[b + 1], genes[b + 2]
        s0 += [v + d0 for v in s0] if d0 else s0
        s1 += [v + d1 for v in s1] if d1 else s1
        s2 += [v + d2 for v in s2] if d2 else s2
    sums, base, out = (s0, s1, s2), BASE, []
    for p, q, r in _PRIOR_ORDER:
        out.extend(
            (p if vp >= vr else r) if vp >= vq else (q if vq >= vr else r)
            for vp, vq, vr in zip([v + base for v in sums[p]], sums[q], sums[r])
        )
    out.append(0)
    return out


def table(genes):
    """Compile 21 bucket-major ints in [-3, 3] into a 385-entry action code list."""
    _check_genes(genes)
    return _table(genes)


def leaf(nodes, lut):
    """Walk 3 steps through 13 BFS-encoded nodes via lut; return leaf index 0..26."""
    _check_nodes(nodes)
    _check_lut(lut)
    i = 0
    i = 3 * i + 1 + lut[nodes[i]]
    i = 3 * i + 1 + lut[nodes[i]]
    i = 3 * i + 1 + lut[nodes[i]]
    return i - NODES


def scores(cases, population):
    """Sum exact signed leaf utilities over cases for each candidate gene vector."""
    if not isinstance(cases, (list, tuple)):
        raise ValueError("cases must be a list or tuple of (nodes, utilities) pairs")
    if not isinstance(population, (list, tuple)):
        raise ValueError("population must be a list or tuple of gene vectors")
    prepared = []
    for case in cases:
        if not isinstance(case, (list, tuple)) or len(case) != 2:
            raise ValueError("each case must be a (nodes, utilities) pair")
        nodes, util = case
        _check_nodes(nodes)
        if not isinstance(util, (list, tuple)) or len(util) != LEAVES:
            raise ValueError(f"utilities must be a list or tuple of {LEAVES} integers")
        for u in util:
            if type(u) is not int:
                raise ValueError("each utility must be a plain signed integer")
        prepared.append((nodes[0], nodes, util))
    for genes in population:
        _check_genes(genes)
    if not prepared:
        return [0] * len(population)
    cache, out, bias = {}, [], _LEAF_BIAS
    for genes in population:
        key = tuple(genes)
        total = cache.get(key)
        if total is None:
            lut = _table(genes)
            total = 0
            for n0, nodes, util in prepared:
                i = 1 + lut[n0]
                i = 3 * i + 1 + lut[nodes[i]]
                total += util[3 * i - bias + lut[nodes[i]]]
            cache[key] = total
        out.append(total)
    return out
