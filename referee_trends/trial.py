"""A small, separately authorized experiment. No registry, package writer or production gate."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from training.loop.protocol import digest, encode, fingerprint, require
from training.referee_data import schema
from training.referee_value import store

from . import FAMILIES, PLAN, ROLES

TRIAL = 'aoe2.referee.open-experiment.v1'
ARMS = ('snapshot', 'population', 'economy_army', 'history')
BUDGET = dict(architecture='shared', seed=0, width=8, epochs=8, batch=128, every=4, lr=.001,
              weight_decay=.01, norm=1., device='cpu')
COUNT = 4*FAMILIES
SIGNALS = ('population.used', 'asset.price', 'unit.military.surviving_value')
DISABLED = dict(formal_admission=False, training_eligible=False, production=False, selection=None)


def prepare(report, sources):
    """Check all open evidence before importing any numerical library or creating a run."""
    require(report['evidence_checked'] and report['reservation_checked']
            and report['version'] == schema.V4.package and report['build'] == schema.V4.build
            and report['feature_schema'] == schema.FEATURE_SCHEMA, 'expected reviewed V4 evidence')
    plan = json.loads(PLAN.read_bytes())
    require(digest(plan) == report['gaps']['plan_sha256'], 'formal plan changed during review')
    holds = []
    if not report['cache_requested']:
        holds.append('no-global-cache-supplied')
    elif not report['cache_found']:
        holds.append('missing-global-cache-directory')
    counts = Counter(r.match['split'] for r in sources)
    for split in ROLES:
        data = report['splits'].get(split)
        if data is None:
            holds.append('no-approved-prefix/'+split)
            continue
        facts = data['global_measurements']
        if (data['families'], data['parents']) != (FAMILIES, COUNT):
            holds.append('incomplete-prefix/'+split)
        if data['natural_families'] != FAMILIES or not data['outcomes']['decided']:
            holds.append('insufficient-natural-outcomes/'+split)
        if data['outcomes']['invalid'] or data['unresolved_share'] > plan['max_unresolved']:
            holds.append('ineligible-outcomes/'+split)
        if (facts['missing_positions'] or facts['measured_parents'] != COUNT or counts[split] != COUNT
                or not fingerprint(facts['files_digest'])):
            holds.append('missing-global-measurements/'+split)
        if not facts['measured_parents']:
            continue
        if any(v != facts['scheduled_seat_rows'] for v in facts['observed_grid_rows'].values()):
            holds.append('incomplete-global-grid/'+split)
        for window in schema.WINDOWS_S:
            w = facts['windows_s'][window]
            # A masked window is legal. A claimed rate with an unsaved global anchor
            # cannot be recomputed for all features, even if a seat confirms population.
            if w['anchor_not_saved']:
                holds.append(f'unsaved-global-anchor/{split}/{window}')
            if not w['recomputed'] or any(not w['observed_rows'][n] for n in SIGNALS):
                holds.append(f'missing-global-rates/{split}/{window}')
    require(set(counts) <= set(ROLES), 'unexpected measured split')
    # Canonicalize integer JSON keys (notably the three window lengths) before hashing.
    source = json.loads(encode(dict(schema=TRIAL, audit=report, learner_code=store.code_id(),
                                     arms=ARMS, budget=BUDGET, **DISABLED)))
    return dict(status='BLOCKED' if holds else 'EVIDENCE_READY', evidence=None if holds else digest(source),
                holds=holds, source=source, support_checked=False, probability_scores=None)


def run(args, report, sources):
    ready = prepare(report, sources)
    if args.mode == 'prepare' or ready['holds']:
        return ready
    if args.evidence != ready['evidence']:
        return dict(ready, status='BLOCKED', holds=['missing-or-different-reviewed-evidence'])
    require(args.limit_checkpoints is None or args.limit_checkpoints > 0, 'positive checkpoint limit required')
    require(args.expect_tip is None or (args.resume and fingerprint(args.expect_tip)),
            '--expect-tip requires --resume and a retained SHA-256')
    out = args.out.absolute()
    protected = (args.study.absolute(), args.cache.absolute(), Path(__file__).resolve().parents[1])
    require('..' not in out.parts and not any(out.is_relative_to(p) or p.is_relative_to(out) for p in protected),
            'use a dedicated output directory separate from the study, cache and source tree')
    from .experiment import execute
    return execute(ready, sources, out, resume=args.resume, limit=args.limit_checkpoints,
                   expected_tip=args.expect_tip, device=args.device)
