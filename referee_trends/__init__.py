"""Offline diagnostics. No model or collection is published by this package."""
from __future__ import annotations

import json
from pathlib import Path

from training.loop import study as loop_study
from training.loop.protocol import digest, require
from training.open_data import migration, sheet
from training.referee_data import schema

FAMILIES = 8
ROLES = {'train': 'target', 'dev': 'evaluate', 'calibration': 'calibrate'}
PLAN = Path(__file__).resolve().parents[1]/'training/referee_value/plan-v2.json'


def gaps(available=None):
    """Best possible support given only these families. Never a ticket to fit."""
    study = sheet.load(migration.TARGET)
    require(digest(study) == migration.TARGET_ID, 'changed open-study-v2')
    plan = json.loads(PLAN.read_bytes())
    minimum = plan['min_families']
    counts = {'train': FAMILIES, 'dev': FAMILIES} if available is None else available
    upper = {s: counts.get(s, 0) for s in ROLES}
    return dict(source='prefix-size-assumption' if available is None else 'reviewed-natural-families',
                minimum=minimum, upper_bound_in_scope=upper,
                missing_at_least={s: max(0, minimum[s]-n) for s, n in upper.items()},
                required_reservations=study['formal']['sealed_families'],
                plan_sha256=digest(plan), effective_support=None,
                limits={k: plan[k] for k in ('min_support', 'max_unresolved', 'max_ece')},
                holds=['diagnostic-only', 'formal-referee-collection-and-admission-required',
                       'support-and-scores-not-certified'])


def plan():
    """No private file or acceptance digest is required for arithmetic about the proposed scope."""
    study = sheet.load(migration.TARGET)
    require(digest(study) == migration.TARGET_ID, 'changed open-study-v2')
    # Every possible selected cell has the same opening allocation. Do not assume a selected cell.
    prefixes = []
    for _, _, variant in sheet.variants(study):
        allocation = loop_study.assignments(variant)
        prefixes.append({s: allocation[s][:FAMILIES] for s in ROLES})
    require(all(p == prefixes[0] for p in prefixes), 'different opening prefixes across variants')
    common = study['common']
    return dict(status='PLAN_ONLY', evidence_checked=False, version=schema.V4.package,
                engine=schema.V4.engine['revision'], features=len(schema.V4.names),
                grid=[len(schema.V4.channels), schema.GRID, schema.GRID],
                windows_s=list(schema.WINDOWS_S), prefix_families=FAMILIES,
                case=common['case']['name'], population_cap=common['case']['game']['cap'],
                planned_openings=prefixes[0], known_opponents=common['known'],
                parents_per_split=2*len(common['known'])*FAMILIES, required=['train', 'dev'], optional=['calibration'],
                reservation_checked=False, gaps=gaps())
