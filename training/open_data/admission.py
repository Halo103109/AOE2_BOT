"""Which heads of the formal study may start their first fit. Every head answers for itself.

This adds no threshold. It joins what already guards each head: the limits frozen in the study's own
plan, the forecast that mirrors its loader, the joint quality report of the shared games, and the
referee's own readiness. It also asks that the recorded games were proved by a replay.
"""
from __future__ import annotations

from training.loop.protocol import digest, require

SCHEMA = 'ab.loop.open-admission.v1'
SEATS = ('clone', 'value', 'q')
HEADS = (*SEATS, 'referee')


def _proofs(rows, joint, sheet):
    """(missing parent proofs, missing fork proofs). The referee's strict replay also proves a parent."""
    parents, forks = [], []     # a game that was never played carries no proof field at all
    for split, part in joint['partitions'].items():
        mine = [g for g in rows if g['split'] == split]
        by_seat = sum(g.get('replayed', False) or g.get('forks_replayed', False) for g in mine)
        if not mine or max(by_seat, part['referee']['verified']) < len(mine):
            parents.append(f'unproved-parents/{split}')
        wanted = sheet['formal']['fork_proof_families'].get(split)
        if wanted:
            first = list(dict.fromkeys(g['family'] for g in mine))[:wanted]
            if len(first) < wanted or not all(g.get('forks_replayed') for g in mine if g['family'] in first):
                forks.append(f'unproved-forks/{split}')
    return parents, forks


def judge(sheet, *, plan, registration, decision, collected, joint, support, referee):
    """Reports in, one verdict per head out.

    collected is the collector's report, joint the shared quality report, support the forecast of the
    loader, and referee the list of reasons from the referee's own readiness report.
    """
    study = {collected['study'], joint['study'], support['study'], registration['study']}
    require(len(study) == 1, 'reports of different studies')
    require(collected['purpose'] is None and plan.get('purpose') is None, 'a diagnostic study never fits')
    common = []
    if decision['status'] != 'selected' or digest(decision) != digest(registration['decision']):
        common.append('no-supporting-diagnosis')
    if collected['repeats']['same_session']:
        common.append('repeated-games')
    parents, forks = _proofs(collected['games'], joint, sheet)
    heads = {}
    for name in SEATS:
        own, why = support['heads'][name], {*common, *parents, *joint['fits'][name]['reasons']}
        why |= {*own['blocked_by'], *own['not_advised'], *(f'not-recorded/{s}' for s in own['missing'])}
        if own['status'] != 'ready':
            why.add(f'forecast-{own["status"]}')
        heads[name] = why
    heads['q'].update(forks)
    heads['referee'] = {*common, *joint['fits']['referee']['reasons'], *referee}
    return dict(schema=SCHEMA, study=study.pop(), sheet=digest(sheet), registration=digest(registration),
                cell=registration['cell'], mode=registration['mode'],
                heads={k: dict(admitted=not v, reasons=sorted(v)) for k, v in heads.items()},
                admitted=[k for k, v in heads.items() if not v],
                sources=dict(joint=joint['sources'], proof=joint['proof'], games=digest(collected['games'])))


def allow(report, heads):
    """Refuse the whole request if one asked head is held. A passing head never carries another."""
    require(heads and set(heads) <= set(SEATS) and len(set(heads)) == len(heads), 'name policy, value or Q heads')
    held = {k: report['heads'][k]['reasons'] for k in heads if not report['heads'][k]['admitted']}
    require(not held, 'fit held: '+'; '.join(f'{k}: {", ".join(v)}' for k, v in held.items()))
