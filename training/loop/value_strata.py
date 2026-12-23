"""Where a frozen V is miscalibrated: by opponent, case, side and opening. Diagnostic only.

A pooled report can be a correct marginal for a fixed mix of opponents and still
hide that V does not tell them apart. A gap inside one group is a question about
generalization, not proof of a faulty model. Nothing here is a gate.

Group names come from the scheduled job of a verified recording, joined to the
audited trajectory after prediction. They never enter x, state or the mask. A game
without one consistent job stays unmapped. Its opponent is never guessed.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from . import metrics
from .protocol import OUTCOMES, require

SCHEMA = 'ab.loop.value-strata.v1'
# Independent openings needed before showing a paired interval. A reading aid,
# unrelated to the study's fit, release and coverage thresholds.
MIN_FAMILIES = 8
GROUPS = ('opponent', 'case', 'matchup', 'side')


def _names(audit, summary, held):
    """Group names, or None unless the job describes exactly this trajectory."""
    try:
        j = summary['job']
        opponent, case, reverse = j['opponent'], j['case']['name'], j['reverse']
        same = (all(j[k] == audit[k] for k in ('family', 'seed', 'split', 'seat'))
                and summary['source'] == audit['source'] and summary['engine'] == held['engine']
                and j['salt'] == held['salt'] and summary['subject']['target'] == audit['target'])
    except (KeyError, TypeError):
        return None
    if not same or type(reverse) is not bool or not all(isinstance(n, str) and n for n in (opponent, case)):
        return None
    return dict(opponent=opponent, case=case, matchup=case+'/'+opponent,
                side='mirrored' if reverse else 'original')


def locate(held, games):
    """({(match, seat): names or None}, reasons for every unmapped trajectory)."""
    claims = defaultdict(list)
    for s in games or ():
        claims[s.get('match')].append(s)
    out, reasons = {}, Counter()
    for a in held['audits']:
        found = claims.get(a['match'], [])
        names = _names(a, found[0], held) if len(found) == 1 else None
        out[a['match'], a['seat']] = names
        if names is None:
            reasons['no-results' if games is None else 'missing-game' if not found else
                    'repeated-game' if len(found) > 1 else 'conflicting-game'] += 1
    return out, dict(reasons)


def _summary(points, draws):
    scores = metrics.outcomes(points)
    support = {}
    for label in OUTCOMES:
        rows = [p for p in points if p['target'] == label]
        support[label] = dict(games=len({p['match'] for p in rows}), families=len({p['family'] for p in rows}))
    enough = scores['families'] >= MIN_FAMILIES
    gain = {}
    for name in points[0]['gains'] if enough else ():
        gain[name] = metrics.paired([dict(family=p['family'], weight=p['weight'], candidate=p['gains'][name],
                                          baseline=0.) for p in points], draws=draws)
    return dict(families=scores['families'], games=len({p['match'] for p in points}), decisions=len(points),
                support=support, **{k: scores[k] for k in ('unresolved_rate', 'win_bounds', 'brier', 'log_loss')},
                reliability=metrics.reliability(points),
                comparison=dict(status='compared' if enough else 'insufficient-families', gain=gain or None))


def report(points, held, games=None, *, known=None, draws=2000):
    """Describe one held partition. points are finished predictions of its rows.

    games are the summaries behind held, already checked against the schedule.
    known names the opponents V was fitted on, None when that is not recorded.
    A positive gain means a smaller error than that baseline on the same rows.
    """
    require(points and held['split'] in ('dev', 'test'), 'diagnose only a held partition')
    where, reasons = locate(held, games)
    groups = {k: defaultdict(list) for k in (*GROUPS, 'opening')}
    unmapped = []
    for p in points:
        # The opening family is part of the audited data and needs no job.
        groups['opening'][p['family']].append(p)
        names = where[p['match'], p['seat']]
        if names is None:
            unmapped.append(p)
            continue
        for kind, name in names.items():
            groups[kind][name].append(p)
    tables = {'by_'+kind: {name: _summary(rows, draws) for name, rows in sorted(table.items())}
              for kind, table in groups.items()}
    for name, row in tables['by_opponent'].items():
        row['seen_in_training'] = None if known is None else name in known
    return dict(schema=SCHEMA, role='diagnostic-only', split=held['split'], min_families=MIN_FAMILIES,
                mapping=dict(trajectories=len(where), mapped=len(where)-sum(reasons.values()), unmapped=reasons),
                reliability=metrics.reliability(points), **tables,
                unmapped=_summary(unmapped, draws) if unmapped else None)
