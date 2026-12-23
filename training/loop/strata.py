"""Per-opponent outcome support and a leave-one-opening-out baseline for the first update.

A stratum is one case against one opponent. If it always ends the same way, its
results say who the opponent was and nothing about the actions taken. The offset
removes that part. It never uses the opening it is applied to, so it stays
independent of the actions being scored.

Everything here is referee-side bookkeeping. Offsets may shift an advantage.
They are not observations and must never enter x, state, the mask or a critic target.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean

from .protocol import digest, outcome, require
from .rewards import terminal

SCHEMA = 'ab.loop.strata.v1'
MIN_FAMILIES = 2
SHARED = ('pool', 'engine', 'source')
PLANNED = ('subject', 'stage', 'split', 'salt')


def _once(table, key, value, message):
    require(table.setdefault(key, value) == value, message)


def _strata(summaries):
    """Validate one recorded batch. Returns {case/opponent: {family: {match: return or None}}}."""
    require(summaries, 'no recorded games')
    require(len({digest([[s[k] for k in SHARED], [s['job'][k] for k in PLANNED]])
                 for s in summaries}) == 1, 'mixed subjects or recordings')
    matches, jobs = set(), set()
    seeds, families, cases = {}, {}, {}
    out = defaultdict(lambda: defaultdict(dict))
    for s in summaries:
        j = s['job']
        match, job, family, case = s['match'], digest(j), j['family'], j['case']['name']
        require(match not in matches and job not in jobs, 'duplicate game')
        matches.add(match)
        jobs.add(job)
        _once(seeds, family, j['seed'], 'opening family changed its seed')
        _once(families, j['seed'], family, 'opening seed shared by two families')
        _once(cases, case, digest(j['case']), 'case name reused for another setup')
        for role, seat in (('subject', j['seat']), ('opponent', j['against'])):
            require(s[role]['target'] == outcome(s['status'], s['winners'], seat), 'inconsistent winner')
        label = s['subject']['target']
        require(not label == s['opponent']['target'] == 'win', 'allied competitors')
        value = None if label == 'unresolved' else 2*terminal(label)-1
        out[case+'/'+j['opponent']][family][match] = value
    return {k: out[k] for k in sorted(out)}


def _means(families):
    """One value per opening, averaged over its seats and mirrors. Unresolved games have none."""
    labeled = {f: [v for v in games.values() if v is not None] for f, games in sorted(families.items())}
    return {f: fmean(values) for f, values in labeled.items() if values}


def report(summaries):
    """Admission evidence before a policy fit. Any entry in hold means do not fit."""
    rows, hold, informative = {}, [], []
    for name, families in _strata(summaries).items():
        means = _means(families)
        values = [v for games in families.values() for v in games.values()]
        counts = Counter(values)
        if len(set(values)-{None}) > 1:
            informative.append(name)
        if len(means) < MIN_FAMILIES:
            hold.append('too-few-openings/'+name)
        rows[name] = dict(
            games=len(values), win=counts[1.], draw=counts[0.], loss=counts[-1.], unresolved=counts[None],
            families=len(families), labeled_families=len(means),
            mean_return=fmean(means.values()) if means else None,
            # Which openings differ, and which openings differ only between their own seats.
            openings_differ=len(set(means.values())) > 1,
            split_families=sum(len(set(games.values())-{None}) > 1 for games in families.values()))
    if not informative:
        hold.append('no-outcome-contrast')
    return dict(schema=SCHEMA, min_families=MIN_FAMILIES, informative_strata=informative, hold=hold,
                unresolved=sum(r['unresolved'] for r in rows.values()), strata=rows,
                results=digest(summaries))


def offsets(summaries):
    """{match: mean signed return of the other openings in its stratum}, resolved games only."""
    out = {}
    for name, families in _strata(summaries).items():
        means = _means(families)
        require(len(means) >= MIN_FAMILIES, 'too few independent openings in '+name)
        for family in means:
            other = fmean(v for f, v in means.items() if f != family)
            out.update({match: other for match, v in families[family].items() if v is not None})
    return out
