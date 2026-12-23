"""Seat-visible production opportunities, separate from terminal reward.

Use the actual legal order descriptions, not the number of menu slots.
An idle producer with insufficient stock is not a switch opportunity.
"""
from __future__ import annotations

from collections import Counter

from .observation import BOWS, FIELDS, SCREENS
from .representation import TABLES

_FIELDS = {k: i-len(FIELDS) for i, k in enumerate(FIELDS)}
_OPTIONS = {k: i for i, k in enumerate(TABLES['options'].columns)}
_LINES = {'bows': BOWS, 'screens': SCREENS, 'scouts': ('scout', 'light_cavalry', 'hussar')}


def visible(row):
    return round(row['x'][_FIELDS['visible_screens']] * 20) >= 3


def alternatives(row):
    """Return a bow option and a genuine counter option, or no comparison.

    Other military orders that are protected in all candidates do not
    count as switching. Only match the named production lines we control.
    """
    if not visible(row):
        return ()
    state = row['state']
    by_name = {}
    for i, (values, tags) in zip(state['choices'], state['tables']['options'], strict=True):
        name = tags[0]
        if tags[1] != 'base':
            continue
        for label, column in (('archer', 'bows'), ('skirmisher', 'screens'), ('scout', 'horses')):
            if name in (label, label+'_full') and values[_OPTIONS[column]] > 0:
                by_name[name] = i
    bow = by_name.get('archer_full', by_name.get('archer'))
    # With order authority, a duplicate order resolves to the base menu entry.
    base = state['tables']['options'][0][0]
    if bow is None and base[_OPTIONS['bows']] > 0:
        bow = 0
    counters = [by_name[k] for k in ('skirmisher_full', 'scout_full', 'skirmisher', 'scout')
                if k in by_name]
    if not counters and base[_OPTIONS['screens']] > 0 and not base[_OPTIONS['bows']]:
        counters.append(0)
    return (bow, *counters) if bow is not None and counters else ()


def execution(trace, jobs):
    """Count actual payments within a decision period, even after delegation.

    Aggregate by command time. A base order between decisions can be
    untagged, so counting only explicit overrides would bias the contrast.
    """
    paid = Counter()
    exposed = eligible = 0
    j = 0
    for i, row in enumerate(trace):
        if not visible(row):
            continue
        exposed += 1
        if not alternatives(row):
            continue
        eligible += 1
        while j < len(jobs) and jobs[j]['tick'] < row['tick']:
            j += 1
        while j < len(jobs) and (i+1 == len(trace) or jobs[j]['tick'] < trace[i+1]['tick']):
            job = jobs[j]
            j += 1
            if job['verb'] == 'train' and job['paid'] is not None:
                for name, kinds in _LINES.items():
                    if job['item'] in kinds:
                        paid[name] += 1
    return dict(visible=exposed, switchable=eligible, paid={k: paid[k] for k in _LINES})
