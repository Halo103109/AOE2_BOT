"""Seat-visible production opportunities, separate from terminal reward.

Use the actual legal order descriptions, not the number of menu slots.
An idle producer with insufficient stock is not a switch opportunity. A busy
one is no immediate opportunity either, yet the choice of its next unit is
real. Keep the two apart: alternatives() can be sent now, intents() may wait.
"""
from __future__ import annotations

from collections import Counter

from .observation import BOWS, FIELDS, SCREENS
from .protocol import require
from .representation import TABLES

_FIELDS = {k: i-len(FIELDS) for i, k in enumerate(FIELDS)}
_OPTIONS = {k: i for i, k in enumerate(TABLES['options'].columns)}
_LINES = {'bows': BOWS, 'screens': SCREENS, 'scouts': ('scout', 'light_cavalry', 'hussar')}
_CONTROLLED = (('archer', 'bows', 'authorize_bows'), ('skirmisher', 'screens', 'authorize_screens'),
               ('scout', 'horses', 'authorize_scouts'))
WINDOWS = (60, 120)  # game seconds from the first decision that sees three screens


def visible(row):
    return round(row['x'][_FIELDS['visible_screens']] * 20) >= 3


def _switches(row, *, standing):
    """A bow option followed by its counters, or no comparison."""
    if not visible(row):
        return ()
    state = row['state']
    by_name = {}
    for i, (values, tags) in zip(state['choices'], state['tables']['options'], strict=True):
        name = tags[0]
        if tags[1] != 'base':
            continue
        for label, column, authority in _CONTROLLED:
            if name not in (label, label+'_full'):
                continue
            # A waiting mandate holds no order. The menu made it legal only
            # because an unlocked producer of this line is busy right now.
            waiting = standing and values[_OPTIONS['waiting_for_site']] > 0 and values[_OPTIONS[authority]] > 0
            if values[_OPTIONS[column]] > 0 or waiting:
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


def alternatives(row):
    """Return a bow option and a genuine counter option, or no comparison.

    Both must hold an order that can be sent now. Other military orders that
    are protected in all candidates do not count as switching. Only match the
    named production lines we control.
    """
    return _switches(row, standing=False)


def intents(row):
    """The same tuple, also counting mandates that wait for a busy producer.

    This is a choice of what to build next, not proof that anything is paid
    before the next decision. Orders already in a queue never qualify a line.
    """
    return _switches(row, standing=True)


def _line(job):
    if job['verb'] != 'train' or job['paid'] is None:
        return None
    return next((name for name, kinds in _LINES.items() if job['item'] in kinds), None)


def _windows(first, hz, jobs, stop):
    """Payments from first contact on a fixed clock, whatever the menu allowed.

    Half-open [start, end) in ticks, by command time. The engine charges on
    that same tick, so older queues stay out even if they finish inside.
    """
    out = {}
    for seconds in WINDOWS:
        end = first+seconds*hz
        paid = Counter(_line(j) for j in jobs if first <= j['tick'] < end)
        out[str(seconds)] = dict(
            start=first, end=end, complete=None if stop is None else stop >= end,
            observed_s=None if stop is None else (min(stop, end)-first)/hz,
            paid={k: paid[k] for k in _LINES})
    return out


def execution(trace, jobs, *, stop=None):
    """Count actual payments after public contact, even after delegation.

    ``trace`` and ``jobs`` belong to one seat, in time order. ``paid`` keeps its
    old meaning: only periods that began with an immediate switch. That depends
    on earlier production, so compare policies on ``windows`` instead. Without
    contact ``first_tick`` and both windows are None, never a zero count.
    ``stop`` is the last simulated tick. Omit it and completeness is unknown.
    """
    paid = Counter()
    exposed = eligible = intended = 0
    first = None
    j = 0
    for i, row in enumerate(trace):
        if not visible(row):
            continue
        if first is None:
            first = row
        exposed += 1
        intended += bool(intents(row))
        if not alternatives(row):
            continue
        eligible += 1
        while j < len(jobs) and jobs[j]['tick'] < row['tick']:
            j += 1
        while j < len(jobs) and (i+1 == len(trace) or jobs[j]['tick'] < trace[i+1]['tick']):
            paid[_line(jobs[j])] += 1
            j += 1
    require(stop is None or not trace or stop >= trace[-1]['tick'], 'record ends before its decisions')
    windows = (dict.fromkeys(map(str, WINDOWS)) if first is None else
               _windows(first['tick'], first['hz'], jobs, stop))
    return dict(visible=exposed, switchable=eligible, intent=intended,
                paid={k: paid[k] for k in _LINES},
                first_tick=None if first is None else first['tick'], windows=windows)
