"""Whether the training rows of a stored game really come from that very game.

The referee uses none of these rows, but one parent game is meant to serve both sides. A digest only
shows that a file is the one its summary names. It does not show whose rows are inside. Here every
value and clone row is built again from the decisions of the parent, whose digests are part of its
sealed tape, and every Q fork is compared with the probe, menu and decision it started from.

Reads documents only. The seats never receive anything from here, and nothing about the referee's
global state is read or stored. That a fork really played as recorded is shown by its replay, see
training/loop/proof.py.
"""
from __future__ import annotations

from collections import Counter

from training.loop import comparison, identity
from training.loop.branches import attempt_record, execution_group, paired_labels
from training.loop.data import BASE
from training.loop.games import _alternatives
from training.loop.protocol import NATURAL, digest, recorded, require

SCREEN = 'screen-switch'


def _same(a, b):
    return digest(a) == digest(b)


def parent(evidence, summary, job):
    """The decisions of the parent game, each bound to its step of the sealed tape."""
    body, rows, at = evidence['snapshot']['body'], evidence['decisions'], 0
    starts = Counter(r['tick'] for r in rows)
    for frame in body['tape']:
        n = starts.pop(at, 0)
        step, rows = rows[:n], rows[n:]
        require(all(r['tick'] == at for r in step) and digest(step) == frame['decisions'],
                'decisions differ from the recorded tape')
        at += frame['ticks']
    require(not rows and not starts, 'decisions differ from the recorded tape')
    rows = evidence['decisions']
    known = dict(match=summary['match'], family=job['family'], seed=job['seed'], split=job['split'],
                 source=summary['source'], forced=False)
    require(all(r[k] == v for r in rows for k, v in known.items()), 'decisions of another game')
    return rows


def labels(summary, job):
    """Both seats' results follow from the recorded cause, never from the displayed result alone."""
    require('ending' in summary, 'recorded before terminal causes were kept: '
            'only a replay by its own producer can tell how it ended')
    for role, seat in (('subject', job['seat']), ('opponent', job['against'])):
        require(summary[role]['target'] == recorded(summary, seat), f'label of the {role} without its terminal cause')


def _episode(task, stored, decisions, evidence, summary, job):
    """One complete seat trajectory, compared with the one its parent game gives."""
    body, seat = evidence['snapshot']['body'], job['seat']
    config = digest(body['players'][str(seat)])
    require(isinstance(stored, list) and len(stored) == 1 and len(stored[0]) == 2, f'need one {task} trajectory')
    rows, audit = stored[0]
    mine = [r for r in decisions if r['seat'] == seat]
    require(mine and [r['counter'] for r in mine] == list(range(len(mine))), 'missing decisions')
    target, hz = recorded(summary, seat), mine[0]['hz']
    wanted = dict(match=summary['match'], seat=seat, family=job['family'], seed=job['seed'], split=job['split'],
                  source=summary['source'], target=target, ending=summary['ending'], count=len(mine),
                  continuation=identity.match(identity.header(body)), stop=round(summary['seconds']*hz),
                  receipt=evidence['snapshot']['sha256'], controller=config)
    executed = body['players'][str(seat)]['kind'] in ('fixed', 'network')
    if task == 'clone':
        wanted['teacher'] = config
    other = sorted(k for k in {*wanted, *audit} if k not in audit or k not in wanted or not _same(audit[k], wanted[k]))
    require(not other, f'{task} trajectory of another game: '+', '.join(other))
    require(task != 'clone' or executed, 'raw engine orders are not an expert menu action')
    require(len(rows) == len(mine), f'{task} rows are missing or added')
    for row, r in zip(rows, mine):
        real = dict({k: r[k] for k in BASE}, id=r['id'], target=target)
        if task == 'clone':
            real.update(expert=r['action'], teacher=config)
        require(_same(row, real), f'{task} row differs from the decision of its parent game')


def _clock(ticks, wanted, hz):
    """[(requested second, decision tick or None, first request at that tick)] by the rule of games.play."""
    out, used = [], set()
    for t in wanted:
        at = next((k for k in ticks if k >= t*hz), None)
        out.append((t, at, at not in used))
        used.add(at)
    return out


def _probes(probes, mine, settings, seed):
    """Every planned probe is accounted for exactly once, at the only decision it can belong to."""
    known, hz = {r['tick']: r for r in mine}, mine[0]['hz']
    timed = {p['requested']: p for p in probes if p['requested'] is not None}
    screens = [p for p in probes if p.get('trigger') == SCREEN]
    extra = [p for p in probes if p['requested'] is None and p.get('trigger') != SCREEN]
    require(len(timed) == sum(p['requested'] is not None for p in probes) and set(timed) == set(settings['probes'])
            and len(screens) == int(settings['screen_probe']) and not extra, 'planned Q probes are missing or added')
    for t, at, first in _clock(sorted(known), settings['probes'], hz):
        p = timed[t]
        if at is None:
            require(p['status'] == 'not-reached', 'a Q probe after the last decision')
        elif not first:
            require(p['status'] == 'same-boundary', 'two Q probes at one decision')
        else:
            require(p.get('tick') == at and p['status'] not in ('not-reached', 'same-boundary'),
                    'a reached Q probe is reported as missing')
    for p in probes:
        if p['status'] in ('not-reached', 'same-boundary'):
            continue
        r = known.get(p['tick'])
        require(r is not None, 'a Q probe outside the decisions of its seat')
        require(p['status'] in ('branched', 'no-alternative', 'no-payment-difference')
                and (p['status'] == 'no-alternative') == (len(p['choices']) < 2)
                and (p['status'] != 'no-payment-difference' or p['trigger'] == SCREEN), 'unknown Q probe state')
        if p['trigger'] != SCREEN:
            require(p['choices'] == _alternatives(r, settings['alternatives'], seed), 'other Q choices than planned')


def _fork(group, probe, evidence, summary, job, decision):
    body, seat = evidence['snapshot']['body'], job['seat']
    clock = [f['ticks'] for f in body['tape'][:probe['tape_frames']]]
    require(len(clock) == probe['tape_frames'] and sum(clock) == probe['tick'], 'Q probe at another step')
    known = dict(start=probe['start'], tick=probe['tick'], seat=seat, family=job['family'], seed=job['seed'],
                 parent=summary['match'], split=job['split'],
                 source='sim-branch' if summary['source'] == 'sim' else summary['source'],
                 continuation=identity.match(identity.header(body)),
                 **{k: decision[k] for k in ('x', 'state', 'mask', 'expert', 'suggested')})
    for r in group:
        other = sorted(k for k, v in known.items() if k not in r or not _same(r[k], v))
        require(not other, 'Q fork of another parent: '+', '.join(other))
        require(r['match'] == digest([summary['match'], r['tick'], [[seat, r['action']]]])
                and r['decision'] == digest([r['match'], seat, r['tick'], decision['counter']]),
                'Q fork without its own decision')
    paired_labels(group)        # structure, siblings and contradictions, as for a data set
    require([r['action'] for r in group] == probe['choices']
            and digest([attempt_record(r) for r in group]) == probe['attempts']
            and _same(comparison.compare(group), probe['comparison'])
            and _same(execution_group(group, probe['tick']), probe['execution']), 'Q fork contradicts its probe')


def check(stored, evidence, summary, job, settings):
    """Refuse any difference by name. Returns counts for the ledger, no row and no label."""
    planned = settings['tasks']
    require(isinstance(stored, dict) and set(stored) == set(planned), 'other seat data than planned')
    labels(summary, job)
    decisions = parent(evidence, summary, job)
    for task in planned:
        if task != 'q':
            _episode(task, stored[task], decisions, evidence, summary, job)
    probes, forks = evidence['probes'], evidence['branches']
    require(_same(probes, summary['probes']), 'summary with other Q probes')
    out = dict(planned=list(planned), decisions=len(decisions), natural=summary['ending'] in NATURAL)
    if 'q' not in planned:
        require(not probes and not forks, 'Q evidence that was not planned')
        return dict(out, q=None)
    require(_same(stored['q'], forks), 'Q forks of another game')
    mine = [r for r in decisions if r['seat'] == job['seat']]
    _probes(probes, mine, settings, job['seed'])
    at = {r['tick']: r for r in mine}
    branched = [p for p in probes if p['status'] == 'branched']
    require(len(branched) == len(forks) and len({p['tick'] for p in branched}) == len(branched),
            'Q forks and probes differ in number')
    for probe, group in zip(branched, forks):
        _fork(group, probe, evidence, summary, job, at[probe['tick']])
    verdicts = [p['comparison'] for p in branched]
    contrasts = sum(len({r['target'] for r in g if r['action'] in v['actions']}) > 1 for g, v in zip(forks, verdicts))
    states = Counter(p['comparison']['status'] if p['status'] == 'branched' else p['status'] for p in probes)
    return dict(out, q=dict(probes=len(probes), starts=len(branched), forks=sum(map(len, forks)),
                            comparable=states['comparable'], contrasts=contrasts, states=dict(sorted(states.items()))))
