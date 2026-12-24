"""Play one recorded reference game again and compare everything its archive says about it.

This proves a recording, it never repairs one. The archive stores settings as canonical JSON, so
the key order the engine started from survives only in the recorded specification. The new run is
therefore built from that text, after its values were found equal to the frozen job, rules, book,
players and clock. Match, branch, snapshot, evidence and every step must then come out the same.

tools/loop_source_replay.py also loads this file beside the original code of an older recording.
Use only what training.loop had at its registered producers, and decide nothing by version.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import comparison, data, games
from .archive import read
from .branches import attempt_record, execution_group, intervene
from .experiment import Experiment
from .protocol import digest, require, unseal
from .runner import Runner

PLAYED = ('tape', 'session', 'memory', 'execution', 'branch')


def _header(body):
    return {k: v for k, v in body.items() if k not in PLAYED}


def _values(header):
    """Every setting on its own, so that a difference can be named. Key order plays no part."""
    out = {k: digest(v) for k, v in header.items() if k != 'specification'}
    return {**out, **{f'specification.{k}': digest(v) for k, v in json.loads(header['specification']).items()}}


class _Asked(Experiment):
    """An experiment that only says how it would record a partition."""
    def _record(self, root, pool, jobs, **options):
        self.options = dict(book=self.study.book, rules=self.study.rules, **self.clocks, **options)


def planned_options(run, split):
    """The recording options that this frozen experiment itself uses for a partition."""
    kind = type(run)
    asked = type('Asked', (_Asked,) if kind is Experiment else (kind, _Asked), {})(run.study, run.base)
    asked._reference_games(split)
    return asked.options


def reopen(pool, job, options, snapshot, match):
    """(the recorded game at tick 0, its bindings), from the recorded text of equal settings."""
    body = unseal(snapshot)
    planned, bindings = games.setup(
        pool, job, sample='ppo' in options.get('tasks', ()), period=options.get('period', 15),
        stream=options.get('stream', 0), rules=options.get('rules'), book=options.get('book'),
        source=options.get('source', 'sim'))
    want, found = _values(planned._header()), _values(_header(body))
    other = sorted(k for k in {*want, *found} if want.get(k) != found.get(k))
    require(not other, 'recorded with other settings than the frozen game: '+', '.join(other))
    run = Runner(players={int(k): v for k, v in body['players'].items()}, bindings=bindings,
                 **json.loads(body['specification']), family=body['family'], period=body['period'],
                 salt=body['salt'], engine=body['engine'], source=body['source'])
    require(digest(run._header()) == digest(_header(body)) and run.match == match, 'match identity mismatch')
    return run, bindings


def evidence(root, pool, summary):
    """(schedule options, evidence document) of one archived game, checked against its summary."""
    root = Path(root)
    spec = read(root/'schedule.json.gz')
    require(spec['pool'] == pool.identity == summary['pool'] and spec['engine'] == pool.engine == summary['engine']
            and digest(spec['entries']) == digest(pool.entries) and summary['job'] in spec['jobs'],
            'pool or game mismatch')
    document = read(root/'games'/summary['artifact']/'evidence.json.gz', summary['evidence'])
    body = unseal(document['snapshot'])
    require(digest([document['execution'], document['jobs']]) == body['execution']
            and body['session'] == summary['hash'], 'evidence mismatch')
    return spec['settings'], document


def _fork(run, seat, probe, group):
    require(run.snapshot()['sha256'] == probe['start'] and run.session.tick == probe['tick'],
            'branch snapshot mismatch')
    again = intervene(run, seat, probe['choices'])
    require(digest(again) == digest(group), 'a replayed fork ended differently')
    require(digest([attempt_record(r) for r in again]) == probe['attempts']
            and digest(comparison.compare(again)) == digest(probe['comparison'])
            and digest(execution_group(again, probe['tick'])) == digest(probe['execution']),
            'a replayed fork contradicts its probe')
    return len(again)


def _inputs(run, seat, options, groups):
    """What the seat's own training rows must be, built again from the replayed game."""
    out = {}
    for task in options.get('tasks', ()):
        require(task in ('value', 'clone', 'q'), 'only reference games are proved here')
        out[task] = groups if task == 'q' else [data.episode(
            run, seat, task, imitation='executed' if task == 'clone' else 'rule')]
    return out


def prove(root, pool, summary, *, options=None, branches=False):
    """Replay one natural parent game, with branches also every recorded Q fork in full.

    options are the settings the frozen study asks for. Returns plain facts, raises on any difference.
    """
    recorded_options, document = evidence(root, pool, summary)
    require(options is None or digest(options) == digest(recorded_options), 'recorded under other options')
    job, snapshot, options = summary['job'], document['snapshot'], recorded_options
    body, seat = snapshot['body'], job['seat']
    probes = [p for p in document['probes'] if p['status'] == 'branched']
    require(digest(document['probes']) == digest(summary['probes']) and len(probes) == len(document['branches'])
            and body['branch'] == summary['match'], 'evidence mismatch')
    waiting = dict(zip((p['tape_frames'] for p in probes), zip(probes, document['branches'])))
    require(len(waiting) == len(probes), 'two forks at one decision')
    run, _ = reopen(pool, job, options, snapshot, summary['match'])
    forks = 0
    for i, frame in enumerate(body['tape']):
        require(not frame['forced'], 'non-natural source')
        if i in waiting:
            probe, group = waiting.pop(i)
            if branches:
                forks += _fork(run, seat, probe, group)
            else:
                require(run.snapshot()['sha256'] == probe['start'], 'branch snapshot mismatch')
        run.step(ticks=frame['ticks'])
        require(run.tape[-1] == frame, 'divergent replay')
    require(not waiting, 'a fork outside the recorded game')
    require(run.snapshot()['sha256'] == snapshot['sha256'], 'incomplete restoration')
    require(digest(run.decisions) == digest(document['decisions']), 'decision mismatch')
    turn = run.session.turn
    require([turn.status, list(turn.winners), run.ending, run.session.time]
            == [summary['status'], summary['winners'], summary['ending'], summary['seconds']],
            'the replay ended differently')
    for role, side in (('subject', seat), ('opponent', job['against'])):
        require(digest(games._outcomes(run, side)) == digest(summary[role]), 'another account of the '+role)
    stored = read(Path(root)/'games'/summary['artifact']/'recording.json.gz', summary['recording'])
    require(digest(_inputs(run, seat, options, document['branches'])) == digest(stored),
            'seat rows of another game')
    return dict(summary=digest(summary), match=summary['match'], snapshot=snapshot['sha256'], ending=summary['ending'],
                frames=len(body['tape']), decisions=len(document['decisions']), probes=len(probes), forks=forks,
                branches=branches)
