"""Facts captured at the last SIM step. Cached facts also require deterministic replay."""
from __future__ import annotations

import json

from training.loop.splits import partition
from training.loop.protocol import digest, fingerprint, recorded, require, sealed, unseal
from training.referee_data import outcome, replay, schema


def capture(run, snapshot, tap):
    session = run.session
    world = session._world
    end = outcome.ending(world)
    require(session.done and world.tick == session.tick and end == dict(
        status=session.turn.status, winners=list(session.turn.winners), reason=run.ending),
        'world and final turn disagree')
    body = snapshot['body']
    context = replay.context(world, body, json.loads(body['specification']))
    final = dict(match=run.match, snapshot=snapshot['sha256'], session=session.checksum,
                 world=world.checksum(), tick=world.tick, frame=session._log[-1],
                 context=context, end=end)
    frames = []
    if tap is not None:
        raw, _, _ = tap.finish()
        frames = [dict(f, match_id=run.match, family=run.family, split=run.partition,
                       hz=world.hz, context=context) for f in raw
                  if {'opening', 'minute'}.intersection(f['sample_reason'].split('+'))]
    return final, frames


def attach(snapshot, final, frames):
    """Extend the last tape entry, preserving the exact native snapshot for PPO."""
    body = unseal(snapshot)
    tape = list(body['tape'])
    tape[-1] = dict(tape[-1], terminal=digest([final, frames]))
    return sealed(dict(body, tape=tape))


def native(doc):
    body = unseal(doc['snapshot'])
    tape = list(body['tape'])
    tape[-1] = dict(tape[-1])
    require(tape[-1].pop('terminal', None) == digest([doc['terminal'], doc['global_frames']]),
            'terminal facts differ from final tape entry')
    original = sealed(dict(body, tape=tape))
    require(original['sha256'] == doc['terminal']['snapshot'], 'changed native snapshot')
    return original


def check(doc, summary):
    """A score tiebreak is unresolved, even when the engine shows a single winner."""
    snap, final = native(doc), doc['terminal']
    body, job = snap['body'], summary['job']
    last, end = body['tape'][-1], final['end']
    ctx, tick = final['context'], final['tick']
    rules, game = ctx['rules'], job['case']['game']
    schema.check_context(ctx, [1, 2])
    spec = json.loads(body['specification'])
    for player in ctx['players']:
        k = player['side']
        cfg = body['players'][str(k)]
        version = replay.controller_version(cfg, spec['config']['strategies'][k-1])
        require(player['controller'] == dict(type=cfg['kind'], version=version)
                and player['population_cap'] == game['cap'] and player['age'] == game['ages'][k-1]
                and player['stock'] == game['stock'], 'different starting context')
    require(final['match'] == summary['match'] == body['branch']
            and final['session'] == body['session'] == summary['hash'] and fingerprint(final['session'])
            and fingerprint(final['world']) and last['frame'] == digest(final['frame'])
            and final['frame']['ticks'] == last['ticks']
            and rules['fingerprint'] == schema.PIN_V4['rules'] and rules['hz'] == game['hz']
            and rules['limit_s'] == game['limit_s'] and type(tick) is int and tick > 0
            and tick == summary['seconds']*game['hz'], 'unbound final state')
    winners, status, reason = end['winners'], end['status'], end['reason']
    require(isinstance(winners, list) and all(type(k) is int and k in (1, 2) for k in winners)
            and ((status == 'win' and len(winners) == 1) or (status in ('draw', 'timeout') and not winners))
            and (reason in outcome.NATURAL or reason in outcome.CLOCK)
            and (reason != 'time' or status == 'draw')
            and digest(end) == digest(dict(status=summary['status'], winners=summary['winners'],
                                          reason=summary['ending'])), 'unproven terminal result')
    labels = outcome.outcomes(end, (1, 2))
    for side, k in [('subject', job['seat']), ('opponent', job['against'])]:
        target, cause = labels[k]
        outcome.check_clock(dict(end_tick=tick, reason=cause, evidence=dict(engine_reason=reason)), rules)
        require(target != 'invalid' and target == summary[side]['target'] == recorded(summary, k),
                'terminal labels differ from engine')
    return labels[job['seat']][0]


def check_frames(doc, summary):
    """Only the real opening and preterminal minute boundaries can be scored."""
    job, final, frames = summary['job'], doc['terminal'], doc['global_frames']
    hz = job['case']['game']['hz']
    body = doc['snapshot']['body']
    require(job['stage'] == 'independent' and job['split'] == partition(job['family'], job['salt']) == 'test'
            and body['family'] == job['family'] and body['salt'] == job['salt']
            and job['seat'] == 2 and job['against'] == 1 and job['subject'] == 'candidate'
            and summary['source'] == body['source'] == 'sim'
            and summary['engine'] == schema.V4.build and frames, 'missing new independent frames')
    at, minute, wanted = 0, hz*schema.MINUTE_S, [0]
    for step in doc['snapshot']['body']['tape']:
        before, at = at, at+step['ticks']
        if at < final['tick'] and at//minute > before//minute:
            wanted.append(at)
    require([f['tick'] for f in frames] == wanted, 'missing or repeated scheduled G frame')
    for f in frames:
        schema.check_frame(f, schema.V4)
        require(f['match_id'] == final['match'] == summary['match'] and f['family'] == job['family']
                and f['split'] == 'test' and f['hz'] == hz and f['tick'] < final['tick']
                and [p['side'] for p in f['players']] == [1, 2] and f['context'] == final['context']
                and ('opening' if f['tick'] == 0 else 'minute') in f['sample_reason'].split('+'),
                'foreign G frame')
