"""Handwritten one-frame archive for the land reader. No engine, assets or learned parameters."""
import json
from types import SimpleNamespace as NS

from four_net import terminal
from land_ppo import plan
from pi_ppo import parents
from tests.test_standard_domain import COST, PUBLIC, ledger
from training.loop import actions, archive, data, identity, observation, pool, representation
from training.loop.protocol import digest, sealed
from training.referee_data import replay, schema
from test_loop_credit import X, seat_state

WARM = dict(tensors={'actor.compare.fixture': [0.]})
KEY = digest(WARM)


def actors(p):
    entries = {name: b['entry'] for name, b in p['bindings'].items()}
    entries['behavior'] = pool.entry('learned', 'checkpoint', sha256=KEY, scope='period')
    output = dict(pi=[float(i == 6) for i in range(40)], critic=0.)
    model = NS(sha256=KEY, infer=lambda *args, **kw: output)
    return NS(engine=p['engine'], entries=entries, identity=digest(entries), models={KEY: model},
              policy_id=lambda n: p['bindings'][n]['policy'])


def parent(a, job, opts):
    """State the on-disk wire format explicitly. Feed only the hold path of the updater."""
    players = {str(i): dict(a.entries[n]['controller']) for i, n in enumerate(job['actors'], 1)}
    strategies = [a.entries[n]['strategy'] for n in job['actors']]
    players['1'].update(sample=True, stream=opts['stream'])
    spec = dict(mode='match', seed=job['seed'], reverse=job['reverse'], interval=3, **PUBLIC,
                config=dict(plan.GAME, strategies=strategies))
    header = dict(version=identity.VERSION, action_schema=actions.ACTIONS_ID, observation=observation.SCHEMA,
                  structured=representation.SCHEMA_ID, period=15, source='sim', players=players, engine=a.engine,
                  specification=json.dumps(spec), family=job['family'], salt=job['salt'])
    match = identity.match(header)
    log, raw = ledger()
    # The public Ledger already has two paid, completed training orders.
    log.rows[0]['issued'][1]['item'] = log.jobs[0]['item'] = log.jobs[0]['produced'] = 'archer'
    raw['events'][0]['item'] = raw['events'][3]['kind_name'] = 'archer'
    decisions = []
    for i, row in enumerate(log.rows, 1):
        key = digest([match, i, 0, 0])
        state, x = seat_state(), list(X)
        x[-len(observation.FIELDS)+1] = .25
        x[-3] = -1.
        state['tables']['context'][0][0][1] = round(2/6, 6)
        state['tables']['history'][-1][0][1:len(observation.FIELDS)] = x[-len(observation.FIELDS):-3]+x[-2:]
        state['choices'][1] = 6
        for option, index in zip(state['tables']['options'], state['choices'], strict=True):
            option[1][:2] = actions.ACTIONS[index]
        choice = 6 if i == 1 else 0
        row.update(decision=key, suggested=choice, action=choice, mask=[k in (0, 6) for k in range(40)],
                   selected=list(actions.ACTIONS[choice]),
                   blocked={str(k): 'disabled' for k in range(40) if k not in (0, 6)},
                   permission='accepted', mandate='archer_full' if i == 1 else 'delegate', waiting=False)
        log.jobs[i-1]['decision'] = key
        decisions.append(dict(row, id=key, match=match, hz=2, family=job['family'], seed=job['seed'],
                              split='train', source='sim', forced=False, probability=1., expert=6, counter=0,
                              behavior=KEY if i == 1 else players['2']['kind'], x=x, state=state,
                              outputs=a.models[KEY].infer() if i == 1 else None))
    last = dict(ticks=6, state=digest('world'))
    tape = [dict(ticks=6, frame=digest(last), forced={}, decisions=digest(decisions))]
    snap = sealed(dict(header, branch=match, tape=tape, session=digest('session'),
                       execution=digest([log.rows, log.jobs])))
    game = NS(session=NS(done=True, tick=6), error=None, intervened=False, match=match,
              players={1: players['1']}, label=lambda _: 'win', family=job['family'], seed=job['seed'],
              partition='train', source='sim', decisions=decisions, ending='conquest',
              _header=lambda: header, snapshot=lambda: snap)
    inputs = dict(ppo=[data.episode(game, 1, 'ppo', behavior=KEY)])
    context = dict(map=dict(width=48, height=48), players=[
        dict(side=i, civ='generic', age=1, stock=plan.GAME['stock'], population_cap=200, techs=[],
             controller=dict(type=c['kind'], version=replay.controller_version(c, strategies[i-1])))
        for i, c in enumerate(players.values(), 1)],
        rules=dict(hz=2, limit_s=5400, victory='conquest', at_time_limit='timeout',
                   fingerprint=schema.PIN_V4['rules']))
    grid = [[[0]*schema.GRID for _ in range(schema.GRID)] for _ in schema.GRID_CHANNELS]
    frames = [dict(match_id=match, family=job['family'], split='train', tick=0, hz=2, sample_reason='opening',
                   context=context, players=[dict(side=i, values=[0.]*len(schema.FEATURE_NAMES),
                         mask=[0]*len(schema.FEATURE_NAMES), grid=grid, grid_mask=grid) for i in (1, 2)])]
    damage = [dict(event='damage', tick=4, damage=10, actor=1 << 32, target=2 << 32)]
    final = dict(snapshot=snap['sha256'], session=digest('session'), world=last['state'], match=match,
                 tick=6, context=context, frame=last, end=dict(status='win', winners=[1], reason='conquest'),
                 standard=digest(raw), damage=digest(damage))
    doc = dict(snapshot=snap, terminal=final, global_frames=frames, damage=damage, standard=raw,
               terminal_seal=terminal.attach(snap, final, frames)['sha256'], decisions=decisions,
               execution=log.rows, jobs=log.jobs, probes=[], branches=[])

    def stats(i, item):
        return dict(target='win' if i == 0 else 'loss', decisions=1, produced={item: 1}, income=10,
                    delivered=[10, 0, 0, 0], accepted_trace=digest([[0, o] for o in log.rows[i]['issued']]),
                    paid_trace=digest([[0, log.jobs[i]['actor'], item, 'train', COST]]))

    summary = dict(job=job, pool=a.identity, engine=a.engine, source='sim', probes=[], diagnostics={},
                   actor=KEY, opponent_id=a.policy_id(job['opponent']), match=match, hash=digest('session'),
                   seconds=3, status='win', winners=[1], ending='conquest', economy=None,
                   subject=stats(0, 'archer'), opponent=stats(1, 'villager'),
                   evidence=digest(doc), recording=digest(inputs))
    return summary, doc, inputs


def publish(root, a, job, opts):
    s, doc, recording = parent(a, job, opts)
    folder = parents._folder(root, a, job, opts)
    s.update(artifact=folder.name, cpu_ns=10**9)
    archive.write(folder/'evidence.json.gz', doc)
    archive.write(folder/'recording.json.gz', recording)
    archive.write(folder/'summary.json.gz', s)
    return parents._check(root, a, job, opts, publish=True)


def worker(root, p, opts, i, job):
    """Spawn-safe handwriting only. Exercise the real parent and its sidecars."""
    _, receipt = publish(root, actors(p), job, opts)
    return dict(job=digest(job), receipt=digest(receipt), recovery=False)
