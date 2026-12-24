"""Small deterministic protocol fixtures. Never use these as training examples."""
from importlib.util import find_spec
import unittest

from training.loop import comparison, shards
from training.loop.branches import EXECUTION, _production, execution_group
from training.loop.rewards import bounds
from training.loop.runner import Runner
from training.loop.protocol import digest

def simulator_available():
    # An uninitialized gitlink can look like a Python namespace package.
    # Probe the actual required modules. Do not catch import-time faults in
    # an existing implementation: a broken simulator must fail its tests.
    return find_spec('sim') is not None and all(
        find_spec(name) is not None for name in ('sim.rules', 'sim.session'))


def declared(plan, book=None):
    """A fixture on a simulator that came after the 'engine' field names it, as any new study has to."""
    import json
    from pathlib import Path
    from training.loop import engines
    if simulator_available() and engines.kernel() not in engines.UNDECLARED:
        new = Path(__file__).resolve().parents[1]/'experiments/learning/siege-hold-v2.json'
        from sim.match import openings
        pin = plan['engine'] = json.loads(new.read_bytes())['engine']
        plan['profile'] = dict(rules=pin['rules'], book=digest(openings(book)))
    return plan


def siege_profile(folder):
    """The castle-push rules and book, as 'loop_siege_course profile' writes them."""
    import json
    from siege_cases import course_tool
    from sim.rules import Rules
    course = course_tool()
    plan = course.load(course.COURSE.with_name('siege-course-v4.json'))
    for name, value in (('match.rules.json', Rules.load().export()), ('combined.json', course.book(plan))):
        (folder/name).write_text(json.dumps(value), encoding='utf8')
    return folder


SIM = unittest.skipUnless(simulator_available(), 'initialize AOE2_sim (sim.rules and sim.session)')
ENGINE = digest('synthetic-engine')
REFERENCE = digest('synthetic-pool')


def executed(row, paid=None, *, orders=None):
    """A hand-written receipt of one decision window. By default each action buys something else."""
    action = row['action']
    bought = [[f'item-{action}' if paid is None else paid, 'train', [0, 10, 0, 0]]] if paid != '' else []
    issued = digest(['issued', action if orders is None else orders])
    lines, n = digest(bought), len(bought)
    return dict(schema=EXECUTION, stop=row['stop'], complete=True, production=_production(action),
                submitted=1, accepted=1, rejected=0, accepted_digest=issued, paid=n, paid_digest=lines,
                line_paid=n, line_paid_digest=lines, charged=n, turns=[[0, issued, lines, []]],
                ending=None if row['target'] == 'unresolved' else 'conquest')


def probe(a):
    """What the recording game noted about one complete intervention audit."""
    out = dict(requested=None, status='branched', start=a['start'], tick=a['tick'],
               choices=[t['action'] for t in a['attempts']], execution=execution_group(a['attempts'], a['tick']))
    if 'comparison' in a:
        out.update(comparison=a['comparison'], attempts=digest(a['attempts']))
    return out


def played(ds):
    """Summaries of the games behind hand-written Q data."""
    games = {}
    for a in ds['audits']:
        games.setdefault(a['match'], []).append(a)
    return [dict(match=match, engine=ds['engine'], pool=ENGINE, hash=digest([match, 'whole game']),
                 evidence=digest([match, 'evidence']), status='win', winners=[batch[0]['seat']],
                 ending='conquest',
                 source='sim' if batch[0]['source'] == 'sim-branch' else 'synthetic',
                 job=dict({k: batch[0][k] for k in ('family', 'seed', 'split', 'seat')},
                          salt=ds['salt'], against=3-batch[0]['seat']),
                 subject=dict(target='win'), opponent=dict(target='loss'), probes=[probe(a) for a in batch])
            for match, batch in games.items()]


def q_audit(*, family, seed, split, match, seat=1, targets=('win', 'loss'), tick=60):
    """One complete intervention audit."""
    trials = [dict(action=k, target=e, stop=tick+30, match=digest([match, tick, [(seat, k)]]),
                   final=digest([match, k, e]), order_digest=digest(['order', k]))
              for k, e in enumerate(targets)]
    trials = [dict(t, execution=executed(t)) for t in trials]
    return dict(source='sim-branch', family=family, split=split, seed=seed, tick=tick,
                continuation=digest('rule'), match=match, legal=list(range(len(targets))),
                start=digest([match, 'start']), seat=seat, censored='unresolved' in targets,
                bounds={str(k): list(bounds(e)) for k, e in enumerate(targets)},
                comparison=comparison.compare(trials), count=len(trials), attempts=trials)


def fork(summary, **options):
    """Give one hand-written game a recorded intervention. Returns its audit."""
    j = summary['job']
    a = q_audit(family=j['family'], seed=j['seed'], split=j['split'], match=summary['match'], seat=j['seat'], **options)
    summary['probes'] = [*summary['probes'], probe(a)]
    return a


def q_index(protocol, split, results, audits, keys):
    """The index shards.build would write for one intervention per game."""
    chunks = [dict({k: a[k] for k in ('family', 'match', 'seed', 'split')}, source='sim', key=key,
                   groups=int(bool(comparison.labelled(a))), audits=[a],
                   stats=dict(families=int(bool(comparison.labelled(a))), attempted_families=1, episodes=1,
                              samples=len(comparison.labelled(a)), censored=int(a['censored']),
                              source='sim-branch', **comparison.counts([a])))
              for a, key in zip(audits, keys, strict=True)]
    return dict(schema=shards.SCHEMA, task='q', split=split, behavior=None, results=digest(results),
                salt=protocol['plan']['salt'], reference=protocol['reference'], engine=protocol['engine'],
                chunks=chunks, untriggered=[])


def scenario(limit=12, decisive=False):
    config = {
        'schema': 'sim.scenario.v1', 'hz': 2, 'limit_s': limit, 'map': ['.'*48 for _ in range(30)],
        'slots': [dict(id=1, stock=[600, 600, 600, 50], age=2), dict(id=2, age=2)],
        'units': [dict(label='tc', owner=1, kind='town_center', pos=[6, 6]),
                  dict(label='ar', owner=1, kind='range', pos=[11.5, 6.5]),
                  dict(label='ar2', owner=1, kind='range', pos=[15.5, 6.5]),
                  dict(label='army', owner=1, kind='archer', pos=[18.5, 8.5]),
                  dict(label='red', owner=2, kind='skirmisher', pos=[23.5, 8.5])]}
    if decisive:
        config['victory'] = 'last_standing'
        config['units'][-2]['kind'] = 'knight'
        config['units'][-1].update(hp=1, pos=[19.5, 8.5])
    return config


def micro(config=None, subject=None, **kwargs):
    opts = dict(mode='scenario', seed=81, family='synthetic-micro', salt='test',
                source='synthetic', interval=3, engine=ENGINE)
    opts.update(kwargs)
    slots = {1: dict(kind='base', tactics=True) if subject is None else subject, 2: dict(kind='hold')}
    return Runner(scenario() if config is None else config, slots, **opts)


def complete(run):
    while not run.session.done:
        run.step()
    return run
