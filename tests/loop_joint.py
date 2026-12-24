"""Record one tiny public study on the pinned external engine. Run by test_loop_sim_joint only.

    python -I -S -B -c "<bootstrap>" ENGINE BOT OUTPUT

Everything except the opening is the ordinary BOT path: the frozen Study, Experiment.reference,
the visible rule as demonstrator, the real menus, branches and shard writers. The opening is a
hand-written scene, because a full match would take far longer to end. These few games are
fixtures. They are not a training sample and say nothing about playing strength.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from training.loop import archive, games, study
from training.loop.experiment import Experiment
from training.loop.protocol import digest
from training.loop.runner import Runner

KINDS = ('win', 'loss', 'race', 'clock')  # one opening of each per partition
WIDTH = 48


def plan():
    p = study.load_plan()
    p.update(name='joint', salt='public-joint-scene', first_seed=500, teach='rule',
             known=['base'], unseen=['screen-pressure'], anchors=['base'])
    # The subject takes both seats, and every opening is also played with the sides mirrored.
    p['cases'] = [dict(name=name, lineup=lineup, game=dict(teams=[1, 2], hz=2, limit_s=60))
                  for name, lineup in (('first', ['@', '?']), ('second', ['?', '@']))]
    p['settings'].update(economy_s=15, probes=[0, 15], alternatives=3)
    p['gate'].update(min_families=2, draws=100)
    p['families'] = dict(train=4, dev=4, calibration=4, qualify=2, assessment=2, league=2)
    p['policy'].update(families_per_update=2, updates=1, dev_per_update=1)
    p['learner'].update(min_families=2, max_censored=.5, device='cpu', width=8, batch=8)
    for task in ('clone', 'value', 'q'):
        p['learner']['tasks'][task].update(epochs=1)
    # Only the race separates outcomes, so one opening per partition can carry a Q contrast.
    p['learner']['tasks']['q'].update(min_families=1)
    return p


def scene(kind, home, *, reverse, hz, limit_s):
    """A range and a stable, and riders that set out from the other side.

    win: the guard kills a scout. loss: knights kill a lone archer. clock: nobody comes.
    race: a wounded scout razes everything unless the first decision pays for a soldier.
    Nearly ruined buildings let a real conquest fit into one minute.
    """
    away = 3-home

    def at(x, y):
        return [WIDTH-x if reverse else x, y]
    guard = dict(win=['knight']*3, loss=['archer'], clock=['knight'], race=[])[kind]
    raid = ['knight']*4 if kind == 'loss' else ['scout']
    hp = dict(loss=(10, 10, 10), race=(35, 35, 35)).get(kind)
    buildings = [('house' if kind == 'race' else 'town_center', (8, 12)), ('stable', (11.5, 15.5)),
                 ('range', (11.5, 8.5))]
    units = [dict(label=k, owner=home, kind=k, pos=at(*xy), **(dict(hp=hp[i]) if hp else {}))
             for i, (k, xy) in enumerate(buildings)]
    units += [dict(label=f'guard{i}', owner=home, kind=k, pos=at(15.5, 11+i)) for i, k in enumerate(guard)]
    units += [dict(label=f'raid{i}', owner=away, kind=k, pos=at(39.5 if kind == 'win' else 35.5, 10.5+i),
                   **(dict(hp=6) if kind == 'race' else {})) for i, k in enumerate(raid)]
    orders = [dict(owner=home, actor=f'guard{i}', verb='guard') for i in range(len(guard))]
    orders += [dict(owner=home, actor=k, verb='rally', point=at(9.5, 14)) for k in ('range', 'stable')]
    if kind != 'clock':
        orders += [dict(owner=away, actor=f'raid{i}', verb='assault',
                        point=at(*((8, 14.5) if kind == 'race' else (13.5, 12)))) for i in range(len(raid))]
    return dict(schema='sim.scenario.v1', hz=hz, limit_s=limit_s, victory='conquest',
                map=['.'*WIDTH for _ in range(24)], units=units, orders=orders,
                systems=dict(construction=dict(rally_verb='assault')),
                slots=[dict(id=k, age=3, stock=[600, 600, 600, 100] if k == home else [0]*4) for k in (1, 2)])


class Scene(Runner):
    """The real runner. Only the generated match map is replaced by the scene of this opening."""
    kinds = {}

    def __init__(self, config, players, *, seed, reverse=False, mode='match', interval=None, **options):
        if mode == 'match':
            home, = (k for k, c in players.items() if c['kind'] == 'fixed')
            config = scene(self.kinds[seed], home, reverse=reverse, hz=config['hz'], limit_s=config['limit_s'])
            reverse, mode, interval = False, 'scenario', 1
        super().__init__(config, players, seed=seed, reverse=reverse, mode=mode, interval=interval, **options)


def origins(run):
    """Both controllers only ever received their own View, see Runner._proposal."""
    return {str(k): dict(controller=digest(c), input='seat-view', assists=[], approximations=[],
                         diagnostic=False) for k, c in run.players.items()}


def debits(run, start=0):
    """What BOT itself attributed to each seat, for comparison with the engine's own evidence."""
    return [[j['paid'], j['owner'], j['item'], list(j['cost'])] for j in run.ledger.jobs[start:]
            if j['paid'] is not None]


def record(out):
    from tools import rl_training_eligibility as rl
    s = study.Study(plan())
    Scene.kinds = {seed: KINDS[i] for name in ('train', 'dev', 'calibration')
                   for i, seed in enumerate(s.seeds[name])}
    ex = Experiment(s, out/'rl-loop')
    facts = dict(study=ex.home.name, engine=rl.engine_fingerprint(), games=[], forks=[])
    evidence = out/'evidence'
    evidence.mkdir()

    def save(name, run, job):
        blob = run.session.dumps()
        (evidence/f'{name}.json').write_bytes(blob)
        rl.write(rl.export(blob, family=job['family'], origins=origins(run)), evidence/name)
        return dict(archive=str(evidence/f'{name}.json'), evidence=str(evidence/name), family=job['family'],
                    origins=origins(run), seat=job['seat'])

    with patch.object(games, 'Runner', Scene):
        facts['counts'] = ex.reference()
        pool = s.pool()
        for split in ('train', 'dev'):
            root = ex.home/'reference'/split
            for n, summary in enumerate(archive.read(root/'results.json.gz')):
                job = summary['job']
                run = archive.restore_at(root, pool, summary)
                name = f'{split}-{n}'
                facts['games'].append(dict(
                    name=name, split=split, kind=Scene.kinds[job['seed']], case=job['case']['name'],
                    reverse=job['reverse'], match=summary['match'], hash=summary['hash'],
                    target=summary['subject']['target'], debits=debits(run), item=save(name, run, job)))
                if split != 'train' or job['reverse']:
                    continue
                # Rebuild every recorded sibling from its parent, as an auditor would.
                groups = archive.read(root/'games'/summary['artifact']/'evidence.json.gz')['branches']
                for g, group in enumerate(groups):
                    siblings = []
                    for row in group:
                        arm = archive.restore_at(root, pool, summary, branch=row['start'])
                        mark = len(arm.ledger.jobs)
                        arm.step({row['seat']: row['action']})
                        while not arm.session.done:
                            arm.step()
                        if arm.session.checksum != row['final']:
                            raise ValueError('a sibling did not repeat')
                        siblings.append(dict(
                            action=row['action'], target=row['target'], final=row['final'], tick=row['tick'],
                            execution=row['execution'],
                            debits=[d for d in debits(arm, mark) if d[0] == row['tick']],
                            item=dict(save(f'{name}-{g}-{row["action"]}', arm, job), tick=row['tick'])))
                    facts['forks'].append(dict(game=name, kind=Scene.kinds[job['seed']], siblings=siblings))
    (out/'facts.json').write_text(json.dumps(facts), encoding='utf8')
