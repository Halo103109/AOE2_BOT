"""Record the public short openings of test_loop_q_comparison on the pinned external engine.

The ordinary BOT path plays them: games.play, the real menus, branches and Q shards. Only the
opening is staged, see loop_joint. These games are fixtures, not training data. The two parts
share nothing, so the test records them side by side.
"""
from __future__ import annotations

import json
from unittest.mock import patch

import loop_joint
from training.loop import archive, games, shards, study

# mixed repeats the reported counterexample: seven openings won whatever is chosen, one real race.
# In race-1 every one of the three seeded choices ends, so nothing there is censored.
PARTS = dict(mixed=dict(alternatives=3, names=[f'win-{i}' for i in range(7)]+['race-1'],
                        forks=['win-0', 'win-1', 'race-1']),
             ends=dict(alternatives=2, names=[f'race-{i}' for i in range(8)]+[f'clock-{i}' for i in range(4)],
                       forks=['race-0', 'clock-0']))
SETS = dict(mixed=dict(mixed=PARTS['mixed']['names']),
            ends=dict(contrast=PARTS['ends']['names'][:8],
                      few=PARTS['ends']['names'][:7],
                      censored=PARTS['ends']['names'][4:]))
NAMES = sorted({n for p in PARTS.values() for n in p['names']})


class Scene(loop_joint.Scene):
    """Each opening also has its own starting stock, so that no two share a recording."""
    stocks = {}

    def __init__(self, config, players, **options):
        change = self.stocks[options['seed']] if options.get('mode', 'match') == 'match' else 0
        plain = loop_joint.scene

        def stocked(*args, **kwargs):
            spec = plain(*args, **kwargs)
            for slot in spec['slots']:
                if any(slot['stock']):
                    slot['stock'] = [n+change for n in slot['stock']]
            return spec
        with patch.object(loop_joint, 'scene', stocked):
            super().__init__(config, players, **options)


def record_partitions(out):
    """Two real races for each of train, dev and test. The test openings are public fixtures too."""
    plan = loop_joint.plan()
    plan['cases'] = plan['cases'][:1]
    s = study.Study(plan)
    seeds = {split: s.seeds[split][:2] for split in ('train', 'dev', 'test')}
    numbers = [seed for chosen in seeds.values() for seed in chosen]
    Scene.kinds = dict.fromkeys(numbers, 'race')
    Scene.stocks = {seed: 5*i for i, seed in enumerate(numbers)}
    pool = s.pool()
    with patch.object(games, 'Runner', Scene):
        for split, chosen in seeds.items():
            root = out/'reference'/split
            jobs = games.schedule(plan['cases'], chosen, ['rule'], ['base'], salt=plan['salt'], split=split,
                                  stage='reference', mirrors=(False,))
            results = archive.collect(root, pool, jobs, tasks=('q',), probes=[0, 15], alternatives=2,
                                      book=s.book, rules=s.rules)
            shards.build(root, 'q', results, reference=s.reference, engine=s.engine, split=split, salt=plan['salt'])


def record(out, part):
    if part == 'partitions':
        return record_partitions(out)
    from tools import rl_training_eligibility as rl
    chosen = PARTS[part]
    plan = loop_joint.plan()
    plan['families'].update(train=len(NAMES))
    plan['cases'] = plan['cases'][:1]
    s = study.Study(plan)
    seeds = dict(zip(NAMES, s.seeds['train'], strict=True))
    Scene.kinds = {seed: name.split('-')[0] for name, seed in seeds.items()}
    Scene.stocks = {seed: 5*i for i, seed in enumerate(seeds.values())}
    jobs = games.schedule(plan['cases'], [seeds[n] for n in chosen['names']], ['rule'], ['base'],
                          salt=plan['salt'], split='train', stage='reference', mirrors=(False,))
    root, evidence = out/'games', out/'evidence'
    evidence.mkdir(parents=True)
    common = dict(reference=s.reference, engine=s.engine, split='train', salt=plan['salt'])
    facts = dict(salt=plan['salt'], engine=rl.engine_fingerprint(), forks=[],
                 families={n: games.family(k) for n, k in seeds.items()})
    with patch.object(games, 'Runner', Scene):
        pool = s.pool()
        played = {r['job']['seed']: r for r in archive.collect(
            root, pool, jobs, tasks=('q',), probes=[0, 15], alternatives=chosen['alternatives'],
            book=s.book, rules=s.rules)}
        results = {n: played[seeds[n]] for n in chosen['names']}
        for name, members in SETS[part].items():
            archive.write(out/f'{name}.json.gz', games.assemble(
                'q', archive.records(root, [results[n] for n in members]), **common))
        # The same games through the shard writer that every study uses.
        shards.build(root, 'q', list(results.values()), **common)
        for name in chosen['forks']:  # rebuild every sibling from its parent, as an auditor would
            summary = results[name]
            groups = archive.read(root/'games'/summary['artifact']/'evidence.json.gz')['branches']
            for g, group in enumerate(groups):
                items = {}
                for row in group:
                    arm = archive.restore_at(root, pool, summary, branch=row['start'])
                    arm.step({row['seat']: row['action']})
                    while not arm.session.done:
                        arm.step()
                    if arm.session.checksum != row['final']:
                        raise ValueError('a sibling did not repeat')
                    path, blob = evidence/f'{name}-{g}-{row["action"]}', arm.session.dumps()
                    path.with_suffix('.json').write_bytes(blob)
                    rl.write(rl.export(blob, family=arm.family, origins=loop_joint.origins(arm)), path)
                    items[row['action']] = dict(
                        archive=str(path.with_suffix('.json')), evidence=str(path), family=arm.family,
                        origins=loop_joint.origins(arm), seat=row['seat'], tick=row['tick'])
                facts['forks'].append(dict(name=name, start=group[0]['start'], items=items))
    (out/'facts.json').write_text(json.dumps(facts), encoding='utf8')
