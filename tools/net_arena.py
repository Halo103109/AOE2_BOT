"""Matched one-unit reinforcements using an independent, local AOE2_sim."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from tools import project_data

SEEDS = (1917, 1941, 1973, 2017, 2041, 2073)
PROFILE = 'cbefa8024c398bab936547d7f554dfc9beec48431e8ffc9849f5164749387d9e'
KINDS = ('archer', 'skirmisher', 'villager')


def load(sim_root, folder):
    root = sim_root.resolve(strict=True)
    sys.path.insert(0, str(root))
    try:
        import sim
        from sim import arena
        from sim.rules import Rules
        if Path(sim.__file__).resolve() != root / 'sim/__init__.py':
            raise ValueError('wrong simulator checkout')
    finally:
        sys.path.pop(0)
    audit = json.loads((folder / 'audit.json').read_bytes())
    rules_path, settings = folder / 'combat.rules.json', folder / 'systems.json'
    if audit['build'] != 188329 or audit['fingerprint'] != PROFILE:
        raise ValueError('expected local combat-v1 build 188329')
    for k, path in [('rules', rules_path), ('systems', settings)]:
        if sha256(path.read_bytes()).hexdigest() != audit[k + '_sha256']:
            raise ValueError(f'{k} do not match profile')
    rules = Rules.load(rules_path)
    if rules.fingerprint != PROFILE:
        raise ValueError('rules changed')
    return arena, rules, json.loads(settings.read_bytes()), audit['systems_sha256']


def exchange(record, values, own, enemy):
    """Opponent HP value removed less friendly HP value removed."""
    def initial(roster):
        return sum(n * sum(values[k]['cost']) for k, n in roster.items())
    p, q = (record['players'][k] for k in ('1', '2'))
    dealt = round(initial(enemy) - q['hp_value'], 4)
    received = round(initial(own) - p['hp_value'], 4)
    if min(dealt, received) < 0:
        raise ValueError('healing or altered starting army')
    return dict(dealt=dealt, received=received, margin=round(dealt-received, 4),
                kills=sum(q['lost'].values()), losses=sum(p['lost'].values()),
                seconds=record['time'], status=record['status'], winners=record['winners'])


def play_seed(sim_root, folder, seed, *, limit=None, seconds=40):
    from training.net_field_panel import cases, reinforce
    if seconds not in (12, 40):
        raise ValueError('expected the primary or follow-up horizon')
    if seed not in SEEDS:
        raise ValueError('use a registered seed')
    arena, rules, systems, settings_sha = load(sim_root, folder)
    values = None
    rows = []
    for case in cases()[:limit]:
        enemy = {u: n for u, n in zip(KINDS, case['enemy'], strict=True) if n}
        tactic = 'guard' if 'villager' in enemy else 'focus'
        def army(roster, style):
            return arena.Army(roster, style, civ='byzantines', age=2)
        result = {'case': case}
        for unit in (4, 7):
            own = reinforce(case, unit)
            config = arena.Arena(army(own, case['tactic']), army(enemy, tactic), terrain='open',
                                 distance=case['distance'], limit_s=seconds, hz=10, jitter=.15,
                                 interval=.5, systems=systems)
            if values is None:
                w, _ = arena.setup(config, seed=seed, rules=rules, trace=False)
                values = {k: dict(cost=list(t.cost), seconds=t.seconds)
                          for k, t in w.players[1].types.items() if k in KINDS}
            pair = []
            for reverse in (False, True):
                match = arena.play(config, seed=seed, rules=rules, reverse=reverse)
                pair.append(exchange(match, values, own, enemy))
            result[str(unit)] = pair
        rows.append(result)
    return dict(schema='ab.net.arena.v1', seed=seed, fingerprint=PROFILE,
                **({'limit_s': seconds} if seconds != 40 else {}),
                systems_sha256=settings_sha, values=values, rows=rows)


def paired(row):
    """Average the two mirrored margins first. Positive favors skirmisher."""
    if len(row['4']) != 2 or len(row['7']) != 2:
        raise ValueError('need both sides of both actions')
    return round(mean(r['margin'] for r in row['7']) - mean(r['margin'] for r in row['4']), 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--sim-root', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--seconds', type=int, choices=(12, 40), default=40)
    args = parser.parse_args()
    record = play_seed(args.sim_root, args.profile, args.seed, seconds=args.seconds)
    if len(record['rows']) != 48:
        raise ValueError('incomplete panel')
    path = project_data.save_json('simulations', 'ab-range-arenas', record)
    project_data.verify(path.parent)
    print('seed', args.seed, 'mean', round(mean(map(paired, record['rows'])), 3))
    print(path)


if __name__ == '__main__':
    main()
