"""Independent combat targets for the Feudal, native archer replacement study."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess

from tools import net_arena as arena, net_arena_report as report, project_data
from training.net_field_panel import reinforce

BATCH = 64
SPLITS = {'train': 24, 'valid': 6, 'test': 8}
LABELS = ('archer', 'skirmisher', 'spearman', 'scout')
HORIZON = 24
PROTOCOL = 'ab.range.fog.v1'
SEED = 671028


@lru_cache(maxsize=1)
def design():
    """Split by full roster, not by economy sample, seed or orientation."""
    rng = random.Random(SEED)
    seen, truths, batches = set(), set(), {}
    for split, count in SPLITS.items():
        for part in range(count):
            entries = []
            while len(entries) < BATCH:
                i = len(entries)
                arch = rng.randint(4, 15)
                mine = (arch, rng.randrange((arch + 1) // 2))
                # Half pure ranged, one quarter spears, one quarter scouts.
                melee = rng.randint(1, 6)
                known = (rng.randint(0, 15), rng.randint(2, 15),
                         melee if i % 4 == 2 else 0, melee if i % 4 == 3 else 0)
                actual = known
                if i % 8 >= 4:
                    # Stale sightings. No visibility of these hidden labels at inference.
                    actual = tuple(rng.randint(n // 3, n + 1) if n else 0 for n in known)
                if (not sum(actual) or mine + known in seen or mine + actual in truths):
                    continue
                seen.add(mine + known)
                truths.add(mine + actual)
                entries.append(dict(own=list(mine), known=list(known), actual=list(actual),
                                    noisy=i % 8 >= 4, distance=rng.choice((5, 9)),
                                    tactic=rng.choice(('focus', 'kite')),
                                    seed=rng.randrange(1, 2**31)))
            batches[split, part] = entries
    return batches


def run(sim_root, profile, split, part, *, limit=None):
    return play_entries(sim_root, profile, split, part, design()[split, part][:limit])


def play_entries(sim_root, profile, split, part, entries):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(sim_root), *args]).decode().strip()
    if git('rev-parse', 'HEAD') != report.ENGINE or git('status', '--porcelain'):
        raise ValueError('need the clean, pinned simulator checkout')
    engine, rules, systems, settings = arena.load(sim_root, profile)
    if settings != report.SYSTEMS:
        raise ValueError('unexpected system settings')
    rows = []
    expected = dict(report.VALUES,
                    spearman=dict(cost=[26, 19, 0, 0], seconds=22),
                    scout=dict(cost=[80, 0, 0, 0], seconds=30))
    values = None
    for case in entries:
        enemy = {k: n for k, n in zip(LABELS, case['actual'], strict=True) if n}

        def force(units, tactic):
            return engine.Army(units, tactic, civ='byzantines', age=2)

        row = {'case': case}
        for unit in (4, 7):
            own = reinforce(case, unit)
            cfg = engine.Arena(force(own, case['tactic']), force(enemy, 'focus'), terrain='open',
                               distance=case['distance'], limit_s=HORIZON, interval=.5,
                               hz=10, jitter=.15, systems=systems)
            if values is None:
                w, _ = engine.setup(cfg, seed=case['seed'], rules=rules, trace=False)
                values = {k: dict(cost=list(t.cost), seconds=t.seconds)
                          for k, t in w.players[1].types.items() if k in expected}
                if values != expected:
                    raise ValueError('local unit profile mismatch')
            row[str(unit)] = []
            for reverse in (False, True):
                result = engine.play(cfg, seed=case['seed'], rules=rules, reverse=reverse)
                row[str(unit)].append(arena.exchange(result, values, own, enemy))
        row['paired'] = arena.paired(row)
        rows.append(row)
    return dict(schema=PROTOCOL, engine=report.ENGINE, fingerprint=arena.PROFILE,
                systems_sha256=settings, limit_s=HORIZON, split=split, part=part,
                values=values, rows=rows)


def verify(record, split, part):
    if (record['schema'] != PROTOCOL or record['split'] != split or record['part'] != part
            or record['engine'] != report.ENGINE or record['fingerprint'] != arena.PROFILE
            or record['systems_sha256'] != report.SYSTEMS or record['limit_s'] != HORIZON
            or [r['case'] for r in record['rows']] != design()[split, part]
            or any(row['paired'] != arena.paired(row) for row in record['rows'])):
        raise ValueError('incomplete or inconsistent drill partition')


def seal(record, directory=None):
    split, part = record['split'], record['part']
    verify(record, split, part)
    def write(path):
        path.write_text(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False) + '\n', encoding='utf8', newline='\n')
    path = project_data.publish('simulations', f'ab-range-{split}-{part}', write, directory=directory)
    project_data.verify(path.parent)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--sim-root', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--part', type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.part < SPLITS[args.split]:
        parser.error('part out of range')
    path = seal(run(args.sim_root, args.profile, args.split, args.part))
    print(path, sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
