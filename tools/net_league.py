"""Pre-register and run a paired study in a clean independent AOE2_sim checkout.

Use python -m tools.net_league. The fixed schedule interleaves controls, the
0.6.6 integer model and a rule that takes every admissible action. Nothing in
this module runs the official game, translates a teacher or trains a model.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from tools import (net_arena_report, net_capture, net_match, net_match_hosts,
                   net_match_policy, net_pair_schedule, net_team_payoff, project_data)

SCHEMA = 'ab.league.v1'
FILES = ('match.rules.json', 'combined.json')
SOURCES = ('net_league', 'net_match', 'net_match_policy', 'net_team_payoff', 'net_decode',
           'net_range', 'net_colony', 'net_pace', 'net_pair_schedule', 'net_capture')
OPPONENTS = (('sim-skirm',), ('sim-skirm', 'sim-raid'))
REFERENCE, NETWORK, RULE = net_match_policy.ARMS


def encode(x):
    return (json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(x):
    return sha256(encode(x)).hexdigest()


def schedule(seeds, candidate):
    return net_pair_schedule.plan(reference=REFERENCE, candidate=candidate, maps=['open'],
                                  opponents=OPPONENTS, allies=['sim-raid'], seeds=seeds)


def games(seeds):
    a, b = schedule(seeds, NETWORK), schedule(seeds, RULE)
    batch = []
    for i in range(0, len(a), 2):
        if a[i] != b[i] or a[i+1]['block'] != b[i+1]['block']:
            raise ValueError('cannot share unmatched controls')
        batch.extend((a[i], a[i+1], b[i+1]))
    return sorted(batch, key=lambda g: g['seed'])


def identify(game):
    return game['players'][game['slot']-1]


def check_engine(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args]).decode().strip()
    if (git('rev-parse', 'HEAD') != net_arena_report.ENGINE or git('status', '--porcelain')
            or not (root / 'sim/__init__.py').is_file()):
        raise ValueError('expected clean pinned AOE2_sim repository')


def hashes(profile, model):
    source = {n: sha256(Path(__file__).with_name(n+'.py').read_text('utf8').encode()).hexdigest()
              for n in SOURCES}
    return dict(engine=net_arena_report.ENGINE, sources=source,
                profile={p: sha256((profile/p).read_bytes()).hexdigest() for p in FILES},
                weights=sha256(model.read_bytes()).hexdigest())


def freeze(profile, model, *, start, count, limit):
    if any(type(i) is not int or i < 1 for i in (start, count, limit)):
        raise ValueError('positive start, count and duration required')
    net_capture.read_wide(model)
    files = hashes(profile, model)
    seeds = list(range(start, start+count))
    batch = games(seeds)
    names = sorted({p for g in batch for p in g['players']})
    entries = [dict(id=n, kind='proxy', verified=True, version=SCHEMA,
                    sha256=digest([n, files])) for n in names]
    return dict(schema=SCHEMA, files=files, seeds=seeds, games=batch, limit=limit,
                roster=net_match_hosts.validate(entries, host='simulation'),
                primary='net minus rule in enemy minus friendly losses per teammate',
                secondary='net minus off, rule minus off, balance and adjudicated outcomes',
                analysis='all blocks by mode, map-seed bootstrap, 2000 draws seed 735',
                exclusions='no dropped matches; reject incomplete blocks',
                timeout='report separately; score 0.5, never a win',
                promotion='none; proxy feasibility and diagnostics only')


def load_model(root, profile, model):
    sys.path.insert(0, str(root))
    try:
        import sim
        from sim.match import openings
        from sim.rules import Rules
        if Path(sim.__file__).resolve() != root / 'sim/__init__.py':
            raise ValueError('wrong simulation engine loaded')
        return (Rules.load(profile/FILES[0]), openings(profile/FILES[1]),
                net_capture.read_wide(model))
    finally:
        sys.path.pop(0)


def _worker(root, profile, model, locked):
    global _inputs
    if hashes(profile, model) != locked:
        raise ValueError('experiment inputs have changed')
    _inputs = load_model(root, profile, model)


def play(game, limit):
    result = net_match.play(game, *_inputs, limit=limit)
    report = result['report']
    result.update(net_team_payoff.score(report, game['slot']), winners=report['winners'])
    return result


def save(directory, kind, item):
    artifact = project_data.publish('simulations', kind, lambda path: path.write_bytes(encode(item)),
                                    directory=directory)
    project_data.verify(artifact.parent)
    return artifact.parent.name


def existing(directory, plan):
    """Reload complete games only from this exact protocol, including model and code."""
    key = digest(plan)
    expected = {digest(g) for g in plan['games']}
    found = {}
    for folder in sorted((directory/'simulations').glob('*-league-'+key[:20]+'-*')):
        project_data.verify(folder)
        record = json.loads((folder/'result.json').read_bytes())
        k = digest(record['game'])
        if record['plan'] != key or k not in expected or k in found:
            raise ValueError('unmatched or duplicate record')
        found[k] = record
    return found


def run(args):
    root = args.sim_root.resolve(strict=True)
    check_engine(root)
    directory = project_data.data_root(args.data_dir)
    model = directory/'training/ab-net-066-v1/model.json'
    profile = args.profile.resolve(strict=True)
    plan = freeze(profile, model, start=args.start, count=args.count, limit=args.limit)
    key = digest(plan)
    found = existing(directory, plan)
    if args.resume != key and (found or args.resume is not None):
        raise ValueError(f'resume requires matching --resume {key}')
    name = save(directory, 'league-plan', plan)
    todo = [g for g in plan['games'] if digest(g) not in found]
    total = len(plan['games'])
    print(key, name, 'pending', len(todo), 'of', total, flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker,
                             initargs=(root, profile, model, plan['files'])) as pool:
        futures = {pool.submit(play, g, plan['limit']): g for g in todo}
        try:
            for i, future in enumerate(as_completed(futures), len(found)+1):
                result = future.result()
                if result['game'] != futures[future]:
                    raise ValueError('worker returned a different game')
                result['plan'] = key
                save(directory, 'league-'+key[:20], result)
                if i % 6 == 0 or i == total:
                    print(f'{i}/{total}', flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    check_engine(root)
    if hashes(profile, model) != plan['files'] or len(existing(directory, plan)) != total:
        raise ValueError('inputs changed or batch incomplete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sim-root', required=True, type=Path)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--start', type=int, default=741000)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--limit', type=int, default=2100)
    parser.add_argument('--resume')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
