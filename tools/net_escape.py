"""Independent single-site test of an immediate withdrawal with three escape bearings."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import sys

from tools import net_arc as arc, net_early_run as parts, project_data

MODEL = '42d17a89b9ded8ee5afeb7279558d865d7c9370f5111b2c0fb82368eaf8fec0e'
SPLITS = {'test': 32}
BATCH = arc.BATCH
ANGLES = dict(straight=0, left=-60, right=60)
ACTIONS = ('focus', *ANGLES)


@lru_cache(maxsize=1)
def design():
    rng = Random(720317)
    blocked = set(json.loads(arc.EXCLUDE.read_bytes())['reserved'])
    blocked.update(arc.signature(arc.vector(c)) for b in arc.design().values() for c in b)
    if len(blocked) != 3276:
        raise ValueError('prior design changed')
    result = []
    for i in range(SPLITS['test']):
        group = []
        for unit in arc.UNITS:
            for fort in arc.FORTS:
                for crew in (0, 1):
                    for large in (False, True):
                        while True:
                            c = arc._sample(rng, unit, fort, crew, large)
                            k = arc.signature(arc.vector(c))
                            if k not in blocked:
                                break
                        first = 720000000 + (i*BATCH + len(group))*3
                        blocked.add(k)
                        group.append(dict(c, seeds=list(range(first, first+3)), cover=-1))
        result.append(group)
    return result


def batch(split, part):
    if split != 'test' or type(part) is not int or not 0 <= part < SPLITS['test']:
        raise ValueError('unknown withdrawal partition')
    return design()[part]


def route(angle):
    if angle not in ANGLES.values():
        raise ValueError('unexpected escape direction')
    def build(case, reverse, reaction, action, systems):
        if action != 'withdraw' or case['cover'] != -1:
            raise ValueError('need a single site and a move command')
        scene = arc.scene(case, reverse, reaction, action, systems)
        theta = math.radians(angle)
        dx, dy = (18 if reverse else -18)*math.cos(theta), 18*math.sin(theta)
        starts = {u['label']: u['pos'] for u in scene['units'] if u['owner'] == 1}
        moves = [o for o in scene['orders'] if o['owner'] == 1]
        if {o['actor'] for o in moves} != set(starts) or len(moves) != case['n']:
            raise ValueError('wrong group')
        for o in moves:
            x, y = starts[o['actor']]
            if (o['verb'] != 'move' or not 0 < x+dx < arc.WIDTH or not 0 < y+dy < arc.HEIGHT):
                raise ValueError('invalid retreat destination')
            o['point'] = x+dx, y+dy
        return scene
    return build


def evaluate(context, case):
    samples = []
    for reaction, seed in zip(arc.REACTIONS, case['seeds'], strict=True):
        for reverse in (False, True):
            first = arc.play(context, case, reverse, reaction, 'focus')
            choices = {k: arc.play(context, case, reverse, reaction, 'withdraw', build=route(a))
                       for k, a in ANGLES.items()}
            samples.append(dict(reaction=reaction, seed=seed, reverse=reverse, focus=first, **choices))
    return dict(case=case, x=arc.vector(case), cost=arc.crew_cost(case), samples=samples)


def meta(split, part):
    return dict(arc._meta(split, part), schema='ab.escape.choices.v1', policy=MODEL, angles=ANGLES)


def run(sim_root, profile, split, part):
    cases = batch(split, part)
    context = arc.old.prev.load(sim_root, profile)
    return dict(meta(split, part), rows=[evaluate(context, c) for c in cases])


def verify(record, split, part):
    cases = batch(split, part)
    if ({k: v for k, v in record.items() if k != 'rows'} != meta(split, part)
            or len(record['rows']) != BATCH):
        raise ValueError('wrong escape data')
    arc.verify_rows(record['rows'], cases, ACTIONS)
    for row in record['rows']:
        if any(set(x) != {'reaction', 'seed', 'reverse', *ACTIONS} for x in row['samples']):
            raise ValueError('wrong alternatives')


def seal(record, directory=None):
    verify(record, record['split'], record['part'])
    def write(path):
        path.write_text(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False)+'\n', encoding='utf8', newline='\n')
    return project_data.publish('simulations', 'ab-escape-test-'+str(record['part']), write, directory=directory)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('part', 'status', 'evaluate'))
    p.add_argument('--index', type=Path, default=parts.ROOT/'build/research/net-072')
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--sim-root', type=Path)
    p.add_argument('--profile', type=Path)
    p.add_argument('--part', type=int)
    args = p.parse_args(argv)
    root, module = project_data.data_root(args.data_dir), sys.modules[__name__]
    if args.action == 'part':
        if args.part is None or not args.sim_root or not args.profile:
            p.error('missing --part, --sim-root or --profile')
        print(parts.part_file(args.index, root, 'test', args.part, args.sim_root, args.profile, pairs=module))
    elif args.action == 'status':
        print(json.dumps(parts.status(args.index, root, pairs=module, per_case=24)))
    else:
        from tools.net_escape_results import report
        paths = [parts.lookup(args.index, root, 'test', i, pairs=module) for i in range(SPLITS['test'])]
        scores = report(paths, (root/'training/ab-net-071-v1/model.json').read_bytes())
        from tools.net_retreat_data import snapshot
        path = args.index/'escape.json'
        snapshot(path, (json.dumps(scores, allow_nan=False, indent=2)+'\n').encode())
        print(scores['passed'], path)


if __name__ == '__main__':
    main()
