"""Create and audit a paired, mirrored real-game test sheet. Does not start or simulate a match."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
from random import Random
from statistics import mean
from zipfile import BadZipFile, ZipFile
import sys

from tools import project_data

# Standard land-map evaluation. Each side plays the same civilization within a game.
MAPS = ('Arabia', 'Arena')
CIVS = ('Franks', 'Byzantines')
STAGES = {'pilot': 2, 'confirm': 16}
DIFFICULTIES = ('Hardest', 'Extreme')
DEFAULT_DIFFICULTY = 'Extreme'
COMMANDERS = ('AB-Control', 'AB-Khan', 'AB-Saladin', 'AB-Richard', 'AB-SunTzu',
              'AB-Sundiata', 'AB-Pachacuti')
CAP = 3600
SCORES = {'win': 1., 'draw': .5, 'loss': 0., 'timeout': .5, 'script_error': 0.}
FIXED = ('study', 'package_sha256', 'actor', 'difficulty', 'stage', 'pair', 'run', 'map',
         'same_civ', 'actor_slot', 'opponent_slot', 'limit_s')
ENTER = ('game_build', 'map_seed', 'elapsed_s', 'result')
HEADER = FIXED+ENTER
NAME = 'paired-land-v1'


def check_package(path, commander):
    """Check the local input for an ordinary commander. No game files are extracted."""
    digest = sha256(path.read_bytes()).hexdigest()
    with ZipFile(path) as z:
        key = 'resources/_common/ai/'+commander
        members = z.namelist()
        if (commander not in COMMANDERS or len(members) != len(set(members))
                or not z.getinfo(key+'.per').file_size or z.getinfo(key+'.ai').file_size != 0
                or any(p.endswith('Log.per') for p in members)):
            raise ValueError('need an ordinary commander package')
    return digest


def plan(digest, actor='AB-Control', stage='pilot', difficulty=DEFAULT_DIFFICULTY):
    if (len(digest) != 64 or not set(digest) <= set('0123456789abcdef') or actor not in COMMANDERS
            or stage not in STAGES or difficulty not in DIFFICULTIES):
        raise ValueError('invalid plan settings')
    random = Random(1961001 if stage == 'pilot' else 1962001)
    pairs = [(m, c) for _ in range(STAGES[stage]) for m in MAPS for c in CIVS]
    random.shuffle(pairs)
    rows = []
    for pair, (land, civ) in enumerate(pairs, 1):
        a = random.choice((1, 2))
        for slot in (a, 3-a):
            fields = (NAME, digest, actor, difficulty, stage, pair, len(rows)+1, land, civ, slot, 3-slot, CAP)
            rows.append(dict(zip(FIXED, map(str, fields), strict=True)))
    return rows


def create(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, HEADER)
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError('wrong series columns')
        return list(reader)


def integer(source, name):
    if not source.isascii() or not source.isdecimal():
        raise ValueError('expected a nonnegative integer in '+name)
    return int(source)


def analyse(rows, planned):
    """Count incomplete pairs without peeking at their running scores."""
    if not planned or len(planned) != len(rows) or len(rows) % 2:
        raise ValueError('unexpected number of games')
    meta = {key: planned[0][key] for key in FIXED[:5]}
    canonical = plan(meta['package_sha256'], meta['actor'], meta['stage'], meta['difficulty'])
    if planned != canonical:
        raise ValueError('plan changed')
    builds, seeds, done = set(), {}, {}
    for row, fixed in zip(rows, planned, strict=True):
        if (set(row) != set(HEADER) or any(x is None for x in row.values())
                or any(row[k] != fixed[k] for k in FIXED)):
            raise ValueError('unexpected settings or reordered games')
        if not any(row[k] for k in ENTER):
            continue
        if not all(row[k] for k in ENTER):
            raise ValueError('partially filled game '+row['run'])
        build = integer(row['game_build'], 'game_build')
        seed = integer(row['map_seed'], 'map_seed')
        seconds = integer(row['elapsed_s'], 'elapsed_s')
        outcome = row['result']
        if (build <= 0 or seconds > CAP or outcome not in SCORES
                or (outcome == 'timeout') != (seconds == CAP)
                or (not seconds and outcome != 'script_error')):
            raise ValueError('invalid game duration, build or result at run '+row['run'])
        pair = row['pair']
        builds.add(build)
        if seeds.setdefault(pair, seed) != seed:
            raise ValueError('the two sides must play the same map seed')
        done.setdefault(pair, []).append(row)
    if len(builds) > 1 or len(set(seeds.values())) != len(seeds):
        raise ValueError('mixed game builds or repeated map seeds between pairs')
    ready = {k: v for k, v in done.items() if len(v) == 2}
    count = sum(map(len, done.values()))
    info = dict(**meta, complete_pairs=len(ready), expected_pairs=len(planned)//2,
                complete_games=count, expected_games=len(planned), build=next(iter(builds), None),
                phase='incomplete', verdict='unassessed')
    if count != len(planned):
        return info

    def score(pair, timeout=.5):
        return mean(timeout if r['result'] == 'timeout' else SCORES[r['result']] for r in pair)

    values = list(ready.values())
    point = mean(score(v) for v in values)
    worst = mean(score(v, 0.) for v in values)
    # Bounded independent map-seed pairs. Within-pair dependence is unrestricted.
    radius = sqrt(log(40.)/(2*len(values)))
    outcomes = Counter(r['result'] for r in rows)
    lower = max(0., worst-radius)
    verdict = 'pilot_only'
    if meta['stage'] == 'confirm':
        if outcomes['script_error']:
            verdict = 'implementation_error'
        else:
            verdict = 'above' if lower > .5 else 'at_least' if lower == .5 else 'insufficient_evidence'
    cells = {}
    for land in MAPS:
        for civ in CIVS:
            group = [v for v in values if v[0]['map'] == land and v[0]['same_civ'] == civ]
            cells[land+'/'+civ] = dict(pairs=len(group), score=mean(score(v) for v in group),
                                       timeout_as_loss=mean(score(v, 0.) for v in group))
    info.update(phase='complete', verdict=verdict, results={k: outcomes[k] for k in SCORES},
                score=point, timeout_as_loss=worst,
                ci95=[max(0., point-radius), min(1., point+radius)], worst_lower95=lower, groups=cells)
    return info


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('plan', 'score'))
    cli.add_argument('package', type=Path)
    cli.add_argument('sheet', type=Path, nargs='?', help='required when scoring an existing sheet')
    cli.add_argument('--stdout-only', action='store_true', help='skip local archiving when scoring')
    cli.add_argument('--actor', choices=COMMANDERS, default='AB-Control')
    cli.add_argument('--stage', choices=STAGES, default='pilot')
    cli.add_argument('--difficulty', choices=DIFFICULTIES, default=DEFAULT_DIFFICULTY)
    args = cli.parse_args(argv)
    if args.action == 'score' and args.sheet is None:
        cli.error("score requires the path to an existing sheet")
    try:
        digest = check_package(args.package, args.actor)
        expected = plan(digest, args.actor, args.stage, args.difficulty)
        sheet = args.sheet or project_data.sheet_path("duel")
        if args.action == 'plan':
            create(sheet, expected)
            if args.sheet is None:
                print(sheet, file=sys.stderr)
        rows = read(sheet)
        report = analyse(rows, expected)
        if report["complete_games"] and not args.stdout_only:
            path = project_data.save_json("matches", "duel", {"rows": rows, "report": report})
            print(path, file=sys.stderr)
        print(json.dumps(report, indent=2))
    except (OSError, BadZipFile, csv.Error, KeyError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
