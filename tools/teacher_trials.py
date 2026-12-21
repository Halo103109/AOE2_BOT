"""Blank evidence sheet for real-game teacher trials (BASE-03) and its checker.

Offline, standard library only. It neither starts the game nor simulates a match, never ranks
candidates and never decides whether BASE-03 passed. Every measured column is filled by hand.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tools import project_data

MANIFEST = Path(__file__).resolve().parents[1]/'experiments/teachers/sources.json'
STUDY = 'teacher-trials-v1'
LIMIT = 3600
REFERENCE = 'official-extreme'
# Classes: an opponent whose files can be pinned, an authorised demonstration (none so far),
# and leads known only from static clues (registry entries, third-party mirror blobs).
CLASSES = ('verifiable_opponent', 'demonstration', 'static_lead')
CANDIDATES = {
    'official-extreme': ('verifiable_opponent', ('land', 'naval')),
    'immortal': ('static_lead', ('land', 'naval')),
    'rehoboam': ('static_lead', ('land',)),
    'barbarian': ('static_lead', ('naval',)),
    'jester': ('static_lead', ('naval',)),
    'builder-generated': ('static_lead', ('land', 'naval')),
}
# Settings to test, not claims of support: each package's support is entered per seat.
ENVS = {'land': ('Arabia', 'Franks'), 'naval': ('Islands', 'Byzantines')}
FORMATS = ('1v1', '2v1', 'ffa4')
SIZES = {'1v1': 'tiny', '2v1': 'small', 'ffa4': 'medium'}
FIXED = ('study', 'scope', 'run_id', 'candidate', 'class', 'env', 'map', 'civ', 'format',
         'map_size', 'pair', 'run', 'slot', 'team', 'controller', 'difficulty', 'limit_s')
GAME = ('source', 'game_build', 'map_seed', 'record_sha256', 'elapsed_s', 'timebase', 'outcome')
SEAT = ('package_version', 'package_sha256', 'package_source', 'map_supported', 'civ_supported',
        'difficulty_observed', 'loaded', 'gathered', 'trained', 'engaged', 'orders_observed',
        'orders_succeeded', 'observed_window_s', 'use', 'demo_permission')
HEADER = FIXED+GAME+SEAT
YNU = ('yes', 'no', 'unknown')
CHOICES = {'source': ('real',), 'timebase': ('game_s', 'unknown'),
           'outcome': ('finished', 'timeout', 'script_error', 'aborted', 'unknown'),
           'use': ('opponent', 'demonstration'),
           **{k: YNU for k in ('map_supported', 'civ_supported', 'loaded', 'gathered', 'trained',
                               'engaged', 'demo_permission')}}
VAGUE = {'n/a', 'na', 'none', 'null', 'nan', '-', '--', '?', 'tbd', 'todo', '未知', '无'}
OFFLINE = re.compile(r'sim|offline|model|synthetic|mock|emul|replay|模拟|离线', re.I)
HARDEST = {'hardest', '极难', '10786', '11216'}
EXTREME = {'extreme', '极限', '11365'}
HEX64 = re.compile(r'[0-9a-f]{64}')
HEX40 = re.compile(r'[0-9a-f]{40}')


def manifest():
    data = json.loads(MANIFEST.read_text(encoding='utf8'))
    blobs = set(data['unverified_mirror_metadata_only']['git_blobs'].values())
    return data['game']['build'], data['official']['tree_sha256'], blobs


def parse_scope(scope):
    """'all' or 'candidates=a,b;envs=land;formats=1v1;pairs=1' (any part optional)."""
    parts = dict(candidates=tuple(CANDIDATES), envs=tuple(ENVS), formats=FORMATS, pairs=1)
    if scope != 'all':
        for item in scope.split(';'):
            key, _, value = item.partition('=')
            if key not in parts or not value:
                raise ValueError('bad scope item '+item)
            parts[key] = int(value) if key == 'pairs' else tuple(value.split(','))
    known = (('candidates', CANDIDATES), ('envs', ENVS), ('formats', FORMATS))
    if (any(not set(parts[k]) <= set(v) or len(set(parts[k])) != len(parts[k]) for k, v in known)
            or not 1 <= parts['pairs'] <= 4):
        raise ValueError('scope outside the registry')
    return parts


def seats(fmt, run, cand):
    """(slot, team, controller) per seat. Swaps sides inside a pair; 2v1 puts the candidate
    alone and then doubled; ffa4 rotates the candidate through all four slots."""
    if fmt == '1v1':
        return [(1, 1, cand), (2, 2, REFERENCE)] if run == 1 else [(1, 1, REFERENCE), (2, 2, cand)]
    if fmt == '2v1':
        solo, duo = (cand, REFERENCE) if run == 1 else (REFERENCE, cand)
        return [(1, 1, duo), (2, 1, duo), (3, 2, solo)]
    return [(s, s, cand if s == run else REFERENCE) for s in range(1, 5)]


def plan(scope='all'):
    parts = parse_scope(scope)
    rows = []
    for cand in parts['candidates']:
        cls, envs = CANDIDATES[cand]
        for env in (e for e in parts['envs'] if e in envs):
            for fmt in parts['formats']:
                for pair in range(1, parts['pairs']+1):
                    for run in range(1, (4 if fmt == 'ffa4' else 2)+1):
                        run_id = f'{cand}/{env}/{fmt}/p{pair}/r{run}'
                        for slot, team, ctl in seats(fmt, run, cand):
                            fixed = (STUDY, scope, run_id, cand, CANDIDATES[ctl][0] if ctl != cand else cls,
                                     env, *ENVS[env], fmt, SIZES[fmt], pair, run, slot, team, ctl,
                                     'Extreme', LIMIT)
                            row = dict(zip(FIXED, map(str, fixed), strict=True))
                            rows.append(row | dict.fromkeys(GAME+SEAT, ''))
    if not rows:
        raise ValueError('scope selects no runs')
    return rows


def write(path, rows):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError('refusing to overwrite an existing sheet')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, HEADER, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read(path):
    with Path(path).open(newline='', encoding='utf8') as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError('header differs from '+STUDY)
        rows = list(reader)
    if any(None in r or None in r.values() for r in rows):
        raise ValueError('ragged row')
    return rows


def number(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value == value and value not in (float('inf'), float('-inf')) else None


def check(rows):
    """Return a report. Errors mean the sheet cannot be used as real-game evidence."""
    build, tree, blobs = manifest()
    errors, warnings = [], []

    def err(line, code, text):
        errors.append(dict(line=line, code=code, text=text))

    scopes = {r['scope'] for r in rows}
    if len(scopes) != 1:
        err(0, 'structure', 'empty sheet or mixed scopes')
        return report(rows, errors, warnings, {})
    try:
        expected = plan(scopes.pop())
    except ValueError as e:
        err(0, 'structure', str(e))
        return report(rows, errors, warnings, {})
    if len(rows) != len(expected):
        err(0, 'omission', f'{len(rows)} rows, plan has {len(expected)}: seats or runs were added or dropped')
    for i, (got, want) in enumerate(zip(rows, expected), 2):
        if any(got[k] != want[k] for k in FIXED):
            err(i, 'structure', 'planned columns were edited, reordered or dropped')
            return report(rows, errors, warnings, {})
    if errors:
        return report(rows, errors, warnings, {})

    for i, r in enumerate(rows, 2):
        for k in GAME+SEAT:
            v = r[k] = r[k].strip()
            if v.lower() in VAGUE:
                err(i, 'vague', f'{k}={v!r}: write unknown, an observed value, or leave blank')
            elif k in CHOICES and v and v not in CHOICES[k]:
                if k == 'source' and OFFLINE.search(v):
                    err(i, 'offline-as-live', f'source={v!r}: simulator or offline output is not a real game')
                elif k == 'timebase' and v:
                    err(i, 'timebase', f'timebase={v!r}: convert to game seconds or write unknown')
                else:
                    err(i, 'choice', f'{k}={v!r} not in {CHOICES[k]}')

    runs = defaultdict(list)
    for i, r in enumerate(rows, 2):
        runs[r['run_id']].append((i, r))
    filled = {}
    for run_id, members in runs.items():
        values = [r[k] for _, r in members for k in GAME+SEAT]
        if not any(values):
            continue
        line = members[0][0]
        if not all(values):
            err(line, 'omission', f'{run_id}: partly filled; every seat and game column is required')
        game = {k: {r[k] for _, r in members} for k in GAME}
        if any(len(v) != 1 for v in game.values()):
            err(line, 'game-mismatch', f'{run_id}: game columns differ between seats of one game')
        g = {k: members[0][1][k] for k in GAME}
        filled[run_id] = g
        game_checks(line, run_id, g, build, err, warnings)
        for i, r in members:
            seat_checks(i, r, g, build, tree, blobs, err, warnings)
    reuse_checks(rows, runs, filled, err, warnings)
    return report(rows, errors, warnings, filled)


def game_checks(line, run_id, g, build, err, warnings):
    b = number(g['game_build'])
    if g['game_build'] and (b is None or b <= 0 or b != int(b)):
        err(line, 'zero-or-unknown', f'{run_id}: game_build must be the observed positive build number')
    elif b is not None and b != build:
        warnings.append(f'{run_id}: build {int(b)} differs from pinned {build}; official files unverified')
    if g['map_seed'] and number(g['map_seed']) is None:
        err(line, 'zero-or-unknown', f'{run_id}: map_seed must be the observed seed; pairs cannot be checked without it')
    if g['record_sha256'] == 'unknown':
        warnings.append(f'{run_id}: no record digest, reuse of the same game is only checked by seed')
    elif g['record_sha256'] and not HEX64.fullmatch(g['record_sha256']):
        err(line, 'fingerprint', f'{run_id}: record_sha256 must be 64 lowercase hex or unknown')
    e = number(g['elapsed_s'])
    if g['elapsed_s'] and g['elapsed_s'] != 'unknown' and (e is None or e <= 0):
        err(line, 'zero-or-unknown', f'{run_id}: elapsed_s must be positive game seconds or unknown')
    elif e is not None:
        if e > LIMIT and g['outcome'] != 'timeout':
            err(line, 'limit', f'{run_id}: past {LIMIT} s the outcome is timeout')
        if g['outcome'] == 'timeout' and e < LIMIT:
            err(line, 'limit', f'{run_id}: timeout before {LIMIT} s')


def seat_checks(i, r, g, build, tree, blobs, err, warnings):
    official = r['controller'] == REFERENCE
    d = r['difficulty_observed'].lower()
    if d in HARDEST:
        err(i, 'hardest', 'Hardest is a separate control; this sheet is Extreme only')
    elif d and d != 'unknown' and d not in EXTREME:
        err(i, 'difficulty', f'difficulty_observed={r["difficulty_observed"]!r}, planned Extreme')
    elif d == 'unknown':
        warnings.append(f'line {i}: difficulty not observed')
    p = r['package_sha256']
    if HEX40.fullmatch(p) or p in blobs:
        err(i, 'mirror-as-package', 'a 40-hex git blob of one mirror file is not a package digest')
    elif p and p != 'unknown' and not HEX64.fullmatch(p):
        err(i, 'fingerprint', 'package_sha256 must be 64 lowercase hex or unknown')
    if 'mirror' in r['package_source'].lower() or OFFLINE.search(r['package_source']):
        err(i, 'mirror-as-package', 'package_source must name where the loaded package came from, not a mirror or simulator')
    if official and HEX64.fullmatch(p) and number(g['game_build']) == build and p != tree:
        err(i, 'official-drift', 'official tree digest differs from the pinned build; rerun tools.teacher_audit game')
    if official and p == 'unknown':
        warnings.append(f'line {i}: official files not fingerprinted')
    yes = [k for k in ('gathered', 'trained', 'engaged') if r[k] == 'yes']
    if yes and r['loaded'] != 'yes':
        err(i, 'contradiction', f'{",".join(yes)}=yes requires loaded=yes')
    if r['class'] == 'static_lead' and r['loaded'] == 'yes' and p in ('', 'unknown'):
        err(i, 'static-as-live', f'{r["controller"]}: a static lead counts as loaded only with the package digest')
    obs, ok, win = (number(r[k]) for k in ('orders_observed', 'orders_succeeded', 'observed_window_s'))
    for k, v in (('orders_observed', obs), ('orders_succeeded', ok), ('observed_window_s', win)):
        if r[k] and r[k] != 'unknown' and (v is None or v < 0 or (k != 'observed_window_s' and v != int(v))):
            err(i, 'count', f'{k} must be a non-negative count, seconds, or unknown')
    if obs is not None and r['loaded'] != 'yes':
        err(i, 'zero-or-unknown', 'an observed order count (even 0) needs loaded=yes; otherwise write unknown')
    if obs is not None and ok is not None and ok > obs:
        err(i, 'count', 'more successful orders than observed orders')
    if ok is not None and obs is None and r['orders_observed'] == 'unknown':
        err(i, 'count', 'successes counted while observed orders are unknown')
    if win is not None:
        if win == 0 and obs:
            err(i, 'zero-or-unknown', 'orders observed in a zero-second window')
        e = number(g['elapsed_s'])
        if e is not None and win > e:
            err(i, 'count', 'observation window longer than the game')
    if r['use'] == 'demonstration' and not (r['demo_permission'] == 'yes' and HEX64.fullmatch(p)):
        err(i, 'demonstration', 'demonstration use needs demo_permission=yes and a package digest')
    if 'no' in (r['map_supported'], r['civ_supported']):
        warnings.append(f'line {i}: setting outside stated support')


def reuse_checks(rows, runs, filled, err, warnings):
    seen_record, seen_triple, seed_pair = {}, {}, {}
    pairs = defaultdict(dict)
    for run_id, g in filled.items():
        line = runs[run_id][0][0]
        pair = run_id.rsplit('/', 1)[0]
        pairs[pair][run_id] = g
        if HEX64.fullmatch(g['record_sha256']):
            if g['record_sha256'] in seen_record:
                err(line, 'reused-game', f'{run_id}: same record as {seen_record[g["record_sha256"]]}')
            seen_record.setdefault(g['record_sha256'], run_id)
        triple = (g['game_build'], g['map_seed'], g['elapsed_s'])
        if 'unknown' not in triple and all(triple):
            if triple in seen_triple:  # same pair by the seed rule; identical length is suspicious
                warnings.append(f'{run_id}: build, seed and length repeat {seen_triple[triple]}; same game?')
            seen_triple.setdefault(triple, run_id)
        seed = g['map_seed']
        if number(seed) is not None:
            other = seed_pair.setdefault(seed, pair)
            if other != pair:
                err(line, 'reused-game', f'{run_id}: seed already used by {other}; new pairs need new maps')
    for pair, members in pairs.items():
        if len({g['map_seed'] for g in members.values()}) > 1 or len({g['game_build'] for g in members.values()}) > 1:
            err(runs[next(iter(members))][0][0], 'pair', f'{pair}: runs of one pair need the same build and seed')
    for pair in {r['run_id'].rsplit('/', 1)[0] for r in rows}:
        n = len({r['run_id'] for r in rows if r['run_id'].startswith(pair+'/')})
        if 0 < len(pairs.get(pair, ())) < n:
            warnings.append(f'{pair}: {len(pairs[pair])}/{n} runs recorded, side swap incomplete')


def report(rows, errors, warnings, filled):
    groups = defaultdict(lambda: dict(runs=set(), filled=set(), seats=Counter()))
    rates = []
    for r in rows:
        key = '/'.join((r['candidate'], r['env'], r['format']))
        grp = groups[key]
        grp['runs'].add(r['run_id'])
        if r['run_id'] not in filled:
            continue
        grp['filled'].add(r['run_id'])
        if r['controller'] != r['candidate']:
            continue
        for k in ('loaded', 'gathered', 'trained', 'engaged'):
            grp['seats'][f'{k}:{r[k] or "blank"}'] += 1
        obs, win = number(r['orders_observed']), number(r['observed_window_s'])
        known = filled[r['run_id']]['timebase'] == 'game_s' and obs is not None and win
        grp['seats']['rate:' + ('known' if known else 'unknown')] += 1
        if known:
            rates.append(dict(run_id=r['run_id'], slot=int(r['slot']),
                              observed_orders_per_game_min=round(obs*60/win, 3)))
    return dict(
        study=STUDY, rows=len(rows), runs=len({r['run_id'] for r in rows}), filled_runs=len(filled),
        errors=errors, warnings=warnings,
        groups={k: dict(runs=len(v['runs']), filled=len(v['filled']), **dict(sorted(v['seats'].items())))
                for k, v in sorted(groups.items())},
        observed_rates=rates,
        limits=('Visible orders over a stated game-second window, not engine actions per minute. '
                'No ranking, no strength claim; BASE-03 is not decided by this tool. '
                'Community candidates stay author-unverified even with an operator digest.'),
        sheet_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan', help='write a blank sheet; never overwrites')
    p.add_argument('out', nargs='?', help='optional, defaults to the project plan folder')
    p.add_argument('--scope', default='all')
    c = sub.add_parser('check', help='validate a sheet and print a JSON report')
    c.add_argument('sheet')
    c.add_argument('--stdout-only', action='store_true', help='skip local archiving')
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'plan':
            rows = plan(args.scope)
            path = args.out or project_data.sheet_path("teacher")
            write(path, rows)
            if not args.out:
                print(path, file=sys.stderr)
            print(json.dumps(dict(rows=len(rows), runs=len({r['run_id'] for r in rows}), scope=args.scope)))
            return 0
        rows = read(args.sheet)
        result = check(rows)
        if not args.stdout_only and result["filled_runs"] and not result["errors"]:
            path = project_data.save_json("matches", "teacher", {"rows": rows, "report": result})
            print(path, file=sys.stderr)
    except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 1 if result['errors'] else 0


if __name__ == '__main__':
    sys.exit(main())
