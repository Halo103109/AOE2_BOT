"""Read-only host registry and match cards for original real-game opponents.

Standard library only, offline. Nothing is executed, installed, downloaded or simulated: the
official Extreme AI and an operator-supplied Immortal package are hashed and parsed as text.
Originals run only in the game backend; the simulator never plays them under their names.
The card leaves every result blank and decides nothing about strength or BASE-03.
"""
import argparse
from hashlib import sha1, sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from tools.audit_ai import TOKENS
from tools.duel_benchmark import CAP, check_package
from tools.teacher_audit import MANIFEST, check_digest, local, official, summary, validate
from tools.teacher_trials import EXTREME, HARDEST

REPO = Path(__file__).resolve().parents[1]
CARD = 'native-opponents-v1'
CANDIDATE = 'AB-Control'
DEFAULT_PACKAGE = 'candidates/AOE2_BOT-Commanders-056.zip'
# Host registry. Every original opponent is hosted by the game; none has a simulator stand-in.
HOSTS = {
    'official-extreme': dict(role='opponent', backend='game', difficulty='Extreme',
                             identity='game root tree vs sources.json at the pinned build'),
    'immortal': dict(role='opponent', backend='game', difficulty='Extreme', optional=True,
                     identity='operator package digest; author channel unverified'),
    CANDIDATE: dict(role='candidate', backend='game', difficulty=None,
                    identity='ordinary commander ZIP digest'),
}
BACKENDS = ('game',)
FORMATS = {'1v1': 'C:O', '2v1': 'C+C:O', '1v2': 'C:O+O', '2v2': 'C+C:O+O'}
SEATS = {'C': CANDIDATE, 'O': 'official-extreme', 'H': 'human'}
SIZES = {2: 'tiny', 3: 'small', 4: 'medium', 5: 'normal', 6: 'normal', 7: 'large', 8: 'large'}
SETTINGS = dict(game_speed='normal', resources='standard', population=200, starting_age='dark',
                victory='conquest', reveal_map='normal', handicap='off', cheats='off',
                mods='only the candidate package; no rule-changing mods', limit_s=CAP)
MAX_FILES, MAX_BYTES = 5000, 16 << 20
HEX40 = re.compile(r'[0-9a-f]{40}')


def norm(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def host(name, backend='game'):
    """Registry lookup. Any non-game backend for a registered name is a same-name stand-in."""
    entry = next((v for k, v in HOSTS.items() if norm(k) == norm(name)), None)
    if entry is None:
        raise ValueError(f'unregistered host {name!r}')
    if backend not in BACKENDS:
        raise ValueError(f'{name} runs only in the game backend; no {backend} stand-in under its name')
    return entry


def difficulty(text):
    d = text.strip().lower()
    if d in HARDEST:
        raise ValueError('Hardest is a separate control and cannot stand in for Extreme')
    if d not in EXTREME:
        raise ValueError(f'difficulty {text!r} is not Extreme')
    return 'Extreme'


def manifest():
    data = json.loads(MANIFEST.read_text(encoding='utf8'))
    validate(data)
    return data


def official_identity(game_root=None, build=None):
    """Compare the operator's game tree with the pinned one. Unchecked is not verified."""
    data = manifest()
    pinned = data['game']['build']
    out = dict(host='official-extreme', backend='game', pinned_build=pinned,
               pinned_tree_sha256=data['official']['tree_sha256'], stated_build=build,
               status='not-checked', changed=[])
    if game_root is None:
        return out
    result = official(Path(game_root))
    want = data['official']['files']
    out['tree_sha256'] = result['tree_sha256']
    out['changed'] = sorted(k for k in result['files'].keys() | want.keys()
                            if result['files'].get(k) != want.get(k))
    if build is None:
        out['status'] = 'build-unstated'
    elif build != pinned:
        out['status'] = 'build-unpinned'
    else:
        out['status'] = 'verified' if not out['changed'] else 'drift'
    return out


def candidate_identity(path, actor=CANDIDATE):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('candidate package is a link')
    digest = check_package(path, actor)
    with ZipFile(path) as z:
        stems = {PurePosixPath(n).stem for n in z.namelist() if n.lower().endswith('.ai')}
    if any(norm(s) in {norm(k) for k in HOSTS if HOSTS[k]['role'] == 'opponent'} for s in stems):
        raise ValueError('candidate package carries an opponent entry; sources must stay separate')
    return dict(actor=actor, backend='game', package=path.name, package_sha256=digest,
                entries=sorted(stems), status='verified')


def tree(root):
    """All regular files below root with digests. Links and junctions are refused, not followed."""
    files, problems = {}, []
    junction = getattr(os.path, 'isjunction', lambda _: False)
    for top, dirs, names in os.walk(root, followlinks=False):
        keep = []
        for name in dirs + names:
            p = Path(top, name)
            rel = p.relative_to(root).as_posix()
            if p.is_symlink() or junction(p):
                problems.append(('link', rel))
            elif not p.resolve().is_relative_to(root.resolve()):
                problems.append(('outside-package', rel))
            elif name in dirs:
                keep.append(name)
            elif not p.is_file():
                problems.append(('not-a-file', rel))
            elif p.stat().st_size > MAX_BYTES:
                problems.append(('oversize', rel))
            else:
                files[rel] = sha256(p.read_bytes()).hexdigest()
                if len(files) > MAX_FILES:
                    raise ValueError('package has too many files')
        dirs[:] = keep
    return files, problems


def calls(source):
    """(command, [string arguments], literal) for load, load-random and include forms."""
    toks = [t for t in TOKENS.findall(source) if not t.startswith(';')]
    for i in range(len(toks) - 1):
        op = toks[i + 1].lower()
        if toks[i] != '(' or op not in ('load', 'load-random', 'include'):
            continue
        args, depth = [], 0
        for t in toks[i + 2:]:
            if t == '(':
                depth += 1
            elif t == ')':
                if depth == 0:
                    break
                depth -= 1
            else:
                args.append(t)
        strings = [a[1:-1] for a in args if len(a) >= 2 and a[0] == a[-1] == '"']
        literal = bool(strings) and (op == 'load-random' or len(args) == 1 == len(strings))
        yield op, strings, literal


def immortal(root, version, source, expected, entry=None, game_root=None, candidate=None):
    """Static check of an operator's local package. Identity comes only from these arguments."""
    root = Path(root)
    errors, warnings = [], []

    def err(code, text):
        errors.append(dict(code=code, text=text))

    data = manifest()
    leads = {norm(c['name']): c for c in data['leads']}
    mirror = data['unverified_mirror_metadata_only']
    out = dict(host='immortal', backend='game', version=version or '', source=source or '',
               expected_sha256=expected or '', author_verified=False, status='rejected')
    if root.is_symlink() or not root.is_dir():
        err('package', 'package root must be an existing directory, not a link')
        return out | dict(errors=errors, warnings=warnings)
    real = root.resolve()
    if real.is_relative_to(REPO) and not real.is_relative_to(REPO / 'build'):
        err('isolation', 'keep third-party packages out of the repository (build/ is ignored)')
    for other, label in ((game_root, 'game root'), (candidate, 'candidate package')):
        if other is not None:
            o = Path(other).resolve()
            if real == o or real.is_relative_to(o) or o.is_relative_to(real):
                err('isolation', f'opponent package overlaps the {label}')
    if not version or not version.strip():
        err('version-missing', 'state the version; it is never read from file names')
    elif re.search(r'[,/|;&]|\bor\b|\band\b', version):
        err('ambiguous-version', 'state exactly one version')
    url = urlsplit(source or '')
    if not source:
        err('source-missing', 'state the author source address the package came from')
    elif url.scheme != 'https' or not url.netloc:
        err('source', 'source must be an https address')
    elif urlsplit(mirror['tree']).path.split('/tree/')[0].lower() in url.path.lower():
        err('mirror-source', 'a third-party mirror is not an author channel or a licence')
    if expected and HEX40.fullmatch(expected):
        err('mirror-as-package', 'a 40-hex git blob is not a package digest')
    elif not expected:
        err('hash-missing', 'state the expected package digest')
    else:
        try:
            check_digest(expected)
        except ValueError:
            err('hash', 'expected digest must be 64 lowercase hex')

    files, problems = tree(root)
    for code, rel in problems:
        err(code, rel)
    lower = {}
    for rel in files:
        lower.setdefault(rel.lower(), []).append(rel)
    for names in lower.values():
        if len(names) > 1:
            err('ambiguous', 'names differ only by case (one file on Windows): ' + ', '.join(sorted(names)))
    ai_dir = 'resources/_common/ai' if any(k.startswith('resources/_common/ai/') for k in lower) else ''
    prefix = ai_dir + '/' if ai_dir else ''
    entries = sorted(r for r in files if r.lower().startswith(prefix.lower()) and r.lower().endswith('.ai')
                     and '/' not in r[len(prefix):])
    names = [PurePosixPath(r).stem for r in entries]
    if entry is not None:
        names = [n for n in names if n.lower() == entry.lower()]
    if not names:
        err('no-entry', 'no matching .ai entry at the top of the AI folder')
    elif len(names) > 1:
        err('ambiguous-entry', 'several .ai entries; pass --entry: ' + ', '.join(names))
    if any(PurePosixPath(r).stem.upper().startswith('AB-') for r in entries):
        err('isolation', 'package carries an AB-* candidate entry')

    reached = []
    if len(names) == 1:
        start = prefix + names[0] + '.per'
        out['entry'] = names[0]
        queue, seen = [start, prefix + names[0] + '.ai'], set()
        while queue:
            want = queue.pop()
            if want.lower() in seen:
                continue
            seen.add(want.lower())
            hits = lower.get(want.lower(), [])
            if len(hits) != 1:
                err('missing-dependency' if not hits else 'ambiguous', want)
                continue
            rel = hits[0]
            reached.append(rel)
            if want == start:
                out['entry_file'] = rel
            if not rel.lower().endswith('.per'):
                continue
            text = (root / rel).read_bytes().decode('utf-8-sig', errors='replace')
            for op, strings, literal in calls(text):
                if not literal:
                    err('nonliteral', f'{op} in {rel}')
                    continue
                for target in strings:
                    name = re.sub(r'\\+', '/', target)
                    try:
                        local(root, name)
                    except ValueError:
                        err('outside-package', f'{op} "{target}" in {rel}')
                        continue
                    if op == 'include':
                        if not name.lower().endswith('.xs'):
                            err('unexpected-include', f'{target} in {rel}')
                            continue
                        base = str(PurePosixPath(ai_dir).parent / 'xs') if ai_dir else 'xs'
                        queue.append(f'{base}/{name}')
                    else:
                        queue.append(prefix + (name if name.lower().endswith('.per') else name + '.per'))
        if 'entry_file' in out:
            data_ = (root / out['entry_file']).read_bytes()
            blob = sha1(b'blob %d\0' % len(data_) + data_).hexdigest()
            if blob in mirror['git_blobs'].values():
                warnings.append('entry bytes equal a third-party mirror blob; still author-unverified')
    digest = summary(files)
    out.update(files=len(files), reached=len(reached), unreferenced=len(files) - len(reached),
               tree_sha256=digest)
    if expected and not HEX40.fullmatch(expected) and expected != digest:
        err('hash-mismatch', f'tree digest {digest} differs from the expected digest')
    lead = leads.get('immortal', {})
    if version and version not in lead.get('reported_versions', ()):
        warnings.append(f'version {version!r} is not among registry leads; it remains an operator claim')
    if not errors:
        out['status'] = 'operator-pinned'
    return out | dict(errors=errors, warnings=warnings)


def parse_teams(spec):
    """'C+C:O' style. C candidate, O official Extreme, H human seat. Teams split by ':'."""
    teams = [t.split('+') for t in spec.upper().replace(' ', '').split(':')]
    seats = [s for t in teams for s in t]
    if len(teams) < 2 or any(s not in SEATS for s in seats) or not 2 <= len(seats) <= 8:
        raise ValueError(f'bad team spec {spec!r}: 2-8 seats of C, O or H in 2 or more teams')
    if 'C' not in seats or all('C' in t for t in teams):
        raise ValueError(f'{spec!r}: needs a candidate team and a team without the candidate')
    if any('C' in t and set(t) != {'C'} for t in teams):
        raise ValueError(f'{spec!r}: candidate and opponent seats share a team; keep them separate')
    return teams


def card(package, formats=('1v1', '2v1', '1v2', '2v2'), teams=(), pairs=1, seeds=(), map_name='Arabia',
         civ='Franks', level='Extreme', game_root=None, build=None):
    level = difficulty(level)
    if not 1 <= pairs <= 8:
        raise ValueError('pairs must be 1-8')
    specs = [(f, FORMATS[f]) for f in formats] + [(t.upper(), t) for t in teams]
    if not specs or len({s.upper() for _, s in specs}) != len(specs):
        raise ValueError('need distinct formations')
    seeds = list(seeds)
    if len(set(seeds)) != len(seeds) or any(s <= 0 for s in seeds):
        raise ValueError('seeds must be distinct positive integers: each new pair needs a new map')
    if len(seeds) > len(specs) * pairs:
        raise ValueError('more seeds than pairs')
    cand = candidate_identity(package)
    opp = official_identity(game_root, build)
    matches, k = [], 0
    for label, spec in specs:
        parsed = parse_teams(spec)
        for pair in range(1, pairs + 1):
            seed = str(seeds[k]) if k < len(seeds) else ''
            k += 1
            numbered = list(enumerate(parsed, 1))
            for direction, order in (('A', numbered), ('B', numbered[::-1])):
                slots, slot = [], 0
                for tid, team in order:
                    for s in team:
                        slot += 1
                        slots.append(dict(slot=slot, team=tid, controller=SEATS[s], civ=civ,
                                          difficulty='' if s == 'H' else level))
                matches.append(dict(match_id=f'{label}/p{pair}/{direction}', formation=spec.upper(),
                                    pair=pair, direction=direction, map=map_name,
                                    map_size=SIZES[len(slots)], map_seed=seed, slots=slots,
                                    game_build='', elapsed_s='', result=''))
    return dict(
        card=CARD, candidate=cand, opponent=opp, settings=dict(SETTINGS, map=map_name, civ=civ, difficulty=level),
        matches=matches,
        evidence=dict(identity=dict(candidate=cand['status'], opponent=opp['status']),
                      measured_games=0, map_supported='unknown', civ_supported='unknown',
                      base_03='undecided'),
        notes=('Direction B swaps team order and slots on the same map seed. A blank seed is '
               'recorded from the first game of the pair; if the game cannot reproduce it, the pair '
               'is not a pair. Results stay blank here; record them with tools.teacher_trials or '
               'tools.duel_benchmark. Identity is not a measurement and unknown support is not '
               'unsupported. No strength claim.'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('registry', help='print the host registry')
    o = sub.add_parser('official', help='check a game root against the pinned build tree')
    o.add_argument('game_root', type=Path)
    o.add_argument('--build', type=int)
    m = sub.add_parser('immortal', help='static check of an operator-supplied local package')
    m.add_argument('root', type=Path)
    for key in ('version', 'source', 'sha256'):
        m.add_argument('--' + key, default='')
    m.add_argument('--entry')
    m.add_argument('--game-root', type=Path)
    m.add_argument('--candidate', type=Path)
    c = sub.add_parser('card', help='minimal real-game card, AB-Control vs official Extreme')
    c.add_argument('--package', type=Path, default=REPO / DEFAULT_PACKAGE)
    c.add_argument('--formats', default='1v1,2v1,1v2,2v2')
    c.add_argument('--teams', action='append', default=[], help="custom, e.g. 'C+C:O' or 'H+H:C'")
    c.add_argument('--pairs', type=int, default=1)
    c.add_argument('--seeds', default='', help='observed map seeds, comma separated')
    c.add_argument('--map', default='Arabia')
    c.add_argument('--civ', default='Franks')
    c.add_argument('--difficulty', default='Extreme')
    c.add_argument('--game-root', type=Path)
    c.add_argument('--build', type=int)
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'registry':
            result = dict(hosts=HOSTS, backends=BACKENDS, formats=FORMATS)
        elif args.cmd == 'official':
            result = official_identity(args.game_root, args.build)
        elif args.cmd == 'immortal':
            host('immortal')
            result = immortal(args.root, args.version, args.source, args.sha256, args.entry,
                              args.game_root, args.candidate)
        else:
            formats = tuple(f for f in args.formats.split(',') if f)
            if any(f not in FORMATS for f in formats):
                raise ValueError(f'formats are {", ".join(FORMATS)}; use --teams for others')
            seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
            result = card(args.package, formats, args.teams, args.pairs, seeds, args.map, args.civ,
                          args.difficulty, args.game_root, args.build)
    except (OSError, ValueError, KeyError, BadZipFile) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1))
    status = result.get('opponent', result).get('status')
    bad = result.get('errors') or status in ('drift', 'rejected')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
