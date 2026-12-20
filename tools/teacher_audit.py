"""Read-only teacher inventory. No game, compiler, Excel, mod manager or trainer is run.

Only the explicit restore command accesses the network, for pinned public documentation
and inputs. The local script inventory always hashes bytes, never executes script code.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from tools.audit_ai import forms

MANIFEST = Path(__file__).resolve().parents[1]/'experiments/teachers/sources.json'
UPSTREAM = 'https://raw.githubusercontent.com/TMB-2197/aoe2-ai-strategy-builder'
ENTRY = 'drs/gamedata_x2/PromiDE.per2'
ORDERS = ('fc-arabia-knight', 'fc-arabia-uniqueunit', 'ff-arabia-archer', 'ff-islands-galley', 'generic')
INPUTS = (
    'readme.md', 'license.md', 'documentation.md', 'best-practices.md', 'not-working.md',
    'data/setup.ini', 'data/OptionsDefault.ini', 'data/Options.ini', 'data/OptionsGlobalDefault.ini',
    'data/OptionsGlobal.ini', 'data/Enums.xlsx', 'data/UnitComp.xlsx',
) + tuple(f'data/build-orders/{name}.xlsx' for name in ORDERS)
SWITCHES = ('EnableEcoMicro', 'EnableSoilderMicro', 'EnableScoutMicro', 'EnableDefenceMicro')


def check_digest(digest, length=64):
    if not isinstance(digest, str) or len(digest) != length or not re.fullmatch('[0-9a-f]+', digest):
        raise ValueError('invalid digest')
    return digest


def summary(files):
    """Stable tree fingerprint, independent of the install directory."""
    return sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def local(root, relative):
    name = PurePosixPath(relative.replace('\\', '/'))
    if name.is_absolute() or '..' in name.parts or ':' in str(name):
        raise ValueError('unsafe dependency')
    path = root.joinpath(*name.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('external dependency')
    return path


def official(game):
    """Collect the official PER load graph and direct XS includes, across conditions."""
    common = game/'resources/_common'
    queue, files, stats = [ENTRY], {}, {}
    while queue:
        name = queue.pop()
        if name in files:
            continue
        data = local(common, name).read_bytes()
        files[name] = sha256(data).hexdigest()
        if name.endswith('.xs'):
            continue
        counts = Counter()
        for op, arg in forms(data.decode('utf-8-sig', errors='replace')):
            counts[op] += 1
            if op in ('load', 'include'):
                if len(arg) < 3 or arg[0] != '"' or arg[-1] != '"':
                    raise ValueError(f'nonliteral {op} in {name}')
                target = arg[1:-1].replace('\\', '/')
                if op == 'load':
                    queue.append('ai/' + str(PurePosixPath(target).with_suffix('.per')))
                elif target.lower().endswith('.xs'):
                    queue.append('xs/' + target)
                else:
                    raise ValueError(f'unexpected include in {name}')
        stats[name] = counts
    totals = sum(stats.values(), Counter())
    flags = ('defrule', 'up-find-local', 'up-find-remote', 'up-target-objects', 'up-target-point')
    return dict(files=dict(sorted(files.items())), tree_sha256=summary(files),
                forms={k: totals[k] for k in flags},
                modules={Path(k).stem: {x: counts[x] for x in flags} for k, counts in sorted(stats.items())
                         if Path(k).stem in {'buildings', 'gatherers', 'watercontrol', 'tsa'}})


def verify_file(data, digest, name):
    if sha256(data).hexdigest() != check_digest(digest):
        raise ValueError(f'changed content: {name}')


def inputs(folder, source, restore=False):
    """Only a fixed portable allowlist. Never replace any existing file."""
    revision = check_digest(source['commit'], 40)
    if set(source['files']) != set(INPUTS):
        raise ValueError('unexpected input file list')
    for name in INPUTS:
        dest = local(folder, name)
        digest = check_digest(source['files'][name])
        if restore and not dest.exists():
            with urlopen(f'{UPSTREAM}/{revision}/{name}', timeout=30) as response:
                data = response.read(2_000_000)
            verify_file(data, digest, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as out:
                out.write(data)
        verify_file(dest.read_bytes(), digest, name)


def values(path):
    """Read the literal, non-formula cells in the pinned workbooks after byte verification."""
    with ZipFile(path) as book:
        def xml(name):
            return ET.fromstring(book.read(name))

        names = xml('xl/workbook.xml').find('{*}sheets')
        targets = {part.get('Id'): part.get('Target') for part in xml('xl/_rels/workbook.xml.rels')}
        strings = [''.join(t.text or '' for t in item.findall('.//{*}t'))
                   for item in xml('xl/sharedStrings.xml')]
        sheets = {}
        for tab in names:
            rel = tab.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
            target = targets[rel]
            rows = []
            for row in xml('xl/' + target).find('{*}sheetData'):
                cells = {}
                for cell in row.findall('{*}c'):
                    value = cell.findtext('{*}v')
                    if cell.find('{*}f') is not None:
                        raise ValueError('unexpected formula')
                    if value is not None:
                        col = cell.get('r').rstrip('0123456789')
                        cells[col] = strings[int(value)] if cell.get('t') == 's' else value
                if cells:
                    rows.append(cells)
            sheets[tab.get('name')] = rows
        return sheets


def settings(path):
    options = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        text = line.split(';', 1)[0].strip()
        if text:
            key, value = text.split('=', 1)
            if key.strip() in options:
                raise ValueError('duplicate configuration key')
            options[key.strip()] = value.strip().strip('"')
    return options


def builder_metadata(folder):
    """Summaries only. No raw strategy, table coefficients or script logic are exported."""
    data = folder/'data'
    setup = settings(data/'setup.ini')
    global_options = settings(data/'OptionsGlobalDefault.ini') | settings(data/'OptionsGlobal.ini')
    defence = settings(data/'OptionsDefault.ini') | settings(data/'Options.ini')
    switch_defaults = {key: int(global_options[key]) for key in SWITCHES}
    orders = {}
    for name in ORDERS:
        tabs = values(data/f'build-orders/{name}.xlsx')
        entries = [row for row in tabs['build-order'][1:] if row.get('A')]
        orders[name] = dict(
            orders=len(entries), allocation_points=len(tabs['vill-numbers'])-1,
            position={r['A']: r['B'] for r in tabs['positions']},
            terrain={r['A']: r['B'] for r in tabs['map-style']},
            overrides=len(tabs['options'])-1,
            explicit_dock=any(row['A'] == 'dock' for row in entries),
            explicit_fishing=any(row['A'] == 'fishing-ship' for row in entries))
    tabs = values(data/'UnitComp.xlsx')
    matrices = []
    axis = None
    for key in ('unitCounters', 'unitCountersLowG', 'relStrength'):
        rows = tabs[key]
        cols = [k for k in rows[1] if k not in ('A', 'B')]
        axes = [rows[1][k] for k in cols]
        if (len(axes) != len(set(axes)) or axes != [r['B'] for r in rows[2:]]
                or (axis is not None and axes != axis)):
            raise ValueError('mismatched unit axes')
        axis = axes
        matrices.append([float(r[c]) for r in rows[2:] for c in cols])
    enums = {v.lower() for sheet in values(data/'Enums.xlsx').values() for row in sheet for v in row.values()}
    return dict(strategy_override=setup['StrategyOverride'], show_selection=setup['DisplayStrategy'],
                switches=switch_defaults, defence_options=len(defence),
                reassignment_options=sum(k.startswith('EcoReassignment::') for k in global_options),
                playbooks=orders, unit_axis_size=len(axis),
                counter_differences=sum(a != b for a, b in zip(*matrices[:2], strict=True)),
                naval_enums=sorted(k for k in ('hulk', 'ri-medium-warships', 'ri-heavy-warships',
                                                'ri-war-galley', 'catapult-galleon') if k in enums))


def validate(manifest):
    if manifest['schema'] != 1 or set(manifest['builder']) != {'alpha', 'snapshot'}:
        raise ValueError('unexpected manifest schema')
    for version in manifest['builder'].values():
        check_digest(version['commit'], 40)
        check_digest(version['git_tree'], 40)
        if set(version['files']) != set(INPUTS):
            raise ValueError('unexpected file list')
        for digest in version['files'].values():
            check_digest(digest)
    official_files = manifest['official']['files']
    for digest in official_files.values():
        check_digest(digest)
    if ENTRY not in official_files or summary(official_files) != manifest['official']['tree_sha256']:
        raise ValueError('official summary mismatch')
    versions = list(manifest['builder'].values())
    if {k for k in INPUTS if versions[0]['files'][k] != versions[1]['files'][k]} != {'readme.md'}:
        raise ValueError('review changes to builder inputs')
    for c in manifest['leads']:
        if c['status'] != 'unverified' or c.get('sha256') is not None:
            raise ValueError('an unverified lead cannot certify a teacher')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check')
    sub.add_parser('game').add_argument('folder', type=Path)
    for cmd in ('builder', 'restore'):
        p = sub.add_parser(cmd)
        p.add_argument('folder', type=Path)
        p.add_argument('--version', choices=('alpha', 'snapshot'), default='snapshot')
    args = cli.parse_args()
    try:
        manifest = json.loads(MANIFEST.read_text(encoding='utf8'))
        validate(manifest)
        if args.cmd == 'check':
            print('Manifest structure verified. External files were not checked.')
        elif args.cmd == 'game':
            result = official(args.folder)
            expected = manifest['official']
            if result != expected:
                changed = [k for k in result['files'].keys() | expected['files'].keys()
                           if result['files'].get(k) != expected['files'].get(k)]
                raise ValueError('re-audit official AI dependencies: ' + ', '.join(sorted(changed)))
            print(f"Official: {len(result['files'])} files, SHA256 {result['tree_sha256']}")
        else:
            source = manifest['builder'][args.version]
            inputs(args.folder, source, restore=args.cmd == 'restore')
            if builder_metadata(args.folder) != manifest['builder_observed']:
                raise ValueError('builder input metadata mismatch')
            print(f"Builder {args.version}: {len(INPUTS)} inputs and configuration verified at {source['commit']}")
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
