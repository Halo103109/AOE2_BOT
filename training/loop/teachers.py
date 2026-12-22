"""Offline diagnostic registry. Inspect dependencies only. No scans or match starts."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from .pool import Pool, build_id, entry
from .protocol import require
from .script_host import Diagnostic

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ('DE-AVAILABLE', 'DIFFICULTY-EXTREME', 'ARABIA-MAP', 'LOW-RESOURCES-START',
              'DARK-AGE-START', 'RANDOM-MAP', 'BRITON-CIV', 'TINY-MAP',
              'POPULATION-CAP-100', 'CONQUEST', 'UP-1-PLAYER-TEAM')


def packages(*, library=None, releases=None, game=None):
    """Reuse the existing BOT manifest and byte checks before script expansion."""
    from tools.teacher_audit import ENTRY, local, official, verify_file
    from tools.teacher_library import read_entry
    refs = json.loads((ROOT/'experiments/teachers/per-xs-host.json').read_bytes())['samples']
    bundles = {}
    if library:
        pairs = json.loads((ROOT/'experiments/teachers/local-library.json').read_bytes())
        for k, e in pairs['entries'].items():
            raw = read_entry(Path(library), e)
            verify_file(raw, refs[k]['per_sha256'], k)
            name = 'ai/'+e['stem']+'.per'
            bundles[k] = ({name: raw}, name)
    if releases:
        for k, archive, script in [('core060', 'AOE2_BOT-Core-060.zip', 'AB-Core'),
                                   ('net075', 'AOE2_BOT-Net-075.zip', 'AB-NetK')]:
            name = 'ai/'+script+'.per'
            with ZipFile(Path(releases)/archive) as source:
                raw = source.read('resources/_common/'+name)
                verify_file(raw, refs[k]['per_sha256'], name)
                files = {name: raw}
                if k == 'net075':
                    path = 'xs/'+script+'.xs'
                    xs = source.read('resources/_common/'+path)
                    verify_file(xs, refs[k]['xs_sha256'][0], path)
                    files[path] = xs
            bundles[k] = files, name
    if game:
        inv = official(Path(game))
        require(inv['tree_sha256'] == refs['official']['tree_sha256'], 'official package changed')
        files = {}
        for name, expected in inv['files'].items():
            raw = local(Path(game)/'resources/_common', name).read_bytes()
            verify_file(raw, expected, name)
            files[name] = raw
        bundles['official'] = files, ENTRY
    require(bundles, 'no local inputs selected')
    return bundles


def inspect(bundles, defines=CONDITIONS):
    from sim.per.host import inspect as static
    from sim.per.host_loader import load
    from sim.per.host_services import Services
    from sim.per.sources import MappingSource
    entries, hosts, samples = {}, {}, {}
    for label, (files, name) in bundles.items():
        program = load(MappingSource(files), name, defines=defines, per_root='ai', xs_root='xs')
        d = Diagnostic(program, civilization='briton')
        info = static(program, service=Services)
        hosts[d.key] = d
        entries[label] = entry(label, 'host-diagnostic', sha256=d.key)
        samples[label] = dict(d.receipt, binding=d.key, entry=sha256(files[name]).hexdigest(),
                              unresolved_sites=sum(g['count'] for g in info['gaps']),
                              xs_functions=len(info['xs_functions']))
    pool = Pool(entries, hosts=hosts)
    return pool, dict(schema='ab.loop.teacher-inspection.v1', engine=pool.engine,
                      build=build_id(), pool=pool.identity, samples=samples, scans=0, matches=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--library', type=Path)
    parser.add_argument('--releases', type=Path)
    parser.add_argument('--game', type=Path)
    args = parser.parse_args(argv)
    bundles = packages(library=args.library, releases=args.releases, game=args.game)
    require((args.engine/'sim/per/host_controller.py').is_file(), 'missing engine host')
    sys.path.insert(0, str(args.engine))
    _, report = inspect(bundles)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
