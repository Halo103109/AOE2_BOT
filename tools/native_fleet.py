"""Build, verify, or install the disposable AB-Fleet 0.6.0 naval probe package."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools import native_core, native_zip

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'build/releases/AOE2_BOT-Fleet-060.zip'
ZIP_SHA256 = '4dfd91ba78f347b28e3c0e317c8fdab7183c487fdddbbe287e5c95beb1e10d4e'
PATCHES = (
    (b'(up-change-name "AB-Core 0.6.0")', b'(up-change-name "AB-Fleet 0.6.0")', 1),
    (b'(up-modify-sn sn-minimum-boat-attack-group-size c:= 1)',
     b'(up-modify-sn sn-minimum-boat-attack-group-size c:= 3)', 2),
    (b'(up-modify-sn sn-maximum-boat-attack-group-size c:= 1)',
     b'(up-modify-sn sn-maximum-boat-attack-group-size c:= 3)', 2),
)


def recipe() -> dict:
    base = native_core.recipe()
    if (base['name'], base['version']) != ('AB-Core', '0.6.0'):
        raise ValueError('unexpected base core recipe for AB-Fleet')
    return dict(base, name='AB-Fleet', mod='AOE2_BOT-Fleet-060', version='0.6.0',
                zip_sha256=ZIP_SHA256)


def make_fleet(core_zip: bytes) -> bytes:
    if type(core_zip) is not bytes:
        raise ValueError('core_zip must be bytes')
    core_p = native_core.recipe()
    files, _ = native_core.check(core_zip, core_p)
    marker = files[core_p['name'] + '.ai']
    per = files[core_p['name'] + '.per']
    for old, new, expected in PATCHES:
        found = per.count(old)
        if found != expected:
            raise ValueError(f'expected {expected} of {old.decode("ascii")}, found {found}')
        per = per.replace(old, new)
    fleet_p = recipe()
    out = native_zip.make_zip(fleet_p['name'], marker, per)
    native_core.check(out, fleet_p)
    return out


def _read_blob(path: Path) -> bytes:
    with path.open('rb') as stream:
        blob = stream.read(native_zip.MAX_BLOB + 1)
    if len(blob) > native_zip.MAX_BLOB:
        raise ValueError(f'archive exceeds {native_zip.MAX_BLOB} bytes')
    return blob


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    for action in ('build', 'check', 'install'):
        command = sub.add_parser(action)
        if action == 'build':
            command.add_argument('--source', type=Path, default=native_core.ARCHIVE)
        command.add_argument('--archive', type=Path, default=ARCHIVE)
        if action == 'install':
            command.add_argument('local', type=Path)
    args = parser.parse_args(argv)
    try:
        p = recipe()
        if args.cmd == 'build':
            out = make_fleet(_read_blob(args.source))
            native_core.save(args.archive, out)
        blob = _read_blob(args.archive)
        pair, summary = native_core.check(blob, p)
        print(json.dumps({'zip_sha256': sha256(blob).hexdigest(), 'per': summary}))
        if args.cmd == 'install':
            print('Installed or verified:', native_core.deploy(args.local, pair, p).name)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
