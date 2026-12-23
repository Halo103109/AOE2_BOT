"""Move one finished stage between machines as a tar plus a separate manifest.

Seals inside each artifact detect damage but not absence: a lost epoch looks like
an older resume point and a lost opening frees a holdout. The manifest lists every
file, is written last, and must travel with the bundle. No network access here.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
from tempfile import mkdtemp
import zlib

from .archive import read
from .protocol import digest, encode, fingerprint, require, sealed, unseal

SCHEMA = 'ab.loop.transfer.v1'
ROOT = 'rl-loop'
CHUNK = 1 << 20
STUDY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}-[0-9a-f]{16}')
# Lower case, no dots in folders and no Windows device names, so that two listed
# paths can never denote the same file on another system.
WORD = r'(?!(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:[./]))[a-z0-9][a-z0-9_-]{0,95}'
SHARED = (r'openings/(?:0|[1-9][0-9]{0,18})\.json\.gz'
          r'|champions/(?:ledger/[0-9]{8}|(?:models|reviews)/[0-9a-f]{64})\.json\.gz')


def _allowed(name, study):
    return isinstance(name, str) and re.fullmatch(
        rf'{SHARED}|{re.escape(study)}/(?:{WORD}/)*{WORD}\.json\.gz', name) is not None


def _plain(path, kind):
    info = os.lstat(path)
    reparse = getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    require(kind(info.st_mode) and not reparse, f'not an ordinary file or folder: {path}')
    return info


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _inventory(root, study):
    """Every file of the study and the shared ledgers, or an error naming the intruder."""
    files, folders = {}, [root/study, root/'openings']
    if os.path.lexists(root/'champions'):
        folders.append(root/'champions')
    while folders:
        folder = folders.pop()
        _plain(folder, stat.S_ISDIR)
        for path in folder.iterdir():
            if stat.S_ISDIR(os.lstat(path).st_mode):
                folders.append(path)
                continue
            info = _plain(path, stat.S_ISREG)
            name = path.relative_to(root).as_posix()
            require(_allowed(name, study), f'unrecognized file, stage unfinished or foreign: {name}')
            files[name] = _stamp(info)
    return dict(sorted(files.items()))


def _identity(study, protocol, names):
    """Tie the folder to its frozen protocol and require all its opening reservations."""
    key = digest(protocol)
    require(study == f'{protocol["plan"]["name"]}-{key[:16]}', 'folder does not match its protocol')
    lost = {f'openings/{s}.json.gz' for seeds in protocol['openings'].values() for s in seeds}-set(names)
    require(not lost, f'missing opening reservations: {sorted(lost)[:3]}')
    return dict(study=key, engine=protocol['engine'], rules=protocol['profile']['rules'])


def _record(stream, name):
    """Open one artifact. Content-addressed files must also match their own name."""
    key = name.rsplit('/', 1)[1].removesuffix('.json.gz')
    stream.seek(0)
    try:
        return read(stream, key if fingerprint(key) else None)
    except (OSError, EOFError, ValueError, zlib.error) as e:
        raise ValueError(f'unreadable record {name}: {e}') from e


class _Hashing:
    def __init__(self, stream):
        self.stream, self.hash = stream, sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.hash.update(block)
        return block


def _manifest_path(bundle):
    return bundle.with_name(bundle.name+'.manifest.json')


def _versions(values):
    require(isinstance(values, dict) and {'bot', 'sim', 'torch'} <= set(values)
            and all(isinstance(k, str) and re.fullmatch('[a-z][a-z0-9_]{0,31}', k) and isinstance(v, str)
                    and 0 < len(v) <= 256 and v.isprintable() for k, v in values.items())
            and all(re.fullmatch('[0-9a-f]{40}', values[k]) for k in ('bot', 'sim')),
            'need full bot and sim commits, a torch version and short text parameters')


def _summary(manifest, key):
    areas = dict.fromkeys((manifest['folder'], 'openings', 'champions'), 0)
    for f in manifest['files']:
        areas[f['path'].split('/', 1)[0]] += 1
    return dict({k: v for k, v in manifest.items() if k != 'files'}, areas=areas, manifest_sha256=key)


def pack(root, study, bundle, versions, *, records=False):
    """Write a new bundle and its manifest. Run only while no stage is active."""
    root, bundle = Path(root), Path(bundle)
    _versions(versions)
    require(root.name == ROOT and STUDY.fullmatch(study), f'need a {ROOT} folder and a study folder name')
    _plain(root, stat.S_ISDIR)
    require(not bundle.parent.resolve().is_relative_to(root.resolve()), 'write the bundle outside the archive')
    manifest = _manifest_path(bundle)
    require(not os.path.lexists(bundle) and not os.path.lexists(manifest), 'bundle or manifest already exists')
    before = _inventory(root, study)
    label = f'{study}/protocol.json.gz'
    require(label in before, 'study was never frozen')
    with (root/label).open('rb') as f:
        identity = _identity(study, _record(f, label), before)
    files, created = [], []
    try:
        with bundle.open('xb') as out:
            created.append(bundle)
            with tarfile.open(fileobj=out, mode='w', format=tarfile.PAX_FORMAT) as tar:
                for name, stamp in before.items():
                    # Fixed metadata: no local user, group or time enters the bundle.
                    info = tarfile.TarInfo(name)
                    info.size = stamp[2]
                    with (root/name).open('rb') as f:
                        require(_stamp(os.fstat(f.fileno())) == stamp, f'changed while packing: {name}')
                        source = _Hashing(f)
                        tar.addfile(info, source)
                        if records:
                            _record(f, name)
                    files.append(dict(path=name, size=info.size, sha256=source.hash.hexdigest()))
            out.flush()
            os.fsync(out.fileno())
        require(_inventory(root, study) == before, 'archive changed while packing, stop the stage first')
        with bundle.open('rb') as f:
            seal = dict(size=bundle.stat().st_size, sha256=file_digest(f, 'sha256').hexdigest())
        body = dict(schema=SCHEMA, folder=study, **identity, versions=dict(versions), count=len(files),
                    bytes=sum(f['size'] for f in files), bundle=seal, files=files)
        record = sealed(body)
        with manifest.open('xb') as f:
            created.append(manifest)
            f.write(encode(record)+b'\n')
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return _summary(body, record['sha256'])


def _load(bundle, expected, versions):
    path = _manifest_path(bundle)
    require(path.is_file(), 'missing manifest, incomplete bundle')
    record = json.loads(path.read_bytes())
    m = unseal(record, expected)
    require(isinstance(m, dict) and set(m) == {'schema', 'folder', 'study', 'engine', 'rules', 'versions',
                                               'count', 'bytes', 'bundle', 'files'}
            and m['schema'] == SCHEMA and isinstance(m['folder'], str) and STUDY.fullmatch(m['folder']),
            'unknown manifest')
    _versions(m['versions'])
    files = m['files']
    require(isinstance(files, list) and all(
        isinstance(f, dict) and set(f) == {'path', 'size', 'sha256'} and _allowed(f['path'], m['folder'])
        and type(f['size']) is int and f['size'] >= 0 and fingerprint(f['sha256']) for f in files),
        'unsafe or unknown path in manifest')
    names = [f['path'] for f in files]
    require(all(a < b for a, b in zip(names, names[1:])), 'repeated or unordered path in manifest')
    require(m['count'] == len(files) and m['bytes'] == sum(f['size'] for f in files)
            and f'{m["folder"]}/protocol.json.gz' in names, 'manifest totals or protocol missing')
    wrong = sorted(k for k, v in (versions or {}).items() if m['versions'].get(k) != v)
    require(not wrong, f'different versions: {wrong}')
    return m, record['sha256']


def _scan(bundle, m, *, records, target=None):
    """Require exactly the listed members in order. Optionally write them below target."""
    names = [f['path'] for f in m['files']]
    label = f'{m["folder"]}/protocol.json.gz'
    with bundle.open('rb') as raw:
        require(os.fstat(raw.fileno()).st_size == m['bundle']['size']
                and file_digest(raw, 'sha256').hexdigest() == m['bundle']['sha256'],
                'bundle damaged or not the listed one')
        raw.seek(0)
        try:
            with tarfile.open(fileobj=raw, mode='r:') as tar:
                for want in m['files']:
                    info, name = tar.next(), want['path']
                    require(info is not None and info.name == name and info.type == tarfile.REGTYPE
                            and not info.issparse() and info.size == want['size'],
                            f'missing, extra or irregular member near {name}')
                    member = tar.extractfile(info)
                    source, size, out = _Hashing(member), 0, None
                    if target is not None:
                        path = target.joinpath(*name.split('/'))
                        path.parent.mkdir(parents=True, exist_ok=True)
                        out = path.open('xb')
                    try:
                        while block := source.read(CHUNK):
                            size += len(block)
                            if out is not None:
                                out.write(block)
                    finally:
                        if out is not None:
                            out.close()
                    require(size == want['size'] and source.hash.hexdigest() == want['sha256'],
                            f'damaged member: {name}')
                    if name == label:
                        found = _identity(m['folder'], _record(member, name), names)
                        require(all(m[k] == v for k, v in found.items()), 'manifest names another study')
                    elif records:
                        _record(member, name)
                require(tar.next() is None, 'unlisted member at the end')
        except tarfile.TarError as e:
            raise ValueError(f'unreadable bundle: {e}') from e


def verify(bundle, *, records=False, expected=None, versions=None):
    """Check a downloaded bundle without writing. expected pins the manifest digest."""
    bundle = Path(bundle)
    m, key = _load(bundle, expected, versions)
    _scan(bundle, m, records=records)
    return _summary(m, key)


def restore(bundle, root, *, records=False, expected=None, versions=None):
    """Verify while unpacking next to a new rl-loop folder, then rename it into place."""
    bundle, root = Path(bundle), Path(root)
    require(root.name == ROOT and not os.path.lexists(root), f'restore needs a new {ROOT} path')
    m, key = _load(bundle, expected, versions)
    root.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(mkdtemp(dir=root.parent, prefix='.restore-'))
    try:
        _scan(bundle, m, records=records, target=pending)
        require(not os.path.lexists(root), 'destination appeared while restoring')
        # A late nonempty folder or file makes this fail. It is never replaced.
        os.rename(pending, root)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    return _summary(m, key)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Pack, verify or restore one finished rl-loop stage.')
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('pack', 'verify', 'restore'):
        p = actions.add_parser(action)
        if action == 'pack':
            p.add_argument('root', type=Path)
            p.add_argument('study', help='study folder name')
        p.add_argument('bundle', type=Path, help='tar file, the manifest sits next to it')
        if action == 'restore':
            p.add_argument('root', type=Path)
        for key in ('bot', 'sim', 'torch'):
            p.add_argument('--'+key, required=action == 'pack')
        p.add_argument('--meta', action='append', default=[], metavar='KEY=VALUE')
        p.add_argument('--records', action='store_true', help='also open every artifact')
        if action != 'pack':
            p.add_argument('--manifest-sha256')
    args = parser.parse_args(argv)
    try:
        versions = {k: v for k in ('bot', 'sim', 'torch') if (v := getattr(args, k)) is not None}
        for item in args.meta:
            key, sep, value = item.partition('=')
            require(sep and key not in versions, 'bad or repeated parameter')
            versions[key] = value
        if args.action == 'pack':
            result = pack(args.root, args.study, args.bundle, versions, records=args.records)
        else:
            opts = dict(records=args.records, expected=args.manifest_sha256, versions=versions)
            result = (verify(args.bundle, **opts) if args.action == 'verify'
                      else restore(args.bundle, args.root, **opts))
    except (ValueError, OSError) as e:
        raise SystemExit(f'{args.action} refused: {e}') from e
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
