"""Rebuild or install the local-only AB-Core or AB-Stock AI. Only restore uses the network."""
from __future__ import annotations

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tools import native_cells, native_setup, native_vendor, native_zip, teacher_audit
from tools.native_conflicts import conflicts
from tools.native_deploy import install
from tools.native_per_scan import inspect_per
from tools.native_usage import usage

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'experiments/teachers/ab-core-060.json'
CHECKS = ROOT / 'experiments/teachers/ab-core-060-checks.json'
CACHE = ROOT / 'build/teacher-source/strategy-builder-1.0'
VENDOR = ROOT / 'build/native-core/vendor'
ARCHIVE = ROOT / 'build/releases/AOE2_BOT-Core-060.zip'
STOCK_ARCHIVE = ROOT / 'build/releases/AOE2_BOT-Stock-060.zip'
STOCK_ZIP_SHA256 = '9d69604ba5c4977a4573b61dc3337575f5945676c3247562f976adc519c8ed2f'
CREDITS = (b'(chat-to-all "using AI Strategy Builder")',
           b'(chat-to-all "see github.com/TMB-2197/aoe2-ai-strategy-builder")')


def recipe():
    p = json.loads(RECIPE.read_bytes())
    if (p['schema'], p['builder'], p['name'], p['version'], p['mod']) != (
        'aoe2.native-core.v1', native_vendor.COMMIT, 'AB-Core', '0.6.0', 'AOE2_BOT-Core-060'
    ):
        raise ValueError('unexpected core release or source revision')
    teacher_audit.check_digest(p['zip_sha256'])
    if not set(p['openings']) <= set(teacher_audit.ORDERS) - {'generic'}:
        raise ValueError('unsupported opening or change to fallback')
    return p


def stock_recipe():
    return dict(
        recipe(),
        name='AB-Stock',
        version='0.6.0',
        mod='AOE2_BOT-Stock-060',
        global_options={},
        options={},
        openings={},
        zip_sha256=teacher_audit.check_digest(STOCK_ZIP_SHA256),
    )


def sources(cache, vendor, *, restore=False):
    pins = json.loads(teacher_audit.MANIFEST.read_bytes())
    native_vendor.pins(pins)
    src = pins['builder']['alpha']
    teacher_audit.inputs(cache, src, restore=restore)
    files = native_vendor.binaries(vendor, restore=restore)
    for name in teacher_audit.INPUTS:
        if name.startswith('data/') and name != 'data/setup.ini':
            raw = teacher_audit.local(cache, name).read_bytes()
            teacher_audit.verify_file(raw, src['files'][name], name)
            files[name] = raw
    return files


def prepare(folder, files, p):
    """Write a private copy. Never use the author's configured game directories."""
    ai = folder / 'ai'
    ai.mkdir()
    (folder / 'tmp').mkdir()
    data = dict(files)
    data['data/setup.ini'] = native_setup.setup(p['name'], p['version'], ai)
    for key, stem in [('options', 'Options'), ('global_options', 'OptionsGlobal')]:
        data[f'data/{stem}.ini'] = native_setup.options(data[f'data/{stem}Default.ini'], p[key])
    for book, edits in p['openings'].items():
        name = f'data/build-orders/{book}.xlsx'
        cells = {('build-order', k): tuple(pair) for k, pair in edits.items()}
        data[name] = native_cells.patch_cells(data[name], cells, shared=True)
    for name, raw in data.items():
        path = teacher_audit.local(folder, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            f.write(raw)


def compile_de(folder):
    if os.name != 'nt':
        raise OSError('The pinned DE compiler requires Windows')
    system = Path(os.environ['SystemRoot'])
    env = dict(SystemRoot=str(system), WINDIR=str(system), PATH=str(system / 'System32'),
               TEMP=str(folder / 'tmp'), TMP=str(folder / 'tmp'))
    # Inherit no interactive loader error dialogs. Restore the CLI process mode.
    api = ctypes.windll.kernel32
    old = api.GetErrorMode()
    api.SetErrorMode(old | 0x8003)
    try:
        result = subprocess.run(
            [str(folder / 'bin/AICompilerDE.exe')], cwd=folder, env=env, timeout=30,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, input=b'\r\n\r\n',
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    finally:
        api.SetErrorMode(old)
    if result.returncode:
        raise ValueError(f'compiler failed: 0x{result.returncode & 0xffffffff:08x}')
    return result.stdout.decode('utf-8', errors='replace')


def inspect_script(raw, p):
    report = inspect_per(raw)
    if report['loads'] or report['xs'] or not report['direct']:
        raise ValueError('expected one self-contained PER with targeting actions')
    identity = f'(up-change-name "{p["name"]} {p["version"]}")'.encode('ascii')
    active = {line.strip().rstrip(b')') for line in raw.splitlines()}
    for form in (*CREDITS, identity):
        if form.rstrip(b')') not in active:
            raise ValueError('missing identity or Strategy Builder attribution')
    return report


def collect(folder, log, p):
    # This compiler also returns 0 on workbook errors. Require fresh outputs and a full log.
    limits = usage(log)
    for book in teacher_audit.ORDERS:
        if f"Loading: 'data/build-orders/{book}.xlsx'" not in log:
            raise ValueError(f'compiler skipped {book}')
    stem = p['name'] + ' ' + p['version'].replace('.', '_')
    ai = folder / 'ai'
    if set(ai.iterdir()) != {ai / (stem + suffix) for suffix in ('.ai', '.per')}:
        raise ValueError('missing or unexpected compiler output')
    marker = (ai / (stem + '.ai')).read_bytes()
    per = (ai / (stem + '.per')).read_bytes()
    scan = inspect_script(per, p)
    if scan['rules'] != limits['rules'][0]:
        raise ValueError('compiler and lexical rule counts disagree')
    return native_zip.make_zip(p['name'], marker, per), limits


def build(files, p, scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch, prefix='compile-') as path:
        folder = Path(path).resolve()
        prepare(folder, files, p)
        return collect(folder, compile_de(folder), p)


def verify_stock(raw: bytes):
    if not isinstance(raw, bytes):
        raise ValueError('expected PER bytes')
    stock = b'(up-change-name "AB-Stock 0.6.0")'
    core = b'(up-change-name "AB-Core 0.6.0")'
    if raw.count(stock) != 1 or core in raw:
        raise ValueError('expected one AB-Stock identity change')
    checks = json.loads(CHECKS.read_bytes())
    if not isinstance(checks, dict):
        raise ValueError('invalid checks file')
    teacher_audit.verify_file(raw.replace(stock, core, 1), checks.get('stock_per_sha256'), 'AB-Stock PER')


def check(blob, p):
    teacher_audit.verify_file(blob, p['zip_sha256'], f"{p['name']} ZIP")
    files = native_zip.read_zip(blob, p['name'])
    per = files[p['name'] + '.per']
    scan = inspect_script(per, p)
    if p['name'] == 'AB-Stock':
        verify_stock(per)
    return files, scan


def save(archive, blob):
    """Never replace a pre-existing local build."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        if archive.read_bytes() != blob:
            raise FileExistsError('different archive exists, choose a fresh --archive path')
        return
    with archive.open('xb') as out:
        out.write(blob)


def deploy(local, files, p):
    if local.name.lower() != 'local' or local.parent.name.lower() != 'mods':
        raise ValueError('specify the existing game profile mods/local directory')
    if conflicts(local, p['mod'], p['name']):
        raise FileExistsError('conflicting AI file in a different local or subscribed mod')
    return install(local, p['mod'], files, allow_game_info=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    for action in ('restore', 'build', 'check', 'install'):
        command = sub.add_parser(action)
        if action in ('restore', 'build'):
            command.add_argument('--cache', type=Path, default=CACHE)
            command.add_argument('--vendor', type=Path, default=VENDOR)
        if action != 'restore':
            command.add_argument('--stock', action='store_true',
                                 help='use AB-Stock with the original default strategy and its own archive')
            command.add_argument('--archive', type=Path, default=None)
        if action == 'install':
            command.add_argument('local', type=Path)
    args = parser.parse_args(argv)
    try:
        p = stock_recipe() if getattr(args, 'stock', False) else recipe()
        if args.cmd == 'restore':
            sources(args.cache, args.vendor, restore=True)
            print('Pinned data and unsigned compiler verified. No executable was run.')
            return
        archive = args.archive if args.archive is not None else (STOCK_ARCHIVE if args.stock else ARCHIVE)
        if args.cmd == 'build':
            files = sources(args.cache, args.vendor)
            blob, limits = build(files, p, ROOT / 'build/native-core')
            check(blob, p)
            save(archive, blob)
            print(json.dumps(limits))
        with archive.open('rb') as stream:
            blob = stream.read(native_zip.MAX_BLOB + 1)
        pair, summary = check(blob, p)
        print(json.dumps({'zip_sha256': sha256(blob).hexdigest(), 'per': summary}))
        if args.cmd == 'install':
            print('Installed or verified:', deploy(args.local, pair, p).name)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
