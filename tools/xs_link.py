"""Rebuild AB-Core-Learn 0.6.1 with only the scoring step moved into static XS.

This module never launches the game. Keep the two-file baseline intact. Rebuild
the trailer so that both withdrawal calls and the final skip still land on the
right rules. Check the reverse transform against the exact original script.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from tools import learned_link as legacy, native_inventory, xs_archive, xs_collect, xs_scores
from tools import learned_guard as guard
from tools.learned_link import _once, _require

NAME = 'AB-Core-XS'
VERSION = '0.6.2'
MOD = 'AOE2_BOT-Core-XS-062'
ARCHIVE = legacy.ARCHIVE.with_name(MOD + '.zip')
LOCK = legacy.LOCK.with_name('ab-core-xs-062.json')
IDENTITY = f'(up-change-name "{NAME} {VERSION}")'.encode('ascii')
INCLUDE = f'(include "{NAME}.xs")\r\n'.encode('ascii')
START = b'; Rule #0\r\n'


def _xs():
    return xs_scores.render().replace('\n', '\r\n').encode('ascii')


def extension():
    return legacy.extension(scoring=xs_collect.render())


def _original(raw):
    legacy.verify_base(raw)
    # Legacy verifies 12000..12099. Check the additional input bank independently.
    _require(not re.search(rb'(?<!\d)121\d\d(?!\d)', raw), 'unexpected feature Goal reference')
    _require(not re.search(rb'\(\s*include\b', raw, re.I), 'base has an include')


def link(original):
    _original(original)
    extra, _, hooks = extension()
    raw = guard.patch(_once(original, legacy.OLD_ID, IDENTITY), hooks)
    raw = _once(raw, START, INCLUDE + START)
    raw = _once(raw, legacy.ANCHOR, legacy._call())
    return _once(raw, legacy.END, extra + legacy.END)


def unlink(raw):
    extra, _, hooks = extension()
    raw = _once(raw, extra + legacy.END, legacy.END)
    raw = _once(raw, legacy._call(), legacy.ANCHOR)
    raw = _once(raw, INCLUDE + START, START)
    original = guard.patch(_once(raw, IDENTITY, legacy.OLD_ID), hooks, reverse=True)
    _original(original)
    return original


def assemble(source):
    """Use the frozen local learning package, not a recompiled teacher."""
    files, _ = legacy.check(source)
    base = legacy.unlink(files[legacy.NAME + '.per'])
    return xs_archive.make_zip(NAME, files[legacy.NAME + '.ai'], link(base), _xs())


def receipt(blob):
    files = xs_archive.read_zip(blob, NAME)
    raw, xs = files[NAME + '.per'], files[NAME + '.xs']
    _require(xs == _xs(), 'XS differs from the model export')
    original = unlink(raw)
    extra, count, hooks = extension()
    scan = legacy.core.inspect_per(raw)
    _require(scan['xs'] == 2 and scan['loads'] == 0 and scan['direct'] == 276,
             'unexpected call, dependency or order')
    stats = native_inventory.checked(raw)
    before = legacy.recovery()
    modules = legacy.breakdown()
    scoring = modules.pop('scoring')
    calls = xs_collect.render()
    modules['collect_and_call'] = calls.count('(defrule')
    saved = scoring - modules['collect_and_call']
    _require(0 < saved == before['inventory']['rules'] - count, 'rule savings')
    _require(stats['rules'] == count == legacy.RULES + sum(modules.values()), 'rule budget')
    return dict(schema='ab.core.xs.v1', name=NAME, version=VERSION, mod=MOD,
                source_zip=before['zip_sha256'], source_per=before['per_sha256'],
                base_sha256=sha256(original).hexdigest(), actors=before['actors'],
                zip_sha256=sha256(blob).hexdigest(), per_sha256=sha256(raw).hexdigest(),
                xs_sha256=sha256(xs).hexdigest(), extension_sha256=sha256(extra).hexdigest(),
                hooks=sorted([legacy.ENTRY, *hooks]), inventory=stats, modules=modules,
                xs_bytes=len(xs), xs_calls=scan['xs'], score_rules_before=scoring, saved=saved)


def check(blob):
    result = receipt(blob)
    _require(result == json.loads(LOCK.read_bytes()), 'candidate or source drift')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='cmd', required=True)
    for kind in ('build', 'check'):
        cmd = commands.add_parser(kind)
        cmd.add_argument('--archive', type=Path, default=ARCHIVE)
        if kind == 'build':
            cmd.add_argument('--source', type=Path, default=legacy.ARCHIVE)
    args = parser.parse_args(argv)
    try:
        if args.cmd == 'build':
            blob = assemble(legacy._read(args.source))
            check(blob)
            legacy.core.save(args.archive, blob)
        with args.archive.open('rb') as handle:
            result = check(handle.read(xs_archive.MAX_BLOB + 1))
        print(json.dumps(dict(name=NAME, rules=result['inventory']['rules'],
                              saved=result['saved'], remaining=result['inventory']['remaining'],
                              sha256=result['zip_sha256']), sort_keys=True))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
