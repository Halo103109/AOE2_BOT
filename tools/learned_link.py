"""Link a production policy into the pinned local AB-Core without shifting a rule.

Only a build-time operation. No compiler, process, network or model is needed
by the resulting game AI. The original iterator remains the sole order writer.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import json
import re

from tools import learned_actor, learned_guard as guard, learned_priority as policy
from tools import native_core as core, native_inventory, native_zip

NAME = 'AB-Core-Learn'
VERSION = '0.6.1'
MOD = 'AOE2_BOT-Core-Learn-061'
ARCHIVE = core.ROOT / 'build/releases' / (MOD + '.zip')
LOCK = core.ROOT / 'experiments/teachers/ab-core-learn-061.json'
OLD_ID = b'(up-change-name "AB-Core 0.6.0")'
NEW_ID = f'(up-change-name "{NAME} {VERSION}")'.encode('ascii')
END = b';=== END-SCRIPT ===\r\n'
RULES = 8715
ENTRY, RESUME = 6776, 6777
ANCHOR = (b'; Rule #6776\r\n\t(defrule\r\n\t\t(up-modify-goal var4989 c:= 16)\r\n'
          b'\t\t=>\r\n\t\t(do-nothing))\r\n')
BEGIN = b'; AB-CORE-LEARN BEGIN\r\n'
FINISH = b'; AB-CORE-LEARN END\r\n'


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _once(data, before, after):
    _require(data.count(before) == 1, 'missing or repeated hook')
    return data.replace(before, after, 1)


def verify_base(raw):
    fixed = json.loads(core.CHECKS.read_bytes())
    core.teacher_audit.verify_file(raw, fixed['per_sha256'], 'original PER')
    _require(raw.endswith(END) and BEGIN not in raw and FINISH not in raw, 'script boundaries')
    header, _, body = raw.partition(b'; Rule #0\r\n')
    ids = re.findall(rb'; Rule #(\d+)\r\n', raw)
    _require(list(map(int, ids)) == list(range(RULES)), 'original address space')
    symbols = {key.decode(): int(value) for key, value in
               re.findall(rb'\(defconst\s+([\w-]+)\s+(-?\d+)\)', header)}
    for array, start in zip((68, 66, 67), policy.COLUMNS):
        for i in range(policy.TOP + 1):
            _require(symbols[f'array{array}_{i}'] == start + i, 'unexpected queue layout')
    _require(symbols['var4989'] == 40 and symbols['var4994'] == symbols['var1275'] and
             symbols['varTmp2502'] == 84 and symbols['varTmp2503'] == 107, 'production aliases')
    _require(all(symbols[k] == v for k, v in policy.LINES.items()), 'unit mapping')
    _require(all(symbols['ri-' + k.replace('_', '-')] == v for k, v in policy.TECH.items()),
             'upgrade mapping')
    # The only 12000 occurrences in this build are arithmetic literals.
    # Remove just those operands before checking direct numeric references.
    body = re.sub(rb'\bc:(?:mod|\*|<|>) 12000(?=\))', b'', body)
    _require(not any(12000 <= n < 12100 for n in symbols.values()) and
             not re.search(rb'(?<!\d)120\d\d(?!\d)', body), 'private goals conflict')
    _require(ANCHOR in raw, 'unknown production hook')
    _require([symbols[k] for k in ('spearman', 'pikeman', 'halberdier')] == [93, 358, 359],
             'spear line ABI')
    _require([symbols[k] for k in ('spearman-line', 'donjon-spearman-line', 'camel-rider-line')]
             == [-295, -227, -288], 'anti-cavalry lines')
    _require(symbols['sn-target-player'] == 249 and symbols['game-time'] == 0, 'target ABI')
    _require(all(symbols[k] == n for k, n in guard.SYMBOLS.items()), 'micro ABI')
    _require(symbols['_fcn_DUC_train'] == 687 and symbols['var1275'] == 15855,
             'native executor moved')


def _call():
    return ANCHOR.replace(b'(do-nothing)', f'(up-jump-direct c: {RULES + 1})'.encode('ascii'))


def extension(*, scoring=None):
    body = policy.block(RESUME, scoring=scoring)
    micro, hooks = guard.subroutines(RULES + 1 + body.count('(defrule'))
    body += micro
    _require(body.isascii() and '\r' not in body and max(map(len, body.splitlines())) < 255,
             'invalid generated rule text')
    count = native_inventory.checked(body.encode())['rules']
    # Normal fall-through after the old last rule must never call this subroutine.
    last = RULES + count + 1
    _require(last < 10000, 'DE rule budget exhausted')
    skip = policy.rule(['(true)'], [f'(up-jump-direct c: {last})'])
    finish = policy.rule(['(true)'], ['(do-nothing)'])
    code = (skip + body + finish).replace('\n', '\r\n').encode('ascii')
    return BEGIN + code + FINISH, last + 1, hooks


def link(original):
    verify_base(original)
    extra, count, hooks = extension()
    raw = guard.patch(_once(original, OLD_ID, NEW_ID), hooks)
    raw = _once(raw, ANCHOR, _call())
    raw = _once(raw, END, extra + END)
    stats = core.inspect_script(raw, dict(name=NAME, version=VERSION))
    _require(stats['rules'] == count and stats['direct'] == 276, 'unexpected rule count or orders')
    return raw


def unlink(raw):
    """Recover only the exact pinned original, never an arbitrary script."""
    extra, _, hooks = extension()
    raw = _once(raw, extra + END, END)
    raw = _once(raw, _call(), ANCHOR)
    raw = guard.patch(_once(raw, NEW_ID, OLD_ID), hooks, reverse=True)
    verify_base(raw)
    return raw


def assemble(source):
    files, _ = core.check(source, core.recipe())
    original = files['AB-Core.per']
    raw = link(original)
    _require(unlink(raw) == original, 'base round trip')
    return native_zip.make_zip(NAME, files['AB-Core.ai'], raw)



def recovery():
    return json.loads(LOCK.read_bytes())


def recipe():
    return dict(core.recipe(), name=NAME, version=VERSION, mod=MOD, zip_sha256=recovery()['zip_sha256'])


def breakdown():
    counts = {key: text.count('(defrule') for key, text in (
        ('diplomacy', policy.learned_route.render()), ('scoring', policy.learned_scores.render()),
        ('selection', policy.select()), ('reorder', policy.reorder()))}
    size = policy.block(RESUME).count('(defrule')
    counts['clock_target_return'] = size - sum(counts.values())
    counts['withdrawal'] = guard.subroutines(RULES + size + 1)[0].count('(defrule')
    counts['skip_and_end'] = 2
    return counts


def receipt(blob):
    files = native_zip.read_zip(blob, NAME)
    raw = files[NAME + '.per']
    original = unlink(raw)
    stats = native_inventory.checked(raw)
    extra, count, hooks = extension()
    modules = breakdown()
    _require(count == stats['rules'] == RULES + sum(modules.values()), 'rule accounting')
    _require(stats['footprints']['direct_orders'] == 276, 'unexpected direct orders')
    models = {}
    for key in learned_actor.POLICIES:
        item = learned_actor.load_actor(key)
        models[key] = dict(sha256=item.sha256, inputs=len(item.features), actions=len(item.actions),
                           scale=item.scale)
    return dict(schema='ab.core.learn.v1', name=NAME, version=VERSION, mod=MOD,
                base_sha256=sha256(original).hexdigest(), base_zip=core.recipe()['zip_sha256'],
                zip_sha256=sha256(blob).hexdigest(), per_sha256=sha256(raw).hexdigest(),
                extension_sha256=sha256(extra).hexdigest(), actors=models, modules=modules,
                projection=guard.learned_projection.batch_data.digest(guard.learned_projection.load()),
                hooks=sorted([ENTRY, *hooks]), base_rules=RULES, inventory=stats)


def check(blob):
    p = recipe()
    files, stats = core.check(blob, p)
    _require(receipt(blob) == recovery(), 'artifact or source drift')
    return files, stats


def _read(path):
    with path.open('rb') as stream:
        blob = stream.read(native_zip.MAX_BLOB + 1)
    _require(len(blob) <= native_zip.MAX_BLOB, 'oversized archive')
    return blob


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='cmd', required=True)
    for mode in ('build', 'check', 'install'):
        cmd = commands.add_parser(mode)
        cmd.add_argument('--archive', type=Path, default=ARCHIVE)
        if mode == 'build':
            cmd.add_argument('--source', type=Path, default=core.ARCHIVE)
        if mode == 'install':
            cmd.add_argument('local', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.cmd == 'build':
            out = assemble(_read(args.source))
            check(out)
            core.save(args.archive, out)
        blob = _read(args.archive)
        files, stats = check(blob)
        print(json.dumps(dict(sha256=sha256(blob).hexdigest(), name=NAME, rules=stats['rules'],
                              remaining=native_inventory.LIMIT - stats['rules'],
                              added=breakdown()), sort_keys=True))
        if args.cmd == 'install':
            print('Installed or verified:', core.deploy(args.local, files, recipe()).name)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
