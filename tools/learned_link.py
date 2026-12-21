"""Link a production policy into the pinned local AB-Core without shifting a rule.

Only a build-time operation. No compiler, process, network or model is needed
by the resulting game AI. The original iterator remains the sole order writer.
"""
from __future__ import annotations

from hashlib import sha256
import json
import re

from tools import learned_priority as policy, native_core as core, native_zip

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


def _call():
    return ANCHOR.replace(b'(do-nothing)', f'(up-jump-direct c: {RULES + 1})'.encode('ascii'))


def extension():
    body = policy.block(RESUME)
    _require(body.isascii() and '\r' not in body and max(map(len, body.splitlines())) < 255,
             'invalid generated rule text')
    count = core.inspect_per(body.encode())['rules']
    # Normal fall-through after the old last rule must never call this subroutine.
    last = RULES + count + 1
    _require(last < 10000, 'DE rule budget exhausted')
    skip = policy.rule(['(true)'], [f'(up-jump-direct c: {last})'])
    finish = policy.rule(['(true)'], ['(do-nothing)'])
    code = (skip + body + finish).replace('\n', '\r\n').encode('ascii')
    return BEGIN + code + FINISH, last + 1


def link(original):
    verify_base(original)
    extra, count = extension()
    raw = _once(original, OLD_ID, NEW_ID)
    raw = _once(raw, ANCHOR, _call())
    raw = _once(raw, END, extra + END)
    stats = core.inspect_script(raw, dict(name=NAME, version=VERSION))
    _require(stats['rules'] == count and stats['direct'] == 276, 'unexpected rule count or orders')
    return raw


def unlink(raw):
    """Recover only the exact pinned original, never an arbitrary script."""
    extra, _ = extension()
    raw = _once(raw, extra + END, END)
    raw = _once(raw, _call(), ANCHOR)
    raw = _once(raw, NEW_ID, OLD_ID)
    verify_base(raw)
    return raw


def assemble(source):
    files, _ = core.check(source, core.recipe())
    original = files['AB-Core.per']
    raw = link(original)
    _require(unlink(raw) == original, 'base round trip')
    return native_zip.make_zip(NAME, files['AB-Core.ai'], raw)
