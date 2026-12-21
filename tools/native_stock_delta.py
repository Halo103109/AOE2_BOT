"""Byte-level rule text delta between pinned local AB-Stock and AB-Core 0.6.0.

Summary counts only; no script text, paths, behavioral equivalence, or originality.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from tools import native_core, native_inventory as inv, native_zip, teacher_audit

SCHEMA, VERSION = 'ab.stock-delta.v1', '0.6.0'
STOCK_ID = f'(up-change-name "AB-Stock {VERSION}")'.encode('ascii')
CORE_ID = f'(up-change-name "AB-Core {VERSION}")'.encode('ascii')
RULE_SPLIT = re.compile(rb'; Rule #(\d+)\r\n')


def align_stock(raw: bytes) -> bytes:
    if type(raw) is not bytes or raw.count(STOCK_ID) != 1 or CORE_ID in raw:
        raise ValueError('expected one AB-Stock identity change')
    return raw.replace(STOCK_ID, CORE_ID, 1)


def split_rules(raw: bytes, expected: int) -> tuple[bytes, list[bytes]]:
    if type(raw) is not bytes or expected <= 0:
        raise ValueError('expected PER bytes and positive rule count')
    pieces = RULE_SPLIT.split(raw)
    header, tags, bodies = pieces[0], pieces[1::2], pieces[2::2]
    if (len(bodies) != expected or tags != [str(i).encode('ascii') for i in range(expected)]
            or any(body.count(b'(defrule') != 1 for body in bodies)):
        raise ValueError('broken rule numbering or count')
    return header, bodies


def compare_per(stock_raw: bytes, core_raw: bytes, *, zones=None) -> dict:
    if type(core_raw) is not bytes or core_raw.count(CORE_ID) != 1 or STOCK_ID in core_raw:
        raise ValueError('expected one AB-Core identity change')
    aligned = align_stock(stock_raw)
    for raw in (aligned, core_raw):
        active = {line.strip().rstrip(b')') for line in raw.splitlines()}
        if any(form.rstrip(b')') not in active for form in (*native_core.CREDITS, CORE_ID)):
            raise ValueError('missing identity or Strategy Builder attribution')
    spans = tuple((s, e, r) for s, e, r, *_ in (inv.layout() if zones is None else zones))
    if (not spans or spans[0][0] != 0 or any(e <= s or not isinstance(r, str) or not r for s, e, r in spans)
            or any(a[1] != b[0] for a, b in zip(spans, spans[1:]))):
        raise ValueError('invalid layout')
    total = spans[-1][1]
    stock_hdr, stock_rules = split_rules(aligned, total)
    core_hdr, core_rules = split_rules(core_raw, total)
    roles: dict[str, dict[str, int]] = {}
    for start, end, role in spans:
        same = sum(stock_rules[i] == core_rules[i] for i in range(start, end))
        g = roles.setdefault(role, {'rules': 0, 'same': 0, 'different': 0})
        g['rules'], g['same'], g['different'] = (
            g['rules'] + end - start, g['same'] + same, g['different'] + end - start - same)
    same_total = sum(v['same'] for v in roles.values())
    return dict(schema=SCHEMA, version=VERSION, stock_per_sha256=sha256(aligned).hexdigest(),
                per_sha256=sha256(core_raw).hexdigest(), header_differs=stock_hdr != core_hdr,
                rules=total, same=same_total, different=total - same_total, roles=roles)


def compare_zips(stock_blob: bytes, core_blob: bytes) -> dict:
    stock_p, core_p = native_core.stock_recipe(), native_core.recipe()
    if (stock_p['name'], stock_p['version'], core_p['name'], core_p['version']) != (
            'AB-Stock', VERSION, 'AB-Core', VERSION):
        raise ValueError('unexpected recipe identity or version')
    stock_files, stock_scan = native_core.check(stock_blob, stock_p)
    core_files, core_scan = native_core.check(core_blob, core_p)
    checks = json.loads(native_core.CHECKS.read_bytes())
    if (stock_scan['rules'] != inv.SIZE or core_scan['rules'] != inv.SIZE
            or not isinstance(checks, dict) or checks.get('version') != VERSION):
        raise ValueError('unexpected rule count or checks metadata')
    result = compare_per(stock_files[stock_p['name'] + '.per'], core_files[core_p['name'] + '.per'])
    if (result['stock_per_sha256'] != teacher_audit.check_digest(checks.get('stock_per_sha256'))
            or result['per_sha256'] != teacher_audit.check_digest(checks.get('per_sha256'))):
        raise ValueError('PER digest mismatch')
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock', type=Path, default=native_core.STOCK_ARCHIVE)
    parser.add_argument('--core', type=Path, default=native_core.ARCHIVE)
    args = parser.parse_args(argv)
    try:
        blobs = []
        for path in (args.stock, args.core):
            with path.open('rb') as stream:
                blob = stream.read(native_zip.MAX_BLOB + 1)
            if len(blob) > native_zip.MAX_BLOB:
                raise ValueError('archive exceeds size limit')
            blobs.append(blob)
        print(json.dumps(compare_zips(*blobs), sort_keys=True))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
