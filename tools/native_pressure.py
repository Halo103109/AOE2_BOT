"""Audit rule pressure without disclosing the upstream script or editing jumps."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
import re

from tools import native_inventory as inv

SNAPSHOT = inv.CHECKS.with_name('ab-core-pressure.json')
# Identical procedure bodies may execute in different contexts. Never infer
# execution equivalence from the equality classes used below.
LEX = re.compile(r'"(?:\\.|[^"\\])*"|;[^\n]*|[()]|[^\s();"]+')
WRITES = {'up-modify-goal', 'up-modify-flag', 'up-modify-sn', 'set-goal'}
CALL = re.compile(r'\(up-modify-goal ___ra\d+___ c:= (-?\d+)\)')
DIRECT = re.compile(r'\(up-jump-direct c: ([^\s)]+)\)')
DYNAMIC = re.compile(r'\(up-jump-direct g: ([^\s)]+)\)')


def normalized(s):
    return tuple(t for t in LEX.findall(s) if not t.startswith(';'))


def features(text):
    pieces = re.split(r'; Rule #(\d+)\r\n', text)
    bodies = pieces[2::2]
    if list(map(int, pieces[1::2])) != list(range(inv.SIZE)) or len(bodies) != inv.SIZE:
        raise ValueError('not the audited address space')
    named = {name: int(n) for name, n in
             re.findall(r'\(defconst (_fcn_[\w:-]+) (\d+)\)', pieces[0])}
    labels = [(start, role) for start, end, role, _ in inv.layout() for _ in range(start, end)]
    pinned = set(named.values()) | {0}
    near = set()
    jumps, returns, indirect = [], [], []
    rows = []
    ids = {}
    for i, raw in enumerate(bodies):
        code = inv.IGNORE.sub(' ', raw)
        before, after = code.split('=>')
        action = inv.HEAD.findall(after)
        facts = inv.HEAD.findall(before)[1:]
        size = len(action) + len(facts)
        if not 2 <= size <= 32:
            raise ValueError('unexpected rule size')
        jumps += [int(t) if t.isdigit() else named[t] for t in DIRECT.findall(code)]
        indirect += DYNAMIC.findall(code)
        returns += [int(n) for n in CALL.findall(code) if n != '-1']
        if '(up-jump-rule ' in code:
            if '(up-jump-rule -1)' not in code:
                raise ValueError('unexpected relative jump')
            near.update(range(i - 2, i + 2))
        role = ('jump' if len(action) == 1 and action[0] in inv.JUMPS else
                'noop' if action == ['do-nothing'] else
                'direct' if not inv.ORDERS.isdisjoint(action) else
                'literal_write' if facts == ['true'] and set(action) <= WRITES and
                not CALL.search(code) else 'other')
        # A do-nothing action may have stateful operations on its fact side.
        kind = 'true' if facts == ['true'] else 'stateful' if any(
            h.startswith(('up-modify-', 'up-set-', 'up-get-', 'up-find-',
                          'up-remove-', 'up-reset-')) for h in facts) else 'other'
        key = normalized(raw)
        # IDs are scoped to this census, assigned in order, with no operands.
        domain, group = labels[i]
        rows.append(dict(id=i, section=domain, group=group, equal=ids.setdefault(key, len(ids)),
                         facts=len(facts), actions=len(action), size=size, condition=kind, effect=role))
    if any(not re.fullmatch('___ra[1-6]___', token) for token in indirect):
        raise ValueError('unclassified indirect jump')
    pinned.update(jumps)
    pinned.update(returns)
    if min(pinned) < 0 or max(pinned) >= len(rows):
        raise ValueError('unexpected static destination')
    for row in rows:
        row.update(entry=int(row['id'] in pinned), relative_zone=int(row['id'] in near))
    return rows, dict(absolute_jumps=len(jumps), indirect_returns=len(indirect),
                      literal_return_addresses=len(returns), known_entries=len(pinned))


def pack(rows):
    """Screen adjacent purely unconditional writes. Do not produce a patch."""
    runs = []
    for row in rows:
        if row['effect'] != 'literal_write' or row['relative_zone']:
            continue
        if (runs and not row['entry'] and row['id'] == runs[-1]['last'] + 1 and
                row['section'] == runs[-1]['section'] and
                runs[-1]['elements'] + row['actions'] <= 32):
            runs[-1]['last'] = row['id']
            runs[-1]['elements'] += row['actions']
        else:
            runs.append(dict(first=row['id'], last=row['id'], elements=row['size'],
                             section=row['section'], group=row['group']))
    return [r for r in runs if r['last'] > r['first']]


def summary(rows, flow):
    equal = defaultdict(list)
    for r in rows:
        equal[r['equal']].append(r)
    copies = [group for group in equal.values() if len(group) > 1]
    kinds = Counter()
    for group in copies:
        kinds[group[0]['effect']] += len(group) - 1
    runs = pack(rows)
    by_area = Counter()
    for r in runs:
        by_area[r['group']] += r['last'] - r['first']
    return dict(schema='ab.rule.pressure.v1', total=len(rows), distinct=len(equal),
                repeated_classes=len(copies), duplicate_surplus=sum(kinds.values()),
                copies_by_effect=dict(kinds), flow=flow,
                noops=dict(Counter(r['condition'] for r in rows if r['effect'] == 'noop')),
                pack_candidates=runs, possible_savings_by_area=dict(by_area),
                possible_savings=sum(by_area.values()), validated_deletions=0)


def signature_csv(rows):
    """Aggregate structure only. No operands, constants, destinations or PER text."""
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def analyze(blob):
    files, _ = inv.native_core.check(blob, inv.native_core.recipe())
    return features(files['AB-Core.per'].decode('utf-8-sig'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=inv.native_core.ARCHIVE)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args(argv)
    rows, flow = analyze(args.source.read_bytes())
    result = summary(rows, flow)
    if result != json.loads(SNAPSHOT.read_bytes()):
        parser.error('pressure differs from the reviewed snapshot')
    if args.csv:
        with args.csv.open('x', encoding='ascii', newline='') as f:
            f.write(signature_csv(rows))
    print(json.dumps({k: v for k, v in result.items() if k != 'pack_candidates'}))


if __name__ == '__main__':
    main()
