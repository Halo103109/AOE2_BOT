"""Cross-check anonymous review hypotheses against the exact local AB-Core.

No script body, argument data, or rewrite is emitted. This is a structural
screen for further study. It does not establish reachability or equivalence.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from tools import native_inventory as inv, native_pressure as pressure

CHECKS = inv.CHECKS.with_name('ab-core-reuse.json')


def key(block, start):
    """Make only internal *direct* addresses relative. Preserve operands elsewhere."""
    def rel(m):
        dst = int(m[1])
        return f'@local-{dst - start}' if start <= dst < start + len(block) else m[0]
    return tuple(pressure.normalized(re.sub(r'(?<=\(up-jump-direct c: )(\d+)(?=\))', rel, text))
                 for text in block)


def analyze(blob):
    files, _ = inv.native_core.check(blob, inv.native_core.recipe())
    text = files['AB-Core.per'].decode('utf-8-sig')
    rows, _ = pressure.features(text)
    parts = re.split(r'; Rule #\d+\r\n', text)
    named = dict(re.findall(r'\(defconst (_fcn_[\w:-]+) (\d+)\)', parts[0]))
    code = [inv.IGNORE.sub(' ', s) for s in parts[1:]]
    incoming = defaultdict(set)
    other, indirect, next_rule = [], 0, 0
    for n, s in enumerate(code):
        for t in pressure.DIRECT.findall(s):
            incoming[int(named.get(t, t))].add(n)
        for t in pressure.CALL.findall(s):
            if t != '-1':
                if int(t) != n + 1:
                    raise ValueError('nonlocal literal return')
                incoming[int(t)].add(n)
                next_rule += 1
        indirect += len(pressure.DYNAMIC.findall(s))
        if ('up-jump-dynamic' in s or 'up-get-rule-id' in s or
                s.count('(up-jump-direct ') != len(pressure.DIRECT.findall(s)) + len(pressure.DYNAMIC.findall(s))):
            other.append(n)
        for op in re.findall(r'\([^()]*___ra\d+___[^()]*\)', s):
            if not (pressure.DYNAMIC.fullmatch(op) or pressure.CALL.fullmatch(op)):
                other.append(n)
    if other:
        raise ValueError('address analysis incomplete')

    def outside(start, size):
        return sorted({src for i in range(start, start + size)
                       for src in incoming[i] if not start <= src < start + size})

    loops = []
    expected = key(code[461:466], 461)
    for n in range(len(code) - 4):
        if '(up-jump-rule -1)' not in code[n + 4] or key(code[n:n+5], n) != expected:
            continue
        if (outside(n, 5) or (n + 5 < len(code) and '(up-jump-rule ' in code[n + 5])
                or any(n <= int(entry) < n + 5 for entry in named.values())):
            raise ValueError('unexpected loop entry')
        if (pressure.DIRECT.findall(code[n]) != [str(n + 3)] or
                pressure.DIRECT.findall(code[n + 2]) != [str(n)]):
            raise ValueError('loop does not close')
        loops.append(n)
    # A single duplicate tail already returns to its caller. A common tail
    # could therefore replace one full copy with one jump, assuming the
    # addressing, scratch state, and execution budgets can all be verified.
    tails = [1521, 1544]
    if (key(code[1521:1529], 1521) != key(code[1544:1552], 1544) or
            any(outside(n, 8) or not pressure.DYNAMIC.search(code[n+7]) for n in tails)):
        raise ValueError('tail changed')
    pairs = (646, 748, 908, 967, 8073)
    if len({key(code[n:n+2], n) for n in pairs}) != 1:
        raise ValueError('different group operations')
    blocked = {str(n): sorted(incoming[n+1]) for n in pairs if incoming[n+1]}
    noops = [row['id'] for row in rows if row['effect'] == 'noop' and row['condition'] == 'true']
    eligible = [n for n in noops if not rows[n]['entry'] and not rows[n]['relative_zone']]
    return dict(schema='ab.reuse.v1', signature_source='ab-core-signatures.csv',
                direct_and_return_entries=len(set(k for k, v in incoming.items() if v)),
                literal_next_rule=next_rule, indirect_returns=indirect, unexpected_operations=other,
                true_noop={str(n): sorted(incoming[n]) for n in noops}, review_in_place=eligible,
                blocked_second_entries=blocked, common_tail=dict(starts=tails, length=8,
                    ideal_net_before_relocation=7),
                repeated_loop=dict(starts=loops, length=5, original_rules=5 * len(loops),
                    estimated_with_shared_exit=len(loops) + 5 + 1,
                    ideal_net_before_relocation=4 * len(loops) - 6),
                validated_deletions=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=inv.native_core.ARCHIVE)
    args = parser.parse_args(argv)
    actual = analyze(args.source.read_bytes())
    if actual != json.loads(CHECKS.read_bytes()):
        parser.error('structural findings changed')
    print(json.dumps(actual, sort_keys=True))


if __name__ == '__main__':
    main()
