"""Read-only PER entry probe and lexical census. Never execute PER/XS or start matches."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from tools.audit_ai import TOKENS
from tools.teacher_audit import ENTRY, MANIFEST, local, official, verify_file
from tools.teacher_flow import parse

RECEIPT = MANIFEST.with_name('per-xs-host.json')
CONTROL = MANIFEST.parents[2] / 'candidates/AOE2_BOT-Commanders-056.zip'
LOGIC = {'and', 'or', 'not'}
XS_SKIP = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)
DECL = re.compile(r'\b(?:int|bool|void|float|string|vector)\s+(\w+)\s*\(')


def host(root):
    """Use the actual parser and binding lists from a trusted local AOE2_sim checkout."""
    root = root.resolve(strict=True)
    sys.path.insert(0, str(root))
    try:
        from sim.per import bindings, language
    finally:
        sys.path.pop(0)
    digests = {}
    for mod in (bindings, language):
        path = Path(mod.__file__).resolve()
        if path != root / 'sim/per' / path.name:
            raise ValueError('unexpected simulator import')
        # Normalize checkout line endings only for source modules. The AI bytes are exact.
        source = path.read_text(encoding='utf-8')
        digests[path.name] = sha256(source.encode('utf-8')).hexdigest()
    vocabulary = {'fact': set(language.FACTS) | LOGIC, 'action': set(language.ACTIONS)}
    signature = dict(sha256=digests, facts=len(language.FACTS), actions=len(language.ACTIONS),
                     logic=sorted(LOGIC), active_sn=len(bindings.ACTIVE))
    return language, vocabulary, bindings.ACTIVE, signature


def walk(row):
    yield row
    for item in row[1:]:
        if isinstance(item, tuple):
            yield from walk(item)


def scan(per, xs, vocabulary, active):
    """All literal branches. Position matters. Never infer argument or runtime support."""
    rows = [rule for raw in per for rule in parse(raw.decode('utf-8-sig'))[0]]
    if not rows:
        raise ValueError('no literal rules')
    ops, missing, math, callbacks = Counter(), Counter(), Counter(), Counter()
    sn, fact_ids = set(), set()
    blocked = 0
    for rule in rows:
        gap = False
        for role, side in zip(('fact', 'action'), rule):
            for top in side:
                for op, *args in walk(top):
                    key = f'{role}:{op}'
                    ops[key] += 1
                    if op not in vocabulary[role]:
                        missing[key] += 1
                        gap = True
                    sn.update(a for a in args if isinstance(a, str) and a.startswith('sn-'))
                    if op == 'xs-script-call' and args:
                        callbacks[args[0]] += 1
                    if op == 'up-get-fact' and args:
                        fact_ids.add(args[0])
                    if op in ('up-modify-goal', 'up-modify-sn') and len(args) > 1:
                        math[args[1].split(':', 1)[-1] or '(empty)'] += 1
        blocked += gap
    text = '\n'.join(XS_SKIP.sub(' ', raw.decode('utf-8-sig')) for raw in xs)
    declarations = {s.lower() for s in DECL.findall(text)}
    # teacher_flow.parse folds case, so this is only a lexical name match.
    targets = {s[1:-1] for s in callbacks if isinstance(s, str) and s.startswith('"')}
    tokens = Counter(t.lower() for raw in per for t in TOKENS.findall(raw.decode('utf-8-sig'))
                     if t.startswith('#'))
    return dict(
        rules=len(rows), role_names=len(ops), missing_names=len(missing),
        sites=sum(ops.values()), missing_sites=sum(missing.values()), rules_with_gap=blocked,
        missing=dict(missing), directives=dict(tokens),
        named_sn_in_rules=len(sn), active_sn_names=len(sn & active), modify_tokens=dict(math),
        get_fact_args=len(fact_ids),
        direct_sites=sum(ops[f'action:up-target-{x}'] for x in ('objects', 'point')),
        xs=dict(sites=sum(callbacks.values()), literal_targets=len(targets),
                declared_targets=len(targets & declarations), functions=len(declarations),
                api_sites=dict(Counter(re.findall(r'\b(xs[A-Z]\w*)\s*\(', text)))))


def probe(engine, entry, per, xs):
    language, vocab, active, _ = engine
    try:
        program = language.parse(entry)
    except UnicodeDecodeError:
        status = 'invalid UTF-8'
    except language.ScriptError as err:
        status = str(err)
    else:
        status = f'parsed {len(program.rules)} rules'
    return dict(entry=status, per_files=len(per), xs_files=len(xs),
                per_sha256=sha256(b'\n'.join(per)).hexdigest(),
                xs_sha256=[sha256(raw).hexdigest() for raw in xs],
                **scan(per, xs, vocab, active))


def bundle(engine, path, name, has_xs=False):
    with ZipFile(path) as z:
        per = z.read(f'resources/_common/ai/{name}.per')
        xs = [z.read(f'resources/_common/xs/{name}.xs')] if has_xs else []
    return probe(engine, per, [per], xs)


def stock(engine, game):
    inventory = official(game)
    files = {}
    for name, digest in sorted(inventory['files'].items()):
        data = local(game / 'resources/_common', name).read_bytes()
        verify_file(data, digest, name)
        files[name] = data
    per = [v for k, v in files.items() if k.endswith(('.per', '.per2'))]
    xs = [v for k, v in files.items() if k.endswith('.xs')]
    return dict(tree_sha256=inventory['tree_sha256'], **probe(engine, files[ENTRY], per, xs))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sim', type=Path, required=True, help='trusted AOE2_sim source checkout')
    cli.add_argument('--releases', type=Path, help='local 060 and 075 release directory')
    cli.add_argument('--game', type=Path, help='installed AoE2DE root')
    cli.add_argument('--library', action='store_true', help='verify and scan local teacher pairs')
    cli.add_argument('--immortal-stdin', action='store_true', help='pinned mirror bytes on stdin')
    cli.add_argument('--check', action='store_true', help='compare only selected entries to receipt')
    args = cli.parse_args()
    engine = host(args.sim)
    samples = {'control056': bundle(engine, CONTROL, 'AB-Control')}
    if args.releases:
        samples['core060'] = bundle(engine, args.releases / 'AOE2_BOT-Core-060.zip', 'AB-Core')
        samples['net075'] = bundle(engine, args.releases / 'AOE2_BOT-Net-075.zip', 'AB-NetK', True)
    if args.game:
        samples['official'] = stock(engine, args.game)
    if args.library:
        from tools import teacher_library
        for key, raw in teacher_library.read().items():
            samples[key] = probe(engine, raw, [raw], [])
    if args.immortal_stdin:
        profiles = json.loads(MANIFEST.with_name('profiles.json').read_text(encoding='utf8'))
        data = sys.stdin.buffer.read(8 * 1024 * 1024 + 1)
        verify_file(data, profiles['entries']['Immortal v0.10f']['sha256'], 'mirror')
        samples['mirror010f'] = probe(engine, data, [data], [])
    report = dict(schema=1, simulator=engine[3], samples=samples)
    if args.check:
        ref = json.loads(RECEIPT.read_text(encoding='utf8'))
        for field in ('schema', 'simulator'):
            if ref[field] != report[field]:
                cli.error(f'different {field}')
        for name, item in samples.items():
            if ref['samples'][name] != item:
                cli.error(f'different entry: {name}')
        print('Verified:', ', '.join(samples))
    else:
        print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
