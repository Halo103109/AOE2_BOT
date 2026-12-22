"""Count static PER syntax. Never execute scripts or expand community dependencies."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from tools.audit_ai import TOKENS, forms
from tools.teacher_audit import local, official, verify_file

# Fixed set. Never expose arbitrary procedure names, operands, comments, chats or source.
COUNT = (
    'defrule defconst load load-random include xs-script-call up-jump-direct up-jump-rule '
    'up-jump-dynamic up-modify-goal up-modify-sn up-find-local up-find-remote up-filter-distance '
    'up-filter-status up-remove-objects up-set-target-object up-get-object-data '
    'up-get-object-target-data up-get-point-distance up-get-path-distance up-create-group '
    'up-set-group up-get-group-size up-set-placement-data '
    'up-target-objects up-target-point attack-now up-train up-build up-research train build research'
).split()
WITNESS = Path(__file__).resolve().parents[1] / 'candidates/AOE2_BOT-Commanders-056.zip'
PROFILES = WITNESS.parents[1] / 'experiments/teachers/profiles.json'

# These IDs are meaningful only within the corresponding operand type. Unresolved
# aliases, broader classes, negative line IDs and dynamic goal references stay separate.
OBJECT = {
    alias: key for key, names in {
        'lumber_camp': 'lumber-camp 562',
        'mining_camp': 'mining-camp 584',
        'wood_alias': 'wood-building',
        'gold_alias': 'gold-building',
        'workshop': 'siege-workshop 49',
        'ram': 'battering-ram battering-ram-line feudal-battering-ram capped-ram siege-ram 35 1258 422 548',
        'mangonel': 'mangonel mangonel-line onager siege-onager 280 550 588',
        'scorpion': 'scorpion scorpion-line heavy-scorpion 279 542',
        'trebuchet': 'trebuchet trebuchet-packed packed-trebuchet 331',
        'siege_class': 'siege-weapon-class 913',
        'dock': 'dock 45',
        'castle': 'castle 82',
        'town_center': 'town-center 109 621',
        'market': 'market 84',
    }.items() for alias in names.split()
}
SN = {
    '16': 'minimum-attack-group-size', '26': 'maximum-attack-group-size',
    '36': 'number-attack-groups', '58': 'number-boat-attack-groups',
    '227': 'percent-attack-soldiers', '228': 'percent-attack-boats',
    '260': 'lumber-camp-max-distance', '261': 'mining-camp-max-distance',
}
ACTION = dict(enumerate((
    'default move patrol guard follow stop ground garrison delete unload train gather '
    'lock work ungarrison drop-relic pack unpack none attack-move transform'
).split()))
STANCE = {-1: 'unchanged', 0: 'aggressive', 1: 'defensive', 2: 'stand-ground', 3: 'no-attack'}
FORMATION = {-1: 'unchanged', 2: 'line', 4: 'box', 7: 'stagger', 8: 'flank'}


def leaves(body):
    """Yield only innermost expressions. No interpretation of rules, reachability or branches."""
    row = None
    for match in TOKENS.finditer(body):
        token = match.group()
        if token == '(':
            row = []
        elif token == ')':
            if row:
                yield row
            row = None
        elif row is not None and not token.startswith(';'):
            row.append(token.lower())


def operands(body):
    """Summarise typed operand positions, ignoring ambiguous or recursive aliases."""
    defs = defaultdict(set)
    for row in leaves(body):
        if row[0] == 'defconst' and len(row) == 3:
            defs[row[1]].add(row[2])

    def resolve(token):
        seen = set()
        while token not in ('wood-building', 'gold-building') and token in defs:
            if token in seen or len(defs[token]) != 1:
                return ''
            seen.add(token)
            token = next(iter(defs[token]))
        return token

    stats = defaultdict(Counter)
    for op, *args in leaves(body):
        if op in ('up-target-objects', 'up-target-point') and len(args) == 4:
            for prefix, table, value in zip(('action', 'formation', 'stance'),
                                            (ACTION, FORMATION, STANCE), args[1:]):
                token = resolve(value)
                label = next((name for key, name in table.items()
                              if token in (str(key), prefix + '-' + name)), 'other')
                stats[op + '/' + prefix][label] += 1
                # action-train repurposes the last two operands as type and unit ID.
                if op == 'up-target-point' and prefix == 'action' and label == 'train':
                    break
        elif op in ('set-strategic-number', 'up-modify-sn') and args:
            value = resolve(args[0])
            label = SN.get(value, value.removeprefix('sn-') if value.startswith('sn-') else '')
            if label in SN.values():
                stats['sn_writes'][label] += 1
        elif op in ('build', 'train', 'building-type-count-total', 'building-type-count',
                    'unit-type-count-total', 'unit-type-count') and args:
            stats[op][OBJECT.get(resolve(args[0]), 'other')] += 1
        elif op in ('up-find-local', 'up-find-remote', 'up-build', 'up-train'):
            pos = {'up-build': 2, 'up-train': 1}.get(op, 0)
            label = 'other'
            if len(args) > pos + 1:
                if args[pos] == 'c:':
                    label = OBJECT.get(resolve(args[pos + 1]), 'other')
                elif args[pos] in ('g:', 's:'):
                    label = 'dynamic'
            stats[op][label] += 1
    return {key: dict(values) for key, values in stats.items()}


def profile(data):
    # The shared lexical reader also serves static audits without the NumPy VM.
    from tools.per_vm import ACTIONS, FACTS

    body = data.decode('utf-8-sig', errors='replace')
    counts, jumps = Counter(), Counter()
    for op, arg in forms(body):
        counts[op] += 1
        if op == 'up-jump-direct':
            jumps[{'c:': 'constant', 'g:': 'goal'}.get(arg.lower(), 'other')] += 1
    vocab = set(ACTIONS) | set(FACTS) | {'defrule'}
    return {
        'bytes': len(data), 'sha256': sha256(data).hexdigest(), 'lines': len(body.splitlines()),
        'distinct_forms': len(counts), 'names_in_vm': len(vocab & counts.keys()),
        'vm_vocabulary_sha256': sha256('\n'.join(sorted(vocab)).encode()).hexdigest(),
        'direct_sources': dict(jumps), 'counts': {key: counts[key] for key in COUNT},
        'operands': operands(body),
    }


def control():
    with ZipFile(WITNESS) as z:
        return profile(z.read('resources/_common/ai/AB-Control.per'))


def game_profile(game):
    inventory = official(game)
    parts = []
    for name, digest in inventory['files'].items():
        if name.lower().endswith(('.per', '.per2')):
            part = local(game / 'resources/_common', name).read_bytes()
            verify_file(part, digest, name)
            parts.append(part)
    result = profile(b'\n'.join(parts))
    return dict(result, per_files=len(parts), tree_sha256=inventory['tree_sha256'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('file', type=Path, nargs='?', help='a local UTF-8 PER file. Default: our 0.5.6 control')
    group.add_argument('--game', type=Path, help='aggregate the installed official PER tree across conditions')
    args = cli.parse_args()
    if args.game:
        entry = game_profile(args.game)
    else:
        entry = profile(args.file.read_bytes()) if args.file else control()
    pinned = json.loads(PROFILES.read_text(encoding='utf8'))
    # A byte match does not identify who authored, authorised, executed or uploaded it.
    matches = [key for key, item in pinned['entries'].items()
               if item['sha256'] == entry['sha256'] and item.get('tree_sha256') == entry.get('tree_sha256')]
    print(json.dumps(dict(matches=matches, current=entry), indent=2))


if __name__ == '__main__':
    main()
