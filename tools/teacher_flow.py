"""Bounded, read-only DUC provenance checks. No script execution, expansion or downloads."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha1, sha256
import json
import sys
from zipfile import ZipFile

from tools.audit_ai import TOKENS
from tools.per_profile import ACTION, OBJECT, PROFILES, WITNESS
from tools.teacher_audit import MANIFEST

ARCHIVE = PROFILES.with_name('flow.json')
CONTROL = 'AB-Control 0.5.6'
MIRROR = 'Immortal v0.10f'
MAX_EDGES = 6
WINDOWS = (0, 2, MAX_EDGES, 12)
PROBES = {
    'local/ram': ('state', 'save', 'point_order', 'object_order'),
    'local/cavalry_class': ('save', 'point_order', 'object_order'),
    'remote/castle': ('total_guard', 'target_list', 'target_selected'),
    'remote/town_center': ('total_guard', 'target_list', 'target_selected'),
    'group/save': ('reload_local', 'reload_remote', 'object_order'),
    'group/load_local': ('point_order', 'object_order'),
    'filter/local/base-type/exclude/ram': ('save',),
    'filter/remote/base-type/keep/spear': ('target_list', 'target_selected'),
}
LOCAL, REMOTE = 'local', 'remote'
SIDES = {'search-local': LOCAL, '1': LOCAL, 'search-remote': REMOTE, '2': REMOTE}
FIND = {'up-find-local': LOCAL, 'up-find-remote': REMOTE}
JUMPS = {'up-jump-direct', 'up-jump-dynamic', 'up-jump-rule'}
TARGET = {'up-target-point', 'up-target-objects'}
# Exact, direct object and line names only. Never infer "knight" from "cavalry-class".
TAGS = {
    **OBJECT,
    **{name: label for label, names in {
        'ram': '-291',
        'knight': 'knight-line -287 knight 38 cavalier 283 paladin 569 savar 1813',
        'spear': 'spearman-line -295 spearman 93 pikeman 358 halberdier 359',
        'galley': 'galley-line -292 galley 539 war-galley 21 galleon 442',
        'fire_ship': 'fire-ship-line -293 fire-ship 529 fast-fire-ship 532',
        'demolition': 'demolition-ship-line -294 demolition-ship 527 heavy-demolition-ship 528',
        'cannon_galleon': 'cannon-galleon-line -284 cannon-galleon 420 elite-cannon-galleon 691',
        'cavalry_class': 'cavalry-class 912',
        'warship_class': 'warship-class 922',
        'villager_class': 'villager-class 904',
        'transport': 'transport-ship 545',
    }.items() for name in names.split()},
}
FIELDS = {s: label for label, n in {
    'type': 1, 'base-type': 81, 'upgrade-type': 82, 'class': 2, 'range': 12,
    'min-range': 62, 'hitpoints': 10, 'distance': 44, 'precise-distance': 45,
}.items() for s in (str(n), 'object-data-' + label)}
COMPARE = {p + c for c in ('==', '!=', '<', '>', '<=', '>=') for p in ('', 'c:', 'g:', 's:')}

# These instructions do not insert a new source into the DUC lists or groups.
# Filtering, sorting and deduplication may leave NO objects. No positive hit is asserted.
NEUTRAL = frozenset((
    'up-clean-search up-filter-distance up-filter-status up-reset-filters '
    'up-filter-exclude up-filter-include up-filter-range up-filter-garrison '
    'up-modify-goal up-modify-sn set-goal set-strategic-number up-get-group-size '
    'up-get-point-distance up-get-path-distance up-get-point up-copy-point '
    'up-bound-point up-set-target-point up-get-point-terrain '
    'up-get-rule-id up-get-indirect-goal up-set-indirect-goal up-get-fact do-nothing '
    'enable-timer disable-timer'
).split())
GUARDS = frozenset((
    'true goal strategic-number up-compare-goal up-compare-sn up-compare-flag timer-triggered '
    'up-modify-goal up-get-object-data up-get-object-target-data up-get-group-size'
).split())


def parse(text):
    """Parse complete forms and isolate rule boundaries. Never follow load/include."""
    stack, rules, constants = [], [], {}
    stable = True
    offset = 0
    for match in TOKENS.finditer(text):
        if text[offset:match.start()].strip():
            raise ValueError('unterminated PER string or invalid token')
        offset = match.end()
        token = match.group().lower()
        if token.startswith(';'):
            continue
        if token == '(':
            if len(stack) >= 64:
                raise ValueError('PER nesting limit exceeded')
            stack.append([])
        elif token == ')':
            if not stack or not stack[-1] or not isinstance(stack[-1][0], str):
                raise ValueError('malformed PER form')
            row = tuple(stack.pop())
            if stack:
                stack[-1].append(row)
            elif row[0] == 'defconst' and len(row) == 3 and all(isinstance(x, str) for x in row):
                constants[row[1]] = row[2] if row[1] not in constants else ''
            elif row[0] == 'defrule':
                if row.count('=>') != 1:
                    raise ValueError('missing or duplicate rule separator')
                sep = row.index('=>')
                test, commands = row[1:sep], row[sep + 1:]
                if not test or not commands or any(not isinstance(x, tuple) for x in test + commands):
                    raise ValueError('malformed rule sides')
                rules.append((test, commands))
            else:
                stable = False
        elif stack:
            if token.startswith('#'):
                stable = False
            stack[-1].append(token)
        else:
            stable = False
    if stack or text[offset:].strip():
        raise ValueError('unbalanced PER input')

    def resolve(name):
        if not stable and name in constants:
            return ''
        seen = set()
        while name in constants:
            if name in seen:
                return ''
            seen.add(name)
            name = constants[name]
        return name

    return rules, resolve, stable


def simple(form):
    return all(isinstance(x, str) for x in form)


def guard_safe(form):
    if form[0] in {'or', 'and', 'not'}:
        required = 2 if form[0] == 'not' else 3
        return len(form) == required and all(isinstance(x, tuple) and guard_safe(x) for x in form[1:])
    return simple(form) and form[0] in GUARDS


def literal(value, maximum):
    if value.isascii() and value.isdecimal() and len(value) <= 9:
        n = int(value)
        if n <= maximum:
            return n
    return None


def group_id(row, resolve):
    size = {'up-create-group': 5, 'up-set-group': 4}[row[0]]
    if simple(row) and len(row) == size and row[-2] == 'c:':
        return literal(resolve(row[-1]), 19)
    return None


def direct_destination(row, resolve, rules):
    if row[0] == 'up-jump-direct' and simple(row) and len(row) == 3 and row[1] == 'c:':
        return literal(resolve(row[2]), len(rules) - 1)
    return None


def typed_filter(field, op, operand):
    """up-remove-objects removes matches. Inequality retains only matches."""
    if field not in ('type', 'class', 'base-type', 'upgrade-type'):
        return None
    tag = TAGS.get(operand)
    if not tag or tag.endswith('_class') != (field == 'class'):
        return None
    # Decline line and alias selectors here. The comparison operand is a scalar.
    if operand.startswith('-') or operand.endswith('-line') or tag.endswith('_alias'):
        return None
    kind = {'==': 'exclude', 'c:==': 'exclude', '!=': 'keep', 'c:!=': 'keep'}.get(op)
    return (kind, tag) if kind else None


@dataclass(frozen=True)
class Trace:
    # origins are anonymised by aggregation at output. The offset is internal only.
    origins: frozenset = frozenset()
    # None denotes prior contents or an additional, unidentified candidate.
    selectors: frozenset | None = None

    def add(self, origin, tag=None):
        kinds = None if not tag or self.selectors is None else self.selectors | {tag}
        # Earlier exclusions no longer constrain a list after a new insertion.
        carried = frozenset(x for x in self.origins if not x[0].startswith('filter/'))
        return Trace(carried | origin, kinds)

    def attach(self, origin):
        return Trace(self.origins | origin, self.selectors)

    def save(self, origin):
        # The latest write is the only possible writer of this slot, even on a copy.
        carried = frozenset(x for x in self.origins if x[0] != 'group/save')
        return Trace(carried | origin, self.selectors)

    def filtered(self, origin, kind, tag):
        # Do not cite an excluded selector as positive evidence of membership.
        held = self.origins
        if kind == 'exclude':
            held = frozenset(x for x in held if x[0].split('/')[-1] != tag)
        else:
            # Narrow conservatively. No inferred subclass relationships.
            held = frozenset(x for x in held if x[0].startswith('group/') or
                             '/exclude/' in x[0] or x[0].split('/')[-1] == tag)
        return Trace(held | origin, self.selectors)


EMPTY = Trace(selectors=frozenset())
UNKNOWN = Trace()


class Analysis:
    def __init__(self, text):
        self.rules, self.resolve, self.stable = parse(text)
        self.counts = Counter(rules=len(self.rules))
        self.slots = defaultdict(set)
        self.sites = defaultdict(set)
        self.hits = defaultdict(dict)
        self.actions = defaultdict(Counter)

    def index(self):
        for i, (guard, body) in enumerate(self.rules):
            for form in guard:
                self.counts['condition_searches'] += sum(1 for _ in condition_searches(form))
            for j, row in enumerate(body):
                op = row[0]
                if op in FIND or op in TARGET or op in JUMPS or op in {
                    'up-create-group', 'up-set-group', 'up-reset-search', 'up-get-search-state'
                }:
                    self.counts[op] += 1
                if op == 'up-jump-direct':
                    if direct_destination(row, self.resolve, self.rules) is not None:
                        self.counts['in_range_direct'] += 1
                    if j != len(body) - 1:
                        self.counts['nonterminal_direct'] += 1
                if op == 'up-target-objects' and simple(row) and len(row) == 5:
                    which = {'0': 'remote_list', '1': 'selected'}.get(self.resolve(row[1]), 'unknown')
                    self.counts['option_' + which] += 1
                if op in {'up-create-group', 'up-set-group'}:
                    slot = group_id(row, self.resolve)
                    if slot is not None:
                        self.slots[op].add(slot)
                        self.counts['constant_' + op] += 1

    def trace(self, start):
        """One syntactic path, assuming each visited rule fires. No false-branch speculation."""
        resolve = self.resolve
        lists = {LOCAL: UNKNOWN, REMOTE: UNKNOWN}
        selected, groups, visited = UNKNOWN, {}, set()
        idx, jumped, conditional, pending = start, False, False, None

        def anchor(name, pos):
            if idx != start:
                return frozenset()
            self.sites[name].add((idx, pos))
            return frozenset({(name, idx, pos)})

        def record(trace, event, action=None):
            mode = ('same_rule' if idx == start else 'guarded' if conditional else
                    'direct_jump' if jumped else 'fallthrough')
            for name, origin, pos in trace.origins:
                identity = origin, pos
                key = name, event
                if identity in self.hits[key]:
                    continue
                single = name.startswith(('local/', 'remote/')) and trace.selectors == {name.split('/')[-1]}
                self.hits[key][identity] = (mode, single, jumped, distance)
                if action is not None and distance <= MAX_EDGES:
                    self.actions[key][action] += 1

        for distance in range(max(WINDOWS) + 1):
            if idx in visited or idx >= len(self.rules):
                break
            visited.add(idx)
            guard, commands = self.rules[idx]
            if distance:
                if not self.stable or not all(guard_safe(x) for x in guard):
                    break
                conditional |= guard != (('true',),)
                if pending is not None:
                    first, base = guard[0], pending
                    if ((len(first) == 3 and first[0] == 'goal')
                            or (len(first) == 4 and first[0] == 'up-compare-goal' and first[2] in COMPARE)):
                        goal = literal(resolve(first[1]), 15999)
                        if goal in (base, base + 2):
                            record(lists[LOCAL if goal == base else REMOTE], 'total_guard')
            next_rule = idx + 1
            for pos, row in enumerate(commands):
                op, *args = row
                if not simple(row):
                    return
                if op in JUMPS:
                    jump = direct_destination(row, resolve, self.rules)
                    if jump is None or pos != len(commands) - 1:
                        return
                    next_rule, jumped = jump, True
                    break
                pending = None
                if op == 'up-reset-search' and len(args) == 4:
                    for side, flag in ((LOCAL, args[1]), (REMOTE, args[3])):
                        value = resolve(flag)
                        if value != '0':
                            lists[side] = EMPTY if value == '1' else UNKNOWN
                elif op in FIND and len(args) == 4:
                    side = FIND[op]
                    tag = TAGS.get(resolve(args[1])) if args[0] == 'c:' else None
                    seed = anchor(side + '/' + tag, pos) if tag else frozenset()
                    lists[side] = lists[side].add(seed, tag)
                elif op == 'up-add-object-by-id' and len(args) == 3:
                    side = SIDES.get(resolve(args[0]))
                    if side is None:
                        return
                    lists[side] = lists[side].add(frozenset())
                elif op == 'up-remove-objects' and len(args) == 4:
                    side = SIDES.get(resolve(args[0]))
                    if side is None:
                        return
                    field = FIELDS.get(resolve(args[1]))
                    criterion = typed_filter(field, args[2], resolve(args[3]))
                    if criterion:
                        kind, tag = criterion
                        seed = anchor('/'.join(('filter', side, field, kind, tag)), pos)
                        lists[side] = lists[side].filtered(seed, kind, tag)
                    if field in ('distance', 'precise-distance', 'range', 'min-range'):
                        record(lists[side], 'filter_' + field)
                elif op == 'up-create-group':
                    slot = group_id(row, resolve)
                    if slot is None:
                        groups.clear()
                    else:
                        record(lists[LOCAL], 'save')
                        groups[slot] = lists[LOCAL].save(anchor('group/save', pos))
                elif op == 'up-set-group' and len(args) == 3:
                    side = SIDES.get(resolve(args[0]))
                    if side is None:
                        return
                    slot = group_id(row, resolve)
                    value = groups.get(slot, UNKNOWN)
                    record(value, 'reload_' + side)
                    seed = anchor('group/load_' + side, pos) if slot is not None else frozenset()
                    lists[side] = value.attach(seed)
                elif op == 'up-get-search-state' and len(args) == 1:
                    base = literal(resolve(args[0]), 15996)
                    pending = base if base is not None and base >= 41 else None
                    for trace in lists.values():
                        record(trace, 'state')
                elif op == 'up-set-target-object' and len(args) == 3:
                    side = SIDES.get(resolve(args[0]))
                    valid = args[1] in ('g:', 's:') or (
                        args[1] == 'c:' and literal(resolve(args[2]), 239) is not None)
                    selected = lists.get(side, UNKNOWN) if valid else UNKNOWN
                    record(selected, 'select')
                elif op == 'up-set-target-by-id':
                    selected = UNKNOWN
                elif op in {'up-get-object-data', 'up-get-object-target-data'}:
                    record(selected, 'object_read')
                    if op == 'up-get-object-data' and len(args) == 2:
                        field = FIELDS.get(resolve(args[0]))
                        if field in ('distance', 'precise-distance', 'range', 'min-range', 'hitpoints'):
                            record(selected, 'read_' + field)
                elif op in TARGET and len(args) == 4:
                    act = resolve(args[1])
                    label = next((v for k, v in ACTION.items() if act in (str(k), 'action-' + v)), 'other')
                    if op == 'up-target-point':
                        record(lists[LOCAL], 'point_order', label)
                    else:
                        option = resolve(args[0])
                        if option in ('0', '1'):
                            record(lists[LOCAL], 'object_order', label)
                        if option == '0':
                            record(lists[REMOTE], 'target_list', label)
                        if option == '1':
                            record(selected, 'target_selected', label)
                elif op not in NEUTRAL:
                    # A seed after a barrier starts with no inherited state.
                    lists = {LOCAL: UNKNOWN, REMOTE: UNKNOWN}
                    groups.clear()
                    selected = UNKNOWN
            idx = next_rule

    def report(self):
        self.index()
        for idx, (_, body) in enumerate(self.rules):
            if any(row[0] in FIND or row[0] in {'up-create-group', 'up-set-group', 'up-remove-objects'}
                   for row in body):
                self.trace(idx)
        saved, loaded = self.slots['up-create-group'], self.slots['up-set-group']
        result = {name: {'sites': len(sites)} for name, sites in self.sites.items()}
        for key, hits in self.hits.items():
            name, event = key
            values = [v for v in hits.values() if v[3] <= MAX_EDGES]
            if not values:
                continue
            counts = Counter(v[0] for v in values)
            counts['seen'] = len(values)
            counts['single_selector'] = sum(v[1] for v in values)
            counts['via_jump'] = sum(v[2] for v in values)
            if key in self.actions:
                counts['actions'] = dict(self.actions[key])
            result[name][event] = dict(counts)
        sensitivity = {
            name + '/' + event: [sum(v[3] <= limit for v in self.hits[name, event].values())
                                 for limit in WINDOWS]
            for name, events in PROBES.items() if name in result for event in events
        }
        return dict(stable_layout=self.stable, counts=dict(self.counts), sources=result,
                    sensitivity=sensitivity, windows=list(WINDOWS),
                    slots=dict(created=len(saved), loaded=len(loaded), shared=len(saved & loaded)))


def condition_searches(form):
    if form[0] in FIND:
        yield 1
    for part in form[1:]:
        if isinstance(part, tuple):
            yield from condition_searches(part)


def analyze(data):
    result = Analysis(data.decode('utf-8-sig', errors='replace')).report()
    return dict(result, bytes=len(data), sha256=sha256(data).hexdigest())


def control():
    with ZipFile(WITNESS) as package:
        return analyze(package.read('resources/_common/ai/AB-Control.per'))


def manifest():
    pins = json.loads(PROFILES.read_text(encoding='utf-8'))
    mirror = json.loads(MANIFEST.read_text(encoding='utf-8'))['unverified_mirror_metadata_only']
    if mirror['author_permission_confirmed'] or not mirror['tree'].endswith('/' + pins['mirror_commit']):
        raise ValueError('source metadata changed, review required')
    return pins, mirror['git_blobs'][MIRROR]


def study(data):
    """Pin bytes before parsing. Do not attempt to obtain or unpack any third-party content."""
    pins, blob = manifest()
    expected = pins['entries'][MIRROR]
    if (len(data) != expected['bytes'] or sha256(data).hexdigest() != expected['sha256']
            or sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != blob):
        raise ValueError('unrecognised mirror input')
    return dict(schema=1, source_verified_by_author=False, evidence='static_only',
                max_edges=MAX_EDGES, mirror_blob=blob, mirror_commit=pins['mirror_commit'],
                entries={CONTROL: control(), MIRROR: analyze(data)})


def check(archive):
    """Offline consistency check. This cannot authenticate or recompute the absent mirror."""
    pins, blob = manifest()
    if (archive['max_edges'] != MAX_EDGES or archive['schema'] != 1
            or archive['source_verified_by_author'] is not False or archive['evidence'] != 'static_only'
            or archive['mirror_blob'] != blob or archive['mirror_commit'] != pins['mirror_commit']
            or archive['entries'].keys() != {CONTROL, MIRROR} or archive['entries'][CONTROL] != control()):
        raise ValueError('study metadata or control changed')
    for name, entry in archive['entries'].items():
        pin = pins['entries'][name]
        if entry['bytes'] != pin['bytes'] or entry['sha256'] != pin['sha256']:
            raise ValueError('entry does not match pinned profile')
        counts = entry['counts']
        expected_keys = {key + '/' + event for key, events in PROBES.items()
                         if key in entry['sources'] for event in events}
        if entry['windows'] != list(WINDOWS) or expected_keys != entry['sensitivity'].keys():
            raise ValueError('sensitivity definition mismatch')
        for metric, series in entry['sensitivity'].items():
            key, event = metric.rsplit('/', 1)
            group = entry['sources'][key]
            primary = group.get(event, {})
            if (len(series) != len(WINDOWS) or series != sorted(series)
                    or not 0 <= series[0] <= series[-1] <= group['sites']
                    or series[0] != primary.get('same_rule', 0)
                    or series[WINDOWS.index(MAX_EDGES)] != primary.get('seen', 0)):
                raise ValueError('inconsistent sensitivity series')
        for key in (*FIND, *TARGET, *JUMPS, 'up-create-group', 'up-set-group', 'defrule'):
            if counts.get('rules' if key == 'defrule' else key, 0) != pin['counts'][key]:
                raise ValueError('profile count mismatch')
        for group in entry['sources'].values():
            for event, values in group.items():
                if event == 'sites':
                    continue
                total = values['seen']
                if (not 0 < total <= group['sites'] or not 0 <= values['via_jump'] <= total
                        or not 0 <= values['single_selector'] <= total
                        or sum(values.get(k, 0) for k in
                               ('same_rule', 'direct_jump', 'fallthrough', 'guarded')) != total
                        or ('actions' in values and sum(values['actions'].values()) != total)):
                    raise ValueError('inconsistent first-use counts')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true', help='check aggregate archive and rerun our control')
    cli.add_argument('--mirror-stdin', action='store_true',
                     help='supply already authorised, pinned bytes on binary stdin for an in-memory rescan')
    args = cli.parse_args()
    try:
        if args.mirror_stdin:
            pins, _ = manifest()
            result = study(sys.stdin.buffer.read(pins['entries'][MIRROR]['bytes'] + 1))
            check(result)
        if args.check:
            record = json.loads(ARCHIVE.read_text(encoding='utf-8'))
            check(record)
            if args.mirror_stdin and record != result:
                raise ValueError('rescan differs from archived counts')
            result = dict(consistent=True, recomputed_control=True, recomputed_mirror=args.mirror_stdin)
        elif not args.mirror_stdin:
            result = control()
    except ValueError as error:
        cli.error(str(error))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
