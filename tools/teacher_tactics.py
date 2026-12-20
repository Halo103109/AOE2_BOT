"""Static DUC contract checks on pinned in-memory inputs. Never execute or expand PER."""
import argparse
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from tools.teacher_audit import MANIFEST, local, summary, verify_file
from tools.teacher_flow import CONTROL, JUMPS, MIRROR, SIDES, direct_destination, literal, parse, simple
from tools.per_profile import PROFILES, WITNESS

RECORD = PROFILES.with_name('tactics.json')
OFFICIAL = 'Official all branches'
FIND = {'up-find-local': 'local', 'up-find-status-local': 'local',
        'up-find-remote': 'remote', 'up-find-status-remote': 'remote'}
LABELS = {token: kind for kind, names in {
    'worker': 'villager-class 904',
    'castle': 'castle 82',
    'town_center': 'town-center 109 621',
    'knight': 'knight-line -287',
    'mounted': 'scout-cavalry-line -286 camel-line -288 steppe-lancer-line battle-elephant-line',
}.items() for token in names.split()}
FIELDS = {token: name for name, tokens in {
    'index': '-1 object-data-index', 'distance': '44 object-data-distance',
    'hp': '10 object-data-hitpoints',
    'activity': '5 object-data-action', 'language': '72 object-data-language-id',
}.items() for token in tokens.split()}
KEYS = (
    'rules', 'object_commands', 'villager_cooccurrence', 'mixed_villager_default',
    'single_villager_default', 'builder_defensive', 'nearest_stand_ground',
    'pending_castle', 'pending_town_center', 'pending_precise_point',
    'pending_low_hp_first', 'pending_multiple_allowed',
)


def positive(compare, value):
    return (compare.removeprefix('c:'), value) in {('>', '0'), ('!=', '0'), ('>=', '1')}


def point_key(token):
    # Imported symbolic goals may be compared for identical spelling only.
    n = literal(token, 15998)
    return (n is not None and n >= 41) or bool(re.fullmatch('[a-z_][a-z0-9_-]*', token))


def capped(operator, operand):
    """Maximum list length after removing matching zero-based indexes."""
    n = literal(operand, 239)
    if n is not None and operator in ('>', 'c:>', '>=', 'c:>='):
        return n + int(operator.endswith('>'))
    return None


def early_mounted_guard(facts, val):
    """Only positive top-level requirements. Do not interpret arbitrary boolean trees."""
    flags = set()
    for row in facts:
        if row[0] == 'or' and len(row) == 3:
            groups = set()
            for child in row[1:]:
                if (isinstance(child, tuple) and simple(child) and len(child) == 4
                        and child[0] == 'unit-type-count' and positive(child[2], val(child[3]))):
                    groups.add(val(child[1]))
            if (groups & {'scout-cavalry-class', '947'}) and (groups & {'cavalry-class', '912'}):
                flags.add('mounted')
        elif simple(row):
            if row[0] == 'game-time' and len(row) == 3 and row[1] in ('<', 'c:<'):
                if literal(val(row[2]), 900):
                    flags.add('opening')
            if row[0] == 'building-type-count' and len(row) == 4 and positive(row[2], val(row[3])):
                flags.add('building')
            if row[0] == 'timer-triggered' and len(row) == 2:
                flags.add('timer')
    return flags == {'mounted', 'opening', 'building', 'timer'} and len(facts) == 4


def requires_both(conditions, base, val):
    """Only total counts at offsets 0 and 2. Offsets 1 and 3 mean last query."""
    if base is None or base < 41 or len(conditions) != 2:
        return False
    gates = {literal(val(r[1]), 15999) for r in conditions
             if simple(r) and len(r) == 4 and r[0] == 'up-compare-goal' and positive(r[2], val(r[3]))}
    return gates == {base, base + 2}


@dataclass
class Candidates:
    kinds: set = field(default_factory=set)
    source: str = ''
    # The operator, target point and cap must precede the operation they justify.
    centred_on: str = ''
    bounded: bool = False
    pending_self: bool = False
    rank: str = ''
    permits_multiple: bool = False
    rank_before_cap: bool = False
    cap: int | None = None
    skipped_first: bool = False
    building_before_cap: bool = False
    excludes_attacking: bool = False
    task_exclusion: bool = False

    def filter(self, attr, op, value):
        if attr == 'index':
            n = capped(op, value)
            if n is not None and self.cap is None:
                self.cap, self.rank_before_cap = n, self.rank == 'distance'
                return n > 0
            if op in ('==', 'c:==') and value == '0' and self.cap is None:
                self.skipped_first = True
                return True
        elif attr == 'activity':
            if op in ('!=', 'c:!=') and value in ('602', 'actionid-build') and self.cap is None:
                self.building_before_cap = True
                return True
            if op in ('==', 'c:==') and value in ('600', 'actionid-attack'):
                self.excludes_attacking = True
                return True
        elif attr == 'language' and op in ('==', 'c:==') and literal(value, 2_147_483_647):
            self.task_exclusion = True
            return True
        return False

    def add(self, kind, point, radius, pending_self, quantity):
        if self.source or self.cap is not None or self.rank or self.skipped_first:
            return False
        if self.building_before_cap or self.excludes_attacking or self.task_exclusion:
            return False
        if not self.kinds:
            self.centred_on, self.bounded, self.pending_self = point, radius, pending_self
        else:
            self.bounded &= radius and self.centred_on == point
            self.pending_self &= pending_self
        self.permits_multiple |= bool(self.kinds) or quantity > 1
        self.kinds.add(kind)
        return True


class Frame:
    """Single-rule list provenance with an optional, tightly gated consumer rule."""
    def __init__(self, val):
        self.val = val
        self.self_focus = False
        self.known = False
        self.lists = {}
        self.state_base = None

    def reset(self):
        self.lists = {'local': Candidates(), 'remote': Candidates()}
        self.known = True
        self.radius = self.pending = False
        self.anchor = self.selected = self.selected_rank = ''
        self.selected_sides = set()
        self.points = {}

    def step(self, row):
        if not simple(row):
            return False
        op, *a = row
        v = self.val
        if op == 'up-full-reset-search' and not a:
            self.reset()
            return True
        if op == 'up-modify-sn' and len(a) == 3 and v(a[0]) in ('251', 'sn-focus-player-number'):
            self.self_focus = a[1] == 'c:=' and v(a[2]) == 'my-player-number'
            return True
        if not self.known:
            return False
        if op == 'up-reset-filters' and not a:
            self.radius = self.pending = False
            self.anchor = ''
        elif op == 'up-filter-status' and len(a) == 4:
            self.pending = a[0] == 'c:' and v(a[1]) in ('status-pending', '0')
        elif op == 'up-filter-distance' and len(a) == 4:
            self.radius = (a[0] == a[2] == 'c:' and v(a[1]) in ('-1', '0')
                           and bool(literal(v(a[3]), 32767)))
        elif op in FIND and len(a) == 4:
            if a[0] != 'c:' or a[2] != 'c:' or not literal(v(a[3]), 32767):
                return False
            pending = op == 'up-find-status-remote' and self.pending and self.self_focus
            return self.lists[FIND[op]].add(LABELS.get(v(a[1]), 'other'), self.anchor, self.radius, pending,
                                            literal(v(a[3]), 32767))
        elif op == 'up-set-group' and len(a) == 3:
            if SIDES.get(v(a[0])) != 'local' or a[1] != 'c:':
                return False
            # An unresolved imported slot must never qualify as a proven local group.
            group = 'group' if literal(v(a[2]), 19) is not None else 'unresolved'
            self.lists['local'] = Candidates(source=group)
            self.selected = ''
        elif op == 'up-set-target-object' and len(a) == 3:
            side = SIDES.get(v(a[0]))
            if not side or side in self.selected_sides or a[1] != 'c:' or v(a[2]) != '0':
                return False
            if not (self.lists[side].kinds or self.lists[side].source):
                return False
            self.selected = side
            self.selected_sides.add(side)
            self.selected_rank = self.lists[side].rank
        elif op == 'up-get-point' and len(a) == 2:
            if v(a[0]) not in ('12', 'position-object') or not self.selected or not point_key(v(a[1])):
                return False
            origin = 'local_nearest' if self.selected == 'local' and self.selected_rank == 'distance' else self.selected
            self.points = {v(a[1]): origin}
        elif op in ('up-set-target-point', 'up-set-precise-target-point') and len(a) == 1:
            if not point_key(v(a[0])):
                return False
            self.anchor = self.points.get(v(a[0]), 'external')
            if op == 'up-set-precise-target-point':
                self.anchor += '_precise'
        elif op == 'up-get-object-data' and len(a) == 2:
            self.points.clear()
        elif op == 'up-clean-search' and len(a) == 3:
            side = SIDES.get(v(a[0]))
            method = FIELDS.get(v(a[1]))
            if not side or method not in ('distance', 'hp') or v(a[2]) not in ('1', 'search-order-asc'):
                return False
            self.lists[side].rank = method if method == 'hp' or self.anchor else ''
        elif op == 'up-remove-objects' and len(a) == 4:
            side = SIDES.get(v(a[0]))
            if not side:
                return False
            kind = FIELDS.get(v(a[1]))
            if self.selected == side and not (kind == 'index' and capped(a[2], v(a[3]))):
                self.selected = ''
            return self.lists[side].filter(kind, a[2], v(a[3]))
        elif op == 'up-get-search-state' and len(a) == 1:
            self.state_base = literal(v(a[0]), 15996)
        else:
            return False
        return True

    def classify(self, command, guard, counts, *, dual=False):
        if not self.known or not simple(command) or len(command) != 5 or command[0] != 'up-target-objects':
            return
        v = self.val
        option, action, _, stance = (v(x) for x in command[1:])
        if action not in ('action-default', '0'):
            return
        actor, targets = self.lists['local'], self.lists['remote']
        if dual:
            if (option != '1' or self.selected != 'remote' or actor.kinds != {'worker'}
                    or targets.kinds not in ({'castle'}, {'town_center'}) or not targets.pending_self
                    or not actor.bounded or actor.centred_on not in ('remote', 'remote_precise')
                    or not actor.task_exclusion or not actor.excludes_attacking):
                return
            counts['pending_' + next(iter(targets.kinds))] += 1
            counts['pending_low_hp_first'] += int(self.selected_rank == 'hp')
            counts['pending_multiple_allowed'] += int(targets.permits_multiple)
            counts['pending_precise_point'] += int(actor.centred_on == 'remote_precise')
        elif option == '0' and 'worker' in targets.kinds:
            if targets.kinds != {'worker'}:
                counts['mixed_villager_default'] += 1
                return
            if not (targets.bounded and targets.cap == 1 and (actor.kinds or actor.source == 'group')):
                return
            counts['single_villager_default'] += 1
            if (targets.building_before_cap and targets.centred_on == 'local_nearest'
                    and actor.kinds == {'mounted', 'knight'} and actor.rank_before_cap and actor.cap == 2
                    and stance in ('stance-defensive', '1') and early_mounted_guard(guard, v)):
                counts['builder_defensive'] += 1
            if (targets.rank_before_cap and actor.source == 'group' and actor.skipped_first
                    and stance in ('stance-stand-ground', '2') and len(guard) == 1
                    and simple(guard[0]) and len(guard[0]) == 3 and guard[0][0] == 'goal'):
                counts['nearest_stand_ground'] += 1


def analyze(text):
    """Per file. Refuse to cross conditional compilation, load, or unresolved jump boundaries."""
    rules, val, stable = parse(text)
    counts = Counter({key: 0 for key in KEYS})
    counts['rules'] = len(rules)
    for idx, (guard, body) in enumerate(rules):
        orders = sum(row[0] == 'up-target-objects' for row in body)
        counts['object_commands'] += orders
        if orders and any(row[0] in ('up-find-remote', 'up-find-status-remote') and simple(row)
                          and len(row) == 5 and row[1] == 'c:' and LABELS.get(val(row[2])) == 'worker'
                          for row in body):
            counts['villager_cooccurrence'] += 1
        if not any(r[0] == 'up-full-reset-search' for r in body):
            continue
        frame = Frame(val)
        for i, row in enumerate(body):
            if row[0] in JUMPS:
                break
            if row[0] == 'up-target-objects':
                frame.classify(row, guard, counts)
                break
            if not frame.step(row):
                frame = Frame(val)
                continue
            if frame.state_base is not None:
                tail = body[i + 1:]
                dest = idx + 1 if not tail else None
                if len(tail) == 1:
                    dest = direct_destination(tail[0], val, rules)
                if stable and dest is not None and idx != dest and dest < len(rules):
                    test, follow = rules[dest]
                    if len(follow) == 1 and requires_both(test, frame.state_base, val):
                        frame.classify(follow[0], guard, counts, dual=True)
                break
    return counts


def reference():
    registry = json.loads(MANIFEST.read_text(encoding='utf-8'))
    pins = json.loads(PROFILES.read_text(encoding='utf-8'))
    mirror = registry['unverified_mirror_metadata_only']
    fixed = registry['official']
    if (mirror['author_permission_confirmed'] or not mirror['tree'].endswith('/' + pins['mirror_commit'])
            or summary(fixed['files']) != fixed['tree_sha256']
            or fixed['tree_sha256'] != pins['entries'][OFFICIAL]['tree_sha256']):
        raise ValueError('source metadata changed, review required')
    return pins['entries'], dict(fixed, build=registry['game']['build']), mirror['git_blobs'][MIRROR]


def pinned_file(data, name):
    pins, _, blob = reference()
    if len(data) != pins[name]['bytes'] or sha256(data).hexdigest() != pins[name]['sha256']:
        raise ValueError('input differs from pinned file')
    if name == MIRROR and sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != blob:
        raise ValueError('mirror object mismatch')
    return dict(analyze(data.decode('utf-8-sig', errors='replace')))


def game_counts(game):
    """Read only pinned files. Do not join scripts or infer which modules were active."""
    pins, fixed, _ = reference()
    common = game / 'resources/_common'
    aggregate, total, n = sha256(), Counter(), 0
    for name, digest in sorted(fixed['files'].items()):
        data = local(common, name).read_bytes()
        verify_file(data, digest, 'local dependency')
        if name.lower().endswith(('.per', '.per2')):
            if n:
                aggregate.update(b'\n')
            aggregate.update(data)
            n += 1
            total.update(analyze(data.decode('utf-8-sig', errors='replace')))
    if aggregate.hexdigest() != pins[OFFICIAL]['sha256'] or n != pins[OFFICIAL]['per_files']:
        raise ValueError('official aggregate differs from pinned file tree')
    return dict(total)


def collect(game=None, mirror=None):
    pins, fixed, blob = reference()
    with ZipFile(WITNESS) as package:
        control = package.read('resources/_common/ai/AB-Control.per')
    results = {CONTROL: pinned_file(control, CONTROL)}
    if mirror is not None:
        results[MIRROR] = pinned_file(mirror, MIRROR)
    if game is not None:
        results[OFFICIAL] = game_counts(game)
    return dict(schema=1, static_only=True, mirror_author_verified=False, supplies_demonstrations=False,
                official_tree=fixed['tree_sha256'], official_build=fixed['build'], mirror_blob=blob,
                hashes={name: pins[name]['sha256'] for name in (CONTROL, OFFICIAL, MIRROR)}, entries=results)


def check(archive, observed):
    pins, _, _ = reference()
    if ({k: v for k, v in archive.items() if k != 'entries'}
            != {k: v for k, v in observed.items() if k != 'entries'}
            or set(archive['entries']) != {CONTROL, MIRROR, OFFICIAL}):
        raise ValueError('unexpected metadata')
    for name, row in archive['entries'].items():
        if name in observed['entries'] and observed['entries'][name] != row:
            raise ValueError('recomputed counts differ from record')
        if set(row) != set(KEYS) or any(type(v) is not int or v < 0 for v in row.values()):
            raise ValueError('unexpected metric')
        expected = pins[name]['counts']
        pending = row['pending_castle'] + row['pending_town_center']
        if (row['rules'] != expected['defrule'] or row['object_commands'] != expected['up-target-objects']
                or row['villager_cooccurrence'] > row['object_commands']
                or row['builder_defensive'] + row['nearest_stand_ground'] > row['single_villager_default']
                or row['single_villager_default'] + row['mixed_villager_default'] > row['villager_cooccurrence']
                or pending > row['rules'] or max(row['pending_low_hp_first'], row['pending_multiple_allowed'],
                                                 row['pending_precise_point']) > pending):
            raise ValueError('inconsistent evidence counts')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--game', type=Path, help='installed AoE2 DE directory matching the pinned build')
    cli.add_argument('--mirror-stdin', action='store_true',
                     help='optional authorised, pinned bytes via binary stdin; no network or disk writes')
    cli.add_argument('--check', action='store_true', help='verify aggregate and report which sources were rerun')
    args = cli.parse_args()
    try:
        raw = sys.stdin.buffer.read(reference()[0][MIRROR]['bytes'] + 1) if args.mirror_stdin else None
        observed = collect(args.game, raw)
        if args.check:
            check(json.loads(RECORD.read_text(encoding='utf-8')), observed)
            observed = dict(consistent=True, recomputed=sorted(observed['entries']))
    except OSError:
        cli.error('unavailable pinned input')
    except ValueError as error:
        cli.error(str(error))
    print(json.dumps(observed, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
