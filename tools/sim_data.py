"""Read AoE II DE's local rules, independently of the simulator. Does not start the game."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

from tools import dat_strict

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'build' / 'sim-data'
WHEEL = 'genieutils_py-0.1.2-py3-none-any.whl'
WHEEL_HASH = '826c03cfa27066292a4db56eee90edf7f2114641a858053a95607b607ad1579e'
# Reviewed DAT formats by (major, minor), each with the only parser it was reviewed with. A new
# format is added by hand after a review. The parser supporting it is not enough.
FORMATS = {(8, 9): WHEEL_HASH}
PIN = ROOT / 'experiments' / 'sim-data' / 'sources.json'
BASELINE = PIN.with_name('verification.json')
LOCAL_RULES = WORK / 'rules.json'
DAT = 'resources/_common/dat'
RULES = DAT + '/empires2_x2_p1.dat'
LABELS = 'resources/{}/strings/key-value/key-value-strings-utf8.txt'
LINES = DAT + '/unitlines.json'
INPUTS = (RULES, *(f'{DAT}/{s}.json' for s in ('civilizations', 'unitlines', 'airesourcetypes', 'dropsites')),
          LABELS.format('en'), LABELS.format('zh'))
RESOURCES = ('food', 'wood', 'stone', 'gold')
# These are separate unit forms outside the main tech-tree nodes.
EXTRA_FORMS = {35: (1258, 'Battering Ram'), 42: (331, 'Trebuchet'), 293: (83, 'Villager (Female)')}
SHIP_CLASSES = (2, 20, 21, 22)
AGES = {2: 101, 3: 102, 4: 103}
# Exit status of a report that was produced but does not pass. 2 means that nothing could be reported.
NOT_PASSED = 3


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf8')


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as f:
        h = sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def exe_version(path):
    """Read the PE version resource without loading or running the game."""
    if sys.platform != 'win32' or not path.is_file():
        return None
    import ctypes as ct
    api = ct.windll.version
    n = api.GetFileVersionInfoSizeW(str(path), None)
    data = ct.create_string_buffer(n)
    ptr, length = ct.POINTER(ct.c_uint32)(), ct.c_uint()
    if not n or not api.GetFileVersionInfoW(str(path), 0, n, data):
        raise ValueError('no executable version information')
    if not api.VerQueryValueW(data, '\\', ct.byref(ptr), ct.byref(length)) or length.value < 16:
        raise ValueError('invalid executable version information')
    if ptr[0] != 0xFEEF04BD:
        raise ValueError('invalid PE version header')
    return '.'.join(str(x) for word in (ptr[2], ptr[3]) for x in (word >> 16, word & 65535))


def inventory(game):
    folder = game / DAT
    civs = load(folder / 'civilizations.json')['civilization_list']
    trees = sorted(c['tech_tree_name'] for c in civs[1:] if c['era'] == 'base')
    if not trees or not all(re.fullmatch('[A-Z0-9_]+', name) for name in trees):
        raise ValueError('invalid base civilization list')
    trees_hash = sha256(encode({c: digest(folder / 'CivTechTrees' / (c + '.json')) for c in trees}))
    manifest = game.parent.parent / 'appmanifest_813780.acf'
    build = None
    if manifest.is_file():
        with manifest.open(encoding='utf8') as f:
            for line in f:
                if m := re.fullmatch(r'\s*"buildid"\s*"([0-9]+)"\s*', line):
                    build = int(m[1])
                    break
    return dict(exe_version=exe_version(game / 'AoE2DE_s.exe'), steam_build=build,
                files={rel: digest(game / rel) for rel in INPUTS},
                tree_count=len(trees), trees_sha256=trees_hash.hexdigest())


def check_sources(observed, expected):
    if observed != expected:
        changed = sorted(k for k in observed.keys() | expected.keys() if observed.get(k) != expected.get(k))
        raise ValueError(f'source changed: {changed}. Inspect the installation before assigning a Build.')


def decode_dat(path, wheel):
    """Strictly decode one DAT. Returns the parser's object and a receipt without game values."""
    if digest(wheel) != WHEEL_HASH:
        raise ValueError('genieutils-py wheel does not match the pinned PyPI SHA-256')
    if path.stat().st_size > dat_strict.MAX_STREAM:
        raise dat_strict.DatError(f'file exceeds {dat_strict.MAX_STREAM} bytes')
    # zipimport works directly with the verified pure-Python wheel. No pip install.
    sys.path.insert(0, str(wheel.resolve()))
    try:
        from genieutils import datfile
        if wheel.resolve() not in Path(datfile.__file__).resolve().parents:
            raise ValueError('a different genieutils was imported, use a clean interpreter')
        return dat_strict.read(path.read_bytes(), datfile, FORMATS, WHEEL_HASH)
    finally:
        sys.path.pop(0)


def admission(receipt):
    """Three separate answers about a DAT that was read completely. A Build is never derived from it.

    An effect operation that nobody has named stops every file except the pinned one, whose
    converted output is already bound to a reviewed digest. That exception holds for its own
    Build only, see ``only_for_build``.
    """
    pin, unknown = load(PIN), receipt['unknown_operations']
    pinned = receipt['file_sha256'] == pin['inventory']['files'][RULES]
    admitted = not unknown or pinned
    return dict(
        states=dict(structure='complete', conversion='admitted' if admitted else 'refused', behavior='not_assessed'),
        admission=dict(scope='dat_only', build_verified=False,
                       only_for_build=pin['build'] if unknown and pinned else None,
                       basis=('pinned_file' if unknown else 'known_operations') if admitted else None,
                       refusals=[] if admitted else ['unknown_effect_operations']))


def read_dat(path, wheel, receipt=None):
    """Decode one DAT for conversion. ``receipt`` is an optional dict that is filled in."""
    data, found = decode_dat(path, wheel)
    found = dict(found, **admission(found))
    if receipt is not None:
        receipt.update(found)
    if found['admission']['refusals']:
        raise dat_strict.DatError(f"unknown effect operations {found['unknown_operations']}. "
                                  'Review them before this DAT is converted')
    return data


def unit_lines(raw, slots):
    """([(line, chain)], problems) of unitlines.json, in its own order and with every entry kept."""
    repeated = []

    def pairs(items):
        keys = [k for k, _ in items]
        repeated.extend(k for k in set(keys) if keys.count(k) > 1)
        return dict(items)
    rows = json.loads(raw, object_pairs_hook=pairs)['UnitLines']
    lines, problems, seen = [], [f'repeated key {k}' for k in sorted(repeated)], set()
    for i, row in enumerate(rows):
        line, chain = row['LineID'], row['IDChain']
        lines.append((str(line), chain))
        if type(line) is not int or type(chain) is not list or not chain:
            problems.append(f'malformed entry {i}')
            continue
        if line in seen:        # as a dictionary, the later entry would silently replace the first
            problems.append(f'line {line} is listed twice')
        seen.add(line)
        if not all(type(uid) is int and 0 <= uid < slots for uid in chain):
            problems.append(f'line {line} names an object outside the DAT')
        elif len(set(chain)) != len(chain):
            problems.append(f'line {line} repeats a member')
    return lines, problems


def checked_lines(path, slots):
    """Refuse a doubtful line table. The pinned file is only reported, its output has a reviewed digest."""
    raw = path.read_bytes()
    lines, problems = unit_lines(raw, slots)
    if problems:
        if sha256(raw).hexdigest() != load(PIN)['inventory']['files'][LINES]:
            raise ValueError(f'invalid unit lines: {problems}')
        print(f'note: the pinned unitlines.json has {problems}', file=sys.stderr)
    return lines


def shared_lines(lines):
    """Objects that more than one line claims. Legal, unlike a member that one line repeats."""
    found = defaultdict(list)
    for line, chain in sorted(dict(lines).items()):
        for uid in set(chain):
            found[uid].append(line)
    return {str(uid): names for uid, names in sorted(found.items()) if len(names) > 1}


def tree_objects(rules):
    """Every unit or building that some technology tree lists. A line without any of them is not kept."""
    return {e['id'] for civ in rules['civs'].values() for e in civ['entries'] if e['kind'] != 'tech'}


def line_audit(raw, slots, listed):
    """Shared objects in the whole source table and, separately, in the lines that conversion keeps.

    Filtering can drop one of two lines that share an object, so the kept lines alone hide it.
    This only describes the table. It does not say what a shared object means in the game.
    """
    lines, problems = unit_lines(raw, slots)
    kept = {line: chain for line, chain in lines if set(chain) & listed}
    source, left = shared_lines(lines), shared_lines(kept)
    return dict(file_sha256=sha256(raw).hexdigest(), problems=problems,
                source=dict(lines=len(lines), shared=source), kept=dict(lines=len(kept), shared=left),
                dropped_lines=sorted({line for line, _ in lines} - kept.keys()),
                hidden_by_filter=[uid for uid in source if left.get(uid) != source[uid]])


def labels(path):
    values = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if m := re.fullmatch(r'\s*(\d+)\s+"(.*)"\s*', line):
            values[int(m[1])] = m[2]
    return values


def civ_nodes(folder, data):
    catalog = load(folder / 'civilizations.json')['civilization_list']
    if len(data.civs) != len(catalog) or catalog[0]['internal_name'] != 'Gaia':
        raise ValueError('DAT and civilization UI disagree on slot count or Gaia')
    civs, nodes, research = {}, defaultdict(list), defaultdict(list)
    for i, c in enumerate(catalog):
        if i == 0 or c['era'] != 'base':
            continue
        tag, source = c['tech_tree_name'], data.civs[i]
        tree = load(folder / 'CivTechTrees' / (tag + '.json'))
        if tag != tree['civ_id']:
            raise ValueError(f'mismatched civilization tree {tag}')
        entries = []
        for n in tree['civ_techs_buildings'] + tree['civ_techs_units']:
            kind, uid = n['Use Type'], n['Node ID']
            if kind not in ('Building', 'Unit', 'Tech'):
                raise ValueError(f'unknown node type: {kind}')
            if n['Node Status'] == 'NotAvailable':
                continue
            if n['Node Status'] not in ('ResearchRequired', 'ResearchedCompleted'):
                raise ValueError(f'unknown node status for {tag}, {uid}')
            item = dict(id=uid, kind=kind.lower(), age=n['Age ID'], building_id=n['Building ID'],
                        trigger_tech_id=n.get('Trigger Tech ID'), status=n['Node Status'])
            if n.get('Node Type') == 'UnitUpgrade':
                item['from_id'] = n.get('Link ID')
            entries.append(item)
            (research if kind == 'Tech' else nodes)[uid].append(item)
        civs[str(i)] = dict(id=i, name=c['internal_name'], tree=tag, dat_name=source.name,
                            tree_effect_id=source.tech_tree_id, team_effect_id=source.team_bonus_id,
                            entries=entries)
    return civs, nodes, research


def costs(entries):
    # IDs 0..3 are the standard resource columns. Keep separate flags because
    # e.g. the TC head and stack have different stone-cost flags in the DAT.
    return {name: sum(c.amount for c in entries if c.type == code)
            for code, name in enumerate(RESOURCES)}


def class_values(rows):
    # Some duplicate bonus classes are padded with a zero entry. Preserve all
    # pairs too; do not let a trailing zero overwrite the non-zero value.
    values = {}
    for a in rows:
        k = str(a.class_)
        values[k] = values.get(k, 0) + a.amount
    return values


def speed(units, uid):
    if uid < 0:
        return None
    return units[uid].speed


def unit_record(data, uid, age, name, zh, kind):
    units = data.civs[0].units
    u = units[uid]
    if u is None or u.id != uid or not u.type_50 or not u.creatable:
        raise ValueError(f'unsupported or misaligned unit {uid}')
    a, p, b = u.type_50, u.creatable, u.building
    if not p.train_locations:
        raise ValueError(f'missing production data for {uid}')
    g = data.graphics[a.attack_graphic] if a.attack_graphic >= 0 else None
    delay = g.frame_duration * a.frame_delay if g and g.frame_duration > 0 else None
    loc = p.train_locations[0]
    if kind == 'unit' and u.class_ in SHIP_CLASSES:
        kind = 'ship'
    return dict(id=uid, name=name, name_zh=zh, kind=kind, class_id=u.class_, age=age,
                producer_id=loc.unit_id, time_s=loc.train_time,
                train_locations=[[t.unit_id, t.train_time] for t in p.train_locations],
                cost=costs(p.resource_costs),
                cost_entries=[[c.type, c.amount, c.flag] for c in p.resource_costs if c.type >= 0],
                population=sum(c.amount for c in p.resource_costs if c.type == 4),
                population_space=sum(s.amount for s in u.resource_storages if s.type == 4 and s.amount > 0),
                hp=u.hit_points, speed=u.speed or 0, los=u.line_of_sight, garrison=u.garrison_capacity,
                garrison_firepower=a.garrison_firepower, head_id=b.head_unit if b else -1,
                stack_id=b.stack_unit_id if b else -1, built_tech_id=b.tech_id if b else -1,
                capacity=u.resource_capacity, collision=[u.collision_size_x, u.collision_size_y],
                clearance=list(u.clearance_size), terrain_restriction=u.terrain_restriction,
                range=a.max_range, min_range=a.min_range, reload_s=a.reload_time, accuracy=a.accuracy_percent,
                frame_delay=a.frame_delay, attack_delay_s=delay, projectile_id=a.projectile_unit_id,
                projectile_speed=speed(units, a.projectile_unit_id),
                secondary_projectile_id=p.secondary_projectile_unit,
                secondary_projectile_speed=speed(units, p.secondary_projectile_unit),
                projectiles=p.total_projectiles, max_projectiles=p.max_total_projectiles,
                blast_radius=a.blast_width, blast_level=a.blast_attack_level,
                displayed_attack=a.displayed_attack, attacks=class_values(a.attacks),
                armors=class_values(a.armours), attack_entries=[[x.class_, x.amount] for x in a.attacks],
                armor_entries=[[x.class_, x.amount] for x in a.armours], base_armor=a.base_armor)


def tech_records(data, research, names, zh):
    # Retain shadow prerequisites. They are important for age transitions and navy upgrades.
    records = {}
    for uid, t in enumerate(data.techs):
        loc = t.research_locations
        records[str(uid)] = dict(
            id=uid, name=names.get(t.language_dll_name, t.name), name_zh=zh.get(t.language_dll_name),
            age=common(research[uid], 'age') if uid in research else None, civ_id=t.civ,
            producer_id=loc[0].location_id if loc else None, time_s=loc[0].research_time if loc else None,
            research_locations=[[l.location_id, l.research_time] for l in loc], cost=costs(t.resource_costs),
            cost_entries=[[c.type, c.amount, c.flag] for c in t.resource_costs if c.type >= 0],
            required=[k for k in t.required_techs if k >= 0], required_count=t.required_tech_count,
            effect_id=t.effect_id)
    return records


def common(entries, key):
    return Counter(item[key] for item in entries).most_common(1)[0][0]


def trigger_links(civs, techs, effects):
    """Link UI triggers to direct upgrades/enables or one downstream hidden research."""
    def issued(tid):
        return effects.get(str(techs[str(tid)]['effect_id']), [])

    def relation(tid, uid, parent):
        commands = issued(tid)
        if any(op == 3 and b == uid and (parent is None or parent == a)
               for op, a, b, _, _ in commands):
            return 'upgrade'
        if parent is None and any(op == 2 and a == uid and b == 1 for op, a, b, _, _ in commands):
            return 'enable'
        return None

    links = {}
    for civ in civs.values():
        for entry in civ['entries']:
            uid, tid = entry['id'], entry['trigger_tech_id']
            if tid is None or entry['kind'] == 'tech' or str(uid) in links:
                continue
            parent = entry.get('from_id')
            kind = relation(tid, uid, parent)
            steps = [tid]
            if not kind:
                downstream = [t['id'] for t in techs.values() if t['required'] == [tid]
                              and t['required_count'] == 1 and t['producer_id'] == -1
                              and relation(t['id'], uid, parent)]
                if len(downstream) == 1:
                    steps.extend(downstream)
                    kind = relation(steps[-1], uid, parent)
            links[str(uid)] = dict(trigger=tid, via=steps if kind else [], relation=kind or 'unresolved')
    return links


def extract(game, data, source):
    if data.version != source['dat_version']:
        raise ValueError('DAT version does not match the pinned format')
    folder = game / DAT
    en, zh = (labels(game / LABELS.format(lang)) for lang in ('en', 'zh'))
    civs, nodes, research = civ_nodes(folder, data)
    forms = {}
    for age, tech in AGES.items():
        effect = data.effects[data.techs[tech].effect_id]
        for cmd in effect.effect_commands:
            if cmd.type == 3 and cmd.a in nodes and nodes[cmd.a][0]['kind'] == 'building':
                forms[cmd.b] = (cmd.a, age)
    unit_records = {}
    units = data.civs[0].units
    for uid in sorted(set(nodes) | set(EXTRA_FORMS) | set(forms)):
        base = EXTRA_FORMS.get(uid, forms.get(uid, (uid, None)))[0]
        u = units[uid]
        age = forms[uid][1] if uid in forms else common(nodes[base], 'age')
        name = EXTRA_FORMS[uid][1] if uid in EXTRA_FORMS else en.get(u.language_dll_name, u.name)
        unit_records[str(uid)] = unit_record(data, uid, age, name, zh.get(u.language_dll_name),
                                             common(nodes[base], 'kind'))
    for uid, (src, age) in forms.items():
        unit_records[str(src)].setdefault('age_variants', {})[str(age)] = uid
    for uid, (base, _) in EXTRA_FORMS.items():
        unit_records[str(uid)]['other_form_of'] = base
    effects = {str(uid): [[c.type, c.a, c.b, c.c, c.d] for c in e.effect_commands]
               for uid, e in enumerate(data.effects)}
    lines = {line: chain for line, chain in checked_lines(folder / 'unitlines.json', len(units))
             if set(chain) & set(nodes)}
    triggers = defaultdict(list)
    for entries in nodes.values():
        for entry in entries:
            if (tid := entry['trigger_tech_id']) is not None:
                triggers[tid].append(entry)
    techs = tech_records(data, {**triggers, **research}, en, zh)
    return dict(schema=1, build=source['build'], dat_version=data.version,
                input_sha256=sha256(encode(source)).hexdigest(), units=unit_records, civs=civs,
                techs=techs, effects=effects, lines=lines, triggers=trigger_links(civs, techs, effects),
                economy=economy(folder, units))


def economy(folder, units):
    workers, nodes = {}, {}
    for uid, u in enumerate(units):
        if not u or not u.bird or not (uid == 13 or (u.class_ == 4 and u.name.startswith(('VM', 'VF')))):
            continue
        workers[str(uid)] = dict(id=uid, role=u.name, capacity=u.resource_capacity, speed=u.speed,
                                 work_rate=u.bird.work_rate, drop_sites=list(dict.fromkeys(u.bird.drop_sites)),
                                 tasks=[dict(action=t.action_type, target_id=t.unit_id, target_class=t.class_id,
                                             input=t.resource_in, output=t.resource_out, multiplier=t.resource_multiplier,
                                             work=t.work_value_1, secondary_work=t.work_value_2)
                                        for t in u.bird.tasks if t.action_type in (5, 101, 106, 110)])
    for group in load(folder / 'airesourcetypes.json')['ResourceTypes']:
        for item in group['Types']:
            uid = item['ID']
            u = units[uid]
            nodes[str(uid)] = dict(id=uid, name=item['Name'], resource=group['Resource'].lower(),
                                   class_id=u.class_, decay=u.resource_decay,
                                   storage=[[s.type, s.amount, s.flag] for s in u.resource_storages if s.type >= 0])
    drops = defaultdict(list)
    for row in load(folder / 'dropsites.json')['drop_site_list']:
        drops[str(row['building_id'])].append(dict(
            worker_class=row.get('worker_object_group'), worker_ids=row.get('worker_object_list', []),
            civ_ids=row.get('target_civs', []), accepts_livestock=row.get('accepts_livestock', False),
            targets=[{k: v for k, v in target.items() if k != 'name'} for target in row['target_list']]))
    return dict(workers=workers, nodes=nodes, drops=drops)


def verify_record(record, key, location_key):
    locations = record[location_key]
    if not locations or locations[0] != [record['producer_id'], record['time_s']]:
        raise ValueError(f'location/time mismatch on {key}')
    for idx, name in enumerate(RESOURCES):
        cost = record['cost'][name]
        if cost < 0 or cost != sum(value for rid, value, flag in record['cost_entries'] if rid == idx):
            raise ValueError(f'cost mismatch on {key}: {name}')
    if key != str(record['id']):
        raise ValueError(f'id mismatch on {key}')


def verify_unit(u, key):
    verify_record(u, key, 'train_locations')
    if (not u['name'] or u['kind'] not in ('unit', 'ship', 'building') or u['age'] not in range(1, 5)
            or not 0 <= u['accuracy'] <= 100 or u['hp'] <= 0 or u['time_s'] <= 0
            or min(u['speed'], u['reload_s'], u['range'], u['min_range'], u['garrison'],
                   u['los'], u['population'], *u['collision'], *u['clearance']) < 0):
        raise ValueError(f'invalid unit statistics on {key}')
    for label in ('attack', 'armor'):
        totals = defaultdict(int)
        for cls, amount in u[label + '_entries']:
            totals[str(cls)] += amount
        if totals != u[label + 's']:
            raise ValueError(f'{label} mismatch on {key}')


def audit(rules, pin):
    """Check IDs, resource columns, producer times, combat stats and cross-file links."""
    if (rules['schema'] != 1 or rules['build'] != pin['build'] or rules['dat_version'] != pin['dat_version']
            or rules['input_sha256'] != sha256(encode(pin)).hexdigest()):
        raise ValueError('wrong rule format or patch')
    units, techs, civs = rules['units'], rules['techs'], rules['civs']
    economy, effects = rules['economy'], rules['effects']
    if len(civs) != pin['inventory']['tree_count'] or len(set(c['tree'] for c in civs.values())) != len(civs):
        raise ValueError('civilization count mismatch')
    for key, unit in units.items():
        verify_unit(unit, key)
        for age, target in unit.get('age_variants', {}).items():
            if units[str(target)]['age'] != int(age):
                raise ValueError(f'invalid age variant on {key}')
    for key, tech in techs.items():
        verify_record(tech, key, 'research_locations')
        if any(str(k) not in techs for k in tech['required']):
            raise ValueError(f'unknown prerequisite on {key}')
        if tech['effect_id'] != -1 and str(tech['effect_id']) not in effects:
            raise ValueError(f'unknown technology effect on {key}')
    location_deltas = set()
    ages = defaultdict(set)
    for key, civ in civs.items():
        if str(civ['id']) != key:
            raise ValueError(f'civilization slot mismatch: {key}')
        for n in civ['entries']:
            uid, tid = str(n['id']), n['trigger_tech_id']
            is_tech = n['kind'] == 'tech'
            if n['age'] not in range(1, 5) or str(n['building_id']) not in units:
                raise ValueError(f'bad UI age or building on {key}: {uid}')
            entry = (techs if is_tech else units)[uid]
            if tid is not None and str(tid) not in techs:
                raise ValueError(f'bad UI trigger on {key}: {uid}')
            if not is_tech:
                ages[uid].add(n['age'])
            if n['kind'] != 'building':
                sources = entry['research_locations' if is_tech else 'train_locations']
                if not any(k == n['building_id'] for k, duration in sources):
                    location_deltas.add((n['kind'], n['id'], n['building_id']))
    links = rules['triggers']
    if links != trigger_links(civs, techs, effects):
        raise ValueError('upgrade links no longer match technology effects')
    flags = dict(
        missing_trigger_path=sorted(int(k) for k, t in links.items() if t['relation'] == 'unresolved'),
        line_references_outside_catalog=sorted({uid for chain in rules['lines'].values()
                                                for uid in chain if str(uid) not in units}),
        nonstandard_cost_units=sorted(int(k) for k, u in units.items()
                                      if any(item[0] > 4 and item[1] for item in u['cost_entries'])),
        deferred_range_units=sorted(int(k) for k, u in units.items() if u['range'] < u['min_range']),
        duplicate_attack_classes=sum(len(u['attacks']) < len(u['attack_entries']) for u in units.values()),
        varying_unit_age=sum(len(a) > 1 for a in ages.values()),
        alternate_producer_tuples=len(location_deltas),
        hidden_prerequisite_rows=sum(t['required_count'] > len(t['required']) for t in techs.values()))
    return dict(build=rules['build'], schema=rules['schema'], rules_sha256=sha256(encode(rules)).hexdigest(),
                input_sha256=rules['input_sha256'], tree_units=len(ages), civs=len(civs),
                catalog_by_kind=dict(Counter(t['kind'] for t in units.values())),
                tech_slots=len(techs), effect_slots=len(effects), worker_roles=len(economy['workers']),
                resource_nodes=len(economy['nodes']), drop_rules=sum(map(len, economy['drops'].values())),
                triggers=dict(Counter(t['relation'] for t in links.values())), exceptions=flags)


def differences(observed, baseline):
    """Names whose values differ. A missing name differs from an empty value."""
    return sorted(k for k in observed.keys() | baseline.keys() if observed.get(k, ...) != baseline.get(k, ...))


def checked(rules, pin, baseline):
    observed = audit(rules, pin)
    if changed := differences(observed, baseline):
        raise ValueError(f'output differs from the verified snapshot: {changed}')
    return observed


def compare_roster(rules, kernel):
    """Compare to an independent seven-unit reference table for the same Build."""
    if str(rules['build']) != str(kernel['patch']):
        raise ValueError('cannot compare different balance patches')
    resource_keys = ('food', 'wood', 'gold')
    # Names alone are ambiguous for e.g. Barracks and Donjon pikemen.
    ids = dict(knight=38, pikeman=358, crossbowman=24, elite_skirmisher=6, spearman=93, archer=4,
               skirmisher=7)
    for expected in kernel['roster']:
        uid = str(ids[expected['name']])
        u = rules['units'][uid]
        link = rules['triggers'].get(uid)
        tech = rules['techs'][str(link['trigger'])] if link else None
        observed = dict(name=u['name'].lower().replace(' ', '_'), hp=u['hp'], time=u['time_s'], building=u['producer_id'],
                        cost=[u['cost'][k] for k in resource_keys],
                        upgrade=[tech['cost'][k] if tech else 0 for k in resource_keys],
                        research=tech['time_s'] if tech else 0)
        if observed != expected:
            raise ValueError(f'legacy reference differs for {uid}')
    return len(kernel['roster'])


def candidate(rules, pin, baseline, table, slots):
    """What an extraction would yield, and apart from that whether it equals the locked baseline."""
    observed = audit(rules, pin)
    changed = differences(observed, baseline)
    return dict(schema='ab.extract.report.v1', published=False, audit=observed,
                baseline=dict(rules_sha256=baseline['rules_sha256'], matches=not changed, differs=changed),
                unit_lines=line_audit(table, slots, tree_objects(rules)))


def publish(rules, target, pin, baseline):
    """Verify both the in-memory and re-read results before replacing local data."""
    checked(rules, pin, baseline)
    target.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile('wb', dir=target.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(encode(rules))
        checked(load(tmp), pin, baseline)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    sub.add_parser('inventory', help='show observed fingerprints only').add_argument('game', type=Path)
    intake = sub.add_parser('dat', help='strictly read a DAT and show whether it may be converted')
    intake.add_argument('file', type=Path)
    intake.add_argument('--wheel', type=Path, default=WORK / 'wheels' / WHEEL)
    export = sub.add_parser('extract', help='read installed game data and write a verified local cache')
    export.add_argument('game', type=Path)
    export.add_argument('--wheel', type=Path, default=WORK / 'wheels' / WHEEL)
    export.add_argument('--report-only', action='store_true',
                        help='show the candidate audit and compare it with the baseline, without publishing')
    check = sub.add_parser('check', help='verify the local cache without a parser')
    check.add_argument('game', type=Path, nargs='?')
    check.add_argument('--legacy', action='store_true', help='also compare with the seven-unit campaign')
    args = cli.parse_args(argv)
    try:
        if args.action == 'inventory':
            print(json.dumps(inventory(args.game), indent=2))
            return
        if args.action == 'dat':
            receipt = decode_dat(args.file, args.wheel)[1]
            receipt.update(admission(receipt))
            print(json.dumps(receipt, indent=2))
            if refusals := receipt['admission']['refusals']:
                print(f"read completely, but not admitted for conversion: {refusals}", file=sys.stderr)
                sys.exit(NOT_PASSED)
            return
        pin = load(PIN)
        if pin['parser'] != dict(wheel=WHEEL, sha256=WHEEL_HASH):
            raise ValueError('parser pin mismatch')
        if args.game:
            check_sources(inventory(args.game), pin['inventory'])
        if args.action == 'extract':
            data = read_dat(args.game / RULES, args.wheel)
            rules = extract(args.game, data, pin)
            table = (args.game / LINES).read_bytes()
            check_sources(inventory(args.game), pin['inventory'])
            if args.report_only:
                report = candidate(rules, pin, load(BASELINE), table, len(data.civs[0].units))
                print(json.dumps(report, indent=2, sort_keys=True))
                if not report['baseline']['matches']:
                    print(f"differs from the verified snapshot: {report['baseline']['differs']}", file=sys.stderr)
                    sys.exit(NOT_PASSED)
                return
            publish(rules, LOCAL_RULES, pin, load(BASELINE))
        cache = load(LOCAL_RULES)
        result = checked(cache, pin, load(BASELINE))
        if args.action == 'check' and args.legacy:
            result['legacy_roster_matches'] = compare_roster(cache, load(ROOT / 'experiments/lines-v1/kernel.json'))
        print(json.dumps(result, indent=2, sort_keys=True))
    except (KeyError, OSError, ValueError, IndexError, ImportError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
