"""Convert a verified local data cache into an independent sim.rules.v1 document."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from sim import Rules
from tools import sim_data as data

REFERENCE = data.ROOT / 'sim' / 'reference.json'
AGES = {1: 'dark', 2: 'feudal', 3: 'castle', 4: 'imperial'}
ALIASES = dict(
    villager=83, militia=74, scout=448, knight=38, spearman=93, pikeman=358,
    archer=4, crossbowman=24, skirmisher=7, elite_skirmisher=6, ram=35,
    galley=539, fire_ship=529, cannon_galleon=420, fishing_ship=13, transport=545,
    town_center=109, house=70, mill=68, farm=50, lumber_camp=562, mining_camp=584,
    barracks=12, stable=101, range=87, workshop=49, smith=103, market=84,
    dock=45, castle=82, tower=79, wall=117)
TECHS = dict(feudal=101, castle_age=102, imperial=103, pikes=197, crossbows=100,
             elite_skirm=98, fletching=199, forging=67, scale=81)
CREW = {45, 47, 51, 133, 71, 109, 141, 142}
WATER_BUILDINGS = {45, 47, 51, 133}

# Reviewed for ordinary base-stat attacks or as stationary targets. Keep this
# positive list separate from the mechanical checks: a single projectile is
# insufficient evidence that an attack has no special behavior.
ARENA_GROUPS = {
    'worker': (13, 83, 293),
    'skirmisher': (6, 7, 1155),
    'archer': (4, 5, 8, 24, 46, 185, 492, 530, 557, 763, 765, 866, 868, 1129, 1131),
    'cavalry_archer': (11, 39, 474, 561, 771, 773, 827, 829, 873, 875, 1007, 1009,
                       1010, 1012, 1126, 1128, 2700, 2701),
    'infantry': (25, 41, 74, 75, 77, 93, 232, 281, 291, 358, 359, 473, 531, 534,
                 554, 555, 560, 567, 725, 726, 751, 752, 753, 759, 761, 879, 881,
                 882, 1013, 1015, 1016, 1018, 1123, 1125, 1658, 1659, 1660, 1661,
                 1699, 1786, 1787, 1788, 1793),
    'cavalry': (38, 40, 207, 282, 283, 329, 330, 441, 448, 546, 553, 556, 569,
                755, 757, 869, 871, 876, 878, 886, 887, 1370, 1372, 1707, 1755, 1813),
    'siege': (35, 1258),
    'ship': (21, 442, 539, 545),
    'building': (10, 12, 14, 18, 19, 20, 30, 31, 32, 45, 47, 49, 50, 51, 68,
                 70, 71, 72, 79, 82, 84, 86, 87, 101, 103, 104, 105, 109, 116, 117,
                 129, 130, 131, 132, 133, 137, 141, 142, 153, 155, 209, 210, 234, 235,
                 276, 463, 464, 465, 498, 562, 563, 564, 565, 584, 585, 586, 587, 598, 1251),
}
GROUP = {uid: group for group, ids in ARENA_GROUPS.items() for uid in ids}


# Reason, the fields that must have a value to decide it, and the test itself. The order
# decides which reason is recorded. A missing projectile count is itself unresolved.
SCREENS = (
    ('nonstandard resource cost', ('cost_entries',),
     lambda u: any(k > 4 and v for k, v, _ in u['cost_entries'])),
    ('unresolved base range', ('range', 'min_range'), lambda u: u['range'] < u['min_range']),
    ('rectangular footprint', ('collision',), lambda u: u['collision'][0] != u['collision'][1]),
    ('construction head or stacked object', ('stack_id',), lambda u: u['stack_id'] >= 0),
    ('healing, conversion or relic interaction', ('id',), lambda u: u['id'] in (125, 775, 1811)),
    ('packing or alternate attack mode', ('id',), lambda u: u['id'] in (42, 331, 1759, 1761, 1962)),
    ('projectile hitting multiple targets', ('id',),
     lambda u: u['id'] in (279, 542, 1004, 1006, 1120, 1122, 1741, 1743)),
    ('armor bypass or armor modification', ('id',),
     lambda u: u['id'] in (1234, 1236, 1701, 1703, 1800, 1802)),
    ('self-destruct', ('id',), lambda u: u['id'] in (440, 527, 528, 1104, 1263)),
    ('continuous fire', ('id',), lambda u: u['id'] in (529, 532, 1103, 1302)),
    ('area damage', ('blast_radius',), lambda u: u['blast_radius'] > 0),
    ('multiple or unresolved projectiles', ('kind', 'attacks'),
     lambda u: u['kind'] != 'building' and u['attacks'] and (
         u['projectiles'] != 1 or u['max_projectiles'] != 1)),
    ('special mechanics or unreviewed form', ('id',), lambda u: u['id'] not in GROUP),
)


def exclusion(u):
    """The recorded reason. Stops at the first match and refuses a missing value before it."""
    return next((reason for reason, _, test in SCREENS if test(u)), None)


def undecided(u):
    """Screening fields without a value. Missing is neither zero nor a reason to stop."""
    def empty(value):
        return value is None or isinstance(value, list) and None in value

    return sorted({k for _, fields, _ in SCREENS for k in fields if empty(u.get(k))})


def exclusions(u):
    """Every independent reason that the available values support, in the recorded order."""
    empty, row = set(undecided(u)), {'projectiles': None, 'max_projectiles': None, **u}
    return (reason for reason, fields, test in SCREENS if not empty & set(fields) and test(row))


def select(cache, ids=None):
    units = cache['units']
    if ids is None:
        ids = [int(key) for key in units]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('provide distinct game IDs')
    for uid in sorted(ids):
        if str(uid) not in units:
            raise ValueError(f'unknown game ID {uid}')
        yield get(units, uid)


def catalog(cache, ids=None):
    for u in select(cache, ids):
        yield dict(id=u['id'], name=u['name'], name_zh=u['name_zh'], kind=u['kind'],
                   excluded=exclusion(u))


def checksum(value):
    return sha256(data.encode(value)).hexdigest()


def get(rows, uid):
    row = rows[str(uid)]
    if row['id'] != uid:
        raise ValueError(f'inconsistent game ID {uid}')
    return row


def form(units, uid, age):
    base = get(units, uid)
    if base['kind'] != 'building' or age is None:
        return base
    for n in range(age, 1, -1):
        variant = base.get('age_variants', {}).get(str(n))
        if variant is not None:
            return get(units, variant)
    return base


def production(target, row, producer=None):
    if producer is not None and row['producer_id'] != ALIASES[producer]:
        raise ValueError(f"unexpected producer for {row['id']}")
    if any(k > 4 and v for k, v, _ in row['cost_entries']):
        raise ValueError(f"nonstandard resource on {row['id']}")
    target.update(cost=row['cost'], seconds=row['time_s'])


def weapon(u, notes):
    """Preserve class-specific damage, including explicit zeros and negative values."""
    uid = u['id']
    attacks, armors = u['attacks'], u['armors']
    if not armors or u['base_armor'] != 10000:
        raise ValueError(f'unsupported base armor on {uid}')
    stats = dict(attacks=attacks, armors=armors, armor=armors.get('4', 0), shield=armors.get('3', 0),
                 attack=0, reach=0)
    if not attacks:
        return stats
    primary = [key for key in ('3', '4') if attacks.get(key, 0) > 0]
    if len(primary) != 1 or u['displayed_attack'] != attacks[primary[0]]:
        raise ValueError(f'ambiguous base attack on {uid}')
    shots, accuracy = u['projectiles'], u['accuracy'] / 100
    if uid == 420:
        notes.extend(['one_cannonball_assumed', 'splash_omitted'])
        shots = 1
    elif uid == 529:
        notes.append('fire_stream_as_one_aimed_projectile')
        accuracy = 1
    if not (accuracy > 0 and shots >= 1 and shots == int(shots)):
        raise ValueError(f'unresolved shots or accuracy on {uid}')
    if u['projectile_id'] >= 0:
        speed = u['projectile_speed']
    elif uid in CREW:
        notes.append('secondary_projectile_speed')
        speed = u['secondary_projectile_speed']
    else:
        speed = 0
    if speed is None or (speed <= 0 and (u['projectile_id'] >= 0 or uid in CREW)):
        raise ValueError(f'unresolved projectile speed on {uid}')
    delay = u['attack_delay_s']
    if delay is None:
        notes.append('no_animation_delay_assumed_zero')
        delay = 0
    # Remove float32 noise before the simulator rounds durations up to whole ticks.
    stats.update(attack=attacks[primary[0]], pierce=primary[0] == '3', reach=round(u['range'], 6),
                 minimum=round(u['min_range'], 6), reload=round(u['reload_s'], 6),
                 windup=round(delay, 6), projectile=round(speed, 6), shots=int(shots),
                 accuracy=accuracy, needs_crew=uid in CREW)
    return stats


def spec(units, uid, *, age=None, template=None):
    """Overlay only the statistics used by the model. Never copy gameplay assets."""
    u = form(units, uid, age)
    building = u['kind'] == 'building'
    builder = form(units, u['head_id'], age or u['age']) if u['head_id'] >= 0 else u
    notes = []
    side = dict(id=uid, form_id=u['id'], production_id=builder['id'], notes=notes)
    # Keep only the reference unlock graph and economy semantics. A stale bonus
    # must not survive alongside the paired class vectors.
    if template is not None:
        keys = ('age', 'producer', 'requires', 'gathers', 'accepts', 'group')
        row = {k: template[k] for k in keys if k in template}
    else:
        row = dict(age=u['age'], group=GROUP[uid])
    production(row, builder, row.get('producer'))
    row.update(weapon(u, notes))
    x, y = u['collision']
    if x != y or x <= 0:
        raise ValueError(f'unsupported collision shape on {uid}')
    water = u['kind'] == 'ship' or u['id'] in WATER_BUILDINGS
    row.update(hp=u['hp'], speed=round(u['speed'], 6), sight=round(u['los'], 6),
               medium='water' if water else 'land', pop=u['population'])
    if building:
        width = 2*x
        if width != int(width) or u['population_space'] != int(u['population_space']):
            raise ValueError(f'fractional structure width or housing on {uid}')
        row.update(footprint=int(width), housing=int(u['population_space']))
        if u['attacks'] and u['garrison']:
            notes.append('garrison_shot_count_proxy')
            row['garrison'] = u['garrison']
        elif u['garrison']:
            notes.append('production_garrison_omitted')
    else:
        row['radius'] = round(x, 6)
        if uid == 545:
            row['transport'] = u['garrison']
            notes.append('base_capacity_only')
        elif u['garrison']:
            # In this model, boarding an armed entity would add extra shots.
            notes.append('mobile_garrison_omitted')
        if row.get('gathers'):
            row['capacity'] = u['capacity']
    return row, side


def profile(cache, mode, age=None):
    label = f"Build {cache['build']} / {mode}"
    if age is not None:
        label += f' / {AGES[age]} structures'
    return dict(schema='sim.rules.v1', label=label + ' / base only, uncalibrated', types={})


def overlay(cache, reference, age=3):
    """Retain stable type aliases, rates, unlock gates, and simplified tech effects."""
    if reference.get('schema') != 'sim.rules.v1':
        raise ValueError('expected sim.rules.v1 reference')
    for section, known in [('types', ALIASES), ('techs', TECHS)]:
        unknown = reference[section].keys() - known.keys()
        if unknown:
            raise ValueError(f'unmapped {section}: {sorted(unknown)}')
    result = profile(cache, 'overlay', age)
    result.update(rates=reference['rates'], techs=deepcopy(reference['techs']))
    if reference.get('supplies'):
        result['supplies'] = deepcopy(reference['supplies'])
    audit = dict(mode='overlay', age=age, reference_sha256=checksum(reference), types={}, techs={})
    for name, template in reference['types'].items():
        row, link = spec(cache['units'], ALIASES[name], age=age, template=template)
        result['types'][name] = row
        audit['types'][name] = link
    for name, target in result['techs'].items():
        tech = get(cache['techs'], TECHS[name])
        production(target, tech, target['producer'])
        audit['techs'][name] = tech['id']
    # Rules turns maps such as tech.changes into ordered tuples. Use the
    # canonical file order in memory as well, so both fingerprints agree.
    return json.loads(data.encode(result)), audit


def arena(cache, ids=None):
    """Select exact forms. Never substitute an age variant or merge identical names."""
    result = profile(cache, 'arena')
    audit = dict(mode='arena', types={}, excluded={})
    for u in select(cache, ids):
        uid = u['id']
        name = f'id{uid}'
        if reason := exclusion(u):
            if ids is not None:
                raise ValueError(f'{name}: {reason}')
            audit['excluded'][name] = reason
            continue
        row, link = spec(cache['units'], uid)
        result['types'][name] = row
        audit['types'][name] = link
    if not result['types']:
        raise ValueError('no supported objects')
    return json.loads(data.encode(result)), audit


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile('wb', dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data.encode(payload))
        if tmp.read_bytes() != data.encode(payload):
            raise ValueError(f'failed to verify {path.name}')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def publish(cache, result, audit, path, *, check=False):
    rules = Rules.from_dict(json.loads(data.encode(result)))
    audit = dict(audit, schema='sim.profile.audit.v1', build=cache['build'],
                 source_sha256=checksum(cache), rules_sha256=checksum(result),
                 fingerprint=rules.fingerprint, civilization_effects=False, calibrated=False)
    manifest = path.with_suffix('.audit.json')
    if check:
        if path.read_bytes() != data.encode(result) or manifest.read_bytes() != data.encode(audit):
            raise ValueError('profile or audit differs from a fresh conversion')
    else:
        save(path, result)
        save(manifest, audit)
    if Rules.load(path).fingerprint != rules.fingerprint:
        raise ValueError('profile changed on round trip')
    return audit


def output_path(args):
    stem = AGES[args.age] if args.mode == 'overlay' else 'arena'
    path = (args.output or data.WORK / (stem + '.rules.json')).resolve()
    if not path.is_relative_to((data.ROOT / 'build').resolve()) or not path.name.endswith('.rules.json'):
        raise ValueError('choose a *.rules.json file inside build/')
    reserved = [args.source.resolve(), data.LOCAL_RULES.resolve()]
    if args.mode == 'overlay':
        reserved.append(args.reference.resolve())
    if path in reserved or path.with_suffix('.audit.json').resolve() in reserved:
        raise ValueError('input and output must be different files')
    return path


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    for mode in ('overlay', 'arena', 'list'):
        cmd = sub.add_parser(mode)
        cmd.add_argument('source', type=Path, help='verified local rules.json cache')
        if mode == 'overlay':
            cmd.add_argument('--reference', type=Path, default=REFERENCE)
            cmd.add_argument('--age', type=int, choices=AGES, default=3, help='building forms only')
        else:
            cmd.add_argument('--ids', type=int, nargs='+', help='exact game IDs')
        if mode != 'list':
            cmd.add_argument('--output', type=Path, help='*.rules.json under build/')
            cmd.add_argument('--check', action='store_true', help='compare existing files, write nothing')
    args = cli.parse_args(argv)
    try:
        cache = data.load(args.source)
        data.checked(cache, data.load(data.PIN), data.load(data.BASELINE))
        if args.mode == 'list':
            for item in catalog(cache, args.ids):
                print(json.dumps(item, ensure_ascii=False))
            return
        path = output_path(args)
        if args.mode == 'overlay':
            result, audit = overlay(cache, data.load(args.reference), args.age)
        else:
            result, audit = arena(cache, args.ids)
        summary = publish(cache, result, audit, path, check=args.check)
        print(json.dumps(dict(mode=args.mode, types=len(result['types']),
                              excluded=len(summary.get('excluded', {})),
                              techs=len(result.get('techs', {})), rules_sha256=summary['rules_sha256'],
                              fingerprint=summary['fingerprint']), indent=2))
    except (KeyError, ValueError, OSError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
