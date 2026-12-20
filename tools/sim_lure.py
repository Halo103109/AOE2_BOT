"""Run only the frozen lure pilot and a separate visibility experiment in AOE2 Sim."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import groupby
import json
from math import dist, floor
from pathlib import Path

from sim import Order, Rules, Slot, View, World
from sim.combat import can_fire
from sim.map import Grid
from tools import sim_calibration as cal

ROOT = Path(__file__).resolve().parents[1]
PREPARE_S = 25
DIAGNOSTICS = ('empty', 'hidden', 'scouted')
RATES = (4, 10, 20)
CODE = ('tools/sim_lure.py', 'tools/sim_calibration.py', 'sim/__init__.py', 'sim/model.py',
        'sim/combat.py', 'sim/rules.py', 'sim/map.py', 'sim/economy.py', 'sim/world.py',
        'sim/scenario.py', 'sim/reference.json')
BASELINE = 'experiments/sim-data/verification.json'


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                       allow_nan=False)+'\n').encode('utf8')


def stamp(value):
    return sha256(encoded(value)).hexdigest()


def configuration(profile=None, hz=10):
    """Pin the actual model and runner. Do not silently switch between profiles."""
    if type(hz) is not int or hz not in RATES:
        raise ValueError('use 4, 10 or 20 ticks per second')
    rules = Rules.load(profile)
    audit_sha = None
    if profile is not None:
        source = Path(profile)
        audit_bytes = source.with_suffix('.audit.json').read_bytes()
        audit = json.loads(audit_bytes)
        required = dict(schema='sim.profile.audit.v1', mode='overlay', age=3,
                        build=cal.protocol()['build'], calibrated=False, civilization_effects=False,
                        source_sha256=json.loads((ROOT/BASELINE).read_bytes())['rules_sha256'],
                        reference_sha256=stamp(json.loads((ROOT/'sim/reference.json').read_bytes())),
                        fingerprint=rules.fingerprint, rules_sha256=sha256(source.read_bytes()).hexdigest())
        if any(audit.get(k) != v for k, v in required.items()):
            raise ValueError('expected a matching uncalibrated castle-age profile and audit')
        audit_sha = sha256(audit_bytes).hexdigest()
    code = {p: sha256((ROOT/p).read_text(encoding='utf8').encode()).hexdigest() for p in CODE}
    return rules, dict(schema='lure.runner.v1', protocol=cal.STAMP, hz=hz, source='sim',
                       profile='overlay' if profile else 'reference', profile_audit=audit_sha,
                       rules=rules.fingerprint, civilization_effects=False, calibrated=False, code=code)


@dataclass(frozen=True)
class Scene:
    key: str
    domain: str
    condition: str
    seed: int
    size: tuple
    water_y: int | None
    pursuer: tuple
    bait: tuple
    guard: tuple | None
    goal: tuple
    fallback: tuple
    delay_ms: int
    garrison: int
    pilot: bool
    seconds: int = 60


def pilot_scene(row):
    if row not in cal.plan():
        raise ValueError('this runner only accepts original simulation pilot rows')
    key = '-'.join((row['family'], row['fire'], row['direction']))
    return Scene(key, row['domain'], row['fire'], int(row['seed']), **cal.layout(row),
                 pilot=True, seconds=int(row['limit_ms'])//1000)


def diagnostic_scene(domain, condition):
    """Independent map, origin, distances and seeds. Never reuse a calibration row."""
    if domain not in ('land', 'sea') or condition not in DIAGNOSTICS:
        raise ValueError('unknown diagnostic scene')
    sea = domain == 'sea'
    lane = 22.5 if sea else 20.5
    guard = None if condition == 'empty' else (33, 17 if sea else 18)
    return Scene('probe-'+domain+'-'+condition, domain, condition, 909002 if sea else 909001,
                 (56, 40), 20 if sea else None, (17.5 if sea else 19.5, lane),
                 (24 if sea else 22.5, lane), guard, (33, lane), (8, lane),
                 1000 if sea else 0, 8 if guard and not sea else 0, False)


@dataclass(frozen=True)
class Start:
    scene: Scene
    snapshot: World
    checksum: str
    actor: int
    bait: int
    defense: int | None
    partner: int | None


def issue(world, owner, order):
    if world.issue({owner: [order]})[0][2]:
        raise ValueError('simulator rejected a scripted intervention')


def prepare(scene, rules, hz=10):
    kinds = cal.protocol()['domains'][scene.domain]
    prep = 0 if scene.pilot else PREPARE_S
    world = World(Grid.plain(*scene.size, water_y=scene.water_y), [Slot(1, age=3), Slot(2, age=3)],
                  seed=scene.seed, rules=rules, hz=hz, limit_s=scene.seconds+prep)
    # Spawn the lure before the defense to keep visible object identifiers equal.
    bait = world.spawn(2, kinds['bait'], scene.bait)
    defense = partner = None
    if scene.guard:
        defense = world.spawn(2, kinds['defense'], scene.guard, garrison=scene.garrison)
    if not scene.pilot:
        # The wingman can observe the building before returning. Never inject enemy memory.
        rally = (scene.fallback[0], scene.fallback[1]+1.25)
        origin = rally
        if scene.condition == 'scouted':
            origin = (33, 20.5) if scene.domain == 'sea' else (30.5, 19)
        partner = world.spawn(1, kinds['pursuer'], origin)
        if defense:
            issue(world, 2, Order(defense, 'idle'))
        issue(world, 1, Order(partner, 'move', point=rally))
        world.advance(until=prep)
        if dist(world.units[partner].pos, rally) > 1e-6 or world.counts['fire']:
            raise ValueError('invalid reconnaissance setup')
        if defense:
            issue(world, 2, Order(defense, 'guard'))
    actor = world.spawn(1, kinds['pursuer'], scene.pursuer)
    if world.contact_id(1, bait) not in {u.id for u in world.observe(1).visible}:
        raise ValueError('bait not visible at the decision point')
    return Start(scene, world.snapshot(), world.checksum(), actor, bait, defense, partner)


def recall(view: View, actor, target, initial_hp):
    """Only the pursuer's own observation can trigger a recall. No referee state."""
    me = next((u for u in view.own if u.id == actor), None)
    if not me:
        return None
    if any(u.kind in ('castle', 'town_center') for u in view.visible):
        return 'seen'
    if any(u.kind in ('castle', 'town_center') for u in view.memory):
        return 'remembered'
    if me.hp < initial_hp:
        return 'damage'
    if all(u.id != target for u in view.visible):
        return 'lost_contact'
    return None


def observe(start, world, view, ms):
    """Referee measurements only. A death inside range is not a successful exit."""
    actor = world.units.get(start.actor)
    bait = world.units.get(start.bait)
    defense = world.units.get(start.defense)
    partner = world.units.get(start.partner)
    inside = bool(actor and defense and can_fire(defense, actor, world.spec(defense), world.spec(actor)))
    together = bool(actor and partner and actor.order.verb == 'idle'
                    and dist(actor.pos, start.scene.fallback) <= .2 and dist(actor.pos, partner.pos) <= 1.5)
    return dict(ms=ms, actor=actor.pos if actor else None, bait=bait.pos if bait else None,
                hp=actor.hp if actor else 0, bait_hp=bait.hp if bait else 0, inside=inside,
                seen=any(u.id == world.contact_id(1, start.defense) for u in view.visible),
                remembered=any(u.id == world.contact_id(1, start.defense) for u in view.memory), together=together)


def measurements(start, events, frames, recall_ms, reason):
    dt = 1000//start.snapshot.hz

    def first(kind, actor, **attrs):
        for event in events:
            if (event['event'] == kind and event['actor'] == actor and event.get('damage', 1) > 0
                    and all(event.get(k) == v for k, v in attrs.items())):
                return (event['tick']-start.snapshot.tick)*dt

    def loss(key):
        return floor(10000*(frames[0][key]-frames[-1][key])/frames[0][key]+.5)

    actor, bait, guard = start.actor, start.bait, start.defense
    died = first('death', actor)
    killed = 'none' if died is None else (
        'defense' if first('death', actor, source=guard) is not None else 'unknown')
    arrows = [e for e in events if e['event'] == 'damage' and e['target'] == actor
              and e['actor'] == guard and e['damage'] > 0]
    arrow_loss = sum(e['damage'] for e in arrows)
    if arrow_loss != frames[0]['hp'] - frames[-1]['hp']:
        raise ValueError('unexpected source of pursuer damage')
    entry = next((f['ms'] for f in frames if f['inside']), None)
    exit_ms = next((b['ms'] for a, b in zip(frames, frames[1:])
                    if a['inside'] and not b['inside'] and b['hp']), None)
    held_since = regroup = None
    for f in frames:
        if not f['together']:
            held_since = None
        elif held_since is None:
            held_since = f['ms']
        elif f['ms']-held_since >= 1000:
            regroup = f['ms']
            break
    return dict(ack_ms=first('accepted', actor), start_ms=first('start', actor),
                hit_ms=first('damage', actor, target=bait), entry_ms=entry, exit_ms=exit_ms,
                exposure_ms=dt*sum(f['inside'] for f in frames[:-1]),
                own_loss_bp=loss('hp'), bait_loss_bp=loss('bait_hp'), killed_by=killed,
                seen_ms=next((f['ms'] for f in frames if f['seen']), None),
                prior_sight=frames[0]['remembered'], fire_ms=first('fire', actor, target=bait),
                defense_fire_ms=first('fire', guard, target=actor),
                damage_ms=first('damage', guard, target=actor), hits=len(arrows),
                loss_hp=arrow_loss, death_ms=died, bait_death_ms=first('death', bait),
                recall_ms=recall_ms, trigger=reason, turn_ms=first('start', actor, verb='move'),
                regroup_ms=regroup)


def branch(start, action):
    scene = start.scene
    if action not in (cal.ACTIONS if scene.pilot else ('chase', 'recall')):
        raise ValueError('action outside this experiment')
    world = start.snapshot.fork()
    if world.checksum() != start.checksum:
        raise ValueError('initial state changed')
    frames = []
    reason = None
    recall_ms = None
    initial_hp = world.units[start.actor].hp
    target = world.contact_id(1, start.bait)
    while True:
        ms = (world.tick-start.snapshot.tick)*(1000//world.hz)
        view = world.observe(1)
        frames.append(observe(start, world, view, ms))
        if world.outcome:
            break
        if action == 'recall' and reason is None:
            reason = recall(view, start.actor, target, initial_hp)
            if reason:
                recall_ms = ms
        if ms == 0 or recall_ms == ms:
            command = (Order(start.actor, 'move', point=scene.fallback) if reason or action == 'retreat'
                       else Order(start.actor, 'attack', target))
            issue(world, 1, command)
        if ms == scene.delay_ms:
            issue(world, 2, Order(start.bait, 'move', point=scene.goal))
        world.step()
    if ms != scene.seconds*1000 or start.snapshot.checksum() != start.checksum:
        raise ValueError('truncated trial or branch alias')
    events = world.events[len(start.snapshot.events):]
    data = measurements(start, events, frames, recall_ms, reason)
    return dict(scene=asdict(scene), action=action, initial=start.checksum, final=world.checksum(),
                start_tick=start.snapshot.tick, setup=start.snapshot.events, events=events,
                frames=frames, metrics=data)


def record(row, runner, trace, metrics):
    """Do not change the frozen ledger to accommodate shots fired before movement."""
    if row not in cal.plan():
        raise ValueError('only original pilot simulation observations are allowed')
    hit, start = metrics['hit_ms'], metrics['start_ms']
    if start is None or (hit is not None and hit < start):
        return dict(row, runner=runner, sim_trace=trace, status='unobserved' if start is None else 'unsupported')
    return cal.result(row, runner=runner, trace=trace, **{k: metrics[k] for k in cal.DETAIL})


def run(folder, profile=None, hz=10, *, verify=False):
    rules, config = configuration(profile, hz)
    runner = stamp(config)
    folder = Path(folder)
    if not verify:
        folder.mkdir(exist_ok=False, parents=True)
        (folder/'traces').mkdir()

    def write(path, body):
        dest = folder/path
        if verify:
            if dest.read_bytes() != body:
                raise ValueError('replay diverged at '+path)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as handle:
                handle.write(body)
        return sha256(body).hexdigest()

    def save(path, data, *, pretty=False):
        body = ((json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
                if pretty else encoded(data))
        return write(path, body)

    def simulate(start, action, trial=None, extra_config=None):
        data = branch(start, action)
        prefix = '' if extra_config is None else str(extra_config['hz'])+'hz-'
        version = runner if extra_config is None else stamp(extra_config)
        path = 'traces/'+prefix+start.scene.key+'-'+action+'.json'
        fingerprint = save(path, dict(data, runner=version, trial=trial))
        return data['metrics'], fingerprint

    save('runner.json', config)
    # Keep the exact adapter, simulator sources, protocol and selected rules with the
    # local evidence even if the working tree has not yet been committed.
    for path, expected in config['code'].items():
        if write('source/'+path, (ROOT/path).read_text(encoding='utf8').encode()) != expected:
            raise ValueError('source changed while preparing trial')
    if write('source/experiments/sim-calibration/protocol-v1.json',
             cal.PROTOCOL.read_text(encoding='utf8').encode()) != config['protocol']:
        raise ValueError('protocol changed while preparing trial')
    if profile is not None:
        write('source/'+BASELINE, (ROOT/BASELINE).read_text(encoding='utf8').encode())
        write('source/profile/castle.rules.json', Path(profile).read_bytes())
        write('source/profile/castle.rules.audit.json', Path(profile).with_suffix('.audit.json').read_bytes())
    rows, exceptions = [], {}
    plan = cal.plan()
    for _, pair in groupby(plan, key=lambda r: (r['family'], r['fire'], r['direction'])):
        left, right = pair
        scene = pilot_scene(left)
        if scene != pilot_scene(right):
            raise ValueError('different initial conditions')
        start = prepare(scene, rules, hz)
        for row in (left, right):
            metrics, trace = simulate(start, row['action'], row['run'])
            filled = record(row, runner, trace, metrics)
            rows.append(filled)
            if filled['status'] != 'ok':
                exceptions[row['run']] = dict(status=filled['status'], start_ms=metrics['start_ms'],
                                               fire_ms=metrics['fire_ms'], hit_ms=metrics['hit_ms'])
        if len(rows) == 4:
            cal.check(rows+plan[4:])
            if any(r['status'] != 'ok' or r['ack_ms'] == '?' or
                   (r['action'] == 'chase' and '-' in (r['hit_ms'], r['entry_ms'])) for r in rows):
                raise ValueError('first mirrored pair did not establish pilot timing')
    sheet = folder/'pilot.csv'
    if not verify:
        cal.create(sheet, rows)
    if cal.read(sheet) != rows:
        raise ValueError('pilot sheet mismatch')
    checks = cal.check(rows)
    probes = {}
    for domain in ('land', 'sea'):
        for condition in DIAGNOSTICS:
            start = prepare(diagnostic_scene(domain, condition), rules, hz)
            for action in ('chase', 'recall'):
                metrics, trace = simulate(start, action)
                probes[f'{domain}/{condition}/{action}'] = dict(trace=trace, **metrics)

    # Vary the integration step on exploratory scenes only. Keep other clocks out of the pilot.
    sensitivity = {}
    for rate in RATES:
        if rate == hz:
            continue
        alternate = dict(config, hz=rate)
        version = save(f'runner-{rate}.json', alternate)
        for domain in ('land', 'sea'):
            for condition in ('empty', 'hidden'):
                start = prepare(diagnostic_scene(domain, condition), rules, rate)
                metrics, trace = simulate(start, 'recall', extra_config=alternate)
                keys = ('trigger', 'recall_ms', 'seen_ms', 'damage_ms', 'exit_ms', 'loss_hp', 'regroup_ms')
                sensitivity[f'{rate}/{domain}/{condition}'] = dict(
                    runner=version, trace=trace, **{k: metrics[k] for k in keys})

    if configuration(profile, hz)[1] != config:
        raise ValueError('runner or rules changed during the experiment')
    summary = dict(schema='lure.report.v1', source='sim', hz=hz, profile=config['profile'],
                   rules=config['rules'], runner=runner, calibrated=False, native_trials=0,
                   pilot=checks, pilot_lf_sha256=sha256(sheet.read_text(encoding='utf-8-sig').encode()).hexdigest(),
                   timing_exceptions=exceptions, exploratory=probes, sensitivity=sensitivity)
    save('summary.json', summary, pretty=True)
    return summary


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('--rules', type=Path, help='castle-age overlay with its .audit.json companion')
    cli.add_argument('--hz', type=int, choices=RATES, default=10)
    cli.add_argument('--verify', action='store_true', help='recompute and verify without writing')
    args = cli.parse_args(argv)
    try:
        report = run(args.directory, args.rules, args.hz, verify=args.verify)
        print(json.dumps(dict(report, exploratory=len(report['exploratory']),
                              sensitivity=len(report['sensitivity'])), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
