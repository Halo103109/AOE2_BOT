"""Rebuild recordings on the pinned engine and turn them into package rows.

The parent process checks the external checkout, starts an isolated worker, checks the
checkout again and only then publishes. The worker replays each Runner snapshot, which
compares every step, both controllers' memories, all receipts and the final session.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess
import sys

from training.loop import sim_evidence as bridge
from training.loop.protocol import digest, encode, fingerprint, require, unseal
from training.loop.sim_evidence import Refused, need
from training.loop.splits import RESERVED_SEEDS, partition

from . import package, registry as studies, schema, tasks
from .outcome import ending, outcomes
from .sampling import Tap

REQUEST = 'aoe2.referee.export-request.v1'
REPORT = 'aoe2.referee.export-report.v1'
ITEM = {'recording', 'sha256', 'family'}
MAX_ITEMS = 4096
MAX_BYTES = 512*1024*1024
BUILTIN = ('base', 'fixed', 'hold')
UNSUPPORTED_SYSTEMS = frozenset(('relations', 'aid', 'objectives'))


# --- request ---

def request(raw, base):
    """The trusted host names each recording, its digest and its family.

    A request is open or sealed as a whole. 'seal' is the id of the study registry that guards test games.
    Real sealed games also carry their frozen 'schedule', and each item names its task in it.
    'version' names the registered profile of the recordings. Without it they belong to v1.
    """
    need(type(raw) is dict and set(raw)-{'seal', 'schedule', 'version'} == {'schema', 'salt', 'fixture', 'items'}
         and raw['schema'] == REQUEST
         and fingerprint(raw.get('seal', '0'*64)) and bridge._nonempty(raw['salt'])
         and type(raw['fixture']) is bool, 'invalid_host_request')
    need(type(raw['items']) is list and 1 <= len(raw['items']) <= MAX_ITEMS, 'invalid_host_request')
    version, plan = raw.get('version', 'v1'), raw.get('schedule')
    need(version in schema.PROFILES and raw.get('version') != 'v1', 'unknown_profile_version')
    need('schedule' not in raw or ('seal' in raw and not raw['fixture'] and type(plan) is dict), 'invalid_host_request')
    items, known = [], ITEM if plan is None else ITEM | {'task'}
    for item in raw['items']:
        need(type(item) is dict and set(item) == known and bridge._nonempty(item['family'])
             and bridge._nonempty(item['recording']) and fingerprint(item['sha256']), 'invalid_host_item')
        # Decided from the declaration alone. A sealed recording is never opened, hashed or listed.
        hidden = partition(item['family'], raw['salt']) == schema.SEALED
        need('seal' in raw or not hidden, 'sealed_test_partition', 'BLOCKED')
        need(hidden or 'seal' not in raw, 'open_family_in_sealed_request')
        items.append(dict(item, recording=str((Path(base)/item['recording']).absolute())))
    need(len({i['sha256'] for i in items}) == len(items), 'duplicate_recording')
    if plan is not None:
        try:
            tasks.assigned(items, plan)
        except (KeyError, TypeError) as exc:
            raise Refused('invalid_sealed_schedule') from exc
        need(plan['salt'] == raw['salt'] and schema.PROFILES[version].build in (None, plan.get('engine')),
             'sealed_task_mismatch', 'MISMATCH')
    return dict(raw, items=items, seal=raw.get('seal'), schedule=plan, version=version)


def declared(body):
    """Family and recording of each game, as in the manifest that the export would write."""
    return sorted([i['family'], i['sha256']] for i in body['items'])


def assignments(body):
    """[recording, task] of each sealed game, or None for a request without a schedule."""
    return None if body['schedule'] is None else sorted([i['sha256'], i['task']] for i in body['items'])


def authorized(body, registry):
    """Real test games stay closed until a frozen selection holds a receipt for exactly these games."""
    if body['seal'] is None or body['fixture']:
        return
    need(registry is not None, 'sealed_test_partition', 'BLOCKED')
    try:
        study = studies.Registry(registry)
        ok = study.id == body['seal'] and study.covers(
            body['salt'], declared(body), assignments(body), body['schedule'] and digest(body['schedule']))
    except studies.Older as exc:
        raise Refused('older_receipt_without_frozen_schedule', 'BLOCKED') from exc
    except (OSError, ValueError, KeyError) as exc:
        raise Refused('invalid_study_registry', 'BLOCKED') from exc
    need(ok, 'sealed_test_partition', 'BLOCKED')


def load(path, sha256):
    """A sealed Runner snapshot, alone or inside the evidence document of a recorded game."""
    path = Path(path)
    need(path.is_file(), 'recording_missing', 'BLOCKED')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as f:
        blob = f.read(MAX_BYTES+1)
    need(len(blob) <= MAX_BYTES, 'recording_too_large', 'BLOCKED')
    try:
        document = json.loads(blob)
        body = unseal(document)
        snapshot = body['snapshot'] if 'snapshot' in body else document
        unseal(snapshot, sha256)
    except (ValueError, KeyError, TypeError):
        raise Refused('recording_digest_mismatch', 'MISMATCH') from None
    return snapshot


# --- one game ---

def controller_version(config, strategy):
    """The frozen continuation policy. Sampling streams are per game and are left out."""
    kept = {k: v for k, v in config.items() if k not in ('stream', 'diagnostic')}
    return digest(dict(controller=kept, strategy=strategy))


def supported(body, *, family, salt, engine, fixture, bindings=None):
    """Refuse everything this format does not cover before any replay starts."""
    spec, players = json.loads(body['specification']), body['players']
    need(body['family'] == family and body['salt'] == salt, 'family_or_salt_mismatch', 'MISMATCH')
    need(type(spec['seed']) is int and spec['seed'] not in RESERVED_SEEDS, 'reserved_opening', 'BLOCKED')
    need(body['engine'] == engine, 'original_engine_required', 'MISMATCH')
    need(body['source'] == ('synthetic' if fixture else 'sim'), 'wrong_source')
    need(not any(c.get('diagnostic') for c in players.values()), 'diagnostic_controller')
    need(len(players) == 2, 'two_players_required')
    config = spec['config']
    if spec['mode'] == 'match':
        need(config.get('terrain', 'open') == 'open', 'land_map_required')
    else:
        need(fixture and spec['mode'] == 'scenario', 'public_match_required')
    unbound = [c for c in players.values() if c['kind'] not in BUILTIN or 'bottom' in c]
    need(not unbound or bindings, 'controller_binding_required', 'BLOCKED')
    return spec


def check_world(world):
    slots = [p.slot for p in world.players.values()]
    need(len(slots) == 2 and slots[0].side != slots[1].side, 'two_opposing_players_required')
    need(not any('~' in row for row in world.grid.rows), 'land_map_required')
    need(world.victory in ('conquest', 'last_standing'), 'competitive_match_required')
    need(world.trace and world.tick == 0, 'complete_event_log_required')
    need(world.rules.fingerprint == bridge.PUBLIC_RULES, 'public_reference_rules_required', 'BLOCKED')
    if world.systems is not None:
        need(not UNSUPPORTED_SYSTEMS & set(world.systems.modules), 'unsupported_match_system')
        need(world.systems.endgame is None or world.systems.endgame.config['wonder'] is None,
             'unsupported_match_system')


def opening(world):
    """Identity of the starting position. Mirrors and exchanged seats give the same value."""
    width, height, seats = world.grid.width, world.grid.height, sorted(world.players)

    def view(flip_x, flip_y, order):
        def at(x, y):
            return [round(width-x if flip_x else x, 6), round(height-y if flip_y else y, 6)]

        def tiles(rows):
            lines = [list(row)[::-1] if flip_x else list(row) for row in rows]
            return lines[::-1] if flip_y else lines
        units = [[order.index(u.owner), u.kind, *at(u.x, u.y), u.hp, u.builders_needed] for u in world.units.values()]
        nodes = [[n.kind, *at(*n.pos), n.amount] for n in world.nodes.values()]
        slots = [world.players[k].slot for k in order]
        return digest([tiles(world.grid.rows), tiles(world.grid.heights), sorted(units), sorted(nodes),
                       [[s.civ, s.age, s.cap, list(s.stock), sorted(s.techs)] for s in slots]])
    return min(view(x, y, order) for x in (False, True) for y in (False, True) for order in (seats, seats[::-1]))


def context(world, body, spec):
    """Facts both players' settings fix before the first step. No seed, name or recording identity."""
    endgame = world.systems.endgame if world.systems else None
    strategies = spec['config'].get('strategies') or ()
    players = []
    for i, k in enumerate(sorted(world.players)):
        slot, config = world.players[k].slot, body['players'][str(k)]
        players.append(dict(
            side=k, civ=slot.civ, age=slot.age, stock=list(slot.stock), population_cap=slot.cap,
            techs=sorted(slot.techs),
            controller=dict(type=config['kind'],
                            version=controller_version(config, strategies[i] if strategies else None))))
    return dict(map=dict(width=world.grid.width, height=world.grid.height), players=players,
                rules=dict(fingerprint=world.rules.fingerprint, hz=world.hz, limit_s=world.limit/world.hz,
                           # The endgame module may override the world's mode, and it names the natural ending.
                           victory=endgame.mode(world) if endgame else world.victory,
                           at_time_limit=endgame.config['time']['tiebreak'] if endgame else 'timeout'))


def recorder(tap):
    """The ordinary Runner plus a read-only look at each finished step. No step is changed."""
    from training.loop.runner import Runner

    class Recorder(Runner):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            check_world(self.session._world)
            tap.opening = opening(self.session._world)
            tap.start(self)

        def step(self, forced=None, *, ticks=None):
            result = super().step(forced, ticks=ticks)
            tap.step(self, bool(forced))
            return result
    return Recorder


def collect(run, tap, snapshot):
    """Package rows of one finished or truncated run."""
    from sim import accounting
    body, world = unseal(snapshot), run.session._world
    need(accounting.summarize(world, partial=True)['reconciliation']['ok'], 'accounting_mismatch', 'MISMATCH')
    spec = json.loads(body['specification'])
    end, sides = ending(world), sorted(world.players)
    fixed = context(world, body, spec)
    key = dict(match_id=run.branch, family=run.family, split=run.partition)
    frames, events, missed = tap.finish()
    evidence = dict(status=end['status'], winners=end['winners'], engine_reason=end['reason'],
                    session=run.session.checksum, world=world.checksum())
    labels = [dict(match_id=run.branch, perspective=k, outcome=result, reason=reason, end_tick=world.tick,
                   evidence=evidence) for k, (result, reason) in sorted(outcomes(end, sides).items())]
    match = dict(key, seed=run.seed, source=run.source, recording=snapshot['sha256'], session=run.session.checksum,
                 world=world.checksum(), opening=tap.opening, engine=run.engine, intervened=run.intervened,
                 missed_minutes=missed, end_tick=world.tick)
    return dict(match=match, labels=labels, events=[dict(match_id=run.branch, **e) for e in events],
                frames=[dict(key, hz=world.hz, context=fixed, **f) for f in frames])


def extract(snapshot, *, family, salt, engine, fixture=False, bindings=None):
    """Replay one snapshot strictly. A trusted in-process host may bind its own pinned policies."""
    body = unseal(snapshot)
    supported(body, family=family, salt=salt, engine=engine, fixture=fixture, bindings=bindings)
    tap = Tap()
    try:
        run = recorder(tap).restore(snapshot, bindings, expected=snapshot['sha256'], engine=engine)
    except Refused:
        raise
    except (ValueError, AssertionError) as exc:
        raise Refused('replay_diverged: '+str(exc)[:200], 'MISMATCH') from exc
    return collect(run, tap, snapshot)


# --- worker, inside the isolated process ---

def identities(version='v1'):
    """Check what is really imported. Returns the build that every recording must name."""
    profile = schema.PROFILES[version]
    import sim
    from tools import rl_training_eligibility as rl
    from training.loop import pool
    engine = Path(sys.argv[1])
    need(Path(sim.__file__).resolve() == engine/'sim/__init__.py'
         and Path(rl.__file__).resolve() == engine/'tools/rl_training_eligibility.py',
         'verifier_import_collision', 'BLOCKED')
    need(rl.engine_fingerprint() == profile.engine['kernel'], 'verifier_kernel_mismatch', 'BLOCKED')
    need(sim.Rules.load().fingerprint == profile.rule['fingerprint'], 'public_rules_mismatch', 'BLOCKED')
    build = pool.build_id()
    need(profile.sources in (None, build), 'producer_not_registered', 'BLOCKED')
    return digest(build)


def described(contexts, build, version='v1'):
    """Manifest identities shared by all games, and the controllers in their fixed contexts."""
    from training.loop.runner import VERSION
    profile = schema.PROFILES[version]
    seen = {p['controller']['version']: p['controller']['type'] for c in contexts for p in c['players']}
    return dict(
        profile=profile, engine=dict(profile.engine, build=build), rule=profile.rule,
        controller=dict(runner=VERSION, versions=[dict(version=v, type=t) for v, t in sorted(seen.items())]))


def _is_planned(snapshot, wanted):
    """After the authorization, the real recording must be exactly the task it was declared for."""
    try:
        tasks.check(snapshot['body'], wanted)
    except (ValueError, KeyError, TypeError) as exc:
        raise Refused('sealed_identity_mismatch: '+str(exc)[:200], 'MISMATCH') from exc


def _export(body, folder):
    build = identities(body['version'])
    results, planned = [], tasks.scheduled(body['schedule']) if body['schedule'] else {}
    for index, item in enumerate(body['items']):
        try:
            snapshot = load(item['recording'], item['sha256'])
            if planned:
                _is_planned(snapshot, planned[item['task']]['expected'])
            results.append(extract(snapshot, family=item['family'], salt=body['salt'], engine=build,
                                   fixture=body['fixture']))
        except Refused as exc:
            raise Refused(f'item_{index}/{exc.reason}', exc.status) from exc
    summary = package.write(folder, results, purpose='fixture' if body['fixture'] else 'data', salt=body['salt'],
                            seal=body['seal'],
                            **described((f['context'] for r in results for f in r['frames'][:1]), build,
                                        body['version']))
    if body['seal'] is not None:
        return dict(summary=summary)    # events and endings of a sealed game stay inside the package
    return dict(summary=summary, events=dict(Counter(e['event'] for r in results for e in r['events'])))


def _worker():
    job = json.load(sys.stdin)
    version = job['version']
    try:
        if job['task'] == 'export':
            reply = dict(ok=_export(job['request'], Path(job['folder'])))
        elif job['task'] == 'measure':
            from . import batches
            reply = dict(ok=batches.replay_batch(job))
        elif job['task'] == 'configs':
            identities(version)
            reply = dict(ok=tasks.engine_forms(job['games'], job['book']))
        elif job['task'] == 'pilot':
            from . import pilot
            reply = dict(ok=pilot.record(Path(job['folder']), identities(version), version=version))
        else:
            from . import acceptance
            reply = dict(ok=acceptance.record(Path(job['folder']), identities(version), long=job['long']))
    except Refused as exc:
        reply = dict(refused=[exc.reason, exc.status])
    except ValueError as exc:
        reply = dict(refused=['invalid_package: '+str(exc)[:200], 'INVALID'])
    sys.stdout.write(json.dumps(reply, ensure_ascii=True, allow_nan=False))


BOOT = ('import sys; engine, bot = sys.argv[1:3]; sys.path[:0] = [engine, bot]; '
        'from training.referee_data import replay; replay._worker()')


def checkout(engine, version='v1'):
    """The pristine clone of exactly the revision that this profile version names."""
    pin = schema.PROFILES[version].engine
    return bridge._engine(Path(engine), pin['revision'], pin['tree'])


def isolated(engine, job, *, timeout, version='v1'):
    """Run one job against the verified checkout and nothing else on the import path."""
    root = checkout(engine, version)
    done = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', BOOT, str(root), str(bridge.PROJECT)],
                          cwd=root, input=encode(dict(job, version=version)), capture_output=True, timeout=timeout,
                          check=False)
    if done.returncode:
        raise Refused('worker_failed: '+done.stderr.decode('utf8', 'replace')[-1500:], 'BLOCKED')
    reply = json.loads(done.stdout)
    if 'refused' in reply:
        raise Refused(*reply['refused'])
    checkout(root, version)
    return reply['ok']


def export(engine, raw, output, *, base=None, timeout=7200, registry=None, cache=None, **options):
    """Validate, replay, verify and publish one package. Returns a referee-side report.

    With a cache folder, open games are replayed a few at a time and a stopped export continues there.
    The package has the same bytes either way.
    """
    folder = None
    try:
        body = request(raw, Path.cwd() if base is None else base)
        authorized(body, registry)
        need(cache is None or body['seal'] is None, 'sealed_games_are_never_cached')
        output = Path(output).absolute()
        need(not bridge._under(output, Path(engine).absolute()), 'output_inside_engine')
        folder = package.staging(output)
        if cache is None:
            result = isolated(engine, dict(task='export', request=body, folder=str(folder)), timeout=timeout,
                              version=body['version'])
        else:
            from . import batches
            result = batches.export(engine, body, folder, batches.Cache(cache, body['version']), timeout=timeout,
                                    **options)
        # The parent reads the files again itself instead of trusting the worker's summary.
        require(package.verify(folder, staged=True) == result['summary'], 'package changed after the export')
        package.publish(folder, output)
        folder = None
        return dict(schema=REPORT, status='EXPORTED', output=str(output), **result)
    except Refused as exc:
        return dict(schema=REPORT, status=exc.status, reason=exc.reason)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        return dict(schema=REPORT, status='INVALID', reason=f'{type(exc).__name__}: {exc}'[:300])
    finally:
        if folder is not None:
            package.discard(folder)
