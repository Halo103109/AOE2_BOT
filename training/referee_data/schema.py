"""Frozen field list of the aoe2.referee packages and the checks every stored row must pass.

A name states what is measured and its unit is in UNITS. Nothing is scaled. A value whose
mask is 0 is a placeholder and carries no information, including the stored 0.0.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from math import isfinite

from training.loop import engines, sim_evidence as bridge
from training.loop.protocol import digest, require

SCHEMA, SCHEMA_V2, SCHEMA_V3 = 'aoe2.referee.v1', 'aoe2.referee.v2', 'aoe2.referee.v3'
GRID = 12
MINUTE_S = 60
WINDOWS_S = (60, 300, 600)
# Recorded steps need not land exactly on the start of a window. The change is divided by the
# real elapsed time. Beyond this much extra time it is no longer the named window.
WINDOW_SLACK_S = 30
RESOURCES = ('food', 'wood', 'gold', 'stone')
OUTCOMES = ('win', 'draw', 'loss', 'unresolved', 'invalid')
SPLITS = ('train', 'dev', 'calibration')
SEALED = 'test'  # only ever alone in its own package, see registry.py

UNIT_CLASSES = ('worker', 'military', 'siege')
STRUCTURES = ('town_center', 'production', 'defense')
ARMY_GROUPS = ('infantry', 'archer', 'skirmisher', 'cavalry')
# feature suffix -> reason in the engine's own resource ledger (Player.totals)
LEDGER = dict(collected='collected', delivered='delivered', paid='spent', refunded='refund',
              interrupted='interrupted', cargo_lost='lost', trade_in='trade_in', trade_out='trade_out')
PURPOSES = ('worker', 'military', 'siege', 'other_unit', 'building', 'renewal', 'repair', 'research', 'age_up')
FINISHED = ('worker', 'military', 'siege', 'other_unit', 'building', 'renewal', 'research')
LOSSES = ('worker', 'military', 'siege', 'other_unit', 'building', 'site')


def _fields():
    """(name, unit, relative to the opponent, change over time)."""
    rows = [('clock.elapsed', 's', False, False), ('clock.remaining', 's', False, False)]

    def add(name, unit, *, relative=True, trend=True):
        rows.append((name, unit, relative, trend))
    for r in RESOURCES:
        add(f'stock.{r}', 'resource')
        add(f'carried.{r}', 'resource')
    for k in ('used', 'reserved', 'limit', 'cap'):
        add(f'population.{k}', 'count', trend=k != 'cap')
    add('age.current', 'age')
    add('age.advancing', 'flag', trend=False)
    add('age.remaining', 's', relative=False, trend=False)
    add('tech.completed', 'count')
    add('tech.in_progress', 'count')
    for k in UNIT_CLASSES:
        add(f'unit.{k}.count', 'count')
        add(f'unit.{k}.price', 'resource')
        add(f'unit.{k}.surviving_value', 'resource')
    for g in ARMY_GROUPS:
        add(f'army.{g}.count', 'count')
    for k in (*RESOURCES, 'building', 'idle'):
        add(f'work.{k}.count', 'count')
    for k in STRUCTURES:
        add(f'structure.{k}.count', 'count')
        add(f'structure.{k}.hp', 'hp')
        add(f'structure.{k}.hp_fraction', 'fraction')
    for k in ('field', 'dropoff'):
        add(f'structure.{k}.count', 'count')
    add('structure.all.price', 'resource')
    add('site.count', 'count')
    add('site.price', 'resource')
    for k in UNIT_CLASSES:
        add(f'queue.{k}.count', 'count')
    add('queue.price', 'resource')
    add('queue.idle_producers.count', 'count')
    add('asset.price', 'resource')
    for k in LEDGER:
        for r in RESOURCES:
            add(f'ledger.{k}.{r}', 'resource')
    for k in PURPOSES:
        add(f'paid_for.{k}', 'resource')
    for k in FINISHED:
        add(f'finished.{k}.count', 'count')
    for k in LOSSES:
        add(f'lost.{k}.count', 'count')
        add(f'lost.{k}.price', 'resource')
    add('lost.retired.price', 'resource')
    add('lost.removed.price', 'resource')
    add('damage_taken.unit', 'hp')
    add('damage_taken.structure', 'hp')
    for k in ('worker', 'military', 'base'):
        for axis in 'xy':
            add(f'position.{k}.{axis}', 'map_fraction', relative=False, trend=False)
    add('position.military.to_own_base', 'map_diagonal')
    add('position.military.to_enemy_base', 'map_diagonal')
    add('control.exclusive_cells', 'fraction')
    add('control.contested_cells', 'fraction', relative=False)
    add('control.exclusive_resources', 'fraction')
    return tuple(rows)


FIELDS = _fields()
NAMES = tuple(f[0] for f in FIELDS)
RELATIVE = tuple(f[0] for f in FIELDS if f[2])
TREND = tuple(f[0] for f in FIELDS if f[3])
TREND_RELATIVE = tuple(n for n in TREND if n in RELATIVE)
UNITS = {f[0]: f[1] for f in FIELDS}
FEATURE_NAMES = (*NAMES, *(f'relative.{n}' for n in RELATIVE),
                 *(name for w in WINDOWS_S for name in (*(f'per_s_{w}.{n}' for n in TREND),
                                                       *(f'per_s_{w}.relative.{n}' for n in TREND_RELATIVE))))

OWN_CHANNELS = ('worker.count', 'military.count', 'military.surviving_value', 'siege.surviving_value',
                'structure.count', 'town_center.count', 'production.count', 'defense.count',
                'dropoff.count', 'field.count')
TERRAIN_CHANNELS = ('terrain.land_fraction', 'terrain.elevation',
                    *(f'resource.{r}' for r in RESOURCES))
GRID_CHANNELS = OWN_CHANNELS+TERRAIN_CHANNELS

FEATURE_SCHEMA = 'aoe2.referee.features.v1/'+digest(dict(
    fields=FIELDS, features=FEATURE_NAMES, windows=WINDOWS_S, slack=WINDOW_SLACK_S,
    grid=[GRID, GRID_CHANNELS]))

GRID_LAYOUT = ('channel', 'row_y', 'column_x')
FRAME_KEYS = frozenset(('match_id', 'family', 'split', 'tick', 'hz', 'sample_reason', 'players', 'context'))
ROW_KEYS = frozenset(('side', 'values', 'mask', 'grid', 'grid_mask'))
LABEL_KEYS = frozenset(('match_id', 'perspective', 'outcome', 'reason', 'end_tick', 'evidence'))
CONTEXT_KEYS = frozenset(('map', 'rules', 'players'))
CONTEXT_MAP = frozenset(('width', 'height'))
CONTEXT_RULES = frozenset(('fingerprint', 'hz', 'limit_s', 'victory', 'at_time_limit'))
CONTEXT_PLAYER = frozenset(('side', 'civ', 'age', 'stock', 'population_cap', 'techs', 'controller'))
CONTEXT_CONTROLLER = frozenset(('type', 'version'))
CONTROLLERS = ('base', 'fixed', 'network', 'external', 'hold')
EVENTS = ('age_up', 'town_center_lost', 'production_lost', 'battle')
# What a reader may treat as input and what a masked number means. Everything else is bookkeeping.
INPUT_SCHEMA = 'aoe2.referee.inputs.v1/'+digest(dict(
    row=sorted(ROW_KEYS-{'side'}), context=dict(map=sorted(CONTEXT_MAP), rules=sorted(CONTEXT_RULES),
                                                player=sorted(CONTEXT_PLAYER-{'side'}),
                                                controller=sorted(CONTEXT_CONTROLLER)),
    grid_layout=GRID_LAYOUT, mask='0 is unknown and stores 0', order='players and context.players share one order'))


@dataclass(frozen=True)
class Profile:
    """One registered input contract. A package must match every field exactly."""
    feature_schema: str
    names: tuple
    units: dict
    channels: tuple
    engine: dict        # without the build, which only the pinned worker can compute
    rule: dict
    producer: str
    package: str = SCHEMA
    sources: dict | None = None     # the only {sim, loop, siege} build this profile accepts

    @property
    def build(self):
        """The build every recording must name, or None if the package has to say it."""
        return None if self.sources is None else digest(self.sources)

    @cached_property
    def windows(self):
        """(column, seconds) of every trend."""
        return tuple((i, int(n.split('.', 1)[0][6:])) for i, n in enumerate(self.names) if n.startswith('per_s_'))


V1 = Profile(FEATURE_SCHEMA, FEATURE_NAMES, UNITS, GRID_CHANNELS,
             dict(revision=bridge.ENGINE_REVISION, tree=bridge.ENGINE_TREE, kernel=bridge.ENGINE_KERNEL),
             dict(fingerprint=bridge.PUBLIC_RULES, label='public reference rules, uncalibrated'),
             'training.referee_data')
# The same features and inputs, measured on AOE2_sim a4d23fc2, for games of the joint reference stage.
# The producer of the games is part of the profile: any change to training/loop needs a new entry here,
# made on purpose. Nothing recorded, cached, packed or fitted under one version is valid under another.
PIN_V2 = dict(revision='a4d23fc2b0dedc8554fe3be6dbf282ea75a53897', tree='6feb0a1a4ed24ff812f8fc3b3f99e8919cc83108',
              kernel='4bd2dbd71eb9430a3c501b0579daf6962ea53a709383537038b7f7ad31e49ccb',
              build='af70ecef7f5b7257a35d444ec163c973d30ef88f92ed890021bd50a584b31aee',
              rules='f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4',
              openings='4a198f43079fcc739ce845bba6fbdfda3980a386b6aa1d224290b5c7171bc317')
V2 = Profile(FEATURE_SCHEMA, FEATURE_NAMES, UNITS, GRID_CHANNELS,
             {k: PIN_V2[k] for k in ('revision', 'tree', 'kernel')},
             dict(fingerprint=PIN_V2['rules'], label=V1.rule['label']), V1.producer, SCHEMA_V2,
             dict(sim=PIN_V2['build'], loop='fc0b8b75755b340b6633433c789dffaeb5f1662f281000b81e04c7f0fe521f1d',
                  siege='4ba780ecc6c358bfa01471aad82fd559b7e78d0224f1e670f94ed9b4b0290399'))
# The same games. training/loop now asks training/open_data before it plays or fits a preregistered study.
V3 = replace(V2, package=SCHEMA_V3, sources=dict(
    V2.sources, loop='5db6822165e4f44b3362489809be9270040c97fd9d8b23b8dcd4897e8d737069'))
# New simulator, same public rule fingerprint and loop. Keep a separate package,
# even if a particular recording happens to have the same session checksum.
PIN_V4 = dict(revision='4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc', tree='5e22ac0bd5fa5b735b93fa679ad80cd22309dd81',
              kernel='01390cbc0c3527c1006fb931146b1ec2c120f6c67010b38ab5fd136729092cb8',
              build='fb9fba1fc83c1ee3a88d091203d862cc628e59183c668095f5bb2ae6daacda1e',
              rules=bridge.PUBLIC_RULES, openings='22f95ae3af4ff0593fe0810fb4bd77abd8f39b7fd12641e73095b6715dd166a2')
V4 = replace(V3, package='aoe2.referee.v4', engine={k: PIN_V4[k] for k in V3.engine},
             sources=dict(V3.sources, sim=PIN_V4['build']))
PROFILES = dict(v1=V1, v2=V2, v3=V3, v4=V4)


def version_for(pin, build=None):
    """The profile version for the engine a frozen plan names and the build that recorded it.

    Frozen checks the returned profile's build as well. Never select a profile by build across engines.
    """
    if pin is None or pin == engines.ORIGINAL:
        return 'v1'
    if pin == PIN_V4:
        return 'v4'
    bridge.need(pin == PIN_V2, 'engine_not_registered', 'BLOCKED')
    return 'v2' if build == V2.build else 'v3'


def number(v):
    return type(v) in (int, float) and isfinite(v)


def _masked(values, mask, size, what):
    require(isinstance(values, list) and isinstance(mask, list) and len(values) == len(mask) == size, f'{what} shape')
    require(all(map(number, values)), f'{what} is not finite')
    require(all(type(m) is int and m in (0, 1) for m in mask), f'{what} mask')
    require(all(m or v == 0 for v, m in zip(values, mask)), f'{what} hides a value behind its mask')


def _reason(text):
    """'opening', 'minute' or 'event_before:battle'. Several reasons for one state use '+'."""
    parts = text.split('+') if isinstance(text, str) else ()
    known = {'opening', 'minute', *(f'event_{side}:{e}' for side in ('before', 'after') for e in EVENTS)}
    return bool(parts) and list(parts) == sorted(set(parts)) and set(parts) <= known


def check_context(context, sides):
    require(isinstance(context, dict) and set(context) == CONTEXT_KEYS and set(context['map']) == CONTEXT_MAP
            and set(context['rules']) == CONTEXT_RULES, 'unknown context field')
    limit = context['rules']['limit_s']
    require(number(limit) and limit > 0, 'invalid time limit')
    require([p['side'] for p in context['players']] == sides, 'context order differs from the rows')
    for p in context['players']:
        require(set(p) == CONTEXT_PLAYER and set(p['controller']) == CONTEXT_CONTROLLER
                and p['controller']['type'] in CONTROLLERS, 'unknown context field')


def check_frame(frame, profile=V1):
    require(isinstance(frame, dict) and set(frame) == FRAME_KEYS, 'unknown frame field')
    tick, hz = frame['tick'], frame['hz']
    require(type(tick) is int and tick >= 0 and type(hz) is int and hz > 0, 'invalid frame clock')
    require(frame['split'] in (*SPLITS, SEALED), 'unknown partition')
    require(_reason(frame['sample_reason']), 'unknown sample reason')
    rows = frame['players']
    require(isinstance(rows, list) and len(rows) == 2 and all(isinstance(r, dict) and set(r) == ROW_KEYS for r in rows)
            and all(type(r['side']) is int for r in rows) and rows[0]['side'] != rows[1]['side'],
            'need one row for each of two players')
    for r in rows:
        _masked(r['values'], r['mask'], len(profile.names), 'feature row')
        for i, seconds in profile.windows:
            require(not r['mask'][i] or tick >= seconds*hz,
                    f'trend claims more past than the match has: {profile.names[i]}')
        require(len(r['grid']) == len(r['grid_mask']) == len(profile.channels), 'grid channels')
        for plane, seen in zip(r['grid'], r['grid_mask']):
            require(len(plane) == len(seen) == GRID, 'grid rows')
            for line, known in zip(plane, seen):
                _masked(line, known, GRID, 'grid')
    check_context(frame['context'], [r['side'] for r in rows])
    require(frame['context']['rules']['hz'] == hz, 'frame and rules disagree about the clock')


def swapped(frame):
    """The same state with both players in the other order. Nothing else changes."""
    context = dict(frame['context'], players=frame['context']['players'][::-1])
    return dict(frame, players=frame['players'][::-1], context=context)
