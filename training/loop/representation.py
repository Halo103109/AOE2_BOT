"""Public, versioned representation for policy and outcome learning.

A row is [numeric values, categorical strings]. Names, units and transforms
are part of the ABI. Keys are never inferred from dictionary iteration. Local
handles join records in the sensor only. No object ID is a numeric feature.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .observation import FIELDS
from .protocol import digest, require

VERSION = 'ab.loop.seat.v3'
GRID = 12
RESOURCES = ('food', 'wood', 'gold', 'stone')
LAGS = (1200, 600, 300, 120, 60, 30, 15, 0)  # seconds, in chronological order
MODULES = ('relations', 'exchange', 'harvest', 'construction', 'endgame', 'objectives',
           'battlefield', 'timing', 'auras', 'projectiles', 'volley')
CHANNELS = tuple("""
    land water impassable crossing approximate_own_sight
    own_workers own_army own_ships own_buildings own_forts own_wounded
    allies hostile_workers hostile_army hostile_ships hostile_buildings hostile_forts
    remembered_army remembered_buildings remembered_forts
    food wood gold stone stale_nodes objectives own_destinations
    friendly_fire_reach hostile_fire_reach
    own_docks hostile_docks own_barriers hostile_barriers remembered_barriers
    own_siege hostile_siege own_transports
    prior_sight prior_hostile_army prior_hostile_ships prior_own_army prior_own_ships prior_hostile_fire
    shore landing known_building_mask home_land_reach dock_sea_reach home_proximity dock_proximity
""".split())


@dataclass(frozen=True)
class Table:
    columns: tuple
    scales: tuple
    tags: tuple


def _table(fields, tags=''):
    """x:s means x / (abs(x) + s). No suffix denotes an already bounded value."""
    tokens = [x.split(':') for x in fields.split()]
    keys = tuple(t[0] for t in tokens)
    names = tuple(tags.split())
    require(len(set(keys+names)) == len(keys+names), 'repeated field name')
    return Table(keys, tuple(float(t[1]) if len(t) == 2 else 0. for t in tokens), names)


def _four(prefix, scale):
    return ' '.join(f'{prefix}_{k}:{scale}' for k in RESOURCES)


TABLES = {
    'context': _table(f"""
        seconds:1800 hz:4 age:2 population:100 housing:100 cap:200 spare:10
        population_reserved:10 pop_blocked cooling_units:5 active:4 allies:2 hostiles:2
        width:100 height:100 water_fraction has_tc has_army local_pressure:8
        injured:12 idle_workers:5 fishing:6 merchants:5 garrisoned:8
        farm_count:16 incomplete:6 buildings:30 busy_producers:8 free_producers:8
        queued:10 active_research:3 disabled_count:20 known_nodes:40
        visible_contacts:25 remembered_contacts:25 last_seen_s:60
        any_contact has_history elapsed_s:60 has_market has_objectives has_diplomacy
        teams_locked resign_pending transports:5 carried_relics:3 stored_relics:3
        {_four('bank',500)} {_four('net_per_s',5)} {_four('cargo',50)}
        {_four('workers',10)} {_four('known_supply',1500)} {_four('rate',1)}
        {_four('reserved',200)} {_four('cost_in_queue',300)}
        previous_issued:20 previous_overridden:10 previous_refused:5 previous_accepts:5
        new_units:5 cancel_requests:5 newly_in_contact:5
        own_missing:5 contacts_lost:5 previous_permitted
        decision_seconds:15 cadence_known has_truce
        module_relations module_exchange module_harvest module_construction module_endgame
        module_objectives module_battlefield module_timing module_auras module_projectiles module_volley
    """, 'civilization previous_line previous_stance authority map_type'),
    'history': _table('lag_s:300 '+' '.join(k for k in FIELDS if k != 'previous_action')+f"""
        {_four('workers',10)} {_four('flow',5)} {_four('supply',1500)}
        our_ports:4 their_ports:4 our_fleet:10 their_fleet:10 fishing:6
        transports:4 fleet_in_range:6 exposed_ports:3 hostile_troops_near_ports:6
        our_walls:10 their_walls:10 their_walls_remembered:10
        our_siege:4 their_siege:4 our_forts:5 their_forts:5
        our_hurt:12 their_hurt:12 finishing:6 troop_queue:8 research_queue:3
        our_army_cost:1500 their_army_cost:1500 observed_builders:5 has_transition
        added:5 missing:5 gained_contacts:5 lost_contacts:5 refused:5
    """, 'previous_line previous_stance'),
    'seats': _table("""
        self ally hostile active full_partner vision truce_s:60
        invitation_in invitation_out in_s:60 out_s:60 visible:20 remembered:20
        workers:12 combatants:20 naval:10 buildings:10 wounded:8 hp_seen:800
        last_seen_s:60 contacted center_x center_y home_distance:30
    """, 'incoming outgoing'),
    'entities': _table("""
        self ally hostile visible remembered age_s:60 finished
        x y hp:100 hp_ratio:1 wounded home_d:25 home_known
        delta_known delta_seconds:10 dx_per_s:1 dy_per_s:1 hp_delta_per_s:5
        mobile structure naval worker armed fortress sieging
        speed:1 sight:7 range:6 min_range:3 attack:10 reload_s:2 delay_s:1
        projectile_speed:6 accuracy shots:2 armor:4 shield:4 pierce
        pop:1 cost:100 build_s:40 max_hp:150 radius:1
        garrison_capacity:5 transport_capacity:5 used:5 inside
        is_builder job_count:3 carried:10 ready_s:2 private_known
        has_destination destination_x destination_y target_seen target_distance:12
        under_visible_fire:4 near_friendly_army:8 near_hostile_army:8
        owner_seen:20 owner_army:12 owner_forts:4 owner_same_kind:8 owner_same_army_near:6
        owner_center_known owner_center_x owner_center_y capacity:12 work_multiplier:1
        known_source farm_depleted known_container container_x container_y
    """, 'kind group verb ordered_item carrying target_kind container_kind'),
    'jobs': _table(f"""
        x y index:2 head train research upgrade next_age:3 seconds:40 pop:1
        {_four('cost',100)}
    """, 'producer item'),
    'nodes': _table("""
        x y amount:500 water empty currently_seen age_s:60 home_d:25 home_known
        nearest_depot_d:12 depot_known assigned_workers:6 hostile_reach:3
    """, 'resource source'),
    'technology': _table(f"""
        owned pending disabled age_ready required_met producer_exists free_producer
        affordable advance_to:3 age:3 time_s:60 changes:4 upgrades:3
        {_four('cost',150)}
    """, 'name producer'),
    'lines': _table(f"""
        disabled age_ready requires_met available_site idle_site affordable space
        owned:15 queued:6 producers:4 age:3 seconds:30 pop:1 housing:5
        worker building naval speed:1 hp:100 attack:10 reload_s:2 range:6
        minimum:3 windup_s:1 shots:2 missile:6 accuracy pierce armor:4 shield:4
        siege transport:6 garrison:6 {_four('cost',100)}
        capacity:12 work_multiplier:1 deposit_food deposit_wood deposit_gold deposit_stone
        gathers_food gathers_wood gathers_gold gathers_stone renewable_yield:200
        sight:7 width:3 radius:1 crew required_count:4 alternative_count:3
    """, 'name group producer replacement renewable_kind'),
    'matchups': _table("""
        owned:12 visible:12 train_option can_hit can_be_hit hit:10 return_hit:10
        dps:5 return_dps:5 range_delta:4 min_range:2 target_min_range:2
        speed_delta:1 projectile:5 return_projectile:5
        first_shot_s:2 return_first_shot_s:2 wound_ratio:1 target_wound_ratio:1
        distance:15 in_reach in_danger ready intercepted target_crew_unknown
        motion_known radial_speed:1 lateral_speed:1 flight_s:2 lateral_miss:1
        our_aim target_aim ready_s:2
    """, 'our_kind enemy_kind'),
    'modifiers': _table('value:8 owned_profile', 'kind effect against'),
    'economy': _table('buy:100 sell:100 lot:100 cargo:100', 'item phase'),
    'objectives': _table("""
        x y radius:6 visible own hostile neutral contested capture_fraction
        age_s:60 progress_known carried stored
    """, 'kind status'),
    'dependencies': _table("""
        technology producer requires alternative bypass threshold:2 present in_queue
        missing:3 blocked ready owned:6
    """, 'subject relation need'),
    'effects': _table("""
        owned pending disabled selected target_detail target_count:10 active:12
        ordered:4 proposed:4 flat:5 factor_delta:1 applicable:10
    """, 'technology source operation attribute target replacement'),
    'options': _table(f"""
        base defer full attack defend withdraw production_changes:4 commands:20
        new_orders:8 overridden:8 train:4 research:3 build:3 military:5
        bows:4 screens:4 horses:4 navy:4 siege:3 time_s:60 population:4
        workers:3 affected_units:10 has_target target_x target_y target_hp:100
        target_armed target_fort target_range:5 distance:20 approach_threats:5
        has_origin origin_x origin_y nominal_s:45 age_up:3 transport:6 power:10
        range:6 delay_s:1 production_sites:4
        {_four('cost',150)} {_four('cost_delta',100)} {_four('remaining',500)}
        visible_opponents:20 can_hit:20 threatened_by:20 outrange:20
        favorable_damage:20 hostile_min_range:10 affected_army:12 affected_workers:12
        relevant_upgrades:5 authorize_bows authorize_screens authorize_scouts
        waiting_for_site immediate_line:4
    """, 'line stance target_kind verb item producer'),
}
SETS = tuple(k for k in TABLES if k not in ('context', 'history', 'options'))


def schema():
    return dict(version=VERSION, grid=GRID, channels=list(CHANNELS), lags_s=list(LAGS),
                sets=list(SETS), memory={'lookback_s': max(LAGS), 'decay_s': 120,
                                         'prior_map': 'per-cell max(value/(1+age_s/120))'},
                normalize='x/(s+abs(x)) when s>0, identity otherwise',
                context='self visible and memory, public terrain, no hidden truth',
                tables={k: dict(columns=list(t.columns), scales=list(t.scales), tags=list(t.tags))
                        for k, t in TABLES.items()})


SCHEMA_ID = digest(schema())


def row(table, values, tags=()):
    t = TABLES[table]
    require(len(values) == len(t.columns) and len(tags) == len(t.tags),
            f'{table}: got {len(values)}+{len(tags)} expected {len(t.columns)}+{len(t.tags)}')
    nums = []
    for v, s in zip(values, t.scales, strict=True):
        require(isfinite(v), 'nonfinite sensor input')
        nums.append(round(v/(s+abs(v)) if s else float(v), 6))
    return [nums, list(tags)]


def validate(state, mask):
    require(state['schema'] == SCHEMA_ID and set(state['tables']) == set(TABLES),
            'unknown observation schema')
    require(isinstance(mask, (list, tuple)) and mask and mask[0] and all(type(v) is bool for v in mask)
            and state['choices'] == [i for i, k in enumerate(mask) if k]
            and len(state['tables']['options']) == len(state['choices']), 'unmatched option features')
    require(len(state['tables']['context']) == 1 and 1 <= len(state['tables']['history']) <= len(LAGS),
            'invalid history or game context')
    for key, desc in TABLES.items():
        for values, tags in state['tables'][key]:
            require(len(values) == len(desc.columns) and all(type(x) in (float, int) and isfinite(x)
                    and abs(x) <= 4 for x in values), f'invalid {key} feature vector')
            require(len(tags) == len(desc.tags) and all(isinstance(x, str) and len(x) <= 256
                    for x in tags), f'invalid {key} category')
    require(len(state['map']) == len(CHANNELS) and all(len(vals) == GRID**2
            and all(type(x) in (int, float) and 0 <= x <= 1. for x in vals)
            for vals in state['map']), 'invalid seat map')


def inventory():
    return dict(schema=SCHEMA_ID, map=[len(CHANNELS), GRID, GRID], history_seconds=list(LAGS),
                tables={k: [len(t.columns), len(t.tags)] for k, t in TABLES.items()})
