"""Seat-local, bounded fog-of-war tactical observation projection.

Consumes only immutable ``sim.model.View`` snapshots (including ``SystemsView``)
and public ``sim.rules.Rules``. Never reads ``World``, referee reports, hidden
identities, invisible enemy orders, enemy stockpiles, or random/referee IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, floor, isfinite
from types import MappingProxyType

from sim.model import Contact, Own, View
from sim.rules import Rules, Spec, integer, number

SCHEMA_VERSION = "sim.visible_features.v1"

TACTICAL_CATEGORIES: tuple[str, ...] = (
    "worker",
    "infantry",
    "anti_cavalry",
    "cavalry",
    "archer",
    "skirmisher",
    "siege",
    "naval",
    "support",
    "defensive_building",
    "other_building",
)

COMBAT_CATEGORIES: frozenset[str] = frozenset(
    ("infantry", "anti_cavalry", "cavalry", "archer", "skirmisher", "siege", "naval")
)


def classify_spec(spec: Spec) -> str:
    """Map any public ``Spec`` deterministically into one bounded tactical category."""
    if not isinstance(spec, Spec):
        raise TypeError("expected sim.rules.Spec")
    if spec.footprint:
        return "defensive_building" if spec.attack > 0 else "other_building"
    if spec.gathers:
        return "worker"
    if spec.medium == "water":
        return "naval" if spec.attack > 0 else "support"
    if spec.attack <= 0:
        return "support"
    if any(target == "cavalry" and bonus > 0 for target, bonus in spec.bonus):
        return "anti_cavalry"
    if spec.group in ("cavalry", "archer", "skirmisher", "siege"):
        return spec.group
    return "infantry"


def _is_hazard_spec(spec: Spec) -> bool:
    return spec.attack > 0 and not spec.gathers


def _is_mobile_combat_spec(spec: Spec) -> bool:
    return not spec.footprint and not spec.gathers and spec.attack > 0


def _clamp_distance(value: float, cap: float) -> float:
    return min(max(0.0, float(value)), cap)


def _round_float(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


@dataclass(frozen=True, slots=True)
class Measured:
    """Bounded scalar that explicitly separates unknown values from known zero."""

    value: float | int | None
    known: bool
    reason: str = ""

    def __post_init__(self) -> None:
        if type(self.known) is not bool:
            raise ValueError("known must be a boolean")
        if type(self.reason) is not str:
            raise ValueError("reason must be a string")
        if self.known:
            if type(self.value) not in (int, float) or not isfinite(self.value):
                raise ValueError("known Measured requires a finite int or float value")
            if self.reason:
                raise ValueError("known Measured must not carry an unknown reason")
        else:
            if self.value is not None:
                raise ValueError("unknown Measured must have value=None")
            if not self.reason:
                raise ValueError("unknown Measured requires a non-empty reason")

    @classmethod
    def of(cls, value: int | float) -> Measured:
        return cls(value=value, known=True, reason="")

    @classmethod
    def unknown(cls, reason: str) -> Measured:
        return cls(value=None, known=False, reason=reason)

    def to_dict(self) -> dict[str, object]:
        return {"known": self.known, "value": self.value, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class ProjectionConfig:
    """Bounded projection parameters. No seat count, persona, or map assumptions."""

    mobile_memory_ttl_s: float = 15.0
    building_memory_ttl_s: float = 60.0
    support_radius: float = 8.0
    hazard_margin: float = 1.5
    max_hazards: int = 8
    distance_cap: float = 128.0

    def __post_init__(self) -> None:
        number(self.mobile_memory_ttl_s, 0)
        number(self.building_memory_ttl_s, 0)
        number(self.support_radius, 0)
        number(self.hazard_margin, 0)
        integer(self.max_hazards, 1)
        number(self.distance_cap, 0.001)


@dataclass(frozen=True, slots=True)
class OwnComposition:
    counts: MappingProxyType
    total_active: int
    combat_count: int
    worker_count: int
    building_count: int
    foundation_count: int
    garrisoned_count: int
    queued_count: int
    hp_total: float
    hp_max: float
    hp_ratio: Measured
    combat_hp_ratio: Measured
    age: int
    pop: int
    pop_limit: int
    pop_headroom: int
    stock: tuple[int, int, int, int]

    def __deepcopy__(self, memo):
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "counts": dict(self.counts),
            "total_active": self.total_active,
            "combat_count": self.combat_count,
            "worker_count": self.worker_count,
            "building_count": self.building_count,
            "foundation_count": self.foundation_count,
            "garrisoned_count": self.garrisoned_count,
            "queued_count": self.queued_count,
            "hp_total": self.hp_total,
            "hp_max": self.hp_max,
            "hp_ratio": self.hp_ratio.to_dict(),
            "combat_hp_ratio": self.combat_hp_ratio.to_dict(),
            "age": self.age,
            "pop": self.pop,
            "pop_limit": self.pop_limit,
            "pop_headroom": self.pop_headroom,
            "stock": list(self.stock),
        }


@dataclass(frozen=True, slots=True)
class OwnDamage:
    recent_hp_loss: Measured
    recent_units_lost: Measured
    recent_hp_loss_rate: Measured
    damaged_unit_count: int
    missing_hp_total: float

    def to_dict(self) -> dict[str, object]:
        return {
            "recent_hp_loss": self.recent_hp_loss.to_dict(),
            "recent_units_lost": self.recent_units_lost.to_dict(),
            "recent_hp_loss_rate": self.recent_hp_loss_rate.to_dict(),
            "damaged_unit_count": self.damaged_unit_count,
            "missing_hp_total": self.missing_hp_total,
        }


@dataclass(frozen=True, slots=True)
class VisibleEnemies:
    visible_total: int
    visible_combat_count: int
    visible_counts: MappingProxyType
    visible_nearest_distance: MappingProxyType
    nearest_distance: Measured
    nearest_combat_distance: Measured
    min_hp_ratio: Measured
    visible_building_workers: int
    visible_distinct_factions: int
    memory_total: int
    memory_counts: MappingProxyType
    expired_memory_count: int
    revoked_since_last: Measured

    def __deepcopy__(self, memo):
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "visible_total": self.visible_total,
            "visible_combat_count": self.visible_combat_count,
            "visible_counts": dict(self.visible_counts),
            "visible_nearest_distance": {
                k: v.to_dict() for k, v in self.visible_nearest_distance.items()
            },
            "nearest_distance": self.nearest_distance.to_dict(),
            "nearest_combat_distance": self.nearest_combat_distance.to_dict(),
            "min_hp_ratio": self.min_hp_ratio.to_dict(),
            "visible_building_workers": self.visible_building_workers,
            "visible_distinct_factions": self.visible_distinct_factions,
            "memory_total": self.memory_total,
            "memory_counts": dict(self.memory_counts),
            "expired_memory_count": self.expired_memory_count,
            "revoked_since_last": self.revoked_since_last.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class NearbySupport:
    radius: float
    anchor_known: bool
    anchor_pos: tuple[float, float] | None
    own_combat_count: Measured
    own_combat_hp: Measured
    own_defensive_cover_count: Measured
    ally_visible_total_count: Measured
    ally_visible_combat_count: Measured
    ally_visible_combat_hp: Measured
    ally_visible_defensive_cover_count: Measured
    nearest_visible_ally_distance: Measured
    nearest_visible_ally_combat_distance: Measured
    total_nearby_combat_count: Measured

    def to_dict(self) -> dict[str, object]:
        return {
            "radius": self.radius,
            "anchor_known": self.anchor_known,
            "anchor_pos": None if self.anchor_pos is None else list(self.anchor_pos),
            "own_combat_count": self.own_combat_count.to_dict(),
            "own_combat_hp": self.own_combat_hp.to_dict(),
            "own_defensive_cover_count": self.own_defensive_cover_count.to_dict(),
            "ally_visible_total_count": self.ally_visible_total_count.to_dict(),
            "ally_visible_combat_count": self.ally_visible_combat_count.to_dict(),
            "ally_visible_combat_hp": self.ally_visible_combat_hp.to_dict(),
            "ally_visible_defensive_cover_count": self.ally_visible_defensive_cover_count.to_dict(),
            "nearest_visible_ally_distance": self.nearest_visible_ally_distance.to_dict(),
            "nearest_visible_ally_combat_distance": self.nearest_visible_ally_combat_distance.to_dict(),
            "total_nearby_combat_count": self.total_nearby_combat_count.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ScoutedHazard:
    """ID-free, owner-free description of a visible or non-expired remembered hazard."""

    category: str
    source: str
    is_building: bool
    needs_crew: bool
    pos: tuple[float, float]
    distance: Measured
    reach: float
    danger_radius: float
    in_danger_zone: bool
    age_s: float
    hp_known_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "source": self.source,
            "is_building": self.is_building,
            "needs_crew": self.needs_crew,
            "pos": list(self.pos),
            "distance": self.distance.to_dict(),
            "reach": self.reach,
            "danger_radius": self.danger_radius,
            "in_danger_zone": self.in_danger_zone,
            "age_s": self.age_s,
            "hp_known_ratio": self.hp_known_ratio,
        }


@dataclass(frozen=True, slots=True)
class ScoutedHazards:
    items: tuple[ScoutedHazard, ...]
    total_active_count: int
    visible_count: int
    memory_count: int
    in_danger_zone_count: int
    nearest_distance: Measured
    nearest_defensive_building_distance: Measured
    max_danger_radius: Measured
    truncated_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "items": [item.to_dict() for item in self.items],
            "total_active_count": self.total_active_count,
            "visible_count": self.visible_count,
            "memory_count": self.memory_count,
            "in_danger_zone_count": self.in_danger_zone_count,
            "nearest_distance": self.nearest_distance.to_dict(),
            "nearest_defensive_building_distance": self.nearest_defensive_building_distance.to_dict(),
            "max_danger_radius": self.max_danger_radius.to_dict(),
            "truncated_count": self.truncated_count,
        }


@dataclass(frozen=True, slots=True)
class VisibleTacticalObservation:
    """Immutable, seat-local, persona-free tactical projection of one ``View``."""

    schema: str
    tick: int
    time_s: float
    has_vision: bool
    shared_vision_active: bool
    scout_state: str
    ally_seat_count: int
    active_ally_seat_count: Measured
    active_enemy_seat_count: Measured
    own: OwnComposition
    damage: OwnDamage
    enemies: VisibleEnemies
    support: NearbySupport
    hazards: ScoutedHazards

    def __deepcopy__(self, memo):
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "tick": self.tick,
            "time_s": self.time_s,
            "has_vision": self.has_vision,
            "shared_vision_active": self.shared_vision_active,
            "scout_state": self.scout_state,
            "ally_seat_count": self.ally_seat_count,
            "active_ally_seat_count": self.active_ally_seat_count.to_dict(),
            "active_enemy_seat_count": self.active_enemy_seat_count.to_dict(),
            "own": self.own.to_dict(),
            "damage": self.damage.to_dict(),
            "enemies": self.enemies.to_dict(),
            "support": self.support.to_dict(),
            "hazards": self.hazards.to_dict(),
        }

    def flat_features(self) -> tuple[tuple[str, ...], tuple[float, ...], tuple[bool, ...]]:
        """Fixed-width, ID-free numeric vector paired with an explicit known-value mask.

        Unknown values always emit ``(0.0, False)`` while known zero emits ``(0.0, True)``.
        Coordinates, seat numbers, and handles are excluded so mirrored/permuted views align.
        """
        names: list[str] = []
        values: list[float] = []
        mask: list[bool] = []

        def add_known(name: str, val: int | float | bool) -> None:
            names.append(name)
            values.append(float(val))
            mask.append(True)

        def add_measured(name: str, item: Measured) -> None:
            names.append(name)
            if item.known:
                values.append(float(item.value))
                mask.append(True)
            else:
                values.append(0.0)
                mask.append(False)

        add_known("time_s", self.time_s)
        add_known("has_vision", int(self.has_vision))
        add_known("shared_vision_active", int(self.shared_vision_active))
        add_known("scout_has_visible_enemy", int(self.scout_state == "visible"))
        add_known("scout_has_memory_enemy", int(self.enemies.memory_total > 0))
        add_known("ally_seat_count", self.ally_seat_count)
        add_measured("active_ally_seat_count", self.active_ally_seat_count)
        add_measured("active_enemy_seat_count", self.active_enemy_seat_count)

        for cat in TACTICAL_CATEGORIES:
            add_known(f"own_count_{cat}", self.own.counts[cat])
        add_known("own_total_active", self.own.total_active)
        add_known("own_combat_count", self.own.combat_count)
        add_known("own_worker_count", self.own.worker_count)
        add_known("own_building_count", self.own.building_count)
        add_known("own_foundation_count", self.own.foundation_count)
        add_known("own_garrisoned_count", self.own.garrisoned_count)
        add_known("own_queued_count", self.own.queued_count)
        add_measured("own_hp_ratio", self.own.hp_ratio)
        add_measured("own_combat_hp_ratio", self.own.combat_hp_ratio)
        add_known("own_age", self.own.age)
        add_known("own_pop", self.own.pop)
        add_known("own_pop_limit", self.own.pop_limit)
        add_known("own_pop_headroom", self.own.pop_headroom)
        add_known("own_stock_food", self.own.stock[0])
        add_known("own_stock_wood", self.own.stock[1])
        add_known("own_stock_gold", self.own.stock[2])
        add_known("own_stock_stone", self.own.stock[3])

        add_known("own_damaged_unit_count", self.damage.damaged_unit_count)
        add_known("own_missing_hp_total", self.damage.missing_hp_total)
        add_measured("own_recent_hp_loss", self.damage.recent_hp_loss)
        add_measured("own_recent_units_lost", self.damage.recent_units_lost)
        add_measured("own_recent_hp_loss_rate", self.damage.recent_hp_loss_rate)

        add_known("enemy_visible_total", self.enemies.visible_total)
        add_known("enemy_visible_combat_count", self.enemies.visible_combat_count)
        add_known("enemy_visible_building_workers", self.enemies.visible_building_workers)
        add_known("enemy_visible_distinct_factions", self.enemies.visible_distinct_factions)
        for cat in TACTICAL_CATEGORIES:
            add_known(f"enemy_visible_count_{cat}", self.enemies.visible_counts[cat])
        for cat in TACTICAL_CATEGORIES:
            add_measured(f"enemy_visible_nearest_{cat}", self.enemies.visible_nearest_distance[cat])
        add_measured("enemy_nearest_distance", self.enemies.nearest_distance)
        add_measured("enemy_nearest_combat_distance", self.enemies.nearest_combat_distance)
        add_measured("enemy_visible_min_hp_ratio", self.enemies.min_hp_ratio)
        add_known("enemy_memory_total", self.enemies.memory_total)
        add_known("enemy_expired_memory_count", self.enemies.expired_memory_count)
        for cat in TACTICAL_CATEGORIES:
            add_known(f"enemy_memory_count_{cat}", self.enemies.memory_counts[cat])
        add_measured("enemy_revoked_since_last", self.enemies.revoked_since_last)

        add_known("support_anchor_known", int(self.support.anchor_known))
        add_measured("support_own_combat_count", self.support.own_combat_count)
        add_measured("support_own_combat_hp", self.support.own_combat_hp)
        add_measured("support_own_defensive_cover_count", self.support.own_defensive_cover_count)
        add_measured("support_ally_visible_total_count", self.support.ally_visible_total_count)
        add_measured("support_ally_visible_combat_count", self.support.ally_visible_combat_count)
        add_measured("support_ally_visible_combat_hp", self.support.ally_visible_combat_hp)
        add_measured(
            "support_ally_visible_defensive_cover_count",
            self.support.ally_visible_defensive_cover_count,
        )
        add_measured(
            "support_nearest_visible_ally_distance", self.support.nearest_visible_ally_distance
        )
        add_measured(
            "support_nearest_visible_ally_combat_distance",
            self.support.nearest_visible_ally_combat_distance,
        )
        add_measured("support_total_nearby_combat_count", self.support.total_nearby_combat_count)

        add_known("hazard_active_count", self.hazards.total_active_count)
        add_known("hazard_visible_count", self.hazards.visible_count)
        add_known("hazard_memory_count", self.hazards.memory_count)
        add_known("hazard_in_danger_zone_count", self.hazards.in_danger_zone_count)
        add_known("hazard_truncated_count", self.hazards.truncated_count)
        add_measured("hazard_nearest_distance", self.hazards.nearest_distance)
        add_measured(
            "hazard_nearest_defensive_building_distance",
            self.hazards.nearest_defensive_building_distance,
        )
        add_measured("hazard_max_danger_radius", self.hazards.max_danger_radius)

        return tuple(names), tuple(values), tuple(mask)


def _normalize_focus_point(point: tuple[float, float] | None) -> tuple[float, float] | None:
    if point is None:
        return None
    if type(point) not in (tuple, list) or len(point) != 2:
        raise ValueError("focus_point must be a 2-element coordinate pair or None")
    x, y = point
    number(x, -float("inf"))
    number(y, -float("inf"))
    return (float(x), float(y))


def _validate_view(view: View, public_types: MappingProxyType) -> None:
    if not isinstance(view, View):
        raise TypeError("expected sim.model.View; World or referee objects are forbidden")
    integer(view.tick, 0)
    integer(view.hz, 1)
    integer(view.owner, 1)
    for unit in view.own:
        if not isinstance(unit, Own):
            raise TypeError("expected sim.model.Own entries in view.own")
        if unit.kind not in public_types:
            raise ValueError(f"unknown own unit kind {unit.kind!r} for supplied Rules")
    for contact in (*view.visible, *view.memory):
        if not isinstance(contact, Contact):
            raise TypeError("expected sim.model.Contact entries in view.visible/view.memory")
        if contact.kind not in public_types:
            raise ValueError(f"unknown contact kind {contact.kind!r} for supplied Rules")
        integer(contact.tick, 0)
        if contact.tick > view.tick:
            raise ValueError("contact tick cannot exceed view tick")


@dataclass(frozen=True, slots=True)
class _StepHistory:
    tick: int
    own_hp: MappingProxyType
    active_memory_ids: frozenset[int]
    expired_memory_ids: frozenset[int]

    def __deepcopy__(self, memo):
        return self


class VisibleFeatureProjector:
    """Stateful, seat-local tactical projector over consecutive ``View`` observations.

    Maintains only this seat's prior own-HP and memory-revocation state. Never
    inspects ``World``, other seats' views, or referee metadata.
    """

    def __init__(
        self,
        rules: Rules | None = None,
        config: ProjectionConfig | None = None,
    ) -> None:
        if rules is None:
            rules = Rules.load()
        if not isinstance(rules, Rules):
            raise TypeError("expected sim.rules.Rules")
        if config is None:
            config = ProjectionConfig()
        if not isinstance(config, ProjectionConfig):
            raise TypeError("expected ProjectionConfig")
        self._rules = rules
        self._config = config
        self._profile_key: tuple[str, tuple[str, ...]] | None = None
        self._own_types: dict[str, Spec] | None = None
        self.reset()

    @property
    def rules(self) -> Rules:
        return self._rules

    @property
    def config(self) -> ProjectionConfig:
        return self._config

    def reset(self) -> None:
        self._seat: int | None = None
        self._hz: int | None = None
        self._last_view: View | None = None
        self._last_focus: tuple[float, float] | None = None
        self._last_obs: VisibleTacticalObservation | None = None
        self._prev_history: _StepHistory | None = None
        self._curr_history: _StepHistory | None = None

    def _resolve_own_types(self, view: View) -> dict[str, Spec]:
        key = (view.civ, view.techs)
        if self._profile_key != key or self._own_types is None:
            self._own_types = self._rules.profile(view.civ, view.techs)[0]
            self._profile_key = key
        return self._own_types

    def __call__(
        self,
        view: View,
        *,
        focus_point: tuple[float, float] | None = None,
    ) -> VisibleTacticalObservation:
        return self.observe(view, focus_point=focus_point)

    def observe(
        self,
        view: View,
        *,
        focus_point: tuple[float, float] | None = None,
    ) -> VisibleTacticalObservation:
        public_types = self._rules.types
        _validate_view(view, public_types)
        focus = _normalize_focus_point(focus_point)

        same_tick = False
        if self._last_view is not None:
            if view.owner != self._seat or view.hz != self._hz:
                raise ValueError(
                    "projector is bound to one seat and tick rate; call reset() for a new episode"
                )
            if view.tick < self._last_view.tick:
                raise ValueError(
                    "observation tick moved backwards; call reset() for a new episode"
                )
            if view.tick == self._last_view.tick:
                if view != self._last_view:
                    raise ValueError("conflicting View supplied for the same tick")
                if focus == self._last_focus and self._last_obs is not None:
                    return self._last_obs
                same_tick = True

        history = self._prev_history if same_tick else self._curr_history
        obs, curr_state = self._project(view, focus, history)

        if not same_tick:
            self._seat = view.owner
            self._hz = view.hz
            self._prev_history = self._curr_history
            self._curr_history = curr_state
            self._last_view = view
        self._last_focus = focus
        self._last_obs = obs
        return obs

    def _project(
        self,
        view: View,
        focus: tuple[float, float] | None,
        history: _StepHistory | None,
    ) -> tuple[VisibleTacticalObservation, _StepHistory]:
        cfg = self._config
        public_types = self._rules.types
        own_types = self._resolve_own_types(view)

        allies = frozenset(view.allies) | {view.owner}
        ally_seat_count = len(allies) - 1
        shared_vision_seats = tuple(getattr(view, "vision", ()))
        shared_vision_active = len(set(shared_vision_seats) - {view.owner}) > 0

        if view.active_players:
            active_set = frozenset(view.active_players)
            active_ally_seat_count = Measured.of(len((active_set & allies) - {view.owner}))
            active_enemy_seat_count = Measured.of(len(active_set - allies))
        else:
            active_ally_seat_count = Measured.unknown("no_active_roster")
            active_enemy_seat_count = Measured.unknown("no_active_roster")

        # 1. Own known composition and current damage state
        own_counts = {cat: 0 for cat in TACTICAL_CATEGORIES}
        own_outside: list[Own] = []
        own_combat_outside: list[Own] = []
        own_mobile_outside: list[Own] = []
        own_defensive_buildings: list[tuple[Own, Spec]] = []
        foundation_count = 0
        garrisoned_count = 0
        queued_count = 0
        hp_total = 0.0
        hp_max = 0.0
        combat_hp_total = 0.0
        combat_hp_max = 0.0
        damaged_count = 0
        missing_hp_total = 0.0
        curr_own_hp: dict[int, float] = {}

        for unit in view.own:
            spec = own_types[unit.kind]
            cat = classify_spec(spec)
            curr_own_hp[unit.id] = float(unit.hp)
            queued_count += len(unit.queue)
            if unit.inside:
                garrisoned_count += 1
            else:
                own_outside.append(unit)
            if not unit.finished:
                foundation_count += 1
                continue
            own_counts[cat] += 1
            hp_total += unit.hp
            hp_max += spec.hp
            if unit.hp < spec.hp - 1e-9:
                damaged_count += 1
                missing_hp_total += max(0.0, spec.hp - unit.hp)
            if _is_mobile_combat_spec(spec):
                combat_hp_total += unit.hp
                combat_hp_max += spec.hp
                if not unit.inside:
                    own_combat_outside.append(unit)
            if not spec.footprint and not unit.inside:
                own_mobile_outside.append(unit)
            if spec.footprint and spec.attack > 0 and not unit.inside:
                own_defensive_buildings.append((unit, spec))

        own_combat_count = sum(own_counts[c] for c in COMBAT_CATEGORIES)
        own_worker_count = own_counts["worker"]
        own_building_count = own_counts["defensive_building"] + own_counts["other_building"]
        own_total_active = sum(own_counts.values())
        own_hp_ratio = (
            Measured.of(_round_float(min(1.0, hp_total / hp_max)))
            if hp_max > 0
            else Measured.unknown("no_own_finished_units")
        )
        own_combat_hp_ratio = (
            Measured.of(_round_float(min(1.0, combat_hp_total / combat_hp_max)))
            if combat_hp_max > 0
            else Measured.unknown("no_own_combat_units")
        )
        pop_headroom = max(0, view.limit - view.pop)
        own_comp = OwnComposition(
            counts=MappingProxyType(own_counts),
            total_active=own_total_active,
            combat_count=own_combat_count,
            worker_count=own_worker_count,
            building_count=own_building_count,
            foundation_count=foundation_count,
            garrisoned_count=garrisoned_count,
            queued_count=queued_count,
            hp_total=_round_float(hp_total),
            hp_max=_round_float(hp_max),
            hp_ratio=own_hp_ratio,
            combat_hp_ratio=own_combat_hp_ratio,
            age=view.age,
            pop=view.pop,
            pop_limit=view.limit,
            pop_headroom=pop_headroom,
            stock=tuple(view.stock),
        )

        # 2. Step-to-step own HP loss (strictly seat-local history)
        if history is None:
            recent_hp_loss = Measured.unknown("no_history")
            recent_units_lost = Measured.unknown("no_history")
            recent_hp_loss_rate = Measured.unknown("no_history")
        else:
            dt_s = (view.tick - history.tick) / view.hz
            loss = 0.0
            units_lost = 0
            for uid, prev_hp in history.own_hp.items():
                if uid in curr_own_hp:
                    if curr_own_hp[uid] < prev_hp:
                        loss += prev_hp - curr_own_hp[uid]
                else:
                    loss += prev_hp
                    units_lost += 1
            for unit in view.own:
                if unit.id not in history.own_hp and unit.finished:
                    spec_hp = own_types[unit.kind].hp
                    if unit.hp < spec_hp:
                        loss += spec_hp - unit.hp
            loss = _round_float(max(0.0, loss))
            recent_hp_loss = Measured.of(loss)
            recent_units_lost = Measured.of(units_lost)
            recent_hp_loss_rate = Measured.of(_round_float(loss / dt_s) if dt_s > 0 else 0.0)

        damage = OwnDamage(
            recent_hp_loss=recent_hp_loss,
            recent_units_lost=recent_units_lost,
            recent_hp_loss_rate=recent_hp_loss_rate,
            damaged_unit_count=damaged_count,
            missing_hp_total=_round_float(missing_hp_total),
        )

        # 3. Distance reference & tactical anchor
        has_vision = bool(own_outside) or bool(view.visible) or shared_vision_active
        has_distance_ref = focus is not None or bool(own_outside)

        def distance_to_point(point: tuple[float, float]) -> Measured:
            if focus is not None:
                return Measured.of(_round_float(_clamp_distance(dist(focus, point), cfg.distance_cap)))
            if not own_outside:
                return Measured.unknown("no_own_anchor")
            nearest = min(dist(u.pos, point) for u in own_outside)
            return Measured.of(_round_float(_clamp_distance(nearest, cfg.distance_cap)))

        if focus is not None:
            anchor_pos: tuple[float, float] | None = focus
        else:
            anchor_group = own_combat_outside or own_mobile_outside or own_outside
            if anchor_group:
                anchor_pos = (
                    _round_float(sum(u.pos[0] for u in anchor_group) / len(anchor_group)),
                    _round_float(sum(u.pos[1] for u in anchor_group) / len(anchor_group)),
                )
            else:
                anchor_pos = None

        # 4. Partition visible contacts into allies vs enemies, and filter memory by TTL
        visible_enemies: list[Contact] = []
        visible_allies: list[Contact] = []
        visible_enemy_handles: set[int] = set()
        for contact in view.visible:
            if contact.owner in allies:
                visible_allies.append(contact)
            else:
                visible_enemies.append(contact)
                visible_enemy_handles.add(contact.id)

        mobile_ttl_ticks = floor(cfg.mobile_memory_ttl_s * view.hz + 1e-9)
        building_ttl_ticks = floor(cfg.building_memory_ttl_s * view.hz + 1e-9)

        active_memory_enemies: list[Contact] = []
        active_memory_ids: set[int] = set()
        expired_memory_ids: set[int] = set()
        for contact in view.memory:
            if contact.owner in allies:
                continue
            spec = public_types[contact.kind]
            ttl_ticks = building_ttl_ticks if spec.footprint else mobile_ttl_ticks
            age_ticks = view.tick - contact.tick
            if age_ticks <= ttl_ticks:
                active_memory_enemies.append(contact)
                active_memory_ids.add(contact.id)
            else:
                expired_memory_ids.add(contact.id)

        if history is None:
            revoked_since_last = Measured.unknown("no_history")
        else:
            newly_expired = expired_memory_ids - history.expired_memory_ids
            cleared_from_memory = (
                history.active_memory_ids
                - active_memory_ids
                - visible_enemy_handles
                - expired_memory_ids
            )
            revoked_since_last = Measured.of(len(newly_expired) + len(cleared_from_memory))

        # 5. Visible enemy categories & distances
        visible_counts = {cat: 0 for cat in TACTICAL_CATEGORIES}
        visible_cat_dists: dict[str, list[float]] = {cat: [] for cat in TACTICAL_CATEGORIES}
        visible_all_dists: list[float] = []
        visible_combat_dists: list[float] = []
        visible_hp_ratios: list[float] = []
        visible_combat_count = 0
        visible_factions: set[int] = set()

        for enemy in visible_enemies:
            spec = public_types[enemy.kind]
            cat = classify_spec(spec)
            visible_counts[cat] += 1
            visible_factions.add(enemy.owner)
            visible_hp_ratios.append(min(1.0, max(0.0, enemy.hp / spec.hp)))
            if cat in COMBAT_CATEGORIES:
                visible_combat_count += 1
            if has_distance_ref:
                d = distance_to_point(enemy.pos).value
                assert d is not None
                visible_cat_dists[cat].append(float(d))
                visible_all_dists.append(float(d))
                if _is_hazard_spec(spec):
                    visible_combat_dists.append(float(d))

        if not has_vision:
            no_vis_reason = "no_vision"
            visible_nearest_distance = {
                cat: Measured.unknown(no_vis_reason) for cat in TACTICAL_CATEGORIES
            }
            nearest_enemy_dist = Measured.unknown(no_vis_reason)
            nearest_combat_enemy_dist = Measured.unknown(no_vis_reason)
            min_hp_ratio = Measured.unknown(no_vis_reason)
        else:
            visible_nearest_distance = {}
            for cat in TACTICAL_CATEGORIES:
                if visible_counts[cat] == 0:
                    visible_nearest_distance[cat] = Measured.unknown("no_visible_enemy")
                elif not has_distance_ref:
                    visible_nearest_distance[cat] = Measured.unknown("no_own_anchor")
                else:
                    visible_nearest_distance[cat] = Measured.of(
                        _round_float(min(visible_cat_dists[cat]))
                    )

            if not visible_enemies:
                nearest_enemy_dist = Measured.unknown("no_visible_enemy")
                nearest_combat_enemy_dist = Measured.unknown("no_visible_enemy")
                min_hp_ratio = Measured.unknown("no_visible_enemy")
            elif not has_distance_ref:
                nearest_enemy_dist = Measured.unknown("no_own_anchor")
                nearest_combat_enemy_dist = (
                    Measured.unknown("no_own_anchor")
                    if any(_is_hazard_spec(public_types[e.kind]) for e in visible_enemies)
                    else Measured.unknown("no_visible_combat_enemy")
                )
                min_hp_ratio = Measured.of(_round_float(min(visible_hp_ratios)))
            else:
                nearest_enemy_dist = Measured.of(_round_float(min(visible_all_dists)))
                nearest_combat_enemy_dist = (
                    Measured.of(_round_float(min(visible_combat_dists)))
                    if visible_combat_dists
                    else Measured.unknown("no_visible_combat_enemy")
                )
                min_hp_ratio = Measured.of(_round_float(min(visible_hp_ratios)))

        visible_building_workers = sum(
            1 for handle in view.building_workers if handle in visible_enemy_handles
        )

        memory_counts = {cat: 0 for cat in TACTICAL_CATEGORIES}
        for enemy in active_memory_enemies:
            memory_counts[classify_spec(public_types[enemy.kind])] += 1

        enemies_summary = VisibleEnemies(
            visible_total=len(visible_enemies),
            visible_combat_count=visible_combat_count,
            visible_counts=MappingProxyType(visible_counts),
            visible_nearest_distance=MappingProxyType(visible_nearest_distance),
            nearest_distance=nearest_enemy_dist,
            nearest_combat_distance=nearest_combat_enemy_dist,
            min_hp_ratio=min_hp_ratio,
            visible_building_workers=visible_building_workers,
            visible_distinct_factions=len(visible_factions),
            memory_total=len(active_memory_enemies),
            memory_counts=MappingProxyType(memory_counts),
            expired_memory_count=len(expired_memory_ids),
            revoked_since_last=revoked_since_last,
        )

        if visible_enemies:
            scout_state = "visible"
        elif active_memory_enemies:
            scout_state = "memory_only"
        else:
            scout_state = "unscouted"

        # 6. Nearby support (own & visible allied support around anchor_pos)
        if anchor_pos is None:
            support = NearbySupport(
                radius=cfg.support_radius,
                anchor_known=False,
                anchor_pos=None,
                own_combat_count=Measured.unknown("no_own_anchor"),
                own_combat_hp=Measured.unknown("no_own_anchor"),
                own_defensive_cover_count=Measured.unknown("no_own_anchor"),
                ally_visible_total_count=(
                    Measured.of(0) if ally_seat_count == 0 else Measured.unknown("no_own_anchor")
                ),
                ally_visible_combat_count=(
                    Measured.of(0) if ally_seat_count == 0 else Measured.unknown("no_own_anchor")
                ),
                ally_visible_combat_hp=(
                    Measured.of(0.0) if ally_seat_count == 0 else Measured.unknown("no_own_anchor")
                ),
                ally_visible_defensive_cover_count=(
                    Measured.of(0) if ally_seat_count == 0 else Measured.unknown("no_own_anchor")
                ),
                nearest_visible_ally_distance=(
                    Measured.unknown("no_allies")
                    if ally_seat_count == 0
                    else Measured.unknown("no_own_anchor")
                ),
                nearest_visible_ally_combat_distance=(
                    Measured.unknown("no_allies")
                    if ally_seat_count == 0
                    else Measured.unknown("no_own_anchor")
                ),
                total_nearby_combat_count=Measured.unknown("no_own_anchor"),
            )
        else:
            nearby_own_combat = [
                u for u in own_combat_outside if dist(anchor_pos, u.pos) <= cfg.support_radius
            ]
            own_cover = sum(
                1 for b, spec in own_defensive_buildings if dist(anchor_pos, b.pos) <= spec.reach
            )
            nearby_own_combat_count = len(nearby_own_combat)
            nearby_own_combat_hp = _round_float(sum(u.hp for u in nearby_own_combat))

            if ally_seat_count == 0:
                ally_vis_total = Measured.of(0)
                ally_vis_combat = Measured.of(0)
                ally_vis_combat_hp = Measured.of(0.0)
                ally_vis_cover = Measured.of(0)
                nearest_ally_dist = Measured.unknown("no_allies")
                nearest_ally_combat_dist = Measured.unknown("no_allies")
                total_nearby_combat = Measured.of(nearby_own_combat_count)
            elif not has_vision:
                ally_vis_total = Measured.unknown("no_vision")
                ally_vis_combat = Measured.unknown("no_vision")
                ally_vis_combat_hp = Measured.unknown("no_vision")
                ally_vis_cover = Measured.unknown("no_vision")
                nearest_ally_dist = Measured.unknown("no_vision")
                nearest_ally_combat_dist = Measured.unknown("no_vision")
                total_nearby_combat = Measured.unknown("no_vision")
            else:
                ally_dists: list[float] = []
                ally_combat_dists: list[float] = []
                ally_total_near = 0
                ally_combat_near = 0
                ally_combat_hp_near = 0.0
                ally_cover = 0
                for ally in visible_allies:
                    spec = public_types[ally.kind]
                    d_raw = dist(anchor_pos, ally.pos)
                    d_clamped = _clamp_distance(d_raw, cfg.distance_cap)
                    ally_dists.append(d_clamped)
                    if d_raw <= cfg.support_radius:
                        ally_total_near += 1
                    if ally.finished and _is_mobile_combat_spec(spec):
                        ally_combat_dists.append(d_clamped)
                        if d_raw <= cfg.support_radius:
                            ally_combat_near += 1
                            ally_combat_hp_near += ally.hp
                    if ally.finished and spec.footprint and spec.attack > 0 and d_raw <= spec.reach:
                        ally_cover += 1

                ally_vis_total = Measured.of(ally_total_near)
                ally_vis_combat = Measured.of(ally_combat_near)
                ally_vis_combat_hp = Measured.of(_round_float(ally_combat_hp_near))
                ally_vis_cover = Measured.of(ally_cover)
                nearest_ally_dist = (
                    Measured.of(_round_float(min(ally_dists)))
                    if ally_dists
                    else Measured.unknown("no_visible_ally")
                )
                nearest_ally_combat_dist = (
                    Measured.of(_round_float(min(ally_combat_dists)))
                    if ally_combat_dists
                    else Measured.unknown("no_visible_ally_combat")
                )
                total_nearby_combat = Measured.of(nearby_own_combat_count + ally_combat_near)

            support = NearbySupport(
                radius=cfg.support_radius,
                anchor_known=True,
                anchor_pos=anchor_pos,
                own_combat_count=Measured.of(nearby_own_combat_count),
                own_combat_hp=Measured.of(nearby_own_combat_hp),
                own_defensive_cover_count=Measured.of(own_cover),
                ally_visible_total_count=ally_vis_total,
                ally_visible_combat_count=ally_vis_combat,
                ally_visible_combat_hp=ally_vis_combat_hp,
                ally_visible_defensive_cover_count=ally_vis_cover,
                nearest_visible_ally_distance=nearest_ally_dist,
                nearest_visible_ally_combat_distance=nearest_ally_combat_dist,
                total_nearby_combat_count=total_nearby_combat,
            )

        # 7. Scouted hazard locations (visible + non-expired memory, bounded & ID-free)
        hazard_list: list[ScoutedHazard] = []
        for source, contacts in (("visible", visible_enemies), ("memory", active_memory_enemies)):
            for contact in contacts:
                if not contact.finished:
                    continue
                spec = public_types[contact.kind]
                if not _is_hazard_spec(spec):
                    continue
                d_measured = distance_to_point(contact.pos)
                danger_radius = _round_float(spec.reach + cfg.hazard_margin)
                in_zone = bool(d_measured.known and float(d_measured.value) <= danger_radius)
                age_s = 0.0 if source == "visible" else _round_float((view.tick - contact.tick) / view.hz)
                hp_ratio = _round_float(min(1.0, max(0.0, contact.hp / spec.hp)))
                hazard_list.append(
                    ScoutedHazard(
                        category=classify_spec(spec),
                        source=source,
                        is_building=bool(spec.footprint),
                        needs_crew=spec.needs_crew,
                        pos=(_round_float(contact.pos[0], 4), _round_float(contact.pos[1], 4)),
                        distance=d_measured,
                        reach=_round_float(spec.reach),
                        danger_radius=danger_radius,
                        in_danger_zone=in_zone,
                        age_s=age_s,
                        hp_known_ratio=hp_ratio,
                    )
                )

        # Deterministic, handle-free, owner-free sort
        hazard_list.sort(
            key=lambda h: (
                0 if h.distance.known else 1,
                float(h.distance.value) if h.distance.known else 0.0,
                0 if h.source == "visible" else 1,
                -h.danger_radius,
                h.category,
                h.pos[0],
                h.pos[1],
                h.age_s,
                h.hp_known_ratio,
            )
        )

        visible_hazard_count = sum(1 for h in hazard_list if h.source == "visible")
        memory_hazard_count = len(hazard_list) - visible_hazard_count
        in_danger_zone_count = sum(1 for h in hazard_list if h.in_danger_zone)
        truncated_count = max(0, len(hazard_list) - cfg.max_hazards)
        bounded_hazards = tuple(hazard_list[: cfg.max_hazards])

        if not hazard_list:
            no_hazard_reason = "memory_expired" if expired_memory_ids else "no_scouted_hazard"
            nearest_hazard_dist = Measured.unknown(no_hazard_reason)
            nearest_def_bldg_dist = Measured.unknown(no_hazard_reason)
            max_danger_rad = Measured.unknown(no_hazard_reason)
        else:
            known_hazard_dists = [float(h.distance.value) for h in hazard_list if h.distance.known]
            known_def_dists = [
                float(h.distance.value)
                for h in hazard_list
                if h.is_building and h.distance.known
            ]
            nearest_hazard_dist = (
                Measured.of(_round_float(min(known_hazard_dists)))
                if known_hazard_dists
                else Measured.unknown("no_own_anchor")
            )
            if any(h.is_building for h in hazard_list):
                nearest_def_bldg_dist = (
                    Measured.of(_round_float(min(known_def_dists)))
                    if known_def_dists
                    else Measured.unknown("no_own_anchor")
                )
            else:
                nearest_def_bldg_dist = Measured.unknown("no_scouted_defensive_building")
            max_danger_rad = Measured.of(_round_float(max(h.danger_radius for h in hazard_list)))

        hazards = ScoutedHazards(
            items=bounded_hazards,
            total_active_count=len(hazard_list),
            visible_count=visible_hazard_count,
            memory_count=memory_hazard_count,
            in_danger_zone_count=in_danger_zone_count,
            nearest_distance=nearest_hazard_dist,
            nearest_defensive_building_distance=nearest_def_bldg_dist,
            max_danger_radius=max_danger_rad,
            truncated_count=truncated_count,
        )

        obs = VisibleTacticalObservation(
            schema=SCHEMA_VERSION,
            tick=view.tick,
            time_s=_round_float(view.tick / view.hz),
            has_vision=has_vision,
            shared_vision_active=shared_vision_active,
            scout_state=scout_state,
            ally_seat_count=ally_seat_count,
            active_ally_seat_count=active_ally_seat_count,
            active_enemy_seat_count=active_enemy_seat_count,
            own=own_comp,
            damage=damage,
            enemies=enemies_summary,
            support=support,
            hazards=hazards,
        )
        curr_state = _StepHistory(
            tick=view.tick,
            own_hp=MappingProxyType(curr_own_hp),
            active_memory_ids=frozenset(active_memory_ids),
            expired_memory_ids=frozenset(expired_memory_ids),
        )
        return obs, curr_state


def project_view(
    view: View,
    *,
    rules: Rules | None = None,
    config: ProjectionConfig | None = None,
    focus_point: tuple[float, float] | None = None,
) -> VisibleTacticalObservation:
    """Stateless one-shot projection of a single ``View``.

    History-dependent metrics (recent HP loss, units lost, revoked memory since
    prior tick) are explicitly returned as ``Measured.unknown("no_history")``.
    """
    return VisibleFeatureProjector(rules=rules, config=config).observe(
        view, focus_point=focus_point
    )


__all__ = [
    "COMBAT_CATEGORIES",
    "Measured",
    "NearbySupport",
    "OwnComposition",
    "OwnDamage",
    "ProjectionConfig",
    "SCHEMA_VERSION",
    "ScoutedHazard",
    "ScoutedHazards",
    "TACTICAL_CATEGORIES",
    "VisibleEnemies",
    "VisibleFeatureProjector",
    "VisibleTacticalObservation",
    "classify_spec",
    "project_view",
]
