"""Optional multi-seat training adapter backed by verified sim.session.Session.

Provides reset, seat-isolated observation, IntentSpace checking, receipts,
control handoff, branching, verified JSON save/load/rewind, and post-episode
raw referee reports. No reward shaping or training loop lives here.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType

from sim import Order, View
from sim.relations import DIPLOMACY, GATES
from sim.rules import integer
from sim.session import Frame, Limits, Receipt, ReplayError, Session, Step
from sim.session.orders import copy_policy, parse_order, prepare as prepare_orders
from sim.systems import (
    CONSTRUCTION_VERBS,
    EXCHANGE_VERBS,
    HEAL,
    OBJECTIVE_VERBS,
    RELATION_VERBS,
    RESIGN,
    SYSTEMS,
)

from .actions import IntentSpace, require

_UNSET = object()

ORDER_CATEGORIES = MappingProxyType(
    {
        "idle": "stance",
        "guard": "stance",
        "move": "movement",
        "assault": "movement",
        "attack": "combat",
        "gather": "economy",
        "build": "economy",
        "finish": "economy",
        "renew": "economy",
        "train": "production",
        "research": "production",
        "cancel": "production",
        "board": "transport",
        "unload": "transport",
    }
)

SYSTEM_MODULE_VERBS = MappingProxyType(
    {
        "endgame": frozenset((RESIGN,)),
        "exchange": frozenset(EXCHANGE_VERBS),
        "relations": frozenset(RELATION_VERBS),
        "construction": CONSTRUCTION_VERBS,
        "objectives": OBJECTIVE_VERBS,
        "battlefield": frozenset((HEAL,)),
        "harvest": frozenset(),
    }
)

SYSTEM_ORDER_CATEGORIES = MappingProxyType(
    {
        "repair": "economy",
        "cancel_build": "economy",
        "rally": "production",
        "cancel_job": "production",
        "buy": "exchange",
        "sell": "exchange",
        "tribute": "exchange",
        "trade": "exchange",
        **{verb: "diplomacy" for verb in DIPLOMACY},
        **{verb: "gate" for verb in GATES},
        "take_relic": "objective",
        "store_relic": "objective",
        "drop_relic": "objective",
        HEAL: "support",
        RESIGN: "endgame",
    }
)


def _enabled_system_verbs(view: View) -> frozenset[str]:
    modules = getattr(view, "modules", ())
    if not modules:
        return frozenset()
    allowed = set()
    for name in modules:
        allowed.update(SYSTEM_MODULE_VERBS.get(name, ()))
    return frozenset(allowed)


def classify_order(order: Order | Mapping[str, object], *, modules=None) -> str:
    """Classify an order by verb semantics without assuming player, team or map layout.

    When ``modules`` is omitted, both core verbs and optional system module verbs are
    classified. When ``modules`` is given (e.g. ``view.modules``), optional verbs are
    accepted only if their owning module is present in ``modules``.
    """
    parsed = parse_order(order)
    base = ORDER_CATEGORIES.get(parsed.verb)
    if base is not None:
        return base
    if modules is not None:
        require(
            not isinstance(modules, (str, bytes, Mapping)),
            "modules must be a sequence of system module names",
        )
        names = tuple(modules)
        require(all(type(name) is str and name in SYSTEMS for name in names), "unknown system module")
        enabled = set().union(*(SYSTEM_MODULE_VERBS[name] for name in names)) if names else set()
        require(parsed.verb in enabled, f"verb {parsed.verb!r} is not enabled by modules {names}")
    category = SYSTEM_ORDER_CATEGORIES.get(parsed.verb)
    require(category is not None, f"unknown verb: {parsed.verb}")
    return category


def _max_steps(value: int | None) -> int | None:
    return None if value is None else integer(value, 1)


def _check_flag(value: bool) -> bool:
    require(type(value) is bool, "check_intents must be boolean")
    return value


def _check_system_order(space: IntentSpace, order: Order) -> Order:
    parsed = parse_order(order)
    view = space.view
    actor = space.own.get(parsed.actor)
    require(actor is not None and not actor.inside, "actor unavailable")
    prepare_orders(view, (parsed,), 1)
    verb = parsed.verb
    others = set(view.active_players) - {view.owner}
    if verb in ("buy", "sell"):
        require(parsed.target == 0 and parsed.point is None, f"invalid {verb} order")
    elif verb == "tribute":
        require(parsed.point is None, "invalid tribute order")
    elif verb == "trade":
        require(parsed.point is None and parsed.item == "", "invalid trade order")
    elif verb in DIPLOMACY:
        require(parsed.point is None and parsed.item == "", f"invalid {verb} order")
    elif verb in ("gate_lock", "gate_unlock"):
        require(
            parsed.target == 0 and parsed.point is None and parsed.item == "",
            f"invalid {verb} order",
        )
    elif verb in ("gate_allow", "gate_revoke"):
        require(
            parsed.target in others and parsed.point is None and parsed.item == "",
            f"invalid {verb} order",
        )
    elif verb in ("repair", "store_relic"):
        require(parsed.point is None and parsed.item == "", f"invalid {verb} order")
        require(not space.own[parsed.target].inside, "target unavailable")
    elif verb == "cancel_build":
        require(
            parsed.target == 0 and parsed.point is None and parsed.item == "",
            "invalid cancel_build order",
        )
    elif verb == "rally":
        require(parsed.target == 0 and parsed.item == "", "invalid rally order")
        if parsed.point is not None:
            require(space.grid.contains(parsed.point), "invalid point")
    elif verb == "cancel_job":
        require(parsed.point is None and parsed.item == "", "invalid cancel_job order")
    elif verb == "take_relic":
        require(parsed.point is None and parsed.item == "", "invalid take_relic order")
        objectives = getattr(view, "objectives", None)
        if objectives is not None:
            known = {r.id for r in objectives.relics} | {r.id for r in objectives.relic_memory}
            require(parsed.target in known, "unknown relic")
    elif verb == "drop_relic":
        require(parsed.target == 0 and parsed.item == "", "invalid drop_relic order")
        if parsed.point is not None:
            require(space.grid.contains(parsed.point), "invalid point")
    elif verb == HEAL:
        require(parsed.point is None and parsed.item == "", "invalid heal order")
        own_target = space.own.get(parsed.target)
        require(own_target is None or not own_target.inside, "target unavailable")
    return parsed


def _normalize_batch(space: IntentSpace, raw) -> tuple[Order, ...]:
    require(not isinstance(raw, (dict, str, bytes)), "expected a sequence of orders")
    orders = [parse_order(item) if isinstance(item, dict) else item for item in raw]
    enabled_system = _enabled_system_verbs(space.view)
    if not enabled_system:
        return space.check(orders)
    seen_actors = set()
    base_entries = []
    system_entries = []
    for idx, order in enumerate(orders):
        require(type(order) is Order, "expected sim.Order")
        actor = order.actor
        require(
            type(actor) is int and actor in space.own and actor not in seen_actors,
            "invalid or repeated actor",
        )
        seen_actors.add(actor)
        if type(order.verb) is str and order.verb in enabled_system:
            system_entries.append((idx, order))
        else:
            base_entries.append((idx, order))
    checked = {}
    if base_entries:
        base_checked = space.check([order for _, order in base_entries])
        for (idx, _), clean in zip(base_entries, base_checked, strict=True):
            checked[idx] = clean
    for idx, order in system_entries:
        checked[idx] = _check_system_order(space, order)
    return tuple(checked[idx] for idx in range(len(orders)))


@dataclass(frozen=True, slots=True)
class SeatStep:
    """Single-seat step output. Contains only this seat's public view, orders and receipts."""

    seat: int
    turn: int
    tick: int
    time: float
    view: View
    orders: tuple[Order, ...]
    receipts: tuple[Receipt, ...]
    next_view: View
    defeated: bool
    terminated: bool
    truncated: bool
    reward: None = field(default=None, init=False)


class SeatHandle:
    """Read-only view port restricted to one externally controlled seat."""

    __slots__ = ("_adapter", "_seat")

    def __init__(self, adapter: SessionAdapter, seat: int):
        self._adapter = adapter
        self._seat = adapter._require_manual(seat)

    @property
    def seat(self) -> int:
        return self._seat

    @property
    def active(self) -> bool:
        return self._seat in self._adapter.required

    @property
    def terminated(self) -> bool:
        return self._adapter.terminated

    @property
    def truncated(self) -> bool:
        return self._adapter.truncated

    @property
    def done(self) -> bool:
        return self._adapter.done

    def observe(self) -> View:
        return self._adapter.observe(self._seat)

    def receipts(self) -> tuple[Receipt, ...]:
        return self._adapter.receipts(self._seat)

    def space(self) -> IntentSpace:
        return self._adapter.space(self._seat)


class SessionAdapter:
    """Synchronous multi-seat training interface over sim.session.Session."""

    def __init__(self):
        raise TypeError("use SessionAdapter.match, arena, scenario, create, load or loads")

    @classmethod
    def _wrap(
        cls,
        session: Session,
        *,
        max_steps: int | None,
        check_intents: bool,
        factories=None,
        limits: Limits = Limits(),
    ) -> SessionAdapter:
        self = cls.__new__(cls)
        self._session = session
        self._spec = deepcopy(session._spec)
        self._rules = session._world.rules
        self._limits = limits
        self._factories = None if factories is None else dict(factories)
        self._manual_template = session.manual
        self._policy_templates = {
            seat: copy_policy(policy) for seat, policy in session._policies.items()
        }
        self._max_steps = _max_steps(max_steps)
        self._check_intents = _check_flag(check_intents)
        return self

    @classmethod
    def create(
        cls,
        mode: str,
        config,
        *,
        manual=None,
        policies=None,
        seed: int | None = None,
        reverse: bool = False,
        interval: float | None = None,
        rules=None,
        book=None,
        factories=None,
        max_steps: int | None = None,
        check_intents: bool = True,
        limits: Limits = Limits(),
    ) -> SessionAdapter:
        _max_steps(max_steps)
        _check_flag(check_intents)
        session = Session.create(
            mode,
            config,
            manual=manual,
            policies=policies,
            seed=seed,
            reverse=reverse,
            interval=interval,
            rules=rules,
            book=book,
            factories=factories,
            limits=limits,
        )
        return cls._wrap(
            session,
            max_steps=max_steps,
            check_intents=check_intents,
            factories=factories,
            limits=limits,
        )

    @classmethod
    def match(cls, config=None, **options) -> SessionAdapter:
        return cls.create("match", {} if config is None else config, **options)

    @classmethod
    def arena(cls, config, **options) -> SessionAdapter:
        return cls.create("arena", config, **options)

    @classmethod
    def scenario(cls, config, **options) -> SessionAdapter:
        return cls.create("scenario", config, **options)

    @classmethod
    def _from_loaded(
        cls,
        session: Session,
        *,
        manual,
        policies,
        max_steps: int | None,
        check_intents: bool,
        factories,
        limits: Limits,
    ) -> SessionAdapter:
        if manual is not None:
            session.control(manual=manual, policies=policies)
        return cls._wrap(
            session,
            max_steps=max_steps,
            check_intents=check_intents,
            factories=factories,
            limits=limits,
        )

    @classmethod
    def load(
        cls,
        path,
        *,
        expected: str | None = None,
        at: int | None = None,
        manual=None,
        policies=None,
        factories=None,
        max_steps: int | None = None,
        check_intents: bool = True,
        limits: Limits = Limits(),
    ) -> SessionAdapter:
        _max_steps(max_steps)
        _check_flag(check_intents)
        session = Session.load(
            path,
            limits=limits,
            expected=expected,
            at=at,
            factories=factories,
            policies=None if manual is not None else policies,
        )
        return cls._from_loaded(
            session,
            manual=manual,
            policies=policies,
            max_steps=max_steps,
            check_intents=check_intents,
            factories=factories,
            limits=limits,
        )

    @classmethod
    def loads(
        cls,
        data: bytes | str,
        *,
        expected: str | None = None,
        at: int | None = None,
        manual=None,
        policies=None,
        factories=None,
        max_steps: int | None = None,
        check_intents: bool = True,
        limits: Limits = Limits(),
    ) -> SessionAdapter:
        _max_steps(max_steps)
        _check_flag(check_intents)
        session = Session.loads(
            data,
            limits=limits,
            expected=expected,
            at=at,
            factories=factories,
            policies=None if manual is not None else policies,
        )
        return cls._from_loaded(
            session,
            manual=manual,
            policies=policies,
            max_steps=max_steps,
            check_intents=check_intents,
            factories=factories,
            limits=limits,
        )

    @classmethod
    def verify(cls, path, *, expected: str | None = None, limits: Limits = Limits(), factories=None) -> Step:
        return Session.verify(path, expected=expected, limits=limits, factories=factories)

    @classmethod
    def replay(
        cls, path, seat: int, *, expected: str | None = None, limits: Limits = Limits(), factories=None
    ) -> tuple[Frame, ...]:
        return Session.replay(path, seat, expected=expected, limits=limits, factories=factories)

    def _require_manual(self, seat: int) -> int:
        require(type(seat) is int and seat in self._session.manual, "seat is not externally controlled")
        return seat

    @property
    def seats(self) -> tuple[int, ...]:
        return self._session.seats

    @property
    def manual(self) -> tuple[int, ...]:
        return self._session.manual

    @property
    def active(self) -> tuple[int, ...]:
        return () if self.done else self._session.active

    @property
    def required(self) -> tuple[int, ...]:
        return () if self.done else self._session.required

    @property
    def steps(self) -> int:
        return self._session.turn.index

    @property
    def max_steps(self) -> int | None:
        return self._max_steps

    @property
    def check_intents(self) -> bool:
        return self._check_intents

    @property
    def tick(self) -> int:
        return self._session.tick

    @property
    def hz(self) -> int:
        return self._session.hz

    @property
    def time(self) -> float:
        return self._session.time

    @property
    def interval_ticks(self) -> int:
        return self._session.interval_ticks

    @property
    def terrain(self) -> tuple[str, ...]:
        return self._session.terrain

    @property
    def modules(self) -> tuple[str, ...]:
        systems = self._session._world.systems
        return () if systems is None else tuple(systems.modules)

    @property
    def terminated(self) -> bool:
        return self._session.turn.status in ("win", "draw")

    @property
    def truncated(self) -> bool:
        if self.terminated:
            return False
        if self._session.turn.status == "timeout":
            return True
        return self._max_steps is not None and self.steps >= self._max_steps

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def truncation_reason(self) -> str:
        if not self.truncated:
            return ""
        return "timeout" if self._session.turn.status == "timeout" else "max_steps"

    @property
    def checksum(self) -> str:
        return self._session.checksum

    def observe(self, seat: int) -> View:
        return self._session.observe(self._require_manual(seat))

    def observations(self) -> dict[int, View]:
        return {seat: self._session.observe(seat) for seat in self.manual}

    def receipts(self, seat: int) -> tuple[Receipt, ...]:
        return self._session.receipts(self._require_manual(seat))

    def space(self, seat: int) -> IntentSpace:
        return IntentSpace(self.observe(seat), self.terrain, self._rules)

    def seat(self, seat: int) -> SeatHandle:
        return SeatHandle(self, seat)

    def reset(self, *, seed: int | None = None) -> dict[int, View]:
        """Start a fresh episode at tick 0 from the embedded specification."""
        spec = self._spec
        new_seed = spec["seed"] if seed is None else integer(seed)
        session = Session.create(
            spec["mode"],
            deepcopy(spec["config"]),
            manual=self._manual_template,
            policies=self._policy_templates,
            seed=new_seed,
            reverse=spec["reverse"],
            interval=spec["interval"],
            rules=deepcopy(spec["rules"]),
            book=deepcopy(spec["book"]),
            factories=self._factories,
            limits=self._limits,
        )
        self._spec["seed"] = new_seed
        self._session = session
        self._rules = session._world.rules
        return self.observations()

    def control(self, *, manual=(), policies=None) -> SessionAdapter:
        """Replace seat ownership mid-episode. Unassigned seats keep native controllers or hold."""
        self._session.control(manual=manual, policies=policies)
        self._manual_template = self._session.manual
        self._policy_templates = {
            seat: copy_policy(policy) for seat, policy in self._session._policies.items()
        }
        return self

    def resume(self, *, max_steps: int | None = None, extra_steps: int | None = None) -> dict[int, View]:
        """Continue an episode stopped only by max_steps; finished or timed-out sessions stay closed."""
        require(not self._session.done, "cannot continue a finished session")
        if extra_steps is not None:
            require(max_steps is None, "pass either max_steps or extra_steps")
            self._max_steps = self.steps + integer(extra_steps, 1)
        elif max_steps is not None:
            limit = integer(max_steps, 1)
            require(limit > self.steps, "max_steps must exceed current steps")
            self._max_steps = limit
        else:
            self._max_steps = None
        return self.observations()

    def fork(
        self,
        *,
        manual=None,
        policies=None,
        max_steps=_UNSET,
        check_intents=_UNSET,
    ) -> SessionAdapter:
        """Create an independent branch from the current state."""
        new_max = self._max_steps if max_steps is _UNSET else _max_steps(max_steps)
        new_check = self._check_intents if check_intents is _UNSET else _check_flag(check_intents)
        child_session = self._session.fork(manual=manual, policies=policies)
        child = self.__class__.__new__(self.__class__)
        child._session = child_session
        child._spec = deepcopy(self._spec)
        child._rules = self._rules
        child._limits = self._limits
        child._factories = None if self._factories is None else dict(self._factories)
        if manual is not None or policies is not None:
            child._manual_template = child_session.manual
            child._policy_templates = {
                seat: copy_policy(policy) for seat, policy in child_session._policies.items()
            }
        else:
            child._manual_template = self._manual_template
            child._policy_templates = {
                seat: copy_policy(policy) for seat, policy in self._policy_templates.items()
            }
        child._max_steps = new_max
        child._check_intents = new_check
        return child

    def step(self, actions=None, *, ticks: int | None = None) -> dict[int, SeatStep]:
        """Commit one simultaneous batch for every active externally controlled seat."""
        require(not self.done, "episode is closed")
        actions = {} if actions is None else actions
        required = self.required
        require(
            isinstance(actions, Mapping)
            and all(type(seat) is int for seat in actions)
            and set(actions) == set(required),
            f"expected one command list per active manual seat {required}",
        )
        if ticks is not None:
            ticks = integer(ticks, 1)
        if self._check_intents:
            submitted = {seat: _normalize_batch(self.space(seat), actions[seat]) for seat in required}
        else:
            submitted = {seat: actions[seat] for seat in required}
        before = {seat: self._session.observe(seat) for seat in self.manual}
        self._session.step(submitted, ticks=ticks)
        terminated = self.terminated
        truncated = self.truncated
        result = {}
        for seat in self.manual:
            frame = self._session.frame(seat)
            next_view = frame.view
            result[seat] = SeatStep(
                seat=seat,
                turn=frame.step.index,
                tick=frame.step.tick,
                time=frame.step.time,
                view=before[seat],
                orders=frame.orders,
                receipts=frame.receipts,
                next_view=next_view,
                defeated=seat not in next_view.active_players,
                terminated=terminated,
                truncated=truncated,
            )
        return result

    def dumps(self) -> bytes:
        return self._session.dumps()

    def save(self, path) -> str:
        return self._session.save(path)

    def report(self) -> dict:
        """Return the raw referee report only after the episode has terminated or truncated."""
        require(self.done, "raw report is only available after episode ends")
        return self._session.referee_report()


__all__ = [
    "IntentSpace",
    "Limits",
    "ORDER_CATEGORIES",
    "Receipt",
    "ReplayError",
    "SYSTEM_MODULE_VERBS",
    "SYSTEM_ORDER_CATEGORIES",
    "SeatHandle",
    "SeatStep",
    "Session",
    "SessionAdapter",
    "classify_order",
]
