"""Multi-seat training loop. This module depends only on the public simulator and Python."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from types import FunctionType

from sim import Order, Rules, View, arena, match, reset
from sim.rules import integer, number

from .actions import IntentSpace, require

NATIVE = "native"
PASSIVE = "passive"


def _policy(value):
    if type(value) is str:
        require(value in (NATIVE, PASSIVE), "unknown policy")
        return value
    require(callable(value), "expected a callable policy")
    clone = deepcopy(value)
    if clone is value:
        # deepcopy() aliases functions. Restrict that case to trusted pure functions.
        require(
            type(value) is FunctionType
            and not value.__closure__
            and not value.__dict__
            and not value.__defaults__
            and not value.__kwdefaults__,
            "use a deepcopyable callable object for policy state",
        )
    return clone


def _roles(mapping):
    result = {}
    for k, policy in (mapping or {}).items():
        result[integer(k, 1)] = _policy(policy)
    return result


def _name(value):
    return value if type(value) is str else "callback"


def _mode(game):
    if isinstance(game, arena.Arena):
        return "arena", asdict(game), game.interval
    if isinstance(game, match.Match):
        return "match", asdict(game), game.interval
    if isinstance(game, (str, Path)):
        game = json.loads(Path(game).read_text(encoding="utf8"))
    require(isinstance(game, dict) and game.get("schema") == "sim.scenario.v1", "unsupported game")
    return "scenario", deepcopy(game), 1


def _game(plan):
    cfg = deepcopy(plan["game"])
    if plan["mode"] == "arena":
        for key in ("left", "right"):
            cfg[key] = arena.Army(**cfg[key])
        return arena.Arena(**cfg)
    if plan["mode"] == "match":
        return match.Match(**cfg)
    require(plan["mode"] == "scenario", "unknown game mode")
    return cfg


def _start(plan):
    game = _game(plan)
    params = dict(rules=Rules.from_dict(plan["rules"]), seed=plan["seed"], trace=False)
    if plan["mode"] == "scenario":
        return reset(game, **params), {}
    params["reverse"] = plan["reverse"]
    if plan["mode"] == "arena":
        return arena.setup(game, **params)
    return match.setup(game, book=deepcopy(plan["book"]), **params)


@dataclass(frozen=True, slots=True)
class Transition:
    """One seat's data. Actions are intents, not privileged confirmations of execution."""

    view: View
    actions: tuple[Order, ...]
    teacher: tuple[Order, ...] | None
    next_view: View
    inactive: bool
    terminated: bool
    truncated: bool
    reward: None = field(default=None, init=False)


@dataclass(frozen=True, slots=True)
class _Batch:
    orders: dict
    teachers: dict
    receipts: tuple


@dataclass(frozen=True, slots=True)
class Snapshot:
    _copy: "Environment"

    def fork(self):
        return deepcopy(self._copy)


class Environment:
    """Synchronous decision steps. One action list for each active learning seat."""

    def __init__(
        self,
        game,
        *,
        agents=None,
        opponents=None,
        teachers=None,
        seed=None,
        reverse=False,
        interval=None,
        max_steps=None,
        rules=None,
        book=None,
    ):
        mode, cfg, default_interval = _mode(game)
        require(type(reverse) is bool and (not reverse or mode != "scenario"), "invalid mirror")
        require(book is None or mode == "match", "openings only apply to matches")
        if rules is None or isinstance(rules, (str, Path)):
            rules = Rules.load(rules)
        require(isinstance(rules, Rules), "expected Rules or a rules file")
        if max_steps is not None:
            integer(max_steps, 1)
        self._definition = dict(
            mode=mode,
            game=cfg,
            reverse=reverse,
            rules=rules.export(),
            book=deepcopy(match.openings(book)) if mode == "match" else None,
            seed=integer(cfg.get("seed", 0) if seed is None else seed),
            interval=number(default_interval if interval is None else interval, 0.001),
            max_steps=max_steps,
        )
        self._requested = None if agents is None else tuple(integer(k, 1) for k in agents)
        self._opponents = _roles(opponents)
        self._teachers = _roles(teachers)
        self.reset()

    def reset(self, *, seed=None):
        if seed is not None:
            self._definition["seed"] = integer(seed)
        world, native = _start(self._definition)
        step = self._definition["interval"] * world.hz
        require(float(step).is_integer(), "interval must align with physical ticks")
        if self._requested is None:
            self._requested = tuple(k for k in world.players if k not in self._opponents)
        agents = set(self._requested)
        require(
            agents and len(agents) == len(self._requested) and agents <= world.players.keys(),
            "expected distinct known learning seats",
        )
        remaining = world.players.keys() - agents
        require(
            self._opponents.keys() <= remaining and self._teachers.keys() <= agents,
            "a seat cannot be an opponent and a learner",
        )
        for k in sorted(remaining):
            self._opponents.setdefault(k, NATIVE)

        def initialize(roles):
            active = {}
            for k, policy in roles.items():
                if _name(policy) == NATIVE:
                    require(k in native, "a custom scenario needs an explicit policy or PASSIVE")
                    active[k] = native[k]
                else:
                    active[k] = _policy(policy)
            return active

        self._bots = initialize(self._opponents)
        self._labels = initialize(self._teachers)
        self._world = world
        self._views = {}
        self._nodes = {}
        self._every = int(step)
        self._agents = tuple(sorted(agents))
        self._history = {seat: [] for seat in self.agents}
        self._batches = []
        self._pending = {}
        self._terminated = self._truncated = False
        return {k: self.observe(k) for k in self.agents}

    @property
    def agents(self):
        return self._agents

    @property
    def active(self):
        return tuple(k for k in self.agents if not self.done and not self._world.players[k].defeated)

    @property
    def terminated(self):
        return self._terminated

    @property
    def truncated(self):
        return self._truncated

    @property
    def done(self):
        return self.terminated or self.truncated

    @property
    def steps(self):
        return len(self._batches)

    @property
    def terrain(self):
        return self._world.grid.rows

    def _view(self, seat):
        """World resources are remembered in first-sighting order for each observer."""
        if seat not in self._views:
            raw = self._world.observe(seat)
            handles = {n[0]: -i for i, n in enumerate(raw.resources, 1)}
            self._nodes[seat] = {handle: key for key, handle in handles.items()}
            if handles:

                def local(unit):
                    if unit.order.verb == "gather":
                        unit = replace(
                            unit, order=replace(unit.order, target=handles[unit.order.target])
                        )
                    if unit.resource_id:
                        unit = replace(unit, resource_id=handles[unit.resource_id])
                    return unit

                nodes = tuple((handles[n[0]], *n[1:]) for n in raw.resources)
                raw = replace(raw, own=tuple(map(local, raw.own)), resources=nodes)
            self._views[seat] = raw
        return self._views[seat]

    def observe(self, seat):
        require(type(seat) is int and seat in self.agents, "not a learning seat")
        return self._view(seat)

    def space(self, seat):
        return IntentSpace(self.observe(seat), self.terrain, self._world.rules)

    def _ask(self, seat, policy):
        view = self._view(seat)
        if _name(policy) == PASSIVE:
            return policy, ()
        copy = deepcopy(policy)
        orders = IntentSpace(view, self.terrain, self._world.rules).check(copy(view))
        return copy, orders

    def teacher(self, seat):
        require(
            type(seat) is int and seat in self.active and seat in self._labels,
            "no active teacher for this seat",
        )
        if seat not in self._pending:
            self._pending[seat] = self._ask(seat, self._labels[seat])
        return self._pending[seat][1]

    def step(self, actions):
        return self._advance(actions)

    def _advance(self, actions, recorded=None):
        require(not self.done, "episode is closed")
        require(
            isinstance(actions, dict)
            and all(type(k) is int for k in actions)
            and set(actions) == set(self.active),
            "send one list per active learning seat",
        )
        world = self._world
        before = {k: self.observe(k) for k in self.agents}
        joint = {k: self.space(k).check(actions[k]) for k in self.active}
        labels, bots = {}, {}
        # A recording can supply custom callback output as data. Never load callback code.
        for k in self.active:
            if k not in self._teachers:
                continue
            if recorded and _name(self._teachers[k]) == "callback":
                labels[k] = self.space(k).check(recorded.teachers[k])
            else:
                labels[k] = self.teacher(k)
        for k in sorted(self._bots):
            if world.players[k].defeated:
                continue
            if recorded and _name(self._opponents[k]) == "callback":
                space = IntentSpace(self._view(k), self.terrain, world.rules)
                joint[k] = space.check(recorded.orders[k])
            else:
                bots[k], joint[k] = self._ask(k, self._bots[k])
        if recorded:
            require(joint == recorded.orders and labels == recorded.teachers, "policy replay mismatch")
        end = min(world.limit, world.tick + self._every)
        submitted = {
            k: tuple(
                replace(o, target=self._nodes[k][o.target]) if o.verb == "gather" else o for o in orders
            )
            for k, orders in joint.items()
        }
        receipts = world.advance(submitted, until=end / world.hz)
        self._views.clear()
        self._nodes.clear()
        self._batches.append(_Batch(joint, labels, receipts))
        self._bots.update(bots)
        self._labels.update({k: controller for k, (controller, _) in self._pending.items()})
        self._pending.clear()
        limit = self._definition["max_steps"]
        status = world.outcome["status"] if world.outcome else None
        self._terminated = status in ("win", "draw")
        self._truncated = not self.terminated and (
            status == "timeout" or (limit is not None and self.steps >= limit)
        )
        result = {}
        for k in self.agents:
            result[k] = Transition(
                before[k],
                joint.get(k, ()),
                labels.get(k),
                self.observe(k),
                world.players[k].defeated,
                self.terminated,
                self.truncated,
            )
            self._history[k].append(result[k])
        return result

    def trajectory(self, seat):
        require(type(seat) is int and seat in self.agents, "not a learning seat")
        return tuple(self._history[seat])

    def snapshot(self):
        return Snapshot(deepcopy(self))

    def fork(self, snapshot=None):
        return deepcopy(self) if snapshot is None else snapshot.fork()
