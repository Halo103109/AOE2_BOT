"""A transport-free, observation-only boundary for a future model suggestion.

A trusted caller constructs a menu from its own visible state. No strings from
the model, clocks, model choices, or game callbacks can submit a command here.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

from .protocol import Session, require

ALLOWED = {1: "archer", 2: "skirmisher"}


def number(value, low=0, high=2**31 - 1):
    return type(value) is int and low <= value <= high


@dataclass(frozen=True, slots=True)
class Menu:
    """An explicit allowlist. The caller must already have checked legality."""
    producer: int
    version: int
    age: int
    stock: tuple[int, int, int, int]
    free_population: int
    choices: tuple[int, ...]
    default_id: int

    def __post_init__(self):
        require(number(self.producer, 1) and number(self.version, 1)
                and number(self.age, 1, 4) and number(self.free_population)
                and type(self.stock) is tuple and len(self.stock) == 4
                and all(number(n) for n in self.stock), "invalid visible state")
        require(type(self.choices) is tuple and 1 <= len(self.choices) <= len(ALLOWED)
                and all(number(v, 1) and v in ALLOWED for v in self.choices)
                and len(set(self.choices)) == len(self.choices)
                and number(self.default_id, 1) and self.default_id in self.choices, "invalid menu")

    def payload(self):
        food, wood, gold, stone = self.stock
        return json.dumps(dict(visible=dict(age=self.age, food=food, wood=wood,
                              gold=gold, stone=stone, free_population=self.free_population),
                               choices=[dict(id=v, unit=ALLOWED[v]) for v in self.choices],
                               default_id=self.default_id), separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class Ticket:
    session: Session
    generation: int
    sequence: int
    game_s: int
    monotonic_ns: int
    menu: Menu


@dataclass(frozen=True, slots=True)
class Observation:
    reason: str
    local_id: int | None
    proposed_id: int | None = None


def parse_choice(text, choices):
    def exact(items):
        require(len(items) == 1 and items[0][0] == "choice_id", "only choice_id is allowed")
        return dict(items)
    require(type(text) is str and len(text) <= 96 and text.isascii(), "invalid model output")
    data = json.loads(text, object_pairs_hook=exact)
    require(type(data) is dict, "invalid object")
    selected = data["choice_id"]
    require(number(selected) and (selected == 0 or selected in choices), "illegal choice")
    return selected


class Shadow:
    """One seat. The only action retained by the caller is the live local default."""
    def __init__(self, session, *, generation=1, game_ttl=30, wall_ttl=10):
        require(type(session) is Session and number(generation, 1)
                and number(game_ttl, 1, 60) and number(wall_ttl, 1, 60), "bad limits")
        self.session, self.generation = session, generation
        self.game_ttl, self.wall_ttl = game_ttl, wall_ttl
        self.sequence = 0
        self.current = None
        self.last_clock = (0, 0)

    def clock(self, game_s, wall_ns):
        require(number(game_s) and number(wall_ns, 0, 2**63 - 1), "invalid clock")
        if game_s < self.last_clock[0] or wall_ns < self.last_clock[1]:
            self.current = None
            raise ValueError("clock moved backwards")
        self.last_clock = game_s, wall_ns

    def _expired(self, game_s, wall_ns):
        return (game_s - self.current.game_s >= self.game_ttl
                or wall_ns - self.current.monotonic_ns >= self.wall_ttl * 10**9)

    def open(self, menu, *, game_s, wall_ns):
        self.clock(game_s, wall_ns)
        require(type(menu) is Menu and len(menu.choices) > 1 and menu.free_population > 0,
                "no live alternative")
        require(self.current is None or self._expired(game_s, wall_ns), "request outstanding")
        self.sequence += 1
        self.current = Ticket(self.session, self.generation, self.sequence, game_s, wall_ns, menu)
        return self.current, menu.payload()

    def reload(self, generation):
        require(number(generation, self.generation + 1), "stale generation")
        self.generation, self.current, self.last_clock = generation, None, (0, 0)

    def check(self, ticket, live, *, game_s, wall_ns):
        """Expire on a missing/changed live menu even when there is no reply yet."""
        require(live is None or type(live) is Menu, "invalid current menu")
        self.clock(game_s, wall_ns)
        local = live.default_id if live is not None else None
        if self.current is None or ticket is not self.current:
            return Observation("stale", local)
        if self._expired(game_s, wall_ns):
            self.current = None
            return Observation("timeout", local)
        if live != ticket.menu:
            self.current = None
            return Observation("menu_changed", local)
        return None

    def observe(self, ticket, text, live, *, game_s, wall_ns):
        """Return diagnostics only. Foreign or duplicate returns cannot consume a newer ticket."""
        require(type(live) is Menu, "current menu required")
        rejected = self.check(ticket, live, game_s=game_s, wall_ns=wall_ns)
        if rejected is not None:
            return rejected
        self.current = None
        if text is None:
            return Observation("unavailable", live.default_id)
        try:
            choice = parse_choice(text, live.choices)
        except ValueError:
            return Observation("invalid", live.default_id)
        if not choice:
            return Observation("abstained", live.default_id)
        return Observation("same" if choice == live.default_id else "different", live.default_id, choice)
