"""Trusted one-seat, ordinary 1v1 adapter. No game construction, loop, fit or save.

Bind a fresh Campaign to *one* registered slot. The caller owns scheduling and
persistence. Only Campaign.step sends orders. Only a closed trial reads endings.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import ceil, isfinite

from training.loop.comparison import ending
from training.loop.protocol import digest, label

from .archive import DiagnosticRegistration, Registration, _check_execution
from .batch import Episode
from .comparison import Conditions, Fixture, Manifest, Played
from .endgame import Tail, settle
from .features import VERSION as VIEW
from .menu import MAX_ACTORS, MAX_PLANS, check
from .seat import stream_seed
from .settlement import FieldReceipt, _reconcile
from .survey import VERSION as SURVEY

VERSION = "ordinary-campaign-4"


@dataclass(frozen=True)
class Identity:
    match: str
    generation: int
    model: str
    exclusive: tuple[str, ...]
    conditions: Conditions
    fixture: Fixture

    def registration(self, plan):
        return Registration(plan, self.match, self.fixture, self.conditions,
                            self.model, self.generation, self.exclusive)


def _settings(driver, seat):
    """Small stable facts checked on every barrier, never a game-state digest."""
    game = driver.game
    s, p = game._session, driver.players[seat]
    modes = tuple((k, tuple(sorted(game._states[k].modes.items()))) for k in s.seats)
    check(type(p.greedy) is bool and type(p.diversions) is bool
          and type(p.temperature) in (int, float) and isfinite(p.temperature) and p.temperature > 0,
          "invalid inference")
    return (p.identity, p.version, p.seed, p.ttl, p.save_ticks, p._exclusive, p.diversions,
            s._spec["reverse"], s._spec["seed"], p.greedy, float(p.temperature), SURVEY if seat in driver._surveys else "no-tiles",
            s.hz, s.interval_ticks, modes, tuple(game._governors[k].name for k in s.seats))


@dataclass(frozen=True)
class Slot:
    conditions: Conditions
    fixture: Fixture
    exclusive: tuple[str, ...]

    def bind(self, driver, *, build, model, plan):
        """Bind a pre-planned training slot to the actual fresh match ID."""
        actual = identify(driver, build=build)
        check(actual.model == model and self == Slot(actual.conditions, actual.fixture, actual.exclusive)
              and not driver.players[self.conditions.seat].greedy
              and driver.game.beat.tick == 0 and actual.generation == 1, "unexpected training match")
        return actual.registration(plan)


def _slot(spec, *, seat, build, stream, rules_id, hz, interval, modes, exclusive, diversions,
          ttl, save_ticks, terrain, greedy, temperature):
    from sim import startup
    from whole_game import VERSION as HOST
    from whole_game.host import SIM_SOURCE

    cfg, book = spec["config"], spec["book"]
    check(startup.ENGINE == SIM_SOURCE and type(build) is str and build.strip()
          and type(seat) is int and seat in (1, 2) and len(cfg["teams"]) == 2
          and type(spec["seed"]) is int and spec["seed"] >= 0
          and spec["mode"] == "match" and not book.get("systems")
          and (not cfg["ages"] or tuple(cfg["ages"]) == (1, 1))
          and type(spec["reverse"]) is bool and cfg["hz"] == hz
          and spec["interval"] * hz == interval, "need ordinary Dark Age match settings")
    check(type(greedy) is type(diversions) is bool and type(ttl) is type(save_ticks) is int
          and min(ttl, save_ticks) > 0 and type(temperature) in (int, float)
          and isfinite(temperature) and temperature > 0
          and all(dict(dict(modes)[seat])[k] == "policy" for k in exclusive), "invalid policy settings")
    plans = tuple(cfg["strategies"] or (book["default"],) * 2)
    check(len(plans) == 2 and all(type(p) is str and p in book["plans"] for p in plans),
          "unknown ordinary plan")
    book_id = digest(book)
    permissions = digest((modes, exclusive, diversions))
    execution = digest((VERSION, HOST, build, terrain, hz, interval, ttl, save_ticks,
                        MAX_ACTORS, MAX_PLANS, plans[seat-1]))
    inference = ("greedy" if greedy else "sample") + "/" + float(temperature).hex()
    conditions = Conditions(startup.ENGINE, rules_id, book_id, execution, permissions,
                            VIEW, inference, ceil(cfg["limit_s"] * hz - 1e-10), seat)
    # Group resource jitter on the same plain layout into a single family.
    # Exact seeds must still agree for each paired slot.
    landscape = book.get("landscape")
    generated = bool(landscape) and landscape.get("enabled", True)
    family = digest(("map-1v1", cfg["terrain"], cfg["spacing"],
                     (landscape, spec["seed"]) if generated else None))
    config = {k: v for k, v in cfg.items() if k != "strategies"}
    parent = digest((config, spec["seed"], book_id, rules_id))
    fixture = Fixture(family, parent, "sim-governor/" + plans[2-seat], spec["reverse"], stream)
    return Slot(conditions, fixture, exclusive)


def preview(config, *, seed, stream, seat, build, modes, ttl, save_ticks, book=None,
            reverse=False, exclusive=(), diversions=False, survey=False, greedy=False,
            temperature=1.):
    """Resolve ordinary settings without constructing a Session, World or controller."""
    from sim import Rules
    from sim.session import Limits
    from sim.session.factory import specification
    from whole_game.authority import Authority
    from .treasury import authority

    check(type(config) is dict and (book is None or type(book) is dict) and type(modes) is dict
          and all(type(k) is int and k in (1, 2) for k in modes)
          and type(survey) is bool, "invalid preview")
    rules = Rules.load()
    spec = specification("match", config, seed, reverse, None, rules, book, Limits())
    full = tuple((k, tuple(sorted(Authority("preview", k, modes.get(k, {})).modes.items())))
                 for k in (1, 2))
    hz = spec["config"]["hz"]
    return _slot(spec, seat=seat, build=build, stream=stream, rules_id=rules.fingerprint,
                 hz=hz, interval=int(spec["interval"] * hz), modes=full, exclusive=authority(exclusive),
                 diversions=diversions, ttl=ttl, save_ticks=save_ticks,
                 terrain=SURVEY if survey else "no-tiles", greedy=greedy, temperature=temperature)


def identify(driver, *, build):
    """Read resolved inputs. build names the independently verified BOT/host code."""
    driver._check()
    game = driver.game
    s = game._session
    check(s.seats == (1, 2) and len(driver.players) == 1 and s.manual == s.seats,
          "need a pinned ordinary 1v1 with one policy seat")
    seat, = driver.players
    p = driver.players[seat]
    spec = s._spec
    cfg, book = spec["config"], spec["book"]
    plans = tuple(cfg["strategies"] or (book["default"],) * 2)
    *_, terrain, hz, interval, modes, names = _settings(driver, seat)
    check(plans == names and all(g.rules.fingerprint == p.rules.fingerprint
                                for g in game._governors.values()), "changed controller or rules")
    slot = _slot(spec, seat=seat, build=build, stream=p.seed, rules_id=p.rules.fingerprint,
                 hz=hz, interval=interval, modes=modes, exclusive=p._exclusive,
                 diversions=p.diversions, ttl=p.ttl, save_ticks=p.save_ticks,
                 terrain=terrain, greedy=p.greedy, temperature=p.temperature)
    return Identity(*p.identity[:2], p.version, p._exclusive, slot.conditions, slot.fixture)


@dataclass(frozen=True)
class Closed:
    status: str
    winners: tuple[int, ...]
    cause: str | None
    tick: int
    result: Episode | Played
    fields: tuple[FieldReceipt, ...]
    diagnostic: dict | None = None
    tail: Tail | None = None


def _terminal(session, events, turns, conditions):
    """Join the sole recorded end to the native turn before assigning a label."""
    t = session.turn
    check(session.done and t.tick == session.tick and 0 < t.tick <= conditions.horizon
          and t.index == turns and len(events) == 1, "incomplete terminal evidence")
    e = events[0]
    wins = t.winners
    check(type(wins) is tuple and len(wins) <= 1 and all(type(k) is int and k in (1, 2)
          for k in wins) and type(e.get("winners")) in (tuple, list)
          and all(type(k) is int for k in e["winners"])
          and type(e.get("actor")) is int and e["actor"] == 0
          and e["tick"] == t.tick and e.get("status") == t.status
          and tuple(e["winners"]) == wins, "terminal event mismatch")
    reason = ending(session)
    check("reason" not in e or e["reason"] == reason, "terminal cause mismatch")
    value = label(t.status, wins, conditions.seat, reason)
    check(value != "unresolved" or t.tick == conditions.horizon or
          (t.status != "timeout" and reason not in ("time", "timeout", "score")), "premature clock")
    return t, reason, value


def _model(policy):
    from .campaign import CampaignPolicy
    from .memory import MemoryPolicy, Recurrent
    from .network import ActorCritic

    if type(policy) is MemoryPolicy:
        model = policy._model
        check(type(model) is Recurrent, "unbound memory")
    else:
        model = getattr(policy.score, "__self__", None)
        check(type(policy) is CampaignPolicy and type(model) is ActorCritic
              and policy.score == model.score and policy.critic == model.critic, "unbound actor")
    check(sha256(model.export()).hexdigest() == model.version == policy.version,
          "policy does not match weights")
    return model


def _clock(session, beat, index, horizon):
    """Only compare committed counters. Do not step, request frames or read the referee."""
    turn = session.turn
    check(all(type(v) is int for v in (turn.tick, beat.tick, session.tick, turn.index))
          and turn.index == index and turn.tick == beat.tick == session.tick
          and 0 <= turn.tick <= horizon and turn.time == turn.tick / session.hz
          and type(session.done) is bool and session.done == (turn.status != "running")
          and (session.done or turn.tick < horizon), "inconsistent session clock")


def _barrier(before, after, session, active, seat, turn, index, horizon):
    """One simultaneous submission, possibly shortened by a deadline or a real end."""
    _clock(session, after, index, horizon)
    elapsed = after.tick - before.tick
    check((before.match_id, before.generation) == (after.match_id, after.generation)
          and 0 < elapsed <= session.interval_ticks and type(turn) is tuple and len(turn) == 2,
          "changed generation or invalid progress")
    records, decisions = turn
    check(type(records) is type(decisions) is dict
          and all(type(k) is int for k in (*records, *decisions))
          and tuple(sorted(records)) == active
          and tuple(decisions) == ((seat,) if seat in active else ())
          and all(type(d.ticks) is int and d.ticks == elapsed for d in decisions.values()),
          "missing or inconsistent barrier")
    deadline = before.tick + session.interval_ticks
    for key in active:
        record = records[key]
        check(record.beat == before and record.seat == key
              and type(record.ticks) is int and record.ticks == elapsed
              and record.awake is (key == seat), "wrong barrier receipt")
        for grant in record.grants.values():
            deadline = min(deadline, grant.expires)
    check(after.tick <= deadline and (session.done or after.tick == deadline),
          "unexplained barrier duration")


def _one_barrier(driver, before, conditions, index, settings):
    """Common native call for trials and bounded diagnostics. Never issues a ticket."""
    g, c = driver.game, conditions
    s, active = g._session, g._session.active
    check(s.manual == s.seats == (1, 2) and s.required == active
          and (index > 1 or active == s.seats), "missing initial or required seat")
    turn = driver.step(before)
    check(driver.game is g and g._session is s and not driver.failed
          and not g._busy and not g._failed and s.manual == s.seats == (1, 2)
          and s.required == s.active and type(s.active) is tuple
          and all(type(k) is int for k in s.active)
          and s.active == tuple(k for k in active if k in s.active)
          and _settings(driver, c.seat) == settings, "changed host during step")
    _barrier(before, g.beat, s, active, c.seat, turn, index, c.horizon)
    return turn


class Trial:
    """Wrap an already registered driver. A step is exactly one existing barrier."""
    def __init__(self, driver, ticket, *, build, expected, lookup=None, fixture=False):
        from sim.session import Session
        from whole_game.host import WholeGame
        from .bridge import Campaign
        from .integration import authorize

        check(type(fixture) is bool, "invalid fixture switch")
        if fixture:
            check(type(ticket) is not DiagnosticRegistration and lookup is None
                  and not isinstance(driver.game._session, Session),
                  "fixtures cannot drive a real session")
        else:
            if type(ticket) is DiagnosticRegistration:
                from .diagnostic import check_ticket
                check(lookup is None, "diagnostic cannot use an approval")
                check_ticket(driver, ticket, build=build, expected=expected)
            else:
                authorize(lookup, expected=build)
            check(type(driver) is Campaign and type(driver.game) is WholeGame
                  and type(driver.game._session) is Session, "need the accepted native host")
        identity = identify(driver, build=build)
        c, f = identity.conditions, identity.fixture
        self._game = driver.game
        self._session = driver.game._session
        policy = driver.players[c.seat]
        check(self._game.beat.tick == 0 and self._session.tick == 0
              and self._session.turn.index == 0 and not self._session.done
              and identity.generation == 1, "need a fresh match")
        if type(ticket) in (Registration, DiagnosticRegistration):
            check(not policy.greedy and ticket.key == expected
                  and vars(ticket) == vars(identity.registration(ticket.plan)), "wrong training slot")
        else:
            check(type(ticket) is Manifest and ticket.digest == expected and c == ticket.conditions
                  and f in ticket.fixtures and identity.model in (ticket.before, ticket.after),
                  "wrong evaluation slot")
        self._model = _model(policy)
        self._driver, self._policy, self._ticket = driver, policy, ticket
        self._identity, self._build, self._expected = identity, build, expected
        self._settings = _settings(driver, c.seat)
        modes = self._game._states[c.seat].modes
        can_save = all(modes[k] == "policy" for k in ("production", "construction", "upgrade"))
        self._save_ticks = policy.save_ticks if can_save else 0
        self._controllers = policy.score, policy.critic
        self._beat = self._game.beat
        self._turns, self._timeline = [], []
        self._active = (1, 2)
        self._native = not fixture
        self._closed = False
        _clock(self._session, self._beat, 0, c.horizon)

    def _check(self):
        d, g, s = self._driver, self._game, self._session
        k = self._identity.conditions.seat
        check(not self._closed, "closed or failed trial")
        check(d.game is g and g._session is s and g.beat == self._beat and s.tick == self._beat.tick
              and s.seats == s.manual == (1, 2) and s.required == s.active
              and type(s.active) is tuple and all(type(key) is int for key in s.active)
              and s.active == self._active and s.turn.index == len(self._turns) == len(self._timeline)
              and tuple(d.players) == (k,)
              and d.players[k] is self._policy and _settings(d, k) == self._settings
              and self._controllers == (self._policy.score, self._policy.critic),
              "changed trial or skipped barrier")
        _clock(s, self._beat, len(self._turns), self._identity.conditions.horizon)

    def step(self):
        """No manual overrides, no hidden inputs and no retry after uncertain submission."""
        self._check()
        check(not self._session.done, "match ended")
        self._closed = True
        turn = _one_barrier(self._driver, self._beat, self._identity.conditions,
                            len(self._turns) + 1, self._settings)
        self._turns.append(turn)
        self._timeline.append((self._beat.tick, self._game.beat.tick, self._active))
        self._active = self._session.active
        self._beat = self._game.beat
        if self._native:
            view = self._session.observe(self._identity.conditions.seat)
            check(self._active == (() if self._session.done else view.active_players),
                  "unconfirmed active seats")
        self._closed = False
        return self._session.done

    def close(self):
        """Return training rows OR one comparison result. Neither path writes a file."""
        self._check()
        check(self._session.done, "live match")
        self._closed = True
        i, s, d = self._identity, self._session, self._driver
        c, f = i.conditions, i.fixture
        check(identify(d, build=self._build) == i and _model(self._policy) is self._model,
              "changed game settings")
        t = s.turn
        exported = []
        by_seat, events, fields = _reconcile(d, self._turns, diagnostic_events=exported,
                                             timeline=self._timeline)
        check(s.turn == t, "changed terminal turn")
        turn, cause, value = _terminal(s, events, len(self._turns), c)
        decisions = by_seat[c.seat]
        tail = settle(exported, self._timeline, interval=s.interval_ticks, tick=turn.tick,
                      seat=c.seat, target=value, decisions=decisions,
                      survivors=s.observe(c.seat).active_players if self._native else None)
        for row in decisions:
            tr = row.trace
            check(tr.opening.state.exclusive == i.exclusive and tr.opening.seat == c.seat
                  and tr.opening.save_ticks == self._save_ticks
                  and (tr.opening.match, tr.opening.generation) == (i.match, i.generation)
                  and ((tr.greedy and row.wake is None) or
                       (not tr.greedy and row.wake is not None and row.wake.policy == i.model))
                  and tr.greedy == self._policy.greedy and tr.temperature == self._policy.temperature
                  and tr.seed == stream_seed(f.stream, tr.opening), "changed sampling contract")
            _check_execution(row, i.exclusive)
        diagnostic = None
        if type(self._ticket) is DiagnosticRegistration:
            from .diagnostic import capture
            diagnostic = capture(s, self._turns, exported)
        if type(self._ticket) in (Registration, DiagnosticRegistration):
            result = Episode(f.family, self._ticket.split, value, turn.tick, decisions, tail)
        else:
            result = Played(self._expected, i.match, f, c, i.model, value)
        self._turns.clear()
        self._timeline.clear()
        return Closed(t.status, t.winners, cause, t.tick, result, fields, diagnostic, tail)
