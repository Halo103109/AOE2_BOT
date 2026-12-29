"""Multi-beat policy. One call to propose, one guarded rule pass, one settlement.

The scorer receives the same narrow Query as the opening-only policy. The
dispatcher keeps grants, savings and outcomes on the trusted host side.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from tools.task_model import UnitOrderSpec

from .audit import Outcome, audit
from .choice import Trace
from .credit import Wake
from .field import Task, Terrain, change, field_menu, verify_change
from .menu import Opening, Saving, assignments, check
from .seat import Result, SeatPolicy
from .treasury import LOCAL, Limit, authority, budget_menu, rule_domain


@dataclass(frozen=True)
class Execution:
    actor: int
    verb: str
    domain: str
    source: str
    accepted: bool
    delegated: bool


def _execution(reply, budget, workers):
    cmd = reply.command
    actor, verb = cmd.order.actor, cmd.order.verb
    delegated = False
    if cmd.source == "rule":
        domain = rule_domain(verb, worker=actor in workers)
        delegated = (actor, domain) in budget.delegated
        check(domain and (domain not in budget.exclusive or delegated),
              "unapproved decision in exclusive domain")
    else:
        check(cmd.source in ("policy", "fallback") and cmd.grant is not None, "unknown authority")
        domain = cmd.grant.domain
    return Execution(actor, verb, domain, cmd.source, reply.accepted, delegated)


@dataclass(frozen=True)
class Decision(Result):
    saving: Saving | None
    release_reason: str
    rule_blocks: tuple[tuple[int, str], ...]
    ticks: int
    executions: tuple[Execution, ...] = ()
    memory: tuple[float, ...] = ()
    memory_after: tuple[float, ...] = ()

    def by_intent(self):
        """One choice can have several distinct accepted/rejected receipts."""
        parts = assignments(self.trace.actions)
        check(tuple(x.action for x in self.outcomes) == tuple(a for _, a in parts),
              "missing or reordered member")
        rows = [[] for _ in self.trace.actions]
        for (index, _), result in zip(parts, self.outcomes, strict=True):
            rows[index].append(result)
        return tuple(tuple(group) for group in rows)


@dataclass
class _Pending:
    trace: Trace
    wake: Wake | None
    known: dict
    recovery: dict
    changes: dict
    previous: dict
    budget: Limit
    reason: str
    blocks: tuple | None = None
    approved: tuple = ()
    workers: frozenset = frozenset()


class CampaignPolicy(SeatPolicy):
    """One active seat. The host must invoke rules_for_beat before arbitration."""
    def __init__(self, rules, *, save_ticks, exclusive=(), diversions=False, **options):
        super().__init__(rules, **options)
        check(type(save_ticks) is int and save_ticks > 0, "invalid savings duration")
        check(type(diversions) is bool, "invalid diversion switch")
        self.diversions = diversions
        self.save_ticks = save_ticks
        self._exclusive = authority(exclusive)
        self.saving = None
        self._tasks = {}
        self._history = ()

    def _prepare(self, frame, terrain):
        self._check_frame(frame)
        check(type(terrain) is Terrain, "untrusted terrain format")
        check(all(frame.modes.get(k) == "policy" for k in self._exclusive),
              "exclusive domain unavailable")
        base = Opening.from_frame(frame, self.rules, buildable=terrain.buildable)
        base, tasks, recovery = field_menu(base, frame, self.rules, terrain, self._tasks,
                                           ttl=self.ttl, diversions=self.diversions)
        menu, reason = budget_menu(base, frame.modes, self.saving, duration=self.save_ticks)
        menu = replace(menu, state=replace(menu.state, history=self._history, exclusive=self._exclusive))
        return menu, tasks, recovery, reason

    def preview(self, frame, *, terrain=Terrain()):
        return self._prepare(frame, terrain)[0]

    def __call__(self, frame, *, terrain=Terrain()):
        prepared = self._prepare(frame, terrain)
        menu, known, recovery, reason = prepared
        trace, wake = self._sample(menu)
        check(prepared == self._prepare(frame, terrain), "stale opening")
        step = menu.step(trace.actions)
        budget = Limit.from_step(menu, step, frame.grants)
        requests, changes = [], {}
        for i, a in assignments(step.prefix):
            goal = f"opening/{menu.tick}/{i}/{a.verb}"
            if a.verb in LOCAL:
                if a.verb == "release":
                    reason = "released"
                continue
            if a.domain == "lifecycle":
                req = change(frame, a, known, recovery, ttl=self.ttl)
                changes[a] = req
            elif a.verb == "wait":
                req = frame.wait(a.domain, a.actor, goal, self.ttl)
            else:
                order = UnitOrderSpec(a.actor, a.verb, a.target, a.point, a.item)
                req = frame.claim(a.domain, goal, self.ttl, order)
                if self.saving and a == self.saving.target:
                    reason = "submitted"
            requests.append(req)
        previous = {u.id: u.order.verb for u in frame.view.own}
        self._pending = _Pending(trace, wake, known, recovery, changes, previous, budget, reason)
        return tuple(requests)

    def rules_for_beat(self, view, proposer):
        pending = self._pending
        check(pending is not None and pending.blocks is None, "no open rule pass")
        budget = pending.budget
        reduced = budget.for_rules(view)
        types = self.rules.profile(view.civ, view.techs)[0]
        pending.workers = frozenset(u.id for u in view.own if types[u.kind].gathers)
        pending.approved, pending.blocks = budget.screen(view, self.rules, proposer(reduced))
        return pending.approved

    def settle(self, record, *, window=None):
        p = self._pending
        check(p is not None and p.blocks is not None, "missing guarded rule pass")
        check(all(r.command.order in p.approved for r in record.replies
                  if r.command.source == "rule"), "rule bypassed the budget")
        executions = tuple(_execution(r, p.budget, p.workers) for r in record.replies)
        transitions = {}
        for _, a in assignments(p.trace.actions):
            if a.verb in LOCAL:
                status = "reserved" if a.verb == "reserve" else "released"
                transitions[a] = Outcome(a, status, "no-command")
            elif a.domain == "lifecycle":
                transitions[a] = verify_change(record, p.changes[a], a, p.known[a.actor],
                                                p.recovery.get(a), p.previous[a.actor])
        outcomes = audit(p.trace, record, window=window, transitions=transitions)
        tasks = dict(p.known)
        for row in outcomes:
            a = row.action
            if a.verb in LOCAL:
                continue
            if row.status in ("ungranted", "rejected", "released"):
                tasks.pop(a.actor, None)
            elif a.domain == "lifecycle":
                task = tasks[a.actor]
                if a.diversion:
                    task = replace(task, detour=p.recovery[a])
                elif a.verb == "resume":
                    task = replace(task, action=p.recovery[a], detour=None)
                tasks[a.actor] = replace(task, grant=record.grants[a.actor])
            else:
                point = None
                if a.verb == "gather":
                    points = [r[2] for r in p.trace.opening.state.resources if r[0] == a.target]
                    check(len(points) == 1, "ambiguous resource identity")
                    point = points[0]
                tasks[a.actor] = Task(record.grants[a.actor], a, resource_point=point)
        self._tasks = tasks
        # Only the policy's own previous choices and already observed totals.
        # No host status, order target, payment or privileged result enters this cache.
        state = p.trace.opening.state
        history = (state.tick, state.stock, state.population, len(state.contacts),
                   tuple((a.domain, a.verb, a.item) for a in p.trace.actions))
        self._history = (*self._history[-3:], history)
        self.saving = p.budget.saving
        self._next_tick = record.beat.tick + record.ticks
        self._pending = None
        return Decision(p.trace, outcomes, p.wake, self.saving, p.reason, p.blocks, record.ticks, executions)
