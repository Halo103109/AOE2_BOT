"""Attribute delayed effects after play, never in the policy process.

Consume one complete, trusted Session event export, including both seats. Do
not feed it back into observations, rewards, or the opponent. Each actor ID
in this export belongs to one shared world. Start before the first order.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from training.loop.trace import PAYMENT, Payments

from .audit import audit, vars_for_order
from .menu import check
from .treasury import LOCAL


def _amount(items):
    check(type(items) in (tuple, list) and len(items) == 4
          and all(type(i) is int and i >= 0 for i in items), "invalid payment amount")
    return tuple(items)


class _Tracker(Payments):
    """Add consistency checks to the existing queue and foundation tracker."""

    def _charge(self, event, order):
        check(event["tick"] == order["tick"] and event.get("owner", order["owner"]) == order["owner"],
              "foreign debit")
        _amount(event["cost"])
        if event["event"] in ("foundation", "reseeding"):
            check(event["actor"] not in self.sites, "site already paid")
        if event["event"] == "reseeding":
            check(order["target"] == event["actor"], "wrong renewal site")
        job = super()._charge(event, order)
        if event["event"] in ("foundation", "reseeding"):
            job["site"] = order["owner"], order["item"], event["event"]
            job["building"] = event["actor"]
        return job

    def _follow(self, event):
        actor, kind = event["actor"], event["event"]
        if kind in ("cancelled", "trained", "interrupted") and actor in self.queues:
            queue = self.queues[actor]
            index = event.get("index", 0)
            check(type(index) is int and 0 <= index < len(queue), "unknown job")
            owner, item, _ = queue[index]
            # A trained unit may legitimately have upgraded while waiting.
            check(event.get("owner", owner) == owner and
                  (kind == "trained" or event.get("item") == item), "wrong job")
        if actor in self.sites and kind in ("constructed", "renewed", "build_cancelled",
                                            "death", "removed"):
            owner, item, source = self.sites[actor]["site"]
            check(type(event.get("owner")) is int and event["owner"] == owner
                  and (source == "reseeding" or event.get("kind_name") == item)
                  and (kind != "constructed" or source == "foundation")
                  and (kind != "renewed" or source == "reseeding"), "wrong site")
            self.sites[actor]["closed_kind"] = event.get("kind_name")
        super()._follow(event)


@dataclass(frozen=True)
class FieldReceipt:
    """Referee only. The purchaser need not be the eventual harvester."""
    seat: int
    tick: int
    worker: int
    verb: str
    site: int | None
    kind: str
    source: str
    accepted: bool
    debit: tuple[int, ...] | None
    completed: int | None
    refund: tuple[int, ...] | None
    lost: int | None


def _fields(decision, inputs, charges, rules):
    """Report orders, never infer a worker transfer from a completion event."""
    state = decision.trace.opening.state
    if not any(o["verb"] in ("build", "finish", "renew") for o in inputs["issued"]):
        return
    types, _, _, supplies, *_ = rules.profile(state.civ, state.technologies)
    units = {u[0]: u[1] for u in state.own}
    for o, ex, job in zip(inputs["issued"], decision.executions, charges, strict=True):
        verb = o["verb"]
        if verb not in ("build", "finish", "renew"):
            continue
        name = o["item"] if verb == "build" else units.get(o["target"])
        if name not in supplies:
            check(verb != "renew", "unknown field renewal")
            continue
        check(ex.source == "rule" and ex.domain == "construction" and ex.actor == o["actor"]
              and ex.verb == verb, "unauthorized field order")
        site = o["target"] if verb != "build" else None
        debit = done = refund = lost = None
        if not ex.accepted:
            check(job["status"] == "not-charged", "ambiguous field rejection")
        elif verb == "finish":
            check(job["status"] == "free", "second field payment")
        else:
            check(job["status"] == "paid" and job["tick"] == inputs["tick"]
                  and job["site"][0] == inputs["seat"] and job["building"] > 0
                  and (site is None or site == job["building"])
                  and job.get("closed_kind", name) == name, "wrong field debit")
            site, debit = job["building"], _amount(job["cost"])
            check(debit == types[name].cost, "wrong field price")
            done, lost = job["completed"], job["lost"]
            if job["refund"] is not None:
                refund = _amount(job["refund"]["amount"])
                check(all(a <= b for a, b in zip(refund, debit, strict=True)), "invalid field refund")
            check(sum(x is not None for x in (done, lost, refund)) <= 1, "field endpoints")
        yield FieldReceipt(inputs["seat"], inputs["tick"], ex.actor, verb, site,
                           name, ex.source, ex.accepted, debit, done, refund, lost)


def _resolved(row, fact, tick):
    check(row.payment in ("unknown", fact["status"]), "contradictory payment")
    if row.status == "rejected":
        check(fact["status"] == "not-charged", "uncertain rejection")
        result = replace(row, payment="not-charged", cost=None, refund=None,
                         completed=None, lost=None)
    else:
        check(row.status == "accepted" and fact["status"] == "paid" and fact["tick"] == tick,
              "missing debit")
        price = _amount(fact["cost"])
        check(price == row.action.cost, "wrong price")
        refund = fact["refund"]
        returned = None if refund is None else _amount(refund["amount"])
        check(returned is None or all(a <= b for a, b in zip(returned, price, strict=True)),
              "refund exceeds price")
        check(sum(s is not None for s in (returned, fact["completed"], fact["lost"])) <= 1,
              "conflicting endpoints")
        result = replace(row, payment="paid", cost=price, refund=returned,
                         completed=fact["completed"], lost=fact["lost"])
    for field in ("cost", "refund", "completed", "lost"):
        prior = getattr(row, field)
        check(prior is None or prior == getattr(result, field), "changed payment history")
    return result


def _orders(record, decision):
    local = {o.action: o for o in decision.outcomes
             if o.action.domain == "lifecycle" or o.action.verb in LOCAL}
    baseline = audit(decision.trace, record, transitions=local)
    check([(x.action, x.status) for x in baseline] ==
          [(x.action, x.status) for x in decision.outcomes], "wrong selected action or receipt")
    issued = []
    actual = []
    check(len(record.replies) == len(decision.executions), "lost command")
    for reply, executed in zip(record.replies, decision.executions, strict=True):
        command = reply.command
        order = command.order
        check((order.actor, order.verb, command.source, reply.accepted) ==
              (executed.actor, executed.verb, executed.source, executed.accepted), "changed command")
        issued.append(dict(vars_for_order(order), target=order.target))
        actual.append((record.beat.tick, order.actor, order.verb, order.item, order.target,
                       order.point, reply.accepted, reply.reason or ""))
    return dict(tick=record.beat.tick, seat=record.seat, issued=issued), actual


def settle_after_play(driver, turns):
    """Return copies of decisions per controlled seat. Never step, save, or infer a result.

    turns is the ordered sequence of (records, decisions) returned by Campaign.step.
    The regular path can omit per-step event exports. The game is terminal and
    unchanged throughout this call. A truncated or reloaded timeline is rejected.
    """
    return _reconcile(driver, turns)[0]


def _handles(session, seats):
    """Reverse the pinned SIM's private target translations after the final turn.

    A player's known resources and contact handles are append-only in 4628b3e.
    The contact *memory* can lose a dead unit and is unsuitable for this join.
    """
    world = getattr(session, "_world", None)
    if world is None:  # Public-target receipt tapes have no SIM world.
        return None
    result = {}
    for seat in seats:
        p = world.players[seat]
        resources = {key: -n for n, key in enumerate(p.resources, 1)}
        result[seat] = {"gather": resources, "attack": p.handles}
    return result


def _observed_order(event, handles):
    k, verb, target = event["owner"], event["verb"], event["target"]
    if handles is not None and verb in handles[k]:
        lookup = handles[k][verb]
        check(type(target) is int and target in lookup, "unmapped referee target")
        target = lookup[target]
    reason = event["reason"] or ""
    if reason in ("occupied", "no_landing"):
        reason = "rejected"  # Same redaction as Session.step, never sent to the scorer.
    return (event["tick"], event["actor"], verb, event["item"], target, event["point"],
            event["event"] == "accepted", reason)


def _reconcile(driver, turns, *, diagnostic_events=None, timeline=None):
    """One closed event export for the public payment API and trusted referee."""
    driver._check()
    game = driver.game
    session, end = game._session, game.beat
    check(not driver.failed and not game._busy and not game._failed and session.done
          and end.tick == session.tick and end.tick > 0, "need a closed session")
    seats = tuple(sorted(driver.players))
    result = {seat: [] for seat in seats}
    expected = {seat: [] for seat in seats}
    observed = {seat: [] for seat in seats}
    inputs, pending = [], []
    tick = 0
    if timeline is not None:
        check(len(timeline) == len(turns), "missing submission clock")
    for index, (records, decisions) in enumerate(turns):
        controlled = seats
        if timeline is None:
            check(set(seats) <= set(records), "wrong controlled seats")
            span = records[seats[0]].ticks
        else:
            start, stop, active = timeline[index]
            span = stop - start
            check(start == tick and tuple(sorted(records)) == active
                  and all(r.beat.tick == start and r.ticks == span for r in records.values()),
                  "wrong submission evidence")
            controlled = tuple(k for k in seats if k in active)
        check(set(decisions) == set(controlled), "wrong controlled seats")
        check(type(span) is int and span > 0, "invalid time interval")
        for seat in controlled:
            record, d = records[seat], decisions[seat]
            beat = record.beat
            check((beat.match_id, beat.generation, beat.tick, record.seat, record.ticks) ==
                  (end.match_id, end.generation, tick, seat, span)
                  and d.ticks == span and d.trace.opening.state.hz == session.hz,
                  "foreign or incomplete timeline")
            if tick == 0:
                check(not any(unit[5] for unit in d.trace.opening.state.own), "existing queue")
            issued, sequence = _orders(record, d)
            inputs.append(issued)
            expected[seat].extend(sequence)
            pending.append((seat, tick, d))
        tick += span
    check(tick == end.tick, "missing turns")

    events = session.referee_events()
    check(events and end == game.beat and session is game._session and session.tick == end.tick,
          "missing or changed event export")
    handles = _handles(session, seats)
    prior, terminal = 0, []
    for event in events:
        t, op = event["tick"], event["event"]
        check(type(t) is int and prior <= t <= end.tick, "invalid event time")
        prior = t
        if op == "ended":
            terminal.append(event)
        if op in ("accepted", "rejected"):
            check(type(event["owner"]) is int and type(event["actor"]) is int,
                  "invalid event seat or actor")
            if event["owner"] not in observed:
                continue
            observed[event["owner"]].append(_observed_order(event, handles))
    check(expected == observed, "order log mismatch")

    # Rows point to the same jobs tracked through later completions, losses and refunds.
    charges = _Tracker().attribute(inputs, events, ())
    fields = []
    for (seat, t, decision), row, facts in zip(pending, inputs, charges, strict=True):
        fields.extend(_fields(decision, row, facts, driver.players[seat].rules))
        by_actor = {e.actor: f for e, f in zip(decision.executions, facts, strict=True)
                    if e.source == "policy"}
        outcomes = tuple(_resolved(o, by_actor[o.action.actor], t)
                         if o.action.verb in PAYMENT and o.status in ("accepted", "rejected")
                         else o for o in decision.outcomes)
        result[seat].append(replace(decision, outcomes=outcomes))
    if diagnostic_events is not None:
        diagnostic_events.extend(events)
    return {seat: tuple(rows) for seat, rows in result.items()}, tuple(terminal), tuple(fields)
