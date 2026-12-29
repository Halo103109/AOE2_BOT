"""Referee only. Never pass a Record, world event or audit outcome to the scorer.

A proposal, a host receipt, a payment and a completion are four different facts.
The caller supplies one complete, chronological export starting at this beat,
through its chosen observation horizon. An omitted export means unknown cost.
"""
from __future__ import annotations

from dataclasses import dataclass

from tools.task_model import ReceiptStatus, UnitOrderSpec
from training.loop.trace import Payments

from .menu import Intent, assignments, check


@dataclass(frozen=True)
class Window:
    beat: object
    events: tuple[dict, ...]


@dataclass(frozen=True)
class Outcome:
    action: Intent
    status: str
    payment: str = "unknown"
    cost: tuple[int, ...] | None = None
    refund: tuple[int, ...] | None = None
    completed: int | None = None
    lost: int | None = None


def _payments(record, window):
    if window is None:
        return {}
    check(window.beat == record.beat, "foreign event window")
    tick = record.beat.tick
    previous = tick
    observed = []
    for e in window.events:
        check(e["tick"] >= previous, "out of order events")
        previous = e["tick"]
        if (e["tick"] == tick and e.get("owner") == record.seat
                and e["event"] in ("accepted", "rejected")):
            observed.append((e["actor"], e["verb"], e.get("item", ""), e["event"] == "accepted"))
    orders = [r.command.order for r in record.replies]
    expected = [(o.actor, o.verb, o.item, r.accepted)
                for o, r in zip(orders, record.replies, strict=True)]
    if observed != expected:
        return {}
    # Existing payment tracker follows the paid job, not stock deltas or estimates.
    row = dict(tick=tick, seat=record.seat, issued=[vars_for_order(o) for o in orders])
    facts, = Payments().attribute([row], window.events, ())
    return {o.actor: fact for o, fact in zip(orders, facts, strict=True)}


def vars_for_order(order):
    return dict(actor=order.actor, verb=order.verb, item=order.item)


def _validate_receipt(row, grant, reply, action, *, pause=False):
    cmd = reply.command
    order = cmd.order
    check((order.actor, order.verb, order.item, order.target, order.point)
          == (action.actor, action.verb, action.item, action.target, action.point), "changed action")
    check(cmd.source == "policy" and cmd.grant == grant and cmd.sequence == grant.lease.grant_seq
          and cmd.decision, "unattributed command")
    if pause:
        check(action.verb in ("idle", "guard"), "unexpected pause")
    else:
        check(grant.target == UnitOrderSpec(action.actor, action.verb, action.target,
                                           action.point, action.item), "grant target changed")
    serial = reply.serial
    if reply.accepted:
        check(type(serial) is tuple and len(serial) == 2 and type(serial[0]) is int
              and serial[0] > 0 and serial[1] == row.beat.tick, "missing command serial")
    else:
        check(serial is None, "serial on rejection")
    receipt = reply.receipt
    status = ReceiptStatus.ACCEPTED if reply.accepted else ReceiptStatus.REJECTED
    check(receipt is not None and receipt.match_id == row.beat.match_id
          and receipt.seat == row.seat and receipt.tick == row.beat.tick
          and receipt.lease_id == grant.lease.lease_id and receipt.lease_grant_seq == cmd.sequence
          and receipt.command_seq == cmd.sequence and receipt.action_id == cmd.decision
          and receipt.unit_id == action.actor and receipt.order_verb == action.verb
          and receipt.status == status, "wrong host receipt")


def audit(trace, record, *, window=None, transitions=None):
    """Return outcomes in selected order, or stop on missing or conflicting authority."""
    opening = trace.opening
    check(record.awake and record.ticks > 0 and
          (record.beat.match_id, record.beat.generation, record.beat.tick, record.seat) ==
          (opening.match, opening.generation, opening.tick, opening.seat), "foreign record")
    actions = assignments(opening.step(trace.actions).prefix)
    replies = {}
    for reply in record.replies:
        cmd = reply.command
        check(cmd.beat == record.beat and cmd.seat == record.seat, "foreign command")
        check(cmd.order.actor not in replies, "duplicate reply")
        replies[cmd.order.actor] = reply
    allowed = {a.actor for _, a in actions if a.verb not in ("wait", "reserve", "release")}
    check(all(actor in allowed or r.command.source != "policy"
              for actor, r in replies.items()), "unselected policy command")
    payments = _payments(record, window)
    out = []
    for i, a in actions:
        if a.domain == "lifecycle" or a.verb in ("reserve", "release"):
            check(transitions is not None and a in transitions
                  and transitions[a].action == a, "missing transition evidence")
            out.append(transitions[a])
            continue
        goal = f"opening/{opening.tick}/{i}/{a.verb}"
        grant = record.grants.get(a.actor)
        reply = replies.get(a.actor)
        if grant is None:
            check(reply is None or reply.command.source == "rule", "lost grant")
            out.append(Outcome(a, "ungranted"))
            continue
        check(grant.goal == goal and grant.actor == a.actor and grant.domain == a.domain
              and grant.generation == opening.generation and grant.lease.seat == opening.seat
              and grant.lease.match_id == opening.match and grant.phase == "active"
              and grant.expires >= opening.tick + record.ticks, "wrong grant")
        if a.verb == "wait":
            check(grant.target is None and (reply is None or
                  (reply.command.source == "rule" and reply.command.order.verb == "unload")),
                  "wait overwritten")
            out.append(Outcome(a, "held", "no-command"))
            continue
        check(reply is not None, "missing reply")
        _validate_receipt(record, grant, reply, a)
        status = "accepted" if reply.accepted else "rejected"
        fact = payments.get(a.actor, {})
        payment = fact.get("status", "unknown")
        if payment != "paid" or fact["tick"] != opening.tick:
            out.append(Outcome(a, status, payment if payment != "paid" else "unknown"))
            continue
        cost, refund = tuple(fact["cost"]), fact["refund"]
        out.append(Outcome(a, status, "paid" if cost == a.cost else "price-mismatch", cost,
                           tuple(refund["amount"]) if refund is not None else None,
                           fact["completed"], fact["lost"]))
    return tuple(out)
