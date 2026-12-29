"""A seat's reservation applies to both action selection and the rule proposer.

No resources are created, subtracted from a game, or refunded by this module.
The seat controller binds plans to a match, seat and load generation. Private
state is updated only after the joint host barrier has returned.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .menu import Intent, Saving, assignments, check

LOCAL = ("reserve", "release")
SPEND = ("train", "build", "research", "renew")
FREE = ("gather", "finish", "idle", "guard", "attack", "board", "unload", "drop")

RULE_DOMAINS = dict(train="production", research="upgrade", gather="economy",
                    build="construction", finish="construction", renew="construction",
                    move="scouting", assault="tactics", guard="tactics", attack="tactics",
                    board="tactics")
DIRECT = tuple(sorted(set(RULE_DOMAINS.values())))
# Until the host can atomically transfer a worker from building to gathering,
# both construction and economy must allow the native farm controller to act.
FARM_MIXED = tuple(k for k in DIRECT if k not in ("construction", "economy"))


def rule_domain(verb, *, worker):
    if verb == "idle":
        return "economy" if worker else "tactics"
    if verb in ("unload", "drop"):
        return "execution"
    return RULE_DOMAINS.get(verb)


def authority(exclusive):
    """A fixed subset of policy domains. An empty tuple preserves mixed control."""
    check(type(exclusive) is tuple and all(type(k) is str and k in DIRECT for k in exclusive)
          and len(set(exclusive)) == len(exclusive), "invalid exclusive domains")
    return tuple(sorted(exclusive))


def budget_menu(base, modes, previous, *, duration):
    """Offer one bounded project. Never silently renew an expired reservation."""
    check(type(duration) is int and duration > 0, "invalid reservation duration")
    if not all(modes.get(k) == "policy" for k in ("production", "construction", "upgrade")):
        return base, "authority-lost" if previous else ""
    targets = tuple(a for a in base.catalog if a.verb == "research" and any(a.cost))
    reason = ""
    if previous:
        if previous.expires <= base.tick:
            reason = "expired"
        elif previous.target not in targets:
            reason = "project-changed"
        if reason:
            previous = None
    if previous:
        t = previous.target
        extra = (Intent("upgrade", t.actor, "release", t.item),)
    else:
        extra = tuple(replace(a, verb="reserve") for a in targets)
    catalog = tuple(sorted((*base.catalog, *extra), key=lambda a: a.ordering))
    return replace(base, catalog=catalog, saving=previous, save_ticks=duration), reason


@dataclass(frozen=True)
class Limit:
    seat: int
    tick: int
    available: tuple[int, ...]
    protected: frozenset[int]
    research: frozenset[str]
    saving: Saving | None
    exclusive: tuple[str, ...] = ()
    delegated: frozenset[tuple[int, str]] = frozenset()

    @classmethod
    def from_step(cls, menu, step, leases):
        members = assignments(step.prefix)
        protected = {a.actor for _, a in members if a.verb not in ("release", "yield_to_base")}
        released = {a.actor for _, a in members if a.verb == "yield_to_base"}
        protected.update(set(leases) - released)
        delegated = frozenset((actor, leases[actor].domain) for actor in released)
        research = {a.item for a in step.prefix if a.verb == "research"}
        if step.saving:
            protected.add(step.saving.target.actor)
            research.add(step.saving.target.item)
        return cls(menu.seat, menu.tick, step.available, frozenset(protected),
                   frozenset(research), step.saving, authority(menu.state.exclusive), delegated)

    def for_rules(self, view):
        check((view.owner, view.tick) == (self.seat, self.tick), "foreign budget")
        check(all(0 <= n <= v for n, v in zip(self.available, view.stock, strict=True)),
              "inconsistent budget")
        # Governor.queue tries producers in observation order. Offer unheld
        # objects first so TC1 waiting cannot hide a usable TC2. No fake jobs.
        own = tuple(sorted(view.own, key=lambda u: u.id in self.protected))
        return replace(view, stock=self.available, own=own)

    def screen(self, view, rules, proposals):
        """Second line of defense even if the rule proposer ignored its reduced stock."""
        self.for_rules(view)
        types, techs, *_ = rules.profile(view.civ, view.techs)
        units = {u.id: u for u in view.own}
        enemies = {e.id for e in view.visible if e.owner not in (*view.allies, view.owner)}
        stock = self.available
        research = set(self.research)
        kept, blocked = [], []
        for order in proposals:
            verb, actor = order.verb, order.actor
            check(actor in units, "foreign rule actor")
            if actor in self.protected and verb != "unload":
                blocked.append((actor, "reserved-actor"))
                continue
            domain = rule_domain(verb, worker=types[units[actor].kind].gathers)
            if domain in self.exclusive and (actor, domain) not in self.delegated:
                blocked.append((actor, "policy-" + domain))
                continue
            if verb == "attack" and order.target not in enemies:
                blocked.append((actor, "unseen-target"))
                continue
            if verb in SPEND:
                item = units[order.target].kind if verb == "renew" else order.item
                if verb == "research" and item in research:
                    blocked.append((actor, "reserved-research"))
                    continue
                price = (techs if verb == "research" else types)[item].cost
                remaining = tuple(x - y for x, y in zip(stock, price, strict=True))
                if min(remaining) < 0:
                    blocked.append((actor, "reserved-stock"))
                    continue
                stock = remaining
                if verb == "research":
                    research.add(item)
            elif verb not in FREE:
                # Public routes are selected by the seat. Never let an omniscient
                # scripted sweep steer a policy seat toward a hidden starting base.
                blocked.append((actor, "unapproved-rule"))
                continue
            kept.append(order)
        return tuple(kept), tuple(blocked)
