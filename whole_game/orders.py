"""Authorise an exact actor and compile one visible PlanCandidate to a SIM order."""
from sim import Grid, Order
from sim.rules import producers
from sim.session.orders import prepare

from tools.task_model import PlanCandidate, UnitOrderSpec
from .protocol import QUEUE, VERBS


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


class Orders:
    def __init__(self, view, rules):
        self.view = view
        self.units = {u.id: u for u in view.own}
        self.types, self.techs, _, self.supplies, self.aliases, _ = rules.profile(view.civ, view.techs)
        self.sites = {
            domain: {site for item in items.values() for site in producers(item, self.aliases)}
            for domain, items in (("production", self.types), ("upgrade", self.techs))
        }
        # Only simultaneous debits. No future reservation, savings plan or placement search.
        self.stock = view.stock
        self.room = view.limit - view.pop - sum(self.types[name].pop for u in view.own
                                                for name in u.queue if name in self.types)
        self.tiles = set()
        self.research = set()

    def actor(self, domain, actor):
        u = self.units.get(actor)
        check(u and u.finished and not u.inside, "unavailable-actor")
        kind = self.types[u.kind]
        if domain in QUEUE:
            check(kind.footprint and u.kind in self.sites[domain], "wrong-producer")
        elif domain in ("economy", "construction"):
            check(not kind.footprint and kind.gathers and kind.medium == "land", "wrong-worker")
        else:
            check(not kind.footprint and not kind.gathers and kind.speed and kind.attack,
                  "wrong-squad")

    def compile(self, request):
        candidate = request.candidate
        check(type(candidate) is PlanCandidate and len(candidate.orders) == 1
              and candidate.route_safe, "unsupported-candidate")
        spec, = candidate.orders
        check(type(spec) is UnitOrderSpec and spec.unit_id == request.actor, "wrong-member")
        verb = spec.verb
        check(verb in VERBS[request.domain], "wrong-domain")
        check(bool(spec.target_id) == (verb in ("gather", "finish"))
              and bool(spec.item) == (verb in ("train", "research", "build"))
              and (spec.point is not None) == (verb in ("move", "assault", "build")),
              "wrong-parameters")
        order = Order(spec.unit_id, verb, spec.target_id, spec.point, spec.item)
        # Use the very same seat namespace and wire checks as Session.step.
        order, = prepare(self.view, (order,), 1)
        u = self.units[order.actor]
        if request.domain in QUEUE:
            items = self.techs if verb == "research" else self.types
            item = items.get(order.item)
            check(item and u.kind in producers(item, self.aliases) and
                  not getattr(item, "footprint", 0), "wrong-item")
            check(not u.queue, "queue-busy")
        elif request.domain == "construction":
            if verb == "finish":
                site = self.units[order.target]
                check(not site.finished, "finished-site")
                name = site.kind
            else:
                name = order.item
            # Completing a field can automatically retask the builder to gather.
            check(name in self.types and self.types[name].footprint
                  and name not in self.supplies, "unsupported-site")
        return order

    def debit(self, order):
        """Check collisions in submission order. SIM remains the sole payment authority."""
        verb = order.verb
        if verb not in ("train", "research", "build", "renew"):
            return
        name = self.units[order.target].kind if verb == "renew" else order.item
        item = (self.techs if verb == "research" else self.types)[name]
        pop = item.pop if verb == "train" else 0
        tiles = set(Grid.footprint(order.point, item.dimensions)) if verb == "build" else set()
        check(not self.tiles.intersection(tiles), "site-conflict")
        check(verb != "research" or name not in self.research, "research-conflict")
        balance = tuple(a - b for a, b in zip(self.stock, item.cost, strict=True))
        check(min(balance) >= 0 and (not pop or pop <= self.room), "budget-conflict")
        self.stock = balance
        self.room -= pop
        self.tiles.update(tiles)
        if verb == "research":
            self.research.add(name)
