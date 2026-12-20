"""Exact static plans for a single direct production order, with no cash flow."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

from sim.rules import cost, prerequisites, producers

ZERO = (0, 0, 0, 0, 0)
LIMIT = 50_000


class Unsupported(ValueError):
    """The question is outside the monotone fragment. Never label it unreachable."""


def price(item):
    """Four resources and nominal serial milliseconds, rounded once per order."""
    return (*item.cost, round(item.seconds * 1000))


def work(vector):
    return sum(vector[:4]) * 1000 + vector[4]


def total(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def fits(vector, stock):
    return all(x <= y for x, y in zip(vector[:4], stock, strict=True))


def minimal(rows):
    """A superset costs at least as much under every possible continuation."""
    rows = set(rows)
    if len(rows) > LIMIT:
        raise Unsupported("proof family exceeds guard")
    out = []
    for row in sorted(rows, key=lambda x: (len(x), sorted(x))):
        if not any(previous < row for previous in out):
            out.append(row)
    return tuple(out)


def join(left, right):
    if len(left) * len(right) > LIMIT:
        raise Unsupported("proof product exceeds guard")
    return minimal(a | b for a in left for b in right)


@dataclass(frozen=True)
class Gate:
    role: str
    choices: tuple
    count: int = 1
    bypass: tuple = ()

    def pending(self, done):
        if any(a in done for a in self.bypass):
            return 0
        return max(0, self.count - sum(a in done for a in self.choices))


class Board:
    """One civilization and snapshot. Data structures are local to this board."""

    def __init__(self, rules, civ="", buildings=("town_center",), research=()):
        self.rules, self.civ, self.research = rules, civ, tuple(research)
        self._profiles = {}
        types, techs, _, _, aliases, disabled = self._profile(self.research)
        self.types, self.techs, self.aliases, self.disabled = types, techs, aliases, disabled
        self.items = {**types, **techs}
        self.buildings = frozenset(aliases.get(n, n) for n in buildings)
        if any(n not in types or not types[n].footprint or n in disabled for n in self.buildings):
            raise ValueError("invalid completed building")
        self.age = 1
        if len(set(self.research)) != len(self.research):
            raise ValueError("duplicate initial technology")
        for key in self.research:
            t = techs[key]
            if t.age > self.age or (t.new_age and t.age != self.age):
                raise ValueError("inconsistent starting research ages")
            self.age = t.new_age or self.age
        self.initial = frozenset(self.buildings | set(self.research))
        self.ages = {}
        for k, t in techs.items():
            if t.new_age and k not in disabled and t.new_age > self.age:
                if t.new_age in self.ages:
                    raise Unsupported("ambiguous age transition")
                self.ages[t.new_age] = k
        self._gates, self._proofs = {}, {}
        self.prices = {k: price(v) for k, v in self.items.items()}

    def _profile(self, researched):
        if researched not in self._profiles:
            self._profiles[researched] = self.rules.profile(self.civ, researched)
        return self._profiles[researched]

    def level(self, done):
        return max((level for level, key in self.ages.items() if key in done), default=self.age)

    def gates(self, key):
        if key not in self._gates:
            item = self.items[key]

            def normalize(names):
                return tuple(sorted({self.aliases.get(n, n) for n in names}))

            groups = [Gate("required", (n,)) for n in normalize(item.requires)]
            if item.requires_any:
                groups.append(Gate("threshold", normalize(item.requires_any),
                                   item.min_required, normalize(item.bypass_any)))
            if key in self.techs or not item.footprint:
                groups.append(Gate("producer", producers(item, self.aliases)))
            if item.age > self.age:
                groups.append(Gate("age", (self.ages[item.age],) if item.age in self.ages else ()))
            self._gates[key] = tuple(groups)
        return self._gates[key]

    def ready(self, key, done, stock):
        """Use the simulator's gates for proposals, not a set of teacher answers."""
        item = self.items[key]
        if (key in done or key in self.disabled or key in self.aliases
                or not fits(self.prices[key], stock)):
            return False
        age = self.level(done)
        if item.age > age or (key in self.techs and item.new_age and age != item.age):
            return False
        if not prerequisites(item, done, self.aliases):
            return False
        return ((key in self.types and item.footprint > 0)
                or any(n in done for n in producers(item, self.aliases)))

    def _check_monotone(self, key):
        if key in self.techs:
            t = self.techs[key]
            if any(e.cost or "seconds" in dict(e.multiply) or "seconds" in dict(e.add)
                   for e in t.effects):
                raise Unsupported("necessary research can change future cost or duration")
            if any(self.types[a].footprint or self.types[b].footprint for a, b in t.upgrades):
                raise Unsupported("necessary research converts buildings")
        if not work(self.prices[key]):
            raise Unsupported("non-positive action weight")

    def proofs(self, key, active=frozenset()):
        if key in self.initial:
            return (frozenset(),)
        if key in self.disabled or key in self.aliases:
            return ()
        if key in active:
            raise Unsupported("cyclic prerequisite")
        if key in self.types and not self.types[key].footprint and active:
            raise Unsupported("mobile prerequisite or producer")
        if key in self._proofs:
            return self._proofs[key]
        self._check_monotone(key)
        plans = (frozenset((key,)),)
        for gate in self.gates(key):
            if not gate.pending(self.initial):
                continue
            if comb(len(gate.choices), gate.count) > LIMIT:
                raise Unsupported("too many threshold combinations")
            alternatives = []
            for bundle in (*combinations(gate.choices, gate.count), *((a,) for a in gate.bypass)):
                branch = (frozenset(),)
                for child in bundle:
                    branch = join(branch, self.proofs(child, active | {key}))
                alternatives.extend(branch)
                if len(alternatives) > LIMIT:
                    raise Unsupported("too many alternatives")
            plans = join(plans, minimal(alternatives))
        self._proofs[key] = plans
        return plans

    def goal(self, requested):
        name = self.aliases.get(requested, requested)
        if name not in self.types or self.types[name].footprint:
            raise ValueError("expected a mobile target in this profile")
        plans = self.proofs(name)
        for plan in plans:
            if any(src == name and dst not in self.disabled for key in plan if key in self.techs
                   for src, dst in self.techs[key].upgrades):
                raise Unsupported("mandatory technology replaces the target")
        return Task(self, name, plans)

    def replay(self, actions, stock, goal=None):
        """Independent sequential check. Re-resolve the side profile after each research."""
        buildings = set(self.buildings)
        research = self.research
        age = self.age
        spent = ZERO
        for position, key in enumerate(actions):
            types, techs, _, _, aliases, disabled = self._profile(research)
            item = techs.get(key) or types.get(key)
            done = buildings | set(research)
            if (not item or key in disabled or key in aliases or key in done or item.age > age
                    or not prerequisites(item, done, aliases)):
                raise ValueError(f"locked or repeated step {key}")
            if key in types and item.footprint:
                buildings.add(key)
            else:
                if not buildings.intersection(producers(item, aliases)):
                    raise ValueError(f"no producer for {key}")
                if key in techs:
                    if item.new_age and item.age != age:
                        raise ValueError("wrong age transition")
                    age = item.new_age or age
                    research += (key,)
                elif key != goal or position != len(actions) - 1:
                    raise ValueError("only the last action may train the target")
            spent = total(spent, price(item))
            if not fits(spent, stock):
                raise ValueError("over budget")
        return spent


class Task:
    def __init__(self, board, name, plans):
        self.board, self.name = board, name
        self.plans = []
        for plan in plans:
            vector = ZERO
            for key in plan:
                vector = total(vector, board.prices[key])
            self.plans.append((work(vector), vector, plan))
        self.plans.sort(key=lambda row: (row[0], row[1], sorted(row[2])))

    def solve(self, stock, candidates):
        """Exact first-action values. None means legal now but no affordable suffix."""
        stock = cost(stock)
        b = self.board
        if any(not b.ready(k, b.initial, stock)
               or (k in b.types and not b.types[k].footprint and k != self.name)
               for k in candidates):
            raise ValueError("illegal proposal")
        feasible = [row for row in self.plans if fits(row[1], stock)]
        if not feasible:
            return {"status": "budget" if self.plans else "unreachable",
                    "proofs": len(self.plans), "viable": 0}
        best, spent, plan = feasible[0]
        done = b.initial
        witness = []
        while plan - done:
            choices = [k for k in sorted(plan - done) if b.ready(k, done, stock)]
            if not choices:
                raise Unsupported("no sequential witness")
            witness.append(choices[0])
            done = done | {choices[0]}
        if (witness[-1] != self.name or witness[0] not in candidates
                or b.replay(witness, stock, self.name) != spent):
            raise AssertionError("inconsistent static proof")
        values = {}
        for key in candidates:
            b._check_monotone(key)
            if (key in b.techs and any(src == self.name and dst not in b.disabled
                                       for src, dst in b.techs[key].upgrades)):
                values[key] = None
                continue
            fee = b.prices[key]
            # A legal first action either belongs to this proof or must be paid once extra.
            score = None
            for value, vector, nodes in feasible:
                if score is not None and value >= score:
                    break
                if key in nodes:
                    score = value
                    break
                if fits(total(vector, fee), stock):
                    extra = value + work(fee)
                    score = extra if score is None else min(score, extra)
            values[key] = score
        if values[witness[0]] != best:
            raise AssertionError("first action omitted from proof")
        return {"status": "ok", "proofs": len(self.plans), "viable": len(feasible),
                "cost": best, "spent": spent, "path": witness, "values": values}
