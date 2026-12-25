"""Follow each technology, civilization and team command into the converted rules.

The converted document is the evidence. Every source record claims its own entry: the same
technology or civilization stage, target, attribute and total. One exported entry is never
credited to two sources, and an entry that no source explains is reported as well.
"""
from __future__ import annotations

from collections import defaultdict, namedtuple
from itertools import combinations
from math import isclose

from sim.civilizations import affected
from tools import sim_catalog_effects as fx
from tools import sim_data as data
from tools.conversion_reach import UPGRADE, World, automatic, disabled
from tools.sim_catalog import AGE_TECHS, require
from tools.sim_work import SOURCES

FLAGS = ("carried", "partial", "gap", "moot")
# 104 marks the starting age. The others are the three age researches.
STAGES = {104: None, 101: "feudal", 102: "castle_age", 103: "imperial"}
START = "start"
SHARED = {"wood": "forest", "gold": "gold_vein", "stone": "stone_vein"}
VILLAGERS = 4                     # DAT class of every villager form
SUMS = {"add", "supply"}          # everything else multiplies, except an upgrade, which only exists
SEARCH = 12                       # more sources of one value than this are not told apart
# container: where the rules must hold this source, or None if nothing may be credited to it.
# civs: the civilizations that this source works for.
Source = namedtuple("Source", "commands tid container civs")


def close(a, b):
    return isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)


def neutral(mode):
    return 0 if mode in SUMS or mode == "upgrade" else 1


def fold(mode, amounts):
    value = neutral(mode)
    for amount in amounts:
        value = value + amount if neutral(mode) == 0 else value * amount
    return value


# Who may use a record

def switches(cache):
    """Technology -> researches that disable (102) or rewrite (8) it once they are done."""
    found = defaultdict(set)
    for key, tech in cache["techs"].items():
        for c in cache["effects"].get(str(tech["effect_id"]), ()):
            if c[0] in (8, 102):
                found[int(c[4] if c[0] == 102 else c[1])].add(int(key))
    return found


def stage_of(tech):
    """The one condition that the rules can hold: "start", an age key, or None for all others."""
    if not tech["required"] and not tech["required_count"]:
        return START
    if len(tech["required"]) == tech["required_count"] == 1 and tech["required"][0] in STAGES:
        return STAGES[tech["required"][0]] or START
    return None


def eligibility(cache, civ, tech, live, switched):
    """(stage, refusal) of an automatic civilization record.

    An age is only one condition. The record must also survive the civilization's own tree, be
    reachable at all, and not depend on a choice that another research can take away.
    """
    tid = tech["id"]
    if tid in disabled(cache, civ):
        return None, "disabled_by_tech_tree"
    stage = stage_of(tech)
    if stage is None:
        return None, "prerequisite_is_not_one_age"
    if tid not in live:
        return None, "prerequisite_not_reachable"
    if switched.get(tid, set()) & live - {tid}:
        return None, "exclusive_choice_not_supported"
    return stage, None


class Ledger:
    def __init__(self, cache, rules, lookup, options=None, objects=None):
        self.cache, self.rules = cache, rules
        self.own = {row["id"]: name for name, row in lookup["types"].items()}
        self.source = {name: uid for uid, name in self.own.items()}
        self.forms = {int(k[2:]): name for k, name in lookup["unit_keys"].items()}
        self.techs = {row["id"]: name for name, row in lookup["techs"].items()}
        self.civs = {c["id"]: c["tree"].lower() for c in cache["civs"].values()}
        self.aged = {v: int(k) for k, u in cache["units"].items() for v in u.get("age_variants", {}).values()}
        systems = (options or {}).get("systems", options or {})
        self.weapons = (systems.get("projectiles") or {}).get("weapons", {})
        self.harvest = (systems.get("harvest") or {}).get("sources", {})
        self.by_class = defaultdict(list)
        for key, unit in cache["units"].items():
            self.by_class[unit["class_id"]].append(int(key))
        self.built = {u["built_tech_id"]: self.forms[int(k)] for k, u in cache["units"].items()
                      if u["built_tech_id"] >= 0 and int(k) in self.forms}
        # Work form -> its places of work. A form is known by ID, or by the role name that the
        # catalog checks when it converts the shared gathering rates.
        self.workers = {int(k): w["role"] for k, w in cache["economy"]["workers"].items()}
        shared = {role: SHARED[resource] for resource, roles in fx.ROLES.items() for role in roles}
        self.roles = {uid: [(source, kind) for source, kinds in SOURCES.items() for kind, (ids, *_) in kinds.items()
                            if uid in ids] or [(shared[role], "villager")] * (role in shared)
                      for uid, role in self.workers.items()}
        self.world = World(cache, objects)
        self.reach = {c["id"]: self.world.reach(c) for c in cache["civs"].values()}
        self.live = {cid: found.techs for cid, found in self.reach.items()}
        # Every upgrade between two converted types: (issuing record, converted research, old, new).
        ids = {name: tid for tid, name in self.techs.items()}
        self.upgrades = sorted(
            (int(key), ids[name], self.forms[a], self.forms[b]) for key, tech in cache["techs"].items()
            if tech["civ_id"] == -1 or not automatic(tech) if (name := self.holder(int(key)))
            for op, a, b in self.world.given[int(key)]
            if op == UPGRADE and a in self.forms and b in self.forms and self.forms[a] != self.forms[b])
        self.refusals, self.sources, self._held, self._settled = {}, {}, {}, {}
        self._register(lookup.get("bonus_decisions", {}))

    # Sources and the containers of the converted document

    def _register(self, decisions):
        """List every source once. ``decisions`` only withdraws records the exporter refused."""
        switched = switches(self.cache)
        for key, tech in self.cache["techs"].items():
            tid, container = int(key), None
            civ = self.cache["civs"].get(str(tech["civ_id"]))
            if civ and automatic(tech):
                stage, refusal = eligibility(self.cache, civ, tech, self.live[civ["id"]], switched)
                if refusal:
                    self.refusals[tid] = refusal
                elif decisions.get(key, "added").startswith("added"):
                    container = "civ", self.civs[civ["id"]], stage
            elif tid in self.techs:
                container = "tech", self.techs[tid]
            self.sources["tech", tid] = Source(fx.commands(self.cache, tid), tid, container,
                                              {cid for cid, techs in self.live.items() if tid in techs})
        for civ in self.cache["civs"].values():
            name = self.civs[civ["id"]]
            self.sources["tree", civ["id"]] = Source(
                self.cache["effects"].get(str(civ["tree_effect_id"]), ()), None, ("civ", name, START), {civ["id"]})
            self.sources["team", civ["id"]] = Source(
                self.cache["effects"].get(str(civ["team_effect_id"]), ()), None, None, {civ["id"]})
        self.demands = {key: [self.demand(c, row) for c in row.commands] for key, row in self.sources.items()}
        self.claims = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for origin, rows in self.demands.items():
            for wanted, *_ in rows:
                for container, key, amount in wanted:
                    if container is not None:
                        self.claims[container][key][origin].append(amount)

    def holder(self, tid):
        """The converted research that a record belongs to, through single automatic steps only."""
        seen = set()
        while tid not in self.techs and tid not in seen:
            seen.add(tid)
            tech = self.cache["techs"].get(str(tid))
            if tech is None or not automatic(tech) or not len(tech["required"]) == tech["required_count"] == 1:
                return None
            tid = tech["required"][0]
        return self.techs.get(tid)

    def held(self, container):
        if container not in self._held:
            rows = self._contents(container)
            table = defaultdict(list)
            for name, mode, field, amount in rows:
                table[name, mode, field].append(amount)
            self._held[container] = {k: fold(k[1], v) for k, v in table.items()}
        return self._held[container]

    def _contents(self, container):
        kind, name, *stage = container
        owner = (self.rules.techs if kind == "tech" else self.rules.civilizations).get(name)
        if owner is None:
            return
        started = kind == "tech" or stage[0] == START
        effects = owner.effects if started else dict(owner.on_research).get(stage[0], ())
        for e in effects:
            for target in affected(e, self.rules.types, self.rules.techs):
                for mode in ("add", "multiply", "cost"):
                    for field, amount in getattr(e, mode):
                        yield target, mode, field, amount
        if kind == "tech":
            for target, spec in self.rules.types.items():
                if spec.group in owner.groups or target in owner.groups:
                    for field, amount in owner.changes:
                        yield target, "add", field, amount
            for site, amount in owner.supplies:
                yield site, "supply", "amount", amount
            for old, new in owner.upgrades:
                yield old, "upgrade", new, 1
        if started:
            yield from self._worker_contents(name, dict(owner.rates),
                                             "technologies" if kind == "tech" else "civilizations")

    def _worker_contents(self, name, rates, section):
        """Shared rates reach every form of the resource, a harvest entry only its own role."""
        for role, source, kind in self.places():
            key = f"worker:{role}:{source}"
            row = self.harvest.get(source, {}).get("worker_effects", {}).get(kind, {}).get(section, {}).get(name, {})
            for factor in (rates.get(source_resource(source)), row.get("rate")):
                if factor is not None:
                    yield key, "multiply", "rate", factor
            for field, mode in (("add_capacity", "add"), ("multiply_capacity", "multiply")):
                if field in row:
                    yield key, mode, "capacity", row[field]

    def settle(self, container, key):
        """Reason per claiming source, or None where the exported entry can only be its own."""
        if (container, key) not in self._settled:
            self._settled[container, key] = self._settle(
                self.held(container).get(key), key[1],
                {o: 1 if key[1] == "upgrade" else fold(key[1], v) for o, v in self.claims[container][key].items()})
        return self._settled[container, key]

    @staticmethod
    def _settle(held, mode, claims):
        idle = {o: None for o, v in claims.items() if close(v, neutral(mode))}
        active = {o: v for o, v in claims.items() if o not in idle}
        if held is None or not active:
            return {**{o: "effect_not_exported" for o in active}, **idle}
        if close(fold(mode, active.values()), held):
            return dict.fromkeys(claims)
        # Some sources are missing. Credit the rest only if exactly one selection explains the value.
        found = [] if len(active) > SEARCH else [
            pick for n in range(1, len(active)) for pick in combinations(sorted(active), n)
            if close(fold(mode, [active[o] for o in pick]), held)]
        if len(found) == 1:
            return {**{o: None if o in found[0] else "effect_not_exported" for o in active}, **idle}
        return {**dict.fromkeys(active, "effect_count_differs" if found else "effect_value_differs"), **idle}

    def judge(self, origin):
        """One verdict per command of a source."""
        verdicts = []
        for wanted, done, gaps in self.demands[origin]:
            gaps = set(gaps)
            for container, key, _ in wanted:
                reason = "effect_not_exported" if container is None else self.settle(container, key)[origin]
                if reason == "effect_not_exported":
                    reason = {"worker": "worker_role_change", "upgrade": "upgrade_not_exported",
                              "supply": "farm_supply_not_exported"}.get(
                                  "worker" if key[0].startswith("worker:") else key[1], reason)
                done += reason is None
                gaps |= {reason} if reason else set()
            flag = ("partial" if gaps else "carried") if done else "gap" if gaps else "moot"
            verdicts.append((flag, sorted(gaps)))
        return verdicts

    def unexplained(self, container):
        """Exported entries that no source of this container asks for, such as a misplaced effect."""
        claimed = self.claims[container] if container in self.claims else {}
        rows = [k for k, v in self.held(container).items() if k not in claimed and not close(v, neutral(k[1]))]
        if container[0] == "tech" and self.rules.techs[container[1]].new_age:
            # Age forms of buildings are exported as differences and have a reason of their own.
            forms = {self.forms.get(base) for base in self.aged.values()}
            rows = [k for k in rows if k[1] != "add" or k[0] not in forms]
        return sorted(rows)

    def unexplained_civilization(self, name):
        stages = [START, *dict(self.rules.civilizations[name].on_research)]
        return [(stage, *key) for stage in stages for key in self.unexplained(("civ", name, stage))]

    def upgrade_rights(self, civ, shown):
        """(allowed, unverified, missing) research names for the upgrades of one civilization.

        The tree has to show the better form, the player must be able to own the earlier one, and
        the research must be reachable. A tree that shows the form of a research that is disabled
        or has no known path contradicts itself, which is reported instead of decided.
        """
        found, off = self.reach[civ["id"]], disabled(self.cache, civ)
        owned = shown | {self.forms[uid] for uid in found.objects if uid in self.forms}
        pairs = {True: set(), False: set()}
        for step, tid, old, new in self.upgrades:
            if new in shown and old in owned:
                pairs[step in found.techs and tid not in off].add((self.techs[tid], old, new))
        # Another record may issue the same upgrade, so one open path does not matter beside a known one.
        missing = sorted(p for p in pairs[True] if p[1:] not in self.rules.techs[p[0]].upgrades)
        return {p[0] for p in pairs[True]}, {p[0] for p in pairs[False] - pairs[True]}, missing

    # One command: (claims on exported entries, parts already found, reasons)

    def demand(self, command, source):
        require(isinstance(command, (list, tuple)) and len(command) == 5
                and all(type(v) in (int, float) for v in command), "malformed effect command")
        op, a, b, c, d = command
        kind, name, *_ = source.container or (None, None)
        tech = self.rules.techs.get(name) if kind == "tech" else None
        faction = self.rules.civilizations.get(name) if kind == "civ" else None
        if op in (0, 4, 5):
            return self.attribute(command, source)
        if op == 3:
            return self.upgrade(a, b, source)
        if op == 2:
            return self.switch(a, b, source, faction)
        if op == 102:
            return self.off(self.techs.get(int(d)), faction)
        if op in (101, 103):
            return self.research(op, a, b, c, d, source)
        if op == 1:
            if (a, b) == (36, 1) and tech:
                return [(source.container, ("farm", "supply", "amount"), d)], 0, ()
            if (a, b) == (4, 1) and d >= 200 and faction and faction.free_housing:
                return [], 1, ()
            return [], 0, ("starting_resource" if a in range(4) else f"player_resource_{int(a)}",)
        known = {6: f"player_resource_multiplier_{int(a)}", 7: "spawned_unit", 8: "modified_technology"}
        # No meaning is guessed for any other operation number.
        return [], 0, (known.get(op, f"unsupported_operation_{int(op)}"),)

    def upgrade(self, a, b, source):
        if str(a) not in self.cache["units"] or str(b) not in self.cache["units"]:
            return [], 0, ("target_outside_cache",)
        old, new = self.forms.get(a), self.forms.get(b)
        if old is None or new is None:
            return [], 0, ("target_unconverted",)
        if old == new:
            return [], 0, ("age_form_as_differences" if b in self.aged else "ranks_merged_into_one_type",)
        civ_only = source.tid is None or source.container and source.container[0] == "civ"
        name = None if civ_only else self.holder(source.tid)
        return [(("tech", name) if name else None, (old, "upgrade", new), 1)], 0, ()

    def off(self, name, faction):
        if name is None:
            return [], 0, ()  # nothing converted to switch off
        done = bool(faction) and name in faction.disabled
        return [], int(done), () if done else ("disable_not_exported",)

    def switch(self, uid, on, source, faction):
        name = self.forms.get(uid)
        if str(uid) not in self.cache["units"]:
            return [], 0, ("target_outside_cache",)
        if not on:
            return self.off(name, faction)
        if name is None:
            return [], 0, ("target_unconverted",)
        if faction and name in faction.disabled or not self.unlocked(name, source):
            return [], 0, ("unlock_not_exported",)
        return [], 1, ()

    def unlocked(self, name, source):
        """The rules must gate the type by this very record, or by the conditions it stands for."""
        if source.tid is None:
            return True
        spec, tech = self.rules.types[name], self.cache["techs"][str(source.tid)]
        holder = self.holder(source.tid)
        if holder and not self.rules.techs[holder].new_age:
            return holder in spec.requires
        ages = [AGE_TECHS[r] for r in (*tech["required"], source.tid) if r in AGE_TECHS]
        gates = {spec.producer, *spec.requires, *spec.requires_any}
        others = [r for r in tech["required"] if r not in STAGES]
        return (tech["required_count"] == len(tech["required"]) and spec.age >= max(ages, default=1)
                and all(self.built.get(r) in gates for r in others))

    def research(self, op, tid, resource, mode, factor, source):
        name = self.techs.get(tid)
        if name is None:
            return [], 0, ("research_unconverted",)
        if mode != 2 or not 0 < factor <= 5 or op == 101 and resource not in range(-1, len(data.RESOURCES)):
            return [], 0, ("research_cost_set" if op == 101 else "research_time_set",)
        if op == 103:
            return [(source.container, (name, "multiply", "seconds"), fx.value(factor))], 0, ()
        kinds = data.RESOURCES if resource == -1 else [data.RESOURCES[int(resource)]]
        price = dict(zip(("food", "wood", "gold", "stone"), self.rules.techs[name].cost))
        return [(source.container, (name, "cost", k), fx.value(factor)) for k in kinds if price[k]], 0, ()

    def attribute(self, command, source):
        op, uid, group, attr, amount = command
        if (op, source.tid) in ((0, 93), (0, 437)):
            return self.aiming(uid, group, source.tid)
        if uid >= 0 and str(uid) not in self.cache["units"]:
            if self.roles.get(uid) and op in (4, 5):
                return self.worker(op, uid, attr, amount, source)
            return [], 0, ("worker_role_unmapped" if str(uid) in self.cache["economy"]["workers"]
                           else "target_outside_cache",)
        targets = [uid] if uid >= 0 else self.by_class.get(group, [])
        if not targets:
            return [], 0, ("target_outside_cache",)
        wanted, gaps = [], set()
        if uid < 0 and any(self.world.outside(self.reach[cid].objects, group) for cid in source.civs):
            gaps.add("target_outside_cache")     # a player can have a member that the rules do not know
        for target in targets:
            name = self.forms.get(target)
            if name is None:
                gaps.add("target_unconverted")
            elif target not in self.own:
                own = self.source[name]
                if own not in targets and not repeated(source.commands, command, own):
                    gaps.add("alias_form_only")
            else:
                rows, reason = self.change(op, name, attr, amount, source.tid)
                wanted += [(source.container, tuple(key), value) for *key, value in rows]
                gaps |= {reason} if reason else set()
        if uid < 0 and group == VILLAGERS and attr == 14 and op in (4, 5):
            wanted += self.role_capacity("add" if op == 4 else "multiply", amount, source)
        return wanted, 0, gaps

    def role_capacity(self, mode, amount, source):
        """A role with a capacity of its own no longer follows the villager type, so a command for
        the whole class must be repeated there. All other roles need no entry."""
        rows = []
        for role, place, kind in self.places():
            settings, key = self.harvest.get(place, {}), (f"worker:{role}:{place}", mode, "capacity")
            if kind == "villager" and source.container and (kind in settings.get("gatherer_capacities", {})
                                                            or key in self.held(source.container)):
                rows.append((source.container, key, fx.value(amount)))
        return rows

    def places(self):
        return sorted({(self.workers[uid], *place) for uid, found in self.roles.items() for place in found})

    def change(self, op, name, attr, amount, tid):
        spec = self.rules.types[name]
        if op == 0:
            return [], f"set_attribute_{int(attr)}"
        if tid == 315 and op == 5 and attr == 13:
            made = [n for n, t in self.rules.types.items() if t.producer == name and not t.footprint]
            return [(n, "multiply", "seconds", fx.value(1 / fx.value(amount))) for n in made], None
        if attr == 100 or attr in fx.PRICES:
            if op == 4:
                return [], "flat_cost_change"
            price = dict(zip(("food", "wood", "gold", "stone"), spec.cost))
            kinds = data.RESOURCES if attr == 100 else [fx.PRICES[attr]]
            return [(name, "cost", k, fx.value(amount)) for k in kinds if price[k]], None
        row = dict(attack=spec.attack, pierce=spec.pierce, gathers=spec.gathers, footprint=spec.footprint,
                   armors={str(k): v for k, v in spec.armors})
        found = fx.component(row, op, attr, amount)
        if found:
            return [(name, *found)], None
        if attr in (8, 9):
            if op == 5 or amount <= 0:
                return [], "negative_or_scaled_damage_class"
            cls = int(amount) // 256
            if attr == 9 and not spec.attack and not spec.attacks:
                return [], None
            if cls in (3, 4) and attr == 9 and cls not in dict(spec.attacks):
                return [], None
            return [], "damage_class_change"
        if attr in fx.STATS:
            unsuited = (attr == 14 and not spec.gathers or attr == 5 and spec.footprint
                        or attr in (10, 12) and not spec.attack)
            return [], None if unsuited else "negative_or_large_change"
        if attr == 13 and spec.gathers and op == 5:
            return [(name, "multiply", "work_multiplier", fx.value(amount))], None
        return [], "work_rate" if attr == 13 else f"attribute_{int(attr)}"

    def aiming(self, uid, group, tid):
        """Ballistics names projectiles, Thumb Ring names unit classes."""
        field, name = ("lead_tech", "accuracy_tech")[tid == 437], self.techs.get(tid)
        gaps, done = set(), 0
        for key, unit in self.cache["units"].items():
            shot = unit["projectile_id"] if unit["projectile_id"] >= 0 else unit["secondary_projectile_id"]
            if not (shot == uid if tid == 93 else unit["class_id"] == group):
                continue
            weapon = self.weapons.get(self.own.get(int(key)))
            if weapon and weapon.get(field) == name:
                done += 1
            elif int(key) not in self.forms:
                gaps.add("target_unconverted")
            elif int(key) in self.own and (self.rules.types[self.own[int(key)]].projectile or tid == 93):
                gaps.add("projectile_technology_not_exported")
        return [], done, gaps

    def worker(self, op, uid, attr, amount, source):
        """A role modifier lives in the shared rates or in the harvest settings of its source."""
        mode, field = {(5, 13): ("multiply", "rate"), (4, 14): ("add", "capacity"),
                       (5, 14): ("multiply", "capacity")}.get((op, attr), (None, None))
        if field is None:
            return [], 0, (f"worker_attribute_{int(attr)}",)
        return [(source.container, (f"worker:{self.workers[uid]}:{place}", mode, field), fx.value(amount))
                for place, _ in self.roles[uid]], 0, ()


def repeated(commands, command, own):
    """A command per form is one change only if the entry's own form receives it as often."""
    rows = [list(c) for c in commands]
    op, _, _, attr, amount = command
    return rows.count(list(command)) == rows.count([op, own, -1, attr, amount])


def source_resource(source):
    return next((resource for resource, name in SHARED.items() if name == source), "food")
