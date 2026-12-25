"""Follow each technology, civilization and team command into the converted rules.

The converted document is the evidence. A command counts as carried only if the rules hold
the same target, attribute and total. Everything else keeps an explicit reason.
"""
from __future__ import annotations

from collections import defaultdict
from math import isclose

from sim.civilizations import affected
from tools import sim_catalog_effects as fx
from tools import sim_data as data
from tools.sim_catalog import require
from tools.sim_work import SOURCES

FLAGS = ("carried", "partial", "gap", "moot")


def close(a, b):
    return isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)


def total(wanted):
    table = {}
    for name, mode, field, amount in wanted:
        key = name, mode, field
        table[key] = table.get(key, 0) + amount if mode == "add" else table.get(key, 1) * amount
    return table


class Ledger:
    def __init__(self, cache, rules, lookup, options=None):
        self.cache, self.rules = cache, rules
        self.own = {row["id"]: name for name, row in lookup["types"].items()}
        self.source = {name: uid for uid, name in self.own.items()}
        self.forms = {int(k[2:]): name for k, name in lookup["unit_keys"].items()}
        self.techs = {row["id"]: name for name, row in lookup["techs"].items()}
        self.aged = {v: int(k) for k, u in cache["units"].items() for v in u.get("age_variants", {}).values()}
        systems = (options or {}).get("systems", options or {})
        self.weapons = (systems.get("projectiles") or {}).get("weapons", {})
        self.harvest = (systems.get("harvest") or {}).get("sources", {})
        self.pairs = {tuple(pair) for t in rules.techs.values() for pair in t.upgrades}
        self.by_class = defaultdict(list)
        for key, unit in cache["units"].items():
            self.by_class[unit["class_id"]].append(int(key))
        self.roles = defaultdict(list)
        for source, kinds in SOURCES.items():
            for kind, (ids, *_) in kinds.items():
                for uid in ids:
                    self.roles[uid].append((source, kind))

    # Containers of the converted document

    def table(self, effects):
        return total((name, mode, field, amount) for e in effects
                     for name in affected(e, self.rules.types, self.rules.techs)
                     for mode in ("add", "multiply", "cost") for field, amount in getattr(e, mode))

    def judge(self, commands, *, tid=None, civ=None, stage=None, siblings=()):
        """One verdict per command. ``siblings`` are other sources that feed the same container."""
        tech = self.rules.techs.get(self.techs.get(tid)) if civ is None else None
        faction = self.rules.civilizations.get(civ)
        if tech:
            held = self.table(tech.effects)
        elif faction and stage:
            held = self.table(dict(faction.on_research).get(stage, ()))
        else:
            held = self.table(faction.effects) if faction else {}
        parsed = [self.demand(c, tid, tech, faction, stage) for c in commands]
        mine = total(w for wanted, *_ in parsed for w in wanted)
        everyone = total([*(w for wanted, *_ in parsed for w in wanted), *siblings])
        verdicts = []
        for wanted, done, gaps in parsed:
            gaps = set(gaps)
            for name, mode, field, _ in wanted:
                key = name, mode, field
                if key not in held:
                    gaps.add("effect_not_exported")
                elif close(held[key], mine[key]) or close(held[key], everyone[key]):
                    done += 1
                else:
                    gaps.add("effect_value_differs")
            flag = ("partial" if gaps else "carried") if done else "gap" if gaps else "moot"
            verdicts.append((flag, sorted(gaps)))
        return verdicts

    def wanted(self, commands, tid=None):
        return [w for c in commands for w in self.demand(c, tid, None, None, None)[0]]

    # One command: (attribute changes to look up, parts already found, reasons)

    def demand(self, command, tid, tech, faction, stage):
        require(isinstance(command, (list, tuple)) and len(command) == 5
                and all(type(v) in (int, float) for v in command), "malformed effect command")
        op, a, b, c, d = command
        if op in (0, 4, 5):
            return self.attribute(op, a, b, c, d, tid, tech, faction)
        if op == 3:
            return self.upgrade(a, b)
        if op == 2:
            return self.switch(a, b, tech, faction)
        if op == 102:
            return self.off(self.techs.get(int(d)), faction)
        if op in (101, 103):
            return self.research(op, a, b, c, d)
        if op == 1:
            if (a, b) == (36, 1) and tech:
                farm = dict(tech.supplies).get("farm")
                return [], int(farm == d), () if farm == d else ("farm_supply_not_exported",)
            if (a, b) == (4, 1) and d >= 200 and faction and faction.free_housing:
                return [], 1, ()
            return [], 0, ("starting_resource" if a in range(4) else f"player_resource_{int(a)}",)
        known = {6: f"player_resource_multiplier_{int(a)}", 7: "spawned_unit", 8: "modified_technology"}
        # No meaning is guessed for any other operation number.
        return [], 0, (known.get(op, f"unsupported_operation_{int(op)}"),)

    def upgrade(self, a, b):
        if str(a) not in self.cache["units"] or str(b) not in self.cache["units"]:
            return [], 0, ("target_outside_cache",)
        old, new = self.forms.get(a), self.forms.get(b)
        if old is None or new is None:
            return [], 0, ("target_unconverted",)
        if old == new:
            return [], 0, ("age_form_as_differences" if b in self.aged else "ranks_merged_into_one_type",)
        found = (old, new) in self.pairs
        return [], int(found), () if found else ("upgrade_not_exported",)

    def off(self, name, faction):
        if name is None:
            return [], 0, ()  # nothing converted to switch off
        done = bool(faction) and name in faction.disabled
        return [], int(done), () if done else ("disable_not_exported",)

    def switch(self, uid, on, tech, faction):
        name = self.forms.get(uid)
        if str(uid) not in self.cache["units"]:
            return [], 0, ("target_outside_cache",)
        if not on:
            return self.off(name, faction)
        if name is None:
            return [], 0, ("target_unconverted",)
        if tech and not tech.new_age and tech.name not in self.rules.types[name].requires:
            return [], 0, ("unlock_not_exported",)
        return [], 1, ()

    def research(self, op, tid, resource, mode, factor):
        name = self.techs.get(tid)
        if name is None:
            return [], 0, ("research_unconverted",)
        if mode != 2 or not 0 < factor <= 5:
            return [], 0, ("research_cost_set" if op == 101 else "research_time_set",)
        if op == 103:
            return [(name, "multiply", "seconds", fx.value(factor))], 0, ()
        kinds = data.RESOURCES if resource == -1 else [data.RESOURCES[int(resource)]]
        price = dict(zip(("food", "wood", "gold", "stone"), self.rules.techs[name].cost))
        return [(name, "cost", k, fx.value(factor)) for k in kinds if price[k]], 0, ()

    def attribute(self, op, uid, group, attr, amount, tid, tech, faction):
        if (op, tid) in ((0, 93), (0, 437)):
            return self.aiming(uid, group, tid)
        if uid >= 0 and str(uid) not in self.cache["units"]:
            if uid in self.roles and op in (4, 5):
                return self.worker(op, uid, attr, amount, tid, tech, faction)
            return [], 0, ("worker_role_unmapped" if str(uid) in self.cache["economy"]["workers"]
                           else "target_outside_cache",)
        targets = [uid] if uid >= 0 else self.by_class.get(group, [])
        if not targets:
            return [], 0, ("target_outside_cache",)
        wanted, gaps = [], set()
        for target in targets:
            name = self.forms.get(target)
            if name is None:
                gaps.add("target_unconverted")
            elif target not in self.own:
                source = self.source[name]
                if source not in targets and not self.repeated(op, source, attr, amount, tid):
                    gaps.add("alias_form_only")
            else:
                rows, reason = self.change(op, name, attr, amount, tid)
                wanted += rows
                gaps |= {reason} if reason else set()
        return wanted, 0, gaps

    def repeated(self, op, source, attr, amount, tid):
        """A command per form is one change if the entry's own form receives the same one."""
        if tid is None:
            return False
        return [op, source, -1, attr, amount] in [list(c) for c in fx.commands(self.cache, tid)]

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

    def worker(self, op, uid, attr, amount, tid, tech, faction):
        """A role modifier lives in the shared rates or in the harvest settings of its source."""
        field = {(5, 13): "rate", (4, 14): "add_capacity", (5, 14): "multiply_capacity"}.get((op, attr))
        if field is None:
            return [], 0, (f"worker_attribute_{int(attr)}",)
        for source, kind in self.roles[uid]:
            resource = source_resource(source)
            rates = dict(tech.rates if tech else faction.rates if faction else ())
            if field == "rate" and resource in rates and close(rates[resource], fx.value(amount)):
                return [], 1, ()
            rows = self.harvest.get(source, {}).get("worker_effects", {}).get(kind, {})
            row = (rows.get("technologies", {}).get(tech.name) if tech else
                   rows.get("civilizations", {}).get(next((k for k, v in self.rules.civilizations.items()
                                                           if v is faction), None))) or {}
            if field in row and close(row[field], fx.value(amount)):
                return [], 1, ()
        return [], 0, ("worker_role_change",)


def source_resource(source):
    return {"forest": "wood", "gold_vein": "gold", "stone_vein": "stone"}.get(source, "food")


def reached(cache, civ):
    """Upper bound of what one civilization can research, including automatic hidden records.

    Starts from the visible researches, unit upgrades and building completions. Choices that
    exclude each other are not modelled, so this never hides a regular record.
    """
    entries = civ["entries"]
    off = {int(c[4]) for c in cache["effects"].get(str(civ["tree_effect_id"]), ()) if c[0] == 102}
    done = {e["id"] for e in entries if e["kind"] == "tech"} | {104}
    done |= {e["trigger_tech_id"] for e in entries if e["trigger_tech_id"] is not None}
    done |= {cache["units"][str(e["id"])]["built_tech_id"] for e in entries
             if e["kind"] != "tech" and str(e["id"]) in cache["units"]} - {-1}
    done -= off
    hidden = [t for t in cache["techs"].values() if t["producer_id"] in (None, -1)
              and t["civ_id"] in (-1, civ["id"]) and t["id"] not in off]
    done |= {t["id"] for t in hidden if t["civ_id"] == civ["id"] and not t["required"] and not t["required_count"]}
    while True:
        new = {t["id"] for t in hidden if t["id"] not in done and 0 < t["required_count"] <= len(t["required"])
               and len(set(t["required"]) & done) >= t["required_count"]}
        if not new:
            return done
        done |= new
