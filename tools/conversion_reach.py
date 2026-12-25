"""What one civilization can research and field, closed over enable, upgrade and spawn commands.

The visible tech tree is only the start. A reachable research may enable an object that the tree
does not list, and that object may complete a further research once it is built.
"""
from __future__ import annotations

from collections import defaultdict, deque, namedtuple

from tools import sim_catalog_effects as fx

ENABLE, UPGRADE, SPAWN = 2, 3, 7
# DAT object types: eye candy, trees, flags, corpses, birds and projectiles are never trained.
DECORATION, PROJECTILE = {10, 15, 20, 25, 30, 40, 90}, {60}
FORMS = ("transform", "dead")     # census links that lead to another living form of the same object
# techs and objects are certain. doubtful objects depend on something that the source leaves open.
Reach = namedtuple("Reach", "techs objects doubtful")


def tree_commands(cache, civ):
    """Commands that hold for a civilization from the start, whatever it researches."""
    return [c for key in ("tree_effect_id", "team_effect_id") for c in cache["effects"].get(str(civ[key]), ())]


def disabled(cache, civ):
    return {int(c[4]) for c in tree_commands(cache, civ) if c[0] == 102}


def automatic(tech):
    return tech["producer_id"] in (None, -1)


def grants(commands):
    """(operation, object, new form) of the commands that give a player another object."""
    return [(op, int(a), int(b)) for op, a, b, *_ in commands
            if a >= 0 and (op == ENABLE and b == 1 or op == UPGRADE and b >= 0 or op == SPAWN)]


def values(item, name):
    """Every value of a census field over all civilization slots."""
    rows = item.get("variants", {}).get(name)
    return [value for value, _ in rows] if rows else [item.get(name)]


class World:
    """Relations between the objects of one build. The census adds what the tree cache leaves out."""

    def __init__(self, cache, objects=None):
        self.cache, self.census = cache, (objects or {}).get("objects", {})
        self.given = {int(k): grants(fx.commands(cache, int(k))) for k in cache["techs"]}
        self.follow, self.placed = defaultdict(list), defaultdict(list)
        for tech in cache["techs"].values():
            for tid in set(tech["required"]):
                self.follow[tid].append(tech)
            if not automatic(tech):
                self.placed[tech["producer_id"]].append(tech)
        self.forms, self.built = defaultdict(set), {}
        for key, unit in cache["units"].items():
            uid, base = int(key), unit.get("other_form_of")
            if base is not None:
                self.forms[base].add(uid)
                self.forms[uid].add(base)
            self.forms[uid] |= {v for v in (*unit.get("age_variants", {}).values(), unit["head_id"], unit["stack_id"])
                                if v >= 0}
            self.built[uid] = unit["built_tech_id"]
        for key, item in self.census.items():
            for links in values(item, "links"):
                self.forms[int(key)] |= {links[k] for k in FORMS if k in links and self.living(links[k])}
            if key not in cache["units"] and item.get("built_tech") is not None:
                self.built[int(key)] = item["built_tech"]
        self.starts = defaultdict(list)
        for key, item in self.census.items():
            for cid in item["start_civs"] if self.living(int(key)) else ():
                sites = item.get("civ_sites", {}).get(str(cid), item["sites"] if "civ_sites" not in item else [])
                self.starts[cid].append((int(key), set(sites)))

    def living(self, uid):
        item = self.census.get(str(uid))
        return item is None or item["type"] not in DECORATION | PROJECTILE

    def class_of(self, uid):
        """None if neither source describes the object."""
        row = self.cache["units"].get(str(uid)) or self.census.get(str(uid))
        return row["class_id"] if row else None

    def outside(self, uids, group):
        """Objects outside the cache that a command for this class reaches, or may reach."""
        return {uid for uid in uids if str(uid) not in self.cache["units"] and self.class_of(uid) in (None, group)}

    def reach(self, civ):
        techs, held = self._close(civ, False)
        return Reach(techs, held, self._close(civ, True)[1] - held)

    def unlocked(self, civ, techs):
        """Objects that a command enables or spawns outright, without an earlier form."""
        rows = [*grants(tree_commands(self.cache, civ)), *(g for tid in techs for g in self.given.get(tid, ()))]
        return {a for op, a, _ in rows if op != UPGRADE}

    def _opens(self, tech, own, techs, held, loose):
        """Is this unlisted record reachable? ``loose`` also accepts what the source leaves undecided."""
        required, count = set(tech["required"]), tech["required_count"]
        met = len(required & techs)
        if automatic(tech):
            if not required and not count:
                return own or loose
            if 0 < count <= len(tech["required"]) and met >= count:
                return True
        elif tech["producer_id"] not in held and str(tech["producer_id"]) in self.cache["units"]:
            return False
        return loose and met >= min(count, len(required))

    def _close(self, civ, loose):
        """Follow every new research and object once, until nothing new appears."""
        cache, cid, off = self.cache, civ["id"], disabled(self.cache, civ)
        units, workers = cache["units"], cache["economy"]["workers"]
        techs, held, queue = set(), set(), deque()
        later, sites = defaultdict(set), defaultdict(set)   # what an object still has to appear for

        def study(tid):
            if tid not in techs and tid not in off:
                techs.add(tid)
                queue.append((tid, True))

        def own(uid):
            if uid not in held:
                held.add(uid)
                queue.append((uid, False))

        def give(rows):
            for op, old, new in rows:
                if op != UPGRADE:
                    own(old)
                elif old in held or loose and not self.census and str(old) not in units:
                    own(new)
                else:
                    later[old].add(new)

        def look(rows):
            for tech in rows:
                if tech["civ_id"] in (-1, cid) and self._opens(tech, tech["civ_id"] == cid, techs, held, loose):
                    study(tech["id"])

        study(104)
        for entry in civ["entries"]:
            (study if entry["kind"] == "tech" else own)(entry["id"])
            if entry["trigger_tech_id"] is not None:
                study(entry["trigger_tech_id"])
        give(grants(tree_commands(cache, civ)))
        if loose:   # an ally may bring its team effect along
            for ally in cache["civs"].values():
                give(grants(cache["effects"].get(str(ally["team_effect_id"]), ())))
        for uid, places in self.starts[cid]:
            if places & held or any(str(s) in workers for s in places) or loose and places:
                own(uid)
            for site in places:
                sites[site].add(uid)
        look(cache["techs"].values())
        while queue:
            key, researched = queue.popleft()
            if researched:
                give(self.given.get(key, ()))
                look(self.follow.get(key, ()))
                continue
            for uid in (*self.forms.get(key, ()), *later.pop(key, ()), *sites.get(key, ())):
                own(uid)
            if self.built.get(key, -1) >= 0:
                study(self.built[key])
            look(self.placed.get(key, ()) if loose else ())
        return techs, held
