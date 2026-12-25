"""Bind every source ID to its rules entry and back, against reviewed tables and source relations.

The lookup is the thing under test here, so it never serves as its own reference.
"""
from __future__ import annotations

from collections import defaultdict
import re

from tools import sim_catalog as catalog
from tools import sim_combat_profile as combat
from tools import sim_profile as base

TRAP = 199     # only the work profile adds it, and that profile leaves the descriptive views alone
UNITS = {**catalog.RESERVED, **catalog.UNIT_KEYS, **combat.SIEGE, TRAP: "fish_trap"}
TECHS = {**catalog.TECH_KEYS, **combat.TECHS}
# Reviewed other forms that share one entry. The source has to state the relation as well.
SHARED = {293: 83, 1258: 35, 621: 109}


def source_id(name, table, prefix):
    """The one ID that a rules name stands for, or None. A reviewed ID has no second, numeric name."""
    found = next((uid for uid, key in table.items() if key == name), None)
    if found is None and (match := re.fullmatch(prefix + r"(0|[1-9]\d*)", name)) and int(match[1]) not in table:
        return int(match[1])
    return found


def related(units, uid, root):
    """Does the source itself connect these two objects?"""
    a, b = units[str(uid)], units[str(root)]
    return a.get("other_form_of") == root or b.get("other_form_of") == uid or b["head_id"] == uid


def expected_units(cache, names):
    """{ID: (name, relation)} for all exported types. own, shared_form or age_form."""
    units, roots = cache["units"], {name: source_id(name, UNITS, "id") for name in names}
    found = {uid: (name, "own") for name, uid in roots.items() if uid is not None}
    for uid, root in SHARED.items():
        if root in found and str(uid) in units and str(root) in units:
            found[uid] = found[root][0], "shared_form"
    for uid, (name, _) in list(found.items()):
        for form in units.get(str(uid), {}).get("age_variants", {}).values():
            found.setdefault(form, (name, "age_form"))
    return found


def numbered(rows, prefix):
    """{ID: value} plus the keys that are no plain ID, such as id074."""
    good = {k: int(k[len(prefix):]) for k in rows if re.fullmatch(prefix + r"(0|[1-9]\d*)", k)}
    return {uid: rows[k] for k, uid in good.items()}, sorted(rows.keys() - good.keys())


def differing(actual, expected):
    """IDs that are missing, additional or bound to something else."""
    return sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))


def check(cache, rules, lookup):
    """(errors, notices, aliases). Any error means that some ID or name cannot be trusted."""
    units, techs = cache["units"], cache["techs"]
    linked = expected_units(cache, rules.types)
    objects = {uid: name for uid, (name, _) in linked.items()}
    research = {source_id(name, TECHS, "tech"): name for name in rules.techs}
    unknown = [n for n in rules.types if source_id(n, UNITS, "id") is None]
    unknown += [n for n in rules.techs if source_id(n, TECHS, "tech") is None]
    research.pop(None, None)
    keys, odd = numbered(lookup["unit_keys"], "id")
    tech_keys, odd_techs = numbered(lookup["tech_keys"], "tech")
    bound = {row["id"]: name for name, row in lookup["types"].items()}
    civs = {c["tree"].lower(): c["id"] for c in cache["civs"].values()}
    named_civs = {name: row["id"] for name, row in lookup["civilizations"].items()}

    def view(section, expected, rows):
        """A descriptive copy of the binding. It lists every source record, mapped or not."""
        actual = {int(k): row.get("key") for k, row in lookup.get(section, {}).items()}
        return [uid for uid in differing(actual, {int(k): expected.get(int(k)) for k in rows})
                if uid != TRAP or actual.get(uid) is not None] + [int(k) for k in rows if int(k) not in actual]
    # A line is an ordered chain of ranks, and its first member is the base of the others. Each line ID therefore
    # has to repeat its own source chain. Only the key of a member may be shared, by the reviewed forms above.
    lines = {line: [(item["id"], item["key"]) for item in row] for line, row in lookup.get("lines", {}).items()}
    chains = {line: [(uid, objects.get(uid)) for uid in chain] for line, chain in cache["lines"].items()}
    skipped = {int(k) for k, reason in lookup["excluded_units"].items() if reason != "canonical_form"}
    errors = dict(
        name_without_reviewed_id=sorted(unknown),
        source_record_with_another_id=sorted(f"{part}:{k}" for part in ("units", "techs", "civs")
                                             for k, row in cache[part].items() if str(row["id"]) != k),
        type_bound_to_another_object=sorted(
            {bound.get(uid) or objects[uid] for uid in differing(bound, {u: n for u, (n, r) in linked.items()
                                                                         if r == "own"})}
            # The combat values and the production data may come from another form of the same object.
            | {name for name, row in lookup["types"].items() for field in ("form_id", "production_id")
               if field in row and objects.get(row[field]) != name}),
        object_key_differs=differing(keys, objects),
        technology_bound_to_another_research=differing({r["id"]: n for n, r in lookup["techs"].items()}, research),
        technology_key_differs=differing(tech_keys, research),
        malformed_key=odd + odd_techs,
        shared_form_without_source=sorted(uid for uid, (name, relation) in linked.items() if relation == "shared_form"
                                          and not related(units, uid, SHARED[uid])),
        object_view_differs=sorted(set(view("units", objects, units))),
        technology_view_differs=sorted(set(view("research", research, techs))),
        line_view_differs=differing(lines, chains),
        legacy_name_differs=[*differing(lookup.get("legacy_types", {}), {n: objects.get(i) for n, i in base.ALIASES.items()}),
                             *differing(lookup.get("legacy_techs", {}), {n: research.get(i) for n, i in base.TECHS.items()})],
        civilization_bound_to_another_slot=sorted(
            (rules.civilizations.keys() ^ named_civs.keys())
            | {n for n, uid in named_civs.items() if civs.get(n) != uid}),
        mapped_and_excluded=sorted(skipped & objects.keys() - {TRAP}))
    aliases = defaultdict(list)
    for uid, (_, relation) in sorted(linked.items()):
        aliases[relation].append(uid)
    # Other forms that the source states, but no reviewed alias covers. They stay without a key.
    open_forms = {int(k) for k, u in units.items() if int(k) not in objects and u.get("other_form_of") in objects}
    open_forms |= {u["head_id"] for k, u in units.items() if int(k) in objects and u["head_id"] >= 0} - objects.keys()
    notices = dict(form_without_reviewed_alias=sorted(open_forms))
    return errors, notices, dict(aliases)
