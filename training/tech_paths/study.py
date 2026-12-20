"""Fixed experiments. Split by target lines, never by rows or random seed."""

from __future__ import annotations

from collections import Counter, defaultdict

from .ranker import FEATURES, PARAMS, proposals, rollout
from .solver import Board, work

# One conversion technology can affect several unit families (e.g. naval upgrades).
# Validate the connected components against both rule files before creating any labels.
LINES = {
    "train": (
        ("militia", "swordsman", "man_at_arms", "long_swordsman", "two_handed_swordsman", "champion"),
        ("spearman", "pikeman", "halberdier"),
        ("archer", "crossbowman", "arbalester"),
        ("skirmisher", "elite_skirmisher"),
        ("scout", "light_cavalry", "hussar"),
        ("ram", "capped_ram", "siege_ram"),
        ("fishing_ship",),
        ("trade_cart",),
        ("eagle_scout", "eagle_warrior", "elite_eagle_warrior"),
    ),
    "held": (
        ("knight", "cavalier", "paladin"),
        ("camel", "heavy_camel"),
        ("galley", "war_galley", "galleon", "fire_galley", "fire_ship", "heavy_fire_ship", "fast_fire_ship"),
        ("cannon_galleon", "elite_cannon_galleon"),
        ("monk",),
        ("cavalry_archer", "heavy_cavalry_archer"),
    ),
}
CIVS = {
    "standard": ("", "agrarian", "maritime", "cavalry"),
    "local": ("franks", "georgians", "incas", "mongols", "poles", "spanish", "bulgarians"),
}
# Stock is supplied AFTER the opening, independent of the target or teacher.
OPENINGS = (
    ((), 775),
    (("barracks",), 600),
    (("economic_site", "dock", "feudal"), 525),
    (("barracks", "dock", "feudal", "range", "smith", "castle_age"), 205),
)
BANKS = {"rich": (6000, 4500, 4500, 1200), "tight": (5000, None, 3500, 750),
         "low_gold": (4500, 2000, 65, 0)}
SITES = ("mill", "folwark", "settlement")
METHODS = ("cheap", "near", "learned", "teacher")


def config(profiles, smoke=False):
    return dict(
        schema="static-paths.v1", scope="one direct train, no income, serial, legal sites and free population",
        score="1000 * sum(food,wood,gold,stone) + sum(round(1000 * seconds))",
        split="connected target upgrade lines across profiles", stochastic=False,
        civs={p: CIVS[p][:1] if smoke else CIVS[p] for p in profiles},
        lines={part: values[:1] if smoke else values for part, values in LINES.items()},
        openings=OPENINGS, sites=SITES, banks=BANKS, methods=METHODS, features=FEATURES,
        model=PARAMS, smoke=smoke,
    )


def validate_split(profiles, plan):
    groups = {}
    for split, families in plan["lines"].items():
        for index, line in enumerate(families):
            for key in line:
                if key in groups:
                    raise ValueError("duplicate target")
                groups[key] = (split, index)
    graph = defaultdict(set)
    for rules in profiles.values():
        for tech in rules.techs.values():
            component = {x for pair in tech.upgrades for x in pair}
            for key in component:
                graph[key].update(component)
        for c in rules.civilizations.values():
            for a, b in c.replacements:
                graph[a].add(b)
                graph[b].add(a)
    for key, identity in groups.items():
        seen, pending = set(), [key]
        while pending:
            current = pending.pop()
            if current not in seen:
                if current in groups and groups[current] != identity:
                    raise ValueError("upgraded or replaced target crosses line groups")
                pending.extend(graph[current])
                seen.add(current)


def opening(rules, civ, steps, sites):
    initial = Board(rules, civ)
    actual = []
    for key in steps:
        if key == "economic_site":
            key = next(n for n in sites if n in initial.types and n not in initial.disabled)
        actual.append(initial.aliases.get(key, key))
    initial.replay(actual, BANKS["rich"])
    research = tuple(k for k in actual if k in initial.techs)
    buildings = tuple(initial.buildings) + tuple(k for k in actual if k in initial.types)
    return Board(rules, civ, buildings, research), actual


def queries(profiles, plan, split):
    for profile, rules in sorted(profiles.items()):
        for civ in plan["civs"][profile]:
            for start, (steps, wood) in enumerate(plan["openings"]):
                board, opening_path = opening(rules, civ, steps, plan["sites"])
                for group, names in enumerate(plan["lines"][split]):
                    for target in names:
                        if target not in rules.types:
                            continue  # an unrepresented type is not a negative label
                        task = board.goal(target)
                        for condition, bank in sorted(plan["banks"].items()):
                            stock = tuple(wood if n is None else n for n in bank)
                            candidates = proposals(board, task.name, board.initial, stock)
                            oracle = task.solve(stock, candidates)
                            query = dict(
                                id=f"{profile}/{civ}/{start}/{condition}/{target}", split=split,
                                profile=profile, civ=civ, group=group, target=target, resolved=task.name,
                                opening=opening_path, bank=stock, condition=condition,
                                features=candidates, teacher=oracle,
                            )
                            yield board, query


def evaluate(board, query, weights):
    teacher = query["teacher"]
    ok = teacher["status"] == "ok"
    results = {}
    for name in METHODS:
        if name == "teacher":
            if ok:
                results[name] = dict(path=teacher["path"], spent=teacher["spent"], complete=True)
            continue
        trial = rollout(name, board, query["resolved"], query["bank"], weights)
        if trial["complete"] and (not ok or work(trial["spent"]) < teacher["cost"]):
            raise AssertionError("rollout refutes teacher optimum")
        if ok and (not trial["path"] or trial["path"][0] not in teacher["values"]):
            raise AssertionError("missing first step")
        if ok and trial["complete"]:
            first_value = teacher["values"][trial["path"][0]]
            if first_value is None or work(trial["spent"]) < first_value:
                raise AssertionError("rollout refutes first-step value")
        results[name] = trial
    return results


def counts(rows):
    return dict(
        queries=len(rows), cases=dict(Counter(r["teacher"]["status"] for r in rows)),
        groups=len({r["group"] for r in rows}), targets=len({r["target"] for r in rows}),
        candidates=sum(len(r["features"]) for r in rows),
        dead_choices=sum(v is None for r in rows for v in r["teacher"].get("values", {}).values()),
    )


def metrics(rows):
    """Compare path costs only on completed paths. Preserve failures as their own count."""
    result = {}
    for name in METHODS:
        first_optimal = first_dead = complete = optimal = total_actions = 0
        excess = []
        deltas = [0] * 5
        for row in rows:
            t = row["teacher"]
            outcome = row["results"][name]
            first = t["values"][outcome["path"][0]]
            first_optimal += first == t["cost"]
            first_dead += first is None
            total_actions += len(outcome["path"])
            if outcome["complete"]:
                complete += 1
                value = work(outcome["spent"])
                optimal += value == t["cost"]
                excess.append((value - t["cost"]) / 1000)
                for i, (actual, ref) in enumerate(zip(outcome["spent"], t["spent"], strict=True)):
                    deltas[i] += actual - ref
        result[name] = dict(
            first_optimal=first_optimal, first_dead=first_dead, completed=complete,
            path_optimal=optimal, checked_steps=total_actions,
            mean_excess=round(sum(excess) / complete, 4) if complete else None,
            max_excess=max(excess, default=None),
            mean_delta_food_wood_gold_stone_ms=[round(x / complete, 4) for x in deltas] if complete else None,
        )
    return {"denominator": len(rows), "methods": result}


def summary(rows):
    feasible = [r for r in rows if r["teacher"]["status"] == "ok"]
    # Distinct first-step quality. Singletons and all-tied queries cannot test a ranker.
    informative = [r for r in feasible if len(set(r["teacher"]["values"].values())) > 1]
    negatives = [r for r in rows if r["teacher"]["status"] != "ok"]
    return dict(
        **counts(rows), feasible=metrics(feasible), informative=metrics(informative),
        multistep=sum(len(r["teacher"]["path"]) > 1 for r in feasible),
        infeasible_with_legal_move=sum(bool(r["features"]) for r in negatives),
        unaided_negative_starts=sum(bool(r["results"]["learned"]["path"]) for r in negatives),
        negative_completions=sum(r["results"]["learned"]["complete"] for r in negatives),
    )
