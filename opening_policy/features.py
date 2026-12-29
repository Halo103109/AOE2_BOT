"""Visible numeric features for the small CPU actor/critic experiment.

Raw unit handles are used only to join rows. They are never numeric features.
Different fields select different subsets of the same canonical actions.
"""
from __future__ import annotations

from collections import Counter
from math import dist

import numpy as np

from .menu import MAX_ACTORS, check

DOMAINS = "decision production upgrade construction economy scouting tactics lifecycle".split()
FIELDS = "domain verb actor item target point members".split()
VERBS = ("stop train research build finish gather wait reserve release move guard assault "
         "continue_current interrupt_pause resume yield_to_base renew").split()
PURPOSES = "food wood gold stone explore withdraw".split()
ITEMS = ("archer barracks bloodlines bodkin_arrow bow_saw cannon_galleon castle castle_age cavalier "
         "cavalier_line crossbowman crossbows dock double_bit_axe elite_skirm elite_skirmisher farm "
         "feudal fire_ship fishing_ship fletching forging galley gate gold_mining hand_cart "
         "heavy_fire_ship horse_collar house imperial knight loom lumber_camp mangonel market "
         "masonry militia mill mining_camp monastery monk naval_drill pikeman pikes ram range scale "
         "scout skirmisher smith spearman stable stone_mining swordsman tower town_center trade_cart "
         "trade_ship transport university villager wall war_galley weapons_drill wheelbarrow wonder "
         "workshop").split()
TYPES = "town_center villager barracks range stable scout militia knight spearman archer skirmisher".split()
VERSION = "campaign-view-2"


def _hot(value, keys):
    return [float(k == value) for k in keys] + [float(bool(value) and value not in keys)]


def _vec(values):
    x = np.asarray(values, dtype=np.float64)
    check(x.ndim == 1 and np.isfinite(x).all(), "non-finite feature")
    return np.clip(x, -4., 4.)


def _cost(stock):
    return [v / 500 for v in stock]


def context(step):
    s = step.state
    counts = Counter(u[1] for u in s.own if u[3])
    enemy = Counter(c[1] for c in s.contacts)
    previous = Counter(a.verb for a in step.prefix)
    options = Counter(a.domain for a in step.legal)
    saving = step.saving
    features = [
        1., s.tick / (s.hz * 1800), s.age / 4, s.population / 100, s.limit / 100,
        step.remaining_pop / 10, len(s.technologies) / 25, len(s.resources) / 100,
        len(s.tasks) / 30, len(step.prefix) / 3, len(s.contacts) / 25,
        sum(c[-1] for c in s.contacts) / 25, float(saving is not None),
        (saving.expires - s.tick) / (s.hz * 60) if saving else 0.,
        *_cost(s.stock), *_cost(step.available),
        *_cost(saving.target.cost if saving else (0, 0, 0, 0)),
        *(counts[k] / 20 for k in TYPES), *(enemy[k] / 20 for k in TYPES),
        *(previous[k] / 3 for k in VERBS), *(options[k] / 10 for k in DOMAINS),
        *_hot(saving.target.item if saving else "", ITEMS),
    ]
    # Most recent four *settled* wakes. No current action inside the critic.
    for i in range(1, 5):
        if i > len(s.history):
            features.extend([0.] * (9 + len(VERBS)))
            continue
        tick, stock, population, n, actions = s.history[-i]
        history = Counter(a[1] for a in actions)
        features.extend([1., (s.tick - tick) / (s.hz * 60),
                         *_cost(tuple(x-y for x, y in zip(s.stock, stock, strict=True))),
                         (s.population - population) / 10, (len(s.contacts) - n) / 10,
                         len(actions) / 3, *(history[k] / 3 for k in VERBS)])
    return _vec(features)


def options(query):
    """Mean over truly compatible continuations, never over blocked alternatives."""
    step, s = query.step, query.step.state
    own = {u[0]: u for u in s.own}
    hp = {u[0]: u[1] for u in s.readiness}
    tasks = {t[0]: t for t in s.tasks}
    targets = {r[0]: r[2] for r in s.resources}
    targets.update({u[0]: u[2] for u in s.own})
    contact = {c[2]: c for c in s.contacts}
    groups = {option: [] for option in query.options}
    for a in step.legal:
        if any(getattr(a, key) != value for key, value in query.parameters):
            continue
        unit = own.get(a.actor)
        task = tasks.get(a.actor)
        actor_pos = unit[2] if unit else (0., 0.)
        point, target, purpose = a.point, a.target, a.resource
        if task and len(task) == 15 and a.verb == "resume" and not a.diversion:
            # Restoring a task without new parameters still has a destination.
            # Resolve private handles against this seat's own observed objects.
            purpose, target, point = task[9:12]
        dest = point or targets.get(target, actor_pos)
        foe = contact.get(dest) if point else None
        # Absolute handles are lookup keys only. Include unit counts, composition
        # and geometry so a leader alone is distinguishable from its formation.
        squad = [own[i] for i in a.actors] if unit else []
        n = len(squad)
        center = tuple(sum(u[2][i] for u in squad) / max(1, n) for i in range(2))
        vec = [
            *_hot(a.domain, DOMAINS), *_hot(a.verb, VERBS), *_hot(a.item, ITEMS),
            *_hot(purpose, PURPOSES), *_hot(unit[1] if unit else "", TYPES),
            *_hot(task[2] if task else "", VERBS), *_cost(a.cost), a.pop / 5,
            actor_pos[0] / 100, actor_pos[1] / 100, dest[0] / 100, dest[1] / 100,
            dist(actor_pos, dest) / 50, hp.get(a.actor, 0) / 100, unit[6] / 10 if unit else 0,
            float(bool(foe)), foe[3] / 100 if foe else 0., float(foe[-1]) if foe else 0.,
            float(bool(task) and task[4] == "paused"),
            (task[5] - s.tick) / (60 * s.hz) if task else 0.,
            float(bool(task) and task[7]), float(bool(task) and task[8]),
            float(bool(step.saving) and a == step.saving.target),
            n / MAX_ACTORS, sum(hp.get(u[0], 0) for u in squad) / 500,
            len({u[1] for u in squad}) / MAX_ACTORS,
            center[0] / 100, center[1] / 100,
            max((dist(center, u[2]) for u in squad), default=0.) / 20,
        ]
        groups[getattr(a, query.field)].append(vec)
    rows = []
    for group in groups.values():
        check(group, "unreachable option")
        rows.append(_vec([1., *_hot(query.field, FIELDS), len(group) / 20,
                          *np.mean(group, axis=0)]))
    return np.stack(rows)


CONTEXT = 26 + 2 * len(TYPES) + len(VERBS) + len(DOMAINS) + len(ITEMS) + 1 + 4 * (9 + len(VERBS))
OPTION = (1 + len(FIELDS) + 1 + 1 + sum(len(keys)+1 for keys in
          (DOMAINS, VERBS, ITEMS, PURPOSES, TYPES, VERBS)) + 26)
