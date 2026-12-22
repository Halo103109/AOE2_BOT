"""Seat-local pre-action features. No map seed, seat ID, policy ID or referee data."""
from collections import Counter
from math import dist

from .protocol import require

HISTORY = 4
FIELDS = ('minutes', 'age', 'allies', 'enemies', 'food', 'wood', 'gold', 'stone',
          'pop', 'room', 'cap_room', 'workers', 'army', 'bows', 'screens', 'horse',
          'ranges', 'stables', 'in_queue', 'techs', 'has_contact', 'has_memory',
          'visible_bows', 'visible_screens', 'visible_spears', 'visible_horse',
          'visible_forts', 'visible_workers', 'visible_army', 'last_enemy_age',
          'remembered_screens', 'home_pressure', 'nearest_fort', 'has_visible_fort',
          'known_resources', 'previous_action', 'elapsed', 'observed')
SCHEMA = 'ab.loop.view.v1'
BOWS = ('archer', 'crossbowman', 'arbalester')
SCREENS = ('skirmisher', 'elite_skirmisher')
HORSE = ('knight', 'scout', 'light_cavalry', 'cavalier', 'paladin', 'hussar')
SPEARS = ('spearman', 'pikeman', 'halberdier')
FORTS = ('tower', 'castle', 'town_center', 'watch_tower', 'guard_tower', 'keep')


def frame(view, rules, previous=-1, last_tick=None):
    from sim.model import View
    if not isinstance(view, View):
        raise TypeError('only a seat View is accepted')
    require(last_tick is None or 0 <= last_tick < view.tick, 'non-monotone observation')
    own = Counter(u.kind for u in view.own if u.finished)
    allies = set(view.allies) | {view.owner}
    current = [v for v in view.visible if v.owner not in allies]
    visible = {v.id for v in current}
    old = [v for v in view.memory if v.owner not in allies and v.id not in visible]
    require(all(0 <= u.tick <= view.tick for u in (*current, *old)), 'future contact')
    types = rules.types

    def soldier(u):
        unit = types[u.kind]
        return bool(unit.attack and not unit.gathers and not unit.footprint)

    def count(items, family):
        return sum(u.kind in family for u in items) / 20

    bases = [u.pos for u in view.own if u.kind == 'town_center' and u.finished]
    ours = [u for u in view.own if u.finished and soldier(u)]
    forts = [c for c in current if c.kind in FORTS and c.finished]
    army = [u for u in current if soldier(u)]
    last = min(((view.tick - u.tick) / view.hz for u in (*current, *old)), default=-1)
    nearest = min((dist(u.pos, f.pos) for f in forts for u in ours), default=-1)
    values = [view.tick / view.hz / 3600, view.age / 4,
              len((allies - {view.owner}) & set(view.active_players)) / 8,
              len(set(view.active_players) - allies) / 8,
              *(n/1000 for n in view.stock), view.pop/200, (view.limit-view.pop)/20,
              (view.pop_cap-view.pop)/200 if view.pop_cap else -1,
              sum(bool(types[u.kind].gathers)
                  for u in view.own if u.finished)/100,
              len(ours)/60, count(ours, BOWS), count(ours, SCREENS), count(ours, HORSE),
              own['range']/6, own['stable']/6, sum(len(u.queue) for u in view.own)/20,
              len(view.techs)/30, bool(current), bool(old),
              count(current, BOWS), count(current, SCREENS), count(current, SPEARS),
              count(current, HORSE), len(forts)/8, count(current, ('villager',)),
              len(army)/60, -1 if last < 0 else last/120, count(old, SCREENS),
              sum(any(dist(e.pos, home) <= 14 for home in bases) for e in army)/20,
              -1 if nearest < 0 else nearest/30, bool(forts), len(view.resources)/100,
              previous/40 if previous >= 0 else -1,
              (view.tick-last_tick)/view.hz/60 if last_tick is not None else 0, 1]
    require(len(values) == len(FIELDS), 'feature schema drift')
    return [max(-1., min(4., float(x))) for x in values]


def history(frames):
    frames = list(frames)[-HISTORY:]
    require(all(len(row) == len(FIELDS) for row in frames), 'feature width')
    return [0.] * ((HISTORY-len(frames))*len(FIELDS)) + [x for row in frames for x in row]
