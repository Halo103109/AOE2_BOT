"""The reported opening: a reserved ram the learner could spend. Public reference rules only.

Building a Runner or a Yard and calling preview() stays at tick 0. Only test_loop_siege_sim steps them.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

from training.loop import siege
from training.loop.actions import ACTIONS
from training.loop.pool import Pool, entry
from training.loop.protocol import digest, sealed
from training.loop.runner import Runner, _escrow

SEED = 2216100
STOCK = (120, 120, 75, 0)
RAM, ARCHER = (0, 160, 75, 0), (0, 25, 45, 0)
FULL = ACTIONS.index(('archer_full', 'base'))
SCOUTS = ACTIONS.index(('scout_full', 'base'))
GAME = dict(teams=[1, 2], ages=[3, 3], stock=list(STOCK), spacing=26, limit_s=120, hz=2, interval=3, cap=5)
# None is the behaviour before the option existed.
MODES = dict(old=None, audit=siege.plan('audit'), hold=siege.plan('hold'), push=siege.plan('hold', 2),
             strict=siege.plan('hold', 4), free=siege.plan('audit', 4), threat=siege.plan('hold', 4, 'threat'))
# One ram stands, there is no food for a soldier, and the bottom asks for the next ram at tick 0.
# It builds a mill for 100 wood first.
SECOND = dict(ages=[4, 4], stock=[0, 260, 75, 0], cap=12)
EXTRA = len(ACTIONS)  # the first authorized extra action, train:ram below
HOUSES = [['house', -4, 5], ['house', -7, 5]]
CREW = [*HOUSES, ['ram', 4.5, -3.5]]
KNIGHTS = [['knight', 4.5-i, -5.5] for i in range(4)]


def course_tool():
    """Load by path. The engine must come first on the path and has its own package named tools."""
    name = 'loop_siege_course'
    if name not in sys.modules:
        spec = spec_from_file_location(name, Path(__file__).resolve().parents[1]/'tools'/f'{name}.py')
        sys.modules[name] = module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def running_course(tool):
    """The base and hold course of the simulator in this process: v3 before engines were named, v4 after."""
    from training.loop import engines
    name = 'v3' if engines.kernel() == engines.ORIGINAL['kernel'] else 'v4'
    return tool.load(Path(tool.COURSE).parent/f'siege-course-{name}.json')


def written_course(tool, name='siege-course-v3'):
    """A frozen course around written games: rules and book are placeholders, so no engine is needed."""
    course = tool.load(Path(tool.COURSE).parent/f'{name}.json')
    return dict(course, rules=digest('rules'), book=digest('book'))


def written_build(course):
    """The sources behind a written game of a course that names its engine."""
    return dict(sim=course['engine']['build'], loop=digest('loop'), siege=digest('siege'))


def written_game(tool, course, job, result, *, pool='p', engine='e', end=None):
    """An archived game that agrees with itself. Nothing was played."""
    import json
    actors, seat, build = tool.entries(course), job['seat'], {}
    if 'engine' in course:
        build = dict(build=written_build(course))
        engine = digest(build['build']) if engine == 'e' else engine
    names = ['arm-'+a if i == seat else a for i, a in enumerate(job['actors'], 1)]
    spec = dict(mode='match', config=dict(job['case']['game'], strategies=[actors[n]['strategy'] for n in names]),
                seed=job['seed'], reverse=job['reverse'], rules='rules', book='book')
    header = dict(engine=engine, specification=json.dumps(spec), family=job['family'], salt=job['salt'],
                  players={str(i): actors[n]['controller'] for i, n in enumerate(names, 1)}, period=course['period'])
    execution, jobs, match = [dict(tick=0, seat=seat, jobs=[])], [], digest(header)
    end = digest(['end', job]) if end is None else end
    snapshot = sealed(dict(header, tape=[], session=end, memory='m', execution=digest([execution, jobs]), branch=match))
    return dict(job=job, pool=pool, engine=engine, match=match, hash=end, result=result, snapshot=snapshot,
                execution=execution, jobs=jobs, **build)


def book(*, reserve=True, stable=False, workshop=True, units=()):
    """Town center, workshop, range and barracks, two villagers, 400 wood and no gold node."""
    from sim.match import openings
    out = openings()
    out['economy'].update(siege_reserve=reserve, siege_site_extra=6)
    out['site_variation'] = 0
    out['sites'] = [['wood', 3.5, 2.5, 400]]
    out['labor'][2] = [0, 100, 0, 0]  # no farm to pay for first
    out['plans']['rush']['workers'][2] = 2
    out['plans']['rush']['army'][2] = ['spearman', 'ram']  # both producers stand already
    out['start'] = [['villager', -.5, 2.5], ['villager', .5, 2.5], ['barracks', 9.5, .5], ['range', 8.5, -4.5]]
    if workshop:
        out['start'].append(['workshop', 3.5, 8.5])
    if stable:
        out['start'].append(['stable', -4.5, 8.5])
    out['start'].extend(units)
    return out


def pool(extras=None):
    def rule(mode):
        return entry('siege-'+mode, 'visible-rule', 'rush', scope='period',
                     **({} if extras is None else dict(extras=extras)),
                     **({} if MODES[mode] is None else dict(siege=MODES[mode])))
    return Pool({'pressure': entry('governor-rush', 'sim-proxy', 'rush'), **{m: rule(m) for m in MODES}})


def start(mode='old', *, seat=1, reverse=False, game=None, source='synthetic', extras=None, **options):
    """The ordinary production path: Pool.bind, then Runner."""
    actors, preset = pool(extras), book(**options)
    names = {seat: mode, 3-seat: 'pressure'}
    config, players, bindings = actors.bind(names, dict(GAME, **(game or {})), seed=SEED, reverse=reverse, book=preset)
    run = Runner(config, players, seed=SEED, family='siege-reservation', salt='test', reverse=reverse,
                 bindings=bindings, book=preset, source=source, engine=actors.engine)
    return run, bindings


def second(mode, *, knights=0, extras=('ram',), **options):
    """The reported second ram, with a learner that may order one as an extra action."""
    game = dict(SECOND, **options.pop('game', {}))
    return start(mode, game=game, extras=dict(train=list(extras)) if extras else None,
                 units=CREW+KNIGHTS[:knights], **options)


def proposal(run, seat=1, view=None):
    """The menu and facts of this tick, without advancing the seat or the game."""
    from copy import deepcopy
    from training.loop.actions import Menu
    base, _ = deepcopy(run.agents[seat])
    view = run.session.observe(seat) if view is None else view
    orders, note = base.propose(view) if isinstance(base, siege.Stack) else (tuple(base(view)), None)
    cfg = run.players[seat]
    return Menu(view, run.rules, orders, scope='period', extras=cfg.get('extras'), **_escrow(cfg, note)), note, orders


class Yard:
    """Three real workshops of one seat, and enemy knights standing idle beside the first.

    Yard(...) stays at tick 0. beat() then plays 3 game seconds: Stack.propose, Menu, World.issue.
    The seat's own soldiers are fewer than its plan wants and fewer than the enemies in sight.
    """
    ENEMIES = 12

    def __init__(self, seat=1, reverse=False, mode='threat'):
        from copy import deepcopy
        run, _ = second(mode, knights=2, seat=seat, reverse=reverse, game=dict(stock=[0, 2000, 1500, 0], cap=30))
        self.seat, self.foe, self.rules, self.config = seat, 3-seat, run.rules, run.players[seat]
        self.base, self.world = run.agents[seat][0], deepcopy(run.session._world)
        units = [u for u in self.world.units.values() if u.owner == seat]
        self.old = next(u for u in units if u.kind == 'workshop')
        self.home = next(u.pos for u in units if u.kind == 'town_center')
        self.enemies = self._place(self.foe, 'knight', self.ENEMIES)
        self.idle = self._place(seat, 'workshop', 2)
        self.beats = []

    def _place(self, owner, kind, count):
        """The free tiles nearest to the old workshop, on its far side from home."""
        from math import dist
        x, y = self.old.pos
        def far(p):
            return dist(p, self.home) >= dist(self.old.pos, self.home)
        spots = sorted(((x+i, y+j) for i in range(-9, 10) for j in range(-9, 10) if far((x+i, y+j))),
                       key=lambda p: (dist(p, self.old.pos), p))
        out, used = [], [u.pos for u in self.world.units.values()]
        gap = 4 if self.rules.types[kind].footprint else 1
        for p in spots:
            if len(out) == count:
                break
            if min(dist(p, q) for q in used) < gap:
                continue
            try:
                out.append(self.world.spawn(owner, kind, p))
            except ValueError:
                continue
            used.append(p)
        assert len(out) == count, f'no room for {count} {kind}'
        return out

    def proposal(self):
        """The real chain of one beat. It advances the seat's controller, not the World."""
        from training.loop.actions import Menu
        view = self.world.observe(self.seat)
        orders, note = self.base.propose(view)
        menu = Menu(view, self.rules, orders, scope='period', extras=self.config.get('extras'),
                    **_escrow(self.config, note))
        return menu, note

    def raze(self):
        """Orders for the enemy: tear down the old workshop, which is nearly gone."""
        from sim.model import Order
        self.old.hp = 1
        handle = self.world.contact_id(self.foe, self.old.id)
        return tuple(Order(k, 'attack', handle) for k in self.enemies if k in self.world.units)

    def beat(self, action=0, *, extra=(), enemy=()):
        """Play one beat and note its gate beside what the World really charged for rams."""
        menu, note = self.proposal()
        tick, mark = self.world.tick, len(self.world.events)
        orders = menu.options[action].orders+tuple(extra)
        receipts = self.world.advance({self.seat: orders, self.foe: tuple(enemy)}, until=self.world.time+3)
        events = self.world.events[mark:]
        paid = [e['actor'] for e in events if e['event'] == 'queued' and e['item'] == 'ram'
                and e['actor'] >> 32 == self.seat]
        row = dict(tick=tick, gate=note['gate'], deferred=len(note['deferred']), paid=paid, events=events,
                   refused=[r for r in receipts if r[1] in (self.old.id, *self.idle) and r[2]], offered=EXTRA in menu.options)
        self.beats.append(row)
        return row
