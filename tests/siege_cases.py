"""The reported opening: a reserved ram the learner could spend. Public reference rules only.

Building a Runner and calling preview() stays at tick 0. Only test_loop_siege_sim steps it.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

from training.loop import siege
from training.loop.actions import ACTIONS
from training.loop.pool import Pool, entry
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
