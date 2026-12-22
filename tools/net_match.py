"""Simulated matches with frozen public views, one experimental player per game."""
from copy import deepcopy

from tools import net_match_policy as policy, net_pace


def strategies(book):
    """Same plan for every arm. One ranged-pressure and one raiding opponent."""
    book = deepcopy(book)
    plans = book['plans']
    plans['balanced'].update(army=[[], ['archer'], ['crossbowman', 'skirmisher', 'ram'],
                                   ['crossbowman', 'ram', 'pikeman']],
                             workers=[20, 40, 72, 100], force=[0, 24, 42, 75], wave=5)
    plans['boom'].update(army=[[], ['skirmisher', 'archer', 'skirmisher'],
                               ['skirmisher', 'knight', 'ram'], ['knight', 'ram', 'pikeman']],
                        workers=[18, 38, 72, 100], force=[0, 22, 40, 72], wave=4)
    plans['rush'].update(workers=[16, 26, 46, 96], force=[2, 14, 32, 63])
    return book


def play(game, rules, book, model, *, limit, passive=False):
    from sim.match import Match, setup
    from sim.run import run
    slot = game['slot']
    arm = game['players'][slot-1]
    names = {'sim-skirm': 'boom', 'sim-raid': 'rush', **dict.fromkeys(policy.ARMS, 'balanced')}
    cfg = Match(teams=tuple(game['teams']), terrain=game['map'], cap=200, limit_s=limit,
                strategies=tuple(names[n] for n in game['players']), interval=3,
                stock=(200, 200, 100, 200), civs=('byzantines',)*len(game['teams']))
    w, controllers = setup(cfg, seed=game['seed'], rules=rules, book=strategies(book), trace=True)
    orders = []
    if not passive:
        controllers[slot] = policy.attach(controllers[slot], arm, model, orders)
    initial = {k: sum(u.owner == k and u.kind == 'villager' for u in w.units.values())
               for k in w.players}
    points = []

    def sample(world):
        # A referee-only series. Reading the state cannot introduce an extra decision.
        if world.tick % (60 * world.hz) == 0 or world.outcome is not None:
            points.append(net_pace._point(world, world.tick * 1000 // world.hz, initial))

    report = run(w, controllers, interval=cfg.interval, sample=sample)
    receipts = policy.reconcile(orders, w.events)
    return dict(game=game, source='simulation', hz=cfg.hz, report=report,
                checksum=w.checksum(), checkpoints=points, orders=orders, **receipts)
