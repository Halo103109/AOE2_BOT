"""Paired early-economy trials. World state is available to the referee only."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from tools import net_opening, net_ramp
from .policy import Labor

ENGINE = '0ef813dc3d176ec38309b1a8f51e5421ec4db06f'
PROFILE = ('match.rules.json', 'combined.json')
CONTROL_S = 3


def identify(root, profile):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args]).decode().strip()
    if git('rev-parse', 'HEAD') != ENGINE or git('status', '--porcelain'):
        raise ValueError('expected clean pinned AOE2_sim')
    return dict(engine=ENGINE, profile={f: sha256((profile/f).read_bytes()).hexdigest()
                                       for f in PROFILE})


def load(root, profile):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    import sim
    if Path(sim.__file__).resolve() != root/'sim/__init__.py':
        raise ValueError('wrong simulator imported')
    from sim.match import openings
    from sim.rules import Rules
    return (Rules.load(profile/PROFILE[0]), net_ramp.opening(openings(profile/PROFILE[1]), 'shift'))


def game(seed, slot, arm, *, opponent='boom', teams=(1, 2), seconds=1200,
         civ='byzantines', model=None, sample=None, enemy_model=None):
    if not 1 <= slot <= len(teams) or seconds <= 0 or seconds % CONTROL_S:
        raise ValueError('invalid seat or clock')
    strategies = ['rush' if team == teams[slot-1] else opponent for team in teams]
    strategies[slot-1] = 'balanced'
    return dict(seed=seed, slot=slot, teams=list(teams), strategies=strategies, arm=arm,
                seconds=seconds, civ=civ, model=model, sample=sample, enemy_model=enemy_model)


def _metrics(w, k, start, clock):
    p = w.players[k]
    villagers = sum(u.kind == 'villager' and u.owner == k for u in w.units.values())
    trained = w.produced[k, 'villager']
    military = sum(n for (owner, name), n in w.produced.items() if owner == k and
                   w.rules.types[name].group not in ('worker', 'building'))
    delivered = p.totals.get('delivered', (0,)*4)
    return dict(age=p.age, villagers=villagers, trained=trained, lost_villagers=start+trained-villagers,
                military=military, army_alive=p.pop-villagers, delivered=sum(delivered),
                **dict(zip(('food', 'wood', 'gold', 'stone'), delivered, strict=True)),
                idle_tc_s=clock['idle']/w.hz, blocked_s=clock['blocked']/w.hz,
                at_capacity_s=clock['full']/w.hz, idle_need_s=clock['idle_need']/w.hz,
                worker_s=clock['worker_s'], no_army=int(not military), defeated=int(p.defeated),
                feudal=int(p.age >= 2), castle=int(p.age >= 3),
                feudal_capped_s=clock.get('feudal', w.tick)/w.hz,
                castle_capped_s=clock.get('castle', w.tick)/w.hz,
                rejected=clock['rejected'], gather_orders=clock['gather'])


def play(job, rules, book):
    from sim.economy import audit
    from sim.match import Match, setup
    k, seconds, teams = job['slot'], job['seconds'], job['teams']
    cfg = Match(teams=tuple(teams), strategies=tuple(job['strategies']), terrain='open',
                cap=200, limit_s=seconds, interval=CONTROL_S, stock=(200, 200, 100, 200),
                civs=(job['civ'],)*len(teams))
    w, governors = setup(cfg, seed=job['seed'], rules=rules, book=book)
    start_hash = w.checksum()
    brains = {}
    for seat, g in governors.items():
        if seat == k:
            brain = Labor(g, job['arm'], job['model'], job['sample'])
        elif job['enemy_model'] is not None and not w.allied(k, seat):
            brain = Labor(g, 'opponent', job['enemy_model'])
        elif g.name == 'rush':
            brain = g
        else:
            brain = net_ramp.Shift(net_opening.Opening(g, 'pressure'))
        brains[seat] = brain

    view = w.observe(k)
    start = sum(u.kind == 'villager' for u in view.own)
    town, = (u.id for u in view.own if u.kind == 'town_center')
    goals = book['plans']['balanced']['workers']
    points, clock = {}, Counter()
    p = w.players[k]
    rejected = Counter()
    while w.outcome is None:
        views = {s: w.observe(s) for s in sorted(brains) if not w.players[s].defeated}
        actions = {s: tuple(brains[s](v)) for s, v in views.items()}
        if k in views:
            n = sum(u.kind == 'villager' for u in views[k].own)
        else:
            n = 0
        for owner, _, reason in w.issue(actions):
            if owner == k and reason:
                rejected[reason] += 1
                clock['rejected'] += 1
        clock['gather'] += sum(o.verb == 'gather' for o in actions.get(k, ()))
        for _ in range(CONTROL_S*w.hz):
            full = not p.defeated and p.pop + p.reserved >= p.limit
            if town in w.units and not p.defeated and not w.units[town].queue:
                clock['idle'] += 1
                if n < goals[p.age-1]:
                    clock['idle_need'] += 1
                    clock['blocked'] += int(full)
            clock['full'] += int(full)
            clock['worker_s'] += n/w.hz
            w.step()
            if p.age >= 2:
                clock.setdefault('feudal', w.tick)
            if p.age >= 3:
                clock.setdefault('castle', w.tick)
            if w.outcome is not None:
                break
        if w.tick % (300*w.hz) == 0 or w.outcome is not None:
            points[str(w.tick/w.hz)] = _metrics(w, k, start, clock)
    audit(w)
    return dict(seed=job['seed'], slot=k, arm=job['arm'], sample=job['sample'],
                start=start_hash, checksum=w.checksum(), seconds=w.tick/w.hz, outcome=w.outcome,
                rejected=dict(rejected), decisions=brains[k].log, checkpoints=points,
                metrics=_metrics(w, k, start, clock), stock=list(p.stock))
