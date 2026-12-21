"""Counterfactual production budgets for the independent open-land simulator.

Use ordinary simulator intents. The controller receives only the seat's View.
A catalog may contain more expensive units, different construction times or
other civ costs. Only the experiment preset below selects Byzantines.
"""
from math import dist
from pathlib import Path

from tools import net_pace


def _allow(gov, view):
    if not gov.retry_s:
        return
    built = {(u.kind, u.pos) for u in view.own if gov.rules.types[u.kind].footprint}
    deadline = view.tick - gov.retry_s*view.hz
    gov.placements[view.owner] = {k: t for k, t in gov.placements.get(view.owner, {}).items()
                                  if k not in built and deadline < t <= view.tick}


def expanded(gov, *, target, hands):
    from sim.settlement import Decisions
    if (type(target) is not int or not 1 <= target <= 6 or type(hands) is not int
            or not 1 <= hands <= 8):
        raise ValueError('invalid expansion targets')

    class Economy(Decisions):
        def queue(self, name):
            ok = super().queue(name)
            if ok and name == self.book['worker']:
                while self.items[name] < self.plan['workers'][self.age] and super().queue(name):
                    pass
            return ok

        def build(self):
            base = self.book['base']
            def free():
                return [u for u in self.workers if u.id not in self.sent
                        and (u.order.verb != 'gather' or not u.cargo)]
            for f in self.by_type[base]:
                if f.finished:
                    continue
                active = sum(u.order.verb == 'finish' and u.order.target == f.id for u in self.view.own)
                for u in sorted(free(), key=lambda a: (dist(a.pos, f.pos), a.id))[:max(0, hands-active)]:
                    self.send(u, 'finish', f.id)
            if not self.expand(base, free()):
                super().build()

        def expand(self, base, pool):
            count = self.items[base]
            s = self.types[base]
            if (not pool or not 1 <= count < target or len(self.workers) < 18
                    or self.view.limit-self.used < 4 or self.recovery()
                    or self.budget[1] < s.cost[1]+25 or not self.affordable(s)):
                return False
            dx, dy = ((7, -6), (-7, 6), (7, 6), (-7, -6), (11, 1))[count-1]
            home = self.gov.home
            point, occupied = self.site(base, (home[0]+dx*self.gov.facing, home[1]+dy))
            if not point:
                return False
            u = self.builder(pool, point)
            sight = self.types[u.kind].sight
            if dist(point, u.pos) <= sight and (not self.gov.survey_building or not self.survey(point, s.footprint)):
                if self.send(u, 'build', item=base, point=point):
                    self.pay(s)
                    return True
            else:
                occupied.update(self.gov.grid.footprint(point, s.footprint))
                choices = self.gov.grid.around(point, sight, 'land', occupied, self.gov.facing)
                if choices:
                    p = min(choices, key=lambda pos: (dist(pos, point), dist(pos, u.pos)))
                    self.send(u, 'move', point=p)
                    return True
            return False

    def controller(view):
        if view.age < 3:
            return gov(view)
        _allow(gov, view)
        orders = Economy(gov, view).orders()
        if gov.retry_s:
            gov.placements[view.owner].update({(o.item, o.point): view.tick
                                               for o in orders if o.verb == 'build'})
        return orders
    return controller


def run(real, folder, *, active_slot, seed=17, target=4, hands=4, labor=None, interval=3,
        workers=(20, 32, 108, 136)):
    from sim.match import Match, openings
    from sim.rules import Rules
    folder = Path(folder)
    rules = Rules.load(folder/'match.rules.json')
    book = openings(folder/'combined.json')
    if labor is not None:
        book['labor'][2] = list(labor)
    book['plans']['boom']['workers'] = list(workers)
    book['plans']['rush']['workers'] = list(net_pace.DEFAULT_TARGETS['rush'])
    n = len(real[0]['players'])
    cfg = Match(teams=(None,)*n, cap=200, interval=interval,
                strategies=net_pace._strategies(real[0]['players'], active_slot),
                civs=('byzantines',)*n, stock=(200, 200, 100, 200), limit_s=5400)
    def pilot(gov):
        return expanded(gov, target=target, hands=hands) if gov.name == 'boom' else gov

    series = net_pace.sample(cfg, rules, book, [r['world_ms'] for r in real], seed,
                             adapter=pilot, buildings=True)
    diff = net_pace.compare(real[:len(series)], series) if len(series) >= 2 else None
    return dict(seed=seed, hz=cfg.hz, fingerprint=rules.fingerprint, checkpoints=series,
                missing_after_end=len(real)-len(series), mae=diff['mae'] if diff else None)


PILOT = {
    'initial': {},
    'wood': dict(labor=[46, 34, 13, 7]),
    'align': dict(interval=5),
    'stock': dict(workers=[21, 35, 100, 136], interval=5, labor=[46, 34, 13, 7]),
    'earlier': dict(workers=[21, 35, 100, 136]),
    'strong': dict(hands=6, workers=[20, 34, 90, 136]),
}


def result(real, active, profiles):
    """Keep the entire observed timeline, not just the final population."""
    from tools.net_tc_ceiling import measure
    if (type(active) is not int or not 1 <= active <= 8 or not profiles
            or any(p.get('source') == 'sim' for p in real)):
        raise ValueError('expected a real comparison and an active slot')
    def series(points):
        out = []
        for p in points:
            u, = [r for r in p['players'] if r['slot'] == active]
            out.append(dict(world_ms=p['world_ms'], created=u['villagers_created'],
                            civilians=u['civilian_population'], military=u['military_population'],
                            centers=u.get('buildings', {}).get('town_center')))
        return out

    expected = series(real)
    arms = {}
    for name, profile in profiles.items():
        simulated = profile['checkpoints']
        if profile['missing_after_end'] != len(real)-len(simulated) or len(simulated) < 2:
            raise ValueError('incomplete simulation')
        stop = len(simulated)
        check = net_pace.compare(real[:stop], simulated)
        if check['mae'] != profile['mae']:
            raise ValueError('inconsistent clock or errors')
        observed = series(simulated)
        errors = {k: sum(abs(v[k]-r[k]) for v, r in zip(observed, expected[:stop], strict=True))/stop
                  for k in ('created', 'civilians', 'military')}
        arms[name] = dict(seed=profile['seed'], hz=profile['hz'], rules=profile['fingerprint'],
                          missing=len(real)-stop, active=observed, active_mae=errors, both_mae=check['mae'])
    return dict(active_slot=active, active_actual=expected, cycle_s=25, limits=measure(real), arms=arms)


def main(argv=None):
    import argparse
    import json
    import sys
    import subprocess
    from tools import net_lure
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--sim-root', type=Path, required=True)
    parser.add_argument('--active-slot', type=int, required=True)
    parser.add_argument('--pilot', action='store_true', help='include exploratory alternatives')
    args = parser.parse_args(argv)
    root = args.sim_root.resolve(strict=True)
    def git(*flags):
        return subprocess.check_output(['git', '-C', str(root), *flags]).decode('ascii').strip()
    if git('rev-parse', 'HEAD') != net_lure.report.ENGINE or git('status', '--porcelain'):
        raise ValueError('use a clean pinned simulator')
    sys.path.insert(0, str(root))
    try:
        import sim
        if Path(sim.__file__).resolve() != root/'sim/__init__.py':
            raise ValueError('unexpected simulator')
    finally:
        sys.path.pop(0)
    doc = json.loads(args.record.read_bytes())
    if (doc['source']['replay_used'] is not False or doc['setup']['map'] != 'Arabia'
            or any(p['civilization'] != 'Byzantines' for p in doc['setup']['players'])):
        raise ValueError('only measured for Byzantine mirrors on Arabia')
    cp = doc['checkpoints'][:4]
    reference = net_pace.run(cp, args.profile, active_slot=args.active_slot, targets=net_pace.DEFAULT_TARGETS)
    arms = dict(adjusted=reference)
    for name, cfg in PILOT.items():
        if args.pilot or name == 'initial':
            arms[name] = run(cp, args.profile, active_slot=args.active_slot, **cfg)
    print(json.dumps(result(cp, args.active_slot, arms), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
