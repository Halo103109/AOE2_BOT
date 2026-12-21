"""Sample an independent, open-land sim at DE checkpoint times.

Use the world state after floor(t * hz) ticks. A measurement never triggers a
new decision. The policy and map are explicitly proxies, not a live AI port.
"""
import argparse
import json
from pathlib import Path
import sys

from tools.net_tempo import compare, tempo


def _point(w, ms, initial):
    from sim.rules import RESOURCES

    if w.tick != ms * w.hz // 1000:
        raise ValueError('checkpoint does not match discrete world clock')
    rows = []
    for seat, p in sorted(w.players.items()):
        amounts = dict(zip(RESOURCES, p.totals.get('delivered', [0] * len(RESOURCES))))
        villagers = sum(u.owner == seat and u.kind == 'villager' for u in w.units.values())
        rows.append(dict(slot=seat, age=p.age - 1, civilian_population=villagers,
                         military_population=p.pop - villagers,
                         villagers_created=w.produced[seat, 'villager'] + initial[seat],
                         **{k + '_total': n for k, n in amounts.items()}))
    return dict(world_ms=ms, tick=w.tick, source='sim', players=rows)


def sample(cfg, rules, book, milliseconds, seed=17, *, adapter=None, buildings=False):
    from sim.match import setup
    from sim.economy import audit

    if (not milliseconds or any(type(t) is not int or t < 0 for t in milliseconds)
            or any(a >= b for a, b in zip(milliseconds, milliseconds[1:]))):
        raise ValueError('strictly increasing millisecond clocks required')
    if cfg.terrain != 'open':
        raise ValueError('calibration assumes land matches')
    w, controllers = setup(cfg, seed=seed, rules=rules, book=book)
    if adapter is not None:
        controllers = {k: adapter(v) for k, v in controllers.items()}
    initial = {k: sum(u.owner == k and u.kind == 'villager' for u in w.units.values())
               for k in w.players}
    interval = w.ticks(cfg.interval)
    if interval / w.hz != cfg.interval:
        raise ValueError('policy interval does not align with simulator ticks')
    points = []
    for ms in milliseconds:
        tick = ms * w.hz // 1000
        while w.tick < tick and w.outcome is None:
            remainder = w.tick % interval
            actions = None
            if not remainder:
                views = {k: w.observe(k) for k in sorted(controllers) if not w.players[k].defeated}
                actions = {k: tuple(controllers[k](v)) for k, v in views.items()}
            end = min(w.tick + interval - remainder, tick)
            w.advance(actions, until=end / w.hz)
        if w.tick < tick:
            break
        point = _point(w, ms, initial)
        if buildings:
            for p in point['players']:
                centers = [u for u in w.units.values() if u.owner == p['slot'] and u.kind == book['base']]
                p['buildings'] = dict(town_center=len(centers), finished=sum(not u.builders_needed for u in centers))
        points.append(point)
    audit(w)
    return points


def _strategies(players, active_slot):
    """Preserve DE slot IDs when the nominal boom controller changes side."""
    if type(active_slot) is not int or not 1 <= active_slot <= len(players):
        raise ValueError('active slot out of range')
    slots = {p['slot'] for p in players}
    if slots != set(range(1, len(players) + 1)):
        raise ValueError('need contiguous slots matching the simulator')
    return tuple('boom' if k == active_slot else 'rush' for k in sorted(slots))


def run(real, folder, *, seed=17, targets=None, active_slot=1):
    from sim.match import Match, openings
    from sim.rules import Rules

    folder = Path(folder)
    rules = Rules.load(folder / 'match.rules.json')
    book = openings(folder / 'combined.json')
    if targets is not None:
        for name, counts in targets.items():
            book['plans'][name]['workers'] = list(counts)
    n = len(real[0]['players'])
    cfg = Match(teams=tuple(None for _ in range(n)), cap=200,
                strategies=_strategies(real[0]['players'], active_slot),
                civs=('byzantines',) * n, stock=(200, 200, 100, 200), limit_s=5400)
    series = sample(cfg, rules, book, [r['world_ms'] for r in real], seed)
    diff = compare(real[:len(series)], series) if len(series) >= 2 else None
    return dict(seed=seed, hz=cfg.hz, fingerprint=rules.fingerprint, checkpoints=series,
                missing_after_end=len(real) - len(series), mae=diff['mae'] if diff else None)


DEFAULT_TARGETS = {'boom': (20, 32, 60, 108), 'rush': (20, 30, 50, 92)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path, help='native aggregate JSON with checkpoints')
    parser.add_argument('profile', type=Path, help='local work-v1 directory')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--active-slot', type=int, default=1,
                        help='DE seat assigned the boom controller, all other seats use rush')
    parser.add_argument('--sim-root', type=Path, help='trusted standalone AOE2_sim checkout')
    args = parser.parse_args(argv)
    if args.sim_root:
        base = args.sim_root.resolve(strict=True)
        src = base / 'sim/__init__.py'
        if not src.is_file():
            parser.error('expected a standalone checkout containing sim/')
        sys.path.insert(0, str(base))
        try:
            import sim
            if Path(sim.__file__).resolve() != src:
                raise ValueError('another simulator is already loaded')
        finally:
            sys.path.pop(0)
    doc = json.loads(args.record.read_bytes())
    if doc['source']['replay_used'] is not False:
        parser.error('expected non-replay checkpoints')
    rows = doc['checkpoints'][:5]
    tempo(rows)
    if (doc['setup']['map'] != 'Arabia'
            or any(p['civilization'] != 'Byzantines' for p in doc['setup']['players'])):
        parser.error('this preset measures a Byzantine mirror on Arabia')
    print(json.dumps({k: run(rows, args.profile, seed=args.seed, targets=targets,
                             active_slot=args.active_slot)
                      for k, targets in [('reference', None), ('adjusted', DEFAULT_TARGETS)]},
                     allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
