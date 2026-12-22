"""One bounded Feudal option for the independent settlement governor.

Only its View and remaining per-decision budget reach this policy.  In particular
a teammate's sightings, referee events and expected payoff are never arguments.
The native engine's target selection, escrow and PER row order are not simulated.
"""
from collections import Counter

from tools import net_colony, net_decode, net_range

LINES = (('knight', 'cavalier', 'paladin'),
         ('spearman', 'pikeman', 'halberdier'),
         ('archer', 'crossbowman', 'arbalester'),
         ('skirmisher', 'elite_skirmisher'))
TECHS = ('pikes', 'crossbows', 'elite_skirm')
ARMS = ('sim-archer', 'sim-066', 'sim-rule')
MEMORY_S = 30


def _counts(units):
    counts = Counter(u.kind for u in units)
    return [min(15, sum(counts[name] for name in line)) for line in LINES]


def observe(view):
    """Approximate one known target. Never sum across enemies or count stale IDs."""
    ids = set(view.active_players) - set(view.allies) - {view.owner}
    known = {u.id: u for u in view.memory if 0 <= view.tick - u.tick <= MEMORY_S * view.hz}
    known.update((u.id, u) for u in view.visible)
    enemies = {i: _counts(u for u in known.values() if u.owner == i) for i in ids}
    target = max(ids, key=lambda i: (*reversed(enemies[i][2:]), -i), default=None)
    own = _counts(view.own)
    tech = [8 * int(t in view.techs) for t in TECHS] + [8 * int(view.age == 3)]
    return target, own + enemies.get(target, [0] * 4) + tech


def decide(arm, x, scores, budget, ready, cooling):
    """An empty blockers list means a genuine same-range choice was available."""
    if arm not in ARMS:
        raise ValueError('unknown proxy arm')
    reasons = dict(unavailable=not ready, food=budget[0] < 75, wood=budget[1] < 35,
                   pressure=x[7] < 2, mass=x[2] < 4, composition=2*x[3] >= x[2],
                   cooldown=cooling)
    blocked = [key for key, value in reasons.items() if value]
    switch = not blocked and (arm == 'sim-rule' or arm == 'sim-066' and scores[3] > scores[2])
    return ('skirmisher' if switch else 'archer'), blocked


def _legal(decisions, name):
    from sim.settlement import production_sites
    spec = decisions.types[name]
    return (production_sites(spec, decisions.aliases) == ('range',)
            and decisions.affordable(spec) and decisions.used + spec.pop <= decisions.view.limit
            and any(u.finished and not u.queue and u.id not in decisions.sent
                    for u in decisions.by_type['range']))


def attach(governor, arm, model, log):
    """Return a controller for a single seat. Log is write-only during play."""
    from sim.settlement import Decisions
    resume = 0

    class Range(Decisions):
        def queue(self, name):
            nonlocal resume
            v = self.view
            if v.age != 2 or name != 'archer' or not _legal(self, 'archer'):
                return super().queue(name)
            target, x = observe(v)
            scores = net_decode.score(model, x)
            item, blocked = decide(arm, x, scores, self.budget, _legal(self, 'skirmisher'),
                                   v.tick < resume)
            before = set(self.sent)
            funds = list(self.budget)
            if not super().queue(item):
                raise RuntimeError('legal order missing')
            actor, = set(self.sent) - before
            log.append(dict(tick=v.tick, actor=actor, target=target, inputs=x, scores=scores,
                            budget=funds, item=item, blocked=blocked))
            if item != name:
                resume = v.tick + net_range.COOLDOWN * v.hz
            return True

    def controller(view):
        net_colony._allow(governor, view)
        orders = Range(governor, view).orders()
        if governor.retry_s:
            governor.placements[view.owner].update({(o.item, o.point): view.tick
                                                   for o in orders if o.verb == 'build'})
        return orders
    return controller


def reconcile(log, events):
    """Require actual queue receipts. Separately link training at the same actor."""
    pending = {}
    receipts = set()
    intents = {(r['tick'], r['actor']): r for r in log}
    if len(intents) != len(log):
        raise ValueError('duplicate intent')
    for e in events:
        actor = e['actor']
        if e['event'] == 'queued':
            pending.pop(actor, None)
            key = e['tick'], actor
            if key in intents:
                row = intents[key]
                if key in receipts or row['item'] != e['item']:
                    raise ValueError('unexpected receipt')
                receipts.add(key)
                pending[actor] = row
        elif e['event'] in ('trained', 'cancelled', 'interrupted') and actor in pending:
            row = pending.pop(actor)
            if e['event'] == 'trained':
                row['trained'] = dict(tick=e['tick'], kind=e['kind_name'])
    if len(receipts) != len(log):
        raise ValueError('missing queue receipt')
    changed = [r for r in log if r['item'] == 'skirmisher']
    return dict(opportunities=sum(not r['blocked'] for r in log), changes=len(changed),
                completed_changes=sum('trained' in r for r in changed))
