"""Public-view proxy openings for fork studies. All orders pay normal costs."""
from math import dist

from tools import net_colony, net_decode, net_match, net_match_policy as policy

# First age-up worker target, Feudal ranges, wave size, labor after advancing.
OPTIONS = {'contest': (18, 3, 5, (30, 39, 31, 0)),
           'pressure': (17, 2, 8, (30, 44, 26, 0)),
           'reserve': (19, 2, 6, (37, 41, 22, 0))}


def opening(book, name):
    config = net_match.strategies(book)
    if name == 'league':
        return config
    start, _, wave, shares = OPTIONS[name]
    for role in ('balanced', 'boom'):
        plan = config['plans'][role]
        plan['workers'][0] = start
        plan['wave'] = wave if role == 'balanced' else wave-1
    config['tactics']['camp_distance'] = 8
    config['labor'][:2] = [[72, 28, 0, 0], list(shares)]
    config['economy']['site_fallback'] = dict(extra=6, min_age=1,
                                                types=['barracks', 'range', 'house'])
    return config


def _priority(d, ranges):
    if (d.view.age > 2 or d.items['range'] >= ranges or d.used+2 >= d.view.limit
            or not d.items['lumber_camp'] or not d.items['mill']
            or any(not u.finished for name in ('range', 'barracks') for u in d.by_type[name])):
        return False
    item = 'barracks' if not d.items['barracks'] else 'range'
    spec = d.types[item]
    if not d.affordable(spec) or d.recovery():
        return False
    workers = [u for u in d.workers if u.id not in d.sent
               and not (u.order.verb == 'gather' and u.cargo)]
    if not workers:
        return False
    p, occupied = d.site(item, d.gov.home)
    if p is None and d.site_extra(item):
        p, occupied = d.site(item, d.gov.home, d.site_extra(item))
    if p is None:
        return False
    u = d.builder(workers, p)
    sight = d.types[u.kind].sight
    unseen = d.survey(p, spec.footprint) if d.gov.survey_building else ()
    if dist(u.pos, p) <= sight and not unseen:
        if d.send(u, 'build', point=p, item=item):
            d.pay(spec)
            return True
        return False
    occupied.update(d.gov.grid.footprint(p, spec.footprint))
    spots = d.gov.grid.around(p, sight, 'land', occupied, d.gov.facing)
    approach = [q for q in spots if all(dist(q, t) <= sight for t in unseen)]
    return bool(approach) and d.send(u, 'move', point=min(approach, key=lambda q: dist(q, u.pos)))


class Opening:
    """Stateful, deepcopy-safe. Never capture a live world or the opponent's intents."""
    def __init__(self, governor, name, model=None, log=None):
        self.gov = governor
        self.ranges = OPTIONS[name][1]
        self.model = model
        self.log = log

    def __call__(self, view):
        from sim.settlement import Decisions
        observer = self

        class Ranges(Decisions):
            def build(self):
                if not _priority(self, observer.ranges):
                    super().build()

            def queue(self, name):
                if name == 'villager' and self.view.age <= 2:
                    tc = self.by_type[self.book['base']]
                    unit = self.types[name]
                    if (len(tc) == 1 and list(tc[0].queue) == [name]
                            and self.affordable(unit) and self.used+unit.pop <= self.view.limit
                            and self.send(tc[0], 'train', item=name)):
                        self.pay(unit)
                        self.used += unit.pop
                        self.items[name] += 1
                        return True
                if (observer.log is None or name != 'archer' or self.view.age != 2
                        or not policy._legal(self, name)):
                    return super().queue(name)
                target, x = policy.observe(self.view)
                scores = net_decode.score(observer.model, x)
                funds = list(self.budget)
                item, blocked = policy.decide(policy.ARMS[0], x, scores, funds,
                                              policy._legal(self, 'skirmisher'), False)
                before = set(self.sent)
                if not super().queue(item):
                    raise ValueError('missing legal request')
                actor, = set(self.sent)-before
                observer.log.append(dict(tick=self.view.tick, actor=actor, target=target, inputs=x,
                                         scores=scores, budget=funds, item=item, blocked=blocked))
                return True

        net_colony._allow(self.gov, view)
        orders = Ranges(self.gov, view).orders()
        if self.gov.retry_s:
            self.gov.placements[view.owner].update({(o.item, o.point): view.tick
                                                    for o in orders if o.verb == 'build'})
        return orders
