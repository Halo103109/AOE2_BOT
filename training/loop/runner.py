"""Decision-boundary simulator. No pickle, writable callback import or training side effect."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from math import isfinite
from random import Random

from . import comparison, identity, memory, observation, siege
from .actions import ACTIONS, ACTIONS_ID, LINES, Menu, fixed, extra_names
from .protocol import digest, fingerprint, label, require, sealed, unseal
from .splits import RESERVED_SEEDS, partition
from .trace import Ledger
from .representation import LAGS, SCHEMA_ID
from .sensors import sense

VERSION = identity.VERSION


@dataclass(frozen=True)
class Binding:
    """Only the host application may bind verified code, never the snapshot."""
    sha256: str
    create: object

    def __post_init__(self):
        require(fingerprint(self.sha256) and callable(self.create), 'invalid callback binding')


def _controller(seat, config, bindings, native):
    kind = config['kind']
    require(kind in ('base', 'fixed', 'network', 'external', 'hold'), 'unknown controller')
    model = None
    if kind == 'hold':
        native = None
    def create(key):
        binding = bindings.get((seat, key), bindings.get(key))
        require(binding is not None and binding.sha256 == key, 'missing pinned policy')
        return binding.create()

    if 'bottom' in config:
        require(kind in ('network', 'fixed', 'base'), 'incompatible controller stack')
        native = create(config['bottom'])
    if kind == 'external':
        native = create(config['sha256'])
    elif kind == 'network':
        model = create(config['sha256'])
        require(model.sha256 == config['sha256'], 'wrong network binding')
    require(native is None or callable(native), 'invalid base policy')
    require(config.get('scope', 'order') in ('order', 'period'), 'invalid production authority')
    if config.get('siege') is not None:
        require(kind in ('base', 'fixed', 'network'), 'a siege plan needs a menu controller')
        native = siege.Stack(native, config['siege'])
    return native, model


def _propose(base, view):
    """The bottom's orders and, only with a siege plan, the facts they rest on."""
    if isinstance(base, siege.Stack):
        return base.propose(view)
    return tuple(base(view)) if base is not None else (), None


def _escrow(cfg, note):
    """One live reservation and ram quota for the menu of this beat, whether a decision or a refill."""
    return {} if note is None else dict(hold=note['hold'], gate=note['gate'],
                                        enforce=cfg['siege']['escrow'] == 'hold')


def _choice(config, model, x, view, menu, counter, seed, state):
    kind = config['kind']
    if kind == 'fixed':
        return fixed(view, menu, config.get('priority')), 1., None
    if model is None:
        return 0, 1., None
    outputs = model.infer(x, menu.mask, state=state)
    p = outputs['pi']
    require(len(p) == len(menu.mask) and all(isfinite(v) and v >= 0 and (ok or v == 0)
            for v, ok in zip(p, menu.mask, strict=True)) and abs(sum(p)-1) < 1e-5,
            'invalid policy distribution')
    if config.get('sample', False):
        # One deterministic, independent stream for each seat and decision.
        rng = Random(digest([seed, view.owner, counter, config.get('stream', 0)]))
        action = rng.choices(range(len(p)), p)[0]
        return action, p[action], outputs
    return max(menu.options, key=p.__getitem__), 1., outputs


class Runner:
    """One session, stateful seat adapters, private histories and public decision trace."""
    def __init__(self, config, players, *, seed, family, salt, bindings=None,
                 mode='match', rules=None, book=None, reverse=False, interval=None,
                 period=15, source='sim', engine=''):
        from sim.session import Session
        require(type(seed) is int and seed >= 0 and seed not in RESERVED_SEEDS, 'reserved opening')
        require(source in ('sim', 'synthetic', 'diagnostic'), 'unsupported source')
        require(source != 'sim' or not any(c.get('diagnostic') for c in players.values()),
                'diagnostic policy cannot produce learning data')
        require(type(period) is int and period > 0, 'invalid decision period')
        self.partition = partition(family, salt)
        self.session = Session.create(mode, config, seed=seed, reverse=reverse, interval=interval,
                                      rules=rules, book=book)
        self.session.control(manual=self.session.seats)
        self.rules = self.session._world.rules
        require(set(players) == set(self.session.seats), 'need one controller per seat')
        self.players = deepcopy(players)
        self.agents = {k: _controller(k, self.players[k], bindings or {}, self.session._native.get(k))
                       for k in self.session.seats}
        self.history = {k: [] for k in players}
        self.next_tick = {k: 0 for k in players}
        self.views = {}
        self.series = {k: [] for k in players}
        self.since = {k: 0 for k in players}
        self.previous = {}
        self.decisions = []
        self.ledger = Ledger([self.session.observe(k) for k in players], self.session._world.events)
        self.tape = []
        self.intervened = False
        self.leases = {}
        self.error = None
        self.period = period
        self.seed = seed
        self.salt, self.family = salt, family
        self.source = source
        # The engine gives the order of depots and technologies a meaning, so the recording keeps
        # this very text. The match is named after its values, see identity.
        self.spec = json.dumps(self.session._spec, ensure_ascii=True, allow_nan=False)
        self.engine = engine
        self.match = identity.match(self._header())
        self.branch = self.match

    def _header(self):
        return dict(version=VERSION, action_schema=ACTIONS_ID, observation=observation.SCHEMA,
                    structured=SCHEMA_ID,
                    engine=self.engine, specification=self.spec, family=self.family, salt=self.salt,
                    players={str(k): deepcopy(v) for k, v in self.players.items()}, period=self.period,
                    source=self.source)

    def _feedback(self, k, view):
        """Only local receipts and visible changes since that seat's decision."""
        if k not in self.views:
            return None
        last = self.views[k]
        rows = [r for r in self.ledger.rows[self.since[k]:] if r['seat'] == k]
        own = {u.id for u in view.own}
        past = {u.id for u in last.own}
        seen = {u.id for u in view.visible}
        prior = {u.id for u in last.visible}
        receipts = [a for r in rows for a in r['receipts']]
        return [len(receipts), sum(len(r['overridden']) for r in rows),
                sum(not a['accepted'] for a in receipts), sum(a['accepted'] for a in receipts),
                len(own-past), sum(a['verb'] == 'cancel' for a in receipts), len(seen-prior),
                len(past-own), len(prior-seen), bool(rows and rows[0]['permission'] == 'accepted')]

    def _proposal(self, seat, controllers):
        view = self.session.observe(seat)
        base, model = controllers
        orders, note = _propose(base, view)
        cfg = self.players[seat]
        if view.tick < self.next_tick[seat] or cfg['kind'] in ('external', 'hold'):
            return orders, note, None
        menu = Menu(view, self.rules, orders, tactics=cfg.get('tactics', False),
                    reserve=cfg.get('reserve', (0, 0, 0, 0)), extras=cfg.get('extras'),
                    scope=cfg.get('scope', 'order'), **_escrow(cfg, note))
        # The policy sees the same amount the menu is checked against.
        reserve = tuple(cfg.get('reserve', (0,)*4))
        if note is not None:
            reserve = tuple(a+b for a, b in zip(reserve, note['hold'].cost, strict=True))
        last, action, counter = self.previous.get(seat, (None, -1, 0))
        feature = observation.frame(view, self.rules, action, last)
        x = observation.history(self.history[seat]+[feature])
        state, instant = sense(view, self.rules, self.session.terrain, menu, series=self.series[seat],
                               feature=feature, previous=action, last_view=self.views.get(seat),
                               feedback=self._feedback(seat, view), reserve=reserve,
                               authority=cfg.get('scope', 'order'), period=self.period)
        a, prob, scores = _choice(cfg, model, x, view, menu, counter, self.seed, state)
        return orders, note, (menu, feature, x, a, prob, scores, fixed(view, menu), counter, state, instant)

    def _between(self, k, view, orders, note=None):
        # With a period mandate, filter subsequent NEW line requests. Never
        # cancel paid production. A one-site mandate has spent its quota on
        # the initial order. A full mandate can reuse newly free sites. Each
        # beat rebuilds the menu from the current view, so payment, reserve,
        # population and prerequisites are never carried over from the decision.
        ident, i, destination = self.leases.get(k, (None, 0, None))
        waiting, menu, index = False, None, None
        prod = (ACTIONS+extra_names(self.players[k].get('extras')))[i][0]
        if self.players[k].get('scope') == 'period' and prod != 'base' and ':' not in prod:
            safe = tuple(o for o in orders if not (o.verb == 'train' and o.item in LINES))
            if prod.endswith('_full'):
                menu = Menu(view, self.rules, safe, reserve=self.players[k].get('reserve', (0,)*4),
                            extras=self.players[k].get('extras'), scope='period',
                            **_escrow(self.players[k], note))
                index = menu.resolve((prod, 'base'))
                plan = menu.options[index].orders if index is not None else safe
                waiting = index is not None and menu.options[index].waiting
            else:
                plan = safe
            reason = 'period'
        else:
            ident, plan, reason = None, orders, 'delegate'
        trace = dict(suggested=None, action=i if ident else None, mask=[], blocked={},
                     permission=reason, waiting=waiting,
                     overridden=[asdict(o) for o in orders if o not in plan],
                     override_causes=['period-budget' for o in orders if o not in plan],
                     rally=destination if ident else None, issued=[asdict(o) for o in plan])
        if note is not None:
            trace['siege'] = siege.trace(self.players[k]['siege'], note, action=index,
                                         breaches=menu.breaches if menu is not None else (),
                                         hurried=menu.hurried if menu is not None else ())
        return plan, (ident, view, trace)

    def preview(self, seat):
        require(not self.error and seat in self.session.active, 'inactive or failed session')
        *_, decision = self._proposal(seat, deepcopy(self.agents[seat]))
        require(decision is not None, 'not a controllable decision boundary')
        menu, _, x, a, prob, scores, expert, _, state, _ = decision
        return dict(tick=self.session.tick, seat=seat, x=x, state=state, mask=list(menu.mask), suggested=a,
                    probability=prob, outputs=scores, expert=expert,
                    orders={i: [asdict(o) for o in opt.orders] for i, opt in menu.options.items()})

    def step(self, forced=None, *, ticks=None):
        """One simultaneous step. A forced intervention lasts one decision only.

        The production mandate expires at the next boundary. A rejected
        request is never inserted into a future queue by the wrapper.
        """
        require(not self.error, 'invalidated session')
        forced = {} if forced is None else dict(forced)
        require(set(forced) <= set(self.session.active), 'inactive intervention')
        s = self.session
        start, event_index = s.tick, len(s._world.events)
        batch, traces, pending = {}, {}, []
        controllers = deepcopy(self.agents)
        if forced:
            branch = digest([self.branch, start, sorted(forced.items())])
        else:
            branch = self.branch
        for seat in s.active:
            base, note, proposal = self._proposal(seat, controllers[seat])
            if proposal is None:
                require(seat not in forced, 'intervention outside decision boundary')
                batch[seat], traces[seat] = self._between(seat, s.observe(seat), base, note)
                continue
            menu, feature, x, a, p, scores, teacher, counter, state, instant = proposal
            choice = forced.get(seat, a)
            selected, reason = menu.select(choice, forced=seat in forced)
            batch[seat] = selected.orders
            ident = digest([branch, seat, start, counter])
            trace = menu.trace(a, selected, reason)
            if note is not None:
                trace['siege'] = siege.trace(self.players[seat]['siege'], note,
                                             breaches=menu.breaches, hurried=menu.hurried,
                                             action=selected.index)
            traces[seat] = (ident, s.observe(seat), trace)
            pending.append((instant, dict(
                id=ident, tick=start, hz=s.hz, counter=counter, seat=seat, x=x, state=state, expert=teacher,
                behavior=self.players[seat].get('sha256', self.players[seat]['kind']),
                outputs=scores, probability=p if seat not in forced else None,
                forced=seat in forced, match=branch, family=self.family, seed=self.seed,
                source='sim-branch' if self.source == 'sim' and (self.intervened or forced) else self.source,
                split=self.partition, **trace)))
        result = s.step(batch, ticks=ticks)
        # If any later audit fails this session is unusable. Never let a
        # partially attributed game be resumed or exported as evidence.
        self.error = 'incomplete receipts'
        self.agents = controllers
        self.branch = branch
        self.intervened |= bool(forced)
        for instant, record in pending:
            k = record['seat']
            self.leases[k] = (record['id'], record['action'], record['rally'])
            self.next_tick[k] = start+self.period*s.hz
            self.history[k] = (self.history[k]+[instant[1]])[-observation.HISTORY:]
            self.series[k] = [r for r in self.series[k] if r[0] >= start-(max(LAGS)+self.period)*s.hz]
            self.series[k].append(instant)
            self.views[k] = traces[k][1]
            self.since[k] = len(self.ledger.rows)
            self.previous[k] = (start, record['action'], record['counter']+1)
            self.decisions.append(record)
        mark = len(self.ledger.rows)
        for k, (ident, v, trace) in traces.items():
            self.ledger.submit(k, ident, v, trace, s.receipts(k))
        self.ledger.observe(self.ledger.rows[mark:], s._world.events[event_index:],
                            [s.observe(k) for k in s.seats])
        self.tape.append(dict(ticks=s._log[-1]['ticks'], forced={str(k): v for k, v in forced.items()},
                              frame=digest(s._log[-1]), decisions=digest([r for _, r in pending])))
        self.error = None
        return result

    def fork(self):
        return deepcopy(self)

    def label(self, seat):
        require(seat in self.session.seats, 'unknown seat')
        return label(self.session.turn.status, self.session.turn.winners, seat, self.ending)

    @property
    def ending(self):
        """The engine's own cause, None while the game runs."""
        return comparison.ending(self.session) if self.session.done else None

    def snapshot(self):
        require(not self.error, 'incomplete session')
        return sealed(dict(**self._header(), tape=deepcopy(self.tape), session=self.session.checksum,
                           memory=memory.fingerprint(self),
                           execution=digest([self.ledger.rows, self.ledger.jobs]), branch=self.branch))

    @classmethod
    def restore(cls, snapshot, bindings=None, *, expected=None, engine=None):
        """Rebuild all controllers by deterministic replay, comparing every frame."""
        body = unseal(snapshot, expected)
        require(body['version'] == VERSION and body['action_schema'] == ACTIONS_ID
                and body['observation'] == observation.SCHEMA and body['structured'] == SCHEMA_ID,
                'schema mismatch')
        require(engine is None or engine == body['engine'], 'different simulator')
        args = json.loads(body['specification'])
        players = {int(k): v for k, v in body['players'].items()}
        run = cls(players=players, bindings=bindings, **args, family=body['family'],
                  period=body['period'], salt=body['salt'], engine=body['engine'], source=body['source'])
        for frame in body['tape']:
            run.step({int(k): v for k, v in frame['forced'].items()}, ticks=frame['ticks'])
            require(run.tape[-1] == frame, 'controller or simulator replay diverged')
        require(run.snapshot()['sha256'] == snapshot['sha256'], 'incomplete restoration')
        return run
