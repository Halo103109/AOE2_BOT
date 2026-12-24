"""Choose real step boundaries and add changes over the past. Nothing is interpolated.

A Tap watches one replay. A state exists only where the recording has a step, so every stored
frame is such a state with its own tick. The final state of a finished game is never a frame.
"""
from __future__ import annotations

from training.loop.protocol import require

from .measure import Meter
from .schema import MINUTE_S, NAMES, RELATIVE, TREND, TREND_RELATIVE, WINDOW_SLACK_S, WINDOWS_S

BATTLE_GAP_S = 30      # combat deaths closer than this belong to one battle
BATTLE_PRICE = 500     # list price of the units both players lost in it

_AT = {name: i for i, name in enumerate(NAMES)}
_RELATIVE = [_AT[n] for n in RELATIVE]
_TREND = [_AT[n] for n in TREND]
_TREND_RELATIVE = [_AT[n] for n in TREND_RELATIVE]


def _less(a, b):
    return None if a is None or b is None else a-b


def past(history, tick, hz, window):
    """The latest recorded state at least one window old, or None when there is no such history."""
    old = next((row for row in reversed(history) if row[0] <= tick-window*hz), None)
    return old if old and tick-old[0] <= (window+WINDOW_SLACK_S)*hz else None


def features(own, other, history, side, rival, tick, hz):
    """Values and mask in FEATURE_NAMES order. history holds (tick, {side: base values})."""
    out = [*own, *(_less(own[i], other[i]) for i in _RELATIVE)]
    for window in WINDOWS_S:
        old = past(history, tick, hz, window)
        if old is None:
            out += [None]*(len(_TREND)+len(_TREND_RELATIVE))
            continue
        seconds, then, rival_then = (tick-old[0])/hz, old[1][side], old[1][rival]
        changes = [_less(own[i], then[i]) for i in _TREND]
        changes += [_less(_less(own[i], other[i]), _less(then[i], rival_then[i])) for i in _TREND_RELATIVE]
        out += [None if v is None else v/seconds for v in changes]
    return [0. if v is None else round(v, 6) for v in out], [int(v is not None) for v in out]


class Tap:
    """Attach with start(run), then call step(run, forced) after every executed step."""
    def __init__(self):
        self.picked, self.events, self.missed = {}, [], []
        self.history, self.battle = [], None
        self.now = None

    def start(self, run):
        world = run.session._world
        self.hz = world.hz
        self.meter = Meter(world)
        self.next_minute = MINUTE_S*self.hz
        self._advance(world, done=False)
        self._pick(self.now, 'opening')

    def _advance(self, world, *, done):
        facts = self.meter.news(world)
        before, tick = self.now, world.tick
        read = self.meter.read(world)
        base = {k: values for k, (values, _) in read.items()}
        rows, keys = [], sorted(read)
        for k, rival in zip(keys, keys[::-1]):
            values, mask = features(base[k], base[rival], self.history, k, rival, tick, self.hz)
            grid = read[k][1]
            seen = [self.meter.terrain.mask]*len(grid)
            rows.append(dict(side=k, values=values, mask=mask, grid=grid, grid_mask=seen))
        # A finished game has a result, so its last state is no longer a prediction input.
        self.now = dict(tick=tick, players=rows, usable=not done)
        self.history.append((tick, base))
        oldest = tick-(max(WINDOWS_S)+WINDOW_SLACK_S)*self.hz
        self.history = [row for row in self.history if row[0] >= oldest]
        return before, facts

    def _pick(self, point, reason):
        """Returns the tick of a stored frame, or None if that state may not be used."""
        if point is None or not point['usable']:
            return None
        item = self.picked.setdefault(point['tick'], (point, set()))
        item[1].add(reason)
        return point['tick']

    def _record(self, event, first, last, before, after, **details):
        self.events.append(dict(
            event=event, first_tick=first, last_tick=last,
            before_tick=self._pick(before, 'event_before:'+event),
            after_tick=self._pick(after, 'event_after:'+event),
            window=[before['tick'], after['tick']], **details))

    def _close(self):
        b, self.battle = self.battle, None
        if b and sum(b['price'].values()) >= BATTLE_PRICE:
            self._record('battle', b['first'], b['last'], b['before'], b['after'],
                         lost_price={str(k): v for k, v in sorted(b['price'].items())}, deaths=b['deaths'])

    def _fight(self, fact, before):
        b = self.battle
        if b and fact['tick']-b['last'] > BATTLE_GAP_S*self.hz:
            self._close()
            b = None
        if b is None:
            b = self.battle = dict(first=fact['tick'], before=before, price={}, deaths=0)
        b.update(last=fact['tick'], after=self.now, deaths=b['deaths']+1)
        b['price'][fact['side']] = b['price'].get(fact['side'], 0)+fact['price']

    def step(self, run, forced):
        world = run.session._world
        if forced:
            self._intervened()
        before, facts = self._advance(world, done=run.session.done)
        for fact in facts:
            if fact['event'] == 'combat_death':
                self._fight(fact, before)
            else:
                self._record(fact['event'], fact['tick'], fact['tick'], before, self.now,
                             side=fact['side'], kind=fact['kind'], reason=fact['reason'])
        if self.battle and world.tick-self.battle['last'] > BATTLE_GAP_S*self.hz:
            self._close()
        minute = MINUTE_S*self.hz
        if world.tick >= self.next_minute:
            passed = world.tick//minute
            if self._pick(self.now, 'minute') is not None:
                passed -= 1
            # A long step can jump over whole minutes. They stay missing instead of being filled in.
            self.missed += range(self.next_minute//minute, passed+1)
            self.next_minute = (world.tick//minute+1)*minute

    def _intervened(self):
        """States up to a forced decision belong to the parent game, not to this continuation."""
        self.picked, self.events, self.missed, self.battle = {}, [], [], None
        self.now = dict(self.now, usable=False)

    def finish(self):
        """Selected states in time order, audit events and minutes without a frame."""
        self._close()
        frames = [dict(tick=t, sample_reason='+'.join(sorted(reasons)), players=point['players'])
                  for t, (point, reasons) in sorted(self.picked.items())]
        require(all(a['tick'] < b['tick'] for a, b in zip(frames, frames[1:])), 'unordered frames')
        return frames, self.events, self.missed
