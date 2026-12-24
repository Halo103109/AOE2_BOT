"""A simulator that opens the real game and then only lets the clock run.

Nothing moves, every order is refused and the game ends by a decree of the fixture. That is enough
to exercise recording, archives, forks and replays without simulating a match. Nothing recorded
here says anything about play, so it is never evidence and never training data.
"""
from contextlib import contextmanager
from dataclasses import asdict
from unittest.mock import patch


def _step(end, status, winners):
    def step(self, orders=None, *, ticks=None):
        from sim.session.core import _checkpoint
        from sim.session.orders import Receipt, prepare
        if self.done:
            raise ValueError('session finished')
        world, ticks = self._world, self._interval if ticks is None else ticks
        batches = {k: prepare(self._views[k], orders[k], self._limits.orders) for k in self.required}
        self._last = {k: tuple(Receipt(o.actor, o.verb, False, 'still') for o in b) for k, b in batches.items()}
        for k, batch in batches.items():
            for o in batch:
                world.event('rejected', o.actor, owner=k, verb=o.verb, reason='still')
        world.tick = min(world.tick+ticks, round(end*world.hz), world.limit)
        if world.tick >= round(end*world.hz):
            world.outcome = dict(status=status, winners=list(winners))
        self._views, self._batches = {k: world.observe(k) for k in self.seats}, batches
        self._log.append(dict(ticks=ticks, external=list(self.external),
                              orders={str(k): [asdict(o) for o in b] for k, b in batches.items()},
                              receipts=[[k, o.actor, 'still'] for k, b in batches.items() for o in b],
                              checkpoint=_checkpoint(world, self._views, world.events)))
        return self.turn
    return step


@contextmanager
def still(end=45, status='win', winners=(1,)):
    """Every session inside ends at this second with this result."""
    from sim.session import Session
    with patch.object(Session, 'step', _step(end, status, winners)):
        yield
