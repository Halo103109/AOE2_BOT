"""Local PER + XS bridge. Diagnostics stay ineligible for learning and promotion."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .memory import controller
from .protocol import digest, require


class SeatMachine:
    """The guest consumes only its own View. No referee or network access."""
    def __init__(self, agent):
        self.agent = agent

    def __call__(self, view):
        return self.agent(view)

    def loop_state(self):
        a = self.agent
        s = a.state
        xs = s.xs
        return dict(goals=s.goals, strategic=s.strategic, timers=s.timers, disabled=s.disabled,
                    memory=s.memory, counters=s.counters, approximate=s.approximations,
                    rng=s.random.getstate(), roll=s.roll, time=s.ms, passes=s.passes,
                    trace=s.trace.snapshot(), last=a.last_view, orders=a.orders,
                    support=controller(a.support), assisted=a.assisted, blocked=a.blocked,
                    xs=dict(variables=xs.values, arrays=xs.arrays, defaults=xs.default_reads,
                            rng=xs.random.getstate(), log=sha256(bytes(xs.log)).hexdigest(),
                            messages=xs.messages))

    def report(self):
        a = self.agent
        return dict(program=a.script.digest, passes=a.state.passes, steps=a.steps, xs_calls=a.xs_calls,
                    approximate=sorted(a.state.approximations), helpers=len(a.assisted),
                    blocked=len(a.blocked), default_reads=a.state.xs.default_reads,
                    trace=a.state.trace.snapshot()['sha256'])


@dataclass(frozen=True)
class Diagnostic:
    """Use sim.per.host_loader.load with an authorized local Directory, Archive or MappingSource."""
    script: object
    civilization: str = ''
    allow_approximate: bool = False
    auto_gather: bool = False
    catalog: object = None

    @property
    def receipt(self):
        return dict(schema='ab.loop.diagnostic.v1', program=self.script.digest,
                    defines=sorted(self.script.defines), dependencies=len(self.script.files),
                    rules=len(self.script.rules), includes=len(self.script.includes),
                    catalog=getattr(self.catalog, 'digest', None), civilization=self.civilization,
                    approximate=self.allow_approximate, helpers=self.auto_gather,
                    training_eligible=False)

    @property
    def key(self):
        return digest(self.receipt)

    def factory(self, *, seat, settings, seed, reverse, rules, book):
        from sim.match import Match
        from sim.per.host_controller import for_match
        from sim.rules import Rules
        params = Match(**settings)
        caps = [d for d in self.script.defines if d.startswith('population-cap-')]
        require(not caps or caps == ['population-cap-'+str(params.cap)], 'script population mismatch')
        live = Rules.from_dict(rules) if isinstance(rules, dict) else rules or Rules.load()
        if self.catalog is not None:
            require(self.catalog.rules.fingerprint == live.fingerprint, 'catalog and match differ')
            live = self.catalog.rules
        return SeatMachine(for_match(
            self.script, params, seat, rules=live, catalog=self.catalog, seed=seed, reverse=reverse,
            book=book, civ=self.civilization, allow_approximate=self.allow_approximate,
            auto_gather=self.auto_gather))
