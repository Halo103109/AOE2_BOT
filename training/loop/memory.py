"""Verification-only state fingerprints, never part of a policy observation."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from math import isfinite

from .protocol import digest, encode, require


def _fields(value):
    """Canonicalize common controller state, including tuple keys and empty timers."""
    if is_dataclass(value):
        return _fields(asdict(value))
    if isinstance(value, dict):
        return dict(mapping=sorted(([_fields(k), _fields(v)] for k, v in value.items()), key=encode))
    if isinstance(value, (set, frozenset)):
        return dict(members=sorted((_fields(k) for k in value), key=encode))
    if isinstance(value, (list, tuple)):
        return [_fields(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        # Idle expedition records use an infinite best distance.
        return dict(number=str(value))
    require(value is None or type(value) in (bool, float, int, str), 'unverifiable controller field')
    return value


def controller(agent):
    from sim.per import Controller
    from sim.settlement import Governor
    if agent is None:
        return None
    if callable(getattr(agent, 'loop_state', None)):
        return digest(_fields(agent.loop_state()))
    if isinstance(agent, Controller):
        return digest(_fields(dict(goals=agent.goals, strategic=agent.strategic, timers=agent.timers,
                                  disabled=agent.disabled, fired=agent.fired, outbox=agent.outbox,
                                  blocked=agent.blocked, last_view=agent.last_view,
                                  support=controller(agent.support), orders=agent._orders)))
    if isinstance(agent, Governor):
        state = dict(placements=agent.placements, profile=agent._seat_key,
                     voyage=getattr(agent, 'voyage', None), trips=getattr(agent, 'trips', 0))
        if hasattr(agent, 'carriers'):
            state['carriers'] = agent.carriers  # later engines only, older fingerprints stay as they were
        return digest(_fields(state))
    # Other deterministic in-memory controllers must expose state as primitive
    # fields, or implement loop_state() if they manage an RNG or external VM.
    require(hasattr(agent, '__dict__') and not getattr(agent, '__closure__', None)
            and not getattr(type(agent), '__slots__', None), 'explicit loop_state required')
    return digest(_fields(vars(agent)))


def fingerprint(run):
    return digest({str(k): {
        'controller': controller(base), 'policy': model.sha256 if model else None,
        'last_view': digest(asdict(run.views[k])) if k in run.views else None,
        'next_tick': run.next_tick[k], 'previous': run.previous.get(k),
        'history': run.history[k], 'series': run.series[k], 'lease': run.leases.get(k),
        'receipt_cursor': run.since[k],
    } for k, (base, model) in run.agents.items()})
