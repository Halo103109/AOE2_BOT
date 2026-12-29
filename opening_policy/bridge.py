"""Optional WHOLE-01 adapter. No new Session, kernel call or independent clock.

WHOLE-01 currently has no public pre-merge budget hook. Limit the integration
surface to a transient wrapper around the controlled seats' rule proposers.
No module attributes, global classes or other seats' controllers are patched.
"""
from __future__ import annotations

from copy import copy, deepcopy
from functools import partial

from .campaign import CampaignPolicy
from .field import Terrain
from .menu import check


class _Rules:
    def __init__(self, governor, policy):
        self.governor, self.policy = governor, policy

    def __deepcopy__(self, memo):
        # WHOLE-01 copies Governor memory. The same one-shot seat callback must
        # observe the ensuing rule pass within that barrier, not a copied inbox.
        return type(self)(deepcopy(self.governor, memo), self.policy)

    def __getattr__(self, name):
        return getattr(self.governor, name)

    @property
    def carriers(self):
        return self.governor.carriers

    @carriers.setter
    def carriers(self, value):
        self.governor.carriers = value

    def __call__(self, view):
        from whole_game.host import _settle
        previous = copy(self.governor)
        orders = []

        def propose(reduced):
            orders.extend(self.governor(reduced))
            return orders

        approved = self.policy.rules_for_beat(view, propose)
        dropped = [order for order in orders if order not in approved]
        if dropped:
            # The actual authority settles commands reaching merge. Earlier
            # vetoes must also clear retry and worker bookkeeping.
            _settle(self.governor, previous, view, dropped, ())
        return approved


class Campaign:
    """Always drive a controlled seat through this barrier until it exits.

    Pass terrain by seat from a trusted visible observer. A referee-only
    evidence reader may supply Window objects after the single submission.
    Discard this object and its controllers on reload or any uncertain write.
    """
    def __init__(self, game, policies):
        from whole_game import VERSION
        from whole_game.host import WholeGame
        check(VERSION == "ab.whole.v1" and isinstance(game, WholeGame), "unsupported host")
        check(bool(policies) and all(type(k) is int and isinstance(v, CampaignPolicy)
              for k, v in policies.items()), "invalid policy map")
        self.game = game
        self.players = dict(policies)
        self.failed = False
        self._check()

    def _check(self):
        game, beat = self.game, self.game.beat
        check(not self.failed and not game._failed and not game._busy, "invalidated campaign")
        for seat, policy in self.players.items():
            check(seat in game._governors and policy.identity == (beat.match_id, beat.generation, seat)
                  and policy.rules.fingerprint == game._governors[seat].rules.fingerprint
                  and not isinstance(game._governors[seat], _Rules), "foreign policy or load")

    def step(self, beat, *, ticks=None, terrain=None, faults=None, evidence=None):
        self._check()
        game, terrain = self.game, terrain or {}
        check(beat == game.beat and set(terrain) <= set(self.players), "stale or foreign beat")
        active = set(game._session.active)
        players = {s: p for s, p in self.players.items() if s in active}
        wake = {s: partial(p, terrain=terrain.get(s, Terrain())) for s, p in players.items()}
        original = game._governors
        wrapped = dict(original)
        for s, p in players.items():
            wrapped[s] = _Rules(original[s], p)
        self.failed = True
        game._governors = wrapped
        try:
            records = game.step(beat, wake, ticks=ticks, faults=faults)
        finally:
            if game._governors is wrapped:
                game._governors = original
            else:
                game._governors = {s: g.governor if isinstance(g, _Rules) else g
                                   for s, g in game._governors.items()}
        windows = {} if evidence is None else evidence(beat)
        decisions = {s: p.settle(records[s], window=windows.get(s)) for s, p in players.items()}
        self.failed = False
        return records, decisions
