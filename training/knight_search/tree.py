"""Three-block tactical decision tree over one battle, built from forks of one world.

Each internal node records the seat's 11 public features, then every child holds one
intent (front, raid or withdraw) for a whole block of 2 s command opportunities. Every
step goes back through ``battle.advance``, so the original executor re-targets from the
seat's current View and no hidden state reaches the controller. Offline only: no
training, research layouts or blind evaluation happen here.
"""
from __future__ import annotations

from dataclasses import dataclass

from training.tactical_clone.battle import Layout, advance, outcome, setup
from training.tactical_clone.frozen_policy import ACTIONS, view_features
from training.tactical_clone.tactics import actors

GUARDS = ("none", "light", "heavy")
FORTS = ("none", "empty", "crew")
EXTRA = ("orders", "decisions", "withdrawals", "all_withdraw", "final_tick")


@dataclass
class _Path:
    """One branch: a private world copy plus counters along the root-to-leaf path."""
    world: object
    previous_hp: object = None
    orders: int = 0
    decisions: int = 0
    withdrawals: int = 0
    done: bool = False

    def fork(self):
        return _Path(self.world.fork(), self.previous_hp, self.orders, self.decisions,
                     self.withdrawals, self.done)


def _check(plan, layout, riders, condition, reverse, blocks):
    if not isinstance(layout, Layout):
        raise TypeError("layout must be a battle.Layout")
    if type(riders) is not int or riders < 1:
        raise ValueError("riders must be a positive integer")
    if (not isinstance(condition, (tuple, list)) or len(condition) != 2
            or condition[0] not in GUARDS or condition[1] not in FORTS):
        raise ValueError("condition must be (guards, fort) from the known treatments")
    if type(reverse) is not bool:
        raise ValueError("reverse must be a bool")
    if (not isinstance(blocks, (tuple, list)) or len(blocks) != 3
            or any(type(b) is not int or b < 1 for b in blocks)):
        raise ValueError("blocks must be three positive integers")
    if tuple(plan["actions"]) != ACTIONS:
        raise ValueError("plan action order differs from front, raid, withdraw")
    step = plan["timing"]["decision_s"]
    if type(step) is not int or step < 1:
        raise ValueError("decision_s must be a positive integer")


def _closed(path, pair, roles):
    """Stop at the end of the game or once no rider can take an order."""
    if not path.done and (path.world.outcome is not None
                          or not actors(path.world.observe(pair.player), roles)):
        path.done = True
    return path.done


def _step(path, pair, plan, action):
    """One 2 s command opportunity, with every receipt counted per seat."""
    w = path.world
    v = w.observe(pair.player)
    path.previous_hp = sum(u.hp for u in actors(v, plan["roles"]))
    start, before = len(w.events), (w.counts["accepted"], w.counts["rejected"])
    moves, replies = advance(w, pair, plan, v, action)
    seats = [e["owner"] for e in w.events[start:] if e["event"] in ("accepted", "rejected")]
    if (w.counts["rejected"] != before[1]
            or w.counts["accepted"] - before[0] != len(moves) + len(replies)
            or seats.count(pair.player) != len(moves)
            or seats.count(pair.opponent) != len(replies)
            or len(seats) != len(moves) + len(replies)):
        raise ValueError("command receipts do not match both seats' intents")
    path.orders += len(moves)
    path.decisions += 1
    path.withdrawals += action == "withdraw"


def _features(path, pair, plan):
    if _closed(path, pair, plan["roles"]):
        return None
    v = path.world.observe(pair.player)
    return view_features(v, pair.player, plan, path.previous_hp)


def _leaf(path, roles):
    w = path.world
    result = outcome(w, roles)
    result.update(orders=path.orders, decisions=path.decisions, withdrawals=path.withdrawals,
                  all_withdraw=int(path.decisions > 0 and path.withdrawals == path.decisions),
                  final_tick=w.tick)
    return result


def build(plan, rules, layout, riders, condition, reverse, blocks=(3, 3, 4)):
    """Return dict(nodes=[13 x or None], leaves=[27 metric dicts]).

    Nodes are breadth first: node i has children 3*i+1+a for a in front, raid, withdraw.
    Leaf 9*a+3*b+c follows intents a, b and c. The temporary plan copy runs for
    sum(blocks) command opportunities of ``decision_s`` seconds each.
    """
    _check(plan, layout, riders, condition, reverse, blocks)
    timing = dict(plan["timing"], horizon_s=sum(blocks) * plan["timing"]["decision_s"])
    run = dict(plan, timing=timing)
    w, pair = setup(run, rules, layout, riders, tuple(condition), reverse)
    nodes, leaves = [None] * 13, [None] * 27
    level = [(0, _Path(w))]
    for depth, length in enumerate(blocks):
        following = []
        for index, path in level:
            nodes[index] = _features(path, pair, run)
            for a, action in enumerate(ACTIONS):
                child = path if path.done else path.fork()
                if not child.done:
                    for _ in range(length):
                        if _closed(child, pair, run["roles"]):
                            break
                        _step(child, pair, run, action)
                    _closed(child, pair, run["roles"])
                following.append((3 * index + 1 + a, child))
        level = following
    for index, path in level:
        leaves[index - 13] = _leaf(path, run["roles"])
    if any(n is not None and set(n) != set(plan["features"]) for n in nodes):
        raise ValueError("node features differ from the plan")
    return dict(nodes=nodes, leaves=leaves)
