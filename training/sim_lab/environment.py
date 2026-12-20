"""One bounded teaching example. Only this adapter depends on the simulator API."""
from __future__ import annotations

from math import dist

from sim import Order, Rules
from sim.arena import Arena, Army, setup

ATTACK, WITHDRAW = 0, 1
HIDDEN = 8


def observe(view, teacher, max_hp):
    """Encode a policy input without IDs, opponent intentions, seeds or hidden state."""
    own = view.own[0]
    enemy = next((u for u in view.visible if u.owner not in view.allies), None)
    hp = int(10000*own.hp/max_hp)
    if enemy is None:
        return dict(state=HIDDEN, own_hp_bp=hp, enemy=None, distance=None)
    distance = dist(own.pos, enemy.pos)
    state = 4*int(enemy.kind == 'pikeman') + 2*int(distance <= teacher['near_tiles']) + int(
        hp <= teacher['low_hp_bp'])
    return dict(state=state, own_hp_bp=hp, enemy=enemy.kind, distance=round(distance, 6))


def cases(plan, split):
    for family in plan['families']:
        if family['split'] == split:
            for reverse in (False, True):
                yield family, reverse


class Task:
    def __init__(self, plan):
        self.plan = plan
        self.rules = Rules.load()

    def play(self, case, decide, update=None):
        family, reverse = case
        cfg = self.plan['arena']
        passive = family['opponent'] == 'idle_villager'
        enemy = 'villager' if passive else family['opponent']
        arena = Arena(Army('knight'), Army(enemy, 'focus'), distance=family['distance'],
                      limit_s=cfg['horizon_s'], hz=cfg['hz'], interval=cfg['decision_s'], jitter=cfg['jitter'])
        world, opponents = setup(arena, seed=family['seed'], reverse=reverse, rules=self.rules, trace=False)
        hero = world.observe(1).own[0]
        target = world.observe(2).own[0]
        fallback = (world.grid.width-1 if reverse else 1, world.grid.height/2)

        def loss(unit):
            # Referee only. Differences of the potential cannot repeatedly reward waiting.
            remaining = world.units[unit.id].hp if unit.id in world.units else 0
            return int(10000*(unit.hp-remaining)/unit.hp)

        def value_lost(unit):
            # Diagnostic only. The learner never sees this secondary cost proxy.
            remaining = world.units[unit.id].hp if unit.id in world.units else 0
            return sum(self.rules.types[unit.kind].cost)*(unit.hp-remaining)/unit.hp

        def features():
            return observe(world.observe(1), self.plan['teacher'], hero.hp)

        transitions = []
        before = features()
        if before['state'] == HIDDEN:
            raise ValueError('expected a visible opponent at the start')
        while not world.outcome:
            tick = world.tick
            initial = loss(target)-loss(hero)
            action = WITHDRAW if before['state'] == HIDDEN else decide(before['state'])
            if action == ATTACK:
                command = Order(hero.id, 'attack', world.observe(1).visible[0].id)
            elif action == WITHDRAW:
                command = Order(hero.id, 'move', point=fallback)
            else:
                raise ValueError('invalid policy action')
            intents = {1: [command], 2: [] if passive else list(opponents[2](world.observe(2)))}
            receipts = world.advance(intents, until=min(world.time+arena.interval, arena.limit_s))
            if any(reason for _, _, reason in receipts):
                raise ValueError('rejected arena command')
            if not world.outcome and (hero.id not in world.units or target.id not in world.units):
                world.advance(until=arena.limit_s)  # settle projectiles already in flight
            after = None if world.outcome else features()
            reward = loss(target)-loss(hero)-initial
            row = dict(tick=tick, obs=before, action=action, reward_bp=reward, next_obs=after)
            if update is not None:
                row['q_update'] = update(before['state'], action, reward,
                                         None if after is None else after['state'])
            transitions.append(row)
            before = after
        total = sum(t['reward_bp'] for t in transitions)
        if total != loss(target)-loss(hero):
            raise ValueError('inconsistent episode return')
        return dict(family=family['id'], reverse=reverse, transitions=transitions, score_bp=total,
                    value_delta=round(value_lost(target)-value_lost(hero), 3),
                    own_loss_bp=loss(hero), enemy_loss_bp=loss(target), status=world.outcome['status'])
