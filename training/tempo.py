"""A second production opportunity without a second income or combat settlement."""
import numpy as np

from training.campaign import PERIOD, STEP, STEPS
from training.lines import HP, IDLE, VALUE
from training.lines_eval import RESERVE
from training.lines_stress import TRAINED
from training.sentry import Windows, incoming_armies, sampled
from training.waves import Waves
from training.waves_eval import moves

MIDDLE = 7
ARMS = {
    'normal': ('never', False),
    'defense': ('warning', False),
    'rivals': ('never', True),
    'both': ('warning', True),
    'anytime': ('always', False),
}
MEASURES = ('gap', 'exposed', 'points', 'trained', 'lost', 'remaining', 'value', 'opportunities',
            'available', 'extra', 'rival_extra', 'total', 'food', 'wood', 'gold', 'unfilled')


class TwoClocks(Waves):
    """An order at time t+7 can use a freed slot. A job that starts then ages only eight seconds."""
    between = False

    def _elapse(self, seconds):
        if not 0 < seconds <= STEP:
            raise ValueError('bad production interval')
        # Lines._advance always subtracts STEP and applies the canonical completion rules.
        # Offset active clocks once so it subtracts only the current interval.
        self.eta[self.eta > 0] += STEP-seconds
        super()._advance()

    def first(self, orders):
        orders = np.asarray(orders)
        if (self.between or self.turn >= STEPS or orders.shape != (self.size,)
                or orders.dtype.kind not in 'iu' or (orders < 0).any() or (orders > IDLE).any()
                or not self.legal()[np.arange(self.size), orders].all()):
            raise ValueError('invalid first order')
        self._accept(orders)
        self._elapse(MIDDLE)
        self.between = True

    def _advance(self):
        self._elapse(STEP-MIDDLE)
        self.between = False

    def step(self, orders):
        if not self.between:
            raise ValueError('missing first order')
        return super().step(orders)


def assert_parity(seed=1840001, n=48):
    """Paired tests at every 15-second boundary. No added orders and no assumptions about income."""
    variables = ('stock', 'efficiency', 'hp', 'tech', 'eta', 'job', 'last_seen', 'contacts',
                 'trained', 'researches', 'converted', 'losses', 'investment', 'score', 'front',
                 'gap', 'damage')
    total = 0
    for i, opponent in enumerate(('trained', 'rush', 'counter')):
        options = dict(n=n, seed=seed+i, teams=tuple(int(j != i) for j in range(3)), defender=i)
        ordinary = Waves(**options)
        split = TwoClocks(**options)
        for t in range(STEPS):
            actions = moves(ordinary, opponent, TRAINED, ordinary.focus, t % 2 == 0)
            cash = split.stock.copy()
            split.first(actions)
            np.testing.assert_equal(split.turn, t)
            if (split.stock < 0).any() or (split.stock > cash).any():
                raise ValueError('premature income')
            reward = ordinary.step(actions)
            other = split.step(np.full(split.size, IDLE))
            np.testing.assert_equal(other, reward)
            for key in variables:
                np.testing.assert_equal(getattr(ordinary, key), getattr(split, key), err_msg=key)
            np.testing.assert_equal(split.legal(), ordinary.legal())
            total += ordinary.size
    return dict(seed=seed, steps=total, variables=list(variables))


def play(arm, group, mode, seed, n, defender, opponent, scenario='short'):
    kind, quick = ARMS[arm]
    teams = tuple(int(i != defender) for i in range(3))
    game = TwoClocks(n, seed, teams=teams, defender=defender, mode=mode, group=group,
                     traces=tuple(RESERVE), source=RESERVE)
    clock = Windows(seed, n, scenario)
    focus = game.focus
    outcomes = []
    gates, legal_count, extra, rival, regular, unfilled = np.zeros((6, n))
    for t in range(STEPS):
        if (t+1) % PERIOD == 0:
            prior = np.ceil(game.hp/HP).sum(1)
            hired = game.trained.sum(1)
        first = moves(game, opponent, TRAINED, focus, clock.decide(t, STEP))
        regular += first[focus] != IDLE
        game.first(first)
        second = np.full(game.size, IDLE)
        if kind != 'never' or quick:
            active = sampled(clock.raw, t*STEP+MIDDLE, STEP, 1)
            proposed = moves(game, opponent, TRAINED, focus, active)
            allow = np.full(n, kind == 'always') if kind != 'warning' else active
            if quick:
                second[:] = proposed
            second[focus] = np.where(allow, proposed[focus], IDLE)
            gates += allow
            legal_count += allow & game.legal()[focus, :IDLE].any(axis=1)
            extra += second[focus] != IDLE
            rival += (second != IDLE).reshape(3, n).sum(axis=0)-(second[focus] != IDLE)
        game.step(second)
        if (t+1) % PERIOD == 0:
            gap, own = game.gap[focus], game.front[focus]
            outcomes.append(np.column_stack((gap, (own == 0) & (gap < 0))))
            if t+1 < STEPS:
                nonempty = prior+game.trained.sum(1)-hired > 0
                incoming = incoming_armies(game, focus, nonempty).any(axis=0)
                clock.observe(t+1, incoming, STEP)
        if (game.stock < 0).any() or game.between:
            raise ValueError('accounting failure')
        unfilled += ((game.eta[focus] == 0) & (game.opens[focus] <= game.turn)).sum(axis=1)
    score = game.score[focus]
    points = (score > 1.e-9)+.5*(np.abs(score) <= 1.e-9)
    money = game.stock[focus]
    soldiers = (game.hp[focus]*VALUE).sum(1)
    result = np.column_stack((np.mean(outcomes, axis=0), points, game.trained[focus].sum(1),
                              game.losses[focus].sum(1), money.sum(1), soldiers, gates,
                              legal_count, extra, rival, regular+extra, money, unfilled))
    if (not np.isfinite(result).all() or (extra > legal_count).any() or (legal_count > gates).any()
            or result.shape != (n, len(MEASURES))):
        raise ValueError('inconsistent counts')
    return result
