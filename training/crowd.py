"""Target schedules and fresh economy shifts for free-for-all experiments."""
import numpy as np

from training.campaign import PERIOD, STEPS

SEEDS = (7107, 7207, 7307, 7407, 7507)
MODES = ('strongest', 'random', 'ring')
SIZES = (5, 6, 7, 8)


def scheduled(env, rng, mode='mixture'):
    """Return seat orders, with -1 denoting the default strongest-army target."""
    if len(env.sides) != env.players or env.players < 3:
        raise ValueError('free-for-all only')
    if mode == 'mixture':
        modes = rng.choice(3, env.n, p=[.5, .25, .25])
    else:
        modes = np.full(env.n, MODES.index(mode))
    p = env.players
    offset = rng.integers(1, p, (STEPS//PERIOD, p, env.n))
    random = (offset + np.arange(p)[None, :, None]) % p
    circle = np.where(env._hostile[:, :, None], env.priority, p).argmin(axis=1)
    plan = np.where(modes == 0, -1, np.where(modes == 1, random, circle))
    return plan.reshape(len(plan), env.size)


def vary_income(env, rng):
    """Match income within each game, with independent variation between games."""
    scale = rng.uniform(.65, 1.25, size=(env.n, 1, 3))
    scale[rng.random(env.n) < .2, 0, 2] *= .1
    env.flow *= np.tile(scale, (env.players, 1, 1))
