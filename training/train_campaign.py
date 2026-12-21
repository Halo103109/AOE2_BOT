"""Offline policy-gradient self-play and paired, held-out evaluation."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from training.campaign import (Campaign, NAMES, HP, VALUE, SLOT, STEPS, STEP, PERIOD,
                               TRAIN, TEST, WAIT, COUNTER, RESEARCH, TIME)

FEATURES = (['bias', 'remaining', 'until_contact', 'efficiency', 'food', 'wood', 'gold']
            + [f'{field}_{u}' for field in ['own', 'enemy', 'unlocked', 'busy', 'training', 'researching']
               for u in NAMES])
EYE = np.eye(WAIT + 1)
BASE = np.zeros((len(FEATURES), WAIT + 1))
OPPONENTS = ['v1'] + NAMES + ['selective']


def observe(env, *, remembered=False):
    army = env.hp * VALUE
    seen = env.last_seen * HP * VALUE if remembered else army[env.enemy]
    targets = COUNTER[seen.argmax(axis=1)]
    prior = EYE[targets] * (seen.max(axis=1, keepdims=True) > 0) * 3.
    prior[:, :WAIT] += env.tech * 0.8
    prior[:, WAIT] = -1.
    jobs = env.job[:, SLOT]
    ids = np.arange(1, WAIT+1)
    x = np.column_stack((
        np.broadcast_to([1., 1-env.turn/STEPS, 1-env.turn % PERIOD/PERIOD], (len(army), 3)),
        (1-env.efficiency)*6, np.minimum(env.stock/300, 2), army/300, seen/300, env.tech,
        env.eta[:, SLOT]/(STEP*PERIOD), jobs == ids, jobs == -ids))
    return x, prior, env.legal()


def choose(logits, mask):
    return np.where(mask, logits, -np.inf).argmax(axis=1)


def sample(logits, mask, rng):
    masked = np.where(mask, logits, -np.inf)
    weights = np.exp(masked - masked.max(axis=1, keepdims=True))
    prob = weights / weights.sum(axis=1, keepdims=True)
    action = (prob.cumsum(axis=1) <= rng.random((len(prob), 1))).sum(axis=1).clip(max=WAIT)
    return action, EYE[action] - prob


def train(seed, updates, batch, bias_only=False):
    rng = np.random.default_rng(seed)
    w = BASE.copy()
    m, v = BASE.copy(), BASE.copy()
    pool, history = [w.copy()], []
    for it in range(1, updates + 1):
        env = Campaign(batch, rng.integers(2**31))
        old = pool[rng.integers(len(pool))]
        log = []
        for _ in range(STEPS):
            x, prior, mask = observe(env)
            action, grad = sample(x[:batch] @ w + prior[:batch], mask[:batch], rng)
            # Half mirror, one quarter historical snapshot, one quarter frozen v1.
            other = x[batch:]
            half, cut = batch//2, 3*batch//4
            logits = prior[batch:].copy()
            logits[:half] += other[:half] @ w
            logits[half:cut] += other[half:cut] @ old
            reply, _ = sample(logits, mask[batch:], rng)
            reply[cut:] = choose(logits[cut:], mask[batch+cut:])
            reward = env.step(np.r_[action, reply])
            log.append((x[:batch], grad, reward[:batch]))
        # Monte Carlo returns with a per-decision baseline. Stop gradients
        # through all opponents, including the copy of the current actor.
        future = np.zeros(batch)
        gradient = BASE.copy()
        for x, grad, reward in reversed(log):
            future = reward + 0.98 * future
            advantage = future - future.mean()
            gradient += x.T @ (grad * advantage[:, None])
        gradient /= batch * STEPS
        if bias_only:
            gradient[1:] = 0  # Same counter prior and mask, only learn constant action biases.
        m = .9*m + .1*gradient
        v = .999*v + .001*gradient**2
        w += .035*(m/(1-.9**it))/(np.sqrt(v/(1-.999**it)) + 1e-8)
        if it % 10 == 0:
            pool.append(w.copy())
        if it == 1 or it % 25 == 0 or it == updates:
            row = {'update': it, 'sampled_margin_vs_v1': round(float(env.score[cut:batch].mean()), 4)}
            print(row, flush=True)
            history.append(row)
    return w, history


def selective(env, logits, mask, rows):
    """A more conservative baseline. Only research a visible counter with time to field it."""
    ready = env.tech[rows]
    ticks = (RESEARCH + STEP - 1)//STEP + (TIME + STEP - 1)//STEP
    viable = (logits[rows, :WAIT] >= 3) & (env.turn + ticks <= STEPS)
    allowed = mask[rows].copy()
    allowed[:, :WAIT] &= ready | viable
    return choose(logits[rows], allowed)


def evaluate(w, trace, seed, pairs):
    """Same starts for both policies, each played twice with starting armies reversed."""
    # Repeat a common set of scenarios across opponents and candidate policies.
    n = pairs * len(OPPONENTS) * 2
    scores, stats = [], []
    for swap in (False, True):
        initial = Campaign(pairs, seed, (trace,), swap)
        env = Campaign(n, seed, (trace,))
        for name in ('stock', 'hp', 'tech'):
            a = getattr(initial, name).reshape(2, pairs, -1)
            setattr(env, name, np.tile(a, (1, n//pairs, 1)).reshape(2*n, -1))
        preferred = np.tile(np.repeat(np.arange(-1, WAIT+1), pairs), 2)
        rows = np.flatnonzero((preferred >= 0) & (preferred < WAIT))
        unit = preferred[rows]
        cautious = n + np.flatnonzero(preferred == WAIT)
        for _ in range(STEPS):
            x, logits, mask = observe(env)
            logits[n//2:n] += x[n//2:n] @ w
            actions = choose(logits, mask)
            # Specialists only issue orders for their own line.
            actions[n+rows] = np.where(mask[n+rows, unit], unit, WAIT)
            actions[cautious] = selective(env, logits, mask, cautious)
            env.step(actions)
        scores.append(env.score[:n].reshape(2, len(OPPONENTS), pairs))
        stats.append(np.column_stack((env.researches, env.investment.sum(axis=1),
                                      env.trained.sum(axis=1), env.losses.sum(axis=1),
                                      env.stock.sum(axis=1), env.trained))[:n].reshape(2, n//2, -1))
    score = np.stack(scores, axis=-1)
    stats = np.concatenate(stats, axis=1).mean(axis=1)
    result = {}
    for i, label in enumerate(('v1', 'learned')):
        result[label] = {'averages': dict(zip(
            ['researches', 'tech_cost', 'trained', 'losses', 'stock'] + NAMES,
            stats[i].round(3).tolist()))}
        for k, opponent in enumerate(OPPONENTS + ['all']):
            s = score[i] if opponent == 'all' else score[i, k]
            result[label][opponent] = {
                'w': int((s > 1e-9).sum()), 'd': int((abs(s) <= 1e-9).sum()),
                'l': int((s < -1e-9).sum()), 'margin': round(float(s.mean()), 4)}
    # Paired difference, grouped by the original random start (not individual games).
    delta = ((score[1] > 1e-9).astype(float) - (score[0] > 1e-9)).mean(axis=(0, 2))
    result['win_delta_pp'] = round(float(delta.mean()*100), 2)
    result['paired_se_pp'] = round(float(delta.std(ddof=1)*100/np.sqrt(pairs)), 2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=103109)
    parser.add_argument('--updates', type=int, default=200)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--pairs', type=int, default=512)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--bias-only', action='store_true')
    parser.add_argument('--output', type=Path, help='default: unique run in project data/training')
    args = parser.parse_args()
    if args.runs < 1 or args.updates < 1 or args.batch < 4 or args.batch % 4 or args.pairs < 2:
        parser.error('positive runs and updates, batch divisible by four, at least two pairs required')
    if args.output is None:
        from tools.project_data import next_folder
        args.output = next_folder("training", "campaign")
        print(args.output)
    if args.bias_only:
        args.output = args.output / 'bias'
    w, curve = train(args.seed, args.updates, args.batch, args.bias_only)
    results = {name: evaluate(w, name, args.seed + 100000 + i, args.pairs)
               for i, name in enumerate(TEST)}
    repeats = []
    for i in range(1, args.runs):
        replica, _ = train(args.seed + i, args.updates, args.batch, args.bias_only)
        scores = {name: evaluate(replica, name, args.seed + 100000 + j, args.pairs)
                  for j, name in enumerate(TEST)}
        repeats.append({'seed': args.seed+i, 'test': scores})
    output = {'seed': args.seed, 'updates': args.updates, 'batch': args.batch, 'repeats': repeats,
              'bias_only': args.bias_only,
              'pairs': args.pairs, 'train': TRAIN, 'history': curve, 'test': results}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [('policy', {'features': FEATURES, 'actions': NAMES + ['wait'],
                                    'weights': w.tolist()}), ('results', output)]:
        (args.output / (name + '.json')).write_text(json.dumps(data, indent=2)+'\n', encoding='utf8')
    for trace, report in results.items():
        print(trace, report['v1']['all'], report['learned']['all'], report['win_delta_pp'])


if __name__ == '__main__':
    main()
