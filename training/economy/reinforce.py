"""Generate on-policy rollouts for two independent runs, waiting for verified Colab results."""
from __future__ import annotations

from math import sqrt
from statistics import fmean
from hashlib import sha256

from tools.net_eco_reward import score
from . import arena, batch, labels, notebook, policy, trials

ROUNDS, OPENINGS, REPEATS = 16, 16, 4
BASE = {'D': 802000, 'D2': 803000}


def model_at(directory, arm, index):
    root = directory/'clone' if index == 0 else directory/f'{arm}-{index:02d}'
    receipt = batch.read(root/'receipt.json')
    for name in ('info.json', 'checkpoint.pt', 'result.json'):
        if sha256((root/name).read_bytes()).hexdigest() != receipt['files'][name]:
            raise ValueError('invalid training archive')
    result = batch.read(root/'result.json')
    if (result['job'] != receipt['job'] or batch.digest(result) != receipt['model']
            or result['step'] != (320 if not index else 6)):
        raise ValueError('invalid weights')
    if index == 0:
        i = result['best'] + (32 if arm == 'C0' else 0)
        if result['best'] not in range(32):
            raise ValueError('invalid initialization')
    else:
        if result['job'] != batch.digest(batch.read(root/'ppo.json')):
            raise ValueError('wrong update')
        i = 0
    return result['models'][i]


def schedule(arm, index, model):
    if not 1 <= index <= ROUNDS:
        raise ValueError('invalid round')
    start = BASE[arm] + OPENINGS*(index-1)
    for seed in range(start, start+OPENINGS):
        mirror = seed % 4 >= 2
        opponent = 'balanced' if mirror else ('boom' if seed % 2 else 'rush')
        for slot in (1, 2):
            for sample in range(REPEATS):
                yield arena.game(seed, slot, arm, seconds=1500, opponent=opponent,
                                 model=model, sample=100*seed+10*slot+sample,
                                 enemy_model=model if mirror else None)


def feedback(rows):
    """Causal reward-to-go. A 20-minute milestone never trains later decisions."""
    if len(rows) != REPEATS or len({(r['seed'], r['slot'], r['arm'], r['start']) for r in rows}) != 1:
        raise ValueError('unmatched simulation group')
    if len({r['sample'] for r in rows}) != REPEATS:
        raise ValueError('duplicate exploration stream')
    if any(r['seconds'] != 1500 for r in rows):
        raise ValueError('early terminal: preserve trajectory for separate reward review')
    milestones = [r['checkpoints'] for r in rows]
    rewards = []
    for checkpoint in ('1200.0', '1500.0'):
        values = [score(m[checkpoint]) for m in milestones]
        rewards.append([(v - (sum(values)-v)/(REPEATS-1))/2 for v in values])
    return [(s, (a if s['t'] < 1200 else 0) + b) for row, a, b in zip(rows, *rewards, strict=True)
            for s in row['decisions']]


def update(jobs, rows):
    if len(jobs) != len(rows) or not rows:
        raise ValueError('incomplete batch')
    model = jobs[0]['model']
    for job, row in zip(jobs, rows, strict=True):
        if job['model'] != model or any(job[k] != row[k] for k in ('seed', 'slot', 'sample', 'arm')):
            raise ValueError('trajectory mismatch')
    steps = []
    for i in range(0, len(rows), REPEATS):
        for decision, advantage in feedback(rows[i:i+REPEATS]):
            x, a = decision['x'], decision['action']
            steps.append([x, a, policy.forward(model, x)[a], advantage])
    scale = max(1., sqrt(fmean(s[3]**2 for s in steps)))
    for line in steps:
        line[3] /= scale
    return dict(schema='ab.eco.ppo.v1', records=batch.digest(rows), jobs=batch.digest(jobs),
                model=model, steps=steps, rms=scale)


def rollout(pool, arm, index):
    base = pool.base
    tag = f'{arm}-{index:02d}'
    model = model_at(base, arm, index-1)
    jobs = list(schedule(arm, index, model))
    rows = pool.run(tag+'/rollouts', jobs)
    folder = base/tag
    data = update(jobs, rows)
    batch.save(folder/'ppo.json', data)
    job = notebook.prepare(folder/'ppo.json', folder)
    stats = {t: {k: fmean(r['checkpoints'][t][k] for r in rows)
                 for k in ('delivered', 'military', 'villagers', 'no_army', 'castle',
                           'idle_need_s', 'blocked_s', 'lost_villagers')}
             for t in ('1200.0', '1500.0')}
    batch.save(folder/'sim.json', dict(stats=stats, n=len(rows), steps=len(data['steps']), job=job))
    print(tag, job, len(data['steps']), stats['1500.0'], flush=True)


def evaluate(pool, arm, index):
    model = model_at(pool.base, arm, index)
    label = f'dev-{arm}' + (f'-{index:02d}' if index else '')
    rows = pool.run(label, trials.development(arm, model))
    for horizon in ('1200.0', '1500.0'):
        points = [r['checkpoints'][horizon] for r in rows]
        print(label, horizon, {k: round(fmean(m[k] for m in points), 2) for k in
              ('delivered', 'military', 'villagers', 'no_army', 'castle', 'idle_need_s')},
              round(fmean(map(score, points)), 2), flush=True)


if __name__ == '__main__':
    p = batch.parser()
    p.add_argument('mode', choices=('rollout', 'evaluate'))
    p.add_argument('arm', choices=('D', 'D2', 'C', 'C0'))
    p.add_argument('index', type=int)
    args = p.parse_args()
    if (args.arm in BASE) != bool(args.index) or (args.mode == 'rollout' and not args.index):
        p.error('C/C0 are used only for step-zero evaluation')
    with batch.Pool(args.engine, args.profile, args.out, args.workers) as pool:
        (rollout if args.mode == 'rollout' else evaluate)(pool, args.arm, args.index)
