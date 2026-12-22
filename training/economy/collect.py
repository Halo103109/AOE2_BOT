"""Observe Shift and exploratory trajectories to label with independent economic targets."""
from . import arena, batch, policy


def collect(start=800100, end=800148):
    uniform = dict(w1=[[0]*len(policy.FEATURES)], b1=[0], w2=[[0] for _ in policy.DARK],
                   b2=[0]*len(policy.DARK))
    for seed in range(start, end):
        for seat in (1, 2):
            opponent = 'boom' if seed % 2 else 'rush'
            yield arena.game(seed, seat, 'B', opponent=opponent)
            yield arena.game(seed, seat, 'explore', opponent=opponent, model=uniform,
                             sample=10*seed+seat)


if __name__ == '__main__':
    p = batch.parser()
    p.add_argument('--expand', action='store_true')
    args = p.parse_args()
    with batch.Pool(args.engine, args.profile, args.out, args.workers) as pool:
        if args.expand:
            pool.run('expanded', list(collect(800148, 800356)))
        else:
            pool.run('demonstrations', list(collect()))
