"""Frozen evaluation games. Validation opponents are disjoint from the held-out seeds."""
from . import arena, batch


def matchup(seed, seat, arm, model, *, teams=(1, 2), seconds=1500):
    return arena.game(seed, seat, arm, teams=teams, model=model,
                      opponent='boom' if seed % 2 else 'rush', seconds=seconds)


def development(arm, model=None):
    return [matchup(seed, seat, arm, model)
            for seed in range(801000, 801016) for seat in (1, 2)]


def controls(pool):
    for arm in ('A', 'B'):
        pool.run('dev-'+arm, development(arm))


if __name__ == '__main__':
    args = batch.parser().parse_args()
    with batch.Pool(args.engine, args.profile, args.out, args.workers) as pool:
        controls(pool)
