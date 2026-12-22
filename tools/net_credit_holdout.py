"""Independent, fixed exercise seeds for testing changes in first-step credit."""
from tools import net_reward_batch as parent, net_study as study

MODULES = [*parent.MODULES, 'net_credit_holdout']


def protocol():
    plan = parent.protocol()
    seeds = {j['seed'] for j in plan['jobs']}
    jobs = [dict(j, seed=771000+i)
            for i, j in enumerate(j for j in plan['jobs'] if j['split']=='test')]
    if seeds & {j['seed'] for j in jobs} or len(jobs)!=120:
        raise ValueError('not independent of first study')
    return dict(plan, jobs=jobs, schema='ab.credit.holdout.v1',
                development='original 200 train and 60 validation only',
                fixed='same actors for step two, first-stage seed 17 and two sensitivity seeds',
                designated='relative against original, observed and fixed controls',
                criterion='144s paired assets, guard miners and outcomes for each family')


if __name__ == '__main__':
    p = study.options(__doc__)
    study.run(p.parse_args(), protocol(), MODULES, parent.play)
