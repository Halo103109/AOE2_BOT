"""Generate two-decision exercises. No agent sees outcomes while acting."""
from tools import net_reward_arena as arena, net_study as study

MODULES = ['net_reward_batch', 'net_reward_arena']
PARTS = {'smoke': (761100, 2), 'train': (762000, 40), 'valid': (763000, 12), 'test': (764000, 24)}


def protocol(*, smoke=False):
    jobs = []
    for name, (start, count) in PARTS.items():
        if (name == 'smoke') != smoke:
            continue
        for index in range(count):
            for k, family in enumerate(arena.FAMILIES):
                jobs.append(dict(family=family, seed=start+index*len(arena.FAMILIES)+k,
                                 seat=1+(index+k)%2, split=name))
    return dict(schema='ab.reward-exercises.v1', jobs=jobs,
                exercise='duel, two tactical decisions, fixed later continuation; no DE',
                times=[arena.TURN, arena.TRAIN_END, arena.EXTENDED, arena.FOLLOW],
                cadence=arena.TICK_S, first=[list(x) for x in arena.STARTS],
                second=list(arena.POSTURES), inputs=list(arena.FEATURES),
                measurements='military and worker losses, fractional value, stock, paid queue, haul, miners, delivered',
                rules='same openings, full actions, repeat guard after 72; no rewards for orders',
                held_back='144s and all test outcomes excluded from optimization; compare against later economic and military impact',
                authority='none')


def play(job, rules, _book, _model):
    w = arena.create(rules, job['family'], job['seed'], job['seat'])
    return arena.simulate(w, job['seat'], job['family'])


if __name__ == '__main__':
    p = study.options(__doc__)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    study.run(args, protocol(smoke=args.smoke), MODULES, play)
