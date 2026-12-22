"""Pre-register 180-second, one-order simulation forks before opening training data."""
from tools import net_fork, net_league as lab, net_study as study

MODULES = ['net_fork_batch', 'net_fork', 'net_opening', 'net_branch_value']
PROFILES = ('league', 'pressure', 'reserve', 'contest')
PARTS = {'train': (751000, 128), 'valid': (752000, 32), 'test': (753000, 64)}
FIELDS = ['own_archers', 'own_skirmishers', 'enemy_archers', 'enemy_skirmishers',
          'enemy_spearmen', 'enemy_scouts', 'food', 'wood', 'gold',
          'housing_headroom', 'queue_length', 'time_seconds']


def schedule(*, smoke=False):
    batches = [('smoke', (750040, 1))] if smoke else PARTS.items()
    jobs = []
    for split, (start, blocks) in batches:
        for block in range(blocks):
            for j in range(5):
                seed = start+5*block+j
                team = j == 4
                mode = '2v2' if team else '1v1'
                n = 4 if team else 2
                # Rotate profiles and seats independently over the full split.
                seat = ((block // 4 if team else block+j) % n) + 1
                name = PROFILES[block % 4 if team else j]
                game, = [g for g in lab.games([seed]) if lab.identify(g) == lab.REFERENCE
                         and len(g['players']) == n and g['slot'] == seat]
                jobs.append(dict(game=game, split=split, profile=name, mode=mode, verify=smoke))
    return jobs


def protocol(*, smoke=False):
    return dict(schema='ab.075.fork-plan.v1', jobs=schedule(smoke=smoke),
                role='smoke' if smoke else 'one-action policy improvement from simulation',
                seed_unit='one map, seat and opening per seed; no split overlap',
                options=['keep archer', 'skirmisher once, then same unmodified controller'],
                horizon=net_fork.HORIZON, max_orders=net_fork.MAX_ORDERS, cutoff=1800,
                cooldown=net_fork.COOLDOWN, features=FIELDS,
                primary='enemy minus friendly losses per teammate, switch minus keep at 180s',
                controls=['never', 'always', 'sim-rule', 'sim-066', 'training-only single split'],
                weights='equal within seed then equal across seeds; no scores for absent choices',
                diagnostics='no-opportunity seeds; earlier endings; balance; villagers alive and made',
                exclusions='report unmatched times separately; never compare unequal windows',
                interval='paired bootstrap by seed, 2000 draws seed 75; report each mode separately',
                release='none; no PER order authority or transfer to ranked play from this study')


def play(job, rules, book, model):
    return net_fork.generate(job['game'], rules, book, model, profile=job['profile'],
                             verify_reference=job['verify'])


if __name__ == '__main__':
    parser = study.options(__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    study.run(args, protocol(smoke=args.smoke), MODULES, play)
