"""Can simulated open-land matches finish? Keep weights, seats and opponents fixed."""
from copy import deepcopy

from tools import net_study as study, net_league as lab, net_match

FALLBACK = dict(extra=6, min_age=3,
                types=['workshop', 'range', 'stable', 'barracks', 'smith', 'monastery'])
LIMIT = 4500


def protocol(*, smoke=False):
    seeds = [740003] if smoke else list(range(746000, 746006))
    jobs = [dict(game=g, config=c) for g in lab.games(seeds)
            if lab.identify(g) == lab.NETWORK for c in ('base', 'extra')]
    if smoke:
        jobs = jobs[:2]  # known old 1v1, first seat only
    return dict(schema='ab.closure.v1', jobs=jobs, seeds=seeds,
                role='smoke' if smoke else 'fixed design', limit=LIMIT,
                primary='adjudication by horizon, paired by mode seed and seat',
                diagnostics='workshop and ram coverage; no evaluation of policy strength',
                extra=FALLBACK, unchanged='sim-066 for one seat; same opponent proxies on both sides')


def play(job, rules, book, model):
    if 'site_fallback' in book['economy'] or job['config'] not in ('base', 'extra'):
        raise ValueError('unexpected base profile or arm')
    if job['config'] == 'extra':
        book = deepcopy(book)
        book['economy']['site_fallback'] = deepcopy(FALLBACK)
    game = job['game']
    r = net_match.play(game, rules, book, model, limit=LIMIT)
    r.update(lab.net_team_payoff.score(r['report'], game['slot']), winners=r['report']['winners'])
    return r


if __name__ == '__main__':
    parser = study.options(__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    study.run(args, protocol(smoke=args.smoke), ['net_finish'], play)
