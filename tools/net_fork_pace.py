"""First two development checkpoints only. Never used as training targets."""
import json
from pathlib import Path
from statistics import fmean

from tools import net_fork_batch as batch, net_league as lab, net_opening, net_pace, net_study

FIELDS = ('age', 'civilian_population', 'villagers_created', 'military_population',
          'food_total', 'wood_total', 'gold_total')
HISTORIES = ('070', '071')


def references():
    src = Path(__file__).resolve().parents[1]/'experiments/teachers'
    return {i: json.loads((src/f'ab-net-{v}-arabia-01.json').read_bytes())['checkpoints'][:2]
            for i, v in enumerate(HISTORIES, 1)}


def protocol():
    observed = references()
    seeds = list(range(754000, 754008))
    jobs = [dict(game=g, profile=p, ticks_ms=[q['world_ms'] for q in observed[g['slot']]])
            for g in lab.games(seeds) if lab.identify(g) == lab.REFERENCE and len(g['teams']) == 2
            for p in batch.PROFILES]
    return dict(schema='ab.fork.pace.v1', jobs=jobs, seeds=seeds,
                reference=lab.digest(observed), fields=list(FIELDS),
                scope='descriptive only; historical map, AI and opening differ; no fitting')


def play(job, rules, book, model):
    from sim.match import Match
    g, p = job['game'], job['profile']
    cfg = Match(teams=tuple(g['teams']), terrain=g['map'], cap=200,
                strategies=tuple('balanced' if n == lab.REFERENCE else 'boom' for n in g['players']),
                interval=3, stock=(200, 200, 100, 200), civs=('byzantines',)*2, limit_s=1980)
    adapter = None if p == 'league' else lambda gov: net_opening.Opening(gov, p)
    return net_pace.sample(cfg, rules, net_opening.opening(book, p), job['ticks_ms'],
                           seed=g['seed'], adapter=adapter)


def values(sample, slot):
    row, = [q for q in sample['players'] if q['slot'] == slot]
    return {k: row[k] for k in FIELDS}


def summarize(path):
    plan, results = net_study.read(path, protocol())
    observations = references()
    records = []
    for slot, ref in observations.items():
        for i, peak in enumerate(ref):
            baseline = values(peak, slot)
            profiles = {}
            for profile in batch.PROFILES:
                series = [v['result'] for v in results if v['job']['game']['slot'] == slot
                          and v['job']['profile'] == profile]
                if any(len(seq) > i and (seq[i]['world_ms'] != peak['world_ms'] or
                                         seq[i]['source'] != 'sim') for seq in series):
                    raise ValueError('wrong source or checkpoint')
                vs = [values(s[i], slot) for s in series if len(s) > i]
                profiles[profile] = dict(
                    covered=len(vs), missing=len(series)-len(vs),
                    mean={k: fmean(v[k] for v in vs) for k in FIELDS} if vs else None,
                    mae={k: fmean(abs(v[k]-baseline[k]) for v in vs) for k in FIELDS} if vs else None)
            records.append(dict(slot=slot, ms=peak['world_ms'], historical=baseline, profiles=profiles))
    return dict(schema='ab.fork.pace.report.v1', study=lab.digest(plan), files=plan['files'],
                jobs=len(results), seeds=plan['seeds'], scope=plan['scope'], checkpoints=records,
                index=lab.digest([lab.digest(v) for v in results]))


if __name__ == '__main__':
    p = net_study.options(__doc__)
    args = p.parse_args()
    net_study.run(args, protocol(), ['net_fork_pace', 'net_opening', 'net_fork_batch'], play)
