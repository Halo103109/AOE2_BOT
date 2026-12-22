"""Aggregate only the preregistered pilot. Do not use these seeds for final evidence."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev
from . import batch, labels


def compile_pilot(directory):
    jobs = batch.pilot()
    rows = labels.records(directory/'pilot', jobs)
    if any(r['seconds'] != 1500 for r in rows):
        raise ValueError('missing horizon')
    for i in range(0, len(rows), 4):
        if len({r['start'] for r in rows[i:i+4]}) != 1:
            raise ValueError('incomparable initial world')
    metrics = {}
    arms = ('A', 'B', 'food', 'wood')
    for t in (1200, 1500):
        point = str(float(t))
        section = metrics[point] = {}
        for arm in arms:
            g = [r['checkpoints'][point] for r in rows if r['arm'] == arm]
            section[arm] = {k: fmean(r[k] for r in g) for k in sorted(g[0])}
    values = [r['metrics']['delivered'] for r in rows]
    paired = [fmean(values[i+j+1]-values[i+j] for j in (0, 4)) for i in range(0, len(values), 8)]
    return dict(schema='ab.eco.pilot.v1', sample=batch.read(directory/'pilot/summary.json'),
                context=batch.read(directory/'pilot/plan.json')['context'],
                seeds=sorted({r['seed'] for r in rows}), paired_sd=stdev(paired),
                outcomes=dict(Counter(r['outcome']['status'] for r in rows)), metrics=metrics)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    batch.save(args.output, compile_pilot(args.directory))
