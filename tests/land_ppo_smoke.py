"""Opt-in, bounded public SIM probe. No training samples, model or production archive."""
from functools import partial
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from four_net import standard_evidence, terminal
from land_ppo import domain, plan, resources
from pi_parallel.runner import Budget, Limits
from training.loop import archive, games, pool
from training.loop.protocol import digest, encode, require
from training.referee_data import replay, sampling


def _trial(actors, job, enabled):
    run, _ = games.setup(actors, job, source='diagnostic')
    replay.check_world(run.session._world)
    tap = sampling.Tap() if enabled else None
    started = time.process_time_ns()
    if tap:
        tap.start(run)
    while not run.session.done:
        run.step()
        if tap:
            tap.step(run, False)
    elapsed = time.process_time_ns()-started
    snapshot = run.snapshot()
    final, frames = terminal.capture(run, snapshot, tap)
    raw = standard_evidence.capture(run.session._world)
    evidence = dict(snapshot=snapshot, decisions=run.decisions, orders=run.ledger.rows,
                    jobs=run.ledger.jobs, raw=raw, final=final)
    return evidence, [f['tick'] for f in frames], elapsed


def _worker(root, i, job):
    domain.running()
    actors = pool.Pool(pool.builtin())
    plain, _, off = _trial(actors, job, False)
    tapped, ticks, on = _trial(actors, job, True)
    require(digest(plain) == digest(tapped), 'tap changed controls or final state')
    doc = dict(pid=os.getpid(), job=job, evidence=tapped, control=digest(plain), ticks=ticks,
               cpu_ns_off=off, cpu_ns_on=on)
    key = archive.write(root/f'probe-{i}.json.gz', doc)
    return dict(job=digest(job), receipt=key, recovery=False)


def _verify(root, i, job):
    doc = archive.read(root/f'probe-{i}.json.gz')
    trace = doc['evidence']
    require(doc['job'] == job and doc['control'] == digest(trace) and doc['ticks'] == [0, 120]
            and trace['final']['tick'] == 126, 'changed probe')
    for seat in (1, 2):
        economy = standard_evidence.economy(trace['raw'], trace['jobs'], trace['orders'], seat,
                                             trace['final']['tick'], plan.GAME['stock'])
        require(economy['effective'] and any(j['owner'] == seat and j['paid'] is not None
                and sum(j['cost']) > 0 for j in trace['jobs']), 'missing payment or deliveries')
    return digest(doc)


def main():
    domain.running()
    salt = 'land-resource-probe-only'
    case = dict(name='resource-probe', lineup=['@', '?'], game=dict(plan.GAME, limit_s=63))
    seeds = games.allocate(4700000, dict(dev=1), salt)['dev']
    jobs = list(games.schedule([case], seeds, ['rule'], ['pressure'], salt=salt,
                               split='dev', stage='probe', mirrors=(False,)))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        budget = Budget(root, Limits(workers=1))
        binding = digest(dict(jobs=jobs, sources=pool.build_id(), diagnostic=True))
        verify = partial(_verify, root)
        start = time.monotonic_ns()
        queue = resources.ResourceDispatch(root, jobs, budget, set(), binding=binding,
                                           worker=partial(_worker, root), verify=verify)
        queue.run()
        elapsed = time.monotonic_ns()-start
        result = resources.verified(root, jobs, budget.limits, binding=binding, verify=verify)[1]
        doc = archive.read(root/'probe-1.json.gz', result['receipt'])
        require(doc['pid'] == result['pid'] != os.getpid(), 'wrong probe PID')
        trace = doc['evidence']
        print(encode(dict(training_eligible=False, seconds=case['game']['limit_s'], pid=result['pid'],
                          rss=result['rss'], sampled_peak=result['sampled_peak'], queue_ns=elapsed,
                          observed_ns=result['observed_ns']-result['launch_ns'], worker_ns=result['end']-result['start'],
                          cpu_ns_off=doc['cpu_ns_off'], cpu_ns_on=doc['cpu_ns_on'], control=doc['control'],
                          ticks=doc['ticks'], outcome=trace['final']['end'], decisions=len(trace['decisions']),
                          paid=sum(j['paid'] is not None for j in trace['jobs']),
                          completed=sum(j['completed'] is not None for j in trace['jobs']))).decode())


if __name__ == '__main__':
    main()
