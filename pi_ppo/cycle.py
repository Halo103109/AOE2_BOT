"""Small independent batches. No formal Experiment, clone gate, holdout or champion registry."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

from training.loop import archive, games, league, rewards, shards, stages, strata
from training.loop.protocol import digest, require

from . import parents, update
from .plan import FLAGS, schedules


def _commit(path, record, create):
    if create:
        archive.write(path, record)
    archive.read(path, digest(record))
    return digest(record)


def _policy_holds(result, change):
    hold = []
    if result['kl_stop']:
        hold.append('policy-shift')
    if not change['changed'] or not any(r['grad_norm_max'] > 0 for r in result['curve']):
        hold.append('no-policy-update')
    return hold


def _audit(rows, limits, result, change):
    cells, outcomes = {}, {}
    for r in rows:
        j = r['job']
        require(j['split'] == 'dev' and j['stage'] == 'audit', 'expected independent development jobs')
        cells.setdefault(j['pair'], {})[j['subject']] = r
        outcomes.setdefault(j['subject'], Counter())[r['subject']['target']] += 1
    paired = league._paired(cells, 'candidate', 'behavior', limits)
    hold, inspect = [], []
    for name, counts in outcomes.items():
        if counts['unresolved'] > limits.max_timeout*len(cells):
            hold.append('terminal-coverage/'+name)
    if paired['outcomes']['pessimistic']['low'] < -limits.max_regression:
        hold.append('possible-regression')
    economy = paired['economy']
    if economy and (economy['income']['high'] < 0 or economy['workers']['high'] < -limits.max_workers_lost):
        hold.append('economic-regression')
    hold.extend(_policy_holds(result, change))
    if not any(p['candidate']['subject']['opportunities'] for p in cells.values()):
        hold.append('no-production-opportunity')
    if any(p['candidate']['subject']['no_production'] for p in cells.values()):
        hold.append('military-stall')
    if not paired['effect']['accepted_changed']:
        inspect.append('unchanged-greedy-orders')
    for name, case in paired['reward']['cases'].items():
        if not case['n'] or case['low'] < 0:
            inspect.append(('missing/' if not case['n'] else 'possible-regression/')+name)
    return dict(hold=hold, investigate=inspect, paired=paired, outcomes=outcomes,
                decision='stop' if hold else 'keep-frozen-reward',
                rationale='Development pairs only. Keep terminal-signed-v1 fixed. Review uncovered cases separately.')


class Cycle:
    def __init__(self, root, study, warm, plan, budget):
        self.root, self.study, self.warm, self.p, self.budget = root, study, warm, plan, budget
        require(digest(warm) == plan['warm'] and study.reference == plan['reference']
                and study.engine == plan['engine'], 'unbound policy or engine')
        opts = plan['settings']
        self.options = dict(source='sim', rules=study.rules, book=study.book, period=opts['period'],
                            economy_s=opts['economy_s'])

    def _settings(self, task, step):
        from training.loop.learner import Fit
        require(task == 'ppo', 'only on-policy learning')
        cfg = self.p['learner']
        return Fit(**dict(cfg, seed=cfg['seed']+step*104729))

    def _sample(self, c, *, create):
        opts = self.p['settings']
        settings = dict(self.options, tasks=['ppo'], stream=c.step, gamma=opts['gamma'], lam=opts['lam'])
        original = c.root/'sample.json.gz'
        reuse = 'reuse_214' in self.p and original.exists()
        marker = original if reuse else c.root/f'sample{c.suffix}.json.gz'
        build = create and not marker.exists()
        if build:
            require(not c.final.parent.exists() and not c.fit.exists() and not c.review.exists(),
                    'later stage without sample receipt')
        rows, receipts = parents.collect(c.root, c.pool, c.jobs, settings, self.budget,
                                         create=build and not c.index.exists())
        kwargs = dict(reference=self.study.reference, engine=c.pool.engine, split='train',
                      salt=self.p['salt'], behavior=c.behavior)
        if build and not c.index.exists():
            shards.build(c.root, 'ppo', rows, **kwargs)
        ds, stats = stages._samples(self, c)
        require(stats['source'] == 'sim', 'only simulator trajectories')
        # A resealed index cannot substitute another shard with the same family and match.
        for record, chunk in zip(archive.records(c.root, rows), ds.index['chunks'], strict=True):
            require(digest(games.assemble('ppo', [record], **kwargs)) == chunk['key'],
                    'shard differs from the native recording')
        c.outcomes = strata.report(rows)
        c.refused = sum(r['refused_lines'] for r in receipts)
        sample = dict(**FLAGS, round=c.step, status='ready', protocol=digest(self.p), prior=c.prior,
                      behavior=c.behavior, schedule=digest(c.jobs), stream=c.step,
                      data=shards.dataset_id(ds), stats=stats, receipts=receipts, outcomes=c.outcomes)
        if reuse:
            # Original epoch seals refer to this exact sample. Only its
            # producer and prior-review pointers differ from the new proof.
            prior = None
            if c.step > 1:
                prior = digest(archive.read(self.root/f'round-{c.step-1:06}/dev/review.json.gz'))
            c.sample = _commit(original, dict(sample, protocol=self.p['reuse_214'], prior=prior), False)
            sample['reused_sample'] = c.sample
        else:
            c.sample = _commit(marker, sample, build)
        return ds, stats, sample

    def _fit(self, c, ds, stats, *, create):
        original = c.root/'fit.json.gz'
        reuse = 'reuse_214' in self.p and original.exists()
        result, hold = update.fit(self, c, ds, stats, create=create and not c.fit.exists() and not reuse)
        record = dict(**FLAGS, round=c.step, sample=c.sample, behavior=c.behavior, hold=hold,
                      before=update.parameters(c.initial), candidate=None, checkpoint=None,
                      status='held', reward=rewards.REWARD)
        if result:
            record.update(candidate=digest(result['model']), checkpoint=digest(result),
                          after=update.parameters(result['model']), status='fitted',
                          updates=result['updates'], curve=result['curve'], plan=result['plan'])
        if reuse:
            _commit(original, record, False)
        if 'reuse_214' in self.p:
            record.update(protocol=digest(self.p), prior=c.prior)
        if result:
            change = update.policy_change(c.initial, result, ds['rows'], self._settings('ppo', c.step))
            hold.extend(_policy_holds(result, change))
            record.update(status='held' if hold else 'fitted', policy_change=change)
        if not (c.verify and reuse and not c.fit.exists()):
            _commit(c.fit, record, create)
        return result, record

    def _review(self, c, result, fit, jobs, *, create):
        original = c.review.parent/'review.json.gz'
        reuse = 'reuse_214' in self.p and original.exists()
        review = dict(**FLAGS, round=c.step, fit=digest(fit), behavior=c.behavior, candidate=fit['candidate'],
                      reward=rewards.REWARD, hold=fit['hold'], decision='retry-new-seeds')
        if result:
            pool = self.study.pool(dict(behavior=c.initial, candidate=result['model']))
            rows, receipts = parents.collect(c.review.parent, pool, jobs, dict(self.options, tasks=[]),
                                             self.budget, create=create and not c.review.exists() and not reuse)
            review.update(schedule=digest(jobs), results=digest(rows), receipts=receipts,
                          policy_change=fit['policy_change'],
                          **_audit(rows, self.study.limits, result, fit['policy_change']))
        review['status'] = 'held' if review['hold'] else 'complete'
        if reuse:
            # Check the producing review independently. Its decision cannot
            # authorize continuation under the new probability gate.
            old_fit = archive.read(c.root/'fit.json.gz')
            old = dict(review, fit=digest(old_fit))
            if result:
                del old['policy_change']
                compared = old_fit['before']['policy'] != old_fit['after']['policy']
                old.update(_audit(rows, self.study.limits, result, dict(changed=compared)))
                old['status'] = 'held' if old['hold'] else 'complete'
            _commit(original, old, False)
        if not (c.verify and reuse and not c.review.exists()):
            _commit(c.review, review, create)
        return review

    def execute(self, action, count):
        """Recheck the complete prefix. A retry advances only the seed stream, never AdamW."""
        require(action in ('sample', 'fit', 'audit', 'run', 'verify'), 'unexpected stage')
        suffix = '-217' if 'reuse_214' in self.p else ''
        previous, prior, reviews = None, None, []
        for schedule in schedules(self.p, count):
            step = schedule['round']
            root = self.root/f'round-{step:06}'
            initial = previous['model'] if previous else self.warm
            c = SimpleNamespace(step=step, root=root, initial=initial, previous=previous, prior=prior,
                                behavior=digest(initial), pool=self.study.pool(dict(behavior=initial)),
                                jobs=schedule['train'], index=root/'datasets/ppo/index.json.gz',
                                final=root/'fit/final.json.gz', suffix=suffix, verify=action == 'verify',
                                fit=root/f'fit{suffix}.json.gz',
                                review=root/'dev'/f'review{suffix}.json.gz')
            if action not in ('run', 'verify') and step < count:
                require(c.review.is_file(), 'audit earlier rounds first')
            stage = action if step == count else 'prefix'
            require(not c.review.exists() or c.fit.exists(), 'review without fit receipt')
            if suffix:
                require(not (root/'dev/review.json.gz').exists() or (root/'fit.json.gz').exists(),
                        'original review without fit receipt')
                require(not (root/'fit.json.gz').exists() or (root/'sample.json.gz').exists(),
                        'original fit without sample receipt')
            ds, stats, sample = self._sample(c, create=action == 'run' or stage == 'sample')
            if stage == 'sample':
                return sample
            result, fit = self._fit(c, ds, stats, create=action == 'run' or stage == 'fit')
            if stage == 'fit':
                return fit
            review = self._review(c, result, fit, schedule['dev'], create=action == 'run' or stage == 'audit')
            if stage == 'audit':
                return review
            prior = digest(review)
            reviews.append(dict(round=step, review=prior, candidate=fit['candidate'], hold=review['hold'],
                                policy_change=fit.get('policy_change'),
                                decision=review['decision'], updates=fit.get('updates', previous['updates']
                                                                              if previous else 0)))
            if result:
                if review['hold']:
                    require(action in ('run', 'verify'), 'previous development audit held')
                    break
                previous = result
        return dict(**FLAGS, rounds=reviews, status='held' if reviews[-1]['hold'] else 'complete',
                    protocol=digest(self.p), verification=self.p['verification'],
                    next_behavior=digest(previous['model'] if previous else self.warm))
