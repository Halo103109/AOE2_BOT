"""One frozen sample, optional native PPO fit and independent paired audit per attempt."""
from types import SimpleNamespace

from four_net import standard_evidence
from pi_ppo import cycle as native, parents
from training.loop import archive
from training.loop.protocol import digest, require

from . import collect, evidence, plan, store


def advance(previous, result, support, fit, audit):
    """Promote the checkpoint as a unit. The actor must never outlive its own AdamW state."""
    if audit['hold']:
        return previous
    require(result and not fit['hold'] and not support['hold'] and result['finished']
            and fit['checkpoint'] == digest(result) and fit['candidate'] == digest(result['model'])
            and result['updates'] > (previous['updates'] if previous else 0)
            and result['plan'].get('prior_update') == (digest(previous) if previous else None),
            'unverified update')
    return result


class Cycle(native.Cycle):
    def _train(self, c, create):
        settings = self.p['settings']
        opts = dict(self.options, tasks=['ppo'], stream=c.step, gamma=settings['gamma'], lam=settings['lam'])
        marker = c.root/'sample.json.gz'
        build = create and not marker.exists()
        if build:
            require(not c.final.parent.exists() and not c.fit.exists() and not c.review.exists()
                    and not (c.root/'support.json.gz').exists(), 'later stage without sample')
        collect.prepare(c.root, c.pool, c.jobs, opts, self.budget, create=build and not c.index.exists())
        ds, stats, sample = self._sample(c, create=build)
        rows = archive.read(c.root/'results.json.gz', c.outcomes['results'])
        evidence.episodes(ds['audits'], rows)
        details = evidence.diagnostics(c.root, c.pool, rows, opts, self.budget)
        holds = evidence.support(c.outcomes, stats, details, self.p['learner'])
        require(('rejected-policy-line' in holds) == bool(c.refused), 'inconsistent rejection counts')
        support = dict(**plan.FLAGS, sample=c.sample, behavior=c.behavior, round=c.step, games=details,
                       outcomes=sample['outcomes'], stats=stats, hold=holds, efficiency=evidence.efficiency(details))
        # The native fit adds the refusal hold itself. Epoch receipts commit to both layers.
        c.outcomes = dict(c.outcomes, hold=[h for h in holds if h != 'rejected-policy-line'])
        c.sample = store.commit(c.root/'support.json.gz', support, create)
        return ds, stats, support

    def _audit(self, c, fit, result, jobs, create):
        if not result or fit['hold']:
            require(fit['hold'] and not (c.root/'dev').exists(), 'development without eligible candidate')
            return dict(hold=fit['hold'], decision='retry-new-seeds', games=[])
        root = c.root/'dev'
        actors = self.study.pool(dict(behavior=c.initial, candidate=result['model']))
        opts = dict(self.options, tasks=[])
        build = create and not (root/'results.json.gz').exists()
        collect.prepare(root, actors, jobs, opts, self.budget, create=build)
        rows, receipts = parents.collect(root, actors, jobs, opts, self.budget, create=build)
        details = evidence.diagnostics(root, actors, rows, opts, self.budget)
        report = native._audit(rows, self.study.limits, result, fit['policy_change'])
        report['hold'].extend(standard_evidence.holds(details))
        if any(r['refused_lines'] for r in receipts):
            report['hold'].append('rejected-policy-line')
        if not any(r['subject'] == 'candidate' and r['policy_paid_decisions'] for r in details):
            report['hold'].append('no-executed-policy-payment')
        if report['hold']:
            report['decision'] = 'retry-new-seeds'
        return dict(report, games=details, results=digest(rows), schedule=digest(jobs), receipts=receipts)

    def execute(self, action, count):
        require(action in ('run', 'verify') and self.study.id == self.p['study'], 'unbound study or stage')
        create = action == 'run'
        attempts = plan.schedules(self.p, count)
        tip = store.register(self.root, self.p, attempts, create=create)
        prior = previous = None
        streak, reviews = 0, []
        for attempt in attempts:
            step = attempt['round']
            root = self.root/f'round-{step:06}'
            initial = previous['model'] if previous else self.warm
            c = SimpleNamespace(root=root, step=step, initial=initial, previous=previous, prior=prior,
                                behavior=digest(initial), jobs=attempt['train'], suffix='', verify=not create,
                                index=root/'datasets/ppo/index.json.gz', final=root/'fit/final.json.gz',
                                fit=root/'fit.json.gz', review=root/'review.json.gz',
                                pool=self.study.pool(dict(behavior=initial)))
            build = create and not c.review.exists()
            require(not (c.review.exists() or (root/'dev').exists()) or c.fit.is_file(),
                    'later stage without fit')
            require(not (c.fit.exists() or c.final.parent.exists()) or (root/'support.json.gz').is_file(),
                    'fit without support receipt')
            ds, stats, support = self._train(c, build)
            result, fit = self._fit(c, ds, stats, create=build and not c.fit.exists())
            audit = self._audit(c, fit, result, attempt['dev'], build)
            streak = 0 if support['outcomes']['informative_strata'] else streak+1
            stop = streak >= self.p['stop_no_contrast']
            previous = advance(previous, result, support, fit, audit)
            if stop:
                audit.update(decision='stop-no-outcome-contrast',
                             follow_up='Inspect coverage and payments. Register a separate opponent study.')
            review = dict(**plan.FLAGS, protocol=digest(self.p), round=step, prior=prior,
                          attempt=digest(attempt), behavior=c.behavior, support=c.sample, fit=digest(fit),
                          reward=self.p['reward'], candidate=fit['candidate'], policy_change=fit.get('policy_change'),
                          contrast_misses=streak, next_behavior=digest(previous['model'] if previous else self.warm),
                          next_checkpoint=digest(previous) if previous else None,
                          updates=previous['updates'] if previous else 0, **audit)
            prior = store.commit(c.review, review, build)
            summary = dict(review=prior, outcomes=support['outcomes'], efficiency=support['efficiency'],
                           dev_games=len(audit['games']), **{k: v for k, v in review.items()
                           if k not in ('games', 'receipts', 'paired', 'outcomes')})
            store.commit(self.root/'receipts'/f'{step:06}.json.gz', summary, create)
            reviews.append(summary)
            if stop:
                require(not (self.root/f'round-{step+1:06}').exists(), 'history past automatic stop')
                break
        status = 'stopped' if stop else 'held' if review['hold'] else 'complete'
        return dict(**plan.FLAGS, protocol=digest(self.p), registration=tip, budget=plan.budget(count),
                    rounds=reviews, status=status, next_behavior=review['next_behavior'],
                    next_checkpoint=review['next_checkpoint'], updates=review['updates'])
