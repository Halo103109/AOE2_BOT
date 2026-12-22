"""Explicit offline stages. A plan/status request never starts data collection or fitting."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import archive, data, evaluation, games, league, shards
from .archive import read, write
from .protocol import digest, require
from .registry import Registry, readiness
from .rewards import REWARD
from .splits import partition


class Experiment:
    def __init__(self, study, directory, *, workers=1, progress=None):
        self.study = study
        self.base = Path(directory)
        self.p = study.config
        self.home = self.base/(self.p['name']+'-'+study.id[:16])
        self.workers = workers
        self.progress = progress
        self.registry = Registry(self.base/'champions')
        self.clocks = {k: self.p['settings'][k] for k in ('economy_s', 'period')}

    def status(self):
        paths = sorted(p.relative_to(self.home).as_posix() for p in self.home.rglob('*.json.gz')
                       if 'games' not in p.relative_to(self.home).parts and
                       (p.name in ('schedule.json.gz', 'results.json.gz', 'index.json.gz')
                        or 'datasets' not in p.parts))
        return dict(study=self.study.id, home=str(self.home), artifacts=paths,
                    champion=self.registry.current())

    def freeze(self):
        require(digest(self.study.frozen) == self.study.id and self.study.config == self.study.frozen['plan']
                and self.study.pool().identity == self.study.frozen['pool'], 'changed study')
        write(self.home/'protocol.json.gz', self.study.frozen)
        # Shared across versions using this data directory. An old test seed
        # cannot be re-salted into training or silently reused for a new test.
        for seeds in self.study.seeds.values():
            for seed in seeds:
                split = partition(games.family(seed), self.p['salt'])
                record = dict(seed=seed, split=split, test_owner=self.study.id if split == 'test' else None)
                write(self.base/'openings'/f'{seed}.json.gz', record)

    def _record(self, root, pool, jobs, **kwargs):
        return archive.collect(root, pool, jobs, workers=self.workers, progress=self.progress,
                               book=self.study.book, rules=self.study.rules, **self.clocks, **kwargs)

    def _dataset(self, split, task):
        return shards.open_index(self.home/'reference'/split/'datasets'/task)

    def _reference(self, split):
        root = self.home/'reference'/split
        tasks = ('value',) if split == 'calibration' else ('value', 'clone', 'q')
        opts = self.p['settings']
        jobs = self.study.reference_jobs(split)
        summaries = self._record(root, self.study.pool(), jobs, tasks=tasks,
                                 probes=opts['probes'], alternatives=opts['alternatives'])
        reports = {}
        for task in tasks:
            ds = shards.build(root, task, summaries, reference=self.study.reference,
                              salt=self.p['salt'], engine=self.study.engine, split=split)
            if not ds['audits']:
                reports[task] = dict(samples=0, reason='no alternative at any probe')
            else:
                reports[task] = data.validate(ds)
        write(root/'counts.json.gz', reports)
        return reports

    def reference(self):
        self.freeze()
        return {split: self._reference(split) for split in ('train', 'dev', 'calibration')}

    def qualify(self):
        self.freeze()
        pool = self.study.pool()
        jobs = self.study.qualification_jobs()
        summaries = self._record(self.home/'qualification', pool, jobs)
        evidence = league.qualify(pool, jobs, summaries, self.study.limits)
        write(self.home/'qualification'/'review.json.gz', evidence)
        return evidence

    def _settings(self, task, step=0):
        from .learner import Fit
        cfg = dict(self.p['learner'])
        overrides = cfg.pop('tasks')[task]
        cfg.update(overrides)
        cfg['seed'] += step*104729
        return Fit(**cfg)

    def _fit(self, root, ds, *, step=0, initial=None, previous=None):
        from .learner import fit
        cfg = self._settings(ds['task'], step)
        snapshots = sorted(root.glob('epoch-*.json.gz'))
        resume = read(snapshots[-1]) if snapshots else None

        def checkpoint(state):
            write(root/f'epoch-{state["epoch"]:06}.json.gz', state)
            if self.progress:
                self.progress(dict(stage=ds['task'], iteration=step, **state['curve'][-1]))
        result = fit(ds, cfg, initial=initial, previous=previous, resume=resume, checkpoint=checkpoint)
        write(root/'final.json.gz', result)
        return result

    def fit_heads(self, *, tasks=('clone', 'value', 'q'), parallel=3):
        """Independent supervised heads can share a single Colab CUDA runtime."""
        self.freeze()
        require(tasks and set(tasks) <= {'clone', 'value', 'q'} and len(set(tasks)) == len(tasks)
                and type(parallel) is int and 1 <= parallel <= 3, 'invalid model tasks')
        import torch
        from .learner import combine, prepare
        if self.p['learner']['device'] == 'cuda':
            require(torch.cuda.is_available(), 'requested CUDA device unavailable')
            torch.cuda.init()
        # Fail before allocating any optimizer for a mismatched requested split.
        sources = {k: self._dataset('train', k) for k in tasks}
        for task, ds in sources.items():
            prepare(ds, self._settings(task))

        def train(task):
            root = self.home/'heads'/task
            ds = sources[task]
            result = self._fit(root, ds)
            model = result['model']
            if task == 'value':
                cal = self._dataset('calibration', task)
                data.compatible(ds, cal)
                ref = evaluation.baselines(ds)
                model, curve = evaluation.calibrate(model, cal)
                write(root/'baselines.json.gz', ref)
                write(root/'calibration.json.gz', curve)
            return write(root/'model.json.gz', model)

        with ThreadPoolExecutor(max_workers=parallel) as executor:
            keys = dict(zip(tasks, executor.map(train, tasks), strict=True))
        files = [self.home/'heads'/k/'model.json.gz' for k in ('clone', 'value', 'q')]
        if all(p.is_file() for p in files):
            merged = combine(*(read(path) for path in files))
            keys['imitation'] = write(self.home/'imitation.json.gz', merged)
            self._assess(merged, 'dev', self.home/'heads'/'assessment.json.gz')
        return keys

    def _assess(self, model, split, path):
        sets = {k: self._dataset(split, k) for k in ('clone', 'value', 'q')}
        data.compatible(*sets.values())
        for ds in sets.values():
            require(ds['reference'] == self.study.reference and ds['engine'] == self.study.engine,
                    'unexpected data reference')
        baseline = read(self.home/'heads'/'value'/'baselines.json.gz')
        require(baseline['train'] == shards.dataset_id(self._dataset('train', 'value')), 'wrong prior')
        report = dict(schema='ab.loop.assess.v1', model=digest(model), reference=self.study.reference,
                      engine=self.study.engine, split=split,
                      openings=sorted(games.family(s) for s in self.study.seeds[split]),
                      clone=evaluation.policy_report(model, sets['clone']),
                      q=evaluation.q_report(model, sets['q'], draws=self.study.limits.draws),
                      value=evaluation.value_report(model, sets['value'], baseline, draws=self.study.limits.draws))
        write(path, report)
        return report

    def _round(self, step):
        return self.home/'policy'/f'update-{step:05}'

    def _review_policy(self, step, initial, result):
        """After *every* update run a paired, fresh development audit, including failed updates."""
        root = self._round(step)/'reward-review'
        live = result['model']
        pool = self.study.pool(dict(behavior=initial, candidate=live))
        jobs = self.study.audit_jobs(step)
        rows = self._record(root, pool, jobs)
        league.verify(pool, jobs, rows)
        pairs = {}
        for s in rows:
            pairs.setdefault(s['job']['pair'], {})[s['job']['subject']] = s
        summary = league._paired(pairs, 'candidate', 'behavior', self.study.limits)
        baseline = league._paired(pairs, 'candidate', 'base', self.study.limits)
        blockers, checks = [], []
        tests = [row['candidate']['subject'] for row in pairs.values()]
        # Greedy actions can stay the same across one small PPO update.
        # Check authority against the unchanged bottom, not the previous weights.
        if not summary['effect']['accepted_changed']:
            checks.append('unchanged-greedy-orders')
        if not any(s['opportunities'] for s in tests):
            checks.append('no-production-opportunity')
        elif baseline['effect']['pairs'] != len(pairs) or not baseline['effect']['accepted_changed']:
            blockers.append('no-effective-orders')
        elif not self.p['settings']['tactics'] and not baseline['effect']['production_changed']:
            blockers.append('no-production-difference')
        if result['kl_stop']:
            blockers.append('policy-shift')
        if any(s['no_production'] for s in tests):
            blockers.append('military-stall')
        if summary['outcomes']['optimistic']['high'] < -self.study.limits.max_regression:
            blockers.append('independent-regression')
        if not summary['reward']['complete']:
            checks.append('missing-situations')
        if not summary['reward']['noninferior']:
            checks.append('inspect-case-regressions')
        audit = dict(update=step, observed=summary, versus_base=baseline,
                     reward=REWARD, behavior=digest(initial),
                     candidate=digest(live), curve=result['curve'], hold=blockers, investigate=checks,
                     decision='stop' if blockers else 'keep-frozen-reward',
                     rationale='No training reward changes after opening the development results.',
                     next_test='Retest failures with the same authority and fresh openings before changing reward.',
                     results=digest(rows))
        write(root/'review.json.gz', audit)
        return audit

    def update(self, step):
        self.freeze()
        require(type(step) is int and 1 <= step <= self.p['policy']['updates'], 'unplanned update')
        root = self._round(step)
        imitation = read(self.home/'imitation.json.gz')
        previous = None
        if step > 1:
            prev = self._round(step-1)
            audit = read(prev/'reward-review'/'review.json.gz')
            previous = read(prev/'fit'/'final.json.gz')
            require(not audit['hold'] and audit['candidate'] == digest(previous['model']),
                    'previous update held or changed')
        initial = previous['model'] if previous else imitation
        actors = dict(behavior=initial)
        opponents = self.study.policy_opponents(step)
        if 'imitation' in opponents:
            actors['imitation'] = imitation
        if 'historical' in opponents:
            actors['historical'] = read(self._round(step-2)/'fit'/'final.json.gz')['model']
        pool = self.study.pool(actors)
        jobs = self.study.policy_jobs(step)
        opts = self.p['settings']
        rows = self._record(root, pool, jobs, tasks=('ppo',), stream=step, lam=opts['lam'], gamma=opts['gamma'])
        ds = shards.build(root, 'ppo', rows, reference=self.study.reference, engine=pool.engine,
                          split='train', salt=self.p['salt'], behavior=digest(initial))
        result = self._fit(root/'fit', ds, step=step, initial=initial, previous=previous)
        return self._review_policy(step, initial, result)

    def optimize(self):
        """Resume all scheduled updates until a hard stop or the fixed budget."""
        audits = []
        for step in range(1, self.p['policy']['updates']+1):
            path = self._round(step)/'reward-review'/'review.json.gz'
            evidence = read(path) if path.exists() else self.update(step)
            audits.append(dict(step=step, candidate=evidence['candidate'], hold=evidence['hold'],
                               investigate=evidence['investigate']))
            if evidence['hold']:
                break
        return audits

    def _candidate(self):
        step = self.p['policy']['updates']
        path = self._round(step)
        result = read(path/'fit'/'final.json.gz')
        review = read(path/'reward-review'/'review.json.gz')
        require(result['finished'] and not review['hold'] and digest(result['model']) == review['candidate'],
                'held or incomplete candidate')
        return result['model']

    def assess(self):
        self.freeze()
        model = self._candidate()
        root = self.home/'validation'
        # Reserve a single nomination before revealing final outcomes.
        write(root/'nomination.json.gz', dict(study=self.study.id, model=digest(model),
                                             opens=self.study.seeds['test']))
        self._reference('test')
        return self._assess(model, 'test', root/'held.json.gz')

    def challenge(self):
        self.freeze()
        root = self.home/'validation'
        model = self._candidate()
        held = read(root/'held.json.gz')
        require(held['model'] == digest(model) and held['split'] == 'test', 'wrong assessment')
        evidence = read(self.home/'qualification'/'review.json.gz')
        require(evidence['schedule'] == digest(self.study.qualification_jobs()) and
                evidence['engine'] == self.study.engine, 'different qualification schedule')
        missing = [r for r in evidence['records'] if not r['strong']]
        if missing or not evidence['records']:
            return dict(eligible=False, reasons=['unqualified-opponent'],
                        missing=[dict(name=r['name'], case=r['case'], anchor=r['anchor']) for r in missing])
        if not held['value']['beats_both'] or held['value']['scores']['v']['win_ece'] > self.p['max_ece']:
            return dict(eligible=False, reasons=['reference-calibration'])
        pool = self.study.pool(dict(candidate=model, imitation=read(self.home/'imitation.json.gz')))
        jobs = self.study.league_jobs()
        results = self._record(root/'league', pool, jobs)
        review = league.review(pool, jobs, results, candidate='candidate', controls=self.study.controls(),
                               qualification=evidence, limits=self.study.limits)
        write(root/'league'/'review.json.gz', review)
        gate = readiness(model, review, held, max_ece=self.p['max_ece'],
                         min_families=self.study.limits.min_families)
        write(root/'gate.json.gz', gate)
        return gate

    def promote(self, reason):
        """Explicit simulator-only change. Never called automatically by training."""
        self.freeze()
        root = self.home/'validation'
        review = read(root/'league'/'review.json.gz')
        gate = read(root/'gate.json.gz')
        held = read(root/'held.json.gz')
        model = self._candidate()
        require(gate['eligible'] and gate['league'] == digest(review)
                and gate['assessment'] == digest(held) and gate['model'] == digest(model),
                'held or changed release evidence')
        require(review['schedule'] == digest(self.study.league_jobs())
                and review['results'] == digest(read(root/'league'/'results.json.gz')),
                'different tournament artifacts')
        return self.registry.promote(model, review, held, expected=self.study.incumbent,
                                     reason=reason, max_ece=self.p['max_ece'],
                                     min_families=self.study.limits.min_families)

    def cycle(self):
        counts = self.reference()
        # Keep the final partitions closed if there is no causal support.
        if any(not counts[group][k]['samples'] for group in ('train', 'dev')
               for k in ('clone', 'value', 'q')):
            return dict(eligible=False, reasons=['missing-training-or-dev-labels'], counts=counts)
        self.fit_heads()
        updates = self.optimize()
        if updates[-1]['hold']:
            return dict(eligible=False, reasons=updates[-1]['hold'])
        evidence = self.qualify()
        if not all(r['strong'] for r in evidence['records']):
            return dict(eligible=False, reasons=['unqualified-opponent'])
        self.assess()
        return self.challenge()
