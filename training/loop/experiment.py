"""Explicit offline stages. A plan/status request never starts data collection or fitting."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import archive, data, evaluation, games, guards, league, shards, value_strata
from .archive import read, write
from .protocol import digest, require
from .registry import Registry, readiness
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
        parent = self.home/'reference'/split
        ds = shards.open_index(parent/'datasets'/task)
        results = read(parent/'results.json.gz', ds.index['results'])
        require(ds['reference'] == self.study.reference and ds['engine'] == self.study.engine
                and ds['salt'] == self.p['salt'] and ds['task'] == task and ds['split'] == split,
                'unexpected data reference')
        league.verify(self.study.pool(), self.study.reference_jobs(split), results)
        expected = {r['match']: (r['job']['family'], r['job']['seed'], r['source']) for r in results}
        parts = ds.index['chunks'] + ds.index['untriggered']
        require(len(parts) == len(expected) and (task == 'q' or not ds.index['untriggered'])
                and {c['match']: (c['family'], c['seed'], c['source']) for c in parts} == expected,
                'incomplete reference data')
        return ds

    def _value_report(self, model, ds, prior):
        """Name diagnostic groups from the recordings behind this already opened partition."""
        require(ds['task'] == 'value' and ds['split'] in ('dev', 'test'), 'only held V data')
        try:
            pool, jobs = self.study.pool(), self.study.reference_jobs(ds['split'])
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            proof = value_strata.unavailable(ds, 'unverified-study-schedule')
        else:
            proof = value_strata.verify_archive(ds, self.home/'reference'/ds['split'], pool=pool, jobs=jobs)
        return evaluation.value_report(model, ds, prior, draws=self.study.limits.draws,
                                       games=proof, known=self.p['known'])

    def _qualified(self):
        home = self.home/'qualification'
        evidence = read(home/'review.json.gz')
        return league.verify_qualification(self.study.pool(), self.study.qualification_jobs(),
                read(home/'results.json.gz', evidence['results']), evidence, self.study.limits)

    def preview(self):
        """Process only the first training family, keeping every mirror and opponent."""
        self.freeze()
        results = self._reference('train', preview=True)
        return dict(study=self.study.id, scope='first-training-family', games=[
            dict(opponent=s['job']['opponent'], reverse=s['job']['reverse'],
                 seconds=s['seconds'], target=s['subject']['target'], changes=s['subject']['changes'],
                 response=s['subject']['screen_response'], probes=s['probes'], match=s['match'])
            for s in results])

    def _reference(self, split, *, preview=False):
        root = self.home/'reference'/split
        tasks = ('value',) if split == 'calibration' else ('value', 'clone', 'q')
        opts = self.p['settings']
        jobs = self.study.reference_jobs(split)
        summaries = self._record(root, self.study.pool(), jobs, tasks=tasks, preview=preview,
                                 probes=opts['probes'], alternatives=opts['alternatives'],
                                 screen_probe=opts.get('screen_probe', False))
        if preview:
            return summaries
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
        from .learner import InsufficientSupport, fit
        cfg = self._settings(ds['task'], step)
        offsets = None
        if ds['task'] == 'ppo':
            from . import strata
            results = read(self._round(step)/'results.json.gz', ds.index['results'])
            report = strata.report(results)
            first = step == 1 and self.p['settings']['lam'] == self.p['settings']['gamma'] == 1
            if first and not report['hold']:
                offsets = strata.offsets(results)
            if report['hold']:
                raise InsufficientSupport(','.join(report['hold']))
        snapshots = sorted(root.glob('epoch-*.json.gz'))
        resume = read(snapshots[-1]) if snapshots else None

        def checkpoint(state):
            write(root/f'epoch-{state["epoch"]:06}.json.gz', state)
            if self.progress:
                self.progress(dict(stage=ds['task'], iteration=step, **state['curve'][-1]))
        result = fit(ds, cfg, initial=initial, previous=previous, resume=resume, checkpoint=checkpoint,
                     offsets=offsets)
        if ds['task'] == 'ppo':
            write(root/'strata.json.gz', dict(report, results=ds.index['results'],
                    adjustment='other-families-rms' if offsets else 'ordinary-gae',
                    offsets=digest(offsets) if offsets else None))
        write(root/'final.json.gz', result)
        return result

    def _head_data(self, task):
        """Corruption or leakage is fatal. A correctly empty branch study holds only Q."""
        from .learner import InsufficientSupport, prepare
        train, dev = (self._dataset(s, task) for s in ('train', 'dev'))
        groups = [train, dev]
        if task == 'value':
            groups.append(self._dataset('calibration', task))
        for ds in groups:
            if not ds.index['chunks']:
                require(task == 'q' and ds.index['untriggered'], 'missing head data')
                raise InsufficientSupport('no intervention opportunities in '+ds['split'])
            stats = data.validate(ds)
            expected = 'sim-branch' if task == 'q' else 'sim'
            require(stats['source'] == expected, 'need simulator observations')
            if not stats['samples']:
                raise InsufficientSupport('no labeled rows in '+ds['split'])
            if task != 'clone' and stats['censored'] > self._settings(task).max_censored*stats['episodes']:
                raise InsufficientSupport('insufficient terminal coverage in '+ds['split'])
        data.compatible(*groups)
        prepare(train, self._settings(task))
        return groups

    def _value_artifacts(self, root, raw, train, calibration):
        """Reuse the exact frozen CPU prior after a cross-machine resume."""
        prior, scale = root/'baselines.json.gz', root/'calibration.json.gz'
        if not prior.exists():
            write(prior, evaluation.baselines(train))
        ref = read(prior)
        require(ref['train'] == shards.dataset_id(train) and ref['reference'] == self.study.reference,
                'wrong prior')
        if not scale.exists():
            _, record = evaluation.calibrate(raw, calibration)
            write(scale, record)
        record = read(scale)
        require(record['original'] == digest(raw) and record['set'] == shards.dataset_id(calibration)
                and record['temperature'] in evaluation.TEMPERATURES, 'wrong temperature provenance')
        return dict(raw, temperature=record['temperature']), ref

    def _fit_head(self, task, groups):
        root = self.home/'heads'/task
        train, dev, *extra = groups
        model = self._fit(root, train)['model']
        if task == 'value':
            model, prior = self._value_artifacts(root, model, train, extra[0])
        key = write(root/'model.json.gz', model)
        path = root/'assessment.json.gz'
        if not path.exists():
            if task == 'value':
                report = self._value_report(model, dev, prior)
            elif task == 'q':
                report = evaluation.q_report(model, dev, draws=self.study.limits.draws)
            else:
                report = evaluation.policy_report(model, dev)
            write(path, dict(report, model=key, dataset=shards.dataset_id(dev)))
        report = read(path)
        require(report['model'] == key and report['dataset'] == shards.dataset_id(dev),
                'mismatched development assessment')
        if task == 'clone':
            reasons = guards.imitation(report, screen=self.p['settings'].get('screen_probe', False))
            write(root/'gate.json.gz', dict(model=key, assessment=digest(report), hold=reasons))
        return key

    def fit_heads(self, *, tasks=('clone', 'value', 'q'), parallel=3):
        """Independent stages share a CUDA runtime. Insufficient evidence is local to a head."""
        self.freeze()
        require(tasks and set(tasks) <= {'clone', 'value', 'q'} and len(set(tasks)) == len(tasks)
                and type(parallel) is int and 1 <= parallel <= 3, 'invalid model tasks')
        import torch
        from .learner import InsufficientSupport, combine
        if self.p['learner']['device'] == 'cuda':
            require(torch.cuda.is_available(), 'requested CUDA device unavailable')
            torch.cuda.init()
        sources, holds = {}, {}
        for task in tasks:
            try:
                sources[task] = self._head_data(task)
            except InsufficientSupport as exc:
                holds[task] = str(exc)
                write(self.home/'heads'/task/'support.json.gz', dict(task=task, hold=str(exc)))
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = {k: executor.submit(self._fit_head, k, v) for k, v in sources.items()}
            keys = {k: f.result() for k, f in futures.items()}
        if 'clone' in keys:
            reasons = read(self.home/'heads'/'clone'/'gate.json.gz')['hold']
            if reasons:
                holds['policy'] = reasons
        if holds:
            keys['held'] = holds
        files = [self.home/'heads'/k/'model.json.gz' for k in ('clone', 'value', 'q')]
        if all(p.is_file() and (p.parent/'assessment.json.gz').is_file() for p in files):
            merged = combine(*(read(path) for path in files))
            keys['imitation'] = write(self.home/'imitation.json.gz', merged)
            self._assess(merged, 'dev', self.home/'heads'/'assessment.json.gz')
        return keys

    def _imitation_policy(self):
        root = self.home/'heads'/'clone'
        gate = read(root/'gate.json.gz')
        model = read(root/'model.json.gz', gate['model'])
        report = read(root/'assessment.json.gz', gate['assessment'])
        require(report['model'] == gate['model'] and model['reference'] == self.study.reference
                and model['phases'] == ['clone']
                and report['dataset'] == shards.dataset_id(self._dataset('dev', 'clone')),
                'wrong imitation lineage')
        require(not gate['hold'] and not guards.imitation(report, screen=self.p['settings'].get('screen_probe', False)),
                'imitation held on development openings')
        return model

    def _assess(self, model, split, path):
        sets = {k: self._dataset(split, k) for k in ('clone', 'value', 'q')}
        data.compatible(*sets.values())
        for ds in sets.values():
            require(ds['reference'] == self.study.reference and ds['engine'] == self.study.engine,
                    'unexpected data reference')
        baseline = read(self.home/'heads'/'value'/'baselines.json.gz')
        require(baseline['train'] == shards.dataset_id(self._dataset('train', 'value')), 'wrong prior')
        report = dict(schema='ab.loop.assess.v1', model=digest(model), reference=self.study.reference,
                      population=self.study.population(split),
                      engine=self.study.engine, split=split,
                      openings=sorted(games.family(s) for s in self.study.seeds[split]),
                      clone=evaluation.policy_report(model, sets['clone']),
                      q=evaluation.q_report(model, sets['q'], draws=self.study.limits.draws),
                      value=self._value_report(model, sets['value'], baseline))
        write(path, report)
        return report

    def _round(self, step):
        return self.home/'policy'/f'update-{step:05}'

    def _review_policy(self, step, initial, result):
        """After *every* update run a paired, fresh development audit, including failed updates."""
        root = self._round(step)/'reward-review'
        actors = dict(behavior=initial, candidate=result['model'])
        if step > 1:
            actors['imitation'] = self._imitation_policy()
        pool = self.study.pool(actors)
        jobs = self.study.audit_jobs(step)
        rows = self._record(root, pool, jobs)
        audit = guards.policy(step, pool, jobs, rows, initial, result, self.study.limits,
                              tactics=self.p['settings']['tactics'], rule=self.study.rule)
        write(root/'review.json.gz', audit)
        return audit

    def update(self, step):
        from . import stages
        stages.sample(self, step)
        stages.fit_policy(self, step)
        return stages.audit(self, step)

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
        from .learner import combine
        return combine(result['model'], *(read(self.home/'heads'/task/'model.json.gz')
                                         for task in ('value', 'q')))

    def assess(self):
        self.freeze()
        evidence = self._qualified()
        require(evidence['records'] and all(r['strong'] for r in evidence['records']),
                'unqualified opponents cannot open final assessment')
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
        evidence = self._qualified()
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
        evidence = self._qualified()
        require(evidence['records'] and all(r['strong'] for r in evidence['records']),
                'unqualified opponents cannot support promotion')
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
        if counts['train']['clone'].get('source') != 'sim':
            return dict(eligible=False, reasons=['no-simulation-data'], counts=counts)
        heads = self.fit_heads()
        held = heads.get('held', {})
        if 'clone' in held or 'policy' in held:
            return dict(eligible=False, reasons=['imitation-not-ready'], heads=heads)
        updates = self.optimize()
        if updates[-1]['hold']:
            return dict(eligible=False, reasons=updates[-1]['hold'])
        if 'imitation' not in heads:
            return dict(eligible=False, reasons=['incomplete-heads'], heads=heads)
        evidence = self.qualify()
        if not all(r['strong'] for r in evidence['records']):
            return dict(eligible=False, reasons=['unqualified-opponent'])
        self.assess()
        return self.challenge()
