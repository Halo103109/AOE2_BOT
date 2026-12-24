"""Explicit offline stages. A plan/status request never starts data collection or fitting."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import archive, data, evaluation, games, guards, integrity, league, policy_baseline, shards, value_strata
from .archive import read, write
from .branches import q_support
from .protocol import digest, fingerprint, require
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
        self._registered('freeze')
        write(self.home/'protocol.json.gz', self.study.frozen)
        # Shared across versions using this data directory. An old test seed
        # cannot be re-salted into training or silently reused for a new test.
        for seeds in self.study.seeds.values():
            for seed in seeds:
                split = partition(games.family(seed), self.p['salt'])
                record = dict(seed=seed, split=split, test_owner=self.study.id if split == 'test' else None)
                write(self.base/'openings'/f'{seed}.json.gz', record)

    def _registered(self, stage, heads=()):
        """A preregistered formal study needs its registration here, whichever command or caller asks."""
        from training.open_data import gate     # it reads finished studies with this package
        gate.permit(self, stage, heads)

    def _permit(self, stage, heads=()):
        require(self.p.get('purpose') is None or stage == 'reference',
                'a reference pilot collects train, dev and calibration only. It cannot fit, qualify or test')
        self._registered('fit' if stage == 'fit' else 'play', heads)

    def _record(self, root, pool, jobs, **kwargs):
        pilot = [self.home/'reference'/split for split in ('train', 'dev', 'calibration')]
        self._permit('reference' if Path(root) in pilot else 'other')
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
        if task == 'q':
            integrity.check_games(ds.index, results, integrity.menu_size(self.p))
        else:
            ends = {r['match']: (r['subject']['target'], r.get('ending')) for r in results}
            require(all((a['target'], a.get('ending')) == ends[a['match']] for a in ds['audits']),
                    'trajectory label or terminal cause differs from its game')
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

    def _reference_games(self, split, **scope):
        """Play or resume reference games. preview and select cover a part of the schedule."""
        opts = self.p['settings']
        return self._record(self.home/'reference'/split, self.study.pool(), self.study.reference_jobs(split),
                            tasks=('value',) if split == 'calibration' else ('value', 'clone', 'q'),
                            probes=opts['probes'], alternatives=opts['alternatives'],
                            screen_probe=opts.get('screen_probe', False), **scope)

    def _reference(self, split, *, preview=False):
        root = self.home/'reference'/split
        tasks = ('value',) if split == 'calibration' else ('value', 'clone', 'q')
        summaries = self._reference_games(split, preview=preview)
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
        self._permit('fit', (ds['task'],))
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
        from .learner import InsufficientSupport, prepare, support_q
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
            if task == 'q':
                support_q(stats, ds['split'], self._settings(task))
            if not stats['samples']:
                raise InsufficientSupport('no labeled rows in '+ds['split'])
            if task != 'clone' and stats['censored'] > self._settings(task).max_censored*stats['episodes']:
                raise InsufficientSupport('insufficient terminal coverage in '+ds['split'])
        data.compatible(*groups)
        if task == 'q':
            self._separate(train, dev)
        prepare(train, self._settings(task))
        return groups

    @staticmethod
    def _separate(*sets):
        integrity.separate(*((ds.index, integrity.recorded_games(ds)) for ds in sets))

    def _separate_final(self, test):
        """Every pair of partitions, once the final stage has opened the test data."""
        self._separate(self._dataset('train', 'q'), self._dataset('dev', 'q'), test)

    def _q_support(self):
        """A published Q head is reused only while its recorded data still qualifies."""
        from .learner import support_q
        train, dev = (self._dataset(split, 'q') for split in ('train', 'dev'))
        for ds in (train, dev):
            support_q(q_support(ds.index), ds['split'], self._settings('q'))
        self._separate(train, dev)
        root = self.home/'heads'/'q'
        final, model, report = (read(root/f'{n}.json.gz') for n in ('final', 'model', 'assessment'))
        require(final['finished'] is True and final['plan']['data'] == shards.dataset_id(train)
                and digest(final['model']) == digest(model) == report['model']
                and report['dataset'] == shards.dataset_id(dev), 'Q head from other data')

    def _held(self, model):
        """The final assessment, while the Q data it describes is still complete."""
        held = read(self.home/'validation'/'held.json.gz')
        require(held['model'] == digest(model) and held['split'] == 'test', 'wrong assessment')
        ds = self._dataset('test', 'q')
        counts = q_support(ds.index)
        require(held['q']['dataset'] == shards.dataset_id(ds)
                and {k: held['q']['counts'].get(k) for k in counts} == counts, 'assessment of other Q data')
        self._separate_final(ds)
        return held

    def _value_artifacts(self, root, raw, train, calibration):
        """Reuse the exact frozen CPU prior after a cross-machine resume."""
        prior, scale = root/'baselines.json.gz', root/'calibration.json.gz'
        if not prior.exists():
            write(prior, evaluation.baselines(train))
        ref = read(prior)
        require(ref['train'] == shards.dataset_id(train) and ref['reference'] == self.study.reference,
                'wrong prior')
        cached = scale.exists()
        if not cached:
            _, record = evaluation.calibrate(raw, calibration)
            write(scale, record)
        record = read(scale)
        require(record['original'] == digest(raw) and record['set'] == shards.dataset_id(calibration)
                and record['temperature'] in evaluation.TEMPERATURES, 'wrong temperature provenance')
        if cached:
            # Old frozen records may predate the distribution validity check.
            # Verify just the raw and selected temperatures, never fit again.
            evaluation.check_cached_temperature(raw, calibration, record['temperature'])
        return dict(raw, temperature=record['temperature']), ref

    def _fit_head(self, task, groups):
        root = self.home/'heads'/task
        train, dev, *extra = groups
        gate_path = root/'gate.json.gz'
        if task == 'clone' and (gate_path.exists() or gate_path.is_symlink()):
            # The gate is the LAST publication marker. Its presence (even
            # a broken link or corrupt record) means this is not a first
            # fit. Audit every bound prerequisite before any fit or write.
            gate, source, report, controls = self._clone_publication(dev)
            require(train['task'] == dev['task'] == 'clone' and train['split'] == 'train'
                    and dev['split'] == 'dev', 'wrong published clone partitions')
            data.compatible(train, dev)
            if controls is not None:
                policy_baseline.verify_source(controls, train, source)
            self._verify_published_clone_fit(root, train, source)
            reasons = guards.imitation(report, screen=self.p['settings'].get('screen_probe', False))
            require(gate == dict(model=digest(source), assessment=digest(report), hold=reasons),
                    'mismatched published clone gate')
            return gate['model']  # strictly read-only resume; restore missing original bytes first
        model = self._fit(root, train)['model']
        if task == 'value':
            model, prior = self._value_artifacts(root, model, train, extra[0])
        key = write(root/'model.json.gz', model)
        path = root/'assessment.json.gz'
        if not path.exists():
            controls = self._policy_controls(train, model) if task == 'clone' else None
            if task == 'value':
                report = self._value_report(model, dev, prior)
            elif task == 'q':
                report = evaluation.q_report(model, dev, draws=self.study.limits.draws)
            else:
                report = evaluation.policy_report(model, dev, controls=controls)
            write(path, dict(report, model=key, dataset=shards.dataset_id(dev)))
        report = read(path)
        require(report['model'] == key and report['dataset'] == shards.dataset_id(dev),
                'mismatched development assessment')
        if task == 'clone':
            # Once an assessment binds a control file, resuming may verify
            # it but must never reconstruct a lost published artifact.
            controls = self._bound_policy_controls(root, report)
            if controls is not None:
                policy_baseline.verify_source(controls, train, model)
            reasons = guards.imitation(report, screen=self.p['settings'].get('screen_probe', False))
            write(root/'gate.json.gz', dict(model=key, assessment=digest(report), hold=reasons))
        return key

    def _policy_controls(self, train, model):
        # Immutable, independently reproducible from the training rows and
        # source clone only. Never use held observations to choose a control.
        path = self.home/'heads'/'clone'/'menu-controls.json.gz'
        expected = policy_baseline.freeze(train, model)
        write(path, expected)
        return read(path, digest(expected))

    def _verify_published_clone_fit(self, root, train, source):
        from .learner import verify_completed_clone
        final = read(self._ordinary_policy_file(root, 'final.json.gz',
                                                'missing or non-ordinary published final fit'))
        # Use the same latest checkpoint selection as _fit. A published
        # gate cannot authorize continuing an incomplete fit or rebuilding
        # its absent final/checkpoint. The completed clone uses all epochs.
        snapshots = sorted(root.glob('epoch-*.json.gz'))
        require(snapshots, 'missing published clone checkpoint')
        cfg = self._settings('clone')
        latest = snapshots[-1].name
        require(latest == f'epoch-{cfg.epochs:06}.json.gz', 'wrong published clone checkpoint epoch')
        resume = read(self._ordinary_policy_file(root, latest,
                                                'missing or non-ordinary published checkpoint'))
        verify_completed_clone(train, cfg, final, resume, source)

    @staticmethod
    def _ordinary_policy_file(root, name, message):
        path = root/name
        require(not path.is_symlink() and path.is_file()
                and path.resolve() == root.resolve()/name, message)
        return path

    @classmethod
    def _bound_policy_controls(cls, root, assessment):
        # Only an authenticated OLD assessment that lacks the entire proof
        # field can say it never published a control. Missing bytes are not
        # equivalent to an old assessment, and a malformed proof is fatal.
        require(isinstance(assessment, dict), 'invalid clone assessment')
        if 'menu_comparison' not in assessment:
            return None
        proof = assessment['menu_comparison']
        require(isinstance(proof, dict) and fingerprint(proof.get('artifact')),
                'missing policy control lineage')
        path = cls._ordinary_policy_file(root, 'menu-controls.json.gz',
                                         'missing or non-ordinary frozen policy controls')
        return read(path, proof['artifact'])

    def _clone_publication(self, held):
        """Read a complete gate-bound clone publication, never repair it."""
        root = self.home/'heads'/'clone'
        require(root.resolve() == self.home.resolve()/'heads'/'clone', 'different clone directory')
        def published(name, expected=None):
            path = self._ordinary_policy_file(root, name, 'missing or non-ordinary clone '+name)
            return read(path, expected)
        gate = published('gate.json.gz')
        require(isinstance(gate, dict) and fingerprint(gate.get('model'))
                and fingerprint(gate.get('assessment')), 'invalid clone publication lineage')
        source = published('model.json.gz', gate['model'])
        assessment = published('assessment.json.gz', gate['assessment'])
        require(isinstance(source, dict) and source.get('phases') == ['clone']
                and source.get('reference') == held['reference']
                and isinstance(assessment, dict) and assessment.get('model') == gate['model']
                and fingerprint(assessment.get('dataset')), 'wrong clone assessment')
        # A clone assessment fixes the development dataset, not a later
        # replacement that happens to share the same reference/population.
        if held['split'] == 'dev':
            require(assessment['dataset'] == shards.dataset_id(held),
                    'mismatched development assessment')
        controls = self._bound_policy_controls(root, assessment)
        return gate, source, assessment, controls

    def _published_policy_controls(self, held):
        _, source, _, controls = self._clone_publication(held)
        if controls is None:
            return None
        train = self._dataset('train', 'clone')
        data.compatible(train, held)
        policy_baseline.verify_source(controls, train, source)
        return controls

    def fit_heads(self, *, tasks=('clone', 'value', 'q'), parallel=3):
        """Independent stages share a CUDA runtime. Insufficient evidence is local to a head."""
        self._permit('fit', tasks)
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
        files = [self.home/'heads'/k/'model.json.gz' for k in ('clone', 'value', 'q')]
        complete = all(p.is_file() and (p.parent/'assessment.json.gz').is_file() for p in files)
        if complete and 'q' not in keys and 'q' not in holds:
            try:
                self._q_support()
            except InsufficientSupport as exc:
                holds['q'] = str(exc)
        if holds:
            keys['held'] = holds
        if complete and 'q' not in holds:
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
        if split == 'test':
            self._separate_final(sets['q'])
        else:
            self._separate(self._dataset('train', 'q'), sets['q'])
        baseline = read(self.home/'heads'/'value'/'baselines.json.gz')
        require(baseline['train'] == shards.dataset_id(self._dataset('train', 'value')), 'wrong prior')
        controls = self._published_policy_controls(sets['clone'])
        report = dict(schema='ab.loop.assess.v1', model=digest(model), reference=self.study.reference,
                      population=self.study.population(split),
                      engine=self.study.engine, split=split,
                      openings=sorted(games.family(s) for s in self.study.seeds[split]),
                      clone=evaluation.policy_report(model, sets['clone'], controls=controls),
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
        self._q_support()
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
        held = self._held(model)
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
        model = self._candidate()
        held = self._held(model)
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
        self._permit('cycle')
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
