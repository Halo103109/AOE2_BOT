"""Independent standard-land G host. CLI plans only. No policy, reward or promotion output."""
from __future__ import annotations

from pathlib import Path

from pi_match import contract as match
from pi_match.runtime import _safe_path
from pi_parallel.runner import Budget, Limits
from pi_parallel.store import _locked
from pi_ppo import parents
from training.loop import archive, games, pool
from training.loop.protocol import digest, fingerprint, require
from training.referee_data import replay, schema
from training.referee_value import store, study

from . import collect, evidence, g_archive, g_data, g_study, opponents, plan, publication, referee
from . import standard, standard_domain, terminal
from .g_archive import INDEX, SCHEDULE

SCHEMA = 'ab.four-net.g-standard.v1'
MEASUREMENT = SCHEMA+'/measurement-1'


def _versions(entries, job):
    result = []
    for name in job['actors']:
        entry = entries[name]
        controller = entry['controller']
        if job['stage'] == 'ppo' and name == 'behavior':
            controller = dict(controller, sample=True, stream=1)
        result.append(dict(type=controller['kind'], version=replay.controller_version(controller, entry['strategy'])))
    return result


def register(config):
    """Pin the original PPO jobs by job digest -> independently accepted summary digest."""
    require(set(config) == {'land', 'manifest', 'binding', 'candidate', 'parents', 'families', 'fit'},
            'unknown standard G registration')
    land = standard.registration(config['land'])
    require(not land['missing'] and land['mode'] == 'ppo-research' and land['stage'] == 'official',
            'incomplete official standard registration')
    warm, key, binding = config['land']['heads']['pi'], config['candidate'], config['binding']
    pins = [warm, key, binding, config['manifest']]
    require(all(map(fingerprint, pins)) and len(set(pins)) == len(pins)
            and not set(pins).intersection(match.MODELS.values()), 'invalid standard identities')
    # Study and reference do not depend on the PPO runtime budget.
    base = standard_domain.protocol(land, dict(official=binding), device='cpu', workers=1, batch=128)
    require(all(base[k] == config['land'][k] for k in ('study', 'reference')), 'wrong standard study or reference')
    sizes = config['families']
    require(set(sizes) == {'calibration', 'test'} and all(type(n) is int and 2 <= n <= len(base['seeds'][s])
            for s, n in sizes.items()), 'invalid standard G split budget')
    previous = base['jobs']
    source = config['parents']
    require(set(source) == {digest(j) for jobs in previous.values() for j in jobs}
            and all(map(fingerprint, source.values())) and len(set(source.values())) == len(source),
            'need distinct approvals for all original train/dev parents')
    jobs = {s: list(rows) for s, rows in previous.items()}
    # Original training used a sampled actor. Both greedy versions seen on dev
    # need their own training support. Stay in the SAME train families.
    for i, parent in enumerate(previous['train']):
        who = 'behavior' if i % 2 == 0 else 'candidate'
        jobs['train'].extend(games.schedule(base['cases'], [parent['seed']], [who], ['official'],
                                            salt=base['salt'], split='train', stage='g-measure',
                                            mirrors=(not parent['reverse'],)))
    for split in ('calibration', 'test'):
        jobs[split] = list(games.schedule(base['cases'], base['seeds'][split][:sizes[split]],
                                         ['candidate'], ['official'], salt=base['salt'], split=split,
                                         stage='g-measure'))
    authority = {k: base['settings'][k] for k in ('scope', 'reserve', 'tactics', 'siege')}
    entries = {name: pool.entry('learned', 'checkpoint', pool.builtin()['base']['strategy'], sha256=sha,
                                **authority) for name, sha in (('behavior', warm), ('candidate', key))}
    entries['official'] = pool.entry('official', 'verified-script', sha256=binding)
    gaps = dict(replay=dict(train=len(previous['train']), dev=len(previous['dev'])),
                new=dict(train=len(jobs['train'])-len(previous['train']), calibration=len(jobs['calibration'])),
                after_freeze=dict(test=len(jobs['test'])))
    return dict(schema=SCHEMA, measurement=MEASUREMENT, config=dict(config, transfer=None), gaps=gaps,
                **{k: base[k] for k in ('engine', 'simulator', 'study', 'reference', 'profile', 'domain',
                                         'settings', 'salt', 'cases', 'strict_percent', 'bot')},
                jobs=jobs, entries=entries, controllers=_versions(entries, jobs['test'][0]),
                versions={digest(j): _versions(entries, j) for rows in jobs.values() for j in rows},
                windows=list(schema.WINDOWS_S), features=schema.FEATURE_SCHEMA, gates=study.load_plan(),
                learner=g_data.fit_settings(config['fit']),
                code=dict(reader=store.code_id(), adapter=base['bot']['adapter'],
                          trends=pool._tree(plan.ROOT/'referee_trends')), **g_data.FLAGS)


def _preflight(spec, entries, jobs):
    vocab = dict(spec['vocab']['own'])
    require(jobs and all(j['actors'] == ['candidate', 'official'] and j['seat'] == 1
                         and j['against'] == 2 and j['split'] == 'test' for j in jobs), 'wrong standard G seats')
    for name in ('candidate', 'official'):
        for field, value in referee.controller(entries[name]).items():
            require(value in vocab['controller.'+field], 'G unsupported before dispatch: '+name+'/'+field)


def bind(config, registration, paths, candidate, *, device='cpu', batch=128, workers=1, input_roots=()):
    """Authorized host entry. Only standard.load may bind the live SIM, script and approved warm model."""
    p = register(config)
    require(digest(p) == registration, 'standard G registration mismatch')
    paths = {k: _safe_path(v) for k, v in paths.items()}
    ex = standard.load(config['land'], paths, device=device, workers=workers, batch=batch)
    return Adapter(p, registration, ex, candidate, (*paths.values(), *g_archive.roots(input_roots)))


class Adapter:
    """Single-process capture with the actual approved policies. No G model enters play()."""
    def __init__(self, p, registration, ex, candidate, inputs):
        c = p['config']
        require(digest(p) == registration and digest(ex.p) == c['manifest']
                and ex.heads == (None, None, None) and ex.history is None
                and ex.p['requested'] == c['land'] and ex.p['bindings'] == dict(official=c['binding'])
                and not ex.p['bot']['dirty'] and all(digest(ex.p[k]) == digest(p[k]) for k in
                    ('domain', 'cases', 'profile', 'study', 'reference', 'engine', 'simulator', 'salt', 'settings', 'bot'))
                and ex.study.id == p['study'] and ex.study.reference == p['reference']
                and ex.study.engine == p['engine']
                and match.ordered_profile(ex.study.rules, ex.study.book) == p['profile'],
                'incompatible standard manifest or profile')
        require(digest(ex.warm) == ex.p['warm'] == c['land']['heads']['pi']
                and digest(candidate) == c['candidate'] and candidate['reference'] == ex.warm['reference'] == p['reference']
                and set(candidate['phases']) == {'clone', 'ppo'} and ex.warm['phases'] == ['clone'],
                'wrong frozen standard weights')
        host = ex.hosts['official']
        require(isinstance(host.factory, opponents.Factory) and host.factory.path is not None
                and digest(host.factory.identity) == digest(host.receipt['identity']) == c['binding']
                and digest(host.receipt) == c['land']['hosts']['official'], 'wrong standard script')
        host.verify(c['binding'], p['engine'], standard.SCOPE, {c['land']['hosts']['official']})
        self.p, self.key = p, registration
        self.script = _safe_path(host.factory.path)
        self.inputs = (*g_archive.roots(inputs), self.script)
        self.temperatures = dict(behavior=ex.warm['temperature'], candidate=candidate['temperature'])
        self.options = g_data._options(p, ex.study.rules, ex.study.book)
        self.sample = ex.actors(behavior=ex.warm)
        self.greedy = ex.actors(behavior=ex.warm, candidate=candidate)
        self._check()

    def _check(self):
        p, c = self.p, self.p['config']
        rules, book = self.options['rules'], self.options['book']
        require(digest(p) == self.key and match.ordered_profile(rules, book) == p['profile']
                and digest(self.options) == digest(g_data._options(p, rules, book)),
                'changed standard G registration or profile')
        for actors, names in ((self.sample, ('behavior',)), (self.greedy, ('behavior', 'candidate'))):
            expected = {name: p['entries'][name] for name in (*names, 'official')}
            identity = dict(entries=expected, engine=p['engine'], receipts={c['binding']: c['land']['hosts']['official']})
            host = actors.hosts[c['binding']]
            require(actors.engine == p['engine'] and digest(actors.entries) == digest(expected)
                    and actors.identity == digest(identity)
                    and digest(host.receipt) == c['land']['hosts']['official']
                    and isinstance(host.factory, opponents.Factory) and _safe_path(host.factory.path) == self.script
                    and digest(host.factory.identity) == c['binding'],
                    'changed standard G participants')
            for name in names:
                key = expected[name]['controller']['sha256']
                model = actors.models[key]
                require(isinstance(model, evidence.Policy) and model.sha256 == key and not model.net.training
                        and digest(model.net.export(p['reference'], phases=model.phases,
                                                   temperature=self.temperatures[name])) == key,
                        'wrong standard G policy')

    def _settings(self, job):
        require(digest(job) in self.p['versions'] and job['family'] == games.family(job['seed']),
                'unregistered G opening or partition')
        if job['stage'] == 'ppo':
            s = self.p['settings']
            return self.sample, dict(self.options, tasks=['ppo'], stream=1, gamma=s['gamma'], lam=s['lam'])
        return self.greedy, self.options

    def _parent(self, source, job):
        """Standard replay proofs carry no frames. Check the committed originals before passive replay."""
        actors, opts = self._settings(job)
        root = source/'round'
        if job['split'] == 'dev':
            root = root/'dev'
        folder = _safe_path(parents._folder(root, actors, job, opts))
        files = g_archive.files(folder)
        require(publication.FAILURE not in files, 'failed standard G parent')
        s = archive.read(folder/'summary.json.gz', self.p['config']['parents'][digest(job)])
        require(s['artifact'] == folder.name and digest(s['job']) == digest(job), 'wrong standard parent position')
        publication.check(folder, actors, job, opts, s, self.p['config']['manifest'])
        doc = archive.read(folder/'evidence.json.gz', s['evidence'])
        recording = archive.read(folder/'recording.json.gz', s['recording'])
        evidence.check(doc, s, recording, actors, opts)
        return terminal.native(doc)['body']['tape']

    def _produce(self, job, expected):
        actors, opts = self._settings(job)
        pin = self.p['config']['parents'].get(digest(job))
        require((pin is None) == (expected is None), 'missing accepted replay tape')
        # This flag ONLY enables collect.play's passive Tap. The Runner receives
        # the unchanged case, family, salt, controllers, policy stream and clock.
        tapped = dict(job, stage='independent')
        row, doc, recording = collect.play(actors, tapped, opts, expected=expected)
        require(digest(row['job']) == digest(tapped) and row['evidence'] == digest(doc), 'wrong tapped game')
        key = parents._folder(Path('.'), actors, job, opts).name
        item = dict(schema=MEASUREMENT, registration=self.key, parent=pin,
                    summary=dict(row, artifact=key, job=job), document=doc, recording=recording)
        self._consume(job, item)
        return item

    def _consume(self, job, item):
        """Recover the exact approved summary by removing only the passive frames."""
        actors, opts = self._settings(job)
        p, key = self.p, digest(job)
        pin = p['config']['parents'].get(key)
        s, doc = item['summary'], item['document']
        require(item['schema'] == MEASUREMENT and item['registration'] == self.key and item['parent'] == pin
                and digest(s['job']) == key and s['artifact'] == parents._folder(Path('.'), actors, job, opts).name
                and s['evidence'] == digest(doc), 'foreign standard G measurement')
        native = terminal.native(doc)
        final = doc['terminal']
        parent = dict(doc, snapshot=terminal.attach(native, final, []), global_frames=[])
        original = dict(s, evidence=digest(parent))
        require(pin is None or digest(original) == pin, 'standard replay differs from accepted parent')
        evidence.check(parent, original, item['recording'], actors, opts)
        period = job['case']['game']['interval']*job['case']['game']['hz']
        steps = native['body']['tape']
        require(all(step['ticks'] == period for step in steps[:-1]) and steps[-1]['ticks'] <= period,
                'nonstandard step clock')
        g_data._frames(dict(controllers=p['versions'][key]), job, doc)
        return s, doc, g_data.record(job, final, native['body'])

    def _schedule(self, jobs, frozen):
        return dict(schema=MEASUREMENT, registration=self.key, jobs=list(map(digest, jobs)), frozen=frozen)

    def _inventory(self, root, jobs, frozen):
        files = g_archive.files(root, directories={'games'})
        if not files:
            require(not any(root.iterdir()), 'missing standard G schedule')
            return {}
        require(SCHEDULE in files and files <= {SCHEDULE, INDEX}, 'foreign standard G archive')
        schedule = self._schedule(jobs, frozen)
        archive.read(root/SCHEDULE, digest(schedule))
        folder = root/'games'
        names = g_archive.files(folder) if folder.exists() else set()
        allowed = {digest(j)+'.json.gz': j for j in jobs}
        require(names <= allowed.keys(), 'unknown standard G game')
        done = {}
        for name in sorted(names):
            job = allowed[name]
            item = archive.read(folder/name)
            self._consume(job, item)
            done[digest(job)] = digest(item)
        if INDEX in files:
            require(len(done) == len(jobs), 'incomplete standard G index')
            archive.read(root/INDEX, digest(dict(schedule=schedule, games=done)))
        return done

    def _capture(self, root, *, source=None, frozen=None, protected=(), max_new_games=0, max_replay_games=0):
        self._check()
        require(frozen is None or fingerprint(frozen), 'invalid standard G freeze')
        caps = dict(new=max_new_games, replay=max_replay_games)
        require(all(type(v) is int and v >= 0 for v in caps.values()), 'invalid G game budgets')
        jobs = g_data._jobs(self.p, frozen is not None)
        source = _safe_path(source) if source is not None else None
        inputs = (*self.inputs, *protected, *((source,) if source else ()))
        root = g_archive.destination(root, SCHEDULE, *inputs)
        done = self._inventory(root, jobs, frozen) if root.exists() else {}
        pending = [j for j in jobs if digest(j) not in done]
        reused = self.p['config']['parents']
        missing = {kind: [digest(j) for j in pending if (digest(j) in reused) == (kind == 'replay')]
                   for kind in caps}
        needed = {k: len(v) for k, v in missing.items()}
        result = dict(accepted=len(done), missing=missing, needed=needed, limits=caps, used=dict(new=0, replay=0))
        if any(needed[k] > caps[k] for k in caps):
            return dict(result, status='BLOCKED', reason='insufficient-standard-G-budget')
        pending.sort(key=lambda j: digest(j) not in reused)
        if missing['replay']:
            require(source is not None, 'missing approved standard PPO archive')
            archive.read(_safe_path(source/'pi-ppo.json.gz'), self.p['config']['manifest'])
            for job in pending:
                if digest(job) in reused:
                    self._parent(source, job)
        schedule = self._schedule(jobs, frozen)
        root = g_archive.destination(root, SCHEDULE, *inputs, create=True)
        with _locked(root, 'standard G collection busy'):
            require(self._inventory(root, jobs, frozen) == done, 'changed standard G prefix')
            if not (root/SCHEDULE).exists():
                archive.write(root/SCHEDULE, schedule)
            budget = Budget(root, Limits(workers=1))
            for job in pending:
                key = digest(job)
                kind = 'replay' if key in reused else 'new'
                tape = self._parent(source, job) if key in reused else None
                budget.room(start=True)
                result['used'][kind] += 1
                try:
                    item = self._produce(job, tape)
                except Exception as exc:
                    # A rejected play is never a completed position or a licence to retry it.
                    archive.write(root/'failure.json.gz', dict(registration=self.key, job=key, kind=kind,
                                                               used=result['used'], error=type(exc).__name__))
                    raise
                done[key] = archive.write(root/'games'/(key+'.json.gz'), item)
            index = dict(schedule=schedule, games=done)
            pin = digest(index) if (root/INDEX).exists() else archive.write(root/INDEX, index)
            archive.read(root/INDEX, pin)
            return dict(result, status='MEASURED', evidence=pin, remaining={k: caps[k]-needed[k] for k in caps})

    def collect_open(self, root, *, source=None, max_new_games=0, max_replay_games=0):
        return self._capture(root, source=source, max_new_games=max_new_games, max_replay_games=max_replay_games)

    def load(self, p, root, expected, *, frozen=None, exclude=()):
        self._check()
        require(p is self.p and fingerprint(expected), 'missing standard G evidence approval')
        root = _safe_path(root)
        jobs = g_data._jobs(p, frozen is not None)
        schedule = self._schedule(jobs, frozen)
        require(g_archive.files(root, directories={'games'}) == {SCHEDULE, INDEX}, 'missing standard G batch')
        archive.read(root/SCHEDULE, digest(schedule))
        index = archive.read(root/INDEX, expected)
        pins = index['games']
        require(digest(index['schedule']) == digest(schedule) and set(pins) == set(schedule['jobs'])
                and all(map(fingerprint, pins.values())) and g_archive.files(root/'games')
                == {key+'.json.gz' for key in pins}, 'wrong standard G batch or freeze')
        rows = (self._consume(job, archive.read(root/'games'/(digest(job)+'.json.gz'), pins[digest(job)]))
                for job in jobs)
        return g_data.examples(p, jobs, rows, expected, frozen, exclude)


class Study(g_study.Study):
    """Same isolated CPU learner and calibration, using standard evidence and physical seat 1."""
    _preflight = staticmethod(_preflight)

    def __init__(self, adapter, samples, evidence):
        self.adapter, self.p, self.sources = adapter, adapter.p, adapter.inputs
        self.samples = _safe_path(samples)
        self._load = adapter.load
        data, self.seen = self._load(self.p, self.samples, evidence)
        self._start(data, evidence, None)

    def collect_test(self, folder, frozen, root, *, max_new_games=0):
        self.load(folder, frozen)
        return self.adapter._capture(root, frozen=frozen, protected=(self.samples, folder),
                                     max_new_games=max_new_games)


def main(argv=None):
    import argparse
    from training.loop.protocol import encode, sealed

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        p = register(plan.read(_safe_path(args.config)))
        result = dict(status='PLAN_ONLY', registration=digest(p), plan=p)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result = dict(status='BLOCKED', reason=str(exc)[:160] if type(exc) is ValueError else type(exc).__name__)
    print(encode(sealed(result)).decode())
    return 3 if result['status'] == 'BLOCKED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
