"""Read accepted heads, bind the actual seats and delegate optimization to pi_ppo."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from joint_review import __main__ as joint, sources
from pi_ppo import __main__ as producer, cycle, plan as ppo
from pi_ppo_4628 import probe
from training.loop import archive, games, predict, shards, stages, strata
from training.loop.protocol import digest, require
from training.loop.splits import partition

from . import collect, curriculum, evidence, opponents, referee, standard, standard_evidence
from .plan import FLAGS
from .rechecks import GameBudget


def observers(p, paths, *, pi_only=False):
    plan = p['joint']
    args = {k: paths.get(k) for k in ('study', 'pi', 'v_archive', 'q_store', 'q_report', 'g_run', 'g_cache')}
    for role, keys in [('v', ['v_archive']), ('q', ['q_store', 'q_report']), ('g', ['g_run', 'g_cache'])]:
        require(all((args[k] is not None) == (role in plan['pins']) for k in keys),
                'missing or unregistered inputs for '+role)
    if pi_only:
        require(set(plan['pins']) == {'pi'} and p['stage'] == 'official', 'pi-only research cannot import heads or prior')
        return (None, None, None), dict(mode='pi-only-research', pi='VERIFIED', v='BLOCKED', q='BLOCKED',
                                        g='BLOCKED', new_game_g='BLOCKED', reward_from_g=False)
    curriculum.domain(p)
    result = joint.check(SimpleNamespace(**args, plan=digest(plan)), plan)
    require(result['visible']['parent_source'] == 'verified-archive' and result['dev'] == plan['prefixes']['evaluate']
            and result['pins'] == plan['pins'] and result['referee']['status'] == 'POST_HOC_ONLY',
            'joint review requires verified parents and referee')
    dev = sources.reviewed(plan, args['study'])
    value, _ = sources.value(args['v_archive'], plan, dev)
    q, _ = sources.action_value(args['q_store'], args['q_report'], plan, dev)
    dev.inputs.check()
    g = referee.load(plan, args)
    heads = (value, q, g)
    status = dict(mode='four-net', pi='VERIFIED', v='VISIBLE_ESTIMATE', q='READ_ONLY',
                  g='POST_HOC_ONLY', new_game_g='AWAITING_FRAMES', reward_from_g=False,
                  models={k: v['model'] for k, v in plan['pins'].items()},
                  review=digest(result), calibration=g.calibration)
    curriculum.bound(dict(p, heads=status), heads)
    return heads, status


def bind(p, paths, *, pi_only=False):
    require(not p['missing_hosts'], 'missing independent host approval for '+','.join(p['missing_hosts']))
    if not pi_only:
        curriculum.domain(p)
    require(p['stage'] == 'official' or p['promotion'], 'diagnostic domain cannot import prior or history')
    require(not p['bot']['dirty'], 'use a clean BOT checkout')
    version = producer.runtime(p['learner']['device'])
    study, warm = ppo.load(paths['engine'], paths['profile'], paths['pi'])
    probe.python_backend()
    hosts = opponents.bind(p, paths)
    p = dict(p, bindings={k: host.receipt['binding'] for k, host in hosts.items()})
    heads, status = observers(p, paths, pi_only=pi_only)
    p = dict(p, heads=status, torch=version)
    history = None
    if p['stage'] != 'official':
        stage = 'official' if p['stage'] == 'teachers' else 'teachers'
        warm, prior = curriculum.prior(paths['prior'], p['config']['prior'], stage, p, paths=paths)
        predict.validate(warm)
        if p['stage'] == 'self':
            require(prior['config']['prior'] == p['config']['history'], 'unrelated historical champion')
            history, _ = curriculum.prior(paths['history'], p['config']['history'], 'official', p, paths=paths)
            predict.validate(history)
            require(digest(history) == prior['warm'] != digest(warm), 'unrelated or duplicate self-play versions')
    bound = dict(p, warm=digest(warm), vocabulary=digest(warm['vocab']['actor']),
                 critic=p['critic'] if p['stage'] == 'official' else 'actor.baseline/prior-ppo',
                 history_model=digest(history) if history else None)
    return Experiment(bound, study, warm, history, hosts, heads)


class Experiment:
    def __init__(self, p, study, warm, history, hosts, heads):
        self.p, self.study, self.warm, self.history, self.hosts, self.heads = p, study, warm, history, hosts, heads

    def actors(self, **models):
        if self.history:
            models['history'] = self.history
        actors = opponents.participants(self.study, models, self.hosts)
        actors.models = {k: evidence.Policy(v) for k, v in actors.models.items()}
        return actors

    def diagnostic(self):
        """Explicit short probe against the real bound seat. No learning, result files or stage scores."""
        p, case = self.p, self.p['cases'][0]
        short = dict(case, game=dict(case['game'], limit_s=p['budget']['probe_seconds']))
        return diagnostic(p, short, self.actors(behavior=self.warm), self.study, p['opponents'][0])

    def execute(self, action, root, budget, candidate, *, max_new_games=None, max_replay_games=0,
                replay_report=None, replay_pin=None, accounting=None):
        if self.p['domain'] != standard.SCOPE:
            return self._execute(action, root, budget, candidate, None)
        allowance = GameBudget(max_new_games, max_replay_games, manifest=digest(self.p),
                               report=replay_report, pin=replay_pin)
        try:
            require(action in ('sample', 'audit') or not allowance.limits['new'], 'unexpected new game budget')
            result = self._execute(action, root, budget, candidate, allowance)
            return dict(result, **allowance.report())
        finally:
            if accounting is not None:
                accounting.update(allowance.report())

    def _execute(self, action, root, budget, candidate, allowance):
        p, jobs = self.p, self.p['jobs']
        final = root/'evaluation.json.gz'
        land = p['domain'] == standard.SCOPE
        if land:
            require(action in ('sample', 'fit', 'audit', 'verify') and p['mode'] == 'ppo-research'
                    and self.heads == (None, None, None) and not self.history and not final.exists()
                    and not (root/'test').exists(), 'standard research cannot evaluate or promote')
        cap = dict(allowance=allowance) if allowance else {}
        if action == 'verify':
            require(final.exists() == (root/'test').exists(), 'incomplete independent evaluation')
        if action == 'evaluate' or action == 'verify' and final.exists():
            curriculum.bound(p, self.heads)
        native = cycle.Cycle(root, self.study, self.warm, p, budget)
        c = SimpleNamespace(root=root, step=1, verify=action == 'verify', previous=None,
                            initial=self.warm, behavior=p['warm'], pool=self.actors(behavior=self.warm),
                            jobs=jobs['train'], index=root/'datasets/ppo/index.json.gz',
                            fit=root/'fit.json.gz', final=root/'fit/final.json.gz', review=root/'dev/review.json.gz')
        marker = root/'sample.json.gz'
        sample = action == 'sample' and not marker.exists()
        if sample:
            require(not c.fit.exists() and not c.review.exists() and not c.final.parent.exists(),
                    'later stage without sample')
        settings = p['settings']
        opts = dict(native.options, tasks=['ppo'], stream=1, gamma=settings['gamma'], lam=settings['lam'])
        greedy = dict(native.options, tasks=[], stream=0)
        if land and action in ('audit', 'verify'):
            # Inventory both slates before spending on train. The native fit
            # reader still revalidates the checkpoint before dev can run.
            train = collect.inventory(root, c.pool, c.jobs, opts, budget, create=False, manifest=allowance.manifest)
            fit = archive.read(c.fit)
            if fit['hold']:
                require(not c.review.parent.exists(), 'development despite held fit')
                allowance.preflight(train)
            else:
                checkpoint = archive.read(c.final, fit['checkpoint'])
                require(digest(checkpoint['model']) == fit['candidate'], 'development without frozen candidate')
                actors = self.actors(behavior=self.warm, candidate=checkpoint['model'])
                dev = collect.inventory(c.review.parent, actors, jobs['dev'], greedy, budget,
                                        create=action == 'audit' and not c.review.exists(), manifest=allowance.manifest)
                allowance.preflight(train, dev)
                del checkpoint, actors
        rows, receipts = collect.collect(root, c.pool, c.jobs, opts, budget, self.heads,
                                         create=sample and not c.index.exists(), **cap)
        kwargs = dict(reference=p['reference'], engine=p['engine'], split='train', salt=p['salt'], behavior=c.behavior)
        if sample and not c.index.exists():
            shards.build(root, 'ppo', rows, **kwargs)
        ds, stats = stages._samples(native, c)
        require(stats['source'] == 'sim', 'expected actual simulator trajectories')
        for record, chunk in zip(archive.records(root, rows), ds.index['chunks'], strict=True):
            require(digest(games.assemble('ppo', [record], **kwargs)) == chunk['key'], 'foreign PPO shard')
        c.outcomes = strata.report(rows)
        if land:
            c.outcomes['hold'].extend(standard_evidence.holds(receipts))
        c.refused = sum(r['refused_lines'] for r in receipts)
        summary = dict(**FLAGS, protocol=digest(p), behavior=p['warm'], data=shards.dataset_id(ds),
                       receipts=digest(receipts), counts=curriculum.counts(rows), stats=stats, outcomes=c.outcomes)
        c.sample = cycle._commit(marker, summary, sample)
        if action == 'sample':
            return dict(summary, status='sampled', sample=c.sample)
        result, fit = native._fit(c, ds, stats, create=action == 'fit')
        require(not (fit['hold'] and (c.review.exists() or final.exists())), 'later stage despite held fit')
        if action == 'fit' or not result or fit['hold']:
            return fit
        model = result['model']
        actors = self.actors(behavior=self.warm, candidate=model)
        audit = action == 'audit' and not c.review.exists()
        rows, receipts = collect.collect(c.review.parent, actors, jobs['dev'], greedy, budget, self.heads,
                                         create=audit, **cap)
        review = dict(**FLAGS, protocol=digest(p), fit=digest(fit), candidate=fit['candidate'],
                      results=digest(rows), receipts=digest(receipts), counts=curriculum.counts(rows),
                      **cycle._audit(rows, self.study.limits, result, fit['policy_change']))
        if land:
            review['hold'].extend(standard_evidence.holds(receipts))
            if review['hold']:
                review['decision'] = 'stop'
        review['status'] = 'held' if review['hold'] else 'audited'
        key = cycle._commit(c.review, review, audit)
        require(not (review['hold'] and final.exists()), 'evaluation despite held review')
        if action == 'audit' or review['hold'] or (action == 'verify' and not final.exists()):
            return review
        require(action == 'verify' or candidate == fit['candidate'], 'explicit frozen candidate required')
        # No behavior model, stochastic draw or learning task in the independent pool.
        actors = self.actors(candidate=model)
        create = action == 'evaluate' and not final.exists()
        report = curriculum.evaluate(p, root/'test', fit['candidate'], actors=actors, options=greedy,
                                     budget=budget, heads=self.heads, create=create)
        report.update(review=key)
        cycle._commit(final, report, create)
        return report


def diagnostic(p, case, actors, study, opponent):
    seed, salt = p['diagnostic']['seed'], p['diagnostic']['salt']
    job, = games.schedule([case], [seed], ['behavior'], [opponent], salt=salt,
                          split=partition(games.family(seed), salt), stage='probe', mirrors=(False,))
    opts = dict(tasks=[], source='diagnostic', stream=0, rules=study.rules, book=study.book,
                period=p['settings']['period'], economy_s=p['settings']['economy_s'])
    row, doc, _ = collect.play(actors, job, opts)
    rec = evidence.check(doc, row, {}, actors, opts)
    theirs = rec['opponent']
    result = dict(**FLAGS, status='DIAGNOSTIC_ONLY', training_eligible=False, protocol=digest(p), job=job,
                  script=doc['script'], seconds=row['seconds'], snapshot=doc['snapshot']['sha256'],
                  subject=rec['subject'], opponent=theirs,
                  counts=curriculum.counts([row]), opponent_executed=theirs['accepted'] > 0)
    return result


def fixture(p, engine, *, workers=1, negative=False):
    """Real spawn and sealed receipt path. The negative case fails inside the worker before step one."""
    from pi_match import contract, runtime as match
    from pi_parallel.runner import Budget, Limits
    from tools import loop_reference
    from training.loop import engines, pool, study
    from .plan import ROOT, read

    producer.runtime('cpu')
    engines.checkout(engine, p['simulator'])
    loop_reference.use_engine(engine)
    engines.running(p['simulator'])
    profile = read(ROOT/'tests/joint_review_profile.json')
    base = study.Study(contract.target(), entries=pool.builtin(), models={}, scripts={}, **profile)
    require(base.id == p['study'] and contract.ordered_profile(**profile) == p['profile'], 'fixture profile changed')
    case = p['cases'][0]
    short = dict(case, game=dict(case['game'], limit_s=p['budget']['probe_seconds']))
    program = opponents.public_program(short['game'], 2).digest
    info = dict(name='public-fixture', seats={'2': dict(program=digest('wrong-program') if negative else program)})
    guest = opponents.PublicHost(opponents.Factory(None, info))
    model = match._fixture()['warm']
    key = digest(model)
    entries = {'public-fixture': pool.entry('toy', 'host-diagnostic', sha256=guest.key),
               'behavior': pool.entry('untrained', 'checkpoint', sha256=key, **base.authority)}
    actors = pool.Pool(entries, models={key: model}, hosts={guest.key: guest})
    actors.models[key] = evidence.Policy(actors.models[key])
    seed, salt = p['diagnostic']['seed'], p['diagnostic']['salt']
    jobs = list(games.schedule([short], [seed], ['behavior'], ['public-fixture'], salt=salt,
                               split=partition(games.family(seed), salt), stage='probe',
                               mirrors=(False, True) if workers == 2 and not negative else (False,)))
    opts = dict(tasks=[], source='diagnostic', stream=0, rules=base.rules, book=base.book,
                period=p['settings']['period'], economy_s=p['settings']['economy_s'])
    with TemporaryDirectory() as folder:
        root = Path(folder)
        budget = Budget(root, Limits(workers=workers))
        budget.room(start=True)
        replies = []
        try:
            rows, receipts = collect.collect(root, actors, jobs, opts, budget, None, create=True,
                                             acknowledgements=replies)
        except collect.Failed as exc:
            if not negative:
                raise
            require(len(replies) == 1 and replies[0]['status'] == 'failure'
                    and exc.details['failures'][0]['error'] == 'PublicProgramMismatch'
                    and not (root/'results.json.gz').exists(), 'unexpected negative fixture failure')
            return dict(**FLAGS, status='BLOCKED', reason='public-program-mismatch', workers=workers,
                        training_eligible=False, acknowledgements=replies, **exc.details)
        require(not negative and budget.peak['active'] == workers, 'negative load succeeded or fewer worker slots')
        require(all(r['script']['program'] == program and r['script']['xs_calls'] > 0
                    and r['opponent']['gross_paid'] > 0 for r in receipts), 'missing XS or production payment')
        return dict(**FLAGS, status='DIAGNOSTIC_ONLY', training_eligible=False, untrained=True, model=key,
                    accepted_opponent=False, workers=workers, start_method='spawn', receipts=receipts,
                    acknowledgements=replies,
                    counts=curriculum.counts(rows), seconds=[r['seconds'] for r in rows])
