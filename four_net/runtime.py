"""Read accepted heads, bind the actual seats and delegate optimization to pi_ppo."""
from __future__ import annotations

from types import SimpleNamespace

from joint_review import __main__ as joint, sources
from pi_ppo import __main__ as producer, cycle, parents, plan as ppo
from pi_ppo_4628 import probe
from training.loop import archive, games, predict, shards, stages, strata
from training.loop.protocol import digest, require
from training.loop.splits import partition

from . import collect, curriculum, evidence, opponents
from .plan import FLAGS


def observers(p, paths):
    plan = p['joint']
    args = {k: paths.get(k) for k in ('study', 'pi', 'v_archive', 'q_store', 'q_report', 'g_run', 'g_cache')}
    for role, keys in [('v', ['v_archive']), ('q', ['q_store', 'q_report']), ('g', ['g_run', 'g_cache'])]:
        require(all((args[k] is not None) == (role in plan['pins']) for k in keys),
                'missing or unregistered inputs for '+role)
    status = {k: 'BLOCKED' for k in ('v', 'q', 'g')}
    status.update(pi='VERIFIED', new_game_g='BLOCKED', reward_from_g=False)
    if set(plan['pins']) == {'pi'}:
        return (None, None), status
    # The original verifier owns all calibration, prefix, scoring and comparison checks.
    result = joint.check(SimpleNamespace(**args, plan=digest(plan)), plan)
    require(result['visible']['parent_source'] == 'verified-archive' and result['dev'] == plan['prefixes']['evaluate'],
            'joint review requires verified parents')
    status['review'] = digest(result)
    value = q = None
    if 'v' in plan['pins'] or 'q' in plan['pins']:
        dev = sources.reviewed(plan, args['study'])
        if 'v' in plan['pins']:
            value, _ = sources.value(args['v_archive'], plan, dev)
            status['v'] = 'VISIBLE_ESTIMATE'
        if 'q' in plan['pins']:
            q, _ = sources.action_value(args['q_store'], args['q_report'], plan, dev)
            status['q'] = 'READ_ONLY'
        dev.inputs.check()
    if 'g' in plan['pins']:
        require(result['referee']['status'] == 'POST_HOC_ONLY', 'unverified referee')
        status['g'] = 'PREFIX_POST_HOC_ONLY'
    return (value, q), status


def bind(p, paths):
    require(not p['missing_hosts'], 'missing independent host approval for '+','.join(p['missing_hosts']))
    require(not p['bot']['dirty'], 'use a clean BOT checkout')
    version = producer.runtime(p['learner']['device'])
    study, warm = ppo.load(paths['engine'], paths['profile'], paths['pi'])
    probe.python_backend()
    hosts = opponents.bind(p, paths)
    p = dict(p, bindings={k: host.receipt['binding'] for k, host in hosts.items()})
    heads, status = observers(p, paths)
    history = None
    if p['stage'] != 'official':
        stage = 'official' if p['stage'] == 'teachers' else 'teachers'
        warm, prior = curriculum.prior(paths['prior'], p['config']['prior'], stage, p)
        predict.validate(warm)
        if p['stage'] == 'self':
            require(prior['config']['prior'] == p['config']['history'], 'unrelated historical champion')
            history, _ = curriculum.prior(paths['history'], p['config']['history'], 'official', p)
            predict.validate(history)
            require(digest(history) == prior['warm'] != digest(warm), 'unrelated or duplicate self-play versions')
    bound = dict(p, torch=version, heads=status, warm=digest(warm), vocabulary=digest(warm['vocab']['actor']),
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

    def execute(self, action, root, budget, candidate):
        p, jobs = self.p, self.p['jobs']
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
        rows, receipts = collect.collect(root, c.pool, c.jobs, opts, budget, self.heads,
                                         create=sample and not c.index.exists())
        kwargs = dict(reference=p['reference'], engine=p['engine'], split='train', salt=p['salt'], behavior=c.behavior)
        if sample and not c.index.exists():
            shards.build(root, 'ppo', rows, **kwargs)
        ds, stats = stages._samples(native, c)
        require(stats['source'] == 'sim', 'expected actual simulator trajectories')
        for record, chunk in zip(archive.records(root, rows), ds.index['chunks'], strict=True):
            require(digest(games.assemble('ppo', [record], **kwargs)) == chunk['key'], 'foreign PPO shard')
        c.outcomes = strata.report(rows)
        c.refused = sum(r['refused_lines'] for r in receipts)
        summary = dict(**FLAGS, protocol=digest(p), behavior=p['warm'], data=shards.dataset_id(ds),
                       receipts=digest(receipts), counts=curriculum.counts(rows), stats=stats, outcomes=c.outcomes)
        c.sample = cycle._commit(marker, summary, sample)
        if action == 'sample':
            return dict(summary, status='sampled', sample=c.sample)
        result, fit = native._fit(c, ds, stats, create=action == 'fit')
        if action == 'fit' or not result or fit['hold']:
            return fit
        model = result['model']
        actors = self.actors(behavior=self.warm, candidate=model)
        greedy = dict(native.options, tasks=[], stream=0)
        audit = action == 'audit' and not c.review.exists()
        rows, receipts = collect.collect(c.review.parent, actors, jobs['dev'], greedy, budget, self.heads,
                                         create=audit)
        review = dict(**FLAGS, protocol=digest(p), fit=digest(fit), candidate=fit['candidate'],
                      results=digest(rows), receipts=digest(receipts), counts=curriculum.counts(rows),
                      **cycle._audit(rows, self.study.limits, result, fit['policy_change']))
        review['status'] = 'held' if review['hold'] else 'audited'
        key = cycle._commit(c.review, review, audit)
        final = root/'evaluation.json.gz'
        if action == 'audit' or review['hold'] or (action == 'verify' and not final.exists()):
            return review
        require(action == 'verify' or candidate == fit['candidate'], 'explicit frozen candidate required')
        # No behavior model, stochastic draw or learning task in the independent pool.
        actors = self.actors(candidate=model)
        create = action == 'evaluate' and not final.exists()
        rows, receipts = collect.collect(root/'test', actors, jobs['test'], greedy, budget, self.heads, create=create)
        report = curriculum.evaluate(p, rows, fit['candidate'])
        report.update(review=key, receipts=digest(receipts))
        cycle._commit(final, report, create)
        return report


def diagnostic(p, case, actors, study, opponent):
    seed, salt = p['diagnostic']['seed'], p['diagnostic']['salt']
    job, = games.schedule([case], [seed], ['behavior'], [opponent], salt=salt,
                          split=partition(games.family(seed), salt), stage='probe', mirrors=(False,))
    opts = dict(tasks=[], source='diagnostic', stream=0, rules=study.rules, book=study.book,
                period=p['settings']['period'], economy_s=p['settings']['economy_s'])
    row, doc, _ = collect.play(actors, job, opts)
    parents._decisions(doc, row, actors.entries['behavior']['controller'], actors)
    parents.execution(doc, row)
    theirs = evidence.payments(doc, row, 2, 'opponent')
    result = dict(**FLAGS, status='DIAGNOSTIC_ONLY', training_eligible=False, protocol=digest(p), job=job,
                  script=doc['script'], seconds=row['seconds'], snapshot=doc['snapshot']['sha256'],
                  subject=evidence.payments(doc, row, 1, 'subject'), opponent=theirs,
                  counts=curriculum.counts([row]), opponent_executed=theirs['accepted'] > 0)
    if not result['opponent_executed']:
        result.update(status='BLOCKED', reason='no accepted opponent orders within probe')
    if opponent == 'public-fixture':
        require(doc['script']['xs_calls'] > 0 and theirs['gross_paid'] > 0,
                'public XS or production payment not observed')
    return result


def fixture(p, engine):
    """An explicit public software test in an authorized environment. No private inputs or output path."""
    from pi_match import contract, runtime as match
    from tools import loop_reference
    from training.loop import engines, pool, script_host, study
    from .plan import ROOT, read
    producer.runtime('cpu')
    engines.checkout(engine, p['simulator'])
    loop_reference.use_engine(engine)
    from sim.match import Match
    from sim.per.host_scenario import load_for_match
    from sim.per.sources import MappingSource
    profile = read(ROOT/'tests/joint_review_profile.json')
    base = study.Study(contract.target(), entries=pool.builtin(), models={}, scripts={}, **profile)
    require(base.id == p['study'] and contract.ordered_profile(**profile) == p['profile'], 'fixture profile changed')
    case = p['cases'][0]
    short = dict(case, game=dict(case['game'], limit_s=p['budget']['probe_seconds']))
    source = MappingSource({
        'ai/toy.per': b'(include "toy") (defrule (true) => (xs-script-call "Signal") (disable-self)) '
                      b'(defrule (goal 40 7) => (train villager) (disable-self))',
        'xs/toy.xs': b'void Signal() { xsSetGoal(40, 7); }',
    })
    guest = script_host.Diagnostic(load_for_match(source, 'ai/toy.per', Match(**short['game']), 2,
                                                 per_root='ai', xs_root='xs'))
    model = match._fixture()['warm']
    key = digest(model)
    entries = {'public-fixture': pool.entry('toy', 'host-diagnostic', sha256=guest.key),
               'behavior': pool.entry('untrained', 'checkpoint', sha256=key, **base.authority)}
    actors = pool.Pool(entries, models={key: model}, hosts={guest.key: guest})
    actors.models[key] = evidence.Policy(actors.models[key])
    result = diagnostic(p, short, actors, base, 'public-fixture')
    return dict(result, model=key, untrained=True, accepted_opponent=False)
