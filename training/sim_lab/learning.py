"""Two tiny CPU update loops. Their inputs are observations, demonstrations and returns."""
from random import Random

from .environment import ATTACK, HIDDEN, WITHDRAW, cases


def teacher(state):
    """Fall back at low health or at close range against a pikeman."""
    return WITHDRAW if state == HIDDEN or state & 1 or (state & 6) == 6 else ATTACK


def rng(plan, stage, algorithm):
    # Named, independent streams restart exactly at each committed round.
    return Random(f"{plan['rng_seed']}/{algorithm}/{stage}")


def warm_start(task):
    demos = [task.play(case, teacher) for case in cases(task.plan, 'train')]
    prior = [ATTACK]*HIDDEN
    q = [[0., 0.] for _ in range(HIDDEN+1)]
    for episode in demos:
        for t in episode['transitions']:
            state, action = t['obs']['state'], t['action']
            if state != HIDDEN:
                q[state][action] = task.plan['q']['prior_bp']
                prior[state] = action
    stream = rng(task.plan, 0, 'evolution')
    population = [prior, [ATTACK]*HIDDEN, [WITHDRAW]*HIDDEN]
    for _ in range(task.plan['evolution']['population']-len(population)):
        population.append([stream.randrange(2) for _ in range(HIDDEN)])
    return dict(q=q, population=population, champion=None), dict(teacher=demos)


def greedy(q, state):
    return WITHDRAW if state == HIDDEN or q[state][1] > q[state][0] else ATTACK


def q_epoch(task, q, stage):
    config = task.plan['q']
    stream = rng(task.plan, stage, 'q')
    scenarios = list(cases(task.plan, 'train'))
    stream.shuffle(scenarios)

    def choose(state):
        if stream.random() < config['epsilon']:
            return stream.randrange(2)
        return greedy(q, state)

    def update(state, action, reward, next_state):
        prior = q[state][action]
        value = 0 if next_state is None else q[next_state][greedy(q, next_state)]
        target = reward+config['gamma']*value
        q[state][action] = round(prior+config['alpha']*(target-prior), 6)
        return dict(before=prior, after=q[state][action])

    return [task.play(c, choose, update) for c in scenarios]


def generation(task, population, stage):
    config = task.plan['evolution']
    stream = rng(task.plan, stage, 'evolution')
    records = []
    for genome in population:
        trials = [task.play(c, genome.__getitem__) for c in cases(task.plan, 'train')]
        records.append(dict(genome=genome, fitness=sum(e['score_bp'] for e in trials), episodes=trials))
    ranked = sorted(range(len(records)), key=lambda i: -records[i]['fitness'])
    elites = ranked[:2]
    children = [population[i] for i in elites]
    lineage = []
    while len(children) < len(population):
        a, b = stream.sample(elites, 2)
        split = stream.randrange(1, HIDDEN)
        child = population[a][:split] + population[b][split:]
        changes = [i for i in range(HIDDEN) if stream.random() < config['mutation']]
        for i in changes:
            child[i] = 1-child[i]
        children.append(child)
        lineage.append(dict(parents=[a, b], split=split, mutations=changes))
    return children, dict(candidates=records, elites=elites, lineage=lineage)


def advance(task, previous, stage):
    q = [row[:] for row in previous['q']]
    trials = q_epoch(task, q, stage)
    population, evolution = generation(task, previous['population'], stage)
    champion = population[0]  # best evaluated elite, never an unevaluated child
    return dict(q=q, population=population, champion=champion), dict(q=trials, evolution=evolution)


def evaluate(task, state):
    """Diagnostics never feed back into the update loops."""
    policies = {
        'always_attack': lambda _: ATTACK,
        'always_withdraw': lambda _: WITHDRAW,
        'teacher': teacher,
        'q_learning': lambda s: greedy(state['q'], s),
        'evolution': state['champion'].__getitem__,
    }
    trials = {name: [task.play(c, policy) for c in cases(task.plan, 'diagnostic')]
              for name, policy in policies.items()}
    metrics = {}
    for name, episodes in trials.items():
        summary = {}
        for family in task.plan['families']:
            if family['split'] != 'diagnostic':
                continue
            pair = [e for e in episodes if e['family'] == family['id']]
            summary[family['opponent']] = dict(
                scores_bp=[e['score_bp'] for e in pair],
                value_delta=[e['value_delta'] for e in pair],
                own_loss_bp=[e['own_loss_bp'] for e in pair],
                enemy_loss_bp=[e['enemy_loss_bp'] for e in pair],
                visible_withdrawals=sum(any(t['obs']['enemy'] and t['action'] == WITHDRAW
                                            for t in e['transitions']) for e in pair))
        metrics[name] = summary
    return metrics, trials


def samples(stage, logs):
    """Build a training-only transition export with episode and family grouping intact."""
    def trajectories():
        if stage == 0:
            yield 'teacher', logs['teacher']
        else:
            yield 'q', logs['q']
            for i, candidate in enumerate(logs['evolution']['candidates']):
                yield 'evolution-'+str(i), candidate['episodes']

    for name, episodes in trajectories():
        for episode in episodes:
            for row in episode['transitions']:
                yield dict(round=stage, policy=name, family=episode['family'],
                           reverse=episode['reverse'], **row)
