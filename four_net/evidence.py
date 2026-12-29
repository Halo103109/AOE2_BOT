"""The actor receives one legal view. Audit forecasts, script state and payments stay outside it."""
from __future__ import annotations

from collections import Counter

from joint_review import visible
from pi_audit import verified
from pi_ppo import parents
from training.loop import actions, data, identity, observation, representation
from training.loop.protocol import digest, fingerprint, require, unseal
from training.referee_data import seats, tasks

from . import standard, standard_evidence, terminal


class Policy:
    """A PPO checkpoint also stores unused heads. Never expose their random outputs as V or Q."""
    def __init__(self, model):
        self.net, self.sha256, self.phases = model.net, model.sha256, model.phases
        require(self.phases in ({'clone'}, {'clone', 'ppo'}) and not self.net.training,
                'unverified actor phase')

    def __deepcopy__(self, memo):
        return self

    def infer(self, x, mask, *, state):
        import torch
        representation.validate(state, mask)
        require(set(state) == {'schema', 'tables', 'map', 'choices'} and len(mask) == len(actions.ACTIONS)
                and all(type(i) is int and 0 <= i < len(actions.PRODUCTION) for i in state['choices']),
                'foreign view or menu')
        with torch.inference_mode():
            out = self.net([dict(state=state, mask=mask)], phase='ppo')
            return dict(pi=out['logits'].softmax(-1)[0].tolist(), critic=out['critic'][0].item())


def _actor_rows(rows, job, match, actor):
    previous, counter = None, 0
    for r in rows:
        if r['seat'] != job['seat']:
            continue
        require(r['match'] == match and r['counter'] == counter
                and r['id'] == digest([match, job['seat'], r['tick'], counter])
                and r['behavior'] == actor.sha256 and r['source'] == 'sim' and r['forced'] is False
                and all(r[k] == job[k] for k in ('seed', 'family', 'split'))
                and (previous is None or r['tick'] > previous['tick']), 'foreign actor decision')
        verified._menu(r, previous)
        data._legal(r, 'expert')
        require(all(type(i) is int and 0 <= i < len(actions.PRODUCTION) for i in r['state']['choices']),
                'unexpected action authority')
        yield r
        previous = r
        counter += 1
    require(counter, 'no actor observations')


def advice(rows, job, match, actor, value, q):
    points = []
    for r in _actor_rows(rows, job, match, actor):
        view = dict(state=r['state'], mask=r['mask'])
        point = visible.decision(view, actor, value, q)
        if job.get('case', {}).get('name') == standard.SCOPE:
            # Already rescored against the frozen actor by parents._decisions.
            point['critic'] = r['outputs']['critic']
        points.append(dict(point, id=r['id'], action=r['action'], support='unmeasured'))
    return points


def payments(doc, summary, seat, side):
    """The ledger links each train/research order to its debit, including refusals and refunds."""
    accepted, paid, rejected = [], [], Counter()
    refunds = issued = 0
    jobs = iter(j for j in doc['jobs'] if j['owner'] == seat)
    for row in doc['execution']:
        if row['seat'] != seat:
            continue
        ids = []
        for i, (order, ack) in enumerate(zip(row['issued'], row['receipts'], strict=True)):
            issued += 1
            require(type(ack['accepted']) is bool and all(ack[k] == order[k] for k in ('actor', 'verb')),
                    'receipt differs from order')
            if ack['accepted']:
                accepted.append([row['tick'], order])
            else:
                rejected[ack['reason']] += 1
            if order['verb'] not in ('train', 'research'):
                continue
            job = next(jobs, None)
            require(job and job['tick'] == row['tick'] and job['decision'] == row['decision']
                    and job['order'] == i and all(job[k] == order[k] for k in ('actor', 'item', 'verb'))
                    and job['accepted'] is ack['accepted'] and job['reason'] == ack['reason'],
                    'unbound production job')
            ids.append(job['id'])
            if not ack['accepted']:
                require(job['paid'] is job['cost'] is job['cancelled'] is None, 'rejected order charged')
                continue
            stop = summary['seconds'] * summary['job']['case']['game']['hz']
            require(type(job['paid']) is int and row['tick'] <= job['paid'] <= stop
                    and isinstance(job['cost'], list) and len(job['cost']) == 4
                    and all(type(x) is int and x >= 0 for x in job['cost']), 'missing debit')
            paid.append([job[k] for k in ('paid', 'actor', 'item', 'verb', 'cost')])
            refunds += job['cancelled'] is not None
        require(ids == row['jobs'], 'lost production link')
    require(next(jobs, None) is None and digest(accepted) == summary[side]['accepted_trace']
            and digest(paid) == summary[side]['paid_trace'], 'changed accepted orders or payments')
    return dict(issued=issued, accepted=len(accepted), rejected=dict(rejected), gross_paid=len(paid),
                cancelled=refunds)


def check(doc, summary, recording, actors, options):
    job, body = summary['job'], unseal(doc['snapshot'])
    seat, other = job['seat'], job['against']
    require(summary['recording'] == digest(recording) and summary['evidence'] == digest(doc)
            and [seat, other] in ([1, 2], [2, 1]), 'unbound evidence')
    diagnostic = options['source'] == 'diagnostic'
    require(options['source'] == 'sim' or diagnostic and job['stage'] == 'probe' and not options['tasks'],
            'unexpected recording source')
    profile = dict(rules=digest(options['rules']), book=digest(options['book']))
    land = job['case']['name'] == standard.SCOPE
    if land:
        standard_evidence.profile(body, job, actors, options)
    else:
        visible._profile(doc, profile)
    wanted = tasks.expected(job, entries=actors.entries, engine=actors.engine, salt=job['salt'],
                            stock=options['book']['stock'], period=options['period'], source=options['source'], **profile)
    if actors.entries[job['opponent']].get('origin') == 'host-diagnostic':
        require(diagnostic, 'diagnostic host outside fixture')
        wanted['players'][str(other)]['diagnostic'] = True
    controller = wanted['players'][str(seat)]
    if options['tasks']:
        controller.update(sample=True, stream=options['stream'])
    tasks.check(body, wanted)
    require(summary['actor'] == controller['sha256']
            and summary['opponent_id'] == wanted['players'][str(other)]['sha256']
            and summary['actor'] != summary['opponent_id'], 'wrong model or opponent')
    require(body['tape'], 'empty tape')
    ticks = 0
    steps = iter(doc['execution'])
    for frame in body['tape']:
        require(type(frame['ticks']) is int and frame['ticks'] > 0, 'invalid duration')
        for k in (1, 2):
            row = next(steps, None)
            require(row and row['tick'] == ticks and row['seat'] == k, 'missing receipt frame')
        ticks += frame['ticks']
    hz = job['case']['game']['hz']
    require(next(steps, None) is None and 0 < summary['seconds'] <= job['case']['game']['limit_s']
            and ticks-frame['ticks'] < summary['seconds']*hz <= ticks, 'wrong terminal clock')
    require(summary['source'] == options['source'] and summary['pool'] == actors.identity and summary['engine'] == actors.engine
            and body['branch'] == summary['match'] and body['session'] == summary['hash']
            and body['version'] == identity.VERSION and body['action_schema'] == actions.ACTIONS_ID
            and body['structured'] == representation.SCHEMA_ID and body['observation'] == observation.SCHEMA
            and body['execution'] == digest([doc['execution'], doc['jobs']])
            and all(j['id'] == i and j['owner'] in (seat, other) for i, j in enumerate(doc['jobs']))
            and set(recording) == set(options['tasks']), 'wrong parent or recording')
    result = terminal.check(doc, summary)
    seats.labels(summary, job)
    if job['stage'] == 'independent':
        terminal.check_frames(doc, summary)
    else:
        require(doc['global_frames'] == [], 'unexpected global frames')
    parents._decisions(doc, summary, controller, actors)
    counts = parents.execution(doc, summary)
    if recording:
        parents._trajectory(recording, dict(doc, snapshot=terminal.native(doc)), summary, controller, options)
    starts = [[r['seat'], r['state'], r['mask'], r['x']] for r in doc['decisions'] if r['tick'] == 0]
    opponent = body['players'][str(other)]
    require([r[0] for r in starts] == ([seat] if opponent['kind'] == 'external' else [1, 2]),
            'wrong initial menus')
    mine = payments(doc, summary, seat, 'subject')
    theirs = payments(doc, summary, other, 'opponent')
    require(theirs['accepted'] > 0, 'opponent issued no accepted commands')
    if opponent['kind'] == 'external':
        proof = doc['script']
        host = actors.hosts[opponent['sha256']].receipt
        program = host['program'] if opponent.get('diagnostic') else host['identity']['seats'][str(other)]['program']
        require(proof['program'] == program and proof['seat'] == other
                and proof['scans'] == len(body['tape']) == proof['acknowledged'] and proof['steps'] > 0
                and fingerprint(proof['trace']) and not summary['opponent']['decisions'],
                'missing script execution')
    else:
        require(doc['script'] is None and opponent['kind'] == 'network', 'unverified historical opponent')
        swapped = dict(summary, job=dict(job, seat=other, against=seat),
                       subject=summary['opponent'], opponent=summary['subject'])
        parents._decisions(doc, swapped, opponent, actors)
        parents.execution(doc, swapped)
    receipt = dict(summary=digest(summary), opening=digest([body['specification'], starts]),
                   result=result, terminal=digest(doc['terminal']), refused_lines=counts['refused_lines'],
                   subject=mine, opponent=theirs, script=doc['script'], snapshot=doc['snapshot']['sha256'])
    if land:
        receipt['economy'] = standard_evidence.check(doc, summary)
        # A malformed visible history or target must fail before the summary
        # becomes immutable. No observer predictions or fitting in the worker.
        actor = actors.models[controller['sha256']]
        rows = list(_actor_rows(doc['decisions'], job, summary['match'], actor))
        if recording:
            (batch, audit), = recording['ppo']
            stop = doc['terminal']['tick']
            require(audit['seat'] == seat and audit['stop'] == stop and audit['continuation'] == summary['match']
                    and all(audit[k] == job[k] for k in ('family', 'seed', 'split'))
                    and audit['source'] == summary['source'], 'wrong PPO audit')
            if batch:
                ends = [r['tick'] for r in rows[1:]] + [stop]
                require(all(r['elapsed'] == (end-r['tick'])/hz for r, end in zip(batch, ends, strict=True)),
                        'wrong PPO clock')
            data._policy_targets(batch, audit, controller['sha256'])
    return receipt
