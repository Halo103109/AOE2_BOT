"""Standard duel facts from the pinned world. Never part of a policy observation."""
from collections import Counter
import json

from joint_review import visible
from pi_match import contract
from training.loop.protocol import digest, fingerprint, require
from training.referee_data import measure, schema

from . import plan, standard


def capture(world):
    """Preserve native events independently of the Runner's derived FIFO and game summary."""
    players = {str(k): dict(stock=list(player.stock), totals=player.totals)
               for k, player in world.players.items()}
    events = [e for e in world.events if e['event'] in ('queued', 'trained', 'cancelled', 'delivery')]
    return dict(players=players, events=events)


def profile(body, job, actors, options):
    """Only the registered original host can select the standard reader."""
    case = job['case']
    entry = actors.entries[job['opponent']]
    require(job['opponent'] == 'official' and entry['origin'] == 'verified-script'
            and options['source'] == 'sim' and digest(case) == digest(plan.read(standard.DEFAULT)['case']),
            'wrong standard duel or script')
    binding = entry['controller']['sha256']
    host = actors.hosts[binding]
    host.verify(binding, actors.engine, standard.SCOPE, actors.trusted)
    info = host.receipt['identity']
    require(digest(info) == binding and info['scope'] == standard.SCOPE and info['case'] == digest(case)
            and info['name'] == 'official' and info['difficulty'] == 'extreme'
            and info['engine'] == actors.engine == schema.V4.build and info['original_game'] is False
            and info['package'] == plan.catalog()['official']['package']
            and info['auto_gather'] is info['allow_approximate'] is False, 'unregistered standard host')
    spec = json.loads(body['specification'], object_pairs_hook=visible._unique)
    order = contract.ordered_profile(spec['rules'], spec['book'])
    require(order == info['profile'] == contract.ordered_profile(options['rules'], options['book'])
            and order != contract.ORDERED_PROFILE and digest(spec['rules']) == schema.PIN_V4['rules']
            and digest(spec['book']) != contract.target()['profile']['book']
            and spec['book']['stock'] == case['game']['stock'], 'wrong standard profile order')


def _resources(values):
    require(len(values) == 4 and all(type(n) is int and n >= 0 for n in values), 'invalid resource ledger')
    return list(values)


def history(proof, execution, seat):
    scans = iter(proof['history'])
    for step in execution:
        if step['seat'] != seat:
            continue
        scan = next(scans, None)
        require(scan and scan['tick'] == step['tick'] and fingerprint(scan['trace'])
                and scan['commands'] == digest([step['issued'], step['receipts']]),
                'missing standard script acknowledgement')
    require(next(scans, None) is None and proof['trace'] == proof['history'][-1]['trace'],
            'wrong script history')


def economy(raw, jobs, execution, seat, stop, initial):
    """Cross-check accepted orders against actual debits, production, deliveries and final stock."""
    player = raw['players'][str(seat)]
    totals = player['totals']
    gathered, requested = {}, Counter()
    for step in execution:
        if step['seat'] != seat:
            continue
        for i, (order, ack) in enumerate(zip(step['issued'], step['receipts'], strict=True)):
            if order['verb'] == 'gather' and ack['accepted']:
                gathered.setdefault(order['actor'], step['tick'])
            if order['verb'] in ('train', 'research') and ack['accepted']:
                requested[step['tick'], i, order['actor'], order['verb'], order['item']] += 1
    delivered, paid, refunds = [0]*4, [0]*4, [0]*4
    queued, trained, cancelled = Counter(), Counter(), Counter()
    gathered_delivery = False
    for event in raw['events']:
        actor, tick = event['actor'], event['tick']
        require(type(tick) is int and 0 <= tick <= stop and measure.owner_of(actor) in (1, 2),
                'foreign economy event')
        if measure.owner_of(actor) != seat:
            continue
        kind = event['event']
        if kind == 'delivery':
            require(type(event['amount']) is int and event['amount'] > 0, 'invalid delivery')
            delivered[schema.RESOURCES.index(event['resource'])] += event['amount']
            gathered_delivery |= actor in gathered and gathered[actor] <= tick
        elif kind == 'queued':
            queued[tick, actor, event['item'], tuple(_resources(event['cost']))] += 1
            for i, amount in enumerate(event['cost']):
                paid[i] += amount
        elif kind == 'trained':
            require(event['owner'] == seat and measure.owner_of(event['target']) == seat, 'foreign trained unit')
            trained[tick, actor, event['kind_name'], event['target']] += 1
        else:
            require(kind == 'cancelled', 'unknown production event')
            cancelled[tick, actor, tuple(_resources(event['refund']))] += 1
            for i, amount in enumerate(event['refund']):
                refunds[i] += amount
    produced = Counter()
    for job in jobs:
        if job['owner'] != seat:
            continue
        end = job['completed']
        if not job['accepted']:
            require(end is job['unit'] is None, 'rejected production completed')
            continue
        cost = _resources(job['cost'])
        require(type(job['paid']) is int and job['tick'] <= job['paid'] <= stop, 'unbound payment tick')
        requested[job['tick'], job['order'], job['actor'], job['verb'], job['item']] -= 1
        queued[job['paid'], job['actor'], job['item'], tuple(cost)] -= 1
        if job['cancelled'] is not None:
            require(end is None and job['paid'] <= job['cancelled'] <= stop, 'cancelled production completed')
            cancelled[job['cancelled'], job['actor'], tuple(job['refund'])] -= 1
        if end is not None and job['verb'] == 'train':
            require(type(end) is int and job['paid'] < end <= stop and sum(cost) > 0,
                    'unpaid or mistimed production')
            # A queued unit can be upgraded before completion. Use the trained event's actual kind.
            trained[end, job['actor'], job['produced'], job['unit']] -= 1
            produced[job['produced']] += 1
    require(not any(c for counts in (requested, queued, trained, cancelled) for c in counts.values()),
            'production differs from engine events')

    def total(key):
        return _resources(totals.get(key, [0]*4))

    stock = list(initial)
    for key, sign in [('delivered', 1), ('refund', 1), ('spent', -1), ('trade_in', 1),
                      ('trade_out', -1), ('objective_in', 1)]:
        for i, amount in enumerate(total(key)):
            stock[i] += sign*amount
    require(stock == _resources(player['stock']) and delivered == total('delivered')
            and all(n <= spent for n, spent in zip(paid, total('spent'), strict=True))
            and all(n <= returned for n, returned in zip(refunds, total('refund'), strict=True)),
            'stock or delivery differs from engine events')
    return dict(delivered=delivered, produced=dict(produced), effective=bool(gathered_delivery and produced))


def check(doc, summary):
    raw = doc['standard']
    final, job, script = doc['terminal'], summary['job'], doc['script']
    require(final['standard'] == digest(raw) and set(raw['players']) == {'1', '2'}, 'unbound standard ledger')
    history(script, doc['execution'], job['against'])
    results = {}
    for role, seat in (('subject', job['seat']), ('opponent', job['against'])):
        proof = economy(raw, doc['jobs'], doc['execution'], seat, final['tick'], job['case']['game']['stock'])
        stats = summary[role]
        require(stats['delivered'] == proof['delivered'] and stats['income'] == sum(proof['delivered'])
                and all(stats['produced'].get(k, 0) >= n for k, n in proof['produced'].items()),
                'wrong production or delivery summary')
        results[role] = proof
    return results


def holds(receipts):
    """Keep an ineffective game in the denominator and hold the whole batch."""
    require(receipts, 'missing standard receipts')
    return ['ineffective-economy/'+role for role in ('subject', 'opponent')
            if any(not rec['economy'][role]['effective'] for rec in receipts)]
