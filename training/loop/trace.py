"""Execution receipts and referee-side production chains, never supplied to a policy."""
from __future__ import annotations
from dataclasses import asdict
from math import dist

from .protocol import require


class Ledger:
    """FIFO per producer. Only accept observed payment and completion events.

    A queue present at attach time has no decision provenance. Null placeholders
    consume those completions before any new decision can claim them.
    """
    def __init__(self, views):
        self.rows = []
        self.jobs = []
        self.queues = {u.id: [None]*len(u.queue) for v in views for u in v.own if u.queue}
        self.travelling = {}
        self.commands = {}

    def submit(self, seat, decision, view, trace, receipts):
        require(len(trace['issued']) == len(receipts), 'unmatched engine receipts')
        row = dict(trace, tick=view.tick, seat=seat, decision=decision,
                   receipts=[asdict(r) for r in receipts], jobs=[], replaced=[])
        active = {u.id: asdict(u.order) for u in view.own}
        require(len(row['overridden']) == len(row['override_causes']), 'unexplained override')
        for number, (order, receipt) in enumerate(zip(row['issued'], receipts, strict=True)):
            require((receipt.actor, receipt.verb) == (order['actor'], order['verb']),
                    'engine receipt mismatch')
            if order['verb'] not in ('train', 'research'):
                # Claim replacement only while the previous command is still
                # visible. Natural completion, target loss and unknown engine
                # transitions are not evidence of an override.
                if receipt.accepted and order['verb'] in ('guard', 'attack', 'assault', 'move',
                                                          'stop', 'gather', 'patrol', 'finish'):
                    key = (seat, receipt.actor)
                    old = self.commands.get(key)
                    if old is not None:
                        previous, ix = old
                        earlier = previous['issued'][ix]
                        if active.get(receipt.actor) == earlier and earlier != order:
                            previous['replaced'].append(dict(
                                order=ix, tick=view.tick, by=decision, verb=order['verb'],
                                reason='new-decision' if decision else 'base-controller'))
                    self.commands[key] = (row, number)
                    active[receipt.actor] = order
                continue
            job = dict(id=len(self.jobs), decision=decision, tick=view.tick, owner=seat,
                       actor=receipt.actor, order=number, item=order['item'], verb=order['verb'],
                       accepted=receipt.accepted, reason=receipt.reason, paid=None, cost=None,
                       completed=None, cancelled=None, lost=None, unit=None, destination=row['rally'],
                       arrived=None)
            self.jobs.append(job)
            row['jobs'].append(job['id'])
        self.rows.append(row)

    def observe(self, new_rows, events, views):
        pending = {}
        for row in new_rows:
            for key in row['jobs']:
                job = self.jobs[key]
                if job['accepted']:
                    pending.setdefault((job['actor'], job['item']), []).append(key)
        for e in events:
            op, actor, t = e['event'], e['actor'], e['tick']
            if op == 'queued':
                ids = pending.get((actor, e['item']))
                key = ids.pop(0) if ids else None
                self.queues.setdefault(actor, []).append(key)
                if key is not None:
                    self.jobs[key].update(paid=t, cost=list(e['cost']))
            elif op in ('trained', 'cancelled', 'researched'):
                if op == 'researched':
                    # The simulator omits the producer ID on this event.
                    matches = [a for a, ids in self.queues.items() if ids and ids[0] is not None
                               and (self.jobs[ids[0]]['owner'], self.jobs[ids[0]]['item'])
                               == (e['owner'], e['item'])]
                    if len(matches) != 1:
                        continue
                    actor = matches[0]
                q = self.queues.get(actor, [])
                index = e.get('index', 0)
                if not 0 <= index < len(q):
                    continue
                key = q.pop(index)
                if key is None:
                    continue
                job = self.jobs[key]
                if op == 'cancelled':
                    job.update(cancelled=t, refund=list(e.get('refund', ())))
                else:
                    require(job['owner'] == e['owner'] and job['paid'] is not None,
                            'unmatched production completion')
                    job.update(completed=t, unit=e.get('target'), produced=e.get('kind_name', e.get('item')))
                    if job['unit'] and job['destination'] is not None:
                        self.travelling[job['unit']] = key
            elif op == 'death':
                self.commands.pop((e.get('owner'), actor), None)
                keys = self.queues.pop(actor, [])
                if actor in self.travelling:
                    keys.append(self.travelling.pop(actor))
                for key in keys:
                    if key is not None:
                        self.jobs[key]['lost'] = t
        require(not any(pending.values()), 'accepted production lacks a payment event')
        for v in views:
            for unit in v.own:
                if unit.id not in self.travelling:
                    continue
                job = self.jobs[self.travelling[unit.id]]
                if v.owner == job['owner'] and dist(unit.pos, job['destination']) <= 6:
                    # First observed within six tiles of the decision's recorded
                    # contact. A later contact cannot move this finish line.
                    job['arrived'] = v.tick
                    del self.travelling[unit.id]

    def summary(self):
        trains = [job for job in self.jobs if job['verb'] == 'train']
        return dict(submissions=len(self.rows), overridden=sum(len(r['overridden']) for r in self.rows),
                    replaced=sum(len(r['replaced']) for r in self.rows),
                    rejected=sum(not a['accepted'] for r in self.rows for a in r['receipts']),
                    requested=len(trains), accepted=sum(j['accepted'] for j in trains),
                    **{k: sum(j[k] is not None for j in trains)
                       for k in ('paid', 'cancelled', 'completed', 'arrived', 'lost')})
