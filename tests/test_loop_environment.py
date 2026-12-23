from copy import deepcopy
import json
import unittest

from loop_cases import ENGINE, REFERENCE, SIM, complete, micro, scenario
from training.loop import data
from training.loop.actions import Menu
from training.loop.branches import intervene, paired_labels
from training.loop.observation import FIELDS, HISTORY, frame
from training.loop.protocol import digest, sealed
from training.loop.runner import Binding, Runner
from training.loop.splits import check, partition


class AlwaysRequest:
    def __call__(self, view):
        from sim.model import Order
        return tuple(Order(u.id, 'train', item='archer') for u in view.own if u.kind == 'range')


class Timer:
    def __init__(self, start=0):
        self.clock = start

    def __call__(self, view):
        self.clock += 1
        return ()


@SIM
class RunnerTest(unittest.TestCase):
    def test_private_history_excludes_hidden_truth(self):
        config = scenario()
        config['units'][-1].update(pos=[39.5, 17.5])
        a = micro(config, period=3)
        config['units'][-1]['kind'] = 'knight'
        b = micro(config, period=3)
        self.assertNotEqual(a.match, b.match)
        for _ in range(2):
            pa, pb = a.preview(1), b.preview(1)
            self.assertEqual(pa, pb)
            self.assertEqual(len(pa['x']), len(FIELDS)*HISTORY)
            self.assertEqual(pa['x'][-len(FIELDS)+FIELDS.index('visible_screens')], 0.)
            a.step(ticks=6)
            b.step(ticks=6)
        with self.assertRaises(TypeError):
            frame(a.session._world, a.rules)

    def test_escrow_no_duplicate_or_unaffordable_line(self):
        run = micro()
        view = run.session.observe(1)
        menu = Menu(view, run.rules, [], reserve=view.stock)
        self.assertEqual(list(menu.options), [0])
        self.assertEqual(menu.select(3)[0].index, 0)
        self.assertEqual(menu.select(3)[1], 'resources-or-escrow')
        self.assertEqual(menu.select(-1)[1], 'invalid-action')
        new = Menu(view, run.rules, AlwaysRequest()(view))
        self.assertEqual(new.resolve(('archer_full', 'base')), 0)
        self.assertEqual(new.options[1].orders, ())
        self.assertEqual(len(new.options[1].removed), 2)
        self.assertEqual(len(set(opt.orders for opt in new.options.values())), len(new.options))

    def test_intervention_atomicity_snapshot_and_execution(self):
        run = micro(scenario(55))
        before = run.snapshot()
        with self.assertRaisesRegex(ValueError, 'illegal'):
            run.step({1: 1})
        self.assertEqual(run.snapshot(), before)
        run.step({1: 7})
        self.assertTrue(all(d['source'] == 'synthetic' for d in run.decisions))
        now = run.snapshot()
        with self.assertRaisesRegex(ValueError, 'boundary'):
            run.step({1: 0})
        self.assertEqual(now, run.snapshot())
        other = Runner.restore(json.loads(json.dumps(now)), expected=now['sha256'], engine=ENGINE)
        while not run.session.done:
            run.step()
            other.step()
        self.assertEqual(run.snapshot(), other.snapshot())
        self.assertEqual(run.decisions, other.decisions)
        self.assertEqual(run.ledger.jobs, other.ledger.jobs)
        summary = run.ledger.summary()
        self.assertEqual([summary[x] for x in ('accepted', 'paid', 'completed', 'arrived')], [2, 2, 2, 0])
        self.assertTrue(all(j['decision'] == run.decisions[0]['id'] and j['cost'] for j in run.ledger.jobs))
        self.assertEqual(Runner.restore(run.snapshot()).session.turn, run.session.turn)
        with self.assertRaisesRegex(ValueError, 'unintervened'):
            data.episode(run, 1, 'value')
        now['body']['players']['1']['kind'] = 'fixed'
        self.assertEqual(run.players[1]['kind'], 'base')
        with self.assertRaisesRegex(ValueError, 'digest'):
            Runner.restore(now)
        with self.assertRaisesRegex(ValueError, 'diverged|incomplete'):
            Runner.restore(sealed(now['body']))

    def test_one_order_versus_period_mandate(self):
        key = digest('always')
        for scope in ('order', 'period'):
            opts = dict(kind='base', bottom=key, scope=scope)
            run = micro(subject=opts, bindings={key: Binding(key, AlwaysRequest)})
            run.step({1: 1})
            self.assertEqual(len(run.ledger.jobs), 0)
            run.step()
            self.assertEqual(len(run.ledger.jobs), 2 if scope == 'order' else 0)
            if scope == 'period':
                self.assertEqual(run.ledger.rows[2]['decision'], run.decisions[0]['id'])
            with self.assertRaisesRegex(ValueError, 'missing pinned'):
                Runner.restore(run.snapshot())
            other = Runner.restore(run.snapshot(), bindings={key: Binding(key, AlwaysRequest)})
            self.assertEqual(other.snapshot(), run.snapshot())

    def test_equal_first_orders_different_duration(self):
        from training.loop.branches import intervene
        run = micro(subject=dict(kind='base', scope='period'))
        proposal = run.preview(1)
        self.assertEqual(proposal['orders'][0], proposal['orders'][1])
        rows = intervene(run, 1, [0, 1], until=6)
        self.assertNotEqual(rows[0]['order_digest'], rows[1]['order_digest'])
        self.assertEqual(rows[0]['final'], rows[1]['final'])
        self.assertTrue(paired_labels(rows)[1][0]['censored'])
        short = micro(subject=dict(kind='base', scope='order'))
        self.assertFalse(short.preview(1)['mask'][1])

    def test_dormant_memory_difference_rejected_even_if_orders_match(self):
        key = digest('timer')
        bindings = {key: Binding(key, Timer)}
        run = micro(subject=dict(kind='base', bottom=key), bindings=bindings)
        run.step()
        snapshot = run.snapshot()
        self.assertEqual(Runner.restore(snapshot, bindings).snapshot(), snapshot)
        with self.assertRaisesRegex(ValueError, 'incomplete restoration'):
            Runner.restore(snapshot, {key: Binding(key, lambda: Timer(1))})

    def test_native_three_seat_controller_determinism(self):
        run = Runner(dict(teams=[1, 1, 2], limit_s=6, strategies=['rush', 'balanced', 'boom']),
                     {i: dict(kind='base') for i in (1, 2, 3)}, seed=7, family='3v',
                     salt='test', source='synthetic')
        run.step()
        other = Runner.restore(run.snapshot())
        self.assertEqual(run.step(), other.step())
        self.assertEqual(run.snapshot(), other.snapshot())
        self.assertEqual(len(run.decisions), 3)

    def test_branch_censoring_valid_termination_and_no_mutation(self):
        for decisive in (False, True):
            run = micro(scenario(decisive=decisive))
            original = run.snapshot()
            rows = intervene(run, 1, [12, 13])
            labels, report = paired_labels(rows)
            self.assertEqual(len(labels), 2 if decisive else 0)
            self.assertEqual(report[0]['censored'], not decisive)
            self.assertEqual(run.snapshot(), original)
            self.assertNotEqual(rows[0]['order_digest'], rows[1]['order_digest'])
            self.assertEqual(rows[0]['start'], rows[1]['start'])
            ds = data.dataset('q', episodes=[rows], engine=ENGINE, reference=REFERENCE,
                              split=run.partition, salt=run.salt)
            self.assertEqual(data.validate(ds)['samples'], len(labels))
            with self.assertRaises(ValueError):
                data.validate(ds, for_fit=True)
            mixed = deepcopy(rows)
            mixed[0].update(target='unresolved', score=None)
            self.assertEqual(paired_labels(mixed)[0], [])
            with self.assertRaisesRegex(ValueError, 'incomparable'):
                paired_labels([rows[0], dict(rows[1], continuation='wrong')])
            with self.assertRaisesRegex(ValueError, 'distinct legal'):
                intervene(run, 1, [12, 12])
            if decisive:
                run.step({1: 12})
                self.assertEqual((run.label(1), run.label(2)), ('win', 'loss'))
                self.assertLess(run.session.tick, run.session.interval_ticks)
                self.assertEqual(Runner.restore(run.snapshot()).snapshot(), run.snapshot())

    def test_q_audit_validates_censored_attempts_and_the_parent(self):
        for decisive in (False, True):
            run = micro(scenario(decisive=decisive))
            rows = intervene(run, 1, [12, 13])
            ds = data.dataset('q', episodes=[rows], engine=ENGINE, reference=REFERENCE,
                              split=run.partition, salt=run.salt)
            self.assertEqual(ds['audits'][0]['match'], run.match)
            for change in (dict(action=188), dict(action=True), dict(match=digest('other')),
                           dict(target='technical-failure'), dict(final='bad'), dict(stop=0),
                           dict(order_digest=rows[0]['order_digest'])):
                altered = deepcopy(ds)
                altered['audits'][0]['attempts'][1].update(change)
                with self.subTest(change=change, decisive=decisive), self.assertRaises(ValueError):
                    data.validate(altered)
            altered = deepcopy(ds)
            altered['audits'][0]['bounds'] = {}
            with self.assertRaisesRegex(ValueError, 'bounds'):
                data.validate(altered)
            if decisive:
                altered = deepcopy(ds)
                altered['audits'][0]['continuation'] = digest('other-policy')
                with self.assertRaisesRegex(ValueError, 'branch outcome'):
                    data.validate(altered)

    def test_trajectory_audit_and_disjoint_families(self):
        run = complete(micro(scenario(19)))
        for task in ('value', 'clone'):
            trajectory = data.episode(run, 1, task)
            ds = data.dataset(task, episodes=[trajectory], engine=ENGINE, reference=REFERENCE,
                              split=run.partition, salt=run.salt)
            self.assertEqual(data.validate(ds)['censored'], 1)
            self.assertTrue(all(r['target'] == 'unresolved' for r in ds['rows']))
            self.assertAlmostEqual(sum(r['weight'] for r in ds['rows']), len(ds['rows']))
            ds['rows'][0]['target'] = 'win'
            with self.assertRaisesRegex(ValueError, 'outcome mismatch'):
                data.validate(ds)
        with self.assertRaisesRegex(ValueError, 'on-policy'):
            data.episode(run, 1, 'ppo', behavior=REFERENCE)
        with self.assertRaisesRegex(ValueError, 'reserved'):
            micro(seed=807063)
        row = run.decisions[0]
        with self.assertRaisesRegex(ValueError, 'leaks'):
            check([row, dict(row, match='b', family='other', split=partition('other', run.salt))],
                  salt=run.salt)
        with self.assertRaisesRegex(ValueError, 'not simulator'):
            check([dict(row, source='real')], salt=run.salt)


if __name__ == '__main__':
    unittest.main()
