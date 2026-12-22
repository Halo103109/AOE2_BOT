from copy import deepcopy
import unittest

from tools import net_risk_response as run, net_risk_report as review


def snapshot(t=0):
    s = dict(loss=0, stock=300, paid=0, cargo=0, hp=300, miners=4, delivered=0, military=0,
             made=0, workers=0)
    return dict(time=t, own=s.copy(), other=s.copy(), original=4)


def entry():
    x = [0]*18
    x[9] = 3
    receipts = [dict(unit='skirmisher', paid=[19,26,0,0], duration=26, second=t)
                for t in (0,20)]
    points = {}
    for t in run.HORIZONS:
        p = snapshot(t)
        p['own'].update(made=2,miners=3)
        p['original'] = 3
        points[str(t)] = p
    return dict(follow=20, receipts=receipts, sightings=x, first_loss=40, seen=20, times=points)


class Options(unittest.TestCase):
    def test_coverage(self):
        formal = run.protocol()
        keys = {j['seed'] for j in formal['jobs']}
        self.assertEqual(len(keys),54)
        self.assertTrue(keys.isdisjoint(j['seed'] for j in run.protocol(smoke=True)['jobs']))
        self.assertTrue(keys.isdisjoint(j['seed'] for j in run.delay.protocol()['jobs']))
        self.assertEqual(formal['primary'],review.PRIMARY)
        self.assertEqual(formal['reference'],review.CONTROL)
        self.assertEqual(len(run.OPEN), 9)

    def test_only_current_sighting_changes_an_order(self):
        for order in ('split_seen','wait_seen','split36','wait36'):
            at_contact = order.endswith('seen')
            ids = (1,) if order.startswith('split') else (0,1)
            self.assertEqual(run.response(order,20,0), ())
            self.assertEqual(run.response(order,20,1), ids if at_contact else ())
            self.assertEqual(run.response(order,36,0), ('V',))
            self.assertEqual(run.response(order,36,1), ids)
        for order in ('hold','worker','army','mixed','one'):
            self.assertEqual(run.response(order,20,5),())
        for bad in (0,7,38):
            with self.assertRaises(ValueError):
                run.response('split_seen',bad,1)

    def test_link_price_observation_delivery_and_first_loss(self):
        trial = entry()
        actual = review.inspect('split_seen',trial,snapshot())
        self.assertEqual(actual['warning'],20)
        self.assertEqual(actual['reinforce'],46)
        stats = review.describe([actual])
        self.assertEqual(stats['lost_before_ready'],1)
        for case in ('before','late','unseen','cost','queue','replaced','survival','fear'):
            bad = deepcopy(trial)
            paid = bad['receipts'][1]
            if case=='before':
                paid['second'] = 18
            elif case=='late':
                bad['follow'] = 22
            elif case=='unseen':
                bad['sightings'][9] = 0
            elif case=='cost':
                paid['paid'][1] = 25
            elif case=='queue':
                bad['times']['144']['own']['made'] = 1
            elif case=='replaced':
                bad['times']['72']['original'] = 2
            elif case=='survival':
                bad['times']['144']['original'] = 4
            else:
                bad['first_loss'] = None
            with self.subTest(case=case), self.assertRaises(ValueError):
                review.inspect('split_seen',bad,snapshot())

    def test_one_bad_scenario_cannot_be_compensated_by_another(self):
        case = dict(ci95={'army':dict(mean=90,ci95=[0,130])},
                    vs_army={'split_seen':dict(workers=dict(new_zero=0),original=dict(delta=0.0))})
        rows = {k:deepcopy(case) for k in run.delay.FUTURES}
        self.assertEqual(review.flags(rows),[])
        rows['raid']['vs_army']['split_seen']['workers']['new_zero'] = 1
        rows['bypass']['ci95']['army']['ci95'][0] = -1.
        self.assertEqual(review.flags(rows),['raid:additional wipeout','bypass:capital lower bound'])
