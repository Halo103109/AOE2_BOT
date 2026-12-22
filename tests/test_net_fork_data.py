from copy import deepcopy
import unittest

from tests.test_net_branch_value import seat
from tests.test_net_fork_per import network
from tools import (net_branch_value, net_decode, net_fork, net_fork_data as data,
                   net_league as league)


def fixture():
    game = league.games([751000])[0]
    job = dict(game=game, profile='league', mode='1v1', split='train', verify=False)
    raw = [4,0,0,3,0,0,100,32,50,2,0,900]
    old = [0,0,4,0,0,0,0,3,0,0,0,0]
    frame = dict(tick=1800, actor=1, target=2, start='a'*64, x=net_fork.encode(raw), raw=raw,
                 prior_x=old, blockers=['wood'], budget=[100,32,50,0],
                 scores=net_decode.score(network(),old))

    def endpoint(kind, cost):
        report = dict(seed=751000, status='timeout', tick=2160, time=1080, winners=[],
                      players={'1':seat(1,loss=cost), '2':seat(2,loss=30)})
        return dict(report=report, checksum='b'*64, trained=dict(kind=kind,tick=1870))

    a, b = endpoint('archer',35), endpoint('skirmisher',15)
    delta = net_branch_value.evaluate(a['report'], b['report'], slot=1)
    v = dict(schema='ab.forks.v1', game=game, source='simulation', hz=2, horizon=180,
             order_cutoff=1800, opportunity_cap=4, verified_reference=False, profile='league',
             orders=1, samples=[dict(frame=frame, bow=a, skirm=b, delta=delta)])
    return job,v


class ExamplesTest(unittest.TestCase):
    def test_prior_gate_and_forecast_separate(self):
        job,v = fixture()
        row, = data.examples(job,v,network())
        self.assertEqual(row['gain'],20)
        self.assertEqual(row['parts'], dict(own_saved=20, enemy_extra=0, exchange=20))
        self.assertTrue(row['comparable'])
        self.assertFalse(row['rule'])
        v['samples'].clear()
        self.assertFalse(list(data.examples(job,v,network())))

    def test_rejects_mixed_or_invalid_branch(self):
        job,original = fixture()
        for change in [lambda s:s['frame'].update(target=1),
                       lambda s:s['frame'].update(x=[0]*12),
                       lambda s:s['frame'].update(scores=[0,0,0,1]),
                       lambda s:s['frame'].update(blockers=[]),
                       lambda s:s['frame'].update(budget=[110,32,50,0]),
                       lambda s:s['delta'].update(exchange=25),
                       lambda s:s['skirm']['report'].update(seed=1),
                       lambda s:s['bow']['report'].update(tick=2161),
                       lambda s:s['bow']['trained'].update(tick=1700)]:
            v = deepcopy(original)
            change(v['samples'][0])
            with self.assertRaises(ValueError):
                list(data.examples(job,v,network()))
        original['orders'] = 2
        original['samples'] *= 2
        with self.assertRaises(ValueError):
            list(data.examples(job,original,network()))
