from copy import deepcopy
import unittest

from tests.test_net_branch_value import seat
from tests.test_net_fork_per import network
from tools import net_decode, net_fork, net_horizon as study, net_horizon_report as audit


def fixture():
    job = study.protocol(smoke=True)['jobs'][0]
    g = job['game']
    x = [0,0,6,2,0,1,1,3,0,0,0,0]
    raw = [6,2,1,3,1,0,220,60,45,5,1,900]
    tick, hz = 1800, 2
    order = dict(tick=tick, actor=7, item='archer', inputs=x, blocked=[], target=2,
                 scores=net_decode.score(network(), x), budget=[200,60,45,0])
    frame = dict(tick=tick, actor=7, target=2, raw=raw, x=net_fork.encode(raw), start='a'*64,
                 blockers=[], prior_x=x, scores=order['scores'], budget=order['budget'])

    def outcome(sec, enemy, winner=None):
        return dict(seed=g['seed'], status='win' if winner else 'timeout',
                    players={'1':seat(1,loss=50), '2':seat(2,loss=enemy)},
                    tick=sec*hz, time=sec, winners=[] if winner is None else [winner])

    def branch(item, extra, winner):
        return dict(end=outcome(2500, 150, winner), checksum='0'*64,
                    points={str(d):outcome(900+d, 50+extra) for d in study.DELAYS},
                    hashes={str(d):'1'*64 for d in study.DELAYS},
                    trained=dict(tick=tick+70, kind=item))

    result = dict(game=g, profile=job['profile'], orders=[order], frame=frame, hz=hz,
                  source='simulation', end_search=tick, archer=branch('archer',0,1),
                  skirmisher=branch('skirmisher',70,2))
    return job, result


class Horizon(unittest.TestCase):
    def test_disjoint_profile_and_map_schedule(self):
        plan = study.protocol()
        smoke = study.protocol(smoke=True)
        self.assertFalse(set(plan['seeds']) & set(smoke['seeds']))
        self.assertEqual(len(plan['jobs']), 96)
        for seed in plan['seeds']:
            rows = [j for j in plan['jobs'] if j['game']['seed'] == seed]
            self.assertEqual(len({j['profile'] for j in rows}), 1)
            self.assertEqual(sorted(j['game']['slot'] for j in rows), [1,1,2,2,3,4])
            self.assertTrue(all(not j['verify'] for j in rows))

    def test_better_exchange_but_worse_ending(self):
        job, result = fixture()
        row = audit.extract(job, result, network())
        v = audit.summarize([row])
        self.assertEqual(v['terminal_bounds']['worse'], 1)
        self.assertEqual(v['exchange']['180']['mean'], 70)
        self.assertEqual(v['signs_vs_180']['terminal']['reverse'], 1)
        self.assertEqual(v['signs_vs_180']['360']['agree'], 1)
        self.assertEqual(v['coverage']['own_skirm'], 1)
        self.assertEqual(v['coverage']['enemy_spear'], 1)

    def test_no_treatment_is_structural_zero_not_win_or_draw(self):
        job, s = fixture()
        s.update(orders=[], frame=None)
        for item in net_fork.NAMES:
            s.pop(item)
        result = audit.summarize([audit.extract(job, s, network())])
        self.assertEqual(result['terminal_bounds']['untouched'], 1)
        self.assertEqual(result['terminal_bounds']['equal'], 0)
        self.assertEqual(result['terminal_bounds']['lower'], 0)
        self.assertEqual(result['signs_vs_180'], {})

    def test_early_end_and_unresolved_branch(self):
        job, s = fixture()
        a, b = s['archer'], s['skirmisher']
        a['end'].update(tick=2000, time=1000)
        for key in ('180','360'):
            a['points'].pop(key)
            a['hashes'].pop(key)
        b['end'].update(tick=9000, time=4500, winners=[], status='timeout')
        result = audit.summarize([audit.extract(job, s, network())])
        self.assertEqual(result['terminal_bounds']['lower'], -1)
        self.assertEqual(result['terminal_bounds']['upper'], 0)
        self.assertEqual(result['signs_vs_180']['terminal']['missing'], 1)
        self.assertEqual(set(result['exchange']), {'60'})

    def test_rejects_ineligible_repeated_or_unmatched_windows(self):
        job, s = fixture()
        for edit in [lambda v:v.update(frame=None), lambda v:v['orders'].append(s['orders'][0]),
                     lambda v:v['frame'].update(actor=23),
                     lambda v:v['orders'][0].update(blocked=['food']),
                     lambda v:v['archer']['points'].pop('60'),
                     lambda v:v['archer']['points']['180'].update(time=1330),
                     lambda v:v['skirmisher']['end'].update(seed=100),
                     lambda v:v['skirmisher']['trained'].update(kind='archer')]:
            value = deepcopy(s)
            edit(value)
            with self.assertRaises(ValueError):
                audit.extract(job, value, network())
