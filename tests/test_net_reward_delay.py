from copy import deepcopy
import unittest

from tools import net_reward_delay as run, net_reward_delay_report as report


def point(t):
    s = dict(loss=0, stock=300, paid=0, cargo=0, hp=300, miners=4, delivered=0, military=0,
             made=0, workers=0)
    return dict(time=t, own=s.copy(), other=s.copy(), outpost_hp=500)


def fixture():
    future = {}
    for threat in run.FUTURES:
        paths = {}
        for plan in run.PATHS:
            times = {}
            for t in (72,108,144):
                p = point(t)
                if plan.endswith('_army'):
                    p['own']['made'] = 2
                if plan.endswith('_worker'):
                    p['own']['workers'] = 1
                if threat == 'raid':
                    p['outpost_hp'] = 80
                if plan.startswith('later_'):
                    p['own']['stock'] += 9
                if threat == 'bypass' and plan=='now_army':
                    p['own']['stock'] += 50
                times[str(t)] = p
            paths[plan] = times
        x = [0]*19+[1]
        x[7] = int(threat!='quiet')
        future[threat] = dict(visible=x, paths=paths, choice=run.respond(x))
    return dict(job=dict(seed=10), result=dict(x=[0]*20, results=future, initial=point(0),
                outpost_hp=500, checksum='a'*64))


class TimingCheck(unittest.TestCase):
    def test_initial_plans_are_distinct(self):
        dev = run.protocol(smoke=True)
        formal = run.protocol()
        seeds = lambda plan: [j['seed'] for j in plan['jobs']]
        self.assertFalse(set(seeds(dev)) & set(seeds(formal)))
        self.assertEqual(len(set(seeds(formal))), 40)
        self.assertEqual(sum(j['seat']==2 for j in formal['jobs']),20)

    def test_fixed_view_response_and_pairing(self):
        f = fixture()
        r = report.inspect(f)
        self.assertEqual(r['quiet']['chosen'], 'later_worker')
        self.assertEqual(r['raid']['chosen'], 'later_army')
        self.assertTrue(r['raid']['diversion'])
        self.assertFalse(r['bypass']['diversion'])
        self.assertEqual(r['bypass']['scores']['respond']['capital144'],9)
        out = report.compare([r], 'bypass','capital144')
        self.assertEqual(out['paired_at_half']['now_army']['mean'], -16)
        self.assertEqual(out['mix'][2]['gain'],-16)

    def test_guarded_inputs(self):
        source = fixture()
        for key in ('outpost', 'policy', 'count', 'clock', 'initial'):
            bad = deepcopy(source)
            r = bad['result']['results']['bypass']
            p = r['paths']['now_army']['144']
            if key == 'outpost':
                p['outpost_hp'] = 490
            elif key == 'policy':
                r['choice'] = 'now_army'
            elif key == 'count':
                p['own']['made'] = 0
            elif key == 'clock':
                p['time'] = 100
            else:
                bad['result']['x'][7] = 2
            with self.assertRaises(ValueError):
                report.inspect(bad)
