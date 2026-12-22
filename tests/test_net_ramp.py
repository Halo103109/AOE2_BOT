import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools import net_ramp as ramp


class Ramp(unittest.TestCase):
    def test_schedule(self):
        plan = ramp.protocol()
        self.assertEqual(len(plan['jobs']), 96)
        keys = Counter((r['game']['seed'], r['game']['slot'], r['profile']) for r in plan['jobs'])
        self.assertEqual(len(keys), 96)
        self.assertEqual({k[0] for k in keys}, set(range(756000, 756016)))
        for v in plan['jobs']:
            self.assertEqual(len(v['ticks_ms']), 2)

    def test_shift_only_for_the_seat_advancing(self):
        base = {'labor': [[72, 28, 0, 0], [26, 49, 25, 0]]}
        driver = Mock()
        driver.gov.book = base
        driver.side_effect = lambda v: driver.gov.book
        pilot = ramp.Shift(driver)
        town = SimpleNamespace(kind='town_center', queue=['villager'])
        view = SimpleNamespace(age=1, own=[town])
        self.assertIs(pilot(view), base)
        town.queue = ('feudal',)
        self.assertEqual(pilot(view)['labor'], [[16, 59, 25, 0], [26, 49, 25, 0]])
        self.assertIs(driver.gov.book, base)
        self.assertEqual(base['labor'][0], [72, 28, 0, 0])
        view.age = 2
        self.assertIs(pilot(view), base)
        view.age = 1
        driver.side_effect = RuntimeError()
        with self.assertRaises(RuntimeError):
            pilot(view)
        self.assertIs(driver.gov.book, base)

    def test_matched_deltas_and_missing_check(self):
        plan = ramp.protocol()
        rows = []
        for j in plan['jobs']:
            slot = j['game']['slot']
            result = [dict(world_ms=t, source='sim',
                           players=[dict(slot=slot, **dict.fromkeys(ramp.pace.FIELDS,
                                            slot + int(j['profile']=='shift')))]) for t in j['ticks_ms']]
            rows.append(dict(job=j, result=result))
        with patch.object(ramp.net_study, 'read', return_value=(dict(plan, files={}), rows)):
            out = ramp.summarize(None)
            for point in out['checkpoints']:
                self.assertEqual(point['paired_openings'], 32)
                for v in point['profiles']['shift'].values():
                    self.assertEqual(v['delta_vs_tempo'], 1)
                    self.assertEqual(v['mean'], 2.5)
            rows[10]['result'].pop()
            with self.assertRaises(ValueError):
                ramp.summarize(None)
