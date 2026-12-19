from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.package_pending import NAME, assemble
from tools.package_roster import SHELF, bundles
from tools.pending import learned
from tools.per_vm import Machine
from training.pending_check import REPORT
from training.pending_eval import MODES, run_orders, script
from training.pending_fit import POLICY, SEEDS, train
from training.pending_world import ARMS, check, draw, payoff, release
from training.per_eval import setup


class PendingTests(unittest.TestCase):
    def test_volley_cache_obeys_collection_and_wounds(self):
        self.assertEqual(check(n=20), 480)

    def test_recruit_is_not_available_until_finished(self):
        s = draw(15398, 72, 0, balanced=True)
        old = s.at(0)
        np.testing.assert_equal(old['queue'], True)
        for t in (1, 2):
            see = s.at(t)
            complete = s.due <= 15*t
            np.testing.assert_equal(see['soldiers'], s.world.soldiers+complete)
            np.testing.assert_equal(see['queue'], ~complete)
            np.testing.assert_equal(see['total']-see['soldiers'], s.world.garrison)
        np.testing.assert_equal(s.at(2)['state'], -1)
        with self.assertRaises(ValueError):
            draw(584, 73, 1, balanced=True)

    def test_missing_worker_earns_zero(self):
        s = draw(139, 20, 2, loss=1.)
        t, count = release(s, 1)
        np.testing.assert_equal(t, -1)
        for v in payoff(s, t, count).values():
            np.testing.assert_equal(v, 0)

    def test_state_checkpoint_and_changed_config(self):
        with TemporaryDirectory() as d:
            names = [Path(d)/k for k in ('a.json', 'b.json')]
            original = train(names[0], SEEDS, 768)
            self.assertIsNone(train(names[1], SEEDS, 768, limit=6))
            self.assertEqual(train(names[1], SEEDS, 768), original)
            with self.assertRaises(ValueError):
                train(names[1], SEEDS, 960)
            raw = json.loads(names[1].read_text())
            raw['records'][0]['seed'] += 1
            names[1].write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                train(names[1], SEEDS, 768)

    def test_queue_policy_rejects_mutated_actions(self):
        with TemporaryDirectory() as d:
            out = Path(d)/'policy.json'
            raw = json.loads(POLICY.read_text())
            waiting = raw['policy']['0'][ARMS[0]]['wait']
            waiting[0] = not waiting[0]
            out.write_text(json.dumps(raw))
            (Path(d)/'traces.json').write_bytes(POLICY.with_name('traces.json').read_bytes())
            with self.assertRaises(ValueError):
                learned(out)

    def test_every_mode_replays(self):
        scene = draw(93554, 144, 1, balanced=True)
        for mode in MODES:
            run_orders(scene, mode)

    def test_canceled_queue_or_another_line_does_not_keep_army_home(self):
        for mixed in (False, True):
            vm = Machine(script('learned'), 1)
            x = setup(1, 1, (3,))
            x['game-time',] = 1200
            x['worker-xy',] = np.full((1, 9, 2), 90)
            x['worker-visible',] = np.ones((1, 9), bool)
            x['military-population',] = 8
            x['unit-type-count', '38'] = 3
            x['unit-type-count-total', '38'] = 4
            x['players-unit-type-count', '93'] = np.full((1, 9), 4)
            vm.scan(x)
            self.assertFalse(vm.signals.troops[0])
            x['game-time',] = 1215
            if mixed:
                x['unit-type-count', '24'] = 3
            else:
                x['unit-type-count-total', '38'] = 3
            vm.scan(x)
            self.assertEqual(vm.signals.troops[0], 3)
            self.assertEqual(vm.signals.sent[0], 38)

    def test_package_matches_independent_results(self):
        status = json.loads(REPORT.read_text())
        self.assertTrue(status['passed'] and all(status['gates'].values()))
        with TemporaryDirectory() as d:
            report = assemble(Path(d))
            self.assertEqual(report['selection'], status['selection'])
            for tmp, archived, digest in zip(bundles(d, NAME), bundles(SHELF, NAME), status['archives']):
                self.assertEqual(tmp.read_bytes(), archived.read_bytes())
                self.assertEqual(sha256(archived.read_bytes()).hexdigest(), digest)
