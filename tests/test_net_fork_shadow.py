import json
import re
import unittest

from tools import (net_ablation as parent, net_fork_session as session,
                   net_fork_shadow as k, net_fork_wire as wire, net_fork_per as f,
                   net_fork_xs as xs, net_link)
from tests.test_net_fork_wire import house, early, fork, order
from tests.test_net_fork_per import network


class TestObserver(unittest.TestCase):
    def test_observer_only(self):
        end, body = k.layout()
        self.assertEqual((end, len(k.TRACE)+2, k.HEAD), (9253, wire.FRAME.size//4, wire.HEAD))
        self.assertEqual(len(f.rules()), 8)
        self.assertEqual(body.count(b'(defrule'), 13)
        self.assertEqual(body.count(b'(xs-script-call "abFork")'), 1)
        writes = {int(n) for n in re.findall(rb'\(up-modify-goal (\d+)', body)}
        private = set(xs.INPUTS+xs.SCORES+f.RAW+(f.VALID,f.ADVICE,xs.ACK))
        self.assertTrue(writes <= private)
        self.assertFalse({b'up-train',b'up-build',b'up-modify-sn',b'up-target-object'}
                         & set(re.findall(rb'\(([^\s)]+)', body)))

    def test_audit_pairs_eligible_only(self):
        model = network(-3,4)
        original = house()+early()+order()+house(2)
        raw = house()+early()+fork()+order()+house(2)
        previous, examples = session.audit(raw, model)
        self.assertEqual(previous, original)
        self.assertEqual(examples[0]['advice'], 1)
        with self.assertRaises(ValueError):
            session.audit(original, model)
        with self.assertRaises(ValueError):
            session.audit(raw, network(-3,5))
        _, records = session.audit(house()+early(civ=1)+order()+house(2), model)
        self.assertFalse(records)

    def test_archive_if_local(self):
        path = net_link.ARC_ARCHIVE.with_name(parent.identity('net')[1]+'.zip')
        if not path.is_file():
            self.skipTest('local J2 package not installed in this checkout')
        b, info = k.build(path.read_bytes(), network(9,-2))
        lock = json.loads(parent.LOCK.read_bytes())
        self.assertEqual(info['direct_orders'], lock['inventory']['footprints']['direct_orders'])
        self.assertEqual(info['inventory']['rules'], info['prior_rules']+13)
        self.assertFalse(info['new_order_authority'])
        self.assertEqual(info['zip_sha256'], parent.sha(b))
        with self.assertRaises(ValueError):
            k.build(path.read_bytes()+b' ', network())
