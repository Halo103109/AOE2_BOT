import json
import unittest

from tools import native_inventory as inv


class Inventory(unittest.TestCase):
    def test_snapshot_covers_every_address_exactly_once(self):
        data = json.loads(inv.CHECKS.read_bytes())
        self.assertEqual(data['rules'], 8715)
        self.assertEqual(data['remaining'], 1285)
        self.assertEqual(data['per_sha256'], json.loads(inv.native_core.CHECKS.read_bytes())['per_sha256'])
        groups = data['groups']
        self.assertEqual(set(groups), set(inv.LABELS))
        roles = [role for start, end, role, _ in inv.layout() for _ in range(start, end)]
        self.assertEqual(len(roles), inv.SIZE)
        for role, group in groups.items():
            self.assertEqual(group['rules'], roles.count(role))
            self.assertEqual(group['functions'], roles[1:inv.MAIN].count(role))
            self.assertEqual(group['main'], roles[inv.MAIN:].count(role))
            self.assertEqual(group['entry'], int(role == roles[0]))
        self.assertEqual(groups['micro']['functions'], 2093)
        self.assertEqual(sum(g['direct_orders'] for g in groups.values()), 276)

    def test_elements_logical_operators_comments_and_order_multiplicity(self):
        s = b'''; (defrule (true) => (do-nothing))
        (defrule (not (or (true) (true))) => (chat-to-all "galley; (up-jump-rule 1)"))
        (defrule (true) => (up-target-point 0 a b c) (up-target-objects 0 a b c))
        (defrule (true) => (up-jump-direct c: 0))
        '''
        data = inv.checked(s)
        self.assertEqual((data['rules'], data['elements'], data['max_elements']), (3, 10, 5))
        f = data['footprints']
        self.assertEqual((f['jumps'], f['jump_only_action'], f['navy_terms']), (1, 1, 0))
        self.assertEqual((f['direct_orders'], f['direct_rules']), (2, 1))

    def test_capacity_checks_the_actions_too(self):
        def make(n):
            return '(defrule (true) => ' + '(do-nothing)' * (n - 1) + ')'
        self.assertEqual(inv.measure(make(32))['full_rules'], 1)
        self.assertEqual(inv.measure(make(2) * 10000)['remaining'], 0)
        for text in (make(33), make(2) * 10001, '', '(defrule (true))'):
            with self.assertRaises(ValueError):
                inv.measure(text)
