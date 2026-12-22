"""Test the census independently of the game, simulator checkout and external scripts."""
import json
from unittest import TestCase

from tools.per_xs_host import LOGIC, RECEIPT, scan


class PerXsHostTest(TestCase):
    vocab = {'fact': {'true', 'goal'} | LOGIC, 'action': {'set-goal', 'up-modify-goal'}}

    def test_role_and_nested_rule_membership(self):
        result = scan([b'''
            ; (defrule (bad) => (bad))
            #load-if-defined FOO
            (defrule (or (true) (up-modify-goal 1 c:+ 1)) => (up-modify-goal 1 c:+ 1)
                     (missing) (missing))
            #else
            (defrule (true) => (set-goal 1 0))
            #end-if
        '''], [], self.vocab, set())
        self.assertEqual(2, result['rules'])
        self.assertEqual(1, result['rules_with_gap'])
        self.assertEqual({'fact:up-modify-goal': 1, 'action:missing': 2}, result['missing'])
        self.assertEqual({'+': 2}, result['modify_tokens'])
        self.assertEqual(8, result['sites'])
        self.assertEqual(3, result['missing_sites'])

    def test_callback_sites_and_comments(self):
        result = scan([b'''
            (defrule (xs-script-call "One") => (xs-script-call "One"))
            (defrule (true) => (xs-script-call "Two") (log "(missing)"))
        '''], [b'''
            /* void Two() { xsGetGoal(1); } */
            void One() { xsSetGoal(1, 5); } // xsSetGoal(1, 2);
            string v = "xsGetGoal(2)";
        '''], self.vocab, set())
        self.assertEqual(dict(sites=3, literal_targets=2, declared_targets=1, functions=1,
                              api_sites={'xsSetGoal': 1}), result['xs'])
        self.assertNotIn('action:missing', result['missing'])

    def test_literal_names_are_not_signature_validation(self):
        result = scan([b'(defconst sn-unused 6) (defrule (true) => (set-goal sn-x wrong))'],
                      [], self.vocab, {'sn-x'})
        self.assertEqual(0, result['rules_with_gap'])
        self.assertEqual(1, result['named_sn_in_rules'])
        self.assertEqual(1, result['active_sn_names'])
        with self.assertRaises(ValueError):
            scan([b'(defconst value 1)'], [], self.vocab, set())

    def test_shared_gaps_in_published_estimate(self):
        samples = json.loads(RECEIPT.read_text(encoding='utf8'))['samples']
        core, k, mirror, stock = (set(samples[key]['missing'])
                                  for key in ('core060', 'net075', 'mirror010f', 'official'))
        self.assertLessEqual(core, k)
        self.assertEqual((103, 100, 231), (len(k & mirror), len(k & stock), len(k | mirror | stock)))
        self.assertEqual({'action:up-store-tech-name'}, mirror - k - stock)
        self.assertEqual(62, sum(samples['mirror010f']['missing'][name] for name in mirror - k))

    def test_frozen_receipt_cross_checks(self):
        def read(filename):
            return json.loads(RECEIPT.with_name(filename).read_text(encoding='utf8'))

        samples = read(RECEIPT.name)['samples']
        for name, item in samples.items():
            with self.subTest(name=name):
                self.assertEqual(sum(item['missing'].values()), item['missing_sites'])
                self.assertEqual(len(item['missing']), item['missing_names'])
                self.assertLessEqual(item['rules_with_gap'], min(item['rules'], item['missing_sites']))
        profiles = read('profiles.json')['entries']
        for name, source in [('control056', 'AB-Control 0.5.6'), ('mirror010f', 'Immortal v0.10f'),
                             ('official', 'Official all branches')]:
            row = profiles[source]
            self.assertEqual(row['sha256'], samples[name]['per_sha256'])
            self.assertEqual(row['counts']['defrule'], samples[name]['rules'])
        self.assertEqual(profiles['Official all branches']['tree_sha256'], samples['official']['tree_sha256'])
        core = read('ab-core-inventory.json')
        net = read('ab-net-075-selection.json')['package']
        self.assertEqual(core['per_sha256'], samples['core060']['per_sha256'])
        self.assertEqual(net['per_sha256'], samples['net075']['per_sha256'])
        self.assertEqual([net['xs_sha256']], samples['net075']['xs_sha256'])
        self.assertEqual(net['inventory']['rules'], samples['net075']['rules'])
