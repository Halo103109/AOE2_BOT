"""Offline unit tests for tools.bridge_audit using synthetic appended rules only."""
from __future__ import annotations

import unittest

from tools.bridge_audit import audit

START = 8867
OBSERVE = '''; AB63 observation rules (comment with (chat-to-all "x") and ")
(defrule
  (true)
=>
  (up-modify-goal 12210 s:= sn-focus-player-number)
  (set-strategic-number sn-focus-player-number 2)
  (up-full-reset-search)
  (up-find-remote c: villager-class c: 20)
  (up-find-local c: town-center c: 1)
  (up-find-resource c: wood c: 10)
  (up-filter-distance c: -1 c: 12)
  (up-filter-status c: status-ready c: list-active)
  (up-set-target-object search-remote c: 0)
  (up-get-object-data object-data-hitpoints 12300)
  (up-get-search-state 12204)
  (up-get-point position-self 12220)
  (up-set-target-point 12220)
  (up-modify-sn sn-focus-player-number g:= 12210))
(defrule
  (up-compare-goal 12300 c:> 0)
  (not (goal 12701 2))
=>
  (up-get-fact unit-type-count villager 12801)
  (up-modify-goal 12208 g:= 12300)
  (xs-script-call "abObserve")
  (up-log-data 0 "AB63 %d" g: 12208)
  (up-jump-direct c: 8867))
(defrule (and (true) (game-time >= 0)) => (do-nothing) (up-jump-direct c: 8869)) ; done
'''


def rule(facts='(true)', actions='(do-nothing)'):
    return f'(defrule {facts} => {actions})\n'


class BridgeAuditTests(unittest.TestCase):
    def reject(self, text, start=START):
        with self.assertRaises(ValueError):
            audit(text, start)

    def test_legal_multi_rule_observation_lf_and_crlf(self):
        for text in (OBSERVE, OBSERVE.replace('\n', '\r\n')):
            result = audit(text, START)
            self.assertEqual(result['rules'], 3)
            self.assertEqual(result['jumps'], [8867, 8869])
            self.assertEqual(result['calls'], ['abObserve'])
            self.assertEqual(result['writes'][:3], [12204, 12205, 12206])
            self.assertIn(12221, result['writes'])
            self.assertEqual(result['focus'], 2)

    def test_command_hidden_on_same_line(self):
        self.reject(rule(actions='(do-nothing)(chat-to-all "hi")'))
        self.reject(rule(actions='(do-nothing) (resign)'))
        self.reject(rule() + '(defrule (true) => (do-nothing)) (load "x")')
        self.reject(rule(actions='(up-find-local c: 83 c: 1) (up-target-objects 0 action-default -1 -1)'))

    def test_write_in_facts_area(self):
        self.reject(rule(facts='(true) (set-goal 12300 1)'))
        self.reject(rule(facts='(not (up-modify-goal 12300 c:= 1))'))
        self.reject(rule(facts='(goal 12300 1 2)'))

    def test_indirect_or_out_of_range_jumps(self):
        self.reject(rule(actions='(up-jump-direct g: 12300)'))
        self.reject(rule(actions='(up-jump-dynamic c: 1)'))
        self.reject(rule(actions='(up-jump-direct c: next-rule)'))
        self.reject(rule(actions='(up-jump-direct c: 8866)'))
        self.reject(rule(actions='(up-jump-direct c: 8869)') + rule())
        self.assertEqual(audit(rule(actions='(up-jump-direct c: 8868)') + rule(), START)['jumps'], [8868])

    def test_forged_quotes_and_strings(self):
        self.reject(rule(actions='(xs-script-call "abX\\" (chat-to-all \\"y")'))
        self.reject(rule(actions='(xs-script-call "abX) (resign) (do-nothing "abY")'))
        self.reject(rule(actions='(xs-script-call "evil")'))
        self.reject(rule(actions='(xs-script-call abStatic)'))
        self.reject(rule(actions='(up-log-data 0 "AB63 %d" g: 12209)'))
        self.reject(rule(actions='(up-log-data 1 "AB63 %d" g: 12208)'))
        self.reject(rule(actions='(do-nothing "=>")'))
        self.reject(rule() + '(defrule (true) => (do-nothing) "unclosed)')
        # Quotes and parentheses inside comments are ignored.
        self.assertEqual(audit(rule() + '; ) (resign) "\n', START)['rules'], 1)

    def test_goal_and_sn_writes_limited(self):
        self.reject(rule(actions='(set-goal 12199 1)'))
        self.reject(rule(actions='(up-get-search-state 13997)'))
        self.reject(rule(actions='(up-get-point position-self 13999)'))
        self.reject(rule(actions='(up-modify-goal g:12300 c:= 1)'))
        self.reject(rule(actions='(up-modify-goal 12300 c:chat 1)'))
        self.reject(rule(actions='(up-set-indirect-goal c: 12300 c: 1)'))
        self.reject(rule(actions='(set-strategic-number sn-maximum-food-drop-distance 5)'))
        self.reject(rule(actions='(up-modify-sn sn-focus-player-number c:+ 1)'))
        self.reject(rule(actions='(set-signal 1)'))
        self.reject(rule(actions='(up-reset-unit c: 83)'))
        self.assertEqual(audit(rule(actions='(up-get-search-state 13996)'), START)['writes'], [13996, 13997, 13998, 13999])

    def test_structure_and_input_guards(self):
        for text in ('', '; only comment\n', '(defconst x 1)\n', '(include "a.xs")\n',
                     '(defrule => (do-nothing))\n', '(defrule (true) =>)\n',
                     '(defrule (true) (do-nothing))\n', '(defrule (true) => => (do-nothing))\n',
                     '#load-if-defined X\n' + rule(), rule() + ')', '(' + rule(),
                     rule().replace('\n', '\r'), rule(actions='(chat-to-all "é")')):
            self.reject(text)
        self.reject(rule(), start=-1)
        self.reject(rule(), start=True)
        self.reject(rule().encode(), start=START)

    def test_case_insensitive_heads(self):
        result = audit('(DEFRULE (TRUE) => (Up-Jump-Direct C: 8867) (Do-Nothing))\n', START)
        self.assertEqual((result['rules'], result['jumps']), (1, [8867]))


if __name__ == '__main__':
    unittest.main()
