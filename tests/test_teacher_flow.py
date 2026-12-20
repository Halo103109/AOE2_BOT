"""Synthetic PER forms only. No third-party scripts, network or runtime engine."""
import json
import unittest
from unittest.mock import patch

from tools import teacher_flow as flow


def rule(*actions, condition='(true)'):
    return '(defrule ' + condition + ' => ' + ' '.join(actions) + ')'


def scan(*forms):
    return flow.analyze('\n'.join(forms).encode())


RESET = '(up-reset-search 1 1 1 1)'
RAM = '(up-find-local c: battering-ram c: 2)'
CASTLE = '(up-find-remote c: 82 c: 1)'
SAVE = '(up-create-group 0 0 c: 4)'
RELOAD = '(up-set-group search-local c: 4)'
POINT = '(up-target-point 44 action-move -1 -1)'
LIST = '(up-target-objects 0 action-default -1 -1)'
SINGLE = '(up-target-objects 1 action-default -1 -1)'
STATE = '(up-get-search-state 150)'
SKIP = '(up-jump-direct c: 2)'


class StaticPaths(unittest.TestCase):
    def test_no_condition_comment_or_quoted_commands_and_no_operand_export(self):
        result = scan('; ' + rule(RAM), '(defconst private-constant 82)',
                      rule('(chat-to-all "confidential (up-find-local c: 38 c: 1)")',
                           '(up-find-remote c: private-constant c: 2)', LIST,
                           condition='(not ' + RAM + ')'))
        self.assertEqual(result['counts']['condition_searches'], 1)
        self.assertEqual(result['sources'].keys(), {'remote/castle'})
        self.assertEqual(result['sources']['remote/castle']['target_list']['same_rule'], 1)
        for needle in ('private-constant', 'confidential', 'chat-to-all'):
            self.assertNotIn(needle, json.dumps(result))

    def test_differentiate_index_flags_list_flags_and_filter_reset(self):
        first = scan(rule(RESET, RAM, CASTLE, '(up-reset-search 1 0 1 0)', '(up-reset-filters)', LIST))
        self.assertEqual(first['sources']['local/ram']['object_order']['single_selector'], 1)
        self.assertEqual(first['sources']['remote/castle']['target_list']['single_selector'], 1)
        second = scan(rule(RESET, RAM, CASTLE, '(up-reset-search 0 1 0 1)', LIST))
        self.assertEqual(second['sources']['local/ram'], {'sites': 1})
        self.assertEqual(second['sources']['remote/castle'], {'sites': 1})
        third = scan(rule(RESET, RAM, CASTLE, '(up-reset-search 0 x 0 0)', LIST))
        self.assertNotIn('object_order', third['sources']['local/ram'])
        self.assertIn('target_list', third['sources']['remote/castle'])

    def test_single_selection_is_separate_from_current_remote_list(self):
        select = '(up-set-target-object search-remote g: 52)'
        data = scan(rule(RESET, CASTLE, select, '(up-get-object-data object-data-range 52)',
                         '(up-find-remote c: town-center c: 1)', SINGLE))['sources']
        self.assertIn('read_range', data['remote/castle'])
        self.assertIn('target_selected', data['remote/castle'])
        self.assertNotIn('target_list', data['remote/castle'])
        self.assertNotIn('target_selected', data['remote/town_center'])
        other = scan(rule(CASTLE, select, '(up-set-target-by-id g: 51)', SINGLE))
        self.assertNotIn('target_selected', other['sources']['remote/castle'])
        invalid = scan(rule(CASTLE, '(up-set-target-object search-remote c: -1)', SINGLE))
        self.assertNotIn('target_selected', invalid['sources']['remote/castle'])

    def test_alias_cycles_conflicts_mixed_and_variable_references(self):
        result = scan('(defconst a b) (defconst b a) (defconst bad 38) (defconst bad 38)',
                      '(defconst k -287) (defconst fighter k)',
                      rule(RESET, '(up-find-local c: fighter c: 1)',
                           '(up-find-local c: bad c: 1)', '(up-find-local c: a c: 1)',
                           '(up-find-local g: 35 c: 1)', POINT))
        self.assertEqual(result['sources'].keys(), {'local/knight'})
        self.assertEqual(result['sources']['local/knight']['point_order']['single_selector'], 0)
        exact = scan(rule(RESET, '(up-find-local c: -291 c: 1)', SAVE, RESET, RELOAD, POINT))
        self.assertEqual(exact['sources']['local/ram']['point_order']['single_selector'], 1)

    def test_last_writer_only_with_group_reload_on_either_side(self):
        remote = '(up-set-group 2 c: 4)'
        same = scan(rule(RESET, RAM, SAVE, RESET, remote, LIST))
        self.assertEqual(same['slots'], dict(created=1, loaded=1, shared=1))
        self.assertIn('reload_remote', same['sources']['group/save'])
        self.assertIn('target_list', same['sources']['local/ram'])
        self.assertNotIn('object_order', same['sources']['local/ram'])
        replaced = scan(rule(RESET, RAM, SAVE, RESET, SAVE, RELOAD, POINT))['sources']
        self.assertEqual(replaced['group/save']['sites'], 2)
        self.assertEqual(replaced['group/save']['reload_local']['seen'], 1)
        self.assertNotIn('point_order', replaced['local/ram'])
        for barrier in ('(up-create-group 0 0 g: 18)', '(unrecognised)', '(up-create-group 0 0 c: 20)'):
            result = scan(rule(RAM, SAVE, RESET, barrier, RELOAD, POINT))
            self.assertNotIn('reload_local', result['sources']['group/save'])

    def test_same_slot_shared_across_unlinked_rules_is_insufficient(self):
        result = scan(rule(RAM, SAVE, '(up-jump-direct g: 9)'), rule(RELOAD, POINT))
        self.assertEqual(result['slots']['shared'], 1)
        self.assertNotIn('reload_local', result['sources']['group/save'])
        self.assertIn('point_order', result['sources']['group/load_local'])
        self.assertNotIn('point_order', result['sources']['local/ram'])

    def test_jump_indices_are_zero_based_and_guarded_evidence_is_weaker(self):
        result = scan(rule(RAM, SKIP), rule(RESET), rule(POINT), rule(LIST, condition='(goal 8 1)'))
        entry = result['sources']['local/ram']
        self.assertEqual(entry['point_order']['direct_jump'], 1)
        self.assertEqual(entry['object_order']['guarded'], 1)
        self.assertEqual(entry['object_order']['via_jump'], 1)
        self.assertNotIn('object_order', scan(rule(RAM), rule(RESET), rule(LIST))['sources']['local/ram'])

    def test_unknown_layout_jump_type_unknown_guards_and_repeated_rules_stop_traces(self):
        for front in ('(load "anonymous")', '#load-if-defined demo', '(include "demo")'):
            data = scan(front, rule(RAM, SKIP), rule(RESET), rule(POINT))
            self.assertFalse(data['stable_layout'])
            self.assertNotIn('point_order', data['sources']['local/ram'])
        for end in ('(up-jump-rule 1)', '(up-jump-direct c: 99)', '(up-jump-direct c: 0)',
                    '(up-jump-direct g: 2)', '(up-jump-direct c: 1) (do-nothing)'):
            result = scan(rule(RAM, end), rule(POINT))
            self.assertNotIn('point_order', result['sources']['local/ram'])
        uncertain = '(or (true) (not (up-find-local c: 38 c: 1)))'
        result = scan(rule(RAM), rule(POINT, condition=uncertain))
        self.assertNotIn('point_order', result['sources']['local/ram'])

    def test_six_edges_and_first_use_per_endpoint(self):
        skip = rule('(do-nothing)')
        in_range = scan(rule(RESET, RAM), *[skip] * (flow.MAX_EDGES - 1),
                        rule(POINT, '(up-target-point 52 action-stop -1 -1)'))
        sink = in_range['sources']['local/ram']['point_order']
        self.assertEqual(sink['actions'], {'move': 1})
        self.assertEqual(sink['fallthrough'], 1)
        beyond = scan(rule(RAM), *[skip] * flow.MAX_EDGES, rule(POINT))
        self.assertNotIn('point_order', beyond['sources']['local/ram'])
        self.assertEqual(beyond['sensitivity']['local/ram/point_order'], [0, 0, 0, 1])

    def test_total_guard_matches_correct_live_output_only(self):
        condition = '(up-compare-goal 152 c:> 0)'
        result = scan(rule(RAM, CASTLE, STATE, SKIP), rule(RESET), rule(POINT, condition=condition))
        self.assertIn('total_guard', result['sources']['remote/castle'])
        self.assertNotIn('total_guard', result['sources']['local/ram'])
        equality = scan(rule(RAM, STATE), rule(POINT, condition='(goal 150 1)'))
        self.assertIn('total_guard', equality['sources']['local/ram'])
        for bad in ('(up-compare-goal 153 c:> 0)', '(up-compare-goal 151 c:> 0)',
                    '(up-compare-goal 152 unknown 1)', '(not (up-compare-goal 152 c:> 0))'):
            wrong = scan(rule(CASTLE, STATE), rule(POINT, condition=bad))
            self.assertNotIn('total_guard', wrong['sources']['remote/castle'])
        overwritten = scan(rule(CASTLE, STATE, '(set-goal 152 0)'), rule(POINT, condition=condition))
        self.assertNotIn('total_guard', overwritten['sources']['remote/castle'])

    def test_filters_have_direction_and_adding_objects_invalidates_filter_evidence(self):
        exclude = '(up-remove-objects search-local object-data-base-type == 35)'
        keep = '(up-remove-objects search-remote 81 c:!= 93)'
        remote = 'filter/remote/base-type/keep/spear'
        local = 'filter/local/base-type/exclude/ram'
        result = scan(rule(RESET, RAM, exclude, keep, SAVE, LIST))['sources']
        self.assertIn('save', result[local])
        self.assertNotIn('save', result['local/ram'])
        self.assertIn('target_list', result[remote])
        for insertion in ('(up-add-object-by-id 1 g: 41)', RAM, RESET, RELOAD):
            changed = scan(rule(exclude, insertion, POINT))['sources']
            self.assertNotIn('point_order', changed[local])
        for comparison in ('81 g:== 35', '81 c:> 35', '2 == 35', '1 != -291', '7 == 912'):
            wrong_type = scan(rule('(up-remove-objects 1 ' + comparison + ')', POINT))
            self.assertFalse(wrong_type['sources'])

    def test_no_positive_inference_from_excluding_ship_class(self):
        sea = scan(rule('(up-remove-objects 1 2 c:== 922)', '(up-target-point 50 action-none -1 -1)'))
        entry = sea['sources']['filter/local/class/exclude/warship_class']
        self.assertEqual(entry['point_order']['actions'], {'none': 1})
        self.assertNotIn('local/warship_class', sea['sources'])

    def test_invalid_forms_fail_closed(self):
        for invalid in ('((bad))', '(defrule)', '(defrule (true) =>)', '()', '(', ')',
                        '(' * 66, rule('(chat-to-all "' + RAM + ')')):
            with self.assertRaises(ValueError):
                scan(invalid)


class OfflineRecord(unittest.TestCase):
    def test_wrong_source_rejected_before_analysis(self):
        with patch.object(flow, 'analyze', side_effect=AssertionError('untrusted data parsed')):
            with self.assertRaisesRegex(ValueError, 'unrecognised mirror input'):
                flow.study(rule(POINT).encode())

    def test_first_use_sensitivity_is_not_a_new_evidence_stream(self):
        record = json.loads(flow.ARCHIVE.read_text(encoding='utf-8'))
        mirror = record['entries'][flow.MIRROR]
        metric = 'remote/town_center/total_guard'
        self.assertEqual(mirror['sensitivity'][metric], [0, 15, 18, 19])
        mirror['sensitivity'][metric][3] = 9
        with self.assertRaisesRegex(ValueError, 'sensitivity'):
            flow.check(record)

    def test_frozen_source_consistency_and_negative_control(self):
        record = json.loads(flow.ARCHIVE.read_text(encoding='utf-8'))
        flow.check(record)
        self.assertFalse(record['source_verified_by_author'])
        mirror = record['entries'][flow.MIRROR]
        self.assertEqual(mirror['counts']['option_selected'] + mirror['counts']['option_remote_list'],
                         mirror['counts']['up-target-objects'])
        self.assertEqual(mirror['counts']['in_range_direct'], 3133)
        self.assertEqual(mirror['sources']['local/ram']['state']['direct_jump'], 3)
        self.assertNotIn('point_order', mirror['sources']['local/ram'])
        self.assertEqual(mirror['sources']['remote/castle']['total_guard']['single_selector'], 0)
        self.assertEqual(mirror['sources']['filter/remote/base-type/keep/castle']['total_guard']['seen'], 1)
        self.assertEqual(mirror['sources']['group/save']['reload_local']['seen'], 6)
        mirror['sources']['group/save']['reload_local']['seen'] += 1
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            flow.check(record)


if __name__ == '__main__':
    unittest.main()
