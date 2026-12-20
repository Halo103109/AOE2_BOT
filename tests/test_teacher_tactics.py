"""Synthetic fragments and abstract facts only. No installed game or community asset needed."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import teacher_tactics as tactics


def identity(token):
    return token


def blank():
    frame = tactics.Frame(identity)
    frame.step(('up-full-reset-search',))
    return frame


def results(frame, *, aim='0', stance='-1', facts=(), dual=False, action='action-default'):
    counts = Counter()
    frame.classify(('up-target-objects', aim, action, '-1', stance), facts, counts, dual=dual)
    return counts


def mounted():
    return (('timer-triggered', '7'), ('game-time', '<', '450'),
            ('building-type-count', 'house', '>', '0'),
            ('or', ('unit-type-count', '947', '>', '0'), ('unit-type-count', '912', '>=', '1')))


class Predicates(unittest.TestCase):
    def test_mounted_opening_guard_requires_exact_positive_roles(self):
        guard = mounted()
        self.assertTrue(tactics.early_mounted_guard(guard, identity))
        for conditions in (guard[1:], (guard[0], ('game-time', '<', '950'), *guard[2:]),
                           (*guard[:-1], ('not', guard[-1])),
                           (*guard[:-1], ('or', guard[-1][1], guard[-1][1])),
                           (*guard[:2], ('building-type-count', 'house', 'g:>', '0'), guard[3])):
            self.assertFalse(tactics.early_mounted_guard(conditions, identity))

    def test_last_query_count_must_not_be_confused_with_list_total(self):
        def pair(a, b, op):
            return (('up-compare-goal', str(a), '!=', '0'), ('up-compare-goal', str(b), op, '1'))
        self.assertTrue(tactics.requires_both(pair(90, 92, 'c:>='), 90, identity))
        for gates in (pair(91, 93, '>='), pair(90, 90, '>='), pair(90, 92, 'g:>='),
                      pair(90, 92, '<'), (('or', *pair(90, 92, '>=')),)):
            self.assertFalse(tactics.requires_both(gates, 90, identity))

    def test_zero_based_caps_comparisons_and_filter_direction(self):
        self.assertEqual(tactics.capped('>', '0'), 1)
        self.assertEqual(tactics.capped('c:>=', '2'), 2)
        self.assertIsNone(tactics.capped('g:>', '0'))
        target = tactics.Candidates(kinds={'worker'})
        for op in ('==', 'g:!=', 's:!=', '<', '>='):
            self.assertFalse(target.filter('activity', op, '602'))
        self.assertTrue(target.filter('activity', 'c:!=', '602'))
        self.assertTrue(target.filter('index', '>', '0'))
        self.assertFalse(target.filter('activity', '!=', '602'))
        self.assertFalse(target.add('other', 'external', True, False, 2))

    def test_pending_requires_status_aware_search_and_local_focus(self):
        for own, mode, ready, match in (
            (True, 'up-find-status-remote', '0', True),
            (False, 'up-find-status-remote', '0', False),
            (True, 'up-find-remote', '0', False),
            (True, 'up-find-status-remote', '2', False),
        ):
            frame = blank()
            if own:
                frame.step(('up-modify-sn', '251', 'c:=', 'my-player-number'))
            frame.step(('up-filter-status', 'c:', ready, 'c:', '0'))
            frame.step((mode, 'c:', '109', 'c:', '5'))
            self.assertEqual(frame.lists['remote'].pending_self, match)

    def test_point_requires_correct_register_no_intervening_clobber_or_reselection(self):
        frame = blank()
        frame.step(('up-set-group', '1', 'c:', '3'))
        frame.step(('up-set-target-object', '1', 'c:', '0'))
        self.assertFalse(frame.step(('up-get-point', 'position-object', '0')))
        self.assertTrue(frame.step(('up-get-point', 'position-object', '97')))
        frame.step(('up-set-target-point', '98'))
        self.assertEqual(frame.anchor, 'external')
        frame.step(('up-set-target-point', '97'))
        self.assertEqual(frame.anchor, 'local')
        frame.step(('up-get-object-data', 'object-data-id', '97'))
        frame.step(('up-set-target-point', '97'))
        self.assertEqual(frame.anchor, 'external')
        self.assertFalse(frame.step(('up-set-target-object', '1', 'c:', '0')))

    def test_sort_cannot_be_inferred_after_selecting_or_limiting(self):
        frame = blank()
        frame.step(('up-set-group', '1', 'c:', '6'))
        frame.step(('up-set-target-point', '93'))
        frame.step(('up-set-target-object', '1', 'c:', '0'))
        frame.step(('up-remove-objects', '1', '-1', '>', '0'))
        frame.step(('up-clean-search', '1', '44', '1'))
        self.assertFalse(frame.lists['local'].rank_before_cap)
        self.assertEqual(frame.selected_rank, '')
        self.assertFalse(frame.step(('up-clean-search', '1', '44', '2')))


class ContractTests(unittest.TestCase):
    def test_mounted_worker_contract_rejects_ambiguous_membership_or_other_actions(self):
        f = blank()
        f.lists['local'] = tactics.Candidates(kinds={'knight', 'mounted'}, cap=2, rank_before_cap=True)
        clean = tactics.Candidates(kinds={'worker'}, bounded=True, cap=1,
                                   building_before_cap=True, centred_on='local_nearest')
        f.lists['remote'] = clean
        options = dict(stance='1', facts=mounted())
        self.assertEqual(results(f, **options)['builder_defensive'], 1)
        for args in (dict(aim='1'), dict(stance='2'), dict(facts=()), dict(action='action-guard')):
            self.assertFalse(results(f, **(options | args))['builder_defensive'])
        for change in (dict(kinds={'worker', 'castle'}), dict(centred_on='external'),
                       dict(bounded=False), dict(cap=2), dict(building_before_cap=False)):
            f.lists['remote'] = replace(clean, **change)
            self.assertFalse(results(f, **options)['builder_defensive'])

    def test_nearest_target_group_cannot_be_claimed_as_a_specific_unit(self):
        f = blank()
        f.lists['local'] = tactics.Candidates(source='group', skipped_first=True)
        f.lists['remote'] = tactics.Candidates(kinds={'worker'}, bounded=True, cap=1, rank_before_cap=True)
        args = dict(stance='2', facts=(('goal', '43', '9'),))
        self.assertEqual(results(f, **args)['nearest_stand_ground'], 1)
        f.lists['local'].source = 'unresolved'
        self.assertFalse(results(f, **args)['nearest_stand_ground'])

    def test_construction_assignment_not_enemy_targeting(self):
        f = blank()
        f.selected = 'remote'
        f.selected_rank = 'hp'
        f.lists['remote'] = tactics.Candidates(kinds={'castle'}, pending_self=True, permits_multiple=True)
        actor = tactics.Candidates(kinds={'worker'}, bounded=True, centred_on='remote_precise',
                                   excludes_attacking=True, task_exclusion=True)
        f.lists['local'] = actor
        self.assertEqual(results(f, aim='1', dual=True)['pending_low_hp_first'], 1)
        self.assertFalse(results(f, aim='0', dual=True))
        self.assertFalse(results(f, aim='1', dual=False))
        for change in (dict(kinds={'worker', 'knight'}), dict(bounded=False),
                       dict(centred_on='external'), dict(excludes_attacking=False)):
            f.lists['local'] = replace(actor, **change)
            self.assertFalse(results(f, aim='1', dual=True))
        f.lists['local'] = actor
        f.lists['remote'].pending_self = False
        self.assertFalse(results(f, aim='1', dual=True))

    def test_chain_stops_on_preprocessor_or_intervening_write(self):
        out = '(defrule (true) => (up-full-reset-search) (up-get-search-state 77) {})'
        use = ('(defrule (up-compare-goal 77 > 0) (up-compare-goal 79 > 0) '
               '=> (up-target-objects 1 0 -1 -1))')
        for template, expected in (
            (out.format('') + use, 1), (out.format('(up-jump-direct c: 1)') + use, 1),
            (out.format('(up-jump-direct g: 1)') + use, 0), (out.format('(set-goal 77 9)') + use, 0),
            ('(load "synthetic")' + out.format('') + use, 0),
        ):
            with patch.object(tactics.Frame, 'classify') as classify:
                tactics.analyze(template)
                self.assertEqual(sum(bool(c.kwargs.get('dual')) for c in classify.call_args_list), expected)

    def test_mixed_list_and_fake_commands_do_not_yield_training_labels(self):
        text = '''; (up-target-objects 0 0 -1 -1)
        (defrule (true) => (chat-to-all "hidden (up-target-objects 0 0 -1 -1)")
         (up-full-reset-search) (up-find-remote c: 82 c: 1)
         (up-find-remote c: 904 c: 2) (up-target-objects 0 0 -1 1))'''
        counts = tactics.analyze(text)
        self.assertEqual(counts['object_commands'], 1)
        self.assertEqual(counts['mixed_villager_default'], 1)
        self.assertEqual(counts['single_villager_default'], 0)
        self.assertNotIn('hidden', json.dumps(counts))


class FrozenRecord(unittest.TestCase):
    def test_reject_changed_local_bytes_before_interpreting_them(self):
        with patch.object(tactics, 'analyze', side_effect=AssertionError('unverified input')):
            with self.assertRaises(ValueError):
                tactics.pinned_file(b'not a pinned file', tactics.MIRROR)
            with tempfile.TemporaryDirectory() as work:
                first = sorted(tactics.reference()[1]['files'])[0]
                path = Path(work) / 'resources/_common' / first
                path.parent.mkdir(parents=True)
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'changed content'):
                    tactics.game_counts(Path(work))

    def test_control_and_archived_evidence_boundaries(self):
        archived = json.loads(tactics.RECORD.read_text(encoding='utf-8'))
        observed = tactics.collect()
        tactics.check(archived, observed)
        self.assertFalse(archived['supplies_demonstrations'])
        self.assertFalse(archived['mirror_author_verified'])
        mirror = archived['entries'][tactics.MIRROR]
        official = archived['entries'][tactics.OFFICIAL]
        self.assertEqual(mirror['pending_low_hp_first'], 2)
        self.assertEqual(mirror['builder_defensive'], 0)
        self.assertEqual(official['builder_defensive'], 1)
        self.assertEqual(official['nearest_stand_ground'], 1)
        self.assertEqual(observed['entries'][tactics.CONTROL]['object_commands'], 0)
        mirror['pending_multiple_allowed'] += 1
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            tactics.check(archived, observed)


if __name__ == '__main__':
    unittest.main()
