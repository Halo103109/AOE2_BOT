"""Offline unit, synthetic-tree, privacy, and CLI tests for tools.per_readiness."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import per_readiness as pr
from tools.per_profile import PROFILES
from tools.teacher_audit import ENTRY, MANIFEST


def _write_game(root: Path, files: dict[str, bytes]) -> Path:
    common = root / 'resources/_common'
    for rel, content in files.items():
        dest = common / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    return root


class PerReadinessTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_ab_control_056_positive_control_is_complete_and_field_ready(self):
        payload = pr.collect()
        self.assertEqual(payload['schema'], pr.SCHEMA)
        self.assertTrue(payload['static_only'])
        self.assertFalse(payload['executed_native'])
        self.assertTrue(payload['no_rule_skipping'])
        self.assertTrue(payload['no_default_action_fallback'])
        self.assertFalse(payload['native_engine_verified'])
        self.assertEqual(payload['element_limit'], 32)

        profiles = json.loads(PROFILES.read_text(encoding='utf-8'))
        control_pin = profiles['entries'][pr.CONTROL]
        self.assertEqual(payload['vm_vocabulary_sha256'], control_pin['vm_vocabulary_sha256'])
        self.assertEqual(payload['pinned_control_sha256'], control_pin['sha256'])
        self.assertEqual(list(payload['entries'].keys()), [pr.CONTROL])

        entry = payload['entries'][pr.CONTROL]
        self.assertEqual(entry['files']['per_files'], 1)
        self.assertEqual(entry['files']['per_only_files'], 1)
        self.assertEqual(entry['files']['per2_files'], 0)
        self.assertEqual(entry['files']['xs_files'], 0)
        self.assertEqual(entry['files']['per_bytes'], control_pin['bytes'])
        self.assertEqual(entry['files']['per_aggregate_sha256'], control_pin['sha256'])
        self.assertIsNone(entry['files']['matches_pinned_official'])

        self.assertEqual(entry['whole_file_reader']['files_passed'], 1)
        self.assertEqual(entry['whole_file_reader']['files_failed'], 0)
        self.assertEqual(entry['whole_file_reader']['rules_loaded'], 756)
        self.assertEqual(entry['whole_file_reader']['max_rule_elements'], 23)

        self.assertEqual(entry['per_rule_parse']['files_passed'], 1)
        self.assertEqual(entry['per_rule_parse']['files_failed'], 0)
        self.assertEqual(entry['per_rule_parse']['stable_layout_files'], 1)
        self.assertEqual(entry['per_rule_parse']['rules_total'], 756)
        self.assertEqual(entry['per_rule_parse']['rules_passed'], 756)
        self.assertEqual(entry['per_rule_parse']['rules_failed'], 0)
        self.assertEqual(entry['per_rule_parse']['rules_skipped'], 0)
        self.assertEqual(entry['per_rule_parse']['default_action_substitutions'], 0)

        self.assertEqual(entry['clause_validation']['facts_failed'], 0)
        self.assertEqual(entry['clause_validation']['actions_failed'], 0)
        self.assertEqual(entry['budget']['max_validated_rule_elements'], 23)
        self.assertEqual(entry['budget']['max_structural_rule_elements'], 23)
        self.assertEqual(entry['budget']['rules_over_32_validated'], 0)
        self.assertEqual(entry['budget']['rules_over_32_structural'], 0)

        self.assertEqual(entry['readiness'], {
            'whole_file_complete': True,
            'all_rules_syntax_ok': True,
            'any_rule_syntax_ok': True,
            'ready_to_field_in_vm': True,
            'field_blockers': [],
        })
        result = pr.check_archive(payload, payload)
        self.assertEqual(result, {
            'consistent': True,
            'checked_entries': [pr.CONTROL],
            'recomputed': [pr.CONTROL],
        })

    def test_distinguishes_whole_read_per_rule_syntax_and_field_readiness(self):
        # 1. BOM + valid rule: fails whole-file Reader (encoding), all parsed rules pass, NOT field-ready.
        bom_entry = pr.analyze_per_bytes(b'\xef\xbb\xbf(defrule (true) => (disable-self))\n')
        self.assertEqual(bom_entry['whole_file_reader']['failure_categories']['encoding_or_line_length'], 1)
        self.assertFalse(bom_entry['readiness']['whole_file_complete'])
        self.assertTrue(bom_entry['readiness']['all_rules_syntax_ok'])
        self.assertTrue(bom_entry['readiness']['any_rule_syntax_ok'])
        self.assertFalse(bom_entry['readiness']['ready_to_field_in_vm'])
        self.assertEqual(bom_entry['readiness']['field_blockers'], ['whole_file_reader_failed'])

        # 2. Preprocessor + valid rule: fails whole-file Reader and marks unstable_layout.
        preproc_entry = pr.analyze_per_bytes(
            b'#load-if-defined DIFFICULTY-HARDEST\n(defrule (true) => (disable-self))\n#end-if\n'
        )
        self.assertEqual(preproc_entry['whole_file_reader']['failure_categories']['non_defrule_toplevel'], 1)
        self.assertEqual(preproc_entry['per_rule_parse']['unstable_layout_files'], 1)
        self.assertFalse(preproc_entry['readiness']['whole_file_complete'])
        self.assertTrue(preproc_entry['readiness']['all_rules_syntax_ok'])
        self.assertFalse(preproc_entry['readiness']['ready_to_field_in_vm'])
        self.assertEqual(preproc_entry['readiness']['field_blockers'],
                         ['whole_file_reader_failed', 'unstable_layout'])

        # 3. defconst-only file (0 rules): never treated as syntax-ok or field-ready.
        const_only = pr.analyze_per_bytes(b'(defconst sample-goal 120)\n')
        self.assertEqual(const_only['per_rule_parse']['rules_total'], 0)
        self.assertEqual(const_only['per_rule_parse']['files_without_rules'], 1)
        self.assertFalse(const_only['readiness']['all_rules_syntax_ok'])
        self.assertFalse(const_only['readiness']['any_rule_syntax_ok'])
        self.assertFalse(const_only['readiness']['ready_to_field_in_vm'])
        self.assertEqual(const_only['readiness']['field_blockers'],
                         ['whole_file_reader_failed', 'no_rules'])

        # 4. Partial pass: 1 valid rule + 1 unsupported rule; never skipped or substituted.
        mixed = pr.analyze_per_bytes(
            b'(defrule (true) => (disable-self))\n'
            b'(defrule (true) => (up-jump-rule 1))\n'
        )
        self.assertEqual(mixed['per_rule_parse']['rules_passed'], 1)
        self.assertEqual(mixed['per_rule_parse']['rules_failed'], 1)
        self.assertEqual(mixed['per_rule_parse']['failed_actions_only'], 1)
        self.assertEqual(mixed['per_rule_parse']['rules_skipped'], 0)
        self.assertEqual(mixed['per_rule_parse']['default_action_substitutions'], 0)
        self.assertFalse(mixed['readiness']['whole_file_complete'])
        self.assertFalse(mixed['readiness']['all_rules_syntax_ok'])
        self.assertTrue(mixed['readiness']['any_rule_syntax_ok'])
        self.assertFalse(mixed['readiness']['ready_to_field_in_vm'])

        # 5. Whole-file Reader accepts uppercase ABP log tag, while lowercased teacher_flow.parse fails validate.
        probe_log = pr.analyze_per_bytes(
            b'(defrule (true) => (up-log-data 0 "ABP3 demo=%d" g: 120))\n'
        )
        self.assertTrue(probe_log['readiness']['whole_file_complete'])
        self.assertFalse(probe_log['readiness']['all_rules_syntax_ok'])
        self.assertFalse(probe_log['readiness']['ready_to_field_in_vm'])
        self.assertEqual(probe_log['clause_validation']['action_failure_categories']['invalid_decision_log'], 1)
        self.assertEqual(probe_log['readiness']['field_blockers'], ['rules_failed_validation'])

    def test_32_element_budget_flat_nested_not_and_structural_overflow(self):
        # Exact 32 flat (1 fact + 31 actions), multi-line to stay under 255 chars/line.
        acts31 = '\n'.join(['(set-goal 100 1)'] * 31)
        acts32 = '\n'.join(['(set-goal 100 1)'] * 32)
        ok32 = pr.analyze_per_bytes(f'(defrule\n(true)\n=>\n{acts31}\n)\n'.encode())
        self.assertTrue(ok32['readiness']['ready_to_field_in_vm'])
        self.assertEqual(ok32['budget']['max_validated_rule_elements'], 32)
        self.assertEqual(ok32['budget']['rules_over_32_validated'], 0)

        # 33 flat: fails Reader budget, passes all clauses, fails 32-element budget only.
        over33 = pr.analyze_per_bytes(f'(defrule\n(true)\n=>\n{acts32}\n)\n'.encode())
        self.assertEqual(over33['whole_file_reader']['failure_categories']['rule_length_budget'], 1)
        self.assertEqual(over33['per_rule_parse']['failed_budget_only'], 1)
        self.assertEqual(over33['clause_validation']['facts_failed'], 0)
        self.assertEqual(over33['clause_validation']['actions_failed'], 0)
        self.assertEqual(over33['budget']['max_validated_rule_elements'], 33)
        self.assertEqual(over33['budget']['rules_over_32_validated'], 1)
        self.assertEqual(over33['budget']['rules_over_32_structural'], 1)
        self.assertFalse(over33['readiness']['ready_to_field_in_vm'])
        self.assertIn('rules_over_32_budget', over33['readiness']['field_blockers'])

        # Nested not: 16 not + (true) = 17, + 15 actions = 32 (ok); 17 not + (true) + 15 actions = 33 (over).
        not16 = '(not ' * 16 + '(true)' + ')' * 16
        not17 = '(not ' + not16 + ')'
        acts15 = '\n'.join(['(set-goal 100 1)'] * 15)
        n32 = pr.analyze_per_bytes(f'(defrule\n{not16}\n=>\n{acts15}\n)\n'.encode())
        self.assertTrue(n32['readiness']['ready_to_field_in_vm'])
        self.assertEqual(n32['budget']['max_validated_rule_elements'], 32)
        n33 = pr.analyze_per_bytes(f'(defrule\n{not17}\n=>\n{acts15}\n)\n'.encode())
        self.assertEqual(n33['per_rule_parse']['failed_budget_only'], 1)
        self.assertEqual(n33['budget']['max_validated_rule_elements'], 33)
        self.assertEqual(n33['budget']['rules_over_32_validated'], 1)

        # Unsupported logical combinator with >32 structural elements.
        expr = '(true)'
        for _ in range(16):
            expr = f'(and {expr} (true))'  # 16 and + 17 leaves = 33 elements
        struct_over = pr.analyze_per_bytes(f'(defrule {expr} => (disable-self))\n'.encode())
        self.assertEqual(struct_over['clause_validation']['fact_failure_categories']['unsupported_logical_combinator'], 1)
        self.assertEqual(struct_over['budget']['rules_over_32_validated'], 0)
        self.assertEqual(struct_over['budget']['rules_over_32_structural'], 1)
        self.assertEqual(struct_over['budget']['max_structural_rule_elements'], 34)

    def test_all_whole_file_parse_and_clause_failure_categories(self):
        # Whole-file Reader failure categories.
        whole_cases = {
            'encoding_or_line_length': b'; ' + b'a' * 260 + b'\n(defrule (true) => (disable-self))\n',
            'unreadable_token': b'(defrule (true) => (chat-to-player 1 "unclosed))\n',
            'parenthesis_or_empty_expression': b'()\n',
            'unterminated_string': b'(defrule (true) => (chat-to-player 1 "\n',
            'empty_or_incomplete_script': b'; only comments\n',
            'non_defrule_toplevel': b'(defconst x 1)\n(defrule (true) => (disable-self))\n',
            'rule_length_budget': ('(defrule\n(true)\n=>\n' + '\n'.join(['(disable-self)'] * 32) + '\n)\n').encode(),
            'rule_validation_error': b'(defrule (true) => (up-jump-rule 1))\n',
        }
        for category, sample in whole_cases.items():
            with self.subTest(whole_category=category):
                res = pr.analyze_per_bytes(sample)
                self.assertEqual(res['whole_file_reader']['failure_categories'][category], 1)

        # teacher_flow.parse failure categories.
        parse_cases = {
            'unterminated_string_or_token': b'(defrule (true) => (chat-to-player 1 "unclosed))\n',
            'nesting_limit_exceeded': (b'(' * 65) + b'true' + (b')' * 65),
            'malformed_form': b'((bad))\n',
            'rule_separator_error': b'(defrule (true) (disable-self))\n',
            'malformed_rule_sides': b'(defrule #load-if-defined FOO (true) #end-if => (disable-self))\n',
            'unbalanced_input': b'(defrule (true) => (disable-self)\n',
        }
        for category, sample in parse_cases.items():
            with self.subTest(parse_category=category):
                res = pr.analyze_per_bytes(sample)
                self.assertEqual(res['per_rule_parse']['failure_categories'][category], 1)
                self.assertIn('parse_failed', res['readiness']['field_blockers'])

        # Fact & action clause validation categories (covers every single category in CLAUSE_FAILURE_CATEGORIES).
        fact_samples = {
            'malformed_clause': '(not bare-atom)',
            'unsupported_logical_combinator': '(not (or (true) (true)))',
            'wrong_arity': '(goal 100)',
            'unsupported_command': '(game-time > 60)',
            'unexpected_expression': '(goal (true) 1)',
            'non_integer_or_overflow': '(goal symbolic-goal 1)',
            'unallocated_goal': '(goal 10 1)',
            'unsupported_signal_params': '(up-point-explored 100 == 12)',
            'unmapped_unit': '(can-train archer-line)',
            'unmapped_observed_unit': '(players-unit-type-count 2 archer-line >= 1)',
            'unmapped_building': '(can-build castle)',
            'unmapped_technology': '(can-research ri-ballistics)',
            'bad_strategic_number': '(strategic-number 36 >= 1)',
            'invalid_operation': '(food-amount c:+ 100)',
            'unsupported_value_source': '(food-amount s:>= 100)',
            'unknown_player': '(player-in-game 9)',
            'unknown_stance': '(stance-toward 2 hostile)',
        }
        for category, clause in fact_samples.items():
            with self.subTest(fact_category=category):
                res = pr.analyze_per_bytes(f'(defrule {clause} => (disable-self))\n'.encode())
                self.assertEqual(res['clause_validation']['fact_failure_categories'][category], 1)
                self.assertEqual(res['per_rule_parse']['failed_facts_only'], 1)

        action_samples = {
            'wrong_arity': '(set-goal 100)',
            'unsupported_command': '(up-jump-rule 1)',
            'unexpected_expression': '(set-goal (true) 1)',
            'non_integer_or_overflow': '(set-goal 100 999999999999)',
            'unallocated_goal': '(set-goal 16001 1)',
            'unsupported_signal_params': '(up-target-point 100 0 -1 -1)',
            'unmapped_unit': '(train archer-line)',
            'unmapped_building': '(build castle)',
            'unmapped_technology': '(research ri-ballistics)',
            'bad_strategic_number': '(set-strategic-number 227 50)',
            'invalid_operation': '(up-modify-goal 100 c:* 2)',
            'unsupported_value_source': '(up-modify-goal 100 s:+ 2)',
            'unmapped_fact_id': '(up-get-fact 1 0 100)',
            'invalid_decision_log': '(up-log-data 0 "bad=%d" g: 100)',
        }
        for category, clause in action_samples.items():
            with self.subTest(action_category=category):
                res = pr.analyze_per_bytes(f'(defrule (true) => {clause})\n'.encode())
                self.assertEqual(res['clause_validation']['action_failure_categories'][category], 1)
                self.assertEqual(res['per_rule_parse']['failed_actions_only'], 1)

        # Both sides failing in one rule.
        both = pr.analyze_per_bytes(b'(defrule (game-time > 10) => (up-jump-rule 1))\n')
        self.assertEqual(both['per_rule_parse']['failed_both_sides'], 1)
        self.assertEqual(both['per_rule_parse']['failed_facts_only'], 0)
        self.assertEqual(both['per_rule_parse']['failed_actions_only'], 0)

    def test_synthetic_official_game_tree_separates_xs_and_hashes_read_only(self):
        game = _write_game(self.root / 'game', {
            ENTRY: b'(load "valid")\n(load "valid")\n(load "native")\n(include "helper.xs")\n',
            'ai/valid.per': b'(defrule (true) => (disable-self))\n',
            'ai/native.per': (
                b'#load-if-defined DIFFICULTY-EXTREME\n'
                b'(defconst my-const 1)\n'
                b'(defrule (true) => (set-goal 100 1))\n'
                b'(defrule (and (true) (true)) => (up-jump-rule 1))\n'
                b'(defrule (true) => ' + b' '.join([b'(set-goal 101 1)'] * 32) + b')\n'
                b'#end-if\n'
            ),
            'xs/helper.xs': b'void helper() { return; }\n',
        })
        before = pr.analyze_game(game)
        self.assertEqual(before['files']['per_files'], 3)
        self.assertEqual(before['files']['per_only_files'], 2)
        self.assertEqual(before['files']['per2_files'], 1)
        self.assertEqual(before['files']['xs_files'], 1)
        self.assertEqual(before['files']['total_files'], 4)
        self.assertEqual(before['files']['verified_per_hashes'], 3)
        self.assertEqual(before['files']['verified_xs_hashes'], 1)
        self.assertFalse(before['files']['matches_pinned_official'])

        self.assertEqual(before['xs']['files'], 1)
        self.assertFalse(before['xs']['supported_by_vm'])
        self.assertFalse(before['xs']['executed'])

        # ai/valid.per passes whole-file Reader; PromiDE.per2 & ai/native.per fail whole-file Reader.
        self.assertEqual(before['whole_file_reader']['files_passed'], 1)
        self.assertEqual(before['whole_file_reader']['files_failed'], 2)
        self.assertEqual(before['whole_file_reader']['rules_loaded'], 1)

        # Per-rule: 1 rule in valid.per + 3 rules in native.per = 4 total (2 pass, 1 both-sides fail, 1 budget fail).
        self.assertEqual(before['per_rule_parse']['rules_total'], 4)
        self.assertEqual(before['per_rule_parse']['rules_passed'], 2)
        self.assertEqual(before['per_rule_parse']['rules_failed'], 2)
        self.assertEqual(before['per_rule_parse']['failed_both_sides'], 1)
        self.assertEqual(before['per_rule_parse']['failed_budget_only'], 1)
        self.assertEqual(before['budget']['rules_over_32_validated'], 1)
        self.assertEqual(before['budget']['rules_over_32_structural'], 1)

        self.assertFalse(before['readiness']['whole_file_complete'])
        self.assertFalse(before['readiness']['all_rules_syntax_ok'])
        self.assertTrue(before['readiness']['any_rule_syntax_ok'])
        self.assertFalse(before['readiness']['ready_to_field_in_vm'])
        self.assertEqual(before['readiness']['field_blockers'], [
            'multi_file_tree',
            'xs_dependencies',
            'whole_file_reader_failed',
            'unstable_layout',
            'rules_failed_validation',
            'rules_over_32_budget',
        ])

        # Modifying XS changes tree_sha256 and xs.tree_sha256 without changing per_aggregate_sha256.
        (game / 'resources/_common/xs/helper.xs').write_bytes(b'void helper() { int x = 2; }\n')
        after = pr.analyze_game(game)
        self.assertEqual(before['files']['per_aggregate_sha256'], after['files']['per_aggregate_sha256'])
        self.assertEqual(before['files']['per_tree_sha256'], after['files']['per_tree_sha256'])
        self.assertNotEqual(before['files']['tree_sha256'], after['files']['tree_sha256'])
        self.assertNotEqual(before['xs']['tree_sha256'], after['xs']['tree_sha256'])

        # Pin check rejects non-pinned synthetic tree when explicitly requested.
        with self.assertRaisesRegex(ValueError, 'pinned manifest'):
            pr.analyze_game(game, require_pinned=True)

    def test_zero_execution_zero_network_and_hash_tamper_detection(self):
        game = _write_game(self.root / 'game_exec', {
            ENTRY: b'(load "only")\n',
            'ai/only.per': b'(defrule (true) => (disable-self))\n',
        })
        with (patch('tools.per_vm.Machine', side_effect=AssertionError('must never execute VM')),
              patch('urllib.request.urlopen', side_effect=AssertionError('must never access network'))):
            payload = pr.collect(game=game)
            self.assertIn(pr.OFFICIAL_LABEL, payload['entries'])
            self.assertIn(pr.CONTROL, payload['entries'])

        # Simulate a file changing between official() digest collection and read-only re-hash.
        real_official = pr.official(game)
        (game / 'resources/_common/ai/only.per').write_bytes(b'(defrule (true) => (attack-now))\n')
        with patch.object(pr, 'official', return_value=real_official):
            with self.assertRaisesRegex(ValueError, 'digest changed'):
                pr.analyze_game(game)

        # Unsafe traversal and non-literal load fail closed.
        for bad in (b'(load "../escape")\n', b'(include "../../secret.xs")\n', b'(load gl-secret-path)\n'):
            (game / 'resources/_common' / ENTRY).write_bytes(bad)
            with self.assertRaises(ValueError):
                pr.analyze_game(game)

    def test_no_source_paths_names_or_raw_errors_leaked(self):
        sentinels = (
            'TOPSECRET_DIR_991',
            'SECRET_MODULE_ALPHA',
            'PRIVATE_XS_MODULE',
            'CONFIDENTIAL_COMMENT_TEXT',
            'PRIVATE_CONST_SYMBOL',
            'CUSTOM_PRIVATE_FACT',
            'CUSTOM_PRIVATE_ACTION',
            'PRIVATE_UNIT_NAME',
            'PRIVATE_CHAT_STRING',
            'sn-private-custom-number',
        )
        game = _write_game(self.root / 'TOPSECRET_DIR_991', {
            ENTRY: b'(load "SECRET_MODULE_ALPHA")\n(include "PRIVATE_XS_MODULE.xs")\n',
            'ai/SECRET_MODULE_ALPHA.per': (
                b'; CONFIDENTIAL_COMMENT_TEXT\n'
                b'(defconst PRIVATE_CONST_SYMBOL 777)\n'
                b'(defrule (CUSTOM_PRIVATE_FACT PRIVATE_CONST_SYMBOL) '
                b'(can-train PRIVATE_UNIT_NAME) '
                b'(strategic-number sn-private-custom-number >= 1) => '
                b'(CUSTOM_PRIVATE_ACTION PRIVATE_CONST_SYMBOL) '
                b'(chat-to-player 1 "PRIVATE_CHAT_STRING"))\n'
            ),
            'xs/PRIVATE_XS_MODULE.xs': b'// PRIVATE_XS_MODULE\n',
        })
        payload = pr.collect(game=game)
        dumped = json.dumps(payload, sort_keys=True)
        for token in sentinels:
            self.assertNotIn(token, dumped)
            self.assertNotIn(token.lower(), dumped.lower())

        # Even on CLI failure (nonliteral load), stderr must not echo paths or symbol names.
        (game / 'resources/_common' / ENTRY).write_bytes(b'(load PRIVATE_CONST_SYMBOL)\n')
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                pr.main(['--game', str(game)])
        self.assertNotEqual(cm.exception.code, 0)
        combined = out.getvalue() + err.getvalue()
        for token in ('TOPSECRET_DIR_991', 'PRIVATE_CONST_SYMBOL', 'PromiDE'):
            self.assertNotIn(token, combined)

    def test_cli_export_never_overwrites_and_check_detects_tampering(self):
        game = _write_game(self.root / 'cli_game', {
            ENTRY: b'(load "sub")\n(include "x.xs")\n',
            'ai/sub.per': b'(defrule (true) => (disable-self))\n',
            'xs/x.xs': b'void f() {}\n',
        })
        export_path = self.root / 'readiness.json'

        # 1. Export new aggregate file.
        out = io.StringIO()
        with redirect_stdout(out):
            rc = pr.main(['--game', str(game), '--output', str(export_path)])
        self.assertEqual(rc, 0)
        written = export_path.read_text(encoding='utf-8')
        self.assertEqual(out.getvalue(), written)

        # 2. Refuses to overwrite existing file and preserves its exact bytes.
        sentinel = '{"keep":"untouched"}\n'
        protected = self.root / 'existing.json'
        protected.write_text(sentinel, encoding='utf-8')
        err = io.StringIO()
        with redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                pr.main(['--output', str(protected)])
        self.assertNotEqual(cm.exception.code, 0)
        self.assertEqual(protected.read_text(encoding='utf-8'), sentinel)

        # 3. Refuses to write through a dangling symlink.
        dangling_target = self.root / 'never_created.json'
        dangling_link = self.root / 'dangling.json'
        os.symlink(dangling_target, dangling_link)
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                pr.main(['--output', str(dangling_link)])
        self.assertNotEqual(cm.exception.code, 0)
        self.assertFalse(dangling_target.exists())

        # 4. --check offline (recomputes AB-Control 0.5.6, verifies official invariants).
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_offline = pr.main(['--check', str(export_path)])
        self.assertEqual(rc_offline, 0)
        self.assertEqual(json.loads(buf.getvalue()), {
            'checked_entries': [pr.CONTROL, pr.OFFICIAL_LABEL],
            'consistent': True,
            'recomputed': [pr.CONTROL],
        })

        # 5. --game + --check and --output + --check both recompute both entries.
        for argv in (
            ['--game', str(game), '--check', str(export_path)],
            ['--game', str(game), '--output', str(export_path), '--check'],
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_full = pr.main(argv)
            self.assertEqual(rc_full, 0)
            self.assertEqual(json.loads(buf.getvalue()), {
                'checked_entries': [pr.CONTROL, pr.OFFICIAL_LABEL],
                'consistent': True,
                'recomputed': [pr.CONTROL, pr.OFFICIAL_LABEL],
            })

        # 6. Single --per-file mode works without leaking filename.
        single = self.root / 'PRIVATE_SINGLE_NAME.per'
        single.write_text('(defrule (true) => (disable-self))\n', encoding='utf-8')
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_single = pr.main(['--per-file', str(single), '--no-control'])
        self.assertEqual(rc_single, 0)
        self.assertNotIn('PRIVATE_SINGLE_NAME', buf.getvalue())
        single_report = json.loads(buf.getvalue())
        self.assertEqual(list(single_report['entries'].keys()), [pr.SINGLE_LABEL])
        self.assertTrue(single_report['entries'][pr.SINGLE_LABEL]['readiness']['ready_to_field_in_vm'])

        # 7. Tampering tests on check_archive.
        base = json.loads(written)
        mutations = (
            lambda d: d.__setitem__('executed_native', True),
            lambda d: d.__setitem__('no_default_action_fallback', False),
            lambda d: d['entries'][pr.OFFICIAL_LABEL]['per_rule_parse'].__setitem__('rules_skipped', 1),
            lambda d: d['entries'][pr.OFFICIAL_LABEL]['per_rule_parse'].__setitem__('default_action_substitutions', 1),
            lambda d: d['entries'][pr.OFFICIAL_LABEL]['xs'].__setitem__('supported_by_vm', True),
            lambda d: d['entries'][pr.OFFICIAL_LABEL]['readiness'].__setitem__('ready_to_field_in_vm', True),
            lambda d: d['entries'][pr.OFFICIAL_LABEL]['whole_file_reader']['failure_categories'].__setitem__('unreadable_token', 9),
            lambda d: d['entries'][pr.OFFICIAL_LABEL]['budget'].__setitem__('rules_over_32_validated', 1),
            lambda d: d['entries'].__setitem__('Unknown Label', d['entries'][pr.CONTROL]),
            lambda d: d.__setitem__('vm_vocabulary_sha256', '0' * 64),
        )
        for mutate in mutations:
            tampered = json.loads(written)
            mutate(tampered)
            with self.assertRaises(ValueError):
                pr.check_archive(tampered)

        # Tampered game content detected when recomputing with --game --check.
        (game / 'resources/_common/ai/sub.per').write_bytes(b'(defrule (true) => (attack-now))\n')
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                pr.main(['--game', str(game), '--check', str(export_path)])
        self.assertNotEqual(cm.exception.code, 0)

    def test_graceful_behavior_when_numpy_is_absent(self):
        payload = pr.collect()
        with patch.object(pr, '_per_vm', None), patch.object(pr, 'NUMPY_AVAILABLE', False):
            # Offline structural/invariant verification still works without NumPy.
            checked = pr.check_archive(payload)
            self.assertEqual(checked, {
                'consistent': True,
                'checked_entries': [pr.CONTROL],
                'recomputed': [],
            })
            with self.assertRaisesRegex(RuntimeError, 'numpy'):
                pr.collect()
            err = io.StringIO()
            with redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    pr.main([])
            self.assertNotEqual(cm.exception.code, 0)
            self.assertIn('NumPy', err.getvalue())

    def test_pinned_official_manifest_consistency_check(self):
        # Verify check_archive enforces pinned official counts when matches_pinned_official is True.
        manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
        payload = pr.collect()
        fake_official = json.loads(json.dumps(payload['entries'][pr.CONTROL]))
        fake_official['files']['matches_pinned_official'] = True
        payload['entries'][pr.OFFICIAL_LABEL] = fake_official
        with self.assertRaisesRegex(ValueError, 'pinned official metadata mismatch'):
            pr.check_archive(payload)
        self.assertEqual(manifest['official']['forms']['defrule'], 7766)


if __name__ == '__main__':
    unittest.main()
