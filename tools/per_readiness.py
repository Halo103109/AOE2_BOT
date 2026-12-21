"""Read-only compatibility audit from native PER trees to tools.per_vm.

Never executes PER or XS scripts, never downloads anything, never expands
preprocessor directives, never skips failing rules, and never substitutes
missing rules with default actions. Outputs only predefined category counts,
readiness flags, and SHA-256 digests without source text, file paths, variable
names, private names, raw error messages, or positions.

Usage:
  python3 -m tools.per_readiness
  python3 -m tools.per_readiness --game /path/to/AoE2DE
  python3 -m tools.per_readiness --game /path/to/AoE2DE --output build/per-readiness.json
  python3 -m tools.per_readiness --check build/per-readiness.json
  python3 -m tools.per_readiness --game /path/to/AoE2DE --check build/per-readiness.json
  python3 -m tools.per_readiness --per-file /path/to/sample.per --no-control
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from tools.per_profile import PROFILES, WITNESS
from tools.sim_output import write_new_file
from tools.teacher_audit import MANIFEST, check_digest, local, official, summary, validate as validate_manifest
from tools.teacher_flow import CONTROL, parse as parse_flow

try:
    from tools import per_vm as _per_vm
    NUMPY_AVAILABLE = True
    _VM_IMPORT_ERROR: str | None = None
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    _per_vm = None
    NUMPY_AVAILABLE = False
    _VM_IMPORT_ERROR = 'numpy is required by tools.per_vm; do not install dependencies automatically'

SCHEMA = 1
ELEMENT_LIMIT = 32
OFFICIAL_LABEL = 'Official all branches'
SINGLE_LABEL = 'Single PER input'
ALLOWED_LABELS = frozenset((CONTROL, OFFICIAL_LABEL, SINGLE_LABEL))
LOGICAL_COMBINATORS = frozenset(('and', 'or', 'nand', 'nor', 'xor', 'xnor'))

WHOLE_FILE_FAILURE_CATEGORIES = (
    'encoding_or_line_length',
    'unreadable_token',
    'parenthesis_or_empty_expression',
    'unterminated_string',
    'empty_or_incomplete_script',
    'non_defrule_toplevel',
    'rule_length_budget',
    'rule_validation_error',
    'other_reader_error',
)

PARSE_FAILURE_CATEGORIES = (
    'unterminated_string_or_token',
    'nesting_limit_exceeded',
    'malformed_form',
    'rule_separator_error',
    'malformed_rule_sides',
    'unbalanced_input',
    'other_parse_error',
)

CLAUSE_FAILURE_CATEGORIES = (
    'malformed_clause',
    'unsupported_logical_combinator',
    'wrong_arity',
    'unsupported_command',
    'unexpected_expression',
    'non_integer_or_overflow',
    'unallocated_goal',
    'unsupported_signal_params',
    'unmapped_unit',
    'unmapped_observed_unit',
    'unmapped_building',
    'unmapped_technology',
    'bad_strategic_number',
    'invalid_operation',
    'unsupported_value_source',
    'unmapped_fact_id',
    'invalid_decision_log',
    'unknown_player',
    'unknown_stance',
    'other_validation_error',
)

FIELD_BLOCKER_CATEGORIES = (
    'no_per_files',
    'multi_file_tree',
    'xs_dependencies',
    'whole_file_reader_failed',
    'parse_failed',
    'unstable_layout',
    'no_rules',
    'rules_failed_validation',
    'rules_over_32_budget',
    'rule_count_mismatch',
)

_WHOLE_FILE_EXACT = {
    'invalid encoding or line length': 'encoding_or_line_length',
    'unreadable token': 'unreadable_token',
    'extra closing parenthesis or empty expression': 'parenthesis_or_empty_expression',
    'unterminated string': 'unterminated_string',
    'empty or incomplete script': 'empty_or_incomplete_script',
    'expected defrule': 'non_defrule_toplevel',
    'invalid rule length': 'rule_length_budget',
}

_PARSE_EXACT = {
    'unterminated PER string or invalid token': 'unterminated_string_or_token',
    'PER nesting limit exceeded': 'nesting_limit_exceeded',
    'malformed PER form': 'malformed_form',
    'missing or duplicate rule separator': 'rule_separator_error',
    'malformed rule sides': 'malformed_rule_sides',
    'unbalanced PER input': 'unbalanced_input',
}

_CLAUSE_EXACT = {
    'unexpected expression': 'unexpected_expression',
    'unallocated goal': 'unallocated_goal',
    'unmapped unit': 'unmapped_unit',
    'unmapped observed unit': 'unmapped_observed_unit',
    'unmapped building': 'unmapped_building',
    'unmapped technology': 'unmapped_technology',
    'bad strategic number': 'bad_strategic_number',
    'invalid operation': 'invalid_operation',
    'unsupported value source': 'unsupported_value_source',
    'unmapped fact ID': 'unmapped_fact_id',
    'invalid decision log': 'invalid_decision_log',
    'unknown player': 'unknown_player',
    'unknown stance': 'unknown_stance',
}


def _require_vm():
    if _per_vm is None:
        raise RuntimeError(
            _VM_IMPORT_ERROR
            or 'numpy is required by tools.per_vm; do not install dependencies automatically'
        )
    return _per_vm


def _blank_reader():
    vm = _require_vm()
    reader = object.__new__(vm.Reader)
    reader.goals = set()
    reader.sns = set()
    reader.rules = []
    reader.max_length = 0
    reader.signals = False
    return reader


def vm_fingerprints() -> dict[str, str]:
    """Stable fingerprints of tools.per_vm's accepted grammar and lookup tables."""
    vm = _require_vm()
    vocab = set(vm.ACTIONS) | set(vm.FACTS) | {'defrule'}
    vocab_sha = sha256('\n'.join(sorted(vocab)).encode()).hexdigest()
    spec = {
        'actions': dict(sorted(vm.ACTIONS.items())),
        'ages': dict(sorted(vm.AGES.items())),
        'buildings': sorted(vm.BUILDINGS),
        'facts': dict(sorted(vm.FACTS.items())),
        'stances': dict(sorted(vm.STANCES.items())),
        'tech': sorted(vm.TECH),
        'units': sorted(vm.UNITS),
    }
    spec_sha = sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'vm_vocabulary_sha256': vocab_sha, 'vm_spec_sha256': spec_sha}


def _pinned_references() -> tuple[dict, dict]:
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    validate_manifest(manifest)
    profiles = json.loads(PROFILES.read_text(encoding='utf-8'))
    if CONTROL not in profiles.get('entries', {}):
        raise ValueError('missing pinned control entry')
    return manifest, profiles


def _zero_counts(keys: tuple[str, ...]) -> dict[str, int]:
    return {key: 0 for key in keys}


def _is_nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _classify_clause_error(message: str, node, *, is_fact: bool) -> str:
    if message in _CLAUSE_EXACT:
        return _CLAUSE_EXACT[message]
    if message.startswith('expected a signed 32-bit integer:'):
        return 'non_integer_or_overflow'
    if message.startswith('unsupported ') and ' parameters ' in message:
        return 'unsupported_signal_params'
    if message.startswith('unsupported command or wrong argument count:'):
        vm = _require_vm()
        known = vm.FACTS if is_fact else vm.ACTIONS
        inner = node
        while is_fact and isinstance(inner, tuple) and len(inner) == 2 and inner[0] == 'not':
            inner = inner[1]
        if not isinstance(inner, tuple) or not inner or not isinstance(inner[0], str):
            return 'malformed_clause'
        head = inner[0]
        if is_fact and head in LOGICAL_COMBINATORS:
            return 'unsupported_logical_combinator'
        if head in known:
            return 'wrong_arity'
        return 'unsupported_command'
    return 'other_validation_error'


def _classify_whole_file_error(message: str) -> str:
    if message in _WHOLE_FILE_EXACT:
        return _WHOLE_FILE_EXACT[message]
    if (message in _CLAUSE_EXACT
            or message.startswith('expected a signed 32-bit integer:')
            or message.startswith('unsupported command or wrong argument count:')
            or (message.startswith('unsupported ') and ' parameters ' in message)):
        return 'rule_validation_error'
    return 'other_reader_error'


def _classify_parse_error(message: str) -> str:
    return _PARSE_EXACT.get(message, 'other_parse_error')


def _structural_elements(node) -> int:
    if not isinstance(node, tuple):
        return 1
    return 1 + sum(_structural_elements(child) for child in node[1:] if isinstance(child, tuple))


def _derive_readiness(
    *,
    per_files: int,
    xs_files: int,
    whole_passed: int,
    whole_failed: int,
    whole_rules: int,
    parse_failed: int,
    unstable_layout: int,
    rules_total: int,
    rules_passed: int,
    rules_failed: int,
    failed_validation_rules: int,
    over_32_validated: int,
    over_32_structural: int,
) -> dict:
    blockers: list[str] = []
    if per_files == 0:
        blockers.append('no_per_files')
    elif per_files > 1:
        blockers.append('multi_file_tree')
    if xs_files > 0:
        blockers.append('xs_dependencies')
    if whole_failed > 0:
        blockers.append('whole_file_reader_failed')
    if parse_failed > 0:
        blockers.append('parse_failed')
    if unstable_layout > 0:
        blockers.append('unstable_layout')
    if rules_total == 0:
        blockers.append('no_rules')
    if failed_validation_rules > 0:
        blockers.append('rules_failed_validation')
    if over_32_validated > 0 or over_32_structural > 0:
        blockers.append('rules_over_32_budget')
    if whole_failed == 0 and parse_failed == 0 and per_files > 0 and whole_rules != rules_total:
        blockers.append('rule_count_mismatch')

    whole_file_complete = per_files > 0 and whole_failed == 0 and whole_passed == per_files
    all_rules_syntax_ok = (
        per_files > 0
        and parse_failed == 0
        and rules_total > 0
        and rules_failed == 0
        and over_32_validated == 0
        and over_32_structural == 0
    )
    return {
        'whole_file_complete': whole_file_complete,
        'all_rules_syntax_ok': all_rules_syntax_ok,
        'any_rule_syntax_ok': rules_passed > 0,
        'ready_to_field_in_vm': not blockers,
        'field_blockers': blockers,
    }


def _scan_one_per(raw: bytes) -> dict:
    """Inspect one PER/PER2 byte payload via Reader and teacher_flow.parse + Reader.validate."""
    vm = _require_vm()

    # 1. Whole-file read with tools.per_vm.Reader (exact ASCII/line/top-level rules).
    whole_ok = False
    whole_err: str | None = None
    whole_rules = 0
    whole_max_elements = 0
    try:
        reader = vm.Reader(raw.decode('utf-8', errors='replace'))
        whole_ok = True
        whole_rules = len(reader.rules)
        whole_max_elements = reader.max_length
    except ValueError as exc:
        whole_err = _classify_whole_file_error(str(exc))

    # 2. Per-rule split with tools.teacher_flow.parse, then Reader.validate(FACTS/ACTIONS) + 32 budget.
    parse_ok = False
    parse_err: str | None = None
    stable = False
    rules_total = rules_passed = rules_failed = 0
    failed_facts_only = failed_actions_only = failed_both_sides = failed_budget_only = 0
    facts_total = facts_passed = facts_failed = 0
    actions_total = actions_passed = actions_failed = 0
    fact_failures: Counter[str] = Counter()
    action_failures: Counter[str] = Counter()
    max_validated = 0
    max_structural = 0
    over_32_validated = 0
    over_32_structural = 0

    try:
        rules, _, stable = parse_flow(raw.decode('utf-8-sig', errors='replace'))
        parse_ok = True
    except ValueError as exc:
        parse_err = _classify_parse_error(str(exc))
        rules = []

    for facts, actions in rules:
        rules_total += 1
        structural = sum(_structural_elements(f) for f in facts) + sum(_structural_elements(a) for a in actions)
        if structural > max_structural:
            max_structural = structural
        if structural > ELEMENT_LIMIT:
            over_32_structural += 1

        validator = _blank_reader()
        rule_fact_failed = False
        rule_action_failed = False
        validated_count = 0

        for fact in facts:
            facts_total += 1
            try:
                validated_count += validator.validate(fact, vm.FACTS)
                facts_passed += 1
            except ValueError as exc:
                facts_failed += 1
                rule_fact_failed = True
                fact_failures[_classify_clause_error(str(exc), fact, is_fact=True)] += 1

        for action in actions:
            actions_total += 1
            try:
                validated_count += validator.validate(action, vm.ACTIONS)
                actions_passed += 1
            except ValueError as exc:
                actions_failed += 1
                rule_action_failed = True
                action_failures[_classify_clause_error(str(exc), action, is_fact=False)] += 1

        if rule_fact_failed and rule_action_failed:
            rules_failed += 1
            failed_both_sides += 1
        elif rule_fact_failed:
            rules_failed += 1
            failed_facts_only += 1
        elif rule_action_failed:
            rules_failed += 1
            failed_actions_only += 1
        else:
            if validated_count > max_validated:
                max_validated = validated_count
            if not facts or not actions or validated_count > ELEMENT_LIMIT:
                rules_failed += 1
                failed_budget_only += 1
                if validated_count > ELEMENT_LIMIT:
                    over_32_validated += 1
            else:
                rules_passed += 1

    return {
        'whole_ok': whole_ok,
        'whole_err': whole_err,
        'whole_rules': whole_rules,
        'whole_max_elements': whole_max_elements,
        'parse_ok': parse_ok,
        'parse_err': parse_err,
        'stable': stable,
        'rules_total': rules_total,
        'rules_passed': rules_passed,
        'rules_failed': rules_failed,
        'failed_facts_only': failed_facts_only,
        'failed_actions_only': failed_actions_only,
        'failed_both_sides': failed_both_sides,
        'failed_budget_only': failed_budget_only,
        'facts_total': facts_total,
        'facts_passed': facts_passed,
        'facts_failed': facts_failed,
        'actions_total': actions_total,
        'actions_passed': actions_passed,
        'actions_failed': actions_failed,
        'fact_failures': fact_failures,
        'action_failures': action_failures,
        'max_validated': max_validated,
        'max_structural': max_structural,
        'over_32_validated': over_32_validated,
        'over_32_structural': over_32_structural,
    }


def _aggregate_scans(
    scans: list[dict],
    *,
    per_only_files: int,
    per2_files: int,
    per_bytes: int,
    xs_files: int,
    xs_bytes: int,
    tree_sha256: str,
    per_aggregate_sha256: str,
    per_tree_sha256: str,
    xs_tree_sha256: str,
    matches_pinned_official: bool | None,
) -> dict:
    per_files = per_only_files + per2_files
    if len(scans) != per_files:
        raise ValueError('scan count mismatch')

    whole_failures = _zero_counts(WHOLE_FILE_FAILURE_CATEGORIES)
    parse_failures = _zero_counts(PARSE_FAILURE_CATEGORIES)
    fact_failures = _zero_counts(CLAUSE_FAILURE_CATEGORIES)
    action_failures = _zero_counts(CLAUSE_FAILURE_CATEGORIES)

    whole_passed = whole_failed = whole_rules = whole_max = 0
    parse_passed = parse_failed = stable_files = unstable_files = 0
    files_with_rules = files_without_rules = 0
    rules_total = rules_passed = rules_failed = 0
    failed_facts_only = failed_actions_only = failed_both_sides = failed_budget_only = 0
    facts_total = facts_passed = facts_failed = 0
    actions_total = actions_passed = actions_failed = 0
    max_validated = max_structural = 0
    over_32_validated = over_32_structural = 0

    for item in scans:
        if item['whole_ok']:
            whole_passed += 1
            whole_rules += item['whole_rules']
            whole_max = max(whole_max, item['whole_max_elements'])
        else:
            whole_failed += 1
            whole_failures[item['whole_err']] += 1

        if item['parse_ok']:
            parse_passed += 1
            if item['stable']:
                stable_files += 1
            else:
                unstable_files += 1
            if item['rules_total'] > 0:
                files_with_rules += 1
            else:
                files_without_rules += 1
        else:
            parse_failed += 1
            parse_failures[item['parse_err']] += 1

        rules_total += item['rules_total']
        rules_passed += item['rules_passed']
        rules_failed += item['rules_failed']
        failed_facts_only += item['failed_facts_only']
        failed_actions_only += item['failed_actions_only']
        failed_both_sides += item['failed_both_sides']
        failed_budget_only += item['failed_budget_only']
        facts_total += item['facts_total']
        facts_passed += item['facts_passed']
        facts_failed += item['facts_failed']
        actions_total += item['actions_total']
        actions_passed += item['actions_passed']
        actions_failed += item['actions_failed']
        for key, count in item['fact_failures'].items():
            fact_failures[key] += count
        for key, count in item['action_failures'].items():
            action_failures[key] += count
        max_validated = max(max_validated, item['max_validated'])
        max_structural = max(max_structural, item['max_structural'])
        over_32_validated += item['over_32_validated']
        over_32_structural += item['over_32_structural']

    readiness = _derive_readiness(
        per_files=per_files,
        xs_files=xs_files,
        whole_passed=whole_passed,
        whole_failed=whole_failed,
        whole_rules=whole_rules,
        parse_failed=parse_failed,
        unstable_layout=unstable_files,
        rules_total=rules_total,
        rules_passed=rules_passed,
        rules_failed=rules_failed,
        failed_validation_rules=failed_facts_only + failed_actions_only + failed_both_sides,
        over_32_validated=over_32_validated,
        over_32_structural=over_32_structural,
    )

    return {
        'files': {
            'per_files': per_files,
            'per_only_files': per_only_files,
            'per2_files': per2_files,
            'xs_files': xs_files,
            'total_files': per_files + xs_files,
            'per_bytes': per_bytes,
            'xs_bytes': xs_bytes,
            'verified_per_hashes': per_files,
            'verified_xs_hashes': xs_files,
            'tree_sha256': tree_sha256,
            'per_aggregate_sha256': per_aggregate_sha256,
            'per_tree_sha256': per_tree_sha256,
            'xs_tree_sha256': xs_tree_sha256,
            'matches_pinned_official': matches_pinned_official,
        },
        'xs': {
            'files': xs_files,
            'bytes': xs_bytes,
            'verified_hashes': xs_files,
            'tree_sha256': xs_tree_sha256,
            'supported_by_vm': False,
            'executed': False,
        },
        'whole_file_reader': {
            'files_tested': per_files,
            'files_passed': whole_passed,
            'files_failed': whole_failed,
            'rules_loaded': whole_rules,
            'max_rule_elements': whole_max,
            'failure_categories': whole_failures,
        },
        'per_rule_parse': {
            'files_tested': per_files,
            'files_passed': parse_passed,
            'files_failed': parse_failed,
            'stable_layout_files': stable_files,
            'unstable_layout_files': unstable_files,
            'files_with_rules': files_with_rules,
            'files_without_rules': files_without_rules,
            'rules_total': rules_total,
            'rules_passed': rules_passed,
            'rules_failed': rules_failed,
            'failed_facts_only': failed_facts_only,
            'failed_actions_only': failed_actions_only,
            'failed_both_sides': failed_both_sides,
            'failed_budget_only': failed_budget_only,
            'rules_skipped': 0,
            'default_action_substitutions': 0,
            'failure_categories': parse_failures,
        },
        'clause_validation': {
            'facts_total': facts_total,
            'facts_passed': facts_passed,
            'facts_failed': facts_failed,
            'actions_total': actions_total,
            'actions_passed': actions_passed,
            'actions_failed': actions_failed,
            'fact_failure_categories': fact_failures,
            'action_failure_categories': action_failures,
        },
        'budget': {
            'element_limit': ELEMENT_LIMIT,
            'max_validated_rule_elements': max_validated,
            'max_structural_rule_elements': max_structural,
            'rules_over_32_validated': over_32_validated,
            'rules_over_32_structural': over_32_structural,
        },
        'readiness': readiness,
    }


def analyze_per_bytes(raw: bytes, *, is_per2: bool = False) -> dict:
    """Read-only compatibility summary for a single in-memory PER/PER2 byte payload."""
    if not isinstance(raw, bytes):
        raise TypeError('expected bytes')
    digest = sha256(raw).hexdigest()
    scan = _scan_one_per(raw)
    ext = 'entry.per2' if is_per2 else 'entry.per'
    return _aggregate_scans(
        [scan],
        per_only_files=0 if is_per2 else 1,
        per2_files=1 if is_per2 else 0,
        per_bytes=len(raw),
        xs_files=0,
        xs_bytes=0,
        tree_sha256=digest,
        per_aggregate_sha256=digest,
        per_tree_sha256=summary({ext: digest}),
        xs_tree_sha256=summary({}),
        matches_pinned_official=None,
    )


def analyze_control() -> dict:
    """Analyze the pinned AB-Control 0.5.6 script as the positive control."""
    _, profiles = _pinned_references()
    expected = profiles['entries'][CONTROL]
    with ZipFile(WITNESS) as archive:
        raw = archive.read('resources/_common/ai/AB-Control.per')
    if len(raw) != expected['bytes'] or sha256(raw).hexdigest() != expected['sha256']:
        raise ValueError('pinned control script hash mismatch')
    return analyze_per_bytes(raw, is_per2=False)


def analyze_game(game: Path, *, require_pinned: bool = False) -> dict:
    """Read-only audit of an installed official AoE2 DE PER/PER2 + XS tree.

    Discovers files via tools.teacher_audit.official, re-verifies every file's
    SHA-256 read-only, counts XS separately without parsing/executing it, and
    aggregates only predefined compatibility categories.
    """
    _require_vm()
    manifest, _ = _pinned_references()
    game_root = Path(game)
    inventory = official(game_root)
    common = game_root / 'resources/_common'

    per_digests: dict[str, str] = {}
    xs_digests: dict[str, str] = {}
    per_agg = sha256()
    per_scans: list[dict] = []
    per_only = per2_count = per_bytes = 0
    xs_count = xs_bytes = 0

    for rel, expected_digest in sorted(inventory['files'].items()):
        digest = check_digest(expected_digest)
        raw = local(common, rel).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError('official file digest changed during read')
        lower = rel.lower()
        if lower.endswith(('.per', '.per2')):
            if per_scans:
                per_agg.update(b'\n')
            per_agg.update(raw)
            per_bytes += len(raw)
            if lower.endswith('.per2'):
                per2_count += 1
            else:
                per_only += 1
            per_digests[rel] = digest
            per_scans.append(_scan_one_per(raw))
        elif lower.endswith('.xs'):
            xs_count += 1
            xs_bytes += len(raw)
            xs_digests[rel] = digest
        else:
            raise ValueError('unexpected file suffix in official inventory')

    if summary({**per_digests, **xs_digests}) != inventory['tree_sha256']:
        raise ValueError('official tree fingerprint mismatch')

    pinned_official = manifest['official']
    matches_pinned = (
        inventory['files'] == pinned_official['files']
        and inventory['tree_sha256'] == pinned_official['tree_sha256']
    )
    if require_pinned and not matches_pinned:
        raise ValueError('official tree does not match pinned manifest')

    return _aggregate_scans(
        per_scans,
        per_only_files=per_only,
        per2_files=per2_count,
        per_bytes=per_bytes,
        xs_files=xs_count,
        xs_bytes=xs_bytes,
        tree_sha256=inventory['tree_sha256'],
        per_aggregate_sha256=per_agg.hexdigest(),
        per_tree_sha256=summary(per_digests),
        xs_tree_sha256=summary(xs_digests),
        matches_pinned_official=matches_pinned,
    )


def collect(
    *,
    game: Path | None = None,
    per_file: Path | None = None,
    include_control: bool = True,
    require_pinned_official: bool = False,
) -> dict:
    """Build a deterministic, leak-free compatibility aggregate payload."""
    _require_vm()
    manifest, profiles = _pinned_references()
    entries: dict[str, dict] = {}
    if include_control:
        entries[CONTROL] = analyze_control()
    if game is not None:
        entries[OFFICIAL_LABEL] = analyze_game(game, require_pinned=require_pinned_official)
    if per_file is not None:
        target = Path(per_file)
        entries[SINGLE_LABEL] = analyze_per_bytes(
            target.read_bytes(),
            is_per2=target.suffix.lower() == '.per2',
        )
    if not entries:
        raise ValueError('at least one target must be selected')

    fingerprints = vm_fingerprints()
    return {
        'schema': SCHEMA,
        'static_only': True,
        'executed_native': False,
        'no_rule_skipping': True,
        'no_default_action_fallback': True,
        'native_engine_verified': False,
        'element_limit': ELEMENT_LIMIT,
        'vm_vocabulary_sha256': fingerprints['vm_vocabulary_sha256'],
        'vm_spec_sha256': fingerprints['vm_spec_sha256'],
        'pinned_official_tree_sha256': manifest['official']['tree_sha256'],
        'pinned_control_sha256': profiles['entries'][CONTROL]['sha256'],
        'entries': entries,
    }


def _check_bucket_map(mapping, expected_keys: tuple[str, ...], expected_total: int, label: str) -> None:
    if not isinstance(mapping, dict) or set(mapping.keys()) != set(expected_keys):
        raise ValueError(f'invalid {label} keys')
    if any(not _is_nonneg_int(v) for v in mapping.values()):
        raise ValueError(f'invalid {label} count')
    if sum(mapping.values()) != expected_total:
        raise ValueError(f'{label} total mismatch')


def _check_entry(label: str, entry: dict, manifest: dict, profiles: dict) -> None:
    if not isinstance(entry, dict):
        raise ValueError('invalid entry payload')
    expected_sections = {'files', 'xs', 'whole_file_reader', 'per_rule_parse', 'clause_validation', 'budget', 'readiness'}
    if set(entry.keys()) != expected_sections:
        raise ValueError('unexpected entry sections')

    files = entry['files']
    xs = entry['xs']
    whole = entry['whole_file_reader']
    parsed = entry['per_rule_parse']
    clauses = entry['clause_validation']
    budget = entry['budget']
    readiness = entry['readiness']

    file_keys = {
        'per_files', 'per_only_files', 'per2_files', 'xs_files', 'total_files',
        'per_bytes', 'xs_bytes', 'verified_per_hashes', 'verified_xs_hashes',
        'tree_sha256', 'per_aggregate_sha256', 'per_tree_sha256', 'xs_tree_sha256',
        'matches_pinned_official',
    }
    if not isinstance(files, dict) or set(files.keys()) != file_keys:
        raise ValueError('unexpected files metadata')
    for key in ('per_files', 'per_only_files', 'per2_files', 'xs_files', 'total_files',
                'per_bytes', 'xs_bytes', 'verified_per_hashes', 'verified_xs_hashes'):
        if not _is_nonneg_int(files[key]):
            raise ValueError('invalid files count')
    for key in ('tree_sha256', 'per_aggregate_sha256', 'per_tree_sha256', 'xs_tree_sha256'):
        check_digest(files[key])
    if files['matches_pinned_official'] not in (True, False, None):
        raise ValueError('invalid pinned official flag')
    if (files['per_only_files'] + files['per2_files'] != files['per_files']
            or files['per_files'] + files['xs_files'] != files['total_files']
            or files['verified_per_hashes'] != files['per_files']
            or files['verified_xs_hashes'] != files['xs_files']):
        raise ValueError('inconsistent file counts')

    if label == CONTROL:
        pin = profiles['entries'][CONTROL]
        if (files['per_files'] != 1 or files['xs_files'] != 0
                or files['per_bytes'] != pin['bytes']
                or files['per_aggregate_sha256'] != pin['sha256']
                or files['matches_pinned_official'] is not None):
            raise ValueError('control metadata mismatch')
    elif label == OFFICIAL_LABEL and files['matches_pinned_official'] is True:
        pin_official = profiles['entries'][OFFICIAL_LABEL]
        if (files['tree_sha256'] != manifest['official']['tree_sha256']
                or files['per_aggregate_sha256'] != pin_official['sha256']
                or files['per_files'] != pin_official['per_files']
                or files['total_files'] != len(manifest['official']['files'])):
            raise ValueError('pinned official metadata mismatch')

    xs_keys = {'files', 'bytes', 'verified_hashes', 'tree_sha256', 'supported_by_vm', 'executed'}
    if not isinstance(xs, dict) or set(xs.keys()) != xs_keys:
        raise ValueError('unexpected xs section')
    if (xs['files'] != files['xs_files'] or xs['bytes'] != files['xs_bytes']
            or xs['verified_hashes'] != files['verified_xs_hashes']
            or xs['tree_sha256'] != files['xs_tree_sha256']
            or xs['supported_by_vm'] is not False or xs['executed'] is not False):
        raise ValueError('inconsistent xs summary')

    whole_keys = {'files_tested', 'files_passed', 'files_failed', 'rules_loaded', 'max_rule_elements', 'failure_categories'}
    if not isinstance(whole, dict) or set(whole.keys()) != whole_keys:
        raise ValueError('unexpected whole_file_reader section')
    for key in ('files_tested', 'files_passed', 'files_failed', 'rules_loaded', 'max_rule_elements'):
        if not _is_nonneg_int(whole[key]):
            raise ValueError('invalid whole_file_reader count')
    if (whole['files_tested'] != files['per_files']
            or whole['files_passed'] + whole['files_failed'] != whole['files_tested']
            or whole['max_rule_elements'] > ELEMENT_LIMIT
            or (whole['files_passed'] == 0 and (whole['rules_loaded'] != 0 or whole['max_rule_elements'] != 0))
            or (whole['files_passed'] > 0 and (whole['rules_loaded'] < whole['files_passed']
                                               or whole['max_rule_elements'] < 2))):
        raise ValueError('inconsistent whole_file_reader counts')
    _check_bucket_map(whole['failure_categories'], WHOLE_FILE_FAILURE_CATEGORIES,
                      whole['files_failed'], 'whole_file_failure_categories')

    parse_keys = {
        'files_tested', 'files_passed', 'files_failed',
        'stable_layout_files', 'unstable_layout_files',
        'files_with_rules', 'files_without_rules',
        'rules_total', 'rules_passed', 'rules_failed',
        'failed_facts_only', 'failed_actions_only', 'failed_both_sides', 'failed_budget_only',
        'rules_skipped', 'default_action_substitutions', 'failure_categories',
    }
    if not isinstance(parsed, dict) or set(parsed.keys()) != parse_keys:
        raise ValueError('unexpected per_rule_parse section')
    for key in parse_keys - {'failure_categories'}:
        if not _is_nonneg_int(parsed[key]):
            raise ValueError('invalid per_rule_parse count')
    if (parsed['files_tested'] != files['per_files']
            or parsed['files_passed'] + parsed['files_failed'] != parsed['files_tested']
            or parsed['stable_layout_files'] + parsed['unstable_layout_files'] != parsed['files_passed']
            or parsed['files_with_rules'] + parsed['files_without_rules'] != parsed['files_passed']
            or (parsed['files_with_rules'] == 0 and parsed['rules_total'] != 0)
            or (parsed['files_with_rules'] > 0 and parsed['rules_total'] < parsed['files_with_rules'])
            or parsed['rules_passed'] + parsed['rules_failed'] != parsed['rules_total']
            or (parsed['failed_facts_only'] + parsed['failed_actions_only']
                + parsed['failed_both_sides'] + parsed['failed_budget_only'] != parsed['rules_failed'])
            or parsed['rules_skipped'] != 0
            or parsed['default_action_substitutions'] != 0):
        raise ValueError('inconsistent per_rule_parse counts')
    _check_bucket_map(parsed['failure_categories'], PARSE_FAILURE_CATEGORIES,
                      parsed['files_failed'], 'parse_failure_categories')
    if (label == OFFICIAL_LABEL and files['matches_pinned_official'] is True
            and parsed['files_failed'] == 0
            and parsed['rules_total'] != manifest['official']['forms']['defrule']):
        raise ValueError('pinned official rule total mismatch')

    clause_keys = {
        'facts_total', 'facts_passed', 'facts_failed',
        'actions_total', 'actions_passed', 'actions_failed',
        'fact_failure_categories', 'action_failure_categories',
    }
    if not isinstance(clauses, dict) or set(clauses.keys()) != clause_keys:
        raise ValueError('unexpected clause_validation section')
    for key in ('facts_total', 'facts_passed', 'facts_failed',
                'actions_total', 'actions_passed', 'actions_failed'):
        if not _is_nonneg_int(clauses[key]):
            raise ValueError('invalid clause_validation count')
    if (clauses['facts_passed'] + clauses['facts_failed'] != clauses['facts_total']
            or clauses['actions_passed'] + clauses['actions_failed'] != clauses['actions_total']
            or (parsed['rules_total'] == 0 and (clauses['facts_total'] != 0 or clauses['actions_total'] != 0))
            or (parsed['rules_total'] > 0 and (clauses['facts_total'] < parsed['rules_total']
                                               or clauses['actions_total'] < parsed['rules_total']))
            or parsed['failed_facts_only'] + parsed['failed_both_sides'] > clauses['facts_failed']
            or parsed['failed_actions_only'] + parsed['failed_both_sides'] > clauses['actions_failed']
            or (clauses['facts_failed'] == 0 and (parsed['failed_facts_only'] or parsed['failed_both_sides']))
            or (clauses['actions_failed'] == 0 and (parsed['failed_actions_only'] or parsed['failed_both_sides']))):
        raise ValueError('inconsistent clause_validation counts')
    _check_bucket_map(clauses['fact_failure_categories'], CLAUSE_FAILURE_CATEGORIES,
                      clauses['facts_failed'], 'fact_failure_categories')
    _check_bucket_map(clauses['action_failure_categories'], CLAUSE_FAILURE_CATEGORIES,
                      clauses['actions_failed'], 'action_failure_categories')

    budget_keys = {
        'element_limit', 'max_validated_rule_elements', 'max_structural_rule_elements',
        'rules_over_32_validated', 'rules_over_32_structural',
    }
    if not isinstance(budget, dict) or set(budget.keys()) != budget_keys:
        raise ValueError('unexpected budget section')
    for key in budget_keys:
        if not _is_nonneg_int(budget[key]):
            raise ValueError('invalid budget count')
    validated_rules = parsed['rules_passed'] + budget['rules_over_32_validated']
    if (budget['element_limit'] != ELEMENT_LIMIT
            or budget['rules_over_32_validated'] != parsed['failed_budget_only']
            or budget['rules_over_32_validated'] > budget['rules_over_32_structural']
            or budget['rules_over_32_structural'] > parsed['rules_total']
            or budget['max_validated_rule_elements'] > budget['max_structural_rule_elements']
            or (validated_rules == 0 and budget['max_validated_rule_elements'] != 0)
            or (validated_rules > 0 and budget['max_validated_rule_elements'] < 2)
            or (parsed['rules_total'] == 0 and budget['max_structural_rule_elements'] != 0)
            or (parsed['rules_total'] > 0 and budget['max_structural_rule_elements'] < 2)
            or (budget['rules_over_32_validated'] > 0) != (budget['max_validated_rule_elements'] > ELEMENT_LIMIT)
            or (budget['rules_over_32_structural'] > 0) != (budget['max_structural_rule_elements'] > ELEMENT_LIMIT)):
        raise ValueError('inconsistent budget counts')

    expected_readiness = _derive_readiness(
        per_files=files['per_files'],
        xs_files=files['xs_files'],
        whole_passed=whole['files_passed'],
        whole_failed=whole['files_failed'],
        whole_rules=whole['rules_loaded'],
        parse_failed=parsed['files_failed'],
        unstable_layout=parsed['unstable_layout_files'],
        rules_total=parsed['rules_total'],
        rules_passed=parsed['rules_passed'],
        rules_failed=parsed['rules_failed'],
        failed_validation_rules=(parsed['failed_facts_only'] + parsed['failed_actions_only']
                                 + parsed['failed_both_sides']),
        over_32_validated=budget['rules_over_32_validated'],
        over_32_structural=budget['rules_over_32_structural'],
    )
    if readiness != expected_readiness:
        raise ValueError('inconsistent readiness summary')


def check_archive(archive: dict, observed: dict | None = None) -> dict:
    """Verify aggregate schema, arithmetic invariants, and optional live recomputation."""
    manifest, profiles = _pinned_references()
    if not isinstance(archive, dict):
        raise ValueError('invalid aggregate payload')
    expected_top = {
        'schema', 'static_only', 'executed_native', 'no_rule_skipping',
        'no_default_action_fallback', 'native_engine_verified', 'element_limit',
        'vm_vocabulary_sha256', 'vm_spec_sha256',
        'pinned_official_tree_sha256', 'pinned_control_sha256', 'entries',
    }
    if set(archive.keys()) != expected_top:
        raise ValueError('unexpected aggregate metadata keys')
    if (archive['schema'] != SCHEMA
            or archive['static_only'] is not True
            or archive['executed_native'] is not False
            or archive['no_rule_skipping'] is not True
            or archive['no_default_action_fallback'] is not True
            or archive['native_engine_verified'] is not False
            or archive['element_limit'] != ELEMENT_LIMIT
            or archive['pinned_official_tree_sha256'] != manifest['official']['tree_sha256']
            or archive['pinned_control_sha256'] != profiles['entries'][CONTROL]['sha256']):
        raise ValueError('unexpected aggregate metadata values')
    check_digest(archive['vm_vocabulary_sha256'])
    check_digest(archive['vm_spec_sha256'])

    if NUMPY_AVAILABLE:
        fingerprints = vm_fingerprints()
        if (archive['vm_vocabulary_sha256'] != fingerprints['vm_vocabulary_sha256']
                or archive['vm_spec_sha256'] != fingerprints['vm_spec_sha256']):
            raise ValueError('vm vocabulary or spec changed; regenerate aggregate')

    entries = archive['entries']
    if not isinstance(entries, dict) or not entries or not set(entries.keys()).issubset(ALLOWED_LABELS):
        raise ValueError('unexpected aggregate entry labels')
    for label, entry in entries.items():
        _check_entry(label, entry, manifest, profiles)

    recomputed: list[str] = []
    if observed is not None:
        if ({k: v for k, v in archive.items() if k != 'entries'}
                != {k: v for k, v in observed.items() if k != 'entries'}):
            raise ValueError('aggregate metadata differs from recomputed output')
        for label, row in observed['entries'].items():
            if label not in entries or entries[label] != row:
                raise ValueError('recomputed entry differs from aggregate')
            recomputed.append(label)

    return {
        'consistent': True,
        'checked_entries': sorted(entries.keys()),
        'recomputed': sorted(recomputed),
    }


def _format_json(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + '\n'


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument('--game', type=Path, help='explicit local AoE2 DE install root (read-only)')
    cli.add_argument('--per-file', type=Path, help='optional standalone local PER/PER2 file (read-only)')
    cli.add_argument('--no-control', action='store_true',
                     help='omit the built-in AB-Control 0.5.6 positive control entry')
    cli.add_argument('--require-pinned-official', action='store_true',
                     help='fail if --game does not match experiments/teachers/sources.json')
    cli.add_argument('--output', type=Path,
                     help='write aggregate JSON to a new file (refuses to overwrite existing files)')
    cli.add_argument('--check', nargs='?', const='', type=str, default=None,
                     help='verify an existing aggregate JSON file (or --output path) without writing')
    args = cli.parse_args(argv)

    if args.require_pinned_official and args.game is None:
        cli.error('--require-pinned-official requires --game')

    check_path: Path | None = None
    if args.check is not None:
        if args.check == '':
            if args.output is None:
                cli.error('--check requires an aggregate file path or --output PATH')
            check_path = args.output
        else:
            if args.output is not None:
                cli.error('pass either --check PATH or --output PATH --check, not both')
            check_path = Path(args.check)

    try:
        include_control = not args.no_control
        if check_path is not None:
            archive = json.loads(check_path.read_text(encoding='utf-8'))
            observed = None
            if NUMPY_AVAILABLE and (include_control or args.game is not None or args.per_file is not None):
                observed = collect(
                    game=args.game,
                    per_file=args.per_file,
                    include_control=include_control,
                    require_pinned_official=args.require_pinned_official,
                )
            result = check_archive(archive, observed)
            print(_format_json(result), end='')
            return 0

        payload = collect(
            game=args.game,
            per_file=args.per_file,
            include_control=include_control,
            require_pinned_official=args.require_pinned_official,
        )
        rendered = _format_json(payload)
        if args.output is not None:
            write_new_file(args.output, rendered)
        print(rendered, end='')
        return 0
    except FileExistsError:
        cli.error('refusing to overwrite existing output file')
    except RuntimeError:
        cli.error('tools.per_vm requires existing NumPy; do not install automatically')
    except json.JSONDecodeError:
        cli.error('invalid aggregate JSON')
    except OSError:
        cli.error('unreadable or unavailable local input or output path')
    except ValueError:
        cli.error('compatibility audit or aggregate verification failed')


if __name__ == '__main__':
    raise SystemExit(main())
