"""Offline, NumPy-free tests for tools.xs_cases boundary scenarios."""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
import re
import unittest

from tools import (
    learned_actor,
    learned_priority as policy,
    learned_probe as probe,
    learned_reference as reference,
    learned_vm,
    xs_cases,
)

LABEL_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*\Z')
VALID_UNIT_IDS = frozenset((*probe.LINES, 74))


def _is_plain_int(value: object) -> bool:
    return type(value) is int


def _mode(scene: probe.Scene) -> str:
    return probe.LAYOUTS[scene.others]


class XsCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.items = list(xs_cases.cases())
        cls.by_label = {label: (scene, rows) for label, scene, rows in cls.items}
        cls.actors = {mode: learned_actor.load_actor(mode) for mode in ('general', 'crowd', 'lines')}
        cls.program = policy.decision()

    def test_structure_labels_dedup_and_count(self) -> None:
        self.assertGreaterEqual(len(self.items), 500)
        self.assertLessEqual(len(self.items), 2500)

        labels: set[str] = set()
        keys: set[tuple[probe.Scene, tuple[tuple[int, int, int], ...]]] = set()
        for item in self.items:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 3)
            label, scene, rows = item
            self.assertIsInstance(label, str)
            self.assertTrue(label.isascii(), label)
            self.assertRegex(label, LABEL_RE)
            self.assertNotIn(label, labels, f'duplicate label: {label}')
            labels.add(label)

            self.assertIsInstance(scene, probe.Scene)
            self.assertIsInstance(rows, list)
            self.assertEqual(len(rows), reference.SLOTS, label)
            for row in rows:
                self.assertIsInstance(row, tuple)
                self.assertEqual(len(row), 3)
                self.assertTrue(all(_is_plain_int(v) for v in row), f'{label}: {row!r}')
                self.assertIn(row[0], VALID_UNIT_IDS, f'{label}: {row!r}')

            key = (scene, tuple(rows))
            self.assertNotIn(key, keys, f'duplicate input on {label}')
            keys.add(key)

    def test_reproducible_and_isolated_lists(self) -> None:
        first = list(xs_cases.cases())
        first[0][2][0] = (999, 999, 999)
        second = list(xs_cases.cases())
        self.assertEqual(self.items, second)

    def test_static_hygiene_no_random_numpy_probe_scenes_or_archive(self) -> None:
        source = Path(xs_cases.__file__).read_text(encoding='utf-8')
        tree = ast.parse(source)
        imported: set[str] = set()
        attr_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])
            elif isinstance(node, ast.Attribute):
                attr_names.add(node.attr)
        self.assertNotIn('numpy', imported)
        self.assertNotIn('random', imported)
        self.assertNotIn('scenes', attr_names)
        self.assertNotIn('ARCHIVE', attr_names)
        self.assertNotIn('CHECKS', attr_names)

    def test_internal_consistency_and_layouts(self) -> None:
        seen_layouts: set[str] = set()
        seats_by_layout: dict[str, set[int]] = defaultdict(set)
        for label, scene, _ in self.items:
            self.assertIn(scene.others, probe.LAYOUTS, label)
            seen_layouts.add(scene.others)

            self.assertTrue(_is_plain_int(scene.seat), label)
            self.assertGreaterEqual(scene.seat, 1, label)
            self.assertLessEqual(scene.seat, 8, label)
            seats_by_layout[scene.others].add(scene.seat)

            self.assertEqual(len(scene.stock), 3, label)
            self.assertTrue(all(_is_plain_int(v) and v >= 0 for v in scene.stock), label)
            self.assertEqual(len(scene.own), 7, label)
            self.assertTrue(all(_is_plain_int(v) and v >= 0 for v in scene.own), label)
            self.assertEqual(len(scene.seen), 7, label)
            self.assertTrue(all(_is_plain_int(v) and v >= 0 for v in scene.seen), label)
            self.assertEqual(len(scene.upgraded), 3, label)
            self.assertTrue(all(type(v) is bool for v in scene.upgraded), label)
            self.assertEqual(len(scene.sites), 3, label)
            self.assertTrue(all(_is_plain_int(v) and v in (0, 1, 2, 3) for v in scene.sites), label)
            self.assertEqual(len(scene.busy), 3, label)
            self.assertTrue(all(type(v) is bool for v in scene.busy), label)
            self.assertEqual(len(scene.disabled), 7, label)
            self.assertTrue(all(type(v) is bool for v in scene.disabled), label)
            for extra in (scene.halberdiers, scene.donjon, scene.camels):
                self.assertTrue(_is_plain_int(extra) and extra >= 0, label)

            # Own units must match researched tier for each upgradeable line.
            for k in range(3):
                if scene.upgraded[k]:
                    self.assertEqual(scene.own[k + 4], 0, f'{label}: base unit owned after upgrade')
                else:
                    self.assertEqual(scene.own[k + 1], 0, f'{label}: upgraded unit owned before upgrade')
            # Only completed buildings (sites >= 2) may be busy.
            for s in range(3):
                if scene.sites[s] < 2:
                    self.assertFalse(scene.busy[s], f'{label}: incomplete site cannot be busy')
            # Disabled units are not owned.
            for i in range(7):
                if scene.disabled[i]:
                    self.assertEqual(scene.own[i], 0, f'{label}: disabled unit owned')

            facts, *_, target = probe.game_facts(scene)
            self.assertGreaterEqual(target, 1, label)
            self.assertLessEqual(target, 8, label)
            self.assertTrue(facts[f'(player-number {scene.seat})'], label)
            self.assertEqual(
                sum(1 for n in range(1, 9) if facts[f'(player-number {n})']),
                1,
                label,
            )

        self.assertEqual(seen_layouts, set(probe.LAYOUTS))
        for layout in probe.LAYOUTS:
            self.assertEqual(seats_by_layout[layout], set(range(1, 9)), layout)

    def test_all_policy_thresholds_minus1_eq_plus1_and_isolated_steps(self) -> None:
        by_mode_x: dict[str, list[dict[str, int]]] = defaultdict(list)
        by_mode_scenes: dict[str, set[probe.Scene]] = defaultdict(set)
        lines_avail_branches: dict[str, set[str]] = defaultdict(set)

        for _, scene, _ in self.items:
            mode = _mode(scene)
            facts, x, *_ = probe.game_facts(scene)
            by_mode_x[mode].append(x)
            by_mode_scenes[mode].add(scene)
            if mode == 'lines':
                for idx, unit in enumerate(probe.UNITS[1:4]):
                    tech = probe.TECH[idx]
                    unit_id = probe.TYPES[idx + 1]
                    if facts[f'(research-completed {tech})'] and facts[f'(can-train {unit_id})']:
                        lines_avail_branches[unit].add('train')
                    if not facts[f'(research-completed {tech})'] and facts[f'(can-research {tech})']:
                        lines_avail_branches[unit].add('research')

        unit_index = {name: i for i, name in enumerate(probe.UNITS)}
        stock_index = {'food': 0, 'wood': 1, 'gold': 2}

        for mode, actor in self.actors.items():
            xs = by_mode_x[mode]
            mode_scenes = by_mode_scenes[mode]
            for feat in actor.features[1:]:
                field, cut_text = feat.split('>=')
                cut = int(cut_text)
                values = {x[field] for x in xs}
                if field in stock_index or field.startswith(('own_', 'seen_')):
                    for wanted in (cut - 1, cut, cut + 1):
                        self.assertIn(wanted, values, f'{mode} missing {field}={wanted}')
                    # Verify an isolated single-field triple (cut-1, cut, cut+1).
                    has_triple = False
                    for sc in mode_scenes:
                        if field in stock_index:
                            ax = stock_index[field]
                            if sc.stock[ax] != cut:
                                continue
                            s_lo = replace(sc, stock=sc.stock[:ax] + (cut - 1,) + sc.stock[ax + 1:])
                            s_hi = replace(sc, stock=sc.stock[:ax] + (cut + 1,) + sc.stock[ax + 1:])
                        else:
                            kind, _, uname = field.partition('_')
                            uidx = unit_index[uname]
                            vec = getattr(sc, kind)
                            if vec[uidx] != cut:
                                continue
                            s_lo = replace(sc, **{kind: vec[:uidx] + (cut - 1,) + vec[uidx + 1:]})
                            s_hi = replace(sc, **{kind: vec[:uidx] + (cut + 1,) + vec[uidx + 1:]})
                        if s_lo in mode_scenes and s_hi in mode_scenes:
                            has_triple = True
                            break
                    self.assertTrue(has_triple, f'{mode} missing isolated +/-1 triple for {feat}')
                else:
                    self.assertEqual(values, {0, 1}, f'{mode} binary feature {feat}: {values}')

        for unit in probe.UNITS[1:4]:
            self.assertEqual(lines_avail_branches[unit], {'train', 'research'}, unit)

    def test_upgrades_sites_veto_queue_and_diplomacy_coverage(self) -> None:
        all_upgrades = set(product((False, True), repeat=3))
        all_sites = set(product((0, 1, 2, 3), repeat=3))
        upgrades_by_mode: dict[str, set[tuple[bool, bool, bool]]] = defaultdict(set)
        sites_by_mode: dict[str, set[tuple[int, int, int]]] = defaultdict(set)
        busy_by_mode: dict[str, set[tuple[bool, bool, bool]]] = defaultdict(set)

        merged_spear_veto_modes: set[str] = set()
        cross_line_no_veto_modes: set[str] = set()
        camels_flip_modes: dict[str, set[bool]] = defaultdict(set)
        donjon_flip_modes: dict[str, set[bool]] = defaultdict(set)
        has_site3_no_foundation = False
        has_one_way_x = False
        has_eight_seats_full = False
        has_slot0_swap = False
        has_slot14_swap = False
        has_dup_skip_neg = False
        has_top_uncontrolled = False
        has_top_neg_protected = False
        has_top_zero_swapped = False
        research_defers: set[tuple[str, str]] = set()
        promoted_lines_by_mode: dict[str, set[int]] = defaultdict(set)

        for label, scene, rows in self.items:
            mode = _mode(scene)
            upgrades_by_mode[mode].add(scene.upgraded)
            sites_by_mode[mode].add(scene.sites)
            busy_by_mode[mode].add(scene.busy)

            facts, x, legal, researched, trainable, ready, _ = probe.game_facts(scene)
            actor = self.actors[mode]
            obs = {f.split('>=')[0]: x[f.split('>=')[0]] for f in actor.features[1:]}
            pick = actor.choose(obs, legal.intersection(actor.actions))
            spear_sum = scene.seen[4] + scene.seen[1] + scene.halberdiers
            veto = pick == 'knight' and (spear_sum >= 3 or scene.donjon >= 3 or scene.camels >= 3)
            slot = reference.choose_slot(rows, 'wait' if veto else pick, researched, trainable, ready)

            if any(v == 3 for v in scene.sites):
                for b, v in zip(probe.BUILDINGS, scene.sites):
                    if v == 3:
                        self.assertEqual(x['complete_' + b], 1)
                        self.assertEqual(x['foundation_' + b], 0)
                        has_site3_no_foundation = True
            if 'x' in scene.others:
                has_one_way_x = True
                # Verify one-way enemy is NOT counted as mutual enemy in facts.
                one_way = [
                    n for n in range(1, 9)
                    if facts[f'(stance-toward {n} enemy)'] and not facts[f'(players-stance {n} enemy)']
                ]
                self.assertEqual(len(one_way), 1, label)
            if scene.others == 'eeeeeee':
                self.assertTrue(all(facts[f'(player-in-game {n})'] for n in range(1, 9)), label)
                has_eight_seats_full = True

            if pick == 'knight' and max(scene.seen[4], scene.seen[1], scene.halberdiers) < 3 and spear_sum >= 3:
                merged_spear_veto_modes.add(mode)
            if pick == 'knight' and spear_sum == 2 and scene.donjon == 2 and scene.camels == 2:
                self.assertFalse(veto, label)
                self.assertIsNotNone(slot, label)
                cross_line_no_veto_modes.add(mode)
            if pick == 'knight' and spear_sum == 0 and scene.donjon == 0 and scene.camels in (2, 3):
                camels_flip_modes[mode].add(veto)
            if pick == 'knight' and spear_sum == 0 and scene.camels == 0 and scene.donjon in (2, 3):
                donjon_flip_modes[mode].add(veto)

            if pick in probe.UNITS[1:4] and pick not in researched:
                self.assertIsNone(slot, label)
                research_defers.add((mode, pick))
            if slot == 0:
                has_slot0_swap = True
            if slot == 14:
                has_slot14_swap = True
            if rows[15][0] == 74 and slot is None and pick != 'wait':
                has_top_uncontrolled = True
            if rows[15][2] == -1 and rows[15][0] in reference.CONTROLLED and slot is None and pick != 'wait':
                has_top_neg_protected = True
            if rows[15][2] == 0 and slot is not None:
                has_top_zero_swapped = True
            if slot is not None:
                want_id = rows[slot][0]
                promoted_lines_by_mode[mode].add(want_id)
                if any(rows[j][0] == want_id and rows[j][2] < 0 for j in range(slot + 1, 15)):
                    has_dup_skip_neg = True

        for mode in ('general', 'crowd', 'lines'):
            self.assertEqual(upgrades_by_mode[mode], all_upgrades, mode)
            self.assertEqual(busy_by_mode[mode], all_upgrades, mode)
            self.assertEqual(camels_flip_modes[mode], {False, True}, mode)
            self.assertEqual(donjon_flip_modes[mode], {False, True}, mode)
            self.assertEqual(promoted_lines_by_mode[mode], set(probe.LINES), mode)
            for s in range(3):
                self.assertEqual({st[s] for st in sites_by_mode[mode]}, {0, 1, 2, 3}, (mode, s))
            for up_name in probe.UNITS[1:4]:
                self.assertIn((mode, up_name), research_defers)

        self.assertEqual(sites_by_mode['lines'], all_sites)
        self.assertEqual(merged_spear_veto_modes, {'general', 'crowd', 'lines'})
        self.assertEqual(cross_line_no_veto_modes, {'general', 'crowd', 'lines'})
        for flag, desc in (
            (has_site3_no_foundation, 'site state 3 (complete + foundation)'),
            (has_one_way_x, 'one-way diplomacy x'),
            (has_eight_seats_full, '8-seat full layout'),
            (has_slot0_swap, 'slot 0 promotion'),
            (has_slot14_swap, 'slot 14 promotion'),
            (has_dup_skip_neg, 'duplicate skipping negative higher slot'),
            (has_top_uncontrolled, 'uncontrolled head protection'),
            (has_top_neg_protected, 'negative-weighted head protection'),
            (has_top_zero_swapped, 'weighted==0 head swap'),
        ):
            self.assertTrue(flag, f'missing coverage: {desc}')

        # Mode-separating split scene yields three distinct picks across the three modes.
        split_picks = {}
        for mode, slug in (('lines', 'e'), ('general', 'ee'), ('crowd', 'eeee')):
            sc, _ = self.by_label[f'seat_{slug}_p8_split']
            _, x, legal, *_ = probe.game_facts(sc)
            a = self.actors[mode]
            obs = {f.split('>=')[0]: x[f.split('>=')[0]] for f in a.features[1:]}
            split_picks[mode] = a.choose(obs, legal.intersection(a.actions))
        self.assertEqual(len(set(split_picks.values())), 3, split_picks)

    def test_full_stdlib_vm_and_reference_parity(self) -> None:
        actions_seen: dict[str, set[str]] = defaultdict(set)
        changed_seen: dict[str, set[bool]] = defaultdict(set)
        all_actions = (*probe.UNITS, 'wait')

        for label, scene, rows in self.items:
            mode = _mode(scene)
            facts, x, legal, researched, trainable, ready, enemy = probe.game_facts(scene)
            actor = self.actors[mode]
            observed = {f.split('>=')[0]: x[f.split('>=')[0]] for f in actor.features[1:]}
            valid = legal.intersection(actor.actions)
            scores = actor.scores(observed)
            pick = actor.choose(observed, valid)

            state = probe.memory(rows)
            state[probe.tr.ENEMY] = enemy
            result = learned_vm.run(self.program, state, facts)

            self.assertEqual(result[12000], probe.MODES[mode], label)
            by_action = dict(zip(actor.actions, scores))
            for i, name in enumerate(all_actions):
                self.assertEqual(
                    result[12010 + i],
                    by_action.get(name, -(2**30)),
                    f'{label}: score {name}',
                )
            self.assertEqual(result[policy.PICK], all_actions.index(pick) + 1, label)

            veto = pick == 'knight' and (
                scene.donjon >= 3
                or scene.camels >= 3
                or scene.seen[1] + scene.seen[4] + scene.halberdiers >= 3
            )
            args = (rows, 'wait' if veto else pick, researched, trainable, ready)
            expected_slot = reference.choose_slot(*args)
            expected_order = reference.apply_order(*args)

            self.assertEqual(
                result[policy.SWAPPED],
                -1 if expected_slot is None else expected_slot,
                label,
            )
            for i, row in enumerate(expected_order):
                got = tuple(result[start + i] for start in (409, 426, 444))
                self.assertEqual(got, row, f'{label}: row {i}')

            actions_seen[mode].add(pick)
            changed_seen[mode].add(expected_slot is not None)

        for mode, actor in self.actors.items():
            self.assertEqual(actions_seen[mode], set(actor.actions), mode)
            self.assertEqual(changed_seen[mode], {False, True}, mode)


if __name__ == '__main__':
    unittest.main()
