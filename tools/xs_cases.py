"""Deterministic, systematic boundary cases for production-policy XS parity.

Yields ``(label, scene, rows)`` triples suitable for
``tools.learned_probe.evaluate(None, scene, rows)`` without calling
``probe.scenes``, reading release archives, using randomness, or requiring
NumPy.
"""
from __future__ import annotations

from itertools import product

from tools import learned_probe as probe

# Canonical layout per strategy mode (all keys live in probe.LAYOUTS).
MODE_LAYOUTS: tuple[tuple[str, str], ...] = (
    ('lines', 'e'),
    ('general', 'ee'),
    ('crowd', 'eeee'),
)

# Policy unit count thresholds and the exact +/-1 neighborhood around (1, 3, 6).
COUNT_CUTS: tuple[int, ...] = (1, 3, 6)
COUNT_SWEEP: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)

# Roster train/upgrade resource thresholds not covered by upgraded STOCK sweeps.
TRAIN_COST_CASES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ('skirm_food_m1', (24, 35, 0)),
    ('skirm_food_eq', (25, 35, 0)),
    ('skirm_food_p1', (26, 35, 0)),
    ('pike_food_m1', (34, 25, 0)),
    ('pike_food_eq', (35, 25, 0)),
    ('pike_food_p1', (36, 25, 0)),
    ('pike_xbow_wood_m1', (35, 24, 45)),
    ('pike_xbow_wood_eq', (35, 25, 45)),
    ('pike_xbow_wood_p1', (35, 26, 45)),
    ('skirm_wood_m1', (25, 34, 0)),
    ('skirm_wood_eq', (25, 35, 0)),
    ('skirm_wood_p1', (25, 36, 0)),
    ('xbow_gold_m1', (0, 25, 44)),
    ('xbow_gold_eq', (0, 25, 45)),
    ('xbow_gold_p1', (0, 25, 46)),
    ('knight_food_m1', (59, 0, 75)),
    ('knight_food_eq', (60, 0, 75)),
    ('knight_food_p1', (61, 0, 75)),
    ('knight_gold_m1', (60, 0, 74)),
    ('knight_gold_eq', (60, 0, 75)),
    ('knight_gold_p1', (60, 0, 76)),
)

UPGRADE_COST_CASES: tuple[tuple[str, tuple[bool, bool, bool], tuple[int, int, int]], ...] = (
    ('up_pike_food_m1', (False, True, True), (159, 0, 90)),
    ('up_pike_food_eq', (False, True, True), (160, 0, 90)),
    ('up_pike_food_p1', (False, True, True), (161, 0, 90)),
    ('up_pike_gold_m1', (False, True, True), (160, 0, 89)),
    ('up_pike_gold_p1', (False, True, True), (160, 0, 91)),
    ('up_xbow_food_m1', (True, False, True), (174, 0, 100)),
    ('up_xbow_food_eq', (True, False, True), (175, 0, 100)),
    ('up_xbow_food_p1', (True, False, True), (176, 0, 100)),
    ('up_xbow_gold_m1', (True, False, True), (175, 0, 99)),
    ('up_xbow_gold_p1', (True, False, True), (175, 0, 101)),
    ('up_eskirm_wood_m1', (True, True, False), (0, 229, 130)),
    ('up_eskirm_wood_eq', (True, True, False), (0, 230, 130)),
    ('up_eskirm_wood_p1', (True, True, False), (0, 231, 130)),
    ('up_eskirm_gold_m1', (True, True, False), (0, 230, 129)),
    ('up_eskirm_gold_p1', (True, True, False), (0, 230, 131)),
)

# Multi-tier enemy spearman-line combinations: (seen_spear, seen_pike, halberdiers).
SPEAR_MERGES: tuple[tuple[str, int, int, int], ...] = (
    ('s1_p1_h0', 1, 1, 0),
    ('s1_p0_h1', 1, 0, 1),
    ('s0_p1_h1', 0, 1, 1),
    ('s2_p1_h0', 2, 1, 0),
    ('s1_p2_h0', 1, 2, 0),
    ('s2_p0_h1', 2, 0, 1),
    ('s1_p0_h2', 1, 0, 2),
    ('s0_p2_h1', 0, 2, 1),
    ('s0_p1_h2', 0, 1, 2),
    ('s1_p1_h1', 1, 1, 1),
    ('s2_p2_h0', 2, 2, 0),
    ('s2_p0_h2', 2, 0, 2),
    ('s0_p2_h2', 0, 2, 2),
    ('s1_p1_h2', 1, 1, 2),
)

# Cross-line independence: (tag, spear, pike, halb, donjon, camels).
VETO_CROSS_LINES: tuple[tuple[str, int, int, int, int, int], ...] = (
    ('each2_spear', 2, 0, 0, 2, 2),
    ('each2_pike', 0, 2, 0, 2, 2),
    ('each2_halb', 0, 0, 2, 2, 2),
    ('each2_sp', 1, 1, 0, 2, 2),
    ('each2_sh', 1, 0, 1, 2, 2),
    ('each2_ph', 0, 1, 1, 2, 2),
    ('trip_spear3', 1, 1, 1, 2, 2),
    ('trip_donjon3', 1, 1, 0, 3, 2),
    ('trip_camels3', 1, 1, 0, 2, 3),
)

DEFAULT_STOCK: tuple[int, int, int] = (300, 350, 220)
LOW_STOCK: tuple[int, int, int] = (60, 35, 75)
ZERO_GOLD_STOCK: tuple[int, int, int] = (100, 60, 0)
UNCONTROLLED: int = 74


def _rows(
    tail: tuple[int, ...] = probe.LINES,
    *,
    overrides: dict[int, tuple[int, int, int]] | None = None,
) -> list[tuple[int, int, int]]:
    """Build a 16-row queue with distinct per-slot metadata."""
    base = [UNCONTROLLED] * (16 - len(tail)) + list(tail)
    out = [(unit, i - 4, i + 2) for i, unit in enumerate(base)]
    if overrides:
        for slot, record in overrides.items():
            out[slot] = record
    return out


def _vec7(index: int, value: int) -> tuple[int, ...]:
    vals = [0] * 7
    vals[index] = value
    return tuple(vals)


def _upgraded_for_own(index: int) -> tuple[bool, bool, bool]:
    """Return an upgrade mask consistent with owning unit ``index``."""
    if index >= 4:
        flags = [True, True, True]
        flags[index - 4] = False
        return tuple(flags)
    return (True, True, True)


def _resource_cases():
    stock_names = ('food', 'wood', 'gold')
    for mode, layout in MODE_LAYOUTS:
        for axis, name in enumerate(stock_names):
            seen_vals: list[int] = []
            for cut in probe.STOCK[name]:
                for delta in (-1, 0, 1):
                    val = cut + delta
                    if val not in seen_vals:
                        seen_vals.append(val)
            for val in seen_vals:
                stock = list(DEFAULT_STOCK)
                stock[axis] = val
                yield (
                    f'res_{mode}_{name}_{val}',
                    probe.Scene(others=layout, stock=tuple(stock)),
                    _rows(),
                )
        for tag, stock in TRAIN_COST_CASES:
            yield (
                f'cost_{mode}_{tag}',
                probe.Scene(others=layout, stock=stock),
                _rows(),
            )
        for tag, upgraded, stock in UPGRADE_COST_CASES:
            yield (
                f'cost_{mode}_{tag}',
                probe.Scene(others=layout, stock=stock, upgraded=upgraded),
                _rows(),
            )


def _unit_count_cases():
    for mode, layout in MODE_LAYOUTS:
        indices = range(7) if mode == 'lines' else range(4)
        for idx in indices:
            unit = probe.UNITS[idx]
            up = _upgraded_for_own(idx)
            for count in COUNT_SWEEP:
                yield (
                    f'cnt_{mode}_own_{unit}_{count}',
                    probe.Scene(others=layout, own=_vec7(idx, count), upgraded=up),
                    _rows(),
                )
        seen_indices = range(7) if mode == 'lines' else (0, 1, 2, 3, 4)
        for idx in seen_indices:
            unit = probe.UNITS[idx]
            for count in COUNT_SWEEP:
                yield (
                    f'cnt_{mode}_seen_{unit}_{count}',
                    probe.Scene(others=layout, seen=_vec7(idx, count)),
                    _rows(),
                )
        if mode != 'lines':
            # Confirm base-unit counts stay isolated from v3 upgraded features.
            for idx in (4, 5, 6):
                unit = probe.UNITS[idx]
                yield (
                    f'cnt_{mode}_base_own_{unit}_6',
                    probe.Scene(
                        others=layout,
                        own=_vec7(idx, 6),
                        upgraded=_upgraded_for_own(idx),
                    ),
                    _rows(),
                )
            for idx in (5, 6):
                unit = probe.UNITS[idx]
                yield (
                    f'cnt_{mode}_base_seen_{unit}_6',
                    probe.Scene(others=layout, seen=_vec7(idx, 6)),
                    _rows(),
                )


def _upgrade_cases():
    combos = tuple(product((False, True), repeat=3))
    stock_levels = (
        ('high', DEFAULT_STOCK),
        ('low', LOW_STOCK),
        ('nogold', ZERO_GOLD_STOCK),
    )
    for mode, layout in MODE_LAYOUTS:
        for tag, stock in stock_levels:
            for up in combos:
                bits = ''.join('1' if flag else '0' for flag in up)
                yield (
                    f'upg_{mode}_{tag}_{bits}',
                    probe.Scene(others=layout, stock=stock, upgraded=up),
                    _rows(),
                )
        # Research wins must defer to AB-Core rather than promoting the queue.
        yield (
            f'upg_{mode}_research_pike',
            probe.Scene(
                others=layout,
                stock=(210, 0, 90),
                upgraded=(False, True, True),
                sites=(2, 0, 0),
                seen=_vec7(0, 6),
            ),
            _rows((93, 4, 7, 38)),
        )
        yield (
            f'upg_{mode}_research_xbow',
            probe.Scene(
                others=layout,
                stock=(175, 0, 100),
                upgraded=(True, False, True),
                sites=(0, 2, 0),
                seen=_vec7(1, 6),
            ),
            _rows((4, 93, 7, 38)),
        )
        yield (
            f'upg_{mode}_research_eskirm',
            probe.Scene(
                others=layout,
                stock=(0, 230, 130) if mode == 'lines' else (300, 230, 130),
                upgraded=(True, False, False),
                sites=(0, 2, 0),
                seen=(0, 3, 6, 0, 0, 0, 0),
                disabled=(False, False, True, False, False, True, False),
            ),
            _rows((7, 93, 4, 38)),
        )
    # Consistent active-tier own counts across all 8 upgrade states in lines mode.
    for up in combos:
        bits = ''.join('1' if flag else '0' for flag in up)
        own = (
            2,
            3 if up[0] else 0,
            3 if up[1] else 0,
            3 if up[2] else 0,
            0 if up[0] else 3,
            0 if up[1] else 3,
            0 if up[2] else 3,
        )
        yield (
            f'upg_lines_ownmix_{bits}',
            probe.Scene(others='e', stock=LOW_STOCK, own=own, upgraded=up),
            _rows(),
        )


def _site_cases():
    # Exhaustive 4^3 site matrix for lines (has complete_* and foundation_* weights).
    for sites in product((0, 1, 2, 3), repeat=3):
        code = ''.join(map(str, sites))
        yield (
            f'site_lines_{code}',
            probe.Scene(others='e', sites=sites),
            _rows(),
        )
    # Targeted site states for general and crowd.
    non_lines_sites = (
        (0, 0, 0), (1, 1, 1), (3, 3, 3),
        (0, 2, 2), (1, 2, 2), (3, 2, 2),
        (2, 0, 2), (2, 1, 2), (2, 3, 2),
        (2, 2, 0), (2, 2, 1), (2, 2, 3),
        (0, 1, 2), (1, 2, 3), (3, 0, 1), (2, 3, 0),
    )
    for mode, layout in MODE_LAYOUTS[1:]:
        for sites in non_lines_sites:
            code = ''.join(map(str, sites))
            yield (
                f'site_{mode}_{code}',
                probe.Scene(others=layout, sites=sites),
                _rows(),
            )
    # Busy combinations only on completed sites (sites[s] >= 2).
    busy_all = tuple(product((False, True), repeat=3))
    busy_sub = (
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    )
    mixed_site_busy = (
        ('023_ftf', (0, 2, 3), (False, True, False)),
        ('132_fft', (1, 3, 2), (False, False, True)),
        ('201_tff', (2, 0, 1), (True, False, False)),
        ('312_tft', (3, 1, 2), (True, False, True)),
    )
    for mode, layout in MODE_LAYOUTS:
        for busy in busy_all:
            bits = ''.join('1' if flag else '0' for flag in busy)
            yield (
                f'busy_{mode}_222_{bits}',
                probe.Scene(others=layout, sites=(2, 2, 2), busy=busy),
                _rows(),
            )
        for busy in busy_sub:
            bits = ''.join('1' if flag else '0' for flag in busy)
            yield (
                f'busy_{mode}_333_{bits}',
                probe.Scene(others=layout, sites=(3, 3, 3), busy=busy),
                _rows(),
            )
        for tag, sites, busy in mixed_site_busy:
            yield (
                f'busy_{mode}_mix_{tag}',
                probe.Scene(others=layout, sites=sites, busy=busy),
                _rows(),
            )


def _veto_cases():
    knight_top = _rows((93, 4, 7, 38))
    for mode, layout in MODE_LAYOUTS:
        for count in (1, 2, 3, 4, 6):
            yield (
                f'veto_{mode}_halb_{count}',
                probe.Scene(others=layout, halberdiers=count),
                _rows(),
            )
            yield (
                f'veto_{mode}_donjon_{count}',
                probe.Scene(others=layout, donjon=count),
                _rows(),
            )
            yield (
                f'veto_{mode}_camels_{count}',
                probe.Scene(others=layout, camels=count),
                _rows(),
            )
        for tag, spear, pike, halb in SPEAR_MERGES:
            seen = (0, pike, 0, 0, spear, 0, 0)
            yield (
                f'veto_{mode}_merge_{tag}',
                probe.Scene(others=layout, seen=seen, halberdiers=halb),
                _rows(),
            )
        for tag, spear, pike, halb, donjon, camels in VETO_CROSS_LINES:
            seen = (0, pike, 0, 0, spear, 0, 0)
            yield (
                f'veto_{mode}_cross_{tag}',
                probe.Scene(
                    others=layout,
                    seen=seen,
                    halberdiers=halb,
                    donjon=donjon,
                    camels=camels,
                ),
                _rows(),
            )
        # Non-knight pick (pikeman) must not be blocked by anti-knight counters.
        non_knight_seen = _vec7(0, 6)
        yield (
            f'veto_{mode}_nonknight_halb3',
            probe.Scene(others=layout, stock=LOW_STOCK, seen=non_knight_seen, halberdiers=3),
            _rows(),
        )
        yield (
            f'veto_{mode}_nonknight_donjon3',
            probe.Scene(others=layout, stock=LOW_STOCK, seen=non_knight_seen, donjon=3),
            _rows(),
        )
        yield (
            f'veto_{mode}_nonknight_camels3',
            probe.Scene(others=layout, stock=LOW_STOCK, seen=non_knight_seen, camels=3),
            _rows(),
        )
        yield (
            f'veto_{mode}_nonknight_merge',
            probe.Scene(others=layout, stock=LOW_STOCK, seen=(6, 1, 0, 0, 2, 0, 0)),
            _rows(),
        )
        # Knight already at head of queue must stay untouched under veto.
        yield (
            f'veto_{mode}_topknight_merge',
            probe.Scene(others=layout, seen=(0, 2, 0, 0, 1, 0, 0)),
            knight_top,
        )
        yield (
            f'veto_{mode}_topknight_halb3',
            probe.Scene(others=layout, halberdiers=3),
            knight_top,
        )
        yield (
            f'veto_{mode}_topknight_camels3',
            probe.Scene(others=layout, camels=3),
            knight_top,
        )
        yield (
            f'veto_{mode}_topknight_donjon3',
            probe.Scene(others=layout, donjon=3),
            knight_top,
        )


def _unproducible_cases():
    all_off = (True,) * 7
    no_knight = (True, False, False, False, False, False, False)
    only_knight = (False, True, True, True, True, True, True)
    line_disabled = (
        ('spear_line', (False, True, True), (False, True, False, False, True, False, False)),
        ('archer_line', (True, False, True), (False, False, True, False, False, True, False)),
        ('skirm_line', (True, True, False), (False, False, False, True, False, False, True)),
    )
    upgrade_disabled = (
        ('no_up_pike', (False, True, True), (False, True, False, False, False, False, False)),
        ('no_up_xbow', (True, False, True), (False, False, True, False, False, False, False)),
        ('no_up_eskirm', (True, True, False), (False, False, False, True, False, False, False)),
    )
    only_one_base = (
        ('only_spear', (False, False, False), (True, True, True, True, False, True, True)),
        ('only_archer', (False, False, False), (True, True, True, True, True, False, True)),
        ('only_skirm', (False, False, False), (True, True, True, True, True, True, False)),
    )
    only_one_upgraded = (
        ('only_pike', (True, True, True), (True, False, True, True, True, True, True)),
        ('only_xbow', (True, True, True), (True, True, False, True, True, True, True)),
        ('only_eskirm', (True, True, True), (True, True, True, False, True, True, True)),
    )
    starve_stocks = (
        ('zero_all', (0, 0, 0)),
        ('below_all', (24, 24, 44)),
        ('zero_food', (0, 350, 220)),
        ('zero_wood', (300, 0, 220)),
        ('zero_gold', (300, 350, 0)),
    )
    for mode, layout in MODE_LAYOUTS:
        for tag, stock in starve_stocks:
            yield (
                f'noprod_{mode}_stock_{tag}',
                probe.Scene(others=layout, stock=stock),
                _rows(),
            )
        yield (
            f'noprod_{mode}_popcap_up',
            probe.Scene(others=layout, disabled=all_off, upgraded=(True, True, True)),
            _rows(),
        )
        yield (
            f'noprod_{mode}_popcap_base',
            probe.Scene(others=layout, disabled=all_off, upgraded=(False, False, False)),
            _rows(),
        )
        yield (
            f'noprod_{mode}_no_knight',
            probe.Scene(others=layout, disabled=no_knight),
            _rows(),
        )
        yield (
            f'noprod_{mode}_only_knight',
            probe.Scene(others=layout, disabled=only_knight, upgraded=(False, False, False)),
            _rows(),
        )
        for tag, up, dis in (*line_disabled, *upgrade_disabled, *only_one_base, *only_one_upgraded):
            yield (
                f'noprod_{mode}_{tag}',
                probe.Scene(others=layout, upgraded=up, disabled=dis),
                _rows(),
            )
        yield (
            f'noprod_{mode}_mixed_sites_busy',
            probe.Scene(others=layout, sites=(0, 1, 2), busy=(False, False, True)),
            _rows(),
        )


def _queue_cases():
    # Queue variants tested when knight (38) is chosen across all three modes.
    knight_queues: tuple[tuple[str, list[tuple[int, int, int]]], ...] = (
        ('top_uncontrolled', _rows((38, 93, 4, UNCONTROLLED))),
        ('top_neg_skirm', _rows(overrides={15: (7, 11, -1)})),
        ('top_zero_skirm', _rows(overrides={15: (7, 11, 0)})),
        ('top_pos1_skirm', _rows(overrides={15: (7, 11, 1)})),
        ('top_neg_deficit_zero_w', _rows(overrides={15: (7, -10, 0), 12: (38, -8, 0)})),
        ('top_already_knight', _rows((93, 4, 7, 38))),
        ('missing_knight', _rows((93, 4, 7))),
        ('cand_slot0_neg', _rows((93, 4, 7), overrides={0: (38, -4, -1)})),
        ('cand_slot0_zero', _rows((93, 4, 7), overrides={0: (38, -4, 0)})),
        ('cand_slot0_pos1', _rows((93, 4, 7), overrides={0: (38, -4, 1)})),
        ('cand_slot7_zero', _rows((93, 4, 7), overrides={7: (38, 3, 0)})),
        ('cand_slot14_neg', _rows((93, 4, 7), overrides={14: (38, 10, -1)})),
        ('cand_slot14_zero', _rows((93, 4, 7), overrides={14: (38, 10, 0)})),
        ('cand_slot14_pos1', _rows((93, 4, 7), overrides={14: (38, 10, 1)})),
        ('dup_0_14_both_ok', _rows((93, 4, 7), overrides={0: (38, -4, 25), 14: (38, 10, 0)})),
        ('dup_2_11_both_ok', _rows((93, 4, 7), overrides={2: (38, -2, 30), 11: (38, 7, 1)})),
        ('dup_14_neg_0_ok', _rows((93, 4, 7), overrides={0: (38, -4, 0), 14: (38, 10, -1)})),
        (
            'dup_three_mid_wins',
            _rows((93, 4, 7), overrides={1: (38, -3, 99), 8: (38, 4, 0), 13: (38, 9, -1)}),
        ),
        (
            'dup_all_neg',
            _rows((93, 4, 7), overrides={3: (38, -1, -5), 9: (38, 5, -2), 14: (38, 10, -1)}),
        ),
        (
            'dup_top_and_cand',
            _rows(
                (93, 4, 7),
                overrides={4: (38, 0, 5), 12: (38, 8, 2), 14: (7, 10, 9), 15: (7, 11, 17)},
            ),
        ),
        (
            'dup_top_is_cand',
            _rows((93, 4, 7, 38), overrides={0: (38, -4, 2), 14: (38, 10, 16)}),
        ),
        (
            'dup_four_slot5_wins',
            _rows(
                (93, 4, 7),
                overrides={0: (38, -4, 7), 5: (38, 1, 0), 10: (38, 6, -1), 14: (38, 10, -1)},
            ),
        ),
    )
    for mode, layout in MODE_LAYOUTS:
        for tag, rows in knight_queues:
            yield (f'queue_{mode}_{tag}', probe.Scene(others=layout), list(rows))
        # Top unit cannot be moved when its own building is unready or busy.
        yield (
            f'queue_{mode}_top_site_absent',
            probe.Scene(others=layout, sites=(2, 0, 2)),
            _rows(),
        )
        yield (
            f'queue_{mode}_top_site_foundation',
            probe.Scene(others=layout, sites=(2, 1, 2)),
            _rows(),
        )
        yield (
            f'queue_{mode}_top_site_busy',
            probe.Scene(others=layout, sites=(2, 2, 2), busy=(False, True, False)),
            _rows(),
        )
        # Top unit (knight) unaffordable while pikeman is chosen -> TOP_OK == 0.
        yield (
            f'queue_{mode}_top_unaffordable',
            probe.Scene(others=layout, stock=ZERO_GOLD_STOCK, seen=_vec7(0, 6)),
            _rows((93, 4, 7, 38)),
        )
        # Top unit disabled while pikeman is chosen -> TOP_OK == 0.
        yield (
            f'queue_{mode}_top_disabled',
            probe.Scene(
                others=layout,
                stock=LOW_STOCK,
                seen=_vec7(0, 6),
                disabled=(True, False, False, False, False, False, False),
            ),
            _rows((93, 4, 7, 38)),
        )
        # Top protection with negative weighted on each of the other controlled lines.
        yield (
            f'queue_{mode}_top_neg_pike',
            probe.Scene(others=layout),
            _rows((38, 4, 7, 93), overrides={15: (93, 11, -1)}),
        )
        yield (
            f'queue_{mode}_top_neg_archer',
            probe.Scene(others=layout),
            _rows((38, 93, 7, 4), overrides={15: (4, 11, -1)}),
        )
        yield (
            f'queue_{mode}_top_neg_knight_want_pike',
            probe.Scene(others=layout, stock=LOW_STOCK, seen=_vec7(0, 6)),
            _rows((93, 4, 7, 38), overrides={15: (38, 11, -1)}),
        )
    # Active promotion of every controlled line across all modes (upgraded and base).
    yield (
        'queue_promote_pikeman',
        probe.Scene(others='ee', stock=LOW_STOCK, seen=_vec7(0, 6)),
        _rows((93, 4, 7, 38)),
    )
    yield (
        'queue_promote_crossbowman_general',
        probe.Scene(
            others='ee',
            stock=(60, 60, 75),
            seen=_vec7(1, 6),
            disabled=(True, True, False, False, False, False, False),
        ),
        _rows((38, 93, 4, 7)),
    )
    yield (
        'queue_promote_crossbowman_lines',
        probe.Scene(others='e', stock=(60, 60, 75), sites=(0, 2, 0), seen=_vec7(1, 6)),
        _rows((38, 93, 4, 7)),
    )
    yield (
        'queue_promote_crossbowman_crowd',
        probe.Scene(
            others='eeee',
            stock=(60, 60, 75),
            sites=(2, 2, 0),
            seen=_vec7(1, 3),
            disabled=(False, False, False, True, False, False, False),
        ),
        _rows((38, 4, 7, 93)),
    )
    yield (
        'queue_promote_elite_skirm_crowd',
        probe.Scene(others='eeee', stock=LOW_STOCK, seen=_vec7(2, 6)),
        _rows((38, 93, 7, 4)),
    )
    yield (
        'queue_promote_elite_skirm_general',
        probe.Scene(others='ee', stock=(100, 60, 75), sites=(0, 2, 0), seen=_vec7(2, 6)),
        _rows((38, 93, 7, 4)),
    )
    yield (
        'queue_promote_spearman_base',
        probe.Scene(others='e', stock=(60, 35, 0), upgraded=(False, False, False), seen=_vec7(0, 6)),
        _rows((38, 4, 93, 7)),
    )
    yield (
        'queue_promote_archer_base',
        probe.Scene(others='e', stock=(35, 35, 75), upgraded=(False, False, False), sites=(0, 2, 0), seen=_vec7(1, 6)),
        _rows((38, 93, 4, 7)),
    )
    yield (
        'queue_promote_skirm_base_dup',
        probe.Scene(others='e', stock=(60, 35, 0), upgraded=(False, False, False), seen=_vec7(2, 6)),
        _rows((38, 4, 93), overrides={2: (7, -2, 8), 11: (7, 7, 0), 14: (7, 10, -1), 15: (93, 11, 5)}),
    )


def _diplomacy_and_seat_cases():
    # At LOW_STOCK + seen_crossbowman=6:
    # lines -> knight (38), general -> pikeman (93), crowd -> elite_skirmisher (7).
    # With top=4 (archer-line, trainable here), each mode swaps a different slot.
    split_rows = _rows((38, 93, 7, 4))
    split_seen = _vec7(2, 6)
    for layout in probe.LAYOUTS:
        slug = layout.replace('-', '_')
        for seat in range(1, 9):
            yield (
                f'seat_{slug}_p{seat}_split',
                probe.Scene(others=layout, seat=seat, stock=LOW_STOCK, seen=split_seen),
                list(split_rows),
            )
        for seat in (1, 4, 8):
            yield (
                f'seat_{slug}_p{seat}_camels2',
                probe.Scene(others=layout, seat=seat, camels=2),
                _rows(),
            )
            yield (
                f'seat_{slug}_p{seat}_camels3',
                probe.Scene(others=layout, seat=seat, camels=3),
                _rows(),
            )
        for seat in (1, 8):
            yield (
                f'seat_{slug}_p{seat}_nogold',
                probe.Scene(others=layout, seat=seat, stock=ZERO_GOLD_STOCK),
                _rows((38, 93, 7, 4)),
            )


def cases():
    """Yield unique, deterministic ``(label, scene, rows)`` boundary cases."""
    seen_inputs: set[tuple[probe.Scene, tuple[tuple[int, int, int], ...]]] = set()
    seen_labels: set[str] = set()
    generators = (
        _resource_cases,
        _unit_count_cases,
        _upgrade_cases,
        _site_cases,
        _veto_cases,
        _unproducible_cases,
        _queue_cases,
        _diplomacy_and_seat_cases,
    )
    for gen in generators:
        for label, scene, rows in gen():
            key = (scene, tuple(rows))
            if key in seen_inputs:
                continue
            if label in seen_labels:
                raise ValueError(f'duplicate case label: {label}')
            seen_inputs.add(key)
            seen_labels.add(label)
            yield label, scene, list(rows)
