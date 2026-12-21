"""Synthetic unit tests for tools.net_window without private saves or profiles."""
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

from tests.test_net_capture_wide import (
    WIDE_MODEL,
    WIDE_MODEL_ALT,
    make_goal_image,
    write_wide_workspace,
)
from tests.test_net_link import execute, parse
from tests.test_save_snapshot import synthetic
from tools import (
    learned_priority as q,
    net_capture,
    net_decode,
    net_link,
    net_per as p,
    net_range as r,
    net_window,
)

WIDE_LABEL = net_capture.WIDE_LABEL
DEFAULT_RANGE = {
    'top_arch': 5,
    'both': 4,
    'funds': 3,
    'contact': 4,
    'options': 2,
    'redirected': 1,
}


def make_window_image(
    model=WIDE_MODEL,
    *,
    live=True,
    slot=2,
    health=1,
    calls=None,
    range_counts=None,
    length=12083,
):
    """Build a synthetic DE 188329 goal array up to goal 12082."""
    g = make_goal_image(model, live=live, slot=slot, health=health)
    if calls is not None and health == 1:
        g[p.VISITS] = max(g[p.VISITS], calls + 4)
        g[p.IN_AGE] = max(g[p.IN_AGE], calls + 2)
        g[p.HAS_TARGET] = max(g[p.HAS_TARGET], calls)
        g[p.CALLS] = calls
        g[p.ELIGIBLE] = min(calls, max(1, calls)) if live else 0
        g[p.MULTIPLE] = min(g[p.ELIGIBLE], 2) if live else 0
        g[p.CHANGES] = min(g[p.MULTIPLE], 2) if live else 0
        g[p.ISSUED] = min(g[p.CHANGES], 1) if live else 0
        g[p.ISSUED_ALL] = g[p.ISSUED]
    if length > len(g):
        g.extend([-1] * (length - len(g)))
    if length >= 12083 and health == 1:
        counts = (
            range_counts
            if range_counts is not None
            else (DEFAULT_RANGE if live else {k: 0 for k in net_window.RANGE_GOALS})
        )
        for key, goal in net_window.RANGE_GOALS.items():
            g[goal] = counts[key]
    return g


def build_save_bytes(*rows, name=WIDE_LABEL, slot=2, seats=4, with_units=False, time_ms=443852):
    """Build compressed synthetic .aoe2spgame bytes."""
    buf = synthetic(
        seats=seats,
        time_ms=time_ms,
        names={slot: name.encode('utf-8')},
        with_units=with_units,
    )
    packed = b''.join(struct.pack(f'<{len(row)}i', *row) for row in rows)
    data = zlib.decompress(buf, -15) + packed
    return zlib.compress(data, wbits=-15)


def write_window_save(folder, *rows, filename='synthetic.aoe2spgame', **kwargs):
    path = Path(folder) / filename
    path.write_bytes(build_save_bytes(*rows, **kwargs))
    return path


class BlocksRowParameterTests(unittest.TestCase):
    def test_blocks_default_and_custom_row(self):
        row = make_window_image(calls=6, range_counts=DEFAULT_RANGE)
        data = zlib.decompress(build_save_bytes(row), -15)

        default_blocks = list(net_capture._blocks(data, 443852))
        self.assertEqual(len(default_blocks), 1)
        self.assertIsInstance(default_blocks[0], tuple)
        self.assertEqual(len(default_blocks[0]), 71)

        wide_blocks = list(net_capture._blocks(data, 443852, row=net_window.ROW))
        self.assertEqual(len(wide_blocks), 1)
        self.assertIsInstance(wide_blocks[0], tuple)
        self.assertEqual(len(wide_blocks[0]), 83)
        self.assertEqual(wide_blocks[0][:71], default_blocks[0])
        self.assertEqual(
            wide_blocks[0][77:83],
            (
                DEFAULT_RANGE['top_arch'],
                DEFAULT_RANGE['both'],
                DEFAULT_RANGE['funds'],
                DEFAULT_RANGE['contact'],
                DEFAULT_RANGE['options'],
                DEFAULT_RANGE['redirected'],
            ),
        )

    def test_blocks_row_is_keyword_only(self):
        data = zlib.decompress(build_save_bytes(make_window_image(calls=6)), -15)
        with self.assertRaises(TypeError):
            list(net_capture._blocks(data, 443852, net_window.ROW))

    def test_blocks_skips_truncated_row_when_longer_struct_requested(self):
        short_row = make_window_image(calls=6, length=12071)
        data = zlib.decompress(build_save_bytes(short_row), -15)
        self.assertEqual(len(list(net_capture._blocks(data, 443852))), 1)
        self.assertEqual(list(net_capture._blocks(data, 443852, row=net_window.ROW)), [])


class ReadWindowTests(unittest.TestCase):
    def test_live_and_multi_slot_and_land(self):
        other = make_window_image(
            slot=4,
            calls=9,
            range_counts={
                'top_arch': 9, 'both': 9, 'funds': 9,
                'contact': 9, 'options': 9, 'redirected': 9,
            },
        )
        target = make_window_image(slot=2, calls=6, range_counts=DEFAULT_RANGE)
        with TemporaryDirectory() as tmp:
            path = write_window_save(tmp, other, target, slot=2, seats=4)
            base_cp = net_capture.capture(path, slot=2, model=WIDE_MODEL, wide=True)
            res = net_window.read_window(path, slot=2, model=WIDE_MODEL)
            self.assertEqual(res['network']['range'], DEFAULT_RANGE)
            stripped = dict(res, network={k: v for k, v in res['network'].items() if k != 'range'})
            self.assertEqual(stripped, base_cp)

            land_path = write_window_save(
                tmp,
                make_window_image(slot=2, calls=6, range_counts=DEFAULT_RANGE),
                filename='land.aoe2spgame',
                slot=2,
                seats=2,
                with_units=True,
            )
            land_res = net_window.read_window(land_path, slot=2, model=WIDE_MODEL, land=True)
            self.assertEqual(land_res['network']['range'], DEFAULT_RANGE)
            self.assertEqual(land_res['players'][1]['map_base_ids'], [0, 0, 0, 0])

    def test_probe_only_zeros_and_nonzero_rejected(self):
        with TemporaryDirectory() as tmp:
            zeros = {k: 0 for k in net_window.RANGE_GOALS}
            path = write_window_save(tmp, make_window_image(live=False, range_counts=zeros))
            res = net_window.read_window(path, slot=2, model=WIDE_MODEL)
            self.assertEqual(res['network']['status'], 'probe_only')
            self.assertEqual(res['network']['range'], zeros)

            for key in net_window.RANGE_GOALS:
                for bad_val in (1, -1):
                    bad = dict(zeros, **{key: bad_val})
                    bad_path = write_window_save(
                        tmp,
                        make_window_image(live=False, range_counts=bad),
                        filename=f'probe_{key}_{bad_val}.aoe2spgame',
                    )
                    with self.subTest(key=key, val=bad_val), self.assertRaises(ValueError):
                        net_window.read_window(bad_path, slot=2, model=WIDE_MODEL)

    def test_probe_failed_preserves_original_cp(self):
        with TemporaryDirectory() as tmp:
            for length in (12083, 12071):
                with self.subTest(length=length):
                    path = write_window_save(
                        tmp,
                        make_window_image(live=False, health=-1, length=length),
                        filename=f'failed_{length}.aoe2spgame',
                    )
                    expected = net_capture.capture(path, slot=2, model=WIDE_MODEL, wide=True)
                    actual = net_window.read_window(path, slot=2, model=WIDE_MODEL)
                    self.assertEqual(actual, expected)
                    self.assertEqual(actual['network']['status'], 'probe_failed')
                    self.assertNotIn('range', actual['network'])

    def test_valid_independent_contact_and_boundary_shapes(self):
        cases = [
            (10, dict(top_arch=2, both=2, funds=2, contact=9, options=1, redirected=0)),
            (10, dict(top_arch=8, both=6, funds=5, contact=2, options=2, redirected=1)),
            (5, dict(top_arch=5, both=5, funds=5, contact=5, options=5, redirected=5)),
            (5, dict(top_arch=0, both=0, funds=0, contact=0, options=0, redirected=0)),
            (5, dict(top_arch=0, both=0, funds=0, contact=5, options=0, redirected=0)),
            (5, dict(top_arch=5, both=4, funds=3, contact=3, options=3, redirected=0)),
        ]
        with TemporaryDirectory() as tmp:
            for idx, (calls, counts) in enumerate(cases):
                path = write_window_save(
                    tmp,
                    make_window_image(calls=calls, range_counts=counts),
                    filename=f'ok_{idx}.aoe2spgame',
                )
                with self.subTest(idx=idx, counts=counts):
                    res = net_window.read_window(path, slot=2, model=WIDE_MODEL)
                    self.assertEqual(res['network']['range'], counts)

    def test_inconsistent_range_counters_rejected(self):
        bad_cases = [
            ('top_arch_gt_calls', 6, dict(top_arch=7, both=4, funds=3, contact=4, options=2, redirected=1)),
            ('both_gt_top_arch', 6, dict(top_arch=4, both=5, funds=3, contact=4, options=2, redirected=1)),
            ('funds_gt_both', 6, dict(top_arch=5, both=3, funds=4, contact=4, options=2, redirected=1)),
            ('options_gt_funds', 6, dict(top_arch=5, both=4, funds=2, contact=4, options=3, redirected=1)),
            ('redirected_gt_options', 6, dict(top_arch=5, both=4, funds=3, contact=4, options=2, redirected=3)),
            ('redirected_neg', 6, dict(top_arch=5, both=4, funds=3, contact=4, options=2, redirected=-1)),
            ('contact_gt_calls', 6, dict(top_arch=5, both=4, funds=3, contact=7, options=2, redirected=1)),
            ('contact_lt_options', 6, dict(top_arch=5, both=4, funds=3, contact=1, options=2, redirected=1)),
            ('contact_neg', 6, dict(top_arch=5, both=4, funds=3, contact=-1, options=0, redirected=0)),
            ('options_neg', 6, dict(top_arch=5, both=4, funds=3, contact=4, options=-1, redirected=-1)),
            ('all_untouched', 6, {k: -1 for k in net_window.RANGE_GOALS}),
        ]
        with TemporaryDirectory() as tmp:
            for label, calls, counts in bad_cases:
                path = write_window_save(
                    tmp,
                    make_window_image(calls=calls, range_counts=counts),
                    filename=f'bad_{label}.aoe2spgame',
                )
                with self.subTest(case=label), self.assertRaises(ValueError):
                    net_window.read_window(path, slot=2, model=WIDE_MODEL)

    def test_truncated_save_and_invalid_inputs_rejected(self):
        with TemporaryDirectory() as tmp:
            truncated = write_window_save(
                tmp, make_window_image(calls=6, length=12071), filename='short.aoe2spgame'
            )
            with self.assertRaises(ValueError):
                net_window.read_window(truncated, slot=2, model=WIDE_MODEL)

            legacy = write_window_save(
                tmp,
                make_window_image(calls=6),
                filename='legacy.aoe2spgame',
                name=f'{net_link.NAME} {net_link.VERSION}',
            )
            with self.assertRaises(ValueError):
                net_window.read_window(legacy, slot=2, model=WIDE_MODEL)

            valid = write_window_save(tmp, make_window_image(calls=6), filename='valid.aoe2spgame')
            with self.assertRaises(ValueError):
                net_window.read_window(valid, slot=1, model=WIDE_MODEL)
            with self.assertRaises(ValueError):
                net_window.read_window(valid, slot=2, model=WIDE_MODEL_ALT)

            wrong_ext = Path(tmp) / 'wrong.bin'
            wrong_ext.write_bytes(valid.read_bytes())
            with self.assertRaises(ValueError):
                net_window.read_window(wrong_ext, slot=2, model=WIDE_MODEL)

            with self.assertRaises(OSError):
                net_window.read_window(Path(tmp) / 'missing.aoe2spgame', slot=2, model=WIDE_MODEL)

    def test_matches_emitted_net_range_rules(self):
        """Run net_range PER rules on synthetic calls, serialize goals, and read via read_window."""
        boot = parse(p.bootstrap(WIDE_MODEL, init=r.init()))
        decide = parse(p.decide(option=r.option()))
        enter = parse(r.before_duc())
        match = parse(p.observe_order(match=r.match()))

        g = defaultdict(lambda: -1)
        with patch('tests.test_net_link.MODEL', WIDE_MODEL):
            execute(boot, g, seconds=10, seat=2)
        self.assertEqual(g[p.HEALTH], 1)
        self.assertEqual([g[goal] for goal in net_window.RANGE_GOALS.values()], [0] * 6)

        x_contact = [0, 0, 7, 1, 0, 0, 4, 3, 0, 0, 0, 0]
        x_no_contact = [0, 0, 7, 1, 0, 0, 4, 1, 0, 0, 0, 0]
        skirm_wins = [20000, -1000, -14000, 10000]
        archer_wins = [20000, -1000, 14000, 10000]

        steps = [
            # 1) top_arch + both + funds + contact + options + redirected
            dict(now=100, x=x_contact, scores=skirm_wins, avail={4, 7}, food=75, wood=35,
                 row=15, unit=4, duc=True),
            # 2) past cooldown (145): top_arch + both + funds + contact + options, tie/archer wins -> no redirect
            dict(now=150, x=x_contact, scores=archer_wins, avail={4, 7}, food=75, wood=35,
                 row=15, unit=4, duc=False),
            # 3) top_arch + both + funds, no contact
            dict(now=200, x=x_no_contact, scores=skirm_wins, avail={4, 7}, food=75, wood=35,
                 row=15, unit=4, duc=False),
            # 4) top_arch + both + contact, insufficient food
            dict(now=250, x=x_contact, scores=skirm_wins, avail={4, 7}, food=50, wood=35,
                 row=15, unit=4, duc=False),
            # 5) top_arch only (skirm not ready), no contact
            dict(now=300, x=x_no_contact, scores=skirm_wins, avail={4}, food=75, wood=35,
                 row=15, unit=4, duc=False),
            # 6) non-top archer (row 14) with contact; use real WIDE_MODEL scores so decide writes valid LAST packet
            dict(now=443, x=x_contact, scores=net_decode.score(WIDE_MODEL, x_contact),
                 avail={4, 7}, food=75, wood=35, row=14, unit=4, duc=False),
        ]

        g[p.SELF] = 2
        g[p.TARGET] = 1
        g[p.ACK] = 2
        for step in steps:
            g[p.NOW] = step['now']
            g[p.VISITS] += 1
            g[p.IN_AGE] += 1
            g[p.HAS_TARGET] += 1
            g[p.CALLS] += 1
            g[p.FIRST] = g[p.WIN] = -1
            g[p.WANT] = g[p.OLD] = g[p.CHANGED] = g[p.CHECKED] = g[p.COUNT] = 0
            g[p.BEST] = -500000000
            g[p.ARMED] = 0
            g[r.ACTION] = 0
            for ready_goal in p.READY:
                g[ready_goal] = 0
            for idx in range(q.TOP + 1):
                g[q.TYPE + idx] = -1
                g[q.WEIGHTED + idx] = -1
            g[q.TYPE + step['row']] = step['unit']
            g[q.WEIGHTED + step['row']] = 1
            g.update(zip(p.INPUTS, step['x']))
            g.update(zip(p.SCORES, step['scores']))
            self.assertEqual(
                execute(decide, g, available=step['avail'], food=step['food'], wood=step['wood']),
                '6777',
            )
            if step['duc']:
                g[r.ROW], g[r.ARG], g[r.UNIT] = 15, 4, 4
                self.assertEqual(execute(enter, g), '_fcn_DUC_train')
                g[15861] = 1
                self.assertEqual(execute(match, g), '6782')

        arr = [g[i] for i in range(12083)]
        arr[8:14] = [1, 790, 565, 443485, 0, 443485]

        with TemporaryDirectory() as tmp:
            path = write_window_save(tmp, arr, slot=2, seats=4)
            res = net_window.read_window(path, slot=2, model=WIDE_MODEL)

        self.assertEqual(res['network']['calls'], 6)
        self.assertEqual(
            res['network']['range'],
            dict(top_arch=5, both=4, funds=3, contact=4, options=2, redirected=1),
        )


class FileMutationGuardTests(unittest.TestCase):
    def test_rejects_in_place_change_between_reads_even_if_prefix_identical(self):
        counts_a = dict(top_arch=5, both=4, funds=3, contact=4, options=2, redirected=1)
        counts_b = dict(top_arch=5, both=4, funds=3, contact=4, options=2, redirected=2)
        bytes_a = build_save_bytes(make_window_image(calls=6, range_counts=counts_a))
        bytes_b = build_save_bytes(make_window_image(calls=6, range_counts=counts_b))

        real_capture = net_capture.capture
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'race.aoe2spgame'
            path.write_bytes(bytes_a)

            def mutate_after(p_arg, **kwargs):
                cp = real_capture(p_arg, **kwargs)
                Path(p_arg).write_bytes(bytes_b)
                return cp

            with patch.object(net_capture, 'capture', side_effect=mutate_after):
                with self.assertRaises(ValueError):
                    net_window.read_window(path, slot=2, model=WIDE_MODEL)

    def test_rejects_atomic_replace_between_reads(self):
        counts_a = dict(top_arch=5, both=4, funds=3, contact=4, options=2, redirected=1)
        counts_b = dict(top_arch=4, both=4, funds=3, contact=4, options=2, redirected=1)
        bytes_a = build_save_bytes(make_window_image(calls=6, range_counts=counts_a))
        bytes_b = build_save_bytes(make_window_image(calls=6, range_counts=counts_b))

        real_capture = net_capture.capture
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'atomic.aoe2spgame'
            replacement = Path(tmp) / 'next.aoe2spgame'
            path.write_bytes(bytes_a)
            replacement.write_bytes(bytes_b)

            def replace_after(p_arg, **kwargs):
                cp = real_capture(p_arg, **kwargs)
                os.replace(replacement, p_arg)
                return cp

            with patch.object(net_capture, 'capture', side_effect=replace_after):
                with self.assertRaises(ValueError):
                    net_window.read_window(path, slot=2, model=WIDE_MODEL)

    def test_rejects_change_before_capture_and_deletion_after_capture(self):
        counts_a = dict(top_arch=5, both=4, funds=3, contact=4, options=2, redirected=1)
        counts_b = dict(top_arch=3, both=3, funds=3, contact=3, options=1, redirected=0)
        bytes_a = build_save_bytes(make_window_image(calls=6, range_counts=counts_a))
        bytes_b = build_save_bytes(make_window_image(calls=6, range_counts=counts_b))

        real_capture = net_capture.capture
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'before.aoe2spgame'
            path.write_bytes(bytes_a)

            def mutate_before(p_arg, **kwargs):
                Path(p_arg).write_bytes(bytes_b)
                return real_capture(p_arg, **kwargs)

            with patch.object(net_capture, 'capture', side_effect=mutate_before):
                with self.assertRaises(ValueError):
                    net_window.read_window(path, slot=2, model=WIDE_MODEL)

            path.write_bytes(bytes_a)

            def delete_after(p_arg, **kwargs):
                cp = real_capture(p_arg, **kwargs)
                Path(p_arg).unlink()
                return cp

            with patch.object(net_capture, 'capture', side_effect=delete_after):
                with self.assertRaises(OSError):
                    net_window.read_window(path, slot=2, model=WIDE_MODEL)

    def test_rejects_capture_payload_mismatch_with_reloaded_block(self):
        real_capture = net_capture.capture
        with TemporaryDirectory() as tmp:
            path = write_window_save(tmp, make_window_image(calls=6))

            def tamper_cp(p_arg, **kwargs):
                cp = real_capture(p_arg, **kwargs)
                cp['network']['calls'] = 99
                return cp

            with patch.object(net_capture, 'capture', side_effect=tamper_cp):
                with self.assertRaises(ValueError):
                    net_window.read_window(path, slot=2, model=WIDE_MODEL)


class CliTests(unittest.TestCase):
    def test_cli_reads_window_and_reports_errors(self):
        with TemporaryDirectory() as tmp:
            model_path, _ = write_wide_workspace(tmp, WIDE_MODEL, promote=True)
            save_path = write_window_save(tmp, make_window_image(calls=6, range_counts=DEFAULT_RANGE))
            bad_path = write_window_save(
                tmp,
                make_window_image(
                    calls=6,
                    range_counts=dict(DEFAULT_RANGE, redirected=9),
                ),
                filename='bad.aoe2spgame',
            )
            with patch.object(net_link, 'ROOT', Path(tmp)):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    net_window.main([str(save_path), '--slot', '2', '--model', str(model_path)])
                payload = json.loads(out.getvalue())
                self.assertEqual(payload['network']['range'], DEFAULT_RANGE)

                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    net_window.main([str(bad_path), '--slot', '2'])
                self.assertEqual(ctx.exception.code, 2)
                self.assertTrue(err.getvalue())


if __name__ == '__main__':
    unittest.main()
