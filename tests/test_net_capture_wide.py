"""Synthetic unit tests for wide AB-NetC 0.6.6 checkpoint capture and validation.

Uses only in-memory mocks and TemporaryDirectory fixtures. Never reads or writes
real local profiles, saves, or training artifacts.
"""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

from tests.test_save_snapshot import synthetic
from tools import net_capture, net_decode, net_emit, net_link, net_per as p


def make_model(d=12, h=32, *, bias_shift=0):
    """Build a deterministic valid integer MLP of shape (d, h)."""
    w1 = [[((i + j) % 7) - 3 for j in range(d)] for i in range(h)]
    b1 = [((i * 5) % 19) - 9 + bias_shift for i in range(h)]
    w2 = [[((k * 3 + i) % 9) - 4 for i in range(h)] for k in range(4)]
    b2 = [10 * k - 15 + bias_shift for k in range(4)]
    return dict(w1=w1, b1=b1, w2=w2, b2=b2)


WIDE_MODEL = make_model(12, 32)
WIDE_MODEL_ALT = make_model(12, 32, bias_shift=2)
NARROW_MODEL = make_model(12, 24)


def make_goal_image(model, *, legacy=False, live=False, slot=2, kind=None, health=1):
    """Build a synthetic 12071-goal block matching DE #188329 AB-Net ABI."""
    g = [-1] * 12071
    g[8:14] = [1, 790, 565, 443485, 0, 443485]
    g[p.NOW] = 443
    if not legacy:
        g[p.HEALTH], g[p.SELF], g[p.STAMP] = health, slot, p.INITIALIZED
        g[p.CALLS], g[p.MISSED] = int(live), 0
        g[p.VISITS], g[p.IN_AGE], g[p.HAS_TARGET] = 9, 5, 3
        g[p.ELIGIBLE] = g[p.MULTIPLE] = g[p.CHANGES] = int(live)
        g[p.ISSUED] = g[p.ISSUED_ALL] = int(live)
        x = list(p.PROBES[0 if live else -1])
        packet_kind = kind if kind is not None else (3 if live else 1)
        g[p.LAST:] = [
            packet_kind, slot, 7, 1 if live else 0, 2,
            *x, *net_decode.score(model, x),
        ]
    return g


def write_save(folder, *rows, name, slot=2, seats=4, with_units=False):
    """Write a synthetic .aoe2spgame save inside a temporary directory."""
    buf = synthetic(seats=seats, time_ms=443852, names={slot: name.encode('utf-8')},
                    with_units=with_units)
    data = zlib.decompress(buf, -15) + b''.join(struct.pack('<12071i', *row) for row in rows)
    path = Path(folder) / 'synthetic.aoe2spgame'
    path.write_bytes(zlib.compress(data, wbits=-15))
    return path


def write_wide_workspace(root, model_obj, *, promote=True, sha_override=None,
                         raw_model_bytes=None, receipt_override=None):
    """Populate a fake repository root with synthetic receipt and wide model."""
    root = Path(root)
    model_path = root / 'data/training/ab-net-066-v1/model.json'
    train_path = root / 'experiments/teachers/ab-net-066-train.json'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    train_path.parent.mkdir(parents=True, exist_ok=True)

    raw = (raw_model_bytes if raw_model_bytes is not None
           else (json.dumps(model_obj, sort_keys=True) + '\n').encode('utf-8'))
    model_path.write_bytes(raw)

    if receipt_override is not None:
        if isinstance(receipt_override, bytes):
            train_path.write_bytes(receipt_override)
        else:
            train_path.write_text(json.dumps(receipt_override), encoding='utf-8')
    else:
        digest = sha_override if sha_override is not None else sha256(raw).hexdigest()
        receipt = dict(promote=promote, files={'model.json': digest})
        train_path.write_text(json.dumps(receipt), encoding='utf-8')
    return model_path, train_path


class CaptureWideLabelsAndCorruptionTests(unittest.TestCase):
    def test_synthetic_fixture_shapes(self):
        self.assertEqual(net_emit.validate(WIDE_MODEL), (12, 32))
        self.assertEqual(net_emit.validate(NARROW_MODEL), (12, 24))
        self.assertNotEqual(
            net_decode.score(WIDE_MODEL, p.PROBES[0]),
            net_decode.score(WIDE_MODEL_ALT, p.PROBES[0]),
        )

    def test_wide_and_legacy_labels_accepted_and_isolated(self):
        legacy_label = 'AB-Net 0.6.4'
        current_label = f'{net_link.NAME} {net_link.VERSION}'
        wide_label = 'AB-NetC 0.6.6'

        with TemporaryDirectory() as tmp:
            # 0.6.4 initial mode preserved
            save_064 = write_save(tmp, make_goal_image(NARROW_MODEL, legacy=True), name=legacy_label)
            res_064 = net_capture.capture(save_064, slot=2, model=None, initial=True)
            self.assertEqual(res_064['network']['status'], 'uninitialized')
            with self.assertRaises(ValueError):
                net_capture.capture(save_064, slot=2, model=WIDE_MODEL, wide=True)
            with self.assertRaises(ValueError):
                net_capture.capture(save_064, slot=2, model=NARROW_MODEL)

            # 0.6.4b default mode preserved
            save_064b = write_save(tmp, make_goal_image(NARROW_MODEL, live=True), name=current_label)
            res_064b = net_capture.capture(save_064b, slot=2, model=NARROW_MODEL)
            self.assertEqual((res_064b['network']['status'], res_064b['network']['calls']), ('live', 1))
            with self.assertRaises(ValueError):
                net_capture.capture(save_064b, slot=2, model=WIDE_MODEL, wide=True)
            with self.assertRaises(ValueError):
                net_capture.capture(save_064b, slot=2, model=None, initial=True)

            # 0.6.6 wide mode: probe_only, live (with another slot present), probe_failed
            save_probe = write_save(tmp, make_goal_image(WIDE_MODEL, live=False), name=wide_label)
            res_probe = net_capture.capture(save_probe, slot=2, model=WIDE_MODEL, wide=True)
            self.assertEqual(res_probe['network']['status'], 'probe_only')
            self.assertEqual(res_probe['network']['calls'], 0)
            self.assertEqual(res_probe['network']['last']['kind'], 1)
            self.assertEqual(
                res_probe['network']['last']['scores'],
                net_decode.score(WIDE_MODEL, p.PROBES[-1]),
            )

            save_live = write_save(
                tmp,
                make_goal_image(WIDE_MODEL, live=False, slot=4),
                make_goal_image(WIDE_MODEL, live=True, slot=2, kind=2),
                name=wide_label,
            )
            res_live = net_capture.capture(save_live, slot=2, model=WIDE_MODEL, wide=True)
            self.assertEqual(res_live['network']['status'], 'live')
            self.assertEqual(res_live['network']['calls'], 1)
            self.assertEqual(res_live['network']['issued'], 1)
            self.assertEqual(res_live['network']['last']['kind'], 2)
            self.assertEqual(res_live['network']['last']['x'], list(p.PROBES[0]))
            self.assertEqual(
                res_live['network']['last']['scores'],
                net_decode.score(WIDE_MODEL, p.PROBES[0]),
            )

            save_failed = write_save(
                tmp, make_goal_image(WIDE_MODEL, health=-1), name=wide_label
            )
            res_failed = net_capture.capture(save_failed, slot=2, model=WIDE_MODEL, wide=True)
            self.assertEqual(res_failed['network']['status'], 'probe_failed')

            # Old modes must reject 0.6.6 label
            with self.assertRaises(ValueError):
                net_capture.capture(save_live, slot=2, model=WIDE_MODEL)
            with self.assertRaises(ValueError):
                net_capture.capture(save_live, slot=2, model=None, initial=True)

            # Wrong label or wrong slot rejected under wide=True
            save_other = write_save(tmp, make_goal_image(WIDE_MODEL, live=True), name='AB-NetC 0.6.5')
            with self.assertRaises(ValueError):
                net_capture.capture(save_other, slot=2, model=WIDE_MODEL, wide=True)
            with self.assertRaises(ValueError):
                net_capture.capture(save_live, slot=1, model=WIDE_MODEL, wide=True)

    def test_wide_corrupted_records_and_saves_rejected(self):
        wide_label = 'AB-NetC 0.6.6'
        with TemporaryDirectory() as tmp:
            # Corrupted goal fields in live wide block
            corrupted_indices = (
                p.STAMP, p.HEALTH, p.NOW, 13,
                p.CALLS, p.ISSUED, p.MISSED, p.ELIGIBLE,
                p.LAST, p.LAST + 1, p.LAST + 2, p.LAST + 3, p.LAST + 4,
                p.LAST + 16, p.LAST + 20,
            )
            for idx in corrupted_indices:
                g = make_goal_image(WIDE_MODEL, live=True)
                g[idx] = 9999
                path = write_save(tmp, g, name=wide_label)
                with self.subTest(idx=idx), self.assertRaises(ValueError):
                    net_capture.capture(path, slot=2, model=WIDE_MODEL, wide=True)

            # Model score mismatch (save generated with WIDE_MODEL, verified with WIDE_MODEL_ALT)
            save_live = write_save(tmp, make_goal_image(WIDE_MODEL, live=True), name=wide_label)
            with self.assertRaises(ValueError):
                net_capture.capture(save_live, slot=2, model=WIDE_MODEL_ALT, wide=True)

            # Missing goal block (0 matches) and ambiguous goal blocks (2 matches)
            save_empty = write_save(tmp, name=wide_label)
            with self.assertRaises(ValueError):
                net_capture.capture(save_empty, slot=2, model=WIDE_MODEL, wide=True)
            row = make_goal_image(WIDE_MODEL, live=True)
            save_dup = write_save(tmp, row, row, name=wide_label)
            with self.assertRaises(ValueError):
                net_capture.capture(save_dup, slot=2, model=WIDE_MODEL, wide=True)

            # Truncated/corrupt compressed save bytes
            corrupt_path = Path(tmp) / 'corrupt.aoe2spgame'
            corrupt_path.write_bytes(b'not-a-valid-deflate-stream')
            with self.assertRaises(ValueError):
                net_capture.capture(corrupt_path, slot=2, model=WIDE_MODEL, wide=True)

            # Wrong file extension
            wrong_ext = Path(tmp) / 'save.bin'
            wrong_ext.write_bytes(save_live.read_bytes())
            with self.assertRaises(ValueError):
                net_capture.capture(wrong_ext, slot=2, model=WIDE_MODEL, wide=True)

    def test_capture_initial_and_wide_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            net_capture.capture(
                Path('/nonexistent/does_not_matter.aoe2spgame'),
                slot=2,
                model=WIDE_MODEL,
                initial=True,
                wide=True,
            )


class ReadWideModelValidationTests(unittest.TestCase):
    def test_read_wide_accepts_valid_promoted_12x32_model(self):
        with TemporaryDirectory() as tmp:
            model_path, _ = write_wide_workspace(tmp, WIDE_MODEL, promote=True)
            with patch.object(net_link, 'ROOT', Path(tmp)):
                self.assertEqual(net_capture.read_wide(model_path), WIDE_MODEL)
                self.assertEqual(net_capture.read_wide(str(model_path)), WIDE_MODEL)

    def test_read_wide_rejects_sha_mismatch(self):
        with TemporaryDirectory() as tmp:
            model_path, _ = write_wide_workspace(tmp, WIDE_MODEL, promote=True)
            model_path.write_bytes(model_path.read_bytes() + b' ')
            with patch.object(net_link, 'ROOT', Path(tmp)):
                with self.assertRaises(ValueError):
                    net_capture.read_wide(model_path)

        with TemporaryDirectory() as tmp:
            raw = (json.dumps(WIDE_MODEL, sort_keys=True) + '\n').encode('utf-8')
            upper_digest = sha256(raw).hexdigest().upper()
            model_path, _ = write_wide_workspace(
                tmp, WIDE_MODEL, promote=True, sha_override=upper_digest, raw_model_bytes=raw
            )
            with patch.object(net_link, 'ROOT', Path(tmp)):
                with self.assertRaises(ValueError):
                    net_capture.read_wide(model_path)

    def test_read_wide_requires_strict_promote_true(self):
        for bad_promote in (False, 1, 0, 'true', None, []):
            with self.subTest(promote=bad_promote), TemporaryDirectory() as tmp:
                model_path, _ = write_wide_workspace(tmp, WIDE_MODEL, promote=bad_promote)
                with patch.object(net_link, 'ROOT', Path(tmp)):
                    with self.assertRaises(ValueError):
                        net_capture.read_wide(model_path)

        with TemporaryDirectory() as tmp:
            raw = (json.dumps(WIDE_MODEL, sort_keys=True) + '\n').encode('utf-8')
            model_path, _ = write_wide_workspace(
                tmp,
                WIDE_MODEL,
                raw_model_bytes=raw,
                receipt_override={'files': {'model.json': sha256(raw).hexdigest()}},
            )
            with patch.object(net_link, 'ROOT', Path(tmp)):
                with self.assertRaises(ValueError):
                    net_capture.read_wide(model_path)

    def test_read_wide_rejects_malformed_or_missing_receipt(self):
        bad_receipts = (
            b'not-json',
            ['not', 'a', 'dict'],
            {'promote': True},
            {'promote': True, 'files': None},
            {'promote': True, 'files': {}},
            {'promote': True, 'files': {'model.json': 123}},
        )
        for bad in bad_receipts:
            with self.subTest(receipt=bad), TemporaryDirectory() as tmp:
                model_path, _ = write_wide_workspace(tmp, WIDE_MODEL, receipt_override=bad)
                with patch.object(net_link, 'ROOT', Path(tmp)):
                    with self.assertRaises(ValueError):
                        net_capture.read_wide(model_path)

        with TemporaryDirectory() as tmp:
            model_path, train_path = write_wide_workspace(tmp, WIDE_MODEL, promote=True)
            train_path.unlink()
            with patch.object(net_link, 'ROOT', Path(tmp)):
                with self.assertRaises(OSError):
                    net_capture.read_wide(model_path)

    def test_read_wide_requires_exact_12x32_architecture_and_valid_contract(self):
        bad_models = (
            ('narrow_12x24', NARROW_MODEL),
            ('tiny_12x1', make_model(12, 1)),
            ('wrong_input_11x32', make_model(11, 32)),
            ('bool_weight', dict(WIDE_MODEL, b2=[True, 0, 0, 0])),
            ('out_of_range_weight', dict(
                WIDE_MODEL,
                w1=[[128] + WIDE_MODEL['w1'][0][1:], *WIDE_MODEL['w1'][1:]],
            )),
            ('missing_key', {k: v for k, v in WIDE_MODEL.items() if k != 'b2'}),
        )
        for name, candidate in bad_models:
            with self.subTest(case=name), TemporaryDirectory() as tmp:
                model_path, _ = write_wide_workspace(tmp, candidate, promote=True)
                with patch.object(net_link, 'ROOT', Path(tmp)):
                    with self.assertRaises(ValueError):
                        net_capture.read_wide(model_path)

        with TemporaryDirectory() as tmp:
            model_path, _ = write_wide_workspace(
                tmp, WIDE_MODEL, promote=True, raw_model_bytes=b'{invalid json'
            )
            with patch.object(net_link, 'ROOT', Path(tmp)):
                with self.assertRaises(ValueError):
                    net_capture.read_wide(model_path)

        with TemporaryDirectory() as tmp:
            model_path, _ = write_wide_workspace(tmp, WIDE_MODEL, promote=True)
            model_path.unlink()
            with patch.object(net_link, 'ROOT', Path(tmp)):
                with self.assertRaises(OSError):
                    net_capture.read_wide(model_path)


class CliWideTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            net_capture.main(argv)
        return out.getvalue(), err.getvalue()

    def test_cli_wide_and_initial_mutually_exclusive(self):
        for flags in (['--wide', '--initial'], ['--initial', '--wide']):
            with self.subTest(flags=flags):
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    net_capture.main(['dummy.aoe2spgame', '--slot', '2', *flags])
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn('not allowed', err.getvalue())

    def test_cli_wide_uses_default_wide_model_path_without_flag(self):
        with TemporaryDirectory() as tmp:
            save_path = write_save(tmp, make_goal_image(WIDE_MODEL, live=True), name='AB-NetC 0.6.6')
            expected_default = net_link.ROOT / 'data/training/ab-net-066-v1/model.json'
            with (
                patch.object(net_capture, 'read_wide', return_value=WIDE_MODEL) as mock_wide,
                patch.object(net_link, 'read_model', side_effect=AssertionError('must not read 0.6.4b model')),
            ):
                out, _ = self.run_cli([str(save_path), '--slot', '2', '--wide'])
            mock_wide.assert_called_once_with(expected_default)
            payload = json.loads(out)
            self.assertEqual(payload['network']['status'], 'live')
            self.assertEqual(payload['network']['calls'], 1)

    def test_cli_wide_end_to_end_default_and_explicit_model(self):
        with TemporaryDirectory() as tmp:
            model_path, _ = write_wide_workspace(tmp, WIDE_MODEL, promote=True)
            save_path = write_save(tmp, make_goal_image(WIDE_MODEL, live=True), name='AB-NetC 0.6.6')
            with patch.object(net_link, 'ROOT', Path(tmp)):
                # Default --model under --wide
                out, _ = self.run_cli([str(save_path), '--slot', '2', '--wide'])
                payload = json.loads(out)
                self.assertEqual(payload['network']['status'], 'live')

                # Explicit --model under --wide
                alt_path = Path(tmp) / 'copy_model.json'
                alt_path.write_bytes(model_path.read_bytes())
                out_custom, _ = self.run_cli(
                    [str(save_path), '--slot', '2', '--wide', '--model', str(alt_path)]
                )
                self.assertEqual(json.loads(out_custom)['network']['status'], 'live')

                # Tampered explicit --model under --wide exits cleanly with code 2
                bad_path = Path(tmp) / 'tampered.json'
                bad_path.write_bytes(model_path.read_bytes() + b'\n')
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    net_capture.main([str(save_path), '--slot', '2', '--wide', '--model', str(bad_path)])
                self.assertEqual(ctx.exception.code, 2)
                self.assertTrue(err.getvalue())

    def test_cli_preserves_initial_and_default_064b_behavior(self):
        with TemporaryDirectory() as tmp:
            # --initial skips model reading entirely
            save_064 = write_save(tmp, make_goal_image(NARROW_MODEL, legacy=True), name='AB-Net 0.6.4')
            with (
                patch.object(net_capture, 'read_wide', side_effect=AssertionError('must not call read_wide')),
                patch.object(net_link, 'read_model', side_effect=AssertionError('must not call read_model')),
            ):
                out_064, _ = self.run_cli([str(save_064), '--slot', '2', '--initial'])
            self.assertEqual(json.loads(out_064)['network']['status'], 'uninitialized')

            # Default 0.6.4b without --model calls net_link.read_model(net_link.MODEL)
            save_064b = write_save(
                tmp, make_goal_image(NARROW_MODEL, live=True), name=f'{net_link.NAME} {net_link.VERSION}'
            )
            with (
                patch.object(net_capture, 'read_wide', side_effect=AssertionError('must not call read_wide')),
                patch.object(net_link, 'read_model', return_value=NARROW_MODEL) as mock_read,
            ):
                out_064b, _ = self.run_cli([str(save_064b), '--slot', '2'])
            mock_read.assert_called_once_with(net_link.MODEL)
            self.assertEqual(json.loads(out_064b)['network']['status'], 'live')

            # Default 0.6.4b with explicit --model passes that path to net_link.read_model
            custom_064b = Path(tmp) / 'custom_064b.json'
            with (
                patch.object(net_capture, 'read_wide', side_effect=AssertionError('must not call read_wide')),
                patch.object(net_link, 'read_model', return_value=NARROW_MODEL) as mock_read_custom,
            ):
                out_custom, _ = self.run_cli([str(save_064b), '--slot', '2', '--model', str(custom_064b)])
            mock_read_custom.assert_called_once_with(custom_064b)
            self.assertEqual(json.loads(out_custom)['network']['status'], 'live')

    def test_cli_wide_supports_land_flag(self):
        with TemporaryDirectory() as tmp:
            write_wide_workspace(tmp, WIDE_MODEL, promote=True)
            save_land = write_save(
                tmp,
                make_goal_image(WIDE_MODEL, live=True, slot=2),
                name='AB-NetC 0.6.6',
                slot=2,
                seats=2,
                with_units=True,
            )
            with patch.object(net_link, 'ROOT', Path(tmp)):
                out, _ = self.run_cli([str(save_land), '--slot', '2', '--wide', '--land'])
            payload = json.loads(out)
            self.assertEqual(payload['network']['status'], 'live')
            self.assertEqual(payload['players'][1]['map_base_ids'], [0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
