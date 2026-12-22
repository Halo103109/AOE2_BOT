"""Consecutive diagnostic starts must not merge seats or silently lose data."""
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import net_fork_session as session, net_session


def start(seat, t=3):
    # Only the segmenter looks at these prefixes. They are not valid event bodies.
    frames = []
    for tag in (68021601, 69031601, 70021601, 71021601, 64021601):
        fields = (1, seat, t) if tag == 64021601 else (seat, t, 0)
        frames.append(struct.pack('<4i', tag, *fields).ljust(session.net_fork_wire.LENGTH[tag], b'\0'))
    return b''.join(frames)


class Starts(unittest.TestCase):
    def test_name_and_archive_kind(self):
        self.assertEqual(net_session.FORMATS[session.observer.NAME],
                         ('ab-net-075-frames', 'ab.net.frames.v9'))
        with TemporaryDirectory() as t:
            path = Path(t) / 'AB-NetK.xsdat'
            path.write_bytes(start(1))
            self.assertEqual(net_session.read(path, session.observer.NAME), start(1))
            with self.assertRaises(ValueError):
                net_session.read(path, 'AB-NetJ2')

    def test_boundary_even_if_same_seat_and_time(self):
        # A fire marker embedded in another frame must never cause a cut.
        house = struct.pack('<5i', 74021601, 68021601, 1, 3, 0).ljust(64, b'\0')
        parts = [start(2) + house, start(1), start(1) + house]
        self.assertEqual(session.split_starts(b''.join(parts)), parts)

    def test_reject_bad_header_wrong_probe_and_mixed_preamble(self):
        valid = start(1)
        wrong = start(2)
        for data in (b'', b'xxx', valid[:-1], valid + b'x', valid + bytes(16),
                     valid + wrong[:160] + valid[160:], valid[:160] + valid[376:],
                     bytes(64) + valid, valid + valid[:-1]):
            with self.assertRaises(ValueError):
                session.split_starts(data)

    def test_explicit_mode_checks_all_parts_and_propagates_failure(self):
        with TemporaryDirectory() as t:
            folder = Path(t) / 'training/ab-net-075-v1'
            folder.mkdir(parents=True)
            (folder / 'model.json').write_bytes(b'{}')
            (folder / 'package.json').write_text(json.dumps(dict(
                name='AB-NetK', new_order_authority=False, model_sha256=sha256(b'{}').hexdigest())))
            log = Path(t) / 'AB-NetK.xsdat'
            blob = start(2) + start(1)
            log.write_bytes(blob)
            with patch.object(net_session, 'models', return_value={}), \
                    patch.object(session, 'summarize', side_effect=lambda raw, *_: len(raw)) as check:
                self.assertEqual(session.run(log, t), len(blob))
                self.assertEqual(session.run(log, t, split=True), [len(start(2)), len(start(1))])
                check.side_effect = [1, ValueError('bad second body')]
                with self.assertRaisesRegex(ValueError, 'bad second body'):
                    session.run(log, t, split=True)
            self.assertEqual(log.read_bytes(), blob)
