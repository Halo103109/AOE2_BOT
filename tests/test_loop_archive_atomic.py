"""Crash and race checks for immutable artifacts. Faults are injected, no process is killed."""
import errno
import gzip
import os
from pathlib import Path
import tempfile
from threading import Barrier, Thread
import unittest
from unittest.mock import patch

from training.loop import archive
from training.loop.protocol import digest, encode, sealed

VALUE = dict(epoch=3, weights=list(range(4000)))
OTHER = dict(epoch=3, weights=list(range(1, 4001)))
LINK = os.link


def packed(value):
    return gzip.compress(encode(sealed(value)), mtime=0)


class AtomicPublishTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)/'fit'
        self.path = self.root/'epoch-000003.json.gz'

    def files(self):
        return sorted(p.name for p in self.root.iterdir())

    def published(self, value=VALUE):
        self.assertEqual(self.files(), [self.path.name])
        self.assertEqual(archive.read(self.path, digest(value)), value)

    def test_only_a_complete_sibling_is_published(self):
        seen = []

        def link(source, target):
            self.assertEqual(Path(source).parent, Path(target).parent)
            self.assertFalse(Path(target).exists())
            seen.append(archive.read(source, digest(VALUE)))
            LINK(source, target)

        with patch('os.link', link):
            self.assertEqual(archive.write(self.path, VALUE), digest(VALUE))
        self.assertEqual(seen, [VALUE])
        self.published()

    def test_missing_hard_links_are_refused_without_a_trace(self):
        for code in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
            with self.subTest(code=code):
                with patch('os.link', side_effect=OSError(code, os.strerror(code))):
                    with self.assertRaisesRegex(OSError, 'hard links') as caught:
                        archive.write(self.path, VALUE)
                self.assertEqual(caught.exception.errno, code)
                self.assertEqual(self.files(), [])
        archive.write(self.path, VALUE)
        self.published()

    def test_no_copy_into_the_final_name_without_links(self):
        # Regression: the old fallback streamed into the final name, so an interrupted
        # copy left half a file that blocked every later resume.
        original = Path.open

        def interrupted(path, mode='r', *args, **kwargs):
            if path == self.path and mode != 'rb':
                with original(path, mode, *args, **kwargs) as f:
                    f.write(packed(VALUE)[:100])
                raise KeyboardInterrupt
            return original(path, mode, *args, **kwargs)

        with patch('os.link', side_effect=OSError(errno.EOPNOTSUPP, 'unsupported')), \
                patch.object(Path, 'open', interrupted):
            with self.assertRaisesRegex(OSError, 'hard links'):
                archive.write(self.path, VALUE)
        self.assertEqual(self.files(), [])
        archive.write(self.path, VALUE)
        self.published()

    def test_existing_artifact_needs_no_link(self):
        archive.write(self.path, VALUE)
        with patch('os.link', side_effect=AssertionError('must not publish')):
            self.assertEqual(archive.write(self.path, VALUE), digest(VALUE))
        self.published()

    def test_interruption_before_publication_can_be_retried(self):
        original = gzip.GzipFile.write

        def half(stream, body):
            original(stream, body[:len(body)//2])
            raise KeyboardInterrupt

        faults = dict(body=patch.object(gzip.GzipFile, 'write', half),
                      flush=patch('os.fsync', side_effect=KeyboardInterrupt),
                      link=patch('os.link', side_effect=KeyboardInterrupt))
        for name, fault in faults.items():
            with self.subTest(fault=name):
                with fault, self.assertRaises(KeyboardInterrupt):
                    archive.write(self.path, VALUE)
                self.assertEqual(self.files(), [])
        archive.write(self.path, VALUE)
        self.published()

    def test_interruption_after_publication_leaves_a_valid_file(self):
        def link(source, target):
            LINK(source, target)
            raise KeyboardInterrupt

        with patch('os.link', link), self.assertRaises(KeyboardInterrupt):
            archive.write(self.path, VALUE)
        self.published()
        self.assertEqual(archive.write(self.path, VALUE), digest(VALUE))

    def test_abandoned_partial_is_not_an_artifact(self):
        # A killed process cannot clean up. Its leftover must not match any reader's pattern.
        self.root.mkdir()
        (self.root/'.partial-lost').write_bytes(packed(VALUE)[:50])
        archive.write(self.path, VALUE)
        self.assertEqual([p.name for p in self.root.glob('*.json.gz')], [self.path.name])
        self.assertEqual(archive.read(self.path), VALUE)

    def race(self, content):
        """Another writer installs content after the existence check, before our link."""
        def link(source, target):
            Path(target).write_bytes(content)
            LINK(source, target)
        return patch('os.link', link)

    def test_different_valid_content_is_never_replaced(self):
        for late in (False, True):
            with self.subTest(late=late):
                self.path.unlink(missing_ok=True)
                content = packed(OTHER)
                if late:
                    with self.race(content), self.assertRaisesRegex(ValueError, 'digest'):
                        archive.write(self.path, VALUE)
                else:
                    archive.write(self.path, OTHER)
                    content = self.path.read_bytes()
                    with self.assertRaisesRegex(ValueError, 'digest'):
                        archive.write(self.path, VALUE)
                self.assertEqual(self.path.read_bytes(), content)
                self.published(OTHER)

    def test_late_equal_content_is_reused(self):
        with self.race(packed(VALUE)):
            self.assertEqual(archive.write(self.path, VALUE), digest(VALUE))
        self.published()

    def test_existing_damage_is_reported_and_preserved(self):
        good = packed(VALUE)
        forged = dict(sealed(VALUE), body=OTHER)
        damaged = dict(empty=b'', truncated=good[:len(good)//2], garbage=b'not gzip',
                       seal=gzip.compress(encode(forged), mtime=0))
        self.root.mkdir()
        for name, content in damaged.items():
            for late in (False, True):
                with self.subTest(damage=name, late=late):
                    self.path.unlink(missing_ok=True)
                    if not late:
                        self.path.write_bytes(content)
                    for _ in range(2):
                        with self.assertRaises((EOFError, OSError, ValueError)):
                            if late and not self.path.exists():
                                with self.race(content):
                                    archive.write(self.path, VALUE)
                            else:
                                archive.write(self.path, VALUE)
                        self.assertEqual(self.path.read_bytes(), content)
                        self.assertEqual(self.files(), [self.path.name])

    def compete(self, values):
        """All writers pass the existence check before any of them links."""
        gate, results = Barrier(len(values), timeout=20), [None]*len(values)

        def link(source, target):
            gate.wait()
            LINK(source, target)

        def work(i):
            try:
                results[i] = archive.write(self.path, values[i])
            except Exception as e:
                results[i] = e

        with patch('os.link', link):
            threads = [Thread(target=work, args=(i,)) for i in range(len(values))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        return results

    def test_simultaneous_equal_writers_all_succeed(self):
        self.assertEqual(self.compete([VALUE]*6), [digest(VALUE)]*6)
        self.published()

    def test_simultaneous_different_writers_have_one_winner(self):
        values = [dict(VALUE, epoch=i) for i in range(6)]
        results = self.compete(values)
        winners = [i for i, r in enumerate(results) if r == digest(values[i])]
        self.assertEqual(len(winners), 1)
        for i, r in enumerate(results):
            if i != winners[0]:
                self.assertIsInstance(r, ValueError)
                self.assertIn('digest', str(r))
        self.published(values[winners[0]])


if __name__ == '__main__':
    unittest.main()
