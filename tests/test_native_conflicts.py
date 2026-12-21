"""Offline unit tests for tools.native_conflicts using temporary stub files only."""
from __future__ import annotations

import builtins
import io
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.native_conflicts import conflicts

MOD = 'AOE2_BOT-Core-060'
NAME = 'AB-Core'
REPARSE = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)


def _touch(root: Path, *rel_paths: str) -> None:
    for rel in rel_paths:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'')


class NativeConflictsTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mods = Path(tmp.name) / 'mods'
        self.local = self.mods / 'local'
        self.local.mkdir(parents=True)

    def test_detects_case_insensitive_conflicts_and_keeps_same_name_subscribed(self) -> None:
        _touch(
            self.mods,
            # Current local/mod (exact and case-variant) must be ignored.
            f'local/{MOD}/resources/_common/ai/{NAME}.ai',
            f'local/{MOD}/resources/_common/ai/{NAME}.per',
            f'local/{MOD.lower()}/resources/_common/ai/{NAME.upper()}.PER',
            # Other local mods with conflicting files (including mixed-case path & spaces in dir).
            f'local/AlphaMod/resources/_common/ai/{NAME}.ai',
            f'local/AlphaMod/resources/_common/ai/{NAME.lower()}.per',
            f'local/Beta Mod/Resources/_Common/AI/Ab-CoRe.PER',
            # Subscribed mod with the exact same folder name as mod MUST NOT be excluded.
            f'subscribed/{MOD}/resources/_common/ai/{NAME}.ai',
            f'subscribed/12345_Sub/resources/_common/ai/{NAME.upper()}.PER',
            # Non-matching files and nested subdirectories must be ignored.
            f'local/Gamma/resources/_common/ai/{NAME}/sub.per',
            f'local/Gamma/resources/_common/ai/{NAME}/{NAME}.per',
            f'local/Gamma/resources/_common/ai/sub/{NAME}.ai',
            f'local/Gamma/resources/_common/ai/{NAME}.txt',
            f'local/Gamma/resources/_common/ai/{NAME}-2.per',
            f'local/Gamma/resources/_common/ai/Other.ai',
            f'local/Gamma/{NAME}.per',
            'local/mod-status.json',
        )
        # Directory named AB-Core.per inside ai/ is not a file and must be ignored.
        (self.mods / f'local/Gamma/resources/_common/ai/{NAME}.per').mkdir(parents=True)

        got = conflicts(self.local, MOD, NAME)
        expected = sorted([
            f'local/AlphaMod/resources/_common/ai/{NAME}.ai',
            f'local/AlphaMod/resources/_common/ai/{NAME.lower()}.per',
            'local/Beta Mod/Resources/_Common/AI/Ab-CoRe.PER',
            f'subscribed/{MOD}/resources/_common/ai/{NAME}.ai',
            f'subscribed/12345_Sub/resources/_common/ai/{NAME.upper()}.PER',
        ])
        self.assertEqual(got, expected)

    def test_no_subscribed_and_no_conflicts(self) -> None:
        _touch(
            self.mods,
            f'local/{MOD}/resources/_common/ai/{NAME}.ai',
            f'local/{MOD}/resources/_common/ai/{NAME}.per',
            'local/Other/resources/_common/ai/Different.ai',
            'local/Other/resources/_common/ai/Different.per',
            'local/NoAiDir/resources/info.txt',
        )
        self.assertFalse((self.mods / 'subscribed').exists())
        self.assertEqual(conflicts(self.local, MOD, NAME), [])

    def test_subscribed_as_regular_file_is_ignored(self) -> None:
        _touch(self.mods, 'subscribed', f'local/Other/resources/_common/ai/{NAME}.per')
        self.assertEqual(
            conflicts(self.local, MOD, NAME),
            [f'local/Other/resources/_common/ai/{NAME}.per'],
        )

    def test_does_not_follow_symlinks(self) -> None:
        outside = self.mods.parent / 'outside'
        _touch(
            outside,
            f'ExtSub/Other/resources/_common/ai/{NAME}.per',
            f'ExtMod/resources/_common/ai/{NAME}.ai',
            f'ExtRes/_common/ai/{NAME}.per',
            f'ExtCommon/ai/{NAME}.per',
            f'ExtAi/{NAME}.per',
            f'secret/{NAME}.per',
        )

        # Symlinked local root itself must be refused.
        link_local = self.mods / 'local_link'
        os.symlink(self.local, link_local)
        with self.assertRaises(ValueError):
            conflicts(link_local, MOD, NAME)

        # Symlinked subscribed dir.
        os.symlink(outside / 'ExtSub', self.mods / 'subscribed')
        # Symlinked mod dir inside local.
        os.symlink(outside / 'ExtMod', self.local / 'LinkMod')
        # Symlinked resources, _common, and ai dirs.
        (self.local / 'LinkRes').mkdir()
        os.symlink(outside / 'ExtRes', self.local / 'LinkRes' / 'resources')
        (self.local / 'LinkCommon' / 'resources').mkdir(parents=True)
        os.symlink(outside / 'ExtCommon', self.local / 'LinkCommon' / 'resources' / '_common')
        (self.local / 'LinkAi' / 'resources' / '_common').mkdir(parents=True)
        os.symlink(outside / 'ExtAi', self.local / 'LinkAi' / 'resources' / '_common' / 'ai')
        # Symlinked .per file inside a real ai dir.
        ai_dir = self.local / 'LinkFile' / 'resources' / '_common' / 'ai'
        ai_dir.mkdir(parents=True)
        os.symlink(outside / f'secret/{NAME}.per', ai_dir / f'{NAME}.per')
        # Broken symlinks at mod and ai levels.
        os.symlink(outside / 'missing_mod', self.local / 'BrokenMod')
        os.symlink(outside / 'missing_file', ai_dir / f'{NAME}.ai')

        self.assertEqual(conflicts(self.local, MOD, NAME), [])

    def test_does_not_follow_ntfs_reparse_points(self) -> None:
        _touch(
            self.mods,
            f'local/JunctionMod/resources/_common/ai/{NAME}.per',
            f'local/RealMod/resources/_common/ai/{NAME}.per',
            f'subscribed/SubMod/resources/_common/ai/{NAME}.ai',
        )

        def reparse_stat(mode: int) -> SimpleNamespace:
            return SimpleNamespace(st_mode=mode, st_file_attributes=REPARSE, st_reparse_tag=0xA0000003)

        # Reparse point on local root itself must raise ValueError.
        real_lstat = os.lstat
        with patch('tools.native_conflicts.os.lstat',
                   side_effect=lambda p: reparse_stat(stat.S_IFDIR | 0o755)
                   if Path(p) == self.local else real_lstat(p)):
            with self.assertRaises(ValueError):
                conflicts(self.local, MOD, NAME)

        # Reparse points on subscribed, JunctionMod, and RealMod's .per file must be skipped.
        blocked = {
            self.mods / 'subscribed',
            self.local / 'JunctionMod',
            self.local / f'RealMod/resources/_common/ai/{NAME}.per',
        }
        real_scandir = os.scandir

        class _EntryProxy:
            def __init__(self, entry: os.DirEntry[str]) -> None:
                self._entry = entry
                self.name = entry.name
                self.path = entry.path

            def stat(self, *, follow_symlinks: bool = True) -> object:
                if follow_symlinks:
                    raise AssertionError('must never follow symlinks')
                st = self._entry.stat(follow_symlinks=False)
                if Path(self.path) in blocked:
                    return reparse_stat(st.st_mode)
                return st

        class _ScanProxy:
            def __init__(self, path: Path) -> None:
                self._ctx = real_scandir(path)

            def __enter__(self) -> list[_EntryProxy]:
                return [_EntryProxy(e) for e in self._ctx.__enter__()]

            def __exit__(self, *exc: object) -> None:
                self._ctx.__exit__(*exc)

        with patch('tools.native_conflicts.os.scandir', side_effect=_ScanProxy):
            self.assertEqual(conflicts(self.local, MOD, NAME), [])

    def test_validates_portable_names_and_local_path(self) -> None:
        bad_names = [
            '', '.', '..', '.hidden', '-flag', 'trailing.', 'a/b', r'a\b', '../escape',
            'C:drive', 'ads:stream', 'has space', ' lead', 'trail ', 'wild*card', 'q?mark',
            'pipe|char', 'lt<gt', 'quote"ch', 'nul\x00byte', 'line\nbreak', '中文',
            'CON', 'con', 'PRN', 'AUX', 'NUL', 'COM1', 'com9', 'LPT1', 'lpt9', 'nul.ai',
            'a' * 201, None, 123,
        ]
        for bad in bad_names:
            with self.subTest(mod=bad):
                with self.assertRaises(ValueError):
                    conflicts(self.local, bad, NAME)  # type: ignore[arg-type]
            with self.subTest(name=bad):
                with self.assertRaises(ValueError):
                    conflicts(self.local, MOD, bad)  # type: ignore[arg-type]

        # Valid portable names with dots and underscores are accepted.
        self.assertEqual(conflicts(self.local, 'AOE2_BOT-Core-0.6.0', '_AB_Core.v1'), [])

        # Missing, empty, or non-directory local paths fail cleanly.
        with self.assertRaises(ValueError):
            conflicts('', MOD, NAME)  # type: ignore[arg-type]
        with self.assertRaises(FileNotFoundError):
            conflicts(self.mods / 'missing', MOD, NAME)
        file_path = self.mods / 'not_a_dir'
        file_path.write_bytes(b'')
        with self.assertRaises(NotADirectoryError):
            conflicts(file_path, MOD, NAME)

    def test_read_only_metadata_only_and_no_home_probing(self) -> None:
        conflict_file = self.local / f'Other/resources/_common/ai/{NAME}.per'
        _touch(self.mods, f'local/Other/resources/_common/ai/{NAME}.per')
        os.chmod(conflict_file, 0o000)
        self.addCleanup(os.chmod, conflict_file, 0o644)

        before = sorted(p.relative_to(self.mods).as_posix() for p in self.mods.rglob('*'))
        with (
            patch.object(builtins, 'open', side_effect=AssertionError('must not open files')),
            patch.object(io, 'open', side_effect=AssertionError('must not open files')),
            patch.object(Path, 'home', side_effect=AssertionError('must not probe home')),
            patch('os.path.expanduser', side_effect=AssertionError('must not expanduser')),
        ):
            got = conflicts(self.local, MOD, NAME)

        after = sorted(p.relative_to(self.mods).as_posix() for p in self.mods.rglob('*'))
        self.assertEqual(got, [f'local/Other/resources/_common/ai/{NAME}.per'])
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
