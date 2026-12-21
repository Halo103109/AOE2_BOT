"""Offline unit tests for tools.native_deploy using temporary directories only."""

import contextlib
import os
import pathlib
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import native_deploy as nd
from tools.native_deploy import install

MINIMAL = {
    "Bot.ai": b"",
    "Bot.per": b"(defrule (true) => (do-nothing))\r\n",
}

NESTED = {
    "Bot.ai": b"",
    "Bot.per": b'(load "Bot\\eco")\r\n',
    "Bot/eco.per": b"(defrule (true) => (do-nothing))\r\n",
    "Bot/sub/mil.per": b"(defrule (true) => (do-nothing))\r\n",
    "shared.per": b"; helper\r\n",
}


def snapshot(root: pathlib.Path) -> dict[str, bytes | str]:
    """Capture files, empty dirs, and symlinks under root without following links."""
    result: dict[str, bytes | str] = {}
    stack = [root]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as entries:
            children = list(entries)
        if not children and cur != root:
            result[cur.relative_to(root).as_posix() + "/"] = "DIR"
        for entry in children:
            path = cur / entry.name
            rel = path.relative_to(root).as_posix()
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                result[rel] = f"LINK:{os.readlink(path)}"
            elif stat.S_ISDIR(st.st_mode):
                stack.append(path)
            else:
                result[rel] = path.read_bytes()
    return result


class NativeDeployTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.local = self.tmp / "mods" / "local"
        self.local.mkdir(parents=True)

    def test_install_minimal_nested_and_preserves_siblings(self):
        sibling_mod = self.local / "OtherMod"
        (sibling_mod / "resources" / "_common" / "ai").mkdir(parents=True)
        (sibling_mod / "info.json").write_bytes(b'{"name":"other"}')
        (sibling_mod / "resources" / "_common" / "ai" / "Other.per").write_bytes(
            b"; keep\n"
        )
        status_file = self.local / "mod-status.json"
        status_file.write_bytes(b"[]")
        sibling_link = self.local / "OtherLink"
        sibling_link.symlink_to(self.tmp / "nonexistent_target")
        sibling_before = snapshot(sibling_mod)

        out = install(self.local, "Static_AI-01", NESTED)
        self.assertEqual(out, self.local / "Static_AI-01")
        self.assertEqual(
            snapshot(out),
            {
                f"resources/_common/ai/{k}": v
                for k, v in NESTED.items()
            },
        )
        self.assertEqual(snapshot(sibling_mod), sibling_before)
        self.assertEqual(status_file.read_bytes(), b"[]")
        self.assertTrue(sibling_link.is_symlink())

    def test_install_allows_nonempty_ai_and_multiple_pairs(self):
        files = {
            "Alpha.ai": b"; alpha marker\r\n",
            "Alpha.per": b"; alpha\r\n",
            "Beta.ai": b"",
            "Beta.per": b"; beta\r\n",
        }
        out = install(self.local, "MultiPair", files)
        self.assertEqual(out, self.local / "MultiPair")
        self.assertEqual(
            (out / "resources/_common/ai/Alpha.ai").read_bytes(),
            b"; alpha marker\r\n",
        )
        self.assertEqual(
            (out / "resources/_common/ai/Beta.ai").read_bytes(),
            b"",
        )

    def test_idempotent_install_when_identical(self):
        out1 = install(self.local, "SameMod", NESTED)
        before = snapshot(out1)
        per_file = out1 / "resources/_common/ai/Bot.per"
        mtime_before = per_file.stat().st_mtime_ns
        out2 = install(self.local, "SameMod", dict(NESTED))
        self.assertEqual(out2, out1)
        self.assertEqual(snapshot(out2), before)
        self.assertEqual(per_file.stat().st_mtime_ns, mtime_before)

    def test_rejects_existing_different_content_without_overwrite(self):
        out = install(self.local, "NoOverwrite", MINIMAL)
        before = snapshot(out)

        cases = [
            # Modified .per bytes
            {"Bot.ai": b"", "Bot.per": b"(defrule (true) => (chat-local-to-self \"x\"))\r\n"},
            # Modified .ai bytes
            {"Bot.ai": b"x", "Bot.per": MINIMAL["Bot.per"]},
            # Additional file requested
            {**MINIMAL, "extra.per": b"; extra\r\n"},
            # Different filename
            {"Other.ai": b"", "Other.per": MINIMAL["Bot.per"]},
        ]
        for payload in cases:
            with self.subTest(payload=list(payload)):
                with self.assertRaises(FileExistsError):
                    install(self.local, "NoOverwrite", payload)
                self.assertEqual(snapshot(out), before)

    def test_rejects_existing_extra_files_or_dirs_or_partial(self):
        out = install(self.local, "HasExtra", MINIMAL)
        (out / "info.json").write_bytes(b"{}")
        before = snapshot(out)
        with self.assertRaises(FileExistsError):
            install(self.local, "HasExtra", MINIMAL)
        self.assertEqual(snapshot(out), before)

        out2 = install(self.local, "HasEmptyDir", MINIMAL)
        (out2 / "resources/_common/ai/empty").mkdir()
        before2 = snapshot(out2)
        with self.assertRaises(FileExistsError):
            install(self.local, "HasEmptyDir", MINIMAL)
        self.assertEqual(snapshot(out2), before2)

        out3 = install(self.local, "HasExtraAiFile", MINIMAL)
        (out3 / "resources/_common/ai/stray.per").write_bytes(b"; stray\n")
        before3 = snapshot(out3)
        with self.assertRaises(FileExistsError):
            install(self.local, "HasExtraAiFile", MINIMAL)
        self.assertEqual(snapshot(out3), before3)

        empty_mod = self.local / "PreEmpty"
        empty_mod.mkdir()
        with self.assertRaises(FileExistsError):
            install(self.local, "PreEmpty", MINIMAL)
        self.assertEqual(snapshot(empty_mod), {})

        file_mod = self.local / "PreFile"
        file_mod.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            install(self.local, "PreFile", MINIMAL)
        self.assertEqual(file_mod.read_bytes(), b"keep")

    def test_rejects_mod_case_conflict_and_inner_case_mismatch(self):
        existing = install(self.local, "CaseMod", MINIMAL)
        before = snapshot(existing)
        with self.assertRaises(FileExistsError):
            install(self.local, "casemod", MINIMAL)
        self.assertEqual(sorted(p.name for p in self.local.iterdir()), ["CaseMod"])
        self.assertEqual(snapshot(existing), before)

        # Existing mod has exact mod name, but different case inside resources/_common/ai
        mismatch = self.local / "InnerCase"
        ai_dir = mismatch / "resources" / "_common" / "ai"
        ai_dir.mkdir(parents=True)
        (ai_dir / "bot.ai").write_bytes(MINIMAL["Bot.ai"])
        (ai_dir / "bot.per").write_bytes(MINIMAL["Bot.per"])
        inner_before = snapshot(mismatch)
        with self.assertRaises(FileExistsError):
            install(self.local, "InnerCase", MINIMAL)
        self.assertEqual(snapshot(mismatch), inner_before)

    def test_rejects_case_and_alias_conflicts_in_files(self):
        bad_payloads = [
            {"Bot.ai": b"", "Bot.per": b"; a", "bot.per": b"; b"},
            {"Bot.ai": b"", "bot.ai": b"", "Bot.per": b"; a"},
            {"Bot.ai": b"", "Bot.per": b"; a", "Sub/a.per": b"; 1", "sub/b.per": b"; 2"},
            {"Bot.ai": b"", "Bot.per": b"; a", "Sub/A.per": b"; 1", "Sub/a.per": b"; 2"},
            {"Bot.ai": b"", "Bot.per": b"; a", "foo.per": b"; 1", "foo.per/bar.per": b"; 2"},
            {"Bot.ai": b"", "Bot.per": b"; a", "foo.per": b"; 1", "FOO.PER/bar.per": b"; 2"},
            {"Bot.ai": b"", "Bot.per": b"; a", "caf\u00e9.per": b"; 1", "cafe\u0301.per": b"; 2"},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=list(payload)):
                with self.assertRaises(ValueError):
                    install(self.local, "AliasMod", payload)
                self.assertEqual(list(self.local.iterdir()), [])

    def test_rejects_invalid_mod_names_and_windows_reserved(self):
        bad_mods = [
            "",
            ".",
            "..",
            "a/b",
            "a\\b",
            "../escape",
            "bad mod",
            "bad.mod",
            "mod\n",
            "mod\x00",
            "模组",
            "CON",
            "con",
            "PRN",
            "aux",
            "NUL",
            "COM1",
            "com9",
            "LPT1",
            "lpt9",
            "a" * 256,
        ]
        for mod in bad_mods:
            with self.subTest(mod=mod):
                with self.assertRaises(ValueError):
                    install(self.local, mod, MINIMAL)
                self.assertEqual(list(self.local.iterdir()), [])

    def test_rejects_invalid_paths_backslashes_traversal_and_reserved(self):
        bad_keys = [
            "",
            "/Bot.per",
            "Bot.per/",
            "sub//a.per",
            "sub\\a.per",
            "\\a.per",
            "./a.per",
            "../a.per",
            "sub/../a.per",
            "sub/./a.per",
            "C:a.per",
            "a.per:ads",
            "a\x00.per",
            "a\nb.per",
            " a.per",
            "a.per ",
            "a.per.",
            "sub./a.per",
            "sub /a.per",
            ".per",
            ".hidden/a.per",
            "sub/Bot.ai",
            "Bot.AI",
            "Bot.PER",
            "notes.txt",
            "lib.xs",
            "a*b.per",
            "a?b.per",
            "CON.per",
            "nul.foo.per",
            "AUX .per",
            "PRN/a.per",
            "COM1.sub/a.per",
            "lpt9/a.per",
            ("a" * 252) + ".per",
        ]
        for bad_key in bad_keys:
            with self.subTest(bad_key=bad_key):
                payload = {**MINIMAL, bad_key: b"; x\n"}
                with self.assertRaises(ValueError):
                    install(self.local, "BadPaths", payload)
                self.assertEqual(list(self.local.iterdir()), [])

    def test_rejects_pairing_and_empty_per_violations(self):
        bad_payloads = [
            {},
            {"Bot.ai": b""},
            {"Bot.per": b"; only per\n"},
            {"Bot.ai": b"", "Other.per": b"; mismatch\n"},
            {"Bot.ai": b"", "bot.per": b"; case mismatch\n"},
            {"Bot.ai": b"", "Bot.per": b"; ok\n", "Orphan.ai": b""},
            {"Bot.ai": b"", "Bot.per": b""},
            {"Bot.ai": b"", "Bot.per": b"   \r\n\t"},
            {"Bot.ai": b"", "Bot.per": b"; ok\n", "sub/empty.per": b""},
            {"Bot.ai": b"", "Bot.per": b"; ok\n", "sub/blank.per": b" \n "},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    install(self.local, "BadPairs", payload)
                self.assertEqual(list(self.local.iterdir()), [])

    def test_rejects_symlinks_and_reparse_points(self):
        # local itself is a symlink
        link_local = self.tmp / "link_local"
        link_local.symlink_to(self.local, target_is_directory=True)
        with self.assertRaises(ValueError):
            install(link_local, "SymLocal", MINIMAL)
        self.assertEqual(list(self.local.iterdir()), [])

        # local itself is a broken symlink
        broken_local = self.tmp / "broken_local"
        broken_local.symlink_to(self.tmp / "missing_dir", target_is_directory=True)
        with self.assertRaises(ValueError):
            install(broken_local, "BrokenLocal", MINIMAL)

        # existing mod root is a symlink to an otherwise identical mod
        outside = self.tmp / "outside_mod"
        (outside / "resources/_common/ai").mkdir(parents=True)
        for k, v in MINIMAL.items():
            (outside / "resources/_common/ai" / k).write_bytes(v)
        mod_link = self.local / "SymMod"
        mod_link.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            install(self.local, "SymMod", MINIMAL)
        self.assertTrue(mod_link.is_symlink())

        # nested symlink inside existing mod
        mod_inner = self.local / "InnerSym"
        ai_dir = mod_inner / "resources/_common/ai"
        ai_dir.mkdir(parents=True)
        (ai_dir / "Bot.ai").write_bytes(b"")
        (ai_dir / "Bot.per").symlink_to(outside / "resources/_common/ai/Bot.per")
        with self.assertRaises(ValueError):
            install(self.local, "InnerSym", MINIMAL)
        self.assertTrue((ai_dir / "Bot.per").is_symlink())

        # Windows reparse point (junction) on local simulated via lstat attribute
        real_lstat = os.lstat

        def fake_lstat_reparse(path, *args, **kwargs):
            st = real_lstat(path, *args, **kwargs)
            if pathlib.Path(path) == self.local:
                return SimpleNamespace(
                    st_mode=st.st_mode,
                    st_file_attributes=nd._REPARSE_ATTR,
                )
            return st

        with patch("tools.native_deploy.os.lstat", side_effect=fake_lstat_reparse):
            with self.assertRaises(ValueError):
                install(self.local, "ReparseLocal", MINIMAL)

        # Windows reparse point on an inner directory inside an existing mod
        inner_reparse_mod = install(self.local, "InnerReparse", NESTED)
        target_inner = inner_reparse_mod / "resources/_common/ai/Bot"

        def fake_lstat_inner_reparse(path, *args, **kwargs):
            st = real_lstat(path, *args, **kwargs)
            if pathlib.Path(path) == target_inner:
                return SimpleNamespace(
                    st_mode=st.st_mode,
                    st_file_attributes=nd._REPARSE_ATTR,
                )
            return st

        with patch("tools.native_deploy.os.lstat", side_effect=fake_lstat_inner_reparse):
            with self.assertRaises(ValueError):
                install(self.local, "InnerReparse", NESTED)

    def test_rejects_missing_or_non_directory_local_and_bad_types(self):
        missing = self.tmp / "does_not_exist"
        with self.assertRaises(FileNotFoundError):
            install(missing, "Mod1", MINIMAL)
        self.assertFalse(missing.exists())

        file_local = self.tmp / "file_not_dir"
        file_local.write_bytes(b"x")
        with self.assertRaises(NotADirectoryError):
            install(file_local, "Mod1", MINIMAL)

        with self.assertRaises(TypeError):
            install(str(self.local), "Mod1", MINIMAL)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            install(self.local, 123, MINIMAL)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            install(self.local, "Mod1", {"Bot.ai": "", "Bot.per": "; x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            install(self.local, "Mod1", {"Bot.ai": b"", "Bot.per": bytearray(b"; x")})  # type: ignore[dict-item]

    def test_exception_mid_write_leaves_no_partial_mod_or_staging(self):
        real_write = nd._write_file_excl
        calls = 0

        def flaky_write(path: pathlib.Path, data: bytes) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated disk full")
            real_write(path, data)

        with patch("tools.native_deploy._write_file_excl", side_effect=flaky_write):
            with self.assertRaises(OSError):
                install(self.local, "AtomicMod", NESTED)

        self.assertEqual(calls, 2)
        self.assertEqual(list(self.local.iterdir()), [])

        with patch("tools.native_deploy.os.rename", side_effect=OSError("rename failed")):
            with self.assertRaises(OSError):
                install(self.local, "AtomicRenameMod", NESTED)
        self.assertEqual(list(self.local.iterdir()), [])

    def test_allow_game_info_accepts_top_level_info_json_untouched(self):
        out = install(self.local, "InfoMod", NESTED)
        info = out / "info.json"
        info.write_bytes(b'{"synthetic": true}')
        mtime_before = info.stat().st_mtime_ns
        before = snapshot(out)

        # Default behaviour still rejects the extra file.
        with self.assertRaises(FileExistsError):
            install(self.local, "InfoMod", NESTED)

        read_paths: list[pathlib.Path] = []
        real_read = nd._read_regular_nofollow

        def spy_read(path: pathlib.Path) -> bytes:
            read_paths.append(path)
            return real_read(path)

        with patch("tools.native_deploy._read_regular_nofollow", side_effect=spy_read):
            self.assertEqual(
                install(self.local, "InfoMod", NESTED, allow_game_info=True), out
            )
        self.assertNotIn(info, read_paths)
        self.assertEqual(len(read_paths), len(NESTED))
        self.assertEqual(snapshot(out), before)
        self.assertEqual(info.stat().st_mtime_ns, mtime_before)

        # Flag on, no info.json present: exact match still succeeds.
        plain = install(self.local, "PlainMod", MINIMAL, allow_game_info=True)
        self.assertEqual(
            install(self.local, "PlainMod", MINIMAL, allow_game_info=True), plain
        )
        self.assertFalse((plain / "info.json").exists())

    def test_allow_game_info_still_requires_exact_ai_contents(self):
        out = install(self.local, "InfoStrict", MINIMAL)
        (out / "info.json").write_bytes(b"{}")
        before = snapshot(out)
        cases = [
            {"Bot.ai": b"x", "Bot.per": MINIMAL["Bot.per"]},
            {**MINIMAL, "extra.per": b"; extra\r\n"},
            {"Other.ai": b"", "Other.per": MINIMAL["Bot.per"]},
        ]
        for payload in cases:
            with self.subTest(payload=list(payload)):
                with self.assertRaises(FileExistsError):
                    install(self.local, "InfoStrict", payload, allow_game_info=True)
                self.assertEqual(snapshot(out), before)

    def test_allow_game_info_rejects_unsafe_or_misplaced_variants(self):
        target = self.tmp / "outside_info.json"
        target.write_bytes(b"{}")

        def make_symlink(root):
            (root / "info.json").symlink_to(target)

        def make_dir(root):
            (root / "info.json").mkdir()

        def make_nested_root_dir(root):
            (root / "resources/info.json").write_bytes(b"{}")

        def make_nested_ai_dir(root):
            (root / "resources/_common/ai/info.json").write_bytes(b"{}")

        def make_named(name):
            def make(root):
                (root / name).write_bytes(b"{}")
            return make

        def make_info_plus_extra(root):
            (root / "info.json").write_bytes(b"{}")
            (root / "thumbnail.png").write_bytes(b"\x89PNG")

        cases = [
            ("symlink", make_symlink, ValueError),
            ("directory", make_dir, FileExistsError),
            ("nested_resources", make_nested_root_dir, FileExistsError),
            ("nested_ai", make_nested_ai_dir, FileExistsError),
            ("case_Info", make_named("Info.json"), FileExistsError),
            ("case_JSON", make_named("info.JSON"), FileExistsError),
            ("suffix", make_named("info.json.bak"), FileExistsError),
            ("typo", make_named("info.jsn"), FileExistsError),
            ("plus_extra", make_info_plus_extra, FileExistsError),
        ]
        for idx, (label, make, exc) in enumerate(cases):
            with self.subTest(label=label):
                out = install(self.local, f"InfoBad{idx}", MINIMAL)
                make(out)
                before = snapshot(out)
                with self.assertRaises(exc):
                    install(self.local, f"InfoBad{idx}", MINIMAL, allow_game_info=True)
                self.assertEqual(snapshot(out), before)

        # Trailing-space name written to the real disk: POSIX keeps "info.json "
        # (must be rejected); Win32 trims it to a genuine "info.json" (accepted).
        # Assert on the name the directory listing actually reports.
        out = install(self.local, "InfoTrailDisk", MINIMAL)
        (out / "info.json ").write_bytes(b"{}")
        disk_names = sorted(os.listdir(out))
        before = snapshot(out)
        if disk_names == ["info.json ", "resources"]:
            with self.assertRaises(FileExistsError):
                install(self.local, "InfoTrailDisk", MINIMAL, allow_game_info=True)
        elif disk_names == ["info.json", "resources"]:
            self.assertEqual(
                install(self.local, "InfoTrailDisk", MINIMAL, allow_game_info=True),
                out,
            )
        else:
            self.fail(f"unexpected on-disk names: {disk_names!r}")
        self.assertEqual(snapshot(out), before)

        # Platform-independent: the enumeration reports "info.json " (as an
        # unnormalized name would appear) for a real regular file; must reject.
        out = install(self.local, "InfoTrailEnum", MINIMAL)
        info = out / "info.json"
        info.write_bytes(b"{}")
        spaced = out / "info.json "
        before = snapshot(out)
        real_scandir = os.scandir
        real_lstat = os.lstat
        seen_spaced: list[bool] = []

        @contextlib.contextmanager
        def fake_scandir(path):
            with real_scandir(path) as entries:
                items = list(entries)
            if pathlib.Path(path) == out:
                items = [
                    SimpleNamespace(name="info.json ") if e.name == "info.json" else e
                    for e in items
                ]
            yield items

        def fake_lstat_spaced(path, *args, **kwargs):
            if pathlib.Path(path) == spaced:
                seen_spaced.append(True)
                path = info
            return real_lstat(path, *args, **kwargs)

        with patch("tools.native_deploy.os.scandir", side_effect=fake_scandir), patch(
            "tools.native_deploy.os.lstat", side_effect=fake_lstat_spaced
        ):
            with self.assertRaises(FileExistsError):
                install(self.local, "InfoTrailEnum", MINIMAL, allow_game_info=True)
        self.assertTrue(seen_spaced)
        self.assertEqual(snapshot(out), before)

        # Simulated Windows reparse point named info.json.
        out = install(self.local, "InfoReparse", MINIMAL)
        info = out / "info.json"
        info.write_bytes(b"{}")
        real_lstat = os.lstat

        def fake_lstat(path, *args, **kwargs):
            st = real_lstat(path, *args, **kwargs)
            if pathlib.Path(path) == info:
                return SimpleNamespace(
                    st_mode=st.st_mode, st_file_attributes=nd._REPARSE_ATTR
                )
            return st

        with patch("tools.native_deploy.os.lstat", side_effect=fake_lstat):
            with self.assertRaises(ValueError):
                install(self.local, "InfoReparse", MINIMAL, allow_game_info=True)
        self.assertEqual(info.read_bytes(), b"{}")

    def test_allow_game_info_is_keyword_only_bool(self):
        with self.assertRaises(TypeError):
            install(self.local, "KwMod", MINIMAL, True)  # type: ignore[misc]
        with self.assertRaises(TypeError):
            install(self.local, "KwMod", MINIMAL, allow_game_info="yes")  # type: ignore[arg-type]
        self.assertEqual(list(self.local.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
