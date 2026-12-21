"""Offline unit tests for tools.net_install using synthetic archives and temp dirs."""
from __future__ import annotations

import builtins
import contextlib
import hashlib
import io
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from tools import native_zip, net_install as ni, xs_archive
from tools.net_install import install, verify

MOD = "AOE2_BOT-Net-001"
NAME = "AB-Net"
PER = f'(include "{NAME}.xs")\r\n(defrule (true) => (do-nothing))\r\n'.encode("ascii")
XS = b"void abPredict() {\n    xsSetGoal(12000, 1);\n}\n"
REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


def make_bundle(
    name: str = NAME,
    per: bytes | None = None,
    xs: bytes = XS,
    ai: bytes = b"",
) -> tuple[bytes, str]:
    if per is None:
        per = f'(include "{name}.xs")\r\n(defrule (true) => (do-nothing))\r\n'.encode(
            "ascii"
        )
    blob = xs_archive.make_zip(name, ai, per, xs)
    return blob, hashlib.sha256(blob).hexdigest()


def snapshot(root: Path) -> dict[str, bytes | str]:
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


def touch(root: Path, *rel_paths: str, data: bytes = b"") -> None:
    for rel in rel_paths:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class NetInstallTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.mods = self.tmp / "mods"
        self.local = self.mods / "local"
        self.local.mkdir(parents=True)
        self.blob, self.digest = make_bundle()

    def test_install_and_verify_layout_preserves_siblings_and_calls_read_zip(self) -> None:
        sibling_mod = self.local / "OtherMod"
        touch(
            sibling_mod,
            "info.json",
            "resources/_common/ai/Other.ai",
            "resources/_common/ai/Other.per",
            "resources/_common/xs/Other.xs",
            data=b"; keep\n",
        )
        sub_mod = self.mods / "subscribed" / "99999_Sub"
        touch(sub_mod, "resources/_common/xs/Different.xs", data=b"// sub\n")
        status_file = self.local / "mod-status.json"
        status_file.write_bytes(b"[]")
        sibling_link = self.local / "OtherLink"
        sibling_link.symlink_to(self.tmp / "nonexistent_target")

        sibling_before = snapshot(sibling_mod)
        sub_before = snapshot(sub_mod)

        with patch(
            "tools.xs_archive.read_zip", wraps=xs_archive.read_zip
        ) as spy_read:
            out = install(self.local, MOD, NAME, self.blob, self.digest)
            self.assertEqual(spy_read.call_count, 1)
            self.assertEqual(spy_read.call_args.args, (self.blob, NAME))

        self.assertEqual(out, self.local / MOD)
        self.assertEqual(
            snapshot(out),
            {
                f"resources/_common/ai/{NAME}.ai": b"",
                f"resources/_common/ai/{NAME}.per": PER,
                f"resources/_common/xs/{NAME}.xs": XS,
            },
        )
        self.assertEqual(snapshot(sibling_mod), sibling_before)
        self.assertEqual(snapshot(sub_mod), sub_before)
        self.assertEqual(status_file.read_bytes(), b"[]")
        self.assertTrue(sibling_link.is_symlink())

        # verify is strictly read-only and returns local / mod
        before = snapshot(out)
        with (
            patch("tools.net_install.tempfile.mkdtemp", side_effect=AssertionError("write")),
            patch("tools.net_install.os.rename", side_effect=AssertionError("write")),
            patch("tools.net_install._write_file_excl", side_effect=AssertionError("write")),
            patch.object(Path, "home", side_effect=AssertionError("home")),
            patch("os.path.expanduser", side_effect=AssertionError("expanduser")),
        ):
            verified = verify(self.local, MOD, NAME, self.blob, self.digest)
        self.assertEqual(verified, out)
        self.assertEqual(snapshot(out), before)

    def test_mixed_case_and_relative_mods_local_parent_accepted(self) -> None:
        mixed_local = self.tmp / "profile" / "Mods" / "Local"
        mixed_local.mkdir(parents=True)
        out = install(mixed_local, MOD, NAME, self.blob, self.digest)
        self.assertEqual(out, mixed_local / MOD)
        self.assertEqual(verify(mixed_local, MOD, NAME, self.blob, self.digest), out)

        old_cwd = Path.cwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, old_cwd)
        rel_local = Path("mods") / "local"
        rel_out = install(rel_local, "RelMod", NAME, self.blob, self.digest)
        self.assertEqual(rel_out, rel_local / "RelMod")
        self.assertEqual(verify(rel_local, "RelMod", NAME, self.blob, self.digest), rel_out)

    def test_idempotent_install_and_game_info_json(self) -> None:
        out = install(self.local, MOD, NAME, self.blob, self.digest)
        xs_file = out / f"resources/_common/xs/{NAME}.xs"
        mtime_before = xs_file.stat().st_mtime_ns
        before = snapshot(out)

        with patch("tools.net_install.tempfile.mkdtemp", side_effect=AssertionError("staged")):
            out2 = install(self.local, MOD, NAME, self.blob, self.digest)
        self.assertEqual(out2, out)
        self.assertEqual(snapshot(out2), before)
        self.assertEqual(xs_file.stat().st_mtime_ns, mtime_before)

        # Simulate game-generated top-level info.json
        info = out / "info.json"
        info.write_bytes(b'{"Title":"synthetic"}')
        info_mtime = info.stat().st_mtime_ns
        before_with_info = snapshot(out)

        read_paths: list[Path] = []
        real_read = ni._read_regular_nofollow

        def spy_read(path: Path, max_size: int) -> bytes:
            read_paths.append(path)
            return real_read(path, max_size)

        with patch("tools.net_install._read_regular_nofollow", side_effect=spy_read):
            self.assertEqual(install(self.local, MOD, NAME, self.blob, self.digest), out)
            self.assertEqual(verify(self.local, MOD, NAME, self.blob, self.digest), out)

        self.assertNotIn(info, read_paths)
        self.assertEqual(len(read_paths), 6)  # 3 files * (install + verify)
        self.assertEqual(snapshot(out), before_with_info)
        self.assertEqual(info.stat().st_mtime_ns, info_mtime)

    def test_rejects_unsafe_or_misplaced_info_json_variants(self) -> None:
        target = self.tmp / "outside_info.json"
        target.write_bytes(b"{}")

        cases = [
            ("symlink", lambda r: (r / "info.json").symlink_to(target), ValueError, ValueError),
            ("directory", lambda r: (r / "info.json").mkdir(), FileExistsError, ValueError),
            ("nested_res", lambda r: (r / "resources/info.json").write_bytes(b"{}"), FileExistsError, ValueError),
            ("nested_ai", lambda r: (r / "resources/_common/ai/info.json").write_bytes(b"{}"), FileExistsError, ValueError),
            ("nested_xs", lambda r: (r / "resources/_common/xs/info.json").write_bytes(b"{}"), FileExistsError, ValueError),
            ("case_Info", lambda r: (r / "Info.json").write_bytes(b"{}"), FileExistsError, ValueError),
            ("case_JSON", lambda r: (r / "info.JSON").write_bytes(b"{}"), FileExistsError, ValueError),
            ("suffix", lambda r: (r / "info.json.bak").write_bytes(b"{}"), FileExistsError, ValueError),
            (
                "info_plus_extra",
                lambda r: ((r / "info.json").write_bytes(b"{}"), (r / "extra.txt").write_bytes(b"x")),
                FileExistsError,
                ValueError,
            ),
        ]
        for idx, (label, mutate, inst_exc, ver_exc) in enumerate(cases):
            with self.subTest(label=label):
                mod_name = f"InfoBad{idx}"
                blob, digest = make_bundle(f"Bot{idx}")
                out = install(self.local, mod_name, f"Bot{idx}", blob, digest)
                mutate(out)
                before = snapshot(out)
                with self.assertRaises(inst_exc):
                    install(self.local, mod_name, f"Bot{idx}", blob, digest)
                with self.assertRaises(ver_exc):
                    verify(self.local, mod_name, f"Bot{idx}", blob, digest)
                self.assertEqual(snapshot(out), before)

        # Platform-independent trailing space reported by scandir
        blob_sp, digest_sp = make_bundle("BotSp")
        out = install(self.local, "InfoTrail", "BotSp", blob_sp, digest_sp)
        info = out / "info.json"
        info.write_bytes(b"{}")
        spaced = out / "info.json "
        real_scandir = os.scandir
        real_lstat = os.lstat

        @contextlib.contextmanager
        def fake_scandir(path):
            with real_scandir(path) as entries:
                items = list(entries)
            if Path(path) == out:
                items = [
                    SimpleNamespace(name="info.json ") if e.name == "info.json" else e
                    for e in items
                ]
            yield items

        def fake_lstat(path, *args, **kwargs):
            if Path(path) == spaced:
                path = info
            return real_lstat(path, *args, **kwargs)

        with (
            patch("tools.net_install.os.scandir", side_effect=fake_scandir),
            patch("tools.net_install.os.lstat", side_effect=fake_lstat),
        ):
            with self.assertRaises(FileExistsError):
                install(self.local, "InfoTrail", "BotSp", blob_sp, digest_sp)
            with self.assertRaises(ValueError):
                verify(self.local, "InfoTrail", "BotSp", blob_sp, digest_sp)

    def test_sha256_checked_before_read_zip_and_archive_validation(self) -> None:
        wrong_digest = "0" * 64
        with patch("tools.xs_archive.read_zip", side_effect=AssertionError("must check sha first")):
            with self.assertRaises(ValueError):
                install(self.local, MOD, NAME, self.blob, wrong_digest)
            with self.assertRaises(ValueError):
                verify(self.local, MOD, NAME, self.blob, wrong_digest)

        bad_digests = [
            "",
            self.digest.upper(),
            self.digest[:-1],
            self.digest + "0",
            "g" * 64,
            " " + self.digest,
            self.digest + "\n",
        ]
        for bad in bad_digests:
            with self.subTest(digest=bad):
                with self.assertRaises(ValueError):
                    install(self.local, MOD, NAME, self.blob, bad)

        for bad_type in (None, 123, b"0" * 64):
            with self.subTest(digest_type=type(bad_type).__name__):
                with self.assertRaises(TypeError):
                    install(self.local, MOD, NAME, self.blob, bad_type)  # type: ignore[arg-type]

        for bad_blob in (bytearray(self.blob), memoryview(self.blob), "bytes", None):
            with self.subTest(blob_type=type(bad_blob).__name__):
                with self.assertRaises(TypeError):
                    install(self.local, MOD, NAME, bad_blob, self.digest)  # type: ignore[arg-type]

        # Oversized blob rejected before hashing
        big_blob = b"x" * (xs_archive.MAX_BLOB + 1)
        with patch("tools.net_install.hashlib.sha256", side_effect=AssertionError("hashed oversize")):
            with self.assertRaises(xs_archive.XsArchiveError):
                install(self.local, MOD, NAME, big_blob, "a" * 64)

        # Two-file native_zip (no .xs) rejected even with matching SHA-256
        two_file = native_zip.make_zip(NAME, b"", PER)
        two_sha = hashlib.sha256(two_file).hexdigest()
        with self.assertRaises(xs_archive.XsArchiveError):
            install(self.local, MOD, NAME, two_file, two_sha)

        # Deflated 3-file zip rejected even with matching SHA-256
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"resources/_common/ai/{NAME}.ai", b"")
            zf.writestr(f"resources/_common/ai/{NAME}.per", PER)
            zf.writestr(f"resources/_common/xs/{NAME}.xs", XS)
        deflated = buf.getvalue()
        with self.assertRaises(xs_archive.XsArchiveError):
            install(self.local, MOD, NAME, deflated, hashlib.sha256(deflated).hexdigest())

        # Trailing bytes rejected even with matching SHA-256
        trailed = self.blob + b"\x00"
        with self.assertRaises(xs_archive.XsArchiveError):
            install(self.local, MOD, NAME, trailed, hashlib.sha256(trailed).hexdigest())

        # Name mismatch with zip entries rejected
        with self.assertRaises(xs_archive.XsArchiveError):
            install(self.local, MOD, "OtherName", self.blob, self.digest)

        self.assertEqual(list(self.local.iterdir()), [])

    def test_per_include_validation_valid_and_invalid_cases(self) -> None:
        valid_pers = [
            ("minimal", f'(include "{NAME}.xs")\n'.encode("ascii")),
            ("ws_and_tabs", f'( include\t"{NAME}.xs" \r\n)\n'.encode("ascii")),
            ("bom", b"\xef\xbb\xbf" + f'(include "{NAME}.xs")\n'.encode("ascii")),
            (
                "comment_and_string_decoy",
                (
                    f'; (include "Other.xs")\n'
                    f'(include "{NAME}.xs")\n'
                    f'(defconst include 1)\n'
                    f'(defrule (true) => (chat-local-to-self "(include \\"Other.xs\\")"))\n'
                ).encode("ascii"),
            ),
            (
                "comment_between_head_and_arg",
                f'(include ; note\n "{NAME}.xs")\n'.encode("ascii"),
            ),
            (
                "utf8_comment_and_chat",
                (
                    f'; 中文注释 (include "Other.xs")\n'
                    f'(include "{NAME}.xs")\n'
                    f'(defrule (true) => (chat-local-to-self "测试"))\n'
                ).encode("utf-8"),
            ),
        ]
        for idx, (label, per_bytes) in enumerate(valid_pers):
            with self.subTest(valid=label):
                local_dir = self.tmp / f"ok_{idx}" / "mods" / "local"
                local_dir.mkdir(parents=True)
                blob, digest = make_bundle(NAME, per=per_bytes)
                out = install(local_dir, MOD, NAME, blob, digest)
                self.assertEqual(verify(local_dir, MOD, NAME, blob, digest), out)

        invalid_pers = [
            ("missing", b"(defrule (true) => (do-nothing))\n"),
            ("only_comment", f'; (include "{NAME}.xs")\n(defrule (true) => (do-nothing))\n'.encode("ascii")),
            (
                "only_string",
                f'(defrule (true) => (chat-local-to-self "(include \\"{NAME}.xs\\")"))\n'.encode("ascii"),
            ),
            ("duplicate_same", f'(include "{NAME}.xs")\n(include "{NAME}.xs")\n'.encode("ascii")),
            ("extra_other", f'(include "{NAME}.xs")\n(include "Other.xs")\n'.encode("ascii")),
            ("extra_upper_other", f'(include "{NAME}.xs")\n(INCLUDE "Other.xs")\n'.encode("ascii")),
            ("wrong_target", b'(include "Other.xs")\n'),
            ("upper_keyword", f'(INCLUDE "{NAME}.xs")\n'.encode("ascii")),
            ("lower_target", f'(include "{NAME.lower()}.xs")\n'.encode("ascii")),
            ("upper_ext", f'(include "{NAME}.XS")\n'.encode("ascii")),
            ("dot_slash", f'(include "./{NAME}.xs")\n'.encode("ascii")),
            ("subdir_path", f'(include "xs/{NAME}.xs")\n'.encode("ascii")),
            ("parent_path", f'(include "../{NAME}.xs")\n'.encode("ascii")),
            ("extra_arg", f'(include "{NAME}.xs" "x")\n'.encode("ascii")),
            ("no_arg", b"(include)\n"),
            ("unquoted_arg", f"(include {NAME}.xs)\n".encode("ascii")),
            ("nested_arg_list", f'(include ("{NAME}.xs"))\n'.encode("ascii")),
            ("no_space_after_include", f'(include"{NAME}.xs")\n'.encode("ascii")),
            ("nested_in_defrule", f'(defrule (true) => (include "{NAME}.xs"))\n'.encode("ascii")),
            ("double_wrapped", f'((include "{NAME}.xs"))\n'.encode("ascii")),
            ("unclosed_paren", f'(include "{NAME}.xs")\n(defrule (true)\n'.encode("ascii")),
            ("extra_rparen", f'(include "{NAME}.xs"))\n'.encode("ascii")),
            ("unclosed_string", f'(include "{NAME}.xs")\n(defrule (true) => (chat-local-to-self "oops))\n'.encode("ascii")),
        ]
        for label, per_bytes in invalid_pers:
            with self.subTest(invalid=label):
                blob, digest = make_bundle(NAME, per=per_bytes)
                with self.assertRaises(ValueError):
                    install(self.local, MOD, NAME, blob, digest)
                self.assertEqual(list(self.local.iterdir()), [])

    def test_parent_directory_constraint_and_safe_names(self) -> None:
        wrong_dirs = [
            self.tmp / "other" / "local",
            self.mods / "subscribed",
            self.tmp / "nested" / "mods" / "local" / "sub",
            self.mods,
        ]
        for bad_dir in wrong_dirs:
            bad_dir.mkdir(parents=True, exist_ok=True)
            with self.subTest(local=str(bad_dir)):
                with self.assertRaises(ValueError):
                    install(bad_dir, MOD, NAME, self.blob, self.digest)
                with self.assertRaises(ValueError):
                    verify(bad_dir, MOD, NAME, self.blob, self.digest)

        for bad_path in (Path("/"), Path("local"), self.mods / ".." / "mods" / "local"):
            with self.subTest(local=str(bad_path)):
                with self.assertRaises(ValueError):
                    install(bad_path, MOD, NAME, self.blob, self.digest)

        # Missing mods/local or missing mods
        with self.assertRaises(FileNotFoundError):
            install(self.tmp / "absent" / "mods" / "local", MOD, NAME, self.blob, self.digest)
        mods_only = self.tmp / "only_mods" / "mods"
        mods_only.mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):
            install(mods_only / "local", MOD, NAME, self.blob, self.digest)

        # File instead of directory at mods or mods/local
        file_local = self.tmp / "f1" / "mods" / "local"
        file_local.parent.mkdir(parents=True)
        file_local.write_bytes(b"x")
        with self.assertRaises(NotADirectoryError):
            install(file_local, MOD, NAME, self.blob, self.digest)

        file_mods = self.tmp / "f2" / "mods"
        file_mods.parent.mkdir(parents=True)
        file_mods.write_bytes(b"x")
        with self.assertRaises(NotADirectoryError):
            install(file_mods / "local", MOD, NAME, self.blob, self.digest)

        with self.assertRaises(TypeError):
            install(str(self.local), MOD, NAME, self.blob, self.digest)  # type: ignore[arg-type]

        bad_names = [
            "", ".", "..", "-flag", ".hidden", "a/b", r"a\b", "../escape",
            "bad name", "bad.name", "a:b", "mod\n", "mod\x00", "模组",
            "CON", "con", "PRN", "aux", "NUL", "COM1", "com9", "LPT1", "lpt9",
            "x" * (xs_archive.MAX_NAME + 1),
        ]
        for bad in bad_names:
            with self.subTest(bad_mod=bad):
                with self.assertRaises(ValueError):
                    install(self.local, bad, NAME, self.blob, self.digest)
            with self.subTest(bad_name=bad):
                with self.assertRaises(ValueError):
                    install(self.local, MOD, bad, self.blob, self.digest)

        for bad_type in (None, 123, b"AB"):
            with self.assertRaises(TypeError):
                install(self.local, bad_type, NAME, self.blob, self.digest)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                install(self.local, MOD, bad_type, self.blob, self.digest)  # type: ignore[arg-type]

        self.assertEqual(list(self.local.iterdir()), [])

        # Valid boundary names (leading underscore and max 64-char length)
        max_name = "a" * xs_archive.MAX_NAME
        for idx, (m_name, a_name) in enumerate((("_Mod_1", "_Bot_1"), (max_name, max_name))):
            with self.subTest(valid_pair=(m_name, a_name)):
                local_ok = self.tmp / f"valid_name_{idx}" / "mods" / "local"
                local_ok.mkdir(parents=True)
                b_ok, d_ok = make_bundle(a_name)
                out_ok = install(local_ok, m_name, a_name, b_ok, d_ok)
                self.assertEqual(verify(local_ok, m_name, a_name, b_ok, d_ok), out_ok)

    def test_detects_case_insensitive_conflicts_in_local_and_subscribed(self) -> None:
        conflict_paths = [
            f"local/OtherMod/resources/_common/ai/{NAME}.ai",
            f"local/OtherMod/Resources/_Common/AI/{NAME.lower()}.PER",
            f"local/OtherMod/Resources/_Common/XS/{NAME.upper()}.xs",
            f"local/Space Mod/resources/_common/xs/Ab-NeT.XS",
            # Subscribed mod with the exact same folder name as MOD must still conflict
            f"subscribed/{MOD}/resources/_common/ai/{NAME}.ai",
            f"subscribed/{MOD}/resources/_common/ai/{NAME.upper()}.per",
            f"subscribed/{MOD}/resources/_common/xs/{NAME.lower()}.XS",
            f"Subscribed/12345_Workshop/Resources/_Common/xs/{NAME}.xs",
        ]
        for idx, rel in enumerate(conflict_paths):
            with self.subTest(conflict=rel):
                mods_dir = self.tmp / f"c_{idx}" / "mods"
                local_dir = mods_dir / "local"
                local_dir.mkdir(parents=True)
                touch(mods_dir, rel, data=b"conflict")
                with self.assertRaises(FileExistsError):
                    install(local_dir, MOD, NAME, self.blob, self.digest)
                self.assertFalse((local_dir / MOD).exists())

                # Also verify catches conflicts that appear after installation
                mods_v = self.tmp / f"cv_{idx}" / "mods"
                local_v = mods_v / "local"
                local_v.mkdir(parents=True)
                install(local_v, MOD, NAME, self.blob, self.digest)
                touch(mods_v, rel, data=b"conflict")
                with self.assertRaises(FileExistsError):
                    verify(local_v, MOD, NAME, self.blob, self.digest)

        # Case-variant sibling mod folder in local conflicts with MOD itself
        (self.local / MOD.lower()).mkdir()
        with self.assertRaises(FileExistsError):
            install(self.local, MOD, NAME, self.blob, self.digest)
        with self.assertRaises(FileExistsError):
            verify(self.local, MOD, NAME, self.blob, self.digest)

    def test_ignores_non_conflicting_paths_and_scans_without_opening_other_files(self) -> None:
        touch(
            self.mods,
            f"local/Other/resources/_common/ai/{NAME}/sub.per",
            f"local/Other/resources/_common/ai/sub/{NAME}.ai",
            f"local/Other/resources/_common/xs/sub/{NAME}.xs",
            f"local/Other/resources/_common/ai/{NAME}.xs",
            f"local/Other/resources/_common/xs/{NAME}.per",
            f"local/Other/resources/_common/xs/{NAME}-2.xs",
            f"local/Other/{NAME}.xs",
            "subscribed",  # regular file named subscribed is ignored
        )
        # Directory named AB-Net.xs is not a file
        (self.local / f"Other/resources/_common/xs/{NAME}.xs").mkdir(parents=True)

        out = install(self.local, MOD, NAME, self.blob, self.digest)
        self.assertEqual(verify(self.local, MOD, NAME, self.blob, self.digest), out)

        # Unreadable conflicting file (chmod 000) is detected purely via metadata
        mods2 = self.tmp / "unreadable" / "mods"
        local2 = mods2 / "local"
        local2.mkdir(parents=True)
        secret = local2 / f"Other/resources/_common/xs/{NAME}.xs"
        touch(mods2, f"local/Other/resources/_common/xs/{NAME}.xs", data=b"secret")
        os.chmod(secret, 0o000)
        self.addCleanup(os.chmod, secret, 0o644)

        with (
            patch.object(builtins, "open", side_effect=AssertionError("must not open")),
            patch.object(io, "open", side_effect=AssertionError("must not open")),
        ):
            with self.assertRaises(FileExistsError):
                install(local2, MOD, NAME, self.blob, self.digest)

    def test_rejects_existing_different_content_missing_extra_and_no_overwrite(self) -> None:
        # verify fails cleanly when mod is not installed
        with self.assertRaises(FileNotFoundError):
            verify(self.local, MOD, NAME, self.blob, self.digest)
        self.assertEqual(list(self.local.iterdir()), [])

        out = install(self.local, MOD, NAME, self.blob, self.digest)

        def mutate_and_check(label: str, mutate) -> None:
            mods_dir = self.tmp / f"mut_{label}" / "mods"
            local_dir = mods_dir / "local"
            local_dir.mkdir(parents=True)
            mod_dir = install(local_dir, MOD, NAME, self.blob, self.digest)
            mutate(mod_dir)
            before = snapshot(mod_dir)
            with self.assertRaises(FileExistsError):
                install(local_dir, MOD, NAME, self.blob, self.digest)
            with self.assertRaises(ValueError):
                verify(local_dir, MOD, NAME, self.blob, self.digest)
            self.assertEqual(snapshot(mod_dir), before)

        mutate_and_check("diff_ai", lambda r: (r / f"resources/_common/ai/{NAME}.ai").write_bytes(b"x"))
        mutate_and_check("diff_per", lambda r: (r / f"resources/_common/ai/{NAME}.per").write_bytes(PER + b"\n"))
        mutate_and_check("diff_xs", lambda r: (r / f"resources/_common/xs/{NAME}.xs").write_bytes(XS + b"//x\n"))
        mutate_and_check("missing_xs", lambda r: (r / f"resources/_common/xs/{NAME}.xs").unlink())
        mutate_and_check("missing_per", lambda r: (r / f"resources/_common/ai/{NAME}.per").unlink())
        mutate_and_check("extra_file", lambda r: (r / "resources/_common/xs/extra.xs").write_bytes(b"//\n"))
        mutate_and_check("extra_dir", lambda r: (r / "resources/_common/xs/empty").mkdir())
        mutate_and_check(
            "inner_case",
            lambda r: (r / f"resources/_common/xs/{NAME}.xs").rename(
                r / f"resources/_common/xs/{NAME.lower()}.xs"
            ),
        )

        # Pre-existing empty mod dir: must not overwrite
        empty_local = self.tmp / "pre_empty" / "mods" / "local"
        empty_local.mkdir(parents=True)
        empty_mod = empty_local / "EmptyMod"
        empty_mod.mkdir()
        with self.assertRaises(FileExistsError):
            install(empty_local, "EmptyMod", NAME, self.blob, self.digest)
        with self.assertRaises(ValueError):
            verify(empty_local, "EmptyMod", NAME, self.blob, self.digest)
        self.assertEqual(snapshot(empty_mod), {})

        # Pre-existing regular file at mod path: must not overwrite
        file_local = self.tmp / "pre_file" / "mods" / "local"
        file_local.mkdir(parents=True)
        file_mod = file_local / "FileMod"
        file_mod.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            install(file_local, "FileMod", NAME, self.blob, self.digest)
        with self.assertRaises(NotADirectoryError):
            verify(file_local, "FileMod", NAME, self.blob, self.digest)
        self.assertEqual(file_mod.read_bytes(), b"keep")

        # Original installed mod still intact
        self.assertEqual(verify(self.local, MOD, NAME, self.blob, self.digest), out)

    def test_rejects_symlinks_and_reparse_points_and_never_follows_sibling_links(self) -> None:
        # Symlinked mods parent directory
        link_mods_root = self.tmp / "sym_mods_parent"
        link_mods_root.mkdir()
        (link_mods_root / "mods").symlink_to(self.mods, target_is_directory=True)
        with self.assertRaises(ValueError):
            install(link_mods_root / "mods" / "local", MOD, NAME, self.blob, self.digest)
        with self.assertRaises(ValueError):
            verify(link_mods_root / "mods" / "local", MOD, NAME, self.blob, self.digest)

        # Symlinked mods/local directory
        sym_local_mods = self.tmp / "sym_local" / "mods"
        sym_local_mods.mkdir(parents=True)
        (sym_local_mods / "local").symlink_to(self.local, target_is_directory=True)
        with self.assertRaises(ValueError):
            install(sym_local_mods / "local", MOD, NAME, self.blob, self.digest)
        with self.assertRaises(ValueError):
            verify(sym_local_mods / "local", MOD, NAME, self.blob, self.digest)

        # Broken symlink at local/mod
        broken_mod = self.local / "BrokenMod"
        broken_mod.symlink_to(self.tmp / "does_not_exist")
        with self.assertRaises(ValueError):
            install(self.local, "BrokenMod", NAME, self.blob, self.digest)
        with self.assertRaises(ValueError):
            verify(self.local, "BrokenMod", NAME, self.blob, self.digest)
        self.assertTrue(broken_mod.is_symlink())

        # Symlink at local/mod pointing to an otherwise identical mod outside
        outside_mods = self.tmp / "outside" / "mods" / "local"
        outside_mods.mkdir(parents=True)
        outside_mod = install(outside_mods, "Outside", NAME, self.blob, self.digest)
        sym_mod = self.local / "SymMod"
        sym_mod.symlink_to(outside_mod, target_is_directory=True)
        with self.assertRaises(ValueError):
            install(self.local, "SymMod", NAME, self.blob, self.digest)
        with self.assertRaises(ValueError):
            verify(self.local, "SymMod", NAME, self.blob, self.digest)

        # Symlinked .xs file inside an existing mod
        inner_mods = self.tmp / "inner_sym" / "mods" / "local"
        inner_mods.mkdir(parents=True)
        inner_mod = install(inner_mods, MOD, NAME, self.blob, self.digest)
        xs_path = inner_mod / f"resources/_common/xs/{NAME}.xs"
        xs_path.unlink()
        xs_path.symlink_to(outside_mod / f"resources/_common/xs/{NAME}.xs")
        with self.assertRaises(ValueError):
            install(inner_mods, MOD, NAME, self.blob, self.digest)
        with self.assertRaises(ValueError):
            verify(inner_mods, MOD, NAME, self.blob, self.digest)

        # Simulated NTFS reparse points (st_file_attributes and st_reparse_tag)
        rp_mods = self.tmp / "rp" / "mods" / "local"
        rp_mods.mkdir(parents=True)
        rp_mod = install(rp_mods, MOD, NAME, self.blob, self.digest)
        (rp_mod / "info.json").write_bytes(b"{}")

        real_lstat = os.lstat
        targets = [
            (rp_mods.parent, {"st_file_attributes": REPARSE}),
            (rp_mods, {"st_reparse_tag": 0xA0000003}),
            (rp_mod, {"st_file_attributes": REPARSE}),
            (rp_mod / "resources/_common/xs", {"st_file_attributes": REPARSE}),
            (rp_mod / f"resources/_common/xs/{NAME}.xs", {"st_reparse_tag": 0xA000000C}),
            (rp_mod / "info.json", {"st_file_attributes": REPARSE}),
        ]
        for target_path, attrs in targets:
            with self.subTest(reparse=str(target_path)):
                def fake_lstat(path, *args, _t=target_path, _a=attrs, **kwargs):
                    st = real_lstat(path, *args, **kwargs)
                    if Path(path) == _t:
                        return SimpleNamespace(st_mode=st.st_mode, **_a)
                    return st

                with patch("tools.net_install.os.lstat", side_effect=fake_lstat):
                    with self.assertRaises(ValueError):
                        install(rp_mods, MOD, NAME, self.blob, self.digest)
                    with self.assertRaises(ValueError):
                        verify(rp_mods, MOD, NAME, self.blob, self.digest)

        # Symlinks in subscribed and sibling mods are never followed
        ext = self.tmp / "ext_conflicts"
        touch(
            ext,
            f"sub/Other/resources/_common/xs/{NAME}.xs",
            f"mod/resources/_common/xs/{NAME}.xs",
            f"xs/{NAME}.xs",
        )
        s_mods = self.tmp / "safe_links" / "mods"
        s_local = s_mods / "local"
        s_local.mkdir(parents=True)
        (s_mods / "subscribed").symlink_to(ext / "sub", target_is_directory=True)
        (s_local / "LinkMod").symlink_to(ext / "mod", target_is_directory=True)
        (s_local / "LinkXs" / "resources" / "_common").mkdir(parents=True)
        (s_local / "LinkXs" / "resources" / "_common" / "xs").symlink_to(
            ext / "xs", target_is_directory=True
        )
        out = install(s_local, MOD, NAME, self.blob, self.digest)
        self.assertEqual(verify(s_local, MOD, NAME, self.blob, self.digest), out)

        # Simulated NTFS reparse points in subscribed / sibling mods are never followed
        rp_sib_mods = self.tmp / "rp_sib" / "mods"
        rp_sib_local = rp_sib_mods / "local"
        rp_sib_local.mkdir(parents=True)
        touch(
            rp_sib_mods,
            f"local/JunctionMod/resources/_common/xs/{NAME}.xs",
            f"local/RealMod/resources/_common/xs/{NAME}.xs",
            f"subscribed/SubMod/resources/_common/ai/{NAME}.per",
        )
        blocked = {
            rp_sib_mods / "subscribed",
            rp_sib_local / "JunctionMod",
            rp_sib_local / f"RealMod/resources/_common/xs/{NAME}.xs",
        }
        real_scandir = os.scandir

        class _EntryProxy:
            def __init__(self, entry: os.DirEntry[str]) -> None:
                self._entry = entry
                self.name = entry.name
                self.path = entry.path

            def stat(self, *, follow_symlinks: bool = True) -> object:
                if follow_symlinks:
                    raise AssertionError("must never follow symlinks")
                st = self._entry.stat(follow_symlinks=False)
                if Path(self.path) in blocked:
                    return SimpleNamespace(
                        st_mode=st.st_mode,
                        st_file_attributes=REPARSE,
                        st_reparse_tag=0xA0000003,
                    )
                return st

        class _ScanProxy:
            def __init__(self, path: Path) -> None:
                self._ctx = real_scandir(path)

            def __enter__(self) -> list[_EntryProxy]:
                return [_EntryProxy(e) for e in self._ctx.__enter__()]

            def __exit__(self, *exc: object) -> None:
                self._ctx.__exit__(*exc)

        with patch("tools.net_install.os.scandir", side_effect=_ScanProxy):
            out_rp = install(rp_sib_local, MOD, NAME, self.blob, self.digest)
            self.assertEqual(verify(rp_sib_local, MOD, NAME, self.blob, self.digest), out_rp)

    def test_atomic_staging_cleanup_on_failure_and_race(self) -> None:
        real_write = ni._write_file_excl
        for fail_on in (1, 2, 3):
            with self.subTest(fail_on=fail_on):
                mods_dir = self.tmp / f"fail_{fail_on}" / "mods" / "local"
                mods_dir.mkdir(parents=True)
                calls = 0

                def flaky_write(path: Path, data: bytes) -> None:
                    nonlocal calls
                    calls += 1
                    if calls == fail_on:
                        raise OSError("simulated disk error")
                    real_write(path, data)

                with patch("tools.net_install._write_file_excl", side_effect=flaky_write):
                    with self.assertRaises(OSError):
                        install(mods_dir, MOD, NAME, self.blob, self.digest)
                self.assertEqual(calls, fail_on)
                self.assertEqual(list(mods_dir.iterdir()), [])

        # Failure on os.rename leaves no partial mod or staging dir
        mods_ren = self.tmp / "fail_rename" / "mods" / "local"
        mods_ren.mkdir(parents=True)
        with patch("tools.net_install.os.rename", side_effect=OSError("rename failed")):
            with self.assertRaises(OSError):
                install(mods_ren, MOD, NAME, self.blob, self.digest)
        self.assertEqual(list(mods_ren.iterdir()), [])

        # Concurrent appearance of mod_root before rename raises FileExistsError without overwrite
        mods_race = self.tmp / "race" / "mods" / "local"
        mods_race.mkdir(parents=True)
        raced_file = mods_race / MOD
        write_count = 0

        def race_write(path: Path, data: bytes) -> None:
            nonlocal write_count
            write_count += 1
            real_write(path, data)
            if write_count == 3:
                raced_file.mkdir()
                (raced_file / "keep.txt").write_bytes(b"preexisting")

        with patch("tools.net_install._write_file_excl", side_effect=race_write):
            with self.assertRaises(FileExistsError):
                install(mods_race, MOD, NAME, self.blob, self.digest)
        self.assertEqual(sorted(p.name for p in mods_race.iterdir()), [MOD])
        self.assertEqual((raced_file / "keep.txt").read_bytes(), b"preexisting")


if __name__ == "__main__":
    unittest.main()
