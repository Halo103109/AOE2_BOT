"""Offline tests for standalone sim gitlink bundling and verification."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from zipfile import ZipFile

from tools import sim_bundle as sb

ROOT = Path(__file__).resolve().parents[1]
_GIT_STRIP = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_SUPER_PREFIX",
        "GIT_PREFIX",
    }
)


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_STRIP}
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
        env=env,
    )


def _git_out(repo: Path, *args: str) -> str:
    return _git(repo, *args).stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")


def _write_sim_files(sim_root: Path) -> None:
    (sim_root / "examples").mkdir(parents=True, exist_ok=True)
    (sim_root / "native").mkdir(parents=True, exist_ok=True)
    (sim_root / "__init__.py").write_text('"""Demo standalone sim."""\n', encoding="utf-8")
    (sim_root / "__main__.py").write_text(
        'import json\nprint(json.dumps({"ok": True, "mode": "demo"}))\n',
        encoding="utf-8",
    )
    (sim_root / "examples" / "sample.json").write_text('{"ok": true}\n', encoding="utf-8")
    (sim_root / "native" / ".gitignore").write_text("/target/\n/Cargo.lock\n", encoding="utf-8")
    (sim_root / "native" / "Cargo.toml").write_text(
        '[package]\nname = "demo"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )


def _create_sim_upstream(upstream: Path) -> tuple[str, str]:
    _init_repo(upstream)
    _write_sim_files(upstream)
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-q", "-m", "sim v1")
    commit = _git_out(upstream, "rev-parse", "HEAD")
    tree = _git_out(upstream, "rev-parse", "HEAD^{tree}")
    return commit, tree


def _write_source_meta(
    parent: Path,
    package_commit: str,
    sim_tree: str,
    extra: dict[str, object] | None = None,
) -> None:
    meta: dict[str, object] = {
        "schema": "sim.source.v1",
        "package_commit": package_commit,
        "sim_tree": sim_tree,
    }
    if extra:
        meta.update(extra)
    meta_path = parent / sb.SOURCE_META_PATH
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _create_parent_with_submodule(
    base: Path,
    *,
    commit_meta: bool = True,
    meta_commit: str | None = None,
    meta_tree: str | None = None,
) -> tuple[Path, Path, str, str, str]:
    upstream = base / "sim-upstream"
    sim_commit, sim_tree = _create_sim_upstream(upstream)

    parent = base / "parent"
    _init_repo(parent)
    (parent / "README.md").write_text("parent repo\n", encoding="utf-8")
    _git(parent, "add", "README.md")
    _git(parent, "commit", "-q", "-m", "parent init")

    _git(parent, "-c", "protocol.file.allow=always", "submodule", "-q", "add", str(upstream), "sim")
    if commit_meta:
        _write_source_meta(
            parent,
            package_commit=sim_commit if meta_commit is None else meta_commit,
            sim_tree=sim_tree if meta_tree is None else meta_tree,
        )
        _git(parent, "add", sb.SOURCE_META_PATH)
    _git(parent, "commit", "-q", "-m", "add sim gitlink")
    parent_commit = _git_out(parent, "rev-parse", "HEAD")
    return parent, upstream, parent_commit, sim_commit, sim_tree


def _clone_parent(
    parent: Path,
    dst: Path,
    *,
    recurse: bool,
) -> Path:
    args = ["-c", "protocol.file.allow=always", "clone", "-q"]
    if recurse:
        args.append("--recurse-submodules")
    args.extend([str(parent), str(dst)])
    env = {k: v for k, v in os.environ.items() if k not in _GIT_STRIP}
    subprocess.run(["git", *args], capture_output=True, text=True, check=True, env=env)
    _git(dst, "config", "user.name", "Test User")
    _git(dst, "config", "user.email", "test@example.com")
    if recurse and (dst / "sim" / ".git").exists():
        _git(dst / "sim", "config", "user.name", "Test User")
        _git(dst / "sim", "config", "user.email", "test@example.com")
    return dst


class SimBundleGitlinkNormalTests(unittest.TestCase):
    def test_gitlink_bundle_reproducible_compatible_and_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, _upstream, parent_commit, sim_commit, _sim_tree = _create_parent_with_submodule(
                base
            )
            cloned = _clone_parent(parent, base / "cloned", recurse=True)
            self.assertEqual(_git_out(cloned / "sim", "rev-parse", "HEAD"), sim_commit)
            self.assertTrue((cloned / "sim" / ".git").is_file())

            out1 = base / "bundle1.zip"
            out2 = base / "bundle2.zip"
            r1 = sb.build_bundle(out1, root=cloned)
            r2 = sb.build_bundle(out2, root=cloned)

            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            self.assertEqual(r1, r2)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["format"], sb.FORMAT)
            self.assertEqual(r1["commit"], parent_commit)
            self.assertFalse(r1["tracked_changes"])
            self.assertEqual(r1["files"], 5)
            self.assertEqual(sb.check_bundle(out1, root=cloned), r1)

            # Build an ordinary sim/ repo with identical files to verify package compatibility.
            plain = base / "plain"
            _init_repo(plain)
            _write_sim_files(plain / "sim")
            (plain / "README.md").write_text("plain repo\n", encoding="utf-8")
            _git(plain, "add", "sim", "README.md")
            _git(plain, "commit", "-q", "-m", "plain sim")
            out_plain = base / "plain.zip"
            sb.build_bundle(out_plain, root=plain)

            with ZipFile(out1, "r") as z_link, ZipFile(out_plain, "r") as z_plain:
                link_infos = z_link.infolist()
                plain_infos = z_plain.infolist()
                link_names = [info.filename for info in link_infos]
                plain_names = [info.filename for info in plain_infos]
                self.assertEqual(link_names, plain_names)
                self.assertEqual(link_names[0], sb.MANIFEST)
                self.assertNotIn("sim/.git", link_names)
                self.assertNotIn(".gitmodules", link_names)
                self.assertNotIn(sb.SOURCE_META_PATH, link_names)
                self.assertNotIn("README.md", link_names)

                for info in link_infos:
                    self.assertEqual(info.date_time, sb.FIXED_TIME)
                    self.assertEqual(info.external_attr, sb.FIXED_MODE)

                link_manifest = json.loads(z_link.read(sb.MANIFEST).decode("utf-8"))
                plain_manifest = json.loads(z_plain.read(sb.MANIFEST).decode("utf-8"))
                self.assertEqual(set(link_manifest), {"format", "source", "files"})
                self.assertEqual(set(link_manifest["source"]), {"commit", "tracked_changes"})
                self.assertEqual(link_manifest["format"], sb.FORMAT)
                self.assertEqual(link_manifest["files"], plain_manifest["files"])
                self.assertNotIn(str(base), z_link.read(sb.MANIFEST).decode("utf-8"))
                for name in link_names[1:]:
                    self.assertEqual(z_link.read(name), z_plain.read(name))

            # Unpacked ZIP runs standalone without parent repo or .git.
            unpack_dir = base / "unpacked"
            with ZipFile(out1, "r") as zf:
                zf.extractall(unpack_dir)
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
            proc = subprocess.run(
                [sys.executable, "-E", "-S", "-B", "-m", "sim"],
                cwd=unpack_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout), {"ok": True, "mode": "demo"})

    def test_allows_standard_ignored_caches_and_outside_changes_without_packing_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, _upstream, _parent_commit, _sim_commit, _sim_tree = (
                _create_parent_with_submodule(base)
            )
            clean_zip = base / "clean.zip"
            clean_result = sb.build_bundle(clean_zip, root=parent)

            # Standard Python/test/Rust caches inside sim + changes outside sim.
            (parent / "sim" / "__pycache__").mkdir()
            (parent / "sim" / "__pycache__" / "demo.cpython-311.pyc").write_bytes(b"\x00\x01")
            (parent / "sim" / "examples" / "__pycache__").mkdir()
            (parent / "sim" / "examples" / "__pycache__" / "x.pyc").write_bytes(b"\x00\x02")
            (parent / "sim" / "loose.pyc").write_bytes(b"\x00\x03")
            (parent / "sim" / ".pytest_cache").mkdir()
            (parent / "sim" / ".pytest_cache" / "README.md").write_text("cache\n", encoding="utf-8")
            (parent / "sim" / "native" / "target" / "debug").mkdir(parents=True)
            (parent / "sim" / "native" / "target" / "debug" / "lib.so").write_bytes(b"\x7fELF")
            (parent / "sim" / "native" / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
            (parent / "README.md").write_text("modified outside sim\n", encoding="utf-8")
            (parent / "parent_untracked.txt").write_text("ignored outside\n", encoding="utf-8")

            cached_zip = base / "cached.zip"
            cached_result = sb.build_bundle(cached_zip, root=parent)
            self.assertEqual(cached_result, clean_result)
            self.assertEqual(cached_zip.read_bytes(), clean_zip.read_bytes())
            self.assertEqual(sb.check_bundle(clean_zip, root=parent), clean_result)

    def test_cli_build_and_check_with_gitlink_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, _upstream, parent_commit, _sim_commit, _sim_tree = (
                _create_parent_with_submodule(base)
            )
            archive = base / "cli-link.zip"
            build_proc = subprocess.run(
                [
                    sys.executable,
                    "-E",
                    "-S",
                    "-B",
                    "-m",
                    "tools.sim_bundle",
                    "--root",
                    str(parent),
                    "--output",
                    str(archive),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(build_proc.returncode, 0, build_proc.stderr)
            built = json.loads(build_proc.stdout)
            self.assertTrue(built["ok"])
            self.assertEqual(built["commit"], parent_commit)

            check_proc = subprocess.run(
                [
                    sys.executable,
                    "-E",
                    "-S",
                    "-B",
                    "-m",
                    "tools.sim_bundle",
                    "--root",
                    str(parent),
                    "--check",
                    str(archive),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(check_proc.returncode, 0, check_proc.stderr)
            self.assertEqual(json.loads(check_proc.stdout), built)

    def test_gitlink_with_standalone_dotgit_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            upstream = base / "sim-upstream"
            sim_commit, sim_tree = _create_sim_upstream(upstream)

            parent = base / "parent"
            _init_repo(parent)
            _git(parent, "commit", "-q", "--allow-empty", "-m", "root")
            _clone_parent(upstream, parent / "sim", recurse=False)
            self.assertTrue((parent / "sim" / ".git").is_dir())
            _git(parent, "update-index", "--add", "--cacheinfo", f"160000,{sim_commit},sim")
            _write_source_meta(parent, sim_commit, sim_tree)
            _git(parent, "add", sb.SOURCE_META_PATH)
            _git(parent, "commit", "-q", "-m", "pin gitlink")

            archive = base / "direct.zip"
            built = sb.build_bundle(archive, root=parent)
            self.assertEqual(built["files"], 5)
            self.assertEqual(sb.check_bundle(archive, root=parent), built)


class SimBundleGitlinkUninitializedAndVersionTests(unittest.TestCase):
    def test_rejects_uninitialized_submodule_then_accepts_after_local_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, _upstream, _parent_commit, _sim_commit, _sim_tree = (
                _create_parent_with_submodule(base)
            )
            uninit = _clone_parent(parent, base / "uninit", recurse=False)
            self.assertTrue((uninit / "sim").is_dir())
            self.assertFalse((uninit / "sim" / ".git").exists())

            with self.assertRaisesRegex(sb.BundleError, "not initialized"):
                sb.build_bundle(base / "fail.zip", root=uninit)

            _git(uninit, "-c", "protocol.file.allow=always", "submodule", "-q", "update", "--init")
            archive = base / "ok.zip"
            built = sb.build_bundle(archive, root=uninit)
            self.assertTrue(built["ok"])
            self.assertEqual(sb.check_bundle(archive, root=uninit), built)

    def test_rejects_missing_non_dir_symlink_and_unborn_sim(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, upstream, _parent_commit, _sim_commit, _sim_tree = (
                _create_parent_with_submodule(base)
            )
            sim_dir = parent / "sim"

            # 1. Missing sim directory.
            shutil.rmtree(sim_dir)
            with self.assertRaisesRegex(sb.BundleError, "missing|uninitialized"):
                sb.build_bundle(base / "missing.zip", root=parent)

            # 2. sim replaced by regular file.
            sim_dir.write_text("not a dir\n", encoding="utf-8")
            with self.assertRaisesRegex(sb.BundleError, "not a directory"):
                sb.build_bundle(base / "file.zip", root=parent)
            sim_dir.unlink()

            # 3. sim replaced by symlink to valid repo.
            sim_dir.symlink_to(upstream)
            with self.assertRaisesRegex(sb.BundleError, "symlink"):
                sb.build_bundle(base / "sym.zip", root=parent)
            sim_dir.unlink()

            # 4. sim/.git replaced by symlink.
            _clone_parent(upstream, sim_dir, recurse=False)
            moved_git = base / "moved-git"
            shutil.move(str(sim_dir / ".git"), str(moved_git))
            (sim_dir / ".git").symlink_to(moved_git)
            with self.assertRaisesRegex(sb.BundleError, "symlink"):
                sb.build_bundle(base / "sym-git.zip", root=parent)

            # 5. sim/.git pointing to parent .git.
            (sim_dir / ".git").unlink()
            (sim_dir / ".git").write_text("gitdir: ../.git\n", encoding="utf-8")
            with self.assertRaises(sb.BundleError):
                sb.build_bundle(base / "parent-git.zip", root=parent)

            # 6. Unborn git repository at sim.
            shutil.rmtree(sim_dir)
            _init_repo(sim_dir)
            with self.assertRaises(sb.BundleError):
                sb.build_bundle(base / "unborn.zip", root=parent)

    def test_rejects_missing_or_invalid_head_simulator_source_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, _upstream, _parent_commit, sim_commit, sim_tree = (
                _create_parent_with_submodule(base, commit_meta=False)
            )
            # Writing only in worktree (not committed in HEAD) must still be rejected.
            _write_source_meta(parent, sim_commit, sim_tree)
            with self.assertRaisesRegex(sb.BundleError, "HEAD:experiments/simulator-source.json"):
                sb.build_bundle(base / "no-head-meta.zip", root=parent)

            # Duplicate JSON key in HEAD:experiments/simulator-source.json.
            bad_json = (
                f'{{"package_commit": "{sim_commit}", "package_commit": "{sim_commit}", '
                f'"sim_tree": "{sim_tree}"}}\n'
            )
            (parent / sb.SOURCE_META_PATH).write_text(bad_json, encoding="utf-8")
            _git(parent, "add", sb.SOURCE_META_PATH)
            _git(parent, "commit", "-q", "-m", "dup key meta")
            with self.assertRaisesRegex(sb.BundleError, "duplicate JSON key"):
                sb.build_bundle(base / "dup-meta.zip", root=parent)

            # Invalid sim_tree format.
            (parent / sb.SOURCE_META_PATH).write_text(
                json.dumps({"package_commit": sim_commit, "sim_tree": "not-a-sha"}) + "\n",
                encoding="utf-8",
            )
            _git(parent, "add", sb.SOURCE_META_PATH)
            _git(parent, "commit", "-q", "-m", "bad tree format")
            with self.assertRaisesRegex(sb.BundleError, "invalid sim_tree"):
                sb.build_bundle(base / "bad-tree-fmt.zip", root=parent)

            # Symlink at HEAD:experiments/simulator-source.json.
            real_meta = parent / "experiments" / "real-meta.json"
            real_meta.write_text(
                json.dumps({"package_commit": sim_commit, "sim_tree": sim_tree}) + "\n",
                encoding="utf-8",
            )
            (parent / sb.SOURCE_META_PATH).unlink()
            (parent / sb.SOURCE_META_PATH).symlink_to("real-meta.json")
            _git(parent, "add", "experiments/real-meta.json", sb.SOURCE_META_PATH)
            _git(parent, "commit", "-q", "-m", "symlink meta")
            with self.assertRaisesRegex(sb.BundleError, "symlink"):
                sb.build_bundle(base / "sym-meta.zip", root=parent)

    def test_rejects_commit_index_meta_and_tree_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, upstream, _parent_commit, sim_commit_v1, sim_tree_v1 = (
                _create_parent_with_submodule(base)
            )
            good_zip = base / "good.zip"
            sb.build_bundle(good_zip, root=parent)

            # Advance upstream sim to v2 (different tree) and v1_same_tree (same tree, new commit).
            (upstream / "__init__.py").write_text('"""Demo v2."""\n', encoding="utf-8")
            _git(upstream, "add", "__init__.py")
            _git(upstream, "commit", "-q", "-m", "sim v2")
            sim_commit_v2 = _git_out(upstream, "rev-parse", "HEAD")

            _git(upstream, "checkout", "-q", "-b", "same-tree", sim_commit_v1)
            _git(upstream, "commit", "-q", "--allow-empty", "-m", "same tree different commit")
            sim_commit_same_tree = _git_out(upstream, "rev-parse", "HEAD")
            self.assertEqual(_git_out(upstream, "rev-parse", "HEAD^{tree}"), sim_tree_v1)

            # 1. sim HEAD != HEAD:sim (same tree, different commit).
            _git(parent / "sim", "fetch", "-q", str(upstream), "same-tree")
            _git(parent / "sim", "checkout", "-q", sim_commit_same_tree)
            with self.assertRaisesRegex(sb.BundleError, "HEAD"):
                sb.build_bundle(base / "same-tree-mismatch.zip", root=parent)

            # 2. sim HEAD != HEAD:sim (v2), and staged index != HEAD:sim.
            _git(parent / "sim", "fetch", "-q", str(upstream), "master:refs/remotes/local/v2", check=False)
            _git(parent / "sim", "fetch", "-q", str(upstream), sim_commit_v2)
            _git(parent / "sim", "checkout", "-q", sim_commit_v2)
            with self.assertRaisesRegex(sb.BundleError, "HEAD"):
                sb.build_bundle(base / "v2-head-mismatch.zip", root=parent)
            _git(parent, "add", "sim")
            with self.assertRaisesRegex(sb.BundleError, "does not match index"):
                sb.build_bundle(base / "v2-index-mismatch.zip", root=parent)

            # Reset parent index and sim back to v1.
            _git(parent, "reset", "-q", "HEAD", "--", "sim")
            _git(parent / "sim", "checkout", "-q", sim_commit_v1)
            sb.check_bundle(good_zip, root=parent)

            # 3. HEAD:experiments/simulator-source.json package_commit mismatch
            #    (even if working tree file was edited back to v1).
            _write_source_meta(parent, sim_commit_v2, sim_tree_v1)
            _git(parent, "add", sb.SOURCE_META_PATH)
            _git(parent, "commit", "-q", "-m", "wrong package_commit")
            _write_source_meta(parent, sim_commit_v1, sim_tree_v1)
            with self.assertRaisesRegex(sb.BundleError, "package_commit"):
                sb.build_bundle(base / "bad-pkg-commit.zip", root=parent)

            # 4. HEAD:experiments/simulator-source.json sim_tree mismatch.
            wrong_tree = "0" * 40
            _write_source_meta(parent, sim_commit_v1, wrong_tree)
            _git(parent, "add", sb.SOURCE_META_PATH)
            _git(parent, "commit", "-q", "-m", "wrong sim_tree")
            with self.assertRaisesRegex(sb.BundleError, "sim_tree"):
                sb.build_bundle(base / "bad-sim-tree.zip", root=parent)

            # 5. Restore valid meta at a new parent HEAD -> old bundle fails commit check.
            _write_source_meta(parent, sim_commit_v1, sim_tree_v1)
            _git(parent, "add", sb.SOURCE_META_PATH)
            _git(parent, "commit", "-q", "-m", "restore valid meta")
            with self.assertRaisesRegex(sb.BundleError, "commit mismatch"):
                sb.check_bundle(good_zip, root=parent)
            fresh_zip = base / "fresh.zip"
            sb.build_bundle(fresh_zip, root=parent)
            sb.check_bundle(fresh_zip, root=parent)

    def test_rejects_head_non_gitlink_when_index_stages_gitlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            upstream = base / "sim-upstream"
            sim_commit, sim_tree = _create_sim_upstream(upstream)

            parent = base / "parent"
            _init_repo(parent)
            _write_sim_files(parent / "sim")
            _write_source_meta(parent, sim_commit, sim_tree)
            _git(parent, "add", "sim", sb.SOURCE_META_PATH)
            _git(parent, "commit", "-q", "-m", "ordinary sim in HEAD")

            # Replace ordinary sim/ in index with gitlink without committing.
            _git(parent, "rm", "-q", "-r", "sim")
            _clone_parent(upstream, parent / "sim", recurse=False)
            _git(parent, "update-index", "--add", "--cacheinfo", f"160000,{sim_commit},sim")
            with self.assertRaisesRegex(sb.BundleError, "HEAD:sim is not a gitlink"):
                sb.build_bundle(base / "staged-link.zip", root=parent)


class SimBundleGitlinkSafetyAndRejectionTests(unittest.TestCase):
    def test_rejects_changes_missing_and_untracked_files_inside_sim(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, _upstream, _parent_commit, _sim_commit, _sim_tree = (
                _create_parent_with_submodule(base)
            )
            sim_dir = parent / "sim"
            good_zip = base / "good.zip"
            sb.build_bundle(good_zip, root=parent)

            # 1. Unstaged tracked modification.
            (sim_dir / "__init__.py").write_text('"""Edited."""\n', encoding="utf-8")
            with self.assertRaisesRegex(sb.BundleError, "uncommitted changes"):
                sb.build_bundle(base / "dirty1.zip", root=parent)
            with self.assertRaisesRegex(sb.BundleError, "uncommitted changes"):
                sb.check_bundle(good_zip, root=parent)

            # 2. Staged modification.
            _git(sim_dir, "add", "__init__.py")
            with self.assertRaisesRegex(sb.BundleError, "uncommitted changes"):
                sb.build_bundle(base / "dirty2.zip", root=parent)
            _git(sim_dir, "reset", "-q", "--hard", "HEAD")

            # 3. Staged new file.
            (sim_dir / "added.py").write_text("x = 1\n", encoding="utf-8")
            _git(sim_dir, "add", "added.py")
            with self.assertRaisesRegex(sb.BundleError, "uncommitted changes"):
                sb.build_bundle(base / "staged-add.zip", root=parent)
            _git(sim_dir, "rm", "-q", "-f", "added.py")

            # 4. Staged deletion.
            _git(sim_dir, "rm", "-q", "examples/sample.json")
            with self.assertRaisesRegex(sb.BundleError, "missing|deleted"):
                sb.build_bundle(base / "staged-del.zip", root=parent)
            _git(sim_dir, "reset", "-q", "--hard", "HEAD")

            # 5. Missing tracked file on disk (unstaged).
            (sim_dir / "examples" / "sample.json").unlink()
            with self.assertRaisesRegex(sb.BundleError, "missing"):
                sb.build_bundle(base / "missing-file.zip", root=parent)
            _git(sim_dir, "checkout", "-q", "--", "examples/sample.json")

            # 6. Untracked strange files (code, data, root .gitignore).
            for name in ("stranger.py", "examples/extra.json", ".gitignore"):
                with self.subTest(untracked=name):
                    path = sim_dir / name
                    path.write_text("stranger\n", encoding="utf-8")
                    try:
                        with self.assertRaisesRegex(sb.BundleError, "untracked"):
                            sb.build_bundle(base / f"untracked-{path.name}.zip", root=parent)
                    finally:
                        path.unlink()

            # 7. Untracked nested git repository.
            nested = sim_dir / "nested_repo"
            _init_repo(nested)
            with self.assertRaisesRegex(sb.BundleError, "nested repository|untracked"):
                sb.build_bundle(base / "untracked-nested.zip", root=parent)
            shutil.rmtree(nested)

            sb.check_bundle(good_zip, root=parent)

    def test_rejects_symlinks_inside_sim_and_in_cache_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, _upstream, _parent_commit, _sim_commit, _sim_tree = (
                _create_parent_with_submodule(base)
            )
            sim_dir = parent / "sim"

            # 1. Tracked file replaced by symlink.
            target = sim_dir / "__init__.py"
            target.unlink()
            target.symlink_to(parent / "README.md")
            with self.assertRaisesRegex(sb.BundleError, "symlink"):
                sb.build_bundle(base / "sym1.zip", root=parent)
            target.unlink()
            _git(sim_dir, "checkout", "-q", "--", "__init__.py")

            # 2. Subdirectory replaced by symlink escaping sim.
            outside = base / "outside"
            outside.mkdir()
            (outside / "sample.json").write_text('{"ok": true}\n', encoding="utf-8")
            shutil.rmtree(sim_dir / "examples")
            (sim_dir / "examples").symlink_to(outside)
            with self.assertRaisesRegex(sb.BundleError, "symlink"):
                sb.build_bundle(base / "sym2.zip", root=parent)
            (sim_dir / "examples").unlink()
            _git(sim_dir, "checkout", "-q", "--", "examples/sample.json")

            # 3. Untracked symlink inside __pycache__.
            cache_dir = sim_dir / "__pycache__"
            cache_dir.mkdir()
            (cache_dir / "evil.pyc").symlink_to(parent / "README.md")
            with self.assertRaisesRegex(sb.BundleError, "symlink"):
                sb.build_bundle(base / "sym3.zip", root=parent)
            shutil.rmtree(cache_dir)

            # 4. __pycache__ itself is a symlink.
            ext_cache = base / "ext-cache"
            ext_cache.mkdir()
            (ext_cache / "a.pyc").write_bytes(b"\x00")
            cache_dir.symlink_to(ext_cache)
            with self.assertRaisesRegex(sb.BundleError, "symlink"):
                sb.build_bundle(base / "sym4.zip", root=parent)
            cache_dir.unlink()

    def test_rejects_tracked_symlink_nested_gitlink_and_disallowed_file_committed_in_sim(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. Committed symlink inside sim.
            up_sym = base / "up-sym"
            _create_sim_upstream(up_sym)
            (up_sym / "link.py").symlink_to("__init__.py")
            _git(up_sym, "add", "link.py")
            _git(up_sym, "commit", "-q", "-m", "add symlink")
            sym_commit = _git_out(up_sym, "rev-parse", "HEAD")
            sym_tree = _git_out(up_sym, "rev-parse", "HEAD^{tree}")

            p_sym = base / "p-sym"
            _init_repo(p_sym)
            _git(p_sym, "commit", "-q", "--allow-empty", "-m", "init")
            _git(p_sym, "-c", "protocol.file.allow=always", "submodule", "-q", "add", str(up_sym), "sim")
            _write_source_meta(p_sym, sym_commit, sym_tree)
            _git(p_sym, "add", sb.SOURCE_META_PATH)
            _git(p_sym, "commit", "-q", "-m", "pin sym")
            with self.assertRaisesRegex(sb.BundleError, "symlink"):
                sb.build_bundle(base / "committed-sym.zip", root=p_sym)

            # 2. Committed nested gitlink inside sim.
            inner = base / "inner"
            _init_repo(inner)
            (inner / "a.py").write_text("a = 1\n", encoding="utf-8")
            _git(inner, "add", "a.py")
            _git(inner, "commit", "-q", "-m", "inner")

            up_nested = base / "up-nested"
            _create_sim_upstream(up_nested)
            _git(
                up_nested,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "-q",
                "add",
                str(inner),
                "sub",
            )
            _git(up_nested, "commit", "-q", "-m", "add nested gitlink")
            nested_commit = _git_out(up_nested, "rev-parse", "HEAD")
            nested_tree = _git_out(up_nested, "rev-parse", "HEAD^{tree}")

            p_nested = base / "p-nested"
            _init_repo(p_nested)
            _git(p_nested, "commit", "-q", "--allow-empty", "-m", "init")
            _git(
                p_nested,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "-q",
                "add",
                str(up_nested),
                "sim",
            )
            _write_source_meta(p_nested, nested_commit, nested_tree)
            _git(p_nested, "add", sb.SOURCE_META_PATH)
            _git(p_nested, "commit", "-q", "-m", "pin nested")
            with self.assertRaisesRegex(sb.BundleError, "nested gitlink"):
                sb.build_bundle(base / "nested-gitlink.zip", root=p_nested)

            # 3. Disallowed secret file committed inside sim.
            up_secret = base / "up-secret"
            _create_sim_upstream(up_secret)
            (up_secret / ".env").write_text("SECRET=1\n", encoding="utf-8")
            _git(up_secret, "add", ".env")
            _git(up_secret, "commit", "-q", "-m", "add secret")
            sec_commit = _git_out(up_secret, "rev-parse", "HEAD")
            sec_tree = _git_out(up_secret, "rev-parse", "HEAD^{tree}")

            p_sec = base / "p-sec"
            _init_repo(p_sec)
            _git(p_sec, "commit", "-q", "--allow-empty", "-m", "init")
            _git(
                p_sec,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "-q",
                "add",
                str(up_secret),
                "sim",
            )
            _write_source_meta(p_sec, sec_commit, sec_tree)
            _git(p_sec, "add", sb.SOURCE_META_PATH)
            _git(p_sec, "commit", "-q", "-m", "pin sec")
            with self.assertRaisesRegex(sb.BundleError, "forbidden"):
                sb.build_bundle(base / "secret.zip", root=p_sec)

    def test_rejects_unmerged_parent_gitlink_and_unmerged_sim_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, upstream, _parent_commit, sim_commit_v1, sim_tree_v1 = (
                _create_parent_with_submodule(base)
            )
            default_branch = _git_out(upstream, "rev-parse", "--abbrev-ref", "HEAD")

            # Create two divergent commits in upstream sim.
            _git(upstream, "checkout", "-q", "-b", "branch-a", sim_commit_v1)
            (upstream / "__init__.py").write_text('"""A."""\n', encoding="utf-8")
            _git(upstream, "add", "__init__.py")
            _git(upstream, "commit", "-q", "-m", "a")
            commit_a = _git_out(upstream, "rev-parse", "HEAD")
            tree_a = _git_out(upstream, "rev-parse", "HEAD^{tree}")

            _git(upstream, "checkout", "-q", "-b", "branch-b", sim_commit_v1)
            (upstream / "__init__.py").write_text('"""B."""\n', encoding="utf-8")
            _git(upstream, "add", "__init__.py")
            _git(upstream, "commit", "-q", "-m", "b")
            commit_b = _git_out(upstream, "rev-parse", "HEAD")
            tree_b = _git_out(upstream, "rev-parse", "HEAD^{tree}")
            _git(upstream, "checkout", "-q", default_branch)

            # 1. Unmerged file inside sim repository.
            sim_conflict_parent = _clone_parent(parent, base / "sim-conflict", recurse=True)
            _git(sim_conflict_parent / "sim", "fetch", "-q", str(upstream), "branch-a", "branch-b")
            _git(sim_conflict_parent / "sim", "checkout", "-q", commit_a)
            _write_source_meta(sim_conflict_parent, commit_a, tree_a)
            _git(sim_conflict_parent, "add", "sim", sb.SOURCE_META_PATH)
            _git(sim_conflict_parent, "commit", "-q", "-m", "pin a")
            merge_proc = _git(sim_conflict_parent / "sim", "merge", commit_b, check=False)
            self.assertEqual(merge_proc.returncode, 1, merge_proc.stderr)
            self.assertTrue(_git_out(sim_conflict_parent / "sim", "ls-files", "-u"))
            with self.assertRaisesRegex(sb.BundleError, "unmerged"):
                sb.build_bundle(base / "sim-unmerged.zip", root=sim_conflict_parent)

            # 2. Unmerged gitlink entry in parent repository.
            p_conflict = _clone_parent(parent, base / "parent-conflict", recurse=True)
            p_default = _git_out(p_conflict, "rev-parse", "--abbrev-ref", "HEAD")
            _git(p_conflict / "sim", "fetch", "-q", str(upstream), "branch-a", "branch-b")

            _git(p_conflict, "checkout", "-q", "-b", "side-a")
            _git(p_conflict / "sim", "checkout", "-q", commit_a)
            _write_source_meta(p_conflict, commit_a, tree_a)
            _git(p_conflict, "add", "sim", sb.SOURCE_META_PATH)
            _git(p_conflict, "commit", "-q", "-m", "side a")

            _git(p_conflict, "checkout", "-q", p_default)
            _git(p_conflict / "sim", "checkout", "-q", commit_b)
            _write_source_meta(p_conflict, commit_b, tree_b)
            _git(p_conflict, "add", "sim", sb.SOURCE_META_PATH)
            _git(p_conflict, "commit", "-q", "-m", "side b")

            parent_merge = _git(p_conflict, "merge", "side-a", check=False)
            self.assertEqual(parent_merge.returncode, 1, parent_merge.stderr)
            self.assertTrue(_git_out(p_conflict, "ls-files", "-u", "--", "sim"))
            with self.assertRaisesRegex(sb.BundleError, "unmerged"):
                sb.build_bundle(base / "parent-unmerged.zip", root=p_conflict)

            # Sanity check untouched sim_tree_v1 variable is valid.
            self.assertTrue(sb.HEX40_RE.fullmatch(sim_tree_v1))

    def test_rejects_other_gitlink_paths_under_sim(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            upstream = base / "sim-upstream"
            _create_sim_upstream(upstream)

            # Sole gitlink at sim/sub (path is not strictly "sim").
            parent_only = base / "parent-only-sub"
            _init_repo(parent_only)
            _git(parent_only, "commit", "-q", "--allow-empty", "-m", "init")
            _git(
                parent_only,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "-q",
                "add",
                str(upstream),
                "sim/sub",
            )
            _git(parent_only, "commit", "-q", "-m", "add sim/sub gitlink")
            with self.assertRaisesRegex(sb.BundleError, "gitlink"):
                sb.build_bundle(base / "sub-only.zip", root=parent_only)

            # Ordinary sim/ files plus a gitlink at sim/sub.
            (parent_only / "sim" / "__init__.py").write_text('"""mixed."""\n', encoding="utf-8")
            _git(parent_only, "add", "sim/__init__.py")
            _git(parent_only, "commit", "-q", "-m", "add ordinary file beside gitlink")
            with self.assertRaisesRegex(sb.BundleError, "gitlink"):
                sb.build_bundle(base / "sub-mixed.zip", root=parent_only)

    def test_rejects_path_escape_and_dotgit_from_sim_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, _upstream, _parent_commit, _sim_commit, _sim_tree = (
                _create_parent_with_submodule(base)
            )
            real_run_git = sb._run_git
            sim_dir = (parent / "sim").resolve()

            for bad_rel in ("../README.md", "/etc/passwd", ".git/config", "a\\b.py"):
                with self.subTest(bad_rel=bad_rel):
                    fake_oid = "a" * 40

                    def fake_run_git(root: Path, *args: str) -> bytes:
                        if Path(root).resolve() == sim_dir:
                            if args == ("ls-files", "-z"):
                                return f"{bad_rel}\x00".encode("utf-8")
                            if args == ("ls-files", "-s", "-z"):
                                return f"100644 {fake_oid} 0\t{bad_rel}\x00".encode("utf-8")
                        return real_run_git(root, *args)

                    with mock.patch.object(sb, "_run_git", side_effect=fake_run_git):
                        with self.assertRaises(sb.BundleError):
                            sb.collect_source(parent)


if __name__ == "__main__":
    unittest.main()
