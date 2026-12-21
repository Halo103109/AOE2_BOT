"""Safe local installer and read-only verifier for static AoE2 DE PER+XS mods.

Standard library only (Python 3.11+). Reuses ``tools.xs_archive.read_zip`` to
validate a pinned SHA-256 three-file archive (``.ai``, ``.per``, ``.xs``) whose
``.per`` contains exactly one top-level ``(include "<name>.xs")`` and no other
``include`` form. Installs atomically into an existing ``mods/local/<mod>``
directory without touching sibling mods, subscriptions, or game files.
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import unicodedata

from tools import xs_archive

AI_REL_PARTS: tuple[str, ...] = tuple(xs_archive.AI_ROOT.strip("/").split("/"))
XS_REL_PARTS: tuple[str, ...] = tuple(xs_archive.XS_ROOT.strip("/").split("/"))
_EXPECTED_DIRS: frozenset[tuple[str, ...]] = frozenset(
    chain[:depth]
    for chain in (AI_REL_PARTS, XS_REL_PARTS)
    for depth in range(1, len(chain) + 1)
)

_MAX_NAME = xs_archive.MAX_NAME
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$", re.ASCII)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_WINDOWS_RESERVED = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        "COM\u00b9",
        "COM\u00b2",
        "COM\u00b3",
        "LPT\u00b9",
        "LPT\u00b2",
        "LPT\u00b3",
    }
)
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_GAME_INFO_NAME = "info.json"

_PER_TOKEN_RE = re.compile(
    r"(?P<ws>\s+)"
    r"|(?P<comment>;[^\n]*)"
    r'|(?P<string>"(?:[^"\\\n]|\\[^\n])*")'
    r'|(?P<bad_string>")'
    r"|(?P<lparen>\()"
    r"|(?P<rparen>\))"
    r'|(?P<atom>[^\s();"]+)'
)

__all__ = ["install", "verify"]


def _fold(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def _is_link_or_reparse(st: os.stat_result) -> bool:
    return (
        stat.S_ISLNK(st.st_mode)
        or bool(getattr(st, "st_file_attributes", 0) & _REPARSE_ATTR)
        or bool(getattr(st, "st_reparse_tag", 0))
    )


def _is_real_dir(st: os.stat_result) -> bool:
    return not _is_link_or_reparse(st) and stat.S_ISDIR(st.st_mode)


def _is_real_file(st: os.stat_result) -> bool:
    return not _is_link_or_reparse(st) and stat.S_ISREG(st.st_mode)


def _win_eq(entry_name: str, target_lower: str) -> bool:
    return entry_name.isascii() and entry_name.lower() == target_lower


def _validate_name(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str")
    if (
        not value
        or len(value) > _MAX_NAME
        or _SAFE_NAME_RE.fullmatch(value) is None
        or value.split(".", 1)[0].upper() in _WINDOWS_RESERVED
    ):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _validate_local(local: Path) -> None:
    if not isinstance(local, Path):
        raise TypeError("local must be a pathlib.Path")
    if ".." in local.parts:
        raise ValueError(f"local path must not contain '..': {local}")
    parent = local.parent
    if (
        parent == local
        or not _win_eq(local.name, "local")
        or not _win_eq(parent.name, "mods")
    ):
        raise ValueError(
            f"local must be an existing mods/local directory: {local}"
        )

    pst = os.lstat(parent)
    if _is_link_or_reparse(pst):
        raise ValueError(
            f"mods parent directory must not be a symlink or reparse point: {parent}"
        )
    if not stat.S_ISDIR(pst.st_mode):
        raise NotADirectoryError(f"mods parent is not a directory: {parent}")

    st = os.lstat(local)
    if _is_link_or_reparse(st):
        raise ValueError(
            f"local path must not be a symlink or reparse point: {local}"
        )
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f"local path is not a directory: {local}")


def _check_per_includes(per: bytes, name: str) -> None:
    text = per.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    expected_arg = f'"{name}.xs"'

    # Each frame: [depth, head, is_include, had_sep_after_head, args]
    stack: list[list[object]] = []
    include_count = 0
    line = 1
    pos = 0
    saw_sep = False

    for match in _PER_TOKEN_RE.finditer(text):
        if match.start() != pos:
            raise ValueError(f"unexpected PER syntax at line {line}")
        pos = match.end()
        kind = match.lastgroup
        token = match.group()

        if kind == "ws":
            line += token.count("\n")
            saw_sep = True
            continue
        if kind == "comment":
            saw_sep = True
            continue
        if kind == "bad_string":
            raise ValueError(f"unclosed string in PER at line {line}")

        if kind == "lparen":
            if stack:
                parent = stack[-1]
                if parent[1] is None:
                    parent[1] = "("
                elif parent[2]:
                    parent[4].append(("list", "("))
            stack.append([len(stack), None, False, False, []])
            saw_sep = False
            continue

        if kind == "rparen":
            if not stack:
                raise ValueError(f"extra closing parenthesis in PER at line {line}")
            depth, head, is_include, had_sep, args = stack.pop()
            if is_include:
                if (
                    depth != 0
                    or head != "include"
                    or not had_sep
                    or args != [("string", expected_arg)]
                ):
                    raise ValueError(
                        f"unexpected or malformed include form in PER at line {line}"
                    )
                include_count += 1
            saw_sep = False
            continue

        # atom or string
        if stack:
            frame = stack[-1]
            if frame[1] is None:
                frame[1] = token if kind == "atom" else kind
                if kind == "atom" and token.lower() == "include":
                    frame[2] = True
            elif frame[2]:
                if not frame[4]:
                    frame[3] = saw_sep
                frame[4].append((kind, token))
        saw_sep = False

    if pos != len(text):
        raise ValueError(f"unexpected trailing PER syntax at line {line}")
    if stack:
        raise ValueError("unclosed parenthesis in PER")
    if include_count != 1:
        raise ValueError(
            f'PER must contain exactly one (include {expected_arg}), found {include_count}'
        )


def _verify_archive(
    name: str,
    blob: bytes,
    expected_sha256: str,
) -> dict[tuple[str, ...], bytes]:
    if type(blob) is not bytes:
        raise TypeError("blob must be bytes")
    if not isinstance(expected_sha256, str):
        raise TypeError("expected_sha256 must be a str")
    if _SHA256_RE.fullmatch(expected_sha256) is None:
        raise ValueError("expected_sha256 must be 64 lowercase hex characters")
    if len(blob) > xs_archive.MAX_BLOB:
        raise xs_archive.XsArchiveError("压缩包超过大小上限")

    actual_sha256 = hashlib.sha256(blob).hexdigest()
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise ValueError(
            f"archive SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    files = xs_archive.read_zip(blob, name)
    ai_key = f"{name}.ai"
    per_key = f"{name}.per"
    xs_key = f"{name}.xs"
    if tuple(files.keys()) != (ai_key, per_key, xs_key):
        raise ValueError(f"unexpected archive entries: {list(files.keys())!r}")

    _check_per_includes(files[per_key], name)

    return {
        (*AI_REL_PARTS, ai_key): files[ai_key],
        (*AI_REL_PARTS, per_key): files[per_key],
        (*XS_REL_PARTS, xs_key): files[xs_key],
    }


def _iter_real_subdirs(
    path: Path,
    target_lower: str | None = None,
) -> list[tuple[str, Path]]:
    dirs: list[tuple[str, Path]] = []
    with os.scandir(path) as entries:
        for entry in entries:
            if target_lower is not None and not _win_eq(entry.name, target_lower):
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if _is_real_dir(st):
                dirs.append((entry.name, Path(entry.path)))
    return dirs


def _scan_mod_chain(
    mod_dir: Path,
    prefix: str,
    chain: tuple[str, ...],
    targets: frozenset[str],
    found: list[str],
) -> None:
    current: list[tuple[str, Path]] = [(prefix, mod_dir)]
    for part in chain:
        nxt: list[tuple[str, Path]] = []
        for rel, directory in current:
            for child_name, child_path in _iter_real_subdirs(directory, part):
                nxt.append((f"{rel}/{child_name}", child_path))
        if not nxt:
            return
        current = nxt
    for rel, leaf_dir in current:
        with os.scandir(leaf_dir) as entries:
            for entry in entries:
                if not (entry.name.isascii() and entry.name.lower() in targets):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if _is_real_file(st):
                    found.append(f"{rel}/{entry.name}")


def _scan_root(
    root: Path,
    root_label: str,
    skip_mod_lower: str | None,
    ai_targets: frozenset[str],
    xs_targets: frozenset[str],
    found: list[str],
) -> None:
    for mod_name, mod_dir in _iter_real_subdirs(root):
        if skip_mod_lower is not None and _win_eq(mod_name, skip_mod_lower):
            continue
        prefix = f"{root_label}/{mod_name}"
        _scan_mod_chain(mod_dir, prefix, AI_REL_PARTS, ai_targets, found)
        _scan_mod_chain(mod_dir, prefix, XS_REL_PARTS, xs_targets, found)


def _sibling_subscribed(local: Path) -> list[tuple[str, Path]]:
    parent = local.parent
    try:
        return _iter_real_subdirs(parent, "subscribed")
    except PermissionError:
        candidate = parent / "subscribed"
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            return []
        return [("subscribed", candidate)] if _is_real_dir(st) else []


def _find_conflicts(local: Path, mod: str, name: str) -> list[str]:
    lower_name = name.lower()
    ai_targets = frozenset({f"{lower_name}.ai", f"{lower_name}.per"})
    xs_targets = frozenset({f"{lower_name}.xs"})
    found: list[str] = []

    _scan_root(local, local.name, mod.lower(), ai_targets, xs_targets, found)
    for sub_name, sub_dir in _sibling_subscribed(local):
        _scan_root(sub_dir, sub_name, None, ai_targets, xs_targets, found)

    return sorted(found)


def _check_local_mod_entry(local: Path, mod: str) -> bool:
    folded_mod = _fold(mod)
    exact_exists = False
    with os.scandir(local) as entries:
        for entry in entries:
            if entry.name == mod:
                exact_exists = True
            elif _fold(entry.name) == folded_mod:
                raise FileExistsError(
                    f"case or alias conflict with existing entry {entry.name!r} in {local}"
                )
    return exact_exists


def _read_regular_nofollow(path: Path, max_size: int) -> bytes:
    st = os.lstat(path)
    if _is_link_or_reparse(st):
        raise ValueError(f"symlink or reparse point is not allowed: {path}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(
                f"symlink or reparse point is not allowed: {path}"
            ) from exc
        raise
    with os.fdopen(fd, "rb") as handle:
        fst = os.fstat(handle.fileno())
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"expected a regular file: {path}")
        return handle.read(max_size + 1)


def _write_file_excl(path: Path, data: bytes) -> None:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _verify_existing_mod(
    mod_root: Path,
    expected_files: dict[tuple[str, ...], bytes],
    *,
    mismatch_exc: type[Exception],
    not_dir_exc: type[Exception],
) -> None:
    st = os.lstat(mod_root)
    if _is_link_or_reparse(st):
        raise ValueError(
            f"mod path is a symlink or reparse point: {mod_root}"
        )
    if not stat.S_ISDIR(st.st_mode):
        raise not_dir_exc(f"mod path is not a directory: {mod_root}")

    actual_dirs: set[tuple[str, ...]] = set()
    actual_files: set[tuple[str, ...]] = set()
    stack: list[tuple[Path, tuple[str, ...]]] = [(mod_root, ())]

    while stack:
        cur_path, rel_parts = stack.pop()
        with os.scandir(cur_path) as entries:
            for entry in entries:
                entry_path = cur_path / entry.name
                est = os.lstat(entry_path)
                if _is_link_or_reparse(est):
                    raise ValueError(
                        f"symlink or reparse point inside mod: {entry_path}"
                    )
                child_rel = rel_parts + (entry.name,)
                if stat.S_ISDIR(est.st_mode):
                    actual_dirs.add(child_rel)
                    stack.append((entry_path, child_rel))
                elif stat.S_ISREG(est.st_mode):
                    if child_rel == (_GAME_INFO_NAME,):
                        # Game-generated top-level info.json: tolerated, never read.
                        continue
                    actual_files.add(child_rel)
                else:
                    raise mismatch_exc(
                        f"unexpected entry inside mod: {entry_path}"
                    )

    if actual_dirs != _EXPECTED_DIRS or actual_files != set(expected_files):
        raise mismatch_exc(
            f"mod has missing, different, or unexpected contents: {mod_root}"
        )

    for rel_parts, expected_bytes in sorted(expected_files.items()):
        fpath = mod_root.joinpath(*rel_parts)
        if _read_regular_nofollow(fpath, len(expected_bytes)) != expected_bytes:
            raise mismatch_exc(f"mod file content differs: {fpath}")


def install(
    local: Path,
    mod: str,
    name: str,
    blob: bytes,
    expected_sha256: str,
) -> Path:
    """Install a pinned PER+XS archive into ``local / mod`` and return ``local / mod``."""
    _validate_local(local)
    _validate_name(mod, "mod")
    _validate_name(name, "name")
    expected_files = _verify_archive(name, blob, expected_sha256)

    exact_exists = _check_local_mod_entry(local, mod)
    found_conflicts = _find_conflicts(local, mod, name)
    if found_conflicts:
        raise FileExistsError(
            f"conflicting AI/PER/XS files in other mods: {', '.join(found_conflicts)}"
        )

    mod_root = local / mod
    if exact_exists:
        _verify_existing_mod(
            mod_root,
            expected_files,
            mismatch_exc=FileExistsError,
            not_dir_exc=FileExistsError,
        )
        return mod_root

    stage = Path(tempfile.mkdtemp(prefix=f".net_install_{mod}_", dir=local))
    try:
        stage.joinpath(*AI_REL_PARTS).mkdir(parents=True, exist_ok=False)
        stage.joinpath(*XS_REL_PARTS).mkdir(parents=True, exist_ok=False)
        for rel_parts, data in sorted(expected_files.items()):
            _write_file_excl(stage.joinpath(*rel_parts), data)
        try:
            os.lstat(mod_root)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(f"mod already exists: {mod_root}")
        os.rename(stage, mod_root)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    return mod_root


def verify(
    local: Path,
    mod: str,
    name: str,
    blob: bytes,
    expected_sha256: str,
) -> Path:
    """Read-only verification of an installed PER+XS mod at ``local / mod``."""
    _validate_local(local)
    _validate_name(mod, "mod")
    _validate_name(name, "name")
    expected_files = _verify_archive(name, blob, expected_sha256)

    exact_exists = _check_local_mod_entry(local, mod)
    mod_root = local / mod
    if not exact_exists:
        raise FileNotFoundError(f"installed mod not found: {mod_root}")

    found_conflicts = _find_conflicts(local, mod, name)
    if found_conflicts:
        raise FileExistsError(
            f"conflicting AI/PER/XS files in other mods: {', '.join(found_conflicts)}"
        )

    _verify_existing_mod(
        mod_root,
        expected_files,
        mismatch_exc=ValueError,
        not_dir_exc=NotADirectoryError,
    )
    return mod_root
