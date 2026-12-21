"""Safe side-by-side local mod installer for standalone AoE2 DE AI files.

Standard library only (Python 3.11+). Creates a single local mod under an
existing ``mods/local`` directory containing only ``resources/_common/ai/``
``.ai`` and ``.per`` files, without touching sibling mods, subscriptions,
settings, or game files.
"""

from collections.abc import Mapping
import errno
import os
import pathlib
import re
import shutil
import stat
import tempfile
import unicodedata

AI_REL_PARTS = ("resources", "_common", "ai")
_MOD_RE = re.compile(r"[A-Za-z0-9_-]+")
_FORBIDDEN_CHARS = frozenset('<>:"/\\|?*')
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
_MAX_SEGMENT = 255


def _fold(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _is_link_or_reparse(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & _REPARSE_ATTR
    )


def _check_reserved(segment: str) -> None:
    base = segment.split(".", 1)[0].rstrip(" ").upper()
    if base in _WINDOWS_RESERVED:
        raise ValueError(f"Windows reserved name is not allowed: {segment!r}")


def _validate_mod(mod: str) -> None:
    if not isinstance(mod, str):
        raise TypeError("mod must be a str")
    if not mod or len(mod) > _MAX_SEGMENT or _MOD_RE.fullmatch(mod) is None:
        raise ValueError(
            f"mod name must use only ASCII letters, digits, '-' and '_': {mod!r}"
        )
    _check_reserved(mod)


def _validate_segment(segment: str) -> None:
    if (
        not segment
        or len(segment) > _MAX_SEGMENT
        or segment in (".", "..")
        or segment.startswith(".")
        or segment.endswith(".")
        or segment != segment.strip()
    ):
        raise ValueError(f"invalid path segment: {segment!r}")
    for ch in segment:
        code = ord(ch)
        if code < 32 or code == 127 or ch in _FORBIDDEN_CHARS:
            raise ValueError(f"forbidden character in path segment: {segment!r}")
    _check_reserved(segment)


def _validate_files(files: Mapping[str, bytes]) -> dict[tuple[str, ...], bytes]:
    if not isinstance(files, Mapping):
        raise TypeError("files must be a mapping of str to bytes")
    if not files:
        raise ValueError("files must not be empty")

    parsed: dict[tuple[str, ...], bytes] = {}
    nodes: dict[tuple[str, ...], tuple[str, str]] = {}
    top_ai: set[str] = set()
    top_per: set[str] = set()

    for key, data in files.items():
        if not isinstance(key, str):
            raise TypeError("file path key must be a str")
        if not isinstance(data, bytes):
            raise TypeError(f"file payload must be bytes: {key!r}")
        if (
            not key
            or "\\" in key
            or key.startswith("/")
            or key.endswith("/")
            or "//" in key
        ):
            raise ValueError(f"invalid relative AI path: {key!r}")

        parts = tuple(key.split("/"))
        for part in parts:
            _validate_segment(part)

        leaf = parts[-1]
        if leaf.endswith(".ai"):
            if len(parts) != 1:
                raise ValueError(f"nested .ai file is not allowed: {key!r}")
            stem = leaf[:-3]
            if not stem:
                raise ValueError(f"empty .ai stem: {key!r}")
            top_ai.add(stem)
        elif leaf.endswith(".per"):
            stem = leaf[:-4]
            if not stem:
                raise ValueError(f"empty .per stem: {key!r}")
            if not data or not data.strip():
                raise ValueError(f".per file must not be empty: {key!r}")
            if len(parts) == 1:
                top_per.add(stem)
        else:
            raise ValueError(f"only .ai and .per files are allowed: {key!r}")

        folded_prefix: tuple[str, ...] = ()
        for seg in parts[:-1]:
            node_key = folded_prefix + (_fold(seg),)
            existing = nodes.get(node_key)
            if existing is not None and existing != (seg, "dir"):
                raise ValueError(f"path alias or case conflict at {key!r}")
            nodes[node_key] = (seg, "dir")
            folded_prefix = node_key

        leaf_key = folded_prefix + (_fold(leaf),)
        if leaf_key in nodes:
            raise ValueError(f"path alias or case conflict at {key!r}")
        nodes[leaf_key] = (leaf, "file")

        parsed[parts] = data

    unpaired_ai = top_ai - top_per
    if unpaired_ai:
        raise ValueError(f"top-level .ai without matching .per: {sorted(unpaired_ai)}")
    if not (top_ai & top_per):
        raise ValueError("at least one top-level .ai/.per pair is required")

    return parsed


def _validate_local(local: pathlib.Path) -> None:
    if not isinstance(local, pathlib.Path):
        raise TypeError("local must be a pathlib.Path")
    st = os.lstat(local)
    if _is_link_or_reparse(st):
        raise ValueError(f"local path must not be a symlink or reparse point: {local}")
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f"local path is not a directory: {local}")


def _read_regular_nofollow(path: pathlib.Path) -> bytes:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"symlink or reparse point is not allowed: {path}") from exc
        raise
    with os.fdopen(fd, "rb") as handle:
        fst = os.fstat(handle.fileno())
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"expected a regular file: {path}")
        return handle.read()


def _write_file_excl(path: pathlib.Path, data: bytes) -> None:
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
    mod_root: pathlib.Path,
    parsed: dict[tuple[str, ...], bytes],
    allow_game_info: bool = False,
) -> None:
    st = os.lstat(mod_root)
    if _is_link_or_reparse(st):
        raise ValueError(f"existing mod is a symlink or reparse point: {mod_root}")
    if not stat.S_ISDIR(st.st_mode):
        raise FileExistsError(f"existing mod path is not a directory: {mod_root}")

    expected_dirs: set[tuple[str, ...]] = {
        ("resources",),
        ("resources", "_common"),
        AI_REL_PARTS,
    }
    expected_files: dict[tuple[str, ...], bytes] = {}
    for parts, data in parsed.items():
        full = AI_REL_PARTS + parts
        expected_files[full] = data
        for depth in range(len(AI_REL_PARTS) + 1, len(full)):
            expected_dirs.add(full[:depth])

    actual_dirs: set[tuple[str, ...]] = set()
    actual_files: set[tuple[str, ...]] = set()
    stack: list[tuple[pathlib.Path, tuple[str, ...]]] = [(mod_root, ())]

    while stack:
        cur_path, rel_parts = stack.pop()
        with os.scandir(cur_path) as entries:
            for entry in entries:
                entry_path = cur_path / entry.name
                est = os.lstat(entry_path)
                if _is_link_or_reparse(est):
                    raise ValueError(
                        f"symlink or reparse point inside existing mod: {entry_path}"
                    )
                child_rel = rel_parts + (entry.name,)
                if stat.S_ISDIR(est.st_mode):
                    actual_dirs.add(child_rel)
                    stack.append((entry_path, child_rel))
                elif stat.S_ISREG(est.st_mode):
                    if allow_game_info and child_rel == (_GAME_INFO_NAME,):
                        # Game-generated top-level info.json: tolerated, never read.
                        continue
                    actual_files.add(child_rel)
                else:
                    raise FileExistsError(
                        f"unexpected entry inside existing mod: {entry_path}"
                    )

    if actual_dirs != expected_dirs or actual_files != set(expected_files):
        raise FileExistsError(
            f"existing mod has different or unexpected contents: {mod_root}"
        )

    for rel_parts, expected_bytes in sorted(expected_files.items()):
        fpath = mod_root.joinpath(*rel_parts)
        if _read_regular_nofollow(fpath) != expected_bytes:
            raise FileExistsError(f"existing mod file content differs: {fpath}")


def install(
    local: pathlib.Path,
    mod: str,
    files: dict[str, bytes],
    *,
    allow_game_info: bool = False,
) -> pathlib.Path:
    """Install standalone AI files into ``local / mod / resources / _common / ai``.

    Refuses unsafe names, traversal, backslashes, Windows reserved names,
    symlinks/reparse points, case/alias conflicts, extra pre-existing content,
    and any overwrite. Returns ``local / mod`` idempotently when an existing
    same-name mod matches file-for-file with identical bytes.

    With ``allow_game_info=True``, the idempotent comparison additionally
    tolerates one regular file named exactly ``info.json`` directly under
    ``local / mod`` (generated by the game on first launch). That file is
    neither read nor modified; symlinks, reparse points, directories, nested
    or differently spelled copies, and any other extra content still fail.
    """
    if not isinstance(allow_game_info, bool):
        raise TypeError("allow_game_info must be a bool")
    _validate_local(local)
    _validate_mod(mod)
    parsed = _validate_files(files)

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

    mod_root = local / mod
    if exact_exists:
        _verify_existing_mod(mod_root, parsed, allow_game_info)
        return mod_root

    stage = pathlib.Path(
        tempfile.mkdtemp(prefix=f".native_deploy_{mod}_", dir=local)
    )
    try:
        ai_root = stage.joinpath(*AI_REL_PARTS)
        ai_root.mkdir(parents=True, exist_ok=False)
        for parts, data in sorted(parsed.items()):
            dest = ai_root.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            _write_file_excl(dest, data)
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
