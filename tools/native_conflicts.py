"""Read-only check for conflicting .ai/.per names in local and subscribed AoE2 DE mods.

Standard library only (Python 3.11+). Inspects directory entries only: never reads user file
contents, never probes user profile directories, never writes files, and never follows symlinks
or NTFS reparse points.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import stat

_PORTABLE_NAME = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9._-]*$')
_WINDOWS_RESERVED = frozenset({
    'CON', 'PRN', 'AUX', 'NUL',
    *(f'COM{i}' for i in range(1, 10)),
    *(f'LPT{i}' for i in range(1, 10)),
})
_REPARSE_POINT = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
_AI_CHAIN = ('resources', '_common', 'ai')


def _validate_name(value: str, label: str) -> str:
    if (not isinstance(value, str) or len(value) > 200
            or not _PORTABLE_NAME.fullmatch(value) or value.endswith('.')
            or value.split('.', 1)[0].upper() in _WINDOWS_RESERVED):
        raise ValueError(f'{label} must be a simple portable name: {value!r}')
    return value


def _is_link_or_reparse(st: os.stat_result) -> bool:
    return (
        stat.S_ISLNK(st.st_mode)
        or bool(getattr(st, 'st_file_attributes', 0) & _REPARSE_POINT)
        or bool(getattr(st, 'st_reparse_tag', 0))
    )


def _is_real_dir(st: os.stat_result) -> bool:
    return not _is_link_or_reparse(st) and stat.S_ISDIR(st.st_mode)


def _is_real_file(st: os.stat_result) -> bool:
    return not _is_link_or_reparse(st) and stat.S_ISREG(st.st_mode)


def _win_eq(entry_name: str, target_lower: str) -> bool:
    return entry_name.isascii() and entry_name.lower() == target_lower


def _iter_real_subdirs(path: Path, target_lower: str | None = None) -> list[tuple[str, Path]]:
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


def _scan_mod(mod_dir: Path, prefix: str, targets: frozenset[str], found: list[str]) -> None:
    current: list[tuple[str, Path]] = [(prefix, mod_dir)]
    for part in _AI_CHAIN:
        nxt: list[tuple[str, Path]] = []
        for rel, directory in current:
            for child_name, child_path in _iter_real_subdirs(directory, part):
                nxt.append((f'{rel}/{child_name}', child_path))
        if not nxt:
            return
        current = nxt
    for rel, ai_dir in current:
        with os.scandir(ai_dir) as entries:
            for entry in entries:
                if not (entry.name.isascii() and entry.name.lower() in targets):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if _is_real_file(st):
                    found.append(f'{rel}/{entry.name}')


def _scan_root(root: Path, root_label: str, skip_mod_lower: str | None,
               targets: frozenset[str], found: list[str]) -> None:
    for mod_name, mod_dir in _iter_real_subdirs(root):
        if skip_mod_lower is not None and _win_eq(mod_name, skip_mod_lower):
            continue
        _scan_mod(mod_dir, f'{root_label}/{mod_name}', targets, found)


def _sibling_subscribed(local: Path) -> list[tuple[str, Path]]:
    if not local.parts or local.parts[-1] == '..':
        parent = local / '..'
    else:
        parent = local.parent
        if parent == local:
            return []
    try:
        return _iter_real_subdirs(parent, 'subscribed')
    except PermissionError:
        candidate = parent / 'subscribed'
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            return []
        return [('subscribed', candidate)] if _is_real_dir(st) else []


def conflicts(local: Path, mod: str, name: str) -> list[str]:
    """Return sorted relative paths (under mods/, using '/') of conflicting .ai/.per files."""
    if isinstance(local, str) and not local:
        raise ValueError('local must not be empty')
    local_path = Path(local)
    mod_name = _validate_name(mod, 'mod')
    ai_name = _validate_name(name, 'name')

    st = os.lstat(local_path)
    if _is_link_or_reparse(st):
        raise ValueError('local must not be a symlink or reparse point')
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f'local is not a directory: {local_path}')

    targets = frozenset({f'{ai_name.lower()}.ai', f'{ai_name.lower()}.per'})
    found: list[str] = []

    local_label = local_path.name or 'local'
    _scan_root(local_path, local_label, mod_name.lower(), targets, found)

    for sub_name, sub_dir in _sibling_subscribed(local_path):
        _scan_root(sub_dir, sub_name, None, targets, found)

    return sorted(found)
