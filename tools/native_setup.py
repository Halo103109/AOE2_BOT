"""本机 Strategy Builder 构建配置：纯函数，不读写任何路径。

setup() 生成脚本描述 INI，三个 AI 脚本目录都指向同一个绝对构建目录；
options() 只输出对默认微操配置里已有整数项的覆盖行。
"""
from __future__ import annotations

import pathlib
import re

AUTHOR = 'AOE2_BOT'
_TEXT = re.compile(r'[A-Za-z0-9][A-Za-z0-9 _.+()-]*', re.ASCII)
_PART = re.compile(r'[A-Za-z0-9 _.+()-]+', re.ASCII)
_DRIVE = re.compile(r'([A-Za-z]):[\\/]', re.ASCII)
_KEY = re.compile(r'[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*', re.ASCII)
_INT = re.compile(r'[+-]?[0-9]+', re.ASCII)
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *(f'{p}{i}' for p in ('COM', 'LPT') for i in range(1, 10))}
_MAX_PATH = 240
_INT32 = (-2**31, 2**31 - 1)


def _text(field: str, value: object, *, empty: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError(f'{field} 必须是 str')
    if value == '' and empty:
        return value
    if not _TEXT.fullmatch(value) or '..' in value or value != value.strip():
        raise ValueError(f'{field} 非法: {value!r}')
    return value


def _folder(output: object) -> str:
    if not isinstance(output, pathlib.PurePath):
        raise TypeError('output 必须是 pathlib 路径')
    raw = str(output)
    drive = _DRIVE.match(raw)
    if drive:
        prefix, rest = f'{drive.group(1).upper()}:/', raw[3:].replace('\\', '/')
    elif raw.startswith('/') and not raw.startswith('//') and '\\' not in raw:
        prefix, rest = '/', raw[1:]
    else:
        raise ValueError(f'output 必须是本机绝对路径: {raw!r}')
    parts = rest.rstrip('/').split('/') if rest.strip('/') else []
    if not parts:
        raise ValueError('output 不能是根目录')
    for part in parts:
        if (part in ('', '.', '..') or not _PART.fullmatch(part)
                or part[-1] in ' .' or part[0] == ' '
                or part.split('.')[0].upper() in _RESERVED):
            raise ValueError(f'output 路径段非法: {part!r}')
    folder = prefix + '/'.join(parts)
    if len(folder) > _MAX_PATH:
        raise ValueError('output 过长')
    return folder


def setup(name: str, version: str, output: pathlib.Path, *,
          display: bool = False, strategy: str = '') -> bytes:
    if not isinstance(display, bool):
        raise TypeError('display 必须是 bool')
    folder = _folder(output)
    fields = (
        ('ScriptName', _text('name', name)),
        ('ScriptVersion', _text('version', version)),
        ('Author', AUTHOR),
        ('Contact', ''),
        ('StrategyOverride', _text('strategy', strategy, empty=True)),
        ('DisplayStrategy', 'true' if display else 'false'),
        ('AIScriptFolderAOC', folder),
        ('AIScriptFolderWK', folder),
        ('AIScriptFolderDE', folder),
    )
    return ''.join(f'{k} = "{v}"\n' for k, v in fields).encode('ascii')


def _defaults(data: object) -> dict[str, int | None]:
    """键 -> 整数默认值；非整数值记为 None。格式错误、重复键直接失败。"""
    if not isinstance(data, bytes):
        raise TypeError('defaults 必须是 bytes')
    if data.startswith(b'\xef\xbb\xbf'):
        data = data[3:]
    try:
        text = data.decode('ascii')
    except UnicodeDecodeError as exc:
        raise ValueError('defaults 必须是 ASCII') from exc
    found: dict[str, int | None] = {}
    folded: set[str] = set()
    for number, line in enumerate(text.split('\n'), 1):
        line = line[:-1] if line.endswith('\r') else line
        if any(c < ' ' and c != '\t' or c == '\x7f' for c in line):
            raise ValueError(f'defaults 第 {number} 行含控制字符')
        body = line.split(';', 1)[0].strip()
        if not body:
            continue
        key, eq, value = body.partition('=')
        key, value = key.strip(), value.strip()
        if not eq or not _KEY.fullmatch(key):
            raise ValueError(f'defaults 第 {number} 行格式错误')
        if key.lower() in folded:
            raise ValueError(f'defaults 重复键: {key}')
        folded.add(key.lower())
        found[key] = int(value) if _INT.fullmatch(value) else None
    return found


def options(defaults: bytes, overrides: dict[str, int]) -> bytes:
    if not isinstance(overrides, dict):
        raise TypeError('overrides 必须是 dict')
    known = _defaults(defaults)
    folded: set[str] = set()
    for key, value in overrides.items():
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise ValueError(f'覆盖键非法: {key!r}')
        if key.lower() in folded:
            raise ValueError(f'覆盖键重复: {key}')
        folded.add(key.lower())
        if key not in known:
            raise ValueError(f'未知键: {key}')
        if known[key] is None:
            raise ValueError(f'默认值不是整数: {key}')
        if type(value) is not int or not _INT32[0] <= value <= _INT32[1]:
            raise ValueError(f'覆盖值必须是 32 位整数: {key}={value!r}')
    return ''.join(f'{k} = {overrides[k]}\n' for k in known if k in overrides).encode('ascii')
