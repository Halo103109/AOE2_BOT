"""在内存中组装和核验 AOE2 DE 本地模组 ZIP，只含一对 .ai/.per。

不读写磁盘，不带任何第三方材料。输出确定：固定时间戳、固定顺序、
固定属性，存储模式不压缩，同样输入在任何机器上得到同样字节。
"""

from io import BytesIO
import re
import stat
import zipfile
import zlib

MAX_PER = 12 * 1024 * 1024
MAX_BLOB = MAX_PER + 64 * 1024
MAX_NAME = 64
ROOT = "resources/_common/ai/"
STAMP = (1980, 1, 1, 0, 0, 0)
MODE = (stat.S_IFREG | 0o644) << 16
_NAME = re.compile(r"[A-Za-z0-9_-]+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class NativeZipError(ValueError):
    pass


def _check_name(name):
    if not isinstance(name, str) or len(name) > MAX_NAME or not _NAME.fullmatch(name):
        raise NativeZipError(f"非法模组名: {name!r}")
    return ROOT + name + ".ai", ROOT + name + ".per"


def _check_ai(ai):
    if type(ai) is not bytes or ai:
        raise NativeZipError(".ai 必须是空字节")


def _check_per(per):
    if type(per) is not bytes:
        raise NativeZipError(".per 必须是 bytes")
    if len(per) > MAX_PER:
        raise NativeZipError(f".per 超过 {MAX_PER} 字节")
    if b"\x00" in per:
        raise NativeZipError(".per 含零字节")
    try:
        text = per.decode("utf-8")
    except UnicodeDecodeError as error:
        raise NativeZipError(".per 不是 UTF-8 文本") from error
    if not text.strip():
        raise NativeZipError(".per 为空或只有空白")
    if _CONTROL.search(text):
        raise NativeZipError(".per 含控制字符")


def make_zip(name: str, ai: bytes, per: bytes) -> bytes:
    paths = _check_name(name)
    _check_ai(ai)
    _check_per(per)
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        for path, data in zip(paths, (ai, per)):
            info = zipfile.ZipInfo(path, STAMP)
            info.create_system = 3
            info.external_attr = MODE
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, data)
    return out.getvalue()


def _read_entry(archive, info, limit):
    if info.flag_bits & 0x41:
        raise NativeZipError(f"条目已加密: {info.filename}")
    kind = stat.S_IFMT(info.external_attr >> 16)
    if info.create_system == 3 and kind and kind != stat.S_IFREG:
        raise NativeZipError(f"条目不是普通文件: {info.filename}")
    if info.is_dir():
        raise NativeZipError(f"条目是目录: {info.filename}")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise NativeZipError(f"不支持的压缩方式: {info.filename}")
    if info.file_size > limit or info.compress_size > MAX_BLOB:
        raise NativeZipError(f"条目超过大小上限: {info.filename}")
    with archive.open(info) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise NativeZipError(f"条目超过大小上限: {info.filename}")
    return data


def read_zip(blob: bytes, name: str) -> dict[str, bytes]:
    paths = _check_name(name)
    if type(blob) is not bytes:
        raise NativeZipError("压缩包必须是 bytes")
    if len(blob) > MAX_BLOB:
        raise NativeZipError("压缩包超过大小上限")
    try:
        with zipfile.ZipFile(BytesIO(blob)) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(set(names)) != len(names):
                raise NativeZipError("压缩包含重复条目")
            for item in names:
                parts = item.replace("\\", "/").split("/")
                if item.startswith(("/", "\\")) or ".." in parts or ":" in item:
                    raise NativeZipError(f"条目路径越界: {item!r}")
            if sorted(names) != sorted(paths):
                raise NativeZipError(f"压缩包条目不符: {names!r}")
            by_name = {info.filename: info for info in infos}
            ai = _read_entry(archive, by_name[paths[0]], 0)
            per = _read_entry(archive, by_name[paths[1]], MAX_PER)
    except NativeZipError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError,
            NotImplementedError, EOFError, OSError, zlib.error) as error:
        raise NativeZipError(f"压缩包损坏或无法读取: {error}") from error
    _check_ai(ai)
    _check_per(per)
    return {name + ".ai": ai, name + ".per": per}
