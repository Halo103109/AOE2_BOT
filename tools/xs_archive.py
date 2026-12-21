"""在内存中组装和核验 AOE2 DE 三文件静态模组 ZIP（.ai/.per/.xs）。

不读写磁盘，不带任何第三方材料。输出确定：固定时间戳、固定顺序、
固定属性，存储模式不压缩，同样输入在任何机器上得到同样字节。
"""

from io import BytesIO
import stat
import struct
import zipfile
import zlib

from tools import native_zip

MAX_PER = native_zip.MAX_PER
MAX_XS = 1024 * 1024
MAX_BLOB = MAX_PER + MAX_XS + 64 * 1024
MAX_NAME = native_zip.MAX_NAME
AI_ROOT = native_zip.ROOT
XS_ROOT = "resources/_common/xs/"
STAMP = native_zip.STAMP
MODE = native_zip.MODE
XsArchiveError = native_zip.NativeZipError


def _paths(name: str) -> tuple[str, str, str]:
    ai_path, per_path = native_zip._check_name(name)
    return ai_path, per_path, XS_ROOT + name + ".xs"


def _check_xs(xs: bytes) -> None:
    if type(xs) is not bytes:
        raise XsArchiveError(".xs 必须是 bytes")
    if len(xs) > MAX_XS:
        raise XsArchiveError(f".xs 超过 {MAX_XS} 字节")
    if b"\x00" in xs:
        raise XsArchiveError(".xs 含零字节")
    try:
        text = xs.decode("ascii")
    except UnicodeDecodeError as error:
        raise XsArchiveError(".xs 不是 ASCII 文本") from error
    if not text.strip():
        raise XsArchiveError(".xs 为空或只有空白")
    if native_zip._CONTROL.search(text):
        raise XsArchiveError(".xs 含控制字符")


def _make_info(path: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(path, STAMP)
    info.create_system = 3
    info.external_attr = MODE
    info.compress_type = zipfile.ZIP_STORED
    return info


def make_zip(name: str, ai: bytes, per: bytes, xs: bytes) -> bytes:
    paths = _paths(name)
    native_zip._check_ai(ai)
    native_zip._check_per(per)
    _check_xs(xs)
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        for path, data in zip(paths, (ai, per, xs)):
            archive.writestr(_make_info(path), data)
    return out.getvalue()


def _check_entry(info: zipfile.ZipInfo, limit: int) -> None:
    if info.flag_bits & 0x41:
        raise XsArchiveError(f"条目已加密: {info.filename}")
    if info.flag_bits:
        raise XsArchiveError(f"条目含非规范标志: {info.filename}")
    if info.is_dir():
        raise XsArchiveError(f"条目是目录: {info.filename}")
    kind = stat.S_IFMT(info.external_attr >> 16)
    if info.create_system != 3 or kind != stat.S_IFREG:
        raise XsArchiveError(f"条目不是普通文件: {info.filename}")
    if info.compress_type != zipfile.ZIP_STORED:
        raise XsArchiveError(f"不支持的压缩方式: {info.filename}")
    if info.file_size < 0 or info.file_size != info.compress_size:
        raise XsArchiveError(f"条目大小不一致: {info.filename}")
    if info.file_size > limit or info.compress_size > MAX_BLOB:
        raise XsArchiveError(f"条目超过大小上限: {info.filename}")
    if (info.external_attr != MODE or info.date_time != STAMP
            or info.internal_attr or info.extra or info.comment):
        raise XsArchiveError(f"条目头非规范: {info.filename}")


def read_zip(blob: bytes, name: str) -> dict[str, bytes]:
    paths = _paths(name)
    if type(blob) is not bytes:
        raise XsArchiveError("压缩包必须是 bytes")
    if len(blob) > MAX_BLOB:
        raise XsArchiveError("压缩包超过大小上限")
    limits = (0, MAX_PER, MAX_XS)
    try:
        with zipfile.ZipFile(BytesIO(blob)) as archive:
            if archive.comment:
                raise XsArchiveError("压缩包含非规范注释")
            infos = archive.infolist()
            # On Windows ZipInfo normalizes backslashes. Check the original
            # central directory spelling before opening even the first member.
            names = [info.orig_filename for info in infos]
            if len(set(names)) != len(names):
                raise XsArchiveError("压缩包含重复条目")
            for item in names:
                parts = item.replace("\\", "/").split("/")
                if item.startswith(("/", "\\")) or ".." in parts or ":" in item:
                    raise XsArchiveError(f"条目路径越界: {item!r}")
            if tuple(names) != paths:
                raise XsArchiveError(f"压缩包条目不符: {names!r}")
            for info, limit in zip(infos, limits):
                _check_entry(info, limit)
            ai, per, xs = (
                native_zip._read_entry(archive, info, limit)
                for info, limit in zip(infos, limits)
            )
    except XsArchiveError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError,
            NotImplementedError, EOFError, OSError, zlib.error,
            struct.error) as error:
        raise XsArchiveError(f"压缩包损坏或无法读取: {error}") from error
    rebuilt = make_zip(name, ai, per, xs)
    if blob != rebuilt:
        raise XsArchiveError("压缩包与规范封装不一致")
    return {name + ".ai": ai, name + ".per": per, name + ".xs": xs}
