"""Read a DAT completely or not at all. Standard library only, the parser module is passed in.

The pinned parser slices past the end of its input without an error, ignores bytes after the
last record, and compares format versions as text. This module closes those gaps around the
unmodified parser. It never guesses the layout of a format that nobody has reviewed.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import re
import struct
import zlib

# Protective limits against damaged or hostile input. They are not measured properties of the game.
MAX_STREAM, MAX_CONTENT = 128 << 20, 512 << 20
SCHEMA = "ab.dat.intake.v1"        # of the receipt that read() returns
MARKER = 0x0A60                  # starts every counted string
# The one known rewrite of genieutils-py 0.1.2: a non-zero slot pointer only means "present" and is
# written back as 1. It applies to these two record types. Any other difference is an error.
POINTER_SLOTS = ("Graphic", "Unit")
# Operations that this repository can name (see conversion_ledger.demand). Being listed here admits
# a record for reading. Whether it can be converted is still decided and reported record by record.
OPERATIONS = frozenset({*range(9), 101, 102, 103})
ATTRIBUTE_OPERATIONS = (0, 4, 5)


class DatError(ValueError):
    """The input is damaged, unknown, or not fully explained."""


def inflate(raw, limit=MAX_CONTENT):
    """Decompress exactly one complete raw-deflate stream that fills the whole input."""
    stream = zlib.decompressobj(wbits=-15)
    try:
        content = stream.decompress(raw, limit + 1)
    except zlib.error as exc:
        raise DatError(f"damaged deflate stream: {exc}") from exc
    if len(content) > limit:
        raise DatError(f"content exceeds {limit} bytes")
    if not stream.eof:
        raise DatError("truncated deflate stream, its final block is missing")
    if stream.unused_data or stream.unconsumed_tail:
        extra = len(stream.unused_data) + len(stream.unconsumed_tail)
        raise DatError(f"{extra} unexplained bytes after the deflate stream")
    return content


def number(field):
    """(major, minor) of a version field. Numbers, because as text "10.0" sorts before "8.9"."""
    found = re.fullmatch(rb"VER ([1-9]\d*)\.(0|[1-9]\d*)\0*", bytes(field))
    if not found:
        raise DatError(f"invalid DAT version field {bytes(field)!r}")
    return int(found[1]), int(found[2])


def admit(content, formats, parser):
    """Return the version if it was reviewed together with exactly this parser."""
    if len(content) < 8:
        raise DatError("content ends inside the version field")
    version = number(content[:8])
    if version not in formats:
        newest = max(formats)
        side = "newer than" if version > newest else "not one of"
        known = ", ".join("%d.%d" % v for v in sorted(formats))
        raise DatError("unknown DAT version %d.%d, %s the reviewed formats (%s). Review the parser and the layout "
                       "before adding it" % (*version, side, known))
    if formats[version] != parser:
        raise DatError("DAT version %d.%d was reviewed with another parser" % version)
    return version


def check_order(version, versions):
    """The parser picks a layout by comparing version text. Refuse where text and numbers disagree."""
    text = "VER %d.%d" % version
    for other in versions:
        if other.value.startswith("VER "):
            value = number(other.value.encode())
            if (other.value < text, other.value > text) != (value < version, value > version):
                raise DatError(f"the parser would order {text} wrongly against {other.value}")


def reader(base):
    """The parser's own ByteHandler with bounds, plausible counts and a log of pointer arrays."""

    class Reader(base):
        def __init__(self, content):
            super().__init__(content)
            self.pointers, self.sections, self.depth = [], [], 0

        def fail(self, message):
            where = f" in {self.sections[-1][1]}" if self.sections else ""
            raise DatError(f"{message} at offset {self.offset}{where}")

        def consume_range(self, length):
            left = len(self.content) - self.offset
            if not 0 <= length <= left:
                self.fail(f"field of {length} bytes, but {left} are left")
            return super().consume_range(length)

        def counted(self, size, width=1):
            left = len(self.content) - self.offset
            if size < 0 or size * width > left:
                self.fail(f"implausible count {size}, but {left} bytes are left")

        def within(self, class_, read, *args):
            """Remember where each top-level part starts, so that an error can name it."""
            if not self.depth:
                self.sections.append((self.offset, class_.__name__))
            self.depth += 1
            result = read(class_, *args)
            self.depth -= 1
            return result

        def read_debug_string(self):
            start = self.offset
            if self.read_int_16(signed=False) != MARKER:   # an assert in the parser, lost with python -O
                self.offset = start
                self.fail("missing string marker")
            self.offset = start
            return super().read_debug_string()

        def read_int_8_array(self, size):
            self.counted(size)
            return super().read_int_8_array(size)

        def read_int_16_array(self, size):
            self.counted(size, 2)
            return super().read_int_16_array(size)

        def read_int_32_array(self, size):
            self.counted(size, 4)
            return super().read_int_32_array(size)

        def read_float_array(self, size):
            self.counted(size, 4)
            return super().read_float_array(size)

        def read_class(self, class_):
            return self.within(class_, super().read_class)

        def read_class_array(self, class_, size):
            self.counted(size)
            return self.within(class_, super().read_class_array, size)

        def read_class_array_with_param(self, class_, size, param):
            self.counted(size)
            self.counted(param)
            return self.within(class_, super().read_class_array_with_param, size, param)

        def read_class_array_with_pointers(self, class_, size, pointers):
            start = self.offset - 4 * size
            if (class_.__name__ not in POINTER_SLOTS or size != len(pointers) or start < 0
                    or struct.unpack_from(f"<{size}i", self.content, start) != tuple(pointers)):
                self.fail(f"unreviewed pointer array of {class_.__name__}")
            self.pointers.append((class_.__name__, start, pointers))
            return self.within(class_, super().read_class_array_with_pointers, size, pointers)

    return Reader


def canonical(content, pointers):
    """The input as the parser must write it back, with a count of each declared rewrite."""
    expected, changed = bytearray(content), Counter()
    for kind, start, values in pointers:
        for i, value in enumerate(values):
            if value not in (0, 1):
                struct.pack_into("<i", expected, start + 4 * i, 1)
                changed[kind] += 1
    return expected, changed


def first_difference(a, b, block=1 << 16):
    """The first offset where both differ. If one only continues the other, that is the shorter length."""
    size = min(len(a), len(b))
    for start in range(0, size, block):
        stop = min(start + block, size)       # beyond the common length, a block differs without a differing byte
        if a[start:stop] != b[start:stop]:
            return next(i for i in range(start, stop) if a[i] != b[i])
    return size


def decode(content, module):
    """Parse decompressed content. Returns the parser's object and the number of pointer rewrites."""
    source = reader(module.ByteHandler)(memoryview(content))
    try:
        dat = module.DatFile.from_bytes(source)
        if source.offset != len(content):
            raise DatError(f"{len(content) - source.offset} unread bytes after the last record")
        encoded = dat.to_bytes()
    except DatError:
        raise
    except (ArithmeticError, AssertionError, LookupError, TypeError, ValueError, struct.error) as exc:
        where = source.sections[-1][1] if source.sections else "header"
        raise DatError(f"invalid record in {where} before offset {source.offset}: {type(exc).__name__}: {exc}") from exc
    expected, changed = canonical(content, source.pointers)
    if encoded != expected:
        at = first_difference(encoded, expected)
        part = next((name for start, name in reversed(source.sections) if start <= at), "header")
        raise DatError(f"unexplained difference at offset {at} in {part}: the parser writes {len(encoded)} bytes back, "
                       f"{len(expected)} expected")
    return dat, {kind: changed[kind] for kind in POINTER_SLOTS}


def usage(commands):
    """How often each operation and attribute occurs. ``commands`` holds one (type, attribute) per command."""
    used = Counter(op for op, _ in commands)
    attributes = Counter(f"{op}:{c}" for op, c in commands if op in ATTRIBUTE_OPERATIONS)
    return dict(operations={str(k): used[k] for k in sorted(used)}, attributes=dict(sorted(attributes.items())),
                unknown_operations=sorted(used.keys() - OPERATIONS))


def read(raw, module, formats, parser):
    """The whole path from file bytes to a verified object, plus a receipt without any game values."""
    content = inflate(raw)
    version = admit(content, formats, parser)
    check_order(version, module.Version)
    dat, changed = decode(content, module)
    return dat, dict(
        schema=SCHEMA, dat_version=dat.version, parser_sha256=parser, file_sha256=sha256(raw).hexdigest(),
        file_bytes=len(raw), content_bytes=len(content), rewritten_pointers=changed,
        **usage([(c.type, c.c) for effect in dat.effects for c in effect.effect_commands]))
