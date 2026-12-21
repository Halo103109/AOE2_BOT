from io import BytesIO
import stat
import struct
import unittest
from unittest import mock
import warnings
import zipfile

from tools import native_zip
from tools.xs_archive import (
    MAX_BLOB,
    MAX_NAME,
    MAX_PER,
    MAX_XS,
    MODE,
    STAMP,
    XsArchiveError,
    make_zip,
    read_zip,
)

PER = b"(defrule (true) => (do-nothing))\n"
XS = b"void main() {\n\t// xs rule\r\n}\n"
AI = "resources/_common/ai/AB-Core.ai"
PERP = "resources/_common/ai/AB-Core.per"
XSP = "resources/_common/xs/AB-Core.xs"


def make_info(path, *, stamp=STAMP, system=3, attr=MODE,
              method=zipfile.ZIP_STORED, extra=b"", comment=b"",
              internal_attr=0):
    info = zipfile.ZipInfo(path, stamp)
    info.create_system = system
    info.external_attr = attr
    info.compress_type = method
    info.extra = extra
    info.comment = comment
    info.internal_attr = internal_attr
    return info


def craft(entries, method=zipfile.ZIP_STORED, archive_comment=b""):
    out = BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(out, "w", method) as archive:
            for entry, data in entries:
                if isinstance(entry, zipfile.ZipInfo):
                    archive.writestr(entry, data)
                else:
                    archive.writestr(make_info(entry, method=method), data)
            if archive_comment:
                archive.comment = archive_comment
    return out.getvalue()


def set_flag(blob, bit):
    data = bytearray(blob)
    for sig, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        at = data.find(sig)
        while at >= 0:
            flag = struct.unpack_from("<H", data, at + offset)[0]
            struct.pack_into("<H", data, at + offset, flag | bit)
            at = data.find(sig, at + 4)
    return bytes(data)


def insert_gap_before_second_entry(blob, gap=b"GAP!"):
    first = blob.find(b"PK\x03\x04")
    second = blob.find(b"PK\x03\x04", first + 4)
    cd = blob.find(b"PK\x01\x02")
    eocd = blob.rfind(b"PK\x05\x06")
    out = bytearray(blob[:second] + gap + blob[second:])
    shift = len(gap)
    cd_pos = cd + shift
    eocd_pos = eocd + shift
    pos = cd_pos
    idx = 0
    while pos < eocd_pos:
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", out, pos + 28)
        if idx >= 1:
            rel_off = struct.unpack_from("<I", out, pos + 42)[0]
            struct.pack_into("<I", out, pos + 42, rel_off + shift)
        pos += 46 + name_len + extra_len + comment_len
        idx += 1
    struct.pack_into("<I", out, eocd_pos + 16, cd_pos)
    return bytes(out)


class MakeZipTests(unittest.TestCase):
    def test_round_trip_and_layout(self):
        blob = make_zip("AB-Core", b"", PER, XS)
        got = read_zip(blob, "AB-Core")
        self.assertEqual(got, {
            "AB-Core.ai": b"",
            "AB-Core.per": PER,
            "AB-Core.xs": XS,
        })
        self.assertEqual(list(got.keys()), ["AB-Core.ai", "AB-Core.per", "AB-Core.xs"])
        with zipfile.ZipFile(BytesIO(blob)) as archive:
            self.assertEqual(archive.comment, b"")
            infos = archive.infolist()
            self.assertEqual([i.filename for i in infos], [AI, PERP, XSP])
            for info in infos:
                self.assertEqual(info.date_time, STAMP)
                self.assertEqual(info.create_system, 3)
                self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
                self.assertEqual(info.external_attr, MODE)
                self.assertEqual(info.flag_bits, 0)
                self.assertEqual(info.extra, b"")
                self.assertEqual(info.comment, b"")

    def test_deterministic(self):
        a = make_zip("a_1", b"", PER, XS)
        b = make_zip("a_1", b"", PER, XS)
        self.assertEqual(a, b)
        self.assertNotEqual(a, make_zip("a_2", b"", PER, XS))
        self.assertNotEqual(a, make_zip("a_1", b"", PER, b"int x = 1;\n"))

    def test_xs_allowed_ascii_chars(self):
        printable = bytes(range(0x20, 0x7F)) + b"\t\r\n"
        blob = make_zip("AB-Core", b"", PER, printable)
        self.assertEqual(read_zip(blob, "AB-Core")["AB-Core.xs"], printable)

    def test_rejects_bad_name(self):
        for name in ("", "a/b", "../x", "a b", "a.b", "AB\n", "é",
                     "x" * (MAX_NAME + 1), None, b"ab", 123):
            with self.subTest(name=name), self.assertRaises(ValueError):
                make_zip(name, b"", PER, XS)

    def test_rejects_bad_ai_and_per(self):
        cases = [
            (b"x", PER, XS),
            ("", PER, XS),
            (bytearray(), PER, XS),
            (b"", b"", XS),
            (b"", b" \n\t", XS),
            (b"", b"a\x00b", XS),
            (b"", b"\xff\xfe", XS),
            (b"", "text", XS),
            (b"", bytearray(PER), XS),
            (b"", b"a\x1bb", XS),
            (b"", b"a" * (MAX_PER + 1), XS),
        ]
        for ai, per, xs in cases:
            with self.subTest(ai=ai, per=per[:8]), self.assertRaises(ValueError):
                make_zip("AB", ai, per, xs)

    def test_rejects_bad_xs(self):
        bad_controls = [
            b"a" + bytes([code]) + b"b"
            for code in (*range(0x00, 0x09), 0x0B, 0x0C, *range(0x0E, 0x20), 0x7F)
        ]
        cases = [
            b"",
            b" \t\r\n ",
            "void main() {}",
            bytearray(XS),
            memoryview(XS),
            None,
            b"a\x80b",
            "// 中文\n".encode("utf-8"),
            b"\xff",
            b"a" * (MAX_XS + 1),
            *bad_controls,
        ]
        for xs in cases:
            with self.subTest(xs=repr(xs)[:32]), self.assertRaises(ValueError):
                make_zip("AB", b"", PER, xs)

    def test_accepts_max_boundaries(self):
        name = "x" * MAX_NAME
        per = b"a" * MAX_PER
        xs = b"b" * MAX_XS
        blob = make_zip(name, b"", per, xs)
        self.assertLessEqual(len(blob), MAX_BLOB)
        got = read_zip(blob, name)
        self.assertEqual(got[name + ".ai"], b"")
        self.assertEqual(got[name + ".per"], per)
        self.assertEqual(got[name + ".xs"], xs)

    def test_no_disk_access(self):
        with mock.patch("builtins.open", side_effect=AssertionError("disk")):
            read_zip(make_zip("AB", b"", PER, XS), "AB")

    def test_preserves_two_file_native_zip_api(self):
        two = native_zip.make_zip("AB-Core", b"", PER)
        self.assertEqual(native_zip.read_zip(two, "AB-Core"),
                         {"AB-Core.ai": b"", "AB-Core.per": PER})
        three = make_zip("AB-Core", b"", PER, XS)
        with self.assertRaises(ValueError):
            read_zip(two, "AB-Core")
        with self.assertRaises(ValueError):
            native_zip.read_zip(three, "AB-Core")


class ReadZipTests(unittest.TestCase):
    def rejects(self, blob, name="AB-Core"):
        with self.assertRaises(XsArchiveError) as ctx:
            read_zip(blob, name)
        self.assertIsInstance(ctx.exception, ValueError)

    def rejects_before_open(self, blob, name="AB-Core"):
        with mock.patch.object(
            zipfile.ZipFile, "open", side_effect=AssertionError("read before check")
        ):
            self.rejects(blob, name)

    def test_rejects_compressed_before_read(self):
        all_deflated = craft([(AI, b""), (PERP, PER), (XSP, XS)], zipfile.ZIP_DEFLATED)
        self.rejects_before_open(all_deflated)
        xs_deflated = craft([
            (make_info(AI), b""),
            (make_info(PERP), PER),
            (make_info(XSP, method=zipfile.ZIP_DEFLATED), XS),
        ])
        self.rejects_before_open(xs_deflated)
        big_deflated = craft(
            [(AI, b""), (PERP, PER), (XSP, b"a" * (MAX_XS + 1))],
            zipfile.ZIP_DEFLATED,
        )
        self.rejects_before_open(big_deflated)

    def test_rejects_oversize_and_kind_before_read(self):
        self.rejects_before_open(craft([(AI, b"x"), (PERP, PER), (XSP, XS)]))
        self.rejects_before_open(
            craft([(AI, b""), (PERP, PER), (XSP, b"a" * (MAX_XS + 1))])
        )
        self.rejects_before_open(
            craft([(AI, b""), (PERP, b"a" * (MAX_PER + 1)), (XSP, XS)])
        )
        symlink = make_info(XSP, attr=(stat.S_IFLNK | 0o777) << 16)
        self.rejects_before_open(craft([(AI, b""), (PERP, PER), (symlink, b"/etc/passwd")]))
        dir_info = make_info(XSP, attr=(stat.S_IFDIR | 0o755) << 16)
        self.rejects_before_open(craft([(AI, b""), (PERP, PER), (dir_info, b"")]))
        win_info = make_info(XSP, system=0, attr=0)
        self.rejects_before_open(craft([(AI, b""), (PERP, PER), (win_info, XS)]))
        no_kind = make_info(XSP, attr=0o644 << 16)
        self.rejects_before_open(craft([(AI, b""), (PERP, PER), (no_kind, XS)]))

    def test_rejects_encrypted_and_flags_before_read(self):
        base = make_zip("AB-Core", b"", PER, XS)
        for bit in (0x1, 0x40, 0x800):
            with self.subTest(bit=hex(bit)):
                self.rejects_before_open(set_flag(base, bit))

    def test_rejects_mismatched_stored_sizes_before_read(self):
        data = bytearray(make_zip("AB-Core", b"", PER, XS))
        cd = data.find(b"PK\x01\x02")
        # Tamper file_size in first CD entry so file_size != compress_size
        struct.pack_into("<I", data, cd + 24, 1)
        self.rejects_before_open(bytes(data))

    def test_rejects_wrong_entries_paths_duplicates_and_order(self):
        cases = [
            [(AI, b""), (PERP, PER)],
            [(PERP, PER), (XSP, XS)],
            [(AI, b""), (PERP, PER), (XSP, XS), ("readme.txt", b"x")],
            [(AI, b""), (PERP, PER), (XSP, XS), ("resources/", b"")],
            [(AI, b""), (PERP, PER), (XSP, XS), (XSP, XS)],
            [(AI, b""), (PERP, PER), ("../evil.xs", XS)],
            [(AI, b""), (PERP, PER), ("resources/_common/xs/../xs/AB-Core.xs", XS)],
            [(AI, b""), (PERP, PER), ("/" + XSP, XS)],
            [(AI, b""), (PERP, PER), ("\\" + XSP, XS)],
            [(AI, b""), (PERP, PER), ("C:" + XSP, XS)],
            [(AI, b""), (PERP, PER), ("resources/_common/ai/AB-Core.xs", XS)],
            [("AB-Core/1/" + AI, b""), ("AB-Core/1/" + PERP, PER), ("AB-Core/1/" + XSP, XS)],
            [(PERP, PER), (AI, b""), (XSP, XS)],
            [(AI, b""), (XSP, XS), (PERP, PER)],
            [(XSP, XS), (PERP, PER), (AI, b"")],
        ]
        for entries in cases:
            with self.subTest(entries=[e for e, _ in entries]):
                self.rejects_before_open(craft(entries))
        # Build then alter BOTH stored names. ZipInfo(...) would otherwise
        # canonicalize the malformed test case before it reaches the reader.
        valid = make_zip("AB-Core", b"", PER, XS)
        self.rejects_before_open(valid.replace(XSP.encode(), XSP.replace("/", "\\").encode()))
        self.rejects_before_open(valid, "AB-Other")

    def test_rejects_bad_name_on_read(self):
        blob = make_zip("AB-Core", b"", PER, XS)
        for name in ("", "../AB-Core", "AB Core", "x" * 65, None, b"AB-Core"):
            with self.subTest(name=name):
                self.rejects_before_open(blob, name)

    def test_rejects_bad_content_in_canonical_zip(self):
        self.rejects(craft([(AI, b""), (PERP, b"  "), (XSP, XS)]))
        self.rejects(craft([(AI, b""), (PERP, b"a\x00"), (XSP, XS)]))
        self.rejects(craft([(AI, b""), (PERP, b"\xff"), (XSP, XS)]))
        self.rejects(craft([(AI, b""), (PERP, PER), (XSP, b"  \n\t")]))
        self.rejects(craft([(AI, b""), (PERP, PER), (XSP, b"a\x00b")]))
        self.rejects(craft([(AI, b""), (PERP, PER), (XSP, b"a\x1bb")]))
        self.rejects(craft([(AI, b""), (PERP, PER), (XSP, b"a\x80b")]))

    def test_rejects_non_canonical_headers_and_trailers(self):
        base = make_zip("AB-Core", b"", PER, XS)
        # Prefix and suffix bytes
        self.rejects(b"JUNK" + base)
        self.rejects(base + b"\x00")
        self.rejects(base + b"trailing")
        # Inter-entry gap with adjusted central directory offsets
        self.rejects(insert_gap_before_second_entry(base))
        # Archive EOCD comment
        self.rejects_before_open(
            craft([(AI, b""), (PERP, PER), (XSP, XS)], archive_comment=b"comment")
        )
        # Non-canonical entry metadata
        self.rejects_before_open(craft([
            (make_info(AI), b""),
            (make_info(PERP), PER),
            (make_info(XSP, stamp=(2024, 1, 1, 0, 0, 0)), XS),
        ]))
        self.rejects_before_open(craft([
            (make_info(AI), b""),
            (make_info(PERP), PER),
            (make_info(XSP, attr=(stat.S_IFREG | 0o755) << 16), XS),
        ]))
        self.rejects_before_open(craft([
            (make_info(AI), b""),
            (make_info(PERP), PER),
            (make_info(XSP, extra=b"\xab\xcd\x00\x00"), XS),
        ]))
        self.rejects_before_open(craft([
            (make_info(AI), b""),
            (make_info(PERP), PER),
            (make_info(XSP, comment=b"entry"), XS),
        ]))
        self.rejects_before_open(craft([
            (make_info(AI), b""),
            (make_info(PERP), PER),
            (make_info(XSP, internal_attr=1), XS),
        ]))
        # Local file header tampered (mod time differs from CD)
        tampered_lfh = bytearray(base)
        tampered_lfh[10] ^= 0x01
        self.rejects(bytes(tampered_lfh))
        # Payload bit flip (CRC corruption)
        at = base.find(XS)
        self.assertGreater(at, 0)
        corrupted = bytearray(base)
        corrupted[at] ^= 0x01
        self.rejects(bytes(corrupted))

    def test_rejects_oversize_blob_and_garbage(self):
        base = make_zip("AB-Core", b"", PER, XS)
        for blob in (
            b"",
            b"not a zip",
            base[:40],
            base[:-1],
            bytearray(base),
            memoryview(base),
            "not bytes",
            None,
            b"x" * (MAX_BLOB + 1),
        ):
            with self.subTest(blob=type(blob).__name__):
                self.rejects(blob)


if __name__ == "__main__":
    unittest.main()
