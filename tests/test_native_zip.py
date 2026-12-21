from io import BytesIO
import stat
import struct
import unittest
from unittest import mock
import warnings
import zipfile

from tools.native_zip import MAX_PER, NativeZipError, make_zip, read_zip

PER = b"(defrule (true) => (do-nothing))\n"
AI = "resources/_common/ai/AB-Core.ai"
PERP = "resources/_common/ai/AB-Core.per"


def craft(entries, method=zipfile.ZIP_STORED):
    out = BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(out, "w", method) as archive:
            for entry, data in entries:
                archive.writestr(entry, data)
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


class MakeZipTests(unittest.TestCase):
    def test_round_trip_and_layout(self):
        blob = make_zip("AB-Core", b"", PER)
        self.assertEqual(read_zip(blob, "AB-Core"),
                         {"AB-Core.ai": b"", "AB-Core.per": PER})
        infos = zipfile.ZipFile(BytesIO(blob)).infolist()
        self.assertEqual([i.filename for i in infos], [AI, PERP])
        for info in infos:
            self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
            self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
            self.assertTrue(stat.S_ISREG(info.external_attr >> 16))

    def test_deterministic(self):
        self.assertEqual(make_zip("a_1", b"", PER), make_zip("a_1", b"", PER))
        self.assertNotEqual(make_zip("a_1", b"", PER), make_zip("a_2", b"", PER))

    def test_rejects_bad_name(self):
        for name in ("", "a/b", "../x", "a b", "a.b", "é", "x" * 65, None, b"ab"):
            with self.subTest(name=name), self.assertRaises(NativeZipError):
                make_zip(name, b"", PER)

    def test_rejects_bad_payload(self):
        cases = [(b"x", PER), ("", PER), (b"", b""), (b"", b" \n\t"),
                 (b"", b"a\x00b"), (b"", b"\xff\xfe"), (b"", "text"),
                 (b"", b"a\x1bb"), (b"", b"a" * (MAX_PER + 1))]
        for ai, per in cases:
            with self.subTest(ai=ai, per=per[:8]), self.assertRaises(NativeZipError):
                make_zip("AB", ai, per)

    def test_accepts_max_size(self):
        per = b"a" * MAX_PER
        self.assertEqual(read_zip(make_zip("AB", b"", per), "AB")["AB.per"], per)

    def test_no_disk_access(self):
        with mock.patch("builtins.open", side_effect=AssertionError("disk")):
            read_zip(make_zip("AB", b"", PER), "AB")


class ReadZipTests(unittest.TestCase):
    def rejects(self, blob, name="AB-Core"):
        with self.assertRaises(NativeZipError):
            read_zip(blob, name)

    def test_accepts_deflated(self):
        blob = craft([(AI, b""), (PERP, PER)], zipfile.ZIP_DEFLATED)
        self.assertEqual(read_zip(blob, "AB-Core")["AB-Core.per"], PER)

    def test_rejects_wrong_entries(self):
        for entries in ([(AI, b""), (PERP, PER), ("readme.txt", b"x")],
                        [(PERP, PER)],
                        [(AI, b""), (PERP, PER), ("resources/", b"")],
                        [("AB-Core/1/" + AI, b""), ("AB-Core/1/" + PERP, PER)],
                        [(AI, b""), (PERP, PER), (PERP, PER)],
                        [(AI, b""), (PERP, PER), ("../evil.per", PER)],
                        [(AI, b""), ("/" + PERP, PER)]):
            with self.subTest(entries=[e for e, _ in entries]):
                self.rejects(craft(entries))
        self.rejects(make_zip("AB-Core", b"", PER), "AB-Other")

    def test_rejects_bad_content(self):
        self.rejects(craft([(AI, b"x"), (PERP, PER)]))
        self.rejects(craft([(AI, b""), (PERP, b"  ")]))
        self.rejects(craft([(AI, b""), (PERP, b"a\x00")]))

    def test_rejects_oversize_even_if_compressed(self):
        big = b"a" * (MAX_PER + 1)
        self.rejects(craft([(AI, b""), (PERP, big)], zipfile.ZIP_DEFLATED))

    def test_rejects_encrypted(self):
        self.rejects(set_flag(make_zip("AB-Core", b"", PER), 0x1))

    def test_rejects_symlink(self):
        link = zipfile.ZipInfo(PERP)
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.rejects(craft([(AI, b""), (link, b"/etc/passwd")]))

    def test_rejects_garbage(self):
        for blob in (b"", b"not a zip", make_zip("AB-Core", b"", PER)[:40],
                     bytearray(make_zip("AB-Core", b"", PER))):
            with self.subTest(blob=bytes(blob[:8])):
                self.rejects(blob)


if __name__ == "__main__":
    unittest.main()
