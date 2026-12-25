"""Strict DAT reading in three tiers. None of them uses game data.

Bytes: hand-written bytes and the standard library. Substitute: a small lenient parser written for
this file. Real parser: genieutils-py 0.1.2 on synthetic files, skipped if it is not on this computer.
A real, legally installed DAT has to be read on the owner's computer, see docs/sim-data.md.
"""
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
import zlib

from tests import conversion_stub, dat_stub as stub, intake_stub
from tools import conversion_release as release
from tools import dat_strict as strict
from tools import sim_data as data

FORMATS = {(8, 9): "reviewed"}


class ByteTests(unittest.TestCase):
    """Container and version field, without any parser."""
    raw = b"nine byte"

    def refuse(self, message, call, *args):
        with self.assertRaisesRegex(strict.DatError, message):
            call(*args)

    def test_one_complete_stream(self):
        self.assertEqual(strict.inflate(stub.pack(self.raw)), self.raw)
        self.assertEqual(strict.inflate(stub.pack(self.raw), limit=9), self.raw)
        self.refuse("exceeds 8", strict.inflate, stub.pack(self.raw), 8)
        self.refuse("exceeds 1000", strict.inflate, stub.pack(bytes(1 << 20)), 1000)

    def test_unexplained_tail(self):
        packed = stub.pack(self.raw)
        for tail in (b"\0", b"\0" * 16, b"unexpected bytes", packed, packed[:3]):
            with self.subTest(tail=tail):
                # The standard call returns the same nine bytes and does not mention the tail.
                self.assertEqual(zlib.decompress(packed + tail, wbits=-15), self.raw)
                self.refuse(f"{len(tail)} unexplained bytes", strict.inflate, packed + tail)

    def test_truncated_or_damaged_stream(self):
        packed = stub.pack(bytes(range(256)) * 9)
        for size in (0, 2, 5, 9, len(packed) // 2, len(packed) - 1):
            with self.subTest(size=size):
                self.refuse("truncated|damaged", strict.inflate, packed[:size])
        self.refuse("damaged", strict.inflate, b"\xff" * 20)
        self.refuse("truncated|damaged", strict.inflate, zlib.compress(self.raw))      # another container
        open_stream = zlib.compressobj(wbits=-15)
        flushed = open_stream.compress(self.raw) + open_stream.flush(zlib.Z_SYNC_FLUSH)
        self.assertEqual(zlib.decompressobj(wbits=-15).decompress(flushed), self.raw)  # all data, no end
        self.refuse("truncated", strict.inflate, flushed)

    def test_versions_are_numbers(self):
        self.assertEqual(strict.admit(b"VER 8.9\0rest", FORMATS, "reviewed"), (8, 9))
        self.assertLess("VER 10.0", "VER 8.9")
        self.assertGreater(strict.number(b"VER 10.0"), strict.number(b"VER 8.9\0"))
        for field, message in ((b"VER 9.0\0", "9.0, newer than"), (b"VER 10.0", "10.0, newer than"),
                               (b"VER 8.10", "8.10, newer than"), (b"VER 8.8\0", "8.8, not one of"),
                               (b"VER 7.7\0", "7.7, not one of"), (b"VER 8.x\0", "invalid"), (b"VER 8.09", "invalid"),
                               (b"VER 08.9", "invalid"), (b"ver 8.9\0", "invalid"), (b"VER 8.9 ", "invalid"),
                               (b"VER\0 8.9", "invalid"), (bytes(8), "invalid"), (b"VER 8.9", "ends inside")):
            with self.subTest(field=field):
                self.refuse(message, strict.admit, field, FORMATS, "reviewed")
        self.refuse("another parser", strict.admit, b"VER 8.9\0", FORMATS, "other")

    def test_a_parser_that_orders_text_is_not_trusted_with_two_digits(self):
        versions = [Obj(value=v) for v in ("UNDEFINED", "VER 7.7", "VER 8.8", "VER 8.9")]
        strict.check_order((8, 9), versions)
        self.refuse("would order VER 10.0 wrongly", strict.check_order, (10, 0), versions)
        self.refuse("would order VER 8.10 wrongly", strict.check_order, (8, 10), versions)

    def test_the_published_pin_is_the_only_admitted_format(self):
        pin = data.load(data.PIN)
        self.assertEqual(data.FORMATS, {strict.number(pin["dat_version"].encode()): pin["parser"]["sha256"]})


class Lenient:
    """Reads like the original handler: a slice past the end is short and no error is raised."""

    def __init__(self, content):
        self.content, self.offset = content, 0

    def consume_range(self, length):
        self.offset += length
        return self.content[self.offset - length:self.offset]

    def read_int_16(self, signed=True):
        return int.from_bytes(self.consume_range(2), "little", signed=signed)

    def read_int_32_array(self, size):
        return [int.from_bytes(self.consume_range(4), "little", signed=True) for _ in range(size)]

    def read_class_array_with_pointers(self, class_, size, pointers):
        return [class_.from_bytes(self) if p else None for p in pointers]


class Graphic:
    @staticmethod
    def from_bytes(source):
        return source.read_int_16()


class Other(Graphic):
    pass


def substitute(kind=Graphic, lossy=False):
    """Layout: version, number of slots, their pointers, one number for each used slot, two numbers."""
    class DatFile:
        @classmethod
        def from_bytes(cls, source):
            dat = cls()
            dat.version = bytes(source.consume_range(8)).rstrip(b"\0").decode()
            pointers = source.read_int_32_array(source.read_int_16())
            dat.slots = source.read_class_array_with_pointers(kind, len(pointers), pointers)
            dat.tail, dat.effects = [source.read_int_16(), source.read_int_16()], []
            return dat

        def to_bytes(self):
            used = [s for s in self.slots if s is not None]
            return b"".join([self.version.encode().ljust(8, b"\0"), struct.pack("<h", len(self.slots)),
                             *(struct.pack("<i", s is not None) for s in self.slots),
                             struct.pack(f"<{len(used)}h", *used),
                             struct.pack("<2h", self.tail[0], 0 if lossy else self.tail[1])])
    return Obj(DatFile=DatFile, ByteHandler=Lenient, Version=[Obj(value="VER 8.9")])


def toy(pointers=(1, 0, 1), tail=(5, 6)):
    used = [10 + i for i, p in enumerate(pointers) if p]
    return (b"VER 8.9\0" + struct.pack("<h", len(pointers)) + struct.pack(f"<{len(pointers)}i", *pointers)
            + struct.pack(f"<{len(used)}h", *used) + struct.pack("<2h", *tail))


class SubstituteTests(unittest.TestCase):
    """The checks around a parser, always run."""

    def test_complete_input(self):
        dat, receipt = strict.read(stub.pack(toy()), substitute(), FORMATS, "reviewed")
        self.assertEqual((dat.slots, dat.tail), ([10, None, 12], [5, 6]))
        self.assertEqual(receipt["rewritten_pointers"], {"Graphic": 0, "Unit": 0})
        self.assertEqual(receipt["file_sha256"], sha256(stub.pack(toy())).hexdigest())

    def test_every_cut_and_every_extra_byte(self):
        whole, module = toy(), substitute()
        for size in range(8, len(whole)):
            with self.subTest(size=size), self.assertRaises(strict.DatError):
                strict.decode(whole[:size], module)
        # Without the bounds, a cut inside the last number is reported as a success.
        source = Lenient(memoryview(whole[:-2]))
        self.assertEqual(module.DatFile.from_bytes(source).tail, [5, 0])
        for extra in (1, 16):
            self.assertRaisesRegex(strict.DatError, f"{extra} unread bytes", strict.decode, whole + bytes(extra), module)

    def test_only_a_used_pointer_may_change(self):
        dat, changed = strict.decode(toy((0x1234567, 0, -3)), substitute())
        self.assertEqual((dat.slots, changed), ([10, None, 12], {"Graphic": 2, "Unit": 0}))
        self.assertRaisesRegex(strict.DatError, "unexplained difference at offset 28", strict.decode, toy(),
                               substitute(lossy=True))
        self.assertRaisesRegex(strict.DatError, "unreviewed pointer array of Other", strict.decode, toy(),
                               substitute(Other))

    def test_56_bytes_cut_at_every_place(self):
        whole, module = toy((1, 0x5EED, 1, 1, -1, 0, 0, 0)), substitute()
        self.assertEqual(len(whole), 56)
        self.assertEqual(strict.decode(whole, module)[1], {"Graphic": 2, "Unit": 0})
        for size in range(8, 56):
            with self.subTest(size=size), self.assertRaises(strict.DatError):
                strict.decode(whole[:size], module)
        self.assertRaisesRegex(strict.DatError, "56 unread bytes", strict.decode, whole + whole, module)

    def test_a_shorter_or_longer_result_names_its_first_difference(self):
        """The common part is equal. The search for a differing byte used to end in StopIteration."""
        for change, written, part in (
                (lambda raw: raw[:-1], 29, "Graphic"), (lambda raw: raw + b"\0", 31, "Graphic"),
                (lambda raw: raw[:9], 9, "header")):
            module = substitute()
            encode = module.DatFile.to_bytes
            module.DatFile.to_bytes = lambda dat: change(encode(dat))
            with self.subTest(written=written):
                message = (f"^unexplained difference at offset {min(written, 30)} in {part}: "
                           f"the parser writes {written} bytes back, 30 expected$")
                self.assertRaisesRegex(strict.DatError, message, strict.decode, toy(), module)

    def test_first_difference(self):
        for a, b, at in ((b"123", b"1234", 3), (b"", b"1", 0), (b"123", b"124", 2), (b"12", b"32222", 0),
                         (b"1", b"1", 1), (b"12345678", b"1234567890", 8), (b"123456789", b"12345678x0", 8)):
            for block in (1, 4, 8, 1 << 16):
                with self.subTest(a=a, b=b, block=block):
                    self.assertEqual(strict.first_difference(a, b, block), at)
                    self.assertEqual(strict.first_difference(bytearray(b), a, block), at)

    def test_implausible_counts(self):
        # Four slots still fit into the file, so that error only shows up in the records behind them.
        for count, message in ((-1, "implausible count"), (32767, "implausible count"), (4, "0 are left")):
            damaged = toy()[:8] + struct.pack("<h", count) + toy()[10:]
            with self.subTest(count=count):
                self.assertRaisesRegex(strict.DatError, message, strict.decode, damaged, substitute())


class LineTests(unittest.TestCase):
    def read(self, *rows):
        return data.unit_lines(json.dumps(dict(UnitLines=[dict(LineID=k, IDChain=v) for k, v in rows])), 2000)

    def test_a_shared_rank_and_a_shared_object_stay_legal(self):
        rows = [(-299, [4, 24, 492]), (7, [1258, 35, 422]), (8, [35])]
        self.assertEqual(self.read(*rows), ([(str(k), v) for k, v in rows], []))
        self.assertEqual(data.shared_lines({"7": [1258, 35], "8": [35]}), {"35": ["7", "8"]})

    def test_an_object_shared_with_a_dropped_line_stays_visible(self):
        raw = intake_stub.table()
        found = data.line_audit(raw, 2000, {1258, 4})
        self.assertEqual((found["source"], found["kept"]), (dict(lines=3, shared={"35": ["-291", "33"]}),
                                                            dict(lines=2, shared={})))
        self.assertEqual((found["dropped_lines"], found["hidden_by_filter"], found["problems"]), (["33"], ["35"], []))
        self.assertEqual(found["file_sha256"], sha256(raw).hexdigest())
        both = data.line_audit(raw, 2000, {1258, 35, 4})             # both lines stay, so nothing is hidden
        self.assertEqual((both["kept"], both["hidden_by_filter"]), (both["source"], []))
        none = data.line_audit(intake_stub.table([(7, [1258, 35]), (8, [4])]), 2000, {4})
        self.assertEqual((none["source"]["shared"], none["dropped_lines"], none["hidden_by_filter"]), ({}, ["7"], []))
        twice = data.line_audit(intake_stub.table([(7, [35, 35]), (8, [2000])]), 2000, {35})
        self.assertEqual(twice["source"]["shared"], {})              # repeated in one line is not shared
        self.assertEqual(twice["problems"], ["line 7 repeats a member", "line 8 names an object outside the DAT"])

    def test_doubtful_tables(self):
        for message, *rows in (("line 1 is listed twice", (1, [4]), (1, [24])), ("repeats a member", (1, [4, 24, 4])),
                               ("outside", (1, [4, 2000])), ("outside", (1, [-1])), ("outside", (1, ["4"])),
                               ("malformed", (1, [])), ("malformed", ("1", [4])), ("malformed", (True, [4]))):
            with self.subTest(rows=rows):
                self.assertRegex(str(self.read(*rows)[1]), message)
        self.assertIn("repeated key", str(data.unit_lines('{"UnitLines":[{"LineID":1,"LineID":2,"IDChain":[4]}]}', 9)))

    def test_refused_unless_the_output_is_already_pinned(self):
        raw = json.dumps(dict(UnitLines=[dict(LineID=1, IDChain=[4]), dict(LineID=1, IDChain=[5])])).encode()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "unitlines.json"
            path.write_bytes(raw)
            self.assertRaisesRegex(ValueError, "listed twice", data.checked_lines, path, 9)
            pin = data.load(data.PIN)
            pin["inventory"]["files"][data.DAT + "/unitlines.json"] = sha256(raw).hexdigest()
            with patch.object(data, "load", lambda path: pin), contextlib.redirect_stderr(io.StringIO()) as notes:
                self.assertEqual(data.checked_lines(path, 9), [("1", [4]), ("1", [5])])
            self.assertIn("listed twice", notes.getvalue())


class IntakeTests(unittest.TestCase):
    """What a refused or accepted DAT leaves behind. The decoder is replaced."""
    receipt = dict(file_sha256="0" * 64, unknown_operations=[])

    def ingest(self, root, build, inventory, **receipt):
        """The pinned Build with replaced rules. Other builds: intake_stub.ingest."""
        cache, _ = conversion_stub.cache(build)
        with (patch.object(data, "inventory", lambda game: inventory),
              patch.object(data, "decode_dat", lambda *a: (Obj(version="VER 8.9"), {**self.receipt, **receipt})),
              patch.object(data, "extract", lambda *a: cache), patch.object(data, "audit", lambda *a: {"build": build}),
              patch.object(data, "checked", lambda *a: {"build": build}), patch.object(data, "labels", lambda path: {}),
              patch.object(release, "census", lambda *a: conversion_stub.census(cache))):
            return release.ingest(Path("game"), build, wheel=Path("wheel"), root=root)

    def test_a_new_build_keeps_its_receipt_and_the_pinned_folder_its_files(self):
        with TemporaryDirectory() as tmp:
            new = intake_stub.ingest(tmp)
            files, meta = release.load(new, conversion_stub.BUILD, release.SOURCE)
            receipt = intake_stub.reading(files["rules.json"])
            self.assertEqual(files["intake.json"]["dat"], dict(receipt, **data.admission(receipt)))
            self.assertEqual(release.standing(conversion_stub.BUILD, files, meta), ("strict", []))
            old = self.ingest(Path(tmp), 188329, release.binding(188329)[0]["inventory"])
            self.assertEqual({p.name for p in old.iterdir()},
                             {"pin.json", "rules.json", "audit.json", "census.json", release.MANIFEST})

    def test_unknown_operations_stop_every_file_but_the_pinned_one(self):
        with TemporaryDirectory() as tmp:
            self.assertRaisesRegex(ValueError, r"unknown effect operations \[200\]", intake_stub.ingest, tmp,
                                   unknown_operations=[200])
            pin = release.binding(188329)[0]["inventory"]
            # The pinned file inside another installation. Its exception belongs to Build 188329 alone.
            seen = intake_stub.inventory(intake_stub.cache()[0])
            seen["files"][data.RULES] = pin["files"][data.RULES]
            self.assertRaisesRegex(ValueError, "does not pass its own check: .*'not_admitted'", intake_stub.ingest, tmp,
                                   observed=seen, clean=False, file_sha256=pin["files"][data.RULES])
            self.assertFalse((Path(tmp) / "releases").exists())
            self.ingest(Path(tmp), 188329, pin, unknown_operations=[200], file_sha256=pin["files"][data.RULES])


@unittest.skipUnless(stub.AVAILABLE, stub.REASON)
class ParserTests(unittest.TestCase):
    """The unmodified genieutils-py on a synthetic 8.9 file."""

    @classmethod
    def setUpClass(cls):
        cls.lib, cls.content = stub.module(), stub.content()
        source = strict.reader(cls.lib.ByteHandler)(memoryview(cls.content))
        cls.dat = cls.lib.DatFile.from_bytes(source)
        cls.starts, cls.pointers = [start for start, _ in source.sections], source.pointers
        cls.tree = next(start for start, name in source.sections if name == "TechTree")

    def plain(self, content):
        return self.lib.DatFile.from_bytes(self.lib.ByteHandler(memoryview(content)))

    def refuse(self, content, message=""):
        with self.assertRaisesRegex(strict.DatError, message):
            strict.decode(content, self.lib)

    def rewritten(self, change):
        dat = self.plain(self.content)
        change(dat)
        return dat.to_bytes()

    def test_same_result_as_the_plain_parser(self):
        dat, receipt = strict.read(stub.pack(self.content), self.lib, FORMATS, "reviewed")
        self.assertEqual(dat, self.plain(self.content))
        self.assertEqual([len(u.creatable.train_locations) for u in dat.civs[1].units if u], [0, 2])
        self.assertEqual(receipt["operations"], {"3": 1, "4": 1})
        self.assertEqual((receipt["attributes"], receipt["unknown_operations"]), ({"4:0": 1}, []))

    def test_known_formats_of_the_parser_are_ordered_like_numbers(self):
        strict.check_order((8, 9), self.lib.Version)
        self.assertRaises(strict.DatError, strict.check_order, (10, 0), self.lib.Version)

    def test_a_cut_technology_tree(self):
        empty = self.rewritten(lambda d: d.tech_tree.building_connections.clear())
        self.assertEqual(len(empty) - self.tree, 9)
        for size in (0, 2, 5):
            # The plain parser reads the missing numbers as zero.
            self.assertEqual(self.plain(empty[:self.tree + size]).tech_tree, self.plain(empty).tech_tree)
            self.refuse(empty[:self.tree + size], "left at offset .* in TechTree")
        strict.decode(empty[:self.tree + 9], self.lib)
        for size in (0, 2, 5, 9):
            self.refuse(self.content[:self.tree + size])

    def test_cuts_in_every_section_and_extra_bytes(self):
        for start in {*self.starts, *(s + n for s in self.starts for n in (-1, 1, 2, 5)), len(self.content) - 1}:
            if 8 <= start < len(self.content):
                with self.subTest(start=start):
                    self.refuse(self.content[:start])
        self.plain(self.content + bytes(16))
        self.refuse(self.content + bytes(16), "16 unread bytes")

    def test_pointer_rewrite_is_the_only_accepted_difference(self):
        self.assertEqual([(kind, len(v)) for kind, _, v in self.pointers], [("Graphic", 3), ("Unit", 3), ("Unit", 3)])
        changed = bytearray(self.content)
        for _, start, _ in self.pointers:
            struct.pack_into("<i", changed, start, 0x5EED5EED)
        self.assertNotEqual(self.plain(changed).to_bytes(), bytes(changed))
        dat, count = strict.decode(bytes(changed), self.lib)
        self.assertEqual((dat, count), (self.dat, {"Graphic": 1, "Unit": 2}))
        for value in (0, 1):                                      # another slot is used, so the layout moves
            wrong = bytearray(self.content)
            struct.pack_into("<i", wrong, self.pointers[0][1] + 4 * value, value)
            self.refuse(bytes(wrong))

    def test_a_value_that_the_parser_drops(self):
        at = self.content.index(b"\x60\x0a\x07\x00soldier")
        padded = self.content[:at + 2] + struct.pack("<h", 9) + b"soldier\0\0" + self.content[at + 11:]
        self.assertEqual(self.plain(padded).civs[0].units[1].name, "soldier")
        self.refuse(padded, "unexplained difference at offset .* in Civ")

    def test_damaged_marker_text_and_count(self):
        at = self.content.index(b"\x60\x0a\x07\x00soldier")
        self.refuse(self.content[:at] + b"\0" + self.content[at + 1:], "missing string marker")
        self.refuse(self.content[:at + 4] + b"\xff" + self.content[at + 5:], "UnicodeDecodeError")
        self.refuse(self.content[:self.pointers[0][1] - 2] + b"\xff\xff" + self.content[self.pointers[0][1]:],
                    "implausible count -1")

    def test_from_a_file_to_a_receipt(self):
        """The real entry point. With a source folder instead of the wheel, only the pinned digest is replaced."""
        digest = stub.wheel_hash()
        odd = self.rewritten(lambda d: setattr(d.effects[0].effect_commands[0], "type", 200))
        with (TemporaryDirectory() as tmp, patch.object(data, "WHEEL_HASH", digest),
              patch.object(data, "FORMATS", {(8, 9): digest})):
            path, receipt = Path(tmp) / "small.dat", {}
            path.write_bytes(stub.pack(self.content))
            self.assertEqual(data.read_dat(path, stub.wheel(), receipt), self.dat)
            self.assertEqual(receipt["dat_version"], "VER 8.9")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                data.main(["dat", str(path), "--wheel", str(stub.wheel())])
            self.assertEqual(json.loads(out.getvalue()), receipt)
            # Read completely but not admitted: the same receipt, another state, another exit status.
            path.write_bytes(stub.pack(odd))
            with (contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit) as end):
                data.main(["dat", str(path), "--wheel", str(stub.wheel())])
            refused = json.loads(out.getvalue())
            self.assertEqual((end.exception.code, refused["unknown_operations"]), (data.NOT_PASSED, [200]))
            self.assertEqual(refused["states"], dict(structure="complete", conversion="refused",
                                                     behavior="not_assessed"))
            for message, raw in (("16 unexplained", stub.pack(self.content) + bytes(16)),
                                 ("truncated", stub.pack(self.content)[:-9]),
                                 ("10.0, newer", stub.pack(b"VER 10.0" + self.content[8:])),
                                 ("8.8, not one of", stub.pack(b"VER 8.8\0" + self.content[8:])),
                                 (r"unknown effect operations \[200\]", stub.pack(odd))):
                with self.subTest(message):
                    path.write_bytes(raw)
                    self.assertRaisesRegex(strict.DatError, message, data.read_dat, path, stub.wheel())
                    with (contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
                          self.assertRaises(SystemExit) as end):
                        data.main(["dat", str(path), "--wheel", str(stub.wheel())])
                    self.assertEqual(end.exception.code, data.NOT_PASSED if "200" in message else 2)
            with patch.object(strict, "MAX_STREAM", 8):
                self.assertRaisesRegex(strict.DatError, "file exceeds", data.read_dat, path, stub.wheel())


if __name__ == "__main__":
    unittest.main()
