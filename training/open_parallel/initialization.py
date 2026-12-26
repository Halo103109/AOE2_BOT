"""Read exactly the inputs of a producer's initialization, without changing its code.

The reference command imports archive.read by value and calls Path.read_bytes itself.
Keep those adapters local to the producer's private tool module. In particular, never
patch pathlib, gzip or the process's open function.
"""
from contextlib import contextmanager
import json
from pathlib import Path
from threading import RLock

from . import inventory, safeio, source
from .source import require

PROFILE_FILES = ('match.rules.json', 'combined.json')
_LOCK = RLock()


class Inputs:
    def __init__(self, producer):
        self.producer = producer
        self.stamps = {}

    def pin(self, path, *, single=False):
        path = Path(path).absolute()
        info = safeio.info(path)
        require(not single or info.st_nlink == 1, f'linked migration control: {path}')
        stamp = safeio.stamp(info)
        require(not stamp[0] and stamp == self.stamps.get(path, stamp), f'initialization input changed: {path}')
        self.stamps[path] = stamp
        return path

    def check(self):
        for path, stamp in self.stamps.items():
            require(safeio.stamp(safeio.info(path)) == stamp, f'initialization input changed: {path}')

    def stamp(self, path):
        path = Path(path).absolute()
        require(path in self.stamps, f'unexpected initialization path {path}')
        return self.stamps[path]

    def archive(self, path, expected=None):
        return inventory.metadata(self.producer, path, self.stamp(path), expected)

    def sheet(self, path):
        sheets = self.producer.sheets
        path = Path(path).absolute()
        require(sheets.FOLDER in path.parents and '..' not in path.parts, 'only a committed sheet may be used')
        self.pin(path)
        return sheets.check(json.loads(safeio.read(path, self.stamp(path))))

    @contextmanager
    def sheets(self):
        """owner/claim also read the other committed sheets to detect collisions."""
        sheets = self.producer.sheets
        with _LOCK:
            original = sheets.load
            sheets.load = self.sheet
            try:
                yield
            finally:
                sheets.load = original

    def cells(self, base, names, *, orders=False):
        """The producer's _home, _own and Watch constructor need only these controls."""
        allowed = set()
        for name in names:
            for home in inventory.homes(base, name):
                for rel in source.COPIES if orders else source.COPIES[:1]:
                    allowed.add(self.pin(home/rel))
        return self.cell_reads(allowed)

    @contextmanager
    def cell_reads(self, allowed):
        def stamp(path):
            require(Path(path).absolute() in allowed, f'unexpected cell control {path}')
            return self.stamp(path)

        def read(path, expected=None):
            return inventory.metadata(self.producer, path, stamp(path), expected)

        def describe(path):
            desc = safeio.describe(path, stamp(path))
            return desc['bytes'], desc['sha256']

        archive, tool = self.producer.archive, self.producer.tool
        with _LOCK:
            original, file_desc = archive.read, getattr(tool, '_file_desc', None)
            archive.read = read
            if file_desc:
                tool._file_desc = describe
            try:
                yield
            finally:
                archive.read = original
                if file_desc:
                    tool._file_desc = file_desc

    @contextmanager
    def reference(self, profile, *, home=None, plan=None):
        """Bind before registered/prepare. Remote build needs no local reservations."""
        prod = self.producer
        ref = prod.pilot.reference
        profiles = {self.pin(Path(profile)/name) for name in PROFILE_FILES}
        reservations = set()
        protocol = None
        if home is not None:
            protocol = self.pin(home/'protocol.json.gz')
            for group in prod.sheets.study.assignments(plan).values():
                for seed in group:
                    require(type(seed) is int, 'invalid opening seed')
                    reservations.add(self.pin(home.parent/'openings'/f'{seed}.json.gz'))

        def read(path, expected=None):
            path = Path(path).absolute()
            require(path == protocol or path in reservations and prod.protocol.fingerprint(expected),
                    f'unexpected reference input {path}')
            return self.archive(path, expected)

        inputs = self

        class ReferencePath(type(Path())):
            def is_file(self):
                # prepare checks the protocol and reservations before invoking read.
                # Leave the producer's trusted simulator checkout check intact.
                path = self.absolute()
                if path == protocol or path in reservations:
                    return safeio.stamp(safeio.info(path)) == inputs.stamp(path)
                return super().is_file()

            def read_bytes(self):
                require(self.absolute() in profiles, f'unexpected profile input {self}')
                return safeio.read(self, inputs.stamp(self))

        with _LOCK:
            original = ref.read, ref.Path
            ref.read, ref.Path = read, ReferencePath
            try:
                yield read
                if home is None:  # Part checks all its inputs after reading the order.
                    self.check()
            finally:
                ref.read, ref.Path = original

    def remote(self, meta, binding, order_digest=None):
        """Read the two pack members only. The worker can derive the exact order from the binding."""
        protocol, order = [self.pin(meta/name) for name in source.COPIES]
        frozen = self.archive(protocol, binding['study'])
        if order_digest is None:
            prod = self.producer
            wanted = dict(prod.pilot._order(frozen, prod.pilot._jobs(frozen)), code=binding['code'])
            order_digest = prod.digest(wanted)
        return frozen, self.archive(order, order_digest)
