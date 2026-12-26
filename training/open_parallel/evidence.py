"""Which recorded games may be judged: only those whose present files passed the check of their identity.

The producer's rules read every cell of the sheet to say whether a cell is decided and which one is next.
They believe a summary that names the right job. So before their answer counts here, every recorded game
they read must have passed `Part.inspect` with exactly the bytes that lie there now. A game that lacks
files, was never checked or has other files since is unknown: no failure, no pass and no reason to skip.
"""
from __future__ import annotations

from pathlib import Path
import zlib

from . import cache, ledger, source

CHECK = 'recorded-identity.v1'       # what was asked. Results noted under another name are checked again
DAMAGE = (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error)


class Evidence:
    """The notes of all desks of this data root, compared with the files. Only reads."""
    def __init__(self, part):
        audit = getattr(part, 'history', None)
        studies = [part.home.name, *audit.cell_names] if audit is not None else None
        self.part, self.known = part, ledger.checked(part.base, CHECK, studies)
        self.hashed, self.used = {}, {}

    def _describe(self, path):
        """Hashed again only when the file is another one or was touched."""
        path = Path(path)
        s = path.stat()
        stamp = s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino
        if self.hashed.get(path, (None,))[0] != stamp:
            self.hashed[path] = stamp, ledger.describe(path)
        return self.hashed[path][1]

    def describe_path(self, path):
        return self._describe(path)

    def prefetch(self, paths):
        """Hash many uncached paths in parallel with real SHA-256 and record their current stat stamps."""
        todo = []
        stamps = {}
        for p in paths:
            p = Path(p)
            if p in stamps:
                continue
            try:
                s = p.stat()
            except OSError:
                continue
            stamp = s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino
            if self.hashed.get(p, (None,))[0] != stamp:
                stamps[p] = stamp
                todo.append(p)
        if not todo:
            return
        descs = cache.describe_many(todo)
        for p, desc in descs.items():
            try:
                s = p.stat()
                after = s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino
            except OSError:
                continue
            if after == stamps[p]:
                self.hashed[p] = after, desc

    def files(self, folder):
        """The three files of a recorded game, by their bytes."""
        return {n: self._describe(folder/n) for n in source.FILES}

    def holds(self, part, position, folder):
        return self.files(folder) in self.known.get((part.home.name, position), ())

    def use(self, part, position, folder, files):
        """These files passed the check, and this call relies on them until it ends."""
        self.known.setdefault((part.home.name, position), []).append(files)
        self.used[part.name, position] = folder, files

    def lost(self):
        """Games this call relies on whose files are no longer those that were checked.

        Always hashes real bytes on disk (never relying on stat/mtime/ctime stamps).
        """
        history = getattr(self.part, 'history', None)
        fresh = history.unchanged() if history and history.active else {}
        if not self.used:
            return []
        paths = []
        for folder, _ in self.used.values():
            for n in source.FILES:
                p = folder/n
                if p.is_file():
                    paths.append(p)
        paths = [p for p in paths if p not in fresh]
        if paths:
            try:
                fresh.update(cache.describe_many(paths))
            except OSError:
                for p in dict.fromkeys(paths):
                    try:
                        fresh[p] = ledger.describe(p)
                    except OSError:
                        pass
        out = []
        for key, (folder, files) in self.used.items():
            same = True
            for n in source.FILES:
                p = folder/n
                desc = fresh.get(p)
                if desc is None:
                    same = False
                    break
                if desc != files.get(n):
                    same = False
                    break
            if not same:
                out.append(key)
        return out

    def gaps(self, part):
        """(positions that lack files, positions whose present files prove nothing yet)."""
        recorded = part.recorded()              # hundreds of summaries, validated once per schedule SHA-256
        broken = part.broken(recorded)
        broken_set = set(broken)
        to_hash = []
        for i, folder in recorded.items():
            if i in broken_set:
                continue
            to_hash.extend(folder/n for n in source.FILES)
            if part.source.proofs is None:
                pf = part.home/part.proof_path(i, source.FORKS)
                if pf.is_file():
                    to_hash.append(pf)
                    to_hash.append(part.home/'protocol.json.gz')
                    to_hash.append(part.home/'pilot/order.json.gz')
                    to_hash.append(part.home/'reference'/part.jobs[i-1]['split']/source.SCHEDULE)
        if to_hash:
            self.prefetch(to_hash)

        def missing(lookup=None):
            return [i for i, folder in recorded.items() if i not in broken_set
                    and not (self.holds(part, i, folder)
                             and ((lookup and lookup(i, folder) is not None) or self._proof(part, i)))]

        if part is self.part and getattr(part, 'history', None) is not None and part.source.proofs is None:
            with part.history.report() as lookup:
                return broken, missing(lookup)
        return broken, missing()

    def _proof(self, part, position):
        """The first producer takes any file that names the summary for a fork proof, later ones compare it whole."""
        try:
            history = getattr(self.part, 'history', None)
            if history is not None and part is not self.part and part.source.proofs is None:
                history.prime_legacy(part, position, part._state_of(position)[2])
            part.trusted(position, describe=self._describe)
        except DAMAGE:
            return False
        return True

    def route(self):
        """The next step of the sheet as its rules see it, or what keeps them from being asked."""
        part, blocked = self.part, {}
        if part.sheet is None:
            return None
        for p in ([part] if part.watch is not None else [])+part.others():
            try:
                broken, unverified = self.gaps(p)
            except DAMAGE as e:
                blocked[p.name] = dict(reason=f'{type(e).__name__}: {e}'[:512])
                continue
            if broken or unverified:
                blocked[p.name] = dict(incomplete=broken, unverified=unverified)
        if blocked:
            return dict(status='blocked', next=None, blocked=blocked)
        try:
            step = part.step()
        except ValueError as e:
            return dict(status='blocked', next=None, reason=str(e)[:512])
        return {k: step[k] for k in ('status', 'next', 'cell', 'mode', 'path')}
