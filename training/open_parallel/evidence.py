"""Which recorded games may be judged: only those whose present files passed the check of their identity.

The producer's rules read every cell of the sheet to say whether a cell is decided and which one is next.
They believe a summary that names the right job. So before their answer counts here, every recorded game
they read must have passed `Part.inspect` with exactly the bytes that lie there now. A game that lacks
files, was never checked or has other files since is unknown: no failure, no pass and no reason to skip.
"""
from __future__ import annotations

import zlib

from . import ledger, source

CHECK = 'recorded-identity.v1'       # what was asked. Results noted under another name are checked again
DAMAGE = (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error)


class Evidence:
    """The notes of all desks of this data root, compared with the files. Only reads."""
    def __init__(self, part):
        self.part, self.known = part, ledger.checked(part.base, CHECK)
        self.hashed, self.used = {}, {}

    def _describe(self, path):
        """Hashed again only when the file is another one or was touched."""
        s = path.stat()
        stamp = s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino
        if self.hashed.get(path, (None,))[0] != stamp:
            self.hashed[path] = stamp, ledger.describe(path)
        return self.hashed[path][1]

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
        """Games this call relies on whose files are no longer those that were checked."""
        out = []
        for key, (folder, files) in self.used.items():
            try:
                same = self.files(folder) == files
            except OSError:
                same = False
            if not same:
                out.append(key)
        return out

    def gaps(self, part):
        """(positions that lack files, positions whose present files prove nothing yet)."""
        recorded = part.recorded()              # hundreds of summaries, so they are read once
        broken = part.broken(recorded)
        return broken, [i for i, folder in recorded.items() if i not in broken
                        and not (self.holds(part, i, folder) and self._proof(part, i))]

    @staticmethod
    def _proof(part, position):
        """The first producer takes any file that names the summary for a fork proof, later ones compare it whole."""
        try:
            part.trusted(position)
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
