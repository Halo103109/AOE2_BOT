"""What importing a result pack still has to write, asked of the file system before every write.

The sums are upper bounds in blocks and inodes of the file system that holds the study. They count every copy,
folder, note and journal line that may lie there at one time. They leave out the result pack, which is there
already, and the second names of a file, which take no blocks. So a pack is started only if it can be finished,
and an import that other programs crowd out stops before the reserve of the machine is touched.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from . import closure, coordinator, guard, ledger, source

ROW = 2048                  # one line of the journal, without the files it names
NOTE = 4096                 # one small JSON file that says who did what
SCRATCH = 128 << 10         # task, log and report of one replay, which writes nothing else
SCRATCH_FILES = 8
# Folders that the first file of a phase needs and all others share. They are a phase of their own.
SHARED = dict(open=4,       # helpers, the folder of this import, its tmp and extracted
              stages=1, locks=3, proofs=1, attempts=2, study=8)
PROOF = 4096                # before the proof is known. Afterwards its real size counts


def packed(value):
    """Bytes of this value as an artifact of the archive, rather too many than too few."""
    return len(gzip.compress(json.dumps(value).encode(), 3))+256


class Cost:
    """Bytes on this file system and inodes."""
    def __init__(self, block, size=0, inodes=0):
        self.block, self.size, self.inodes = block, size, inodes

    def __add__(self, other):
        return Cost(self.block, self.size+other.size, self.inodes+other.inodes)

    def __mul__(self, times):
        return Cost(self.block, self.size*times, self.inodes*times)

    def whole(self, size):
        return -(-size//self.block)*self.block


class Costs:
    """Prices of the things an import writes."""
    def __init__(self, block):
        self.block, self.none = block, Cost(block)

    def file(self, size):
        """One more block than its content, for the map of a file in many pieces."""
        return Cost(self.block, self.none.whole(size)+self.block, 1)

    def folders(self, count):
        return Cost(self.block, count*self.block, count)

    def lines(self, size):
        return Cost(self.block, self.none.whole(size))

    def unpack(self, members):
        parents = {str(p) for m in members for p in Path(m['path']).parents if str(p) != '.'}
        return sum((self.file(m['size']) for m in members), self.folders(len(parents)))

    def stage(self, copies):
        """attempt/study/pilot and reference/split/games/artifact with the two frozen copies."""
        return sum(map(self.file, copies), self.folders(7))

    def receipt(self):
        """The note of a finished replay, the lock of its job and its lines in the journal."""
        return self.file(NOTE)+self.file(0)+self.lines(3*ROW)

    def replay(self):
        return Cost(self.block, self.none.whole(SCRATCH), SCRATCH_FILES)

    def proof(self, size):
        return self.file(size)+self.folders(5)

    def attempt(self, files):
        """The folders of an attempt, its two notes, its lock and the lines that name its files."""
        named = len(json.dumps(files))
        return self.folders(8)+self.file(NOTE+named)+self.file(NOTE)+self.file(0)+self.lines(2*(ROW+named))

    def placed(self, files):
        """The folder of a game in the study, and the lines about the game and its proof."""
        return self.folders(2)+self.lines(4*(ROW+len(json.dumps(files))))

    def closing(self, games, recordings, tasks, workers):
        """Datasets take about what their recordings take. Twice that, and each file has blocks and an inode."""
        return (Cost(self.block, 2*self.none.whole(recordings), 0)+self.file(self.block)*(games*tasks)
                + self.file(8192*games)*(tasks+3)+self.folders(3*tasks+8)+self.replay()*workers)


class Bill:
    def spend(self, phase, size=0, inodes=0):
        """This much of a phase is on the disk now, so what is free no longer includes it."""
        left = self.bill[phase]
        self.bill[phase] = Cost(left.block, max(0, left.size-size), max(0, left.inodes-inodes))

    def paid(self, phase, cost):
        self.spend(phase, cost.size, cost.inodes)

    def done(self, *phases):
        for phase in phases:
            self.bill.pop(phase, None)


class Space(Bill):
    """The bill of one import. Every phase is dropped from it once its files are written."""
    def __init__(self, coord, costs):
        self.coord, self.costs, self.bill = coord, costs, {}

    def need(self):
        return sum(self.bill.values(), self.costs.none)

    def describe(self):
        """What was missing, in numbers, for the person who has to make room."""
        need = self.need()
        return dict(needed_bytes=need.size, needed_inodes=need.inodes, reserve_bytes=self.coord.limits.disk,
                    reserve_inodes=coordinator.INODE_RESERVE, free_bytes=coordinator._disk_free(self.coord.part.home),
                    free_inodes=coordinator._inodes_free(self.coord.part.home))

    def short(self, size=0, *, replay=False):
        need = self.need()
        return 'signal' if self.coord.signals else self.coord._shortage(
            extra_disk=need.size+need.whole(size), extra_inodes=need.inodes, replay=replay)

    def check(self, size=0):
        """Before every write: it and the rest of the bill still fit, and nobody asked to stop."""
        why = self.short(size)
        if why:
            raise guard.Paused(why)


def plan(coord, part, tasks, members, prefixes, *, record_bytes, replays):
    """The bill of importing these tasks. members are the checked entries of the archive, nothing is unpacked yet."""
    costs = Costs(guard.block(part.home))
    space = Space(coord, costs)
    files, schedules, recordings = {}, {}, {}
    for m in members:
        prefix, _, rel = m['path'].partition('/reference/')
        if rel:
            pos = prefixes[prefix]
            files.setdefault(pos, {})['reference/'+rel] = dict(bytes=m['size'], sha256=m['sha256'])
            if rel.endswith('/recording.json.gz'):
                recordings[pos] = m['size']
    for t in tasks:
        if t['split'] not in schedules:
            schedules[t['split']] = packed(part.schedule(t['split']))
    waiting = waiting_games(coord)
    space.stage_cost = costs.stage([packed(value) for value in (part.frozen, part.order)])
    space.schedule_cost = {split: costs.file(size) for split, size in schedules.items()}
    proof = {'pilot/'+max(source.FOLDERS.values(), key=len)+'/'+'0'*72: dict(bytes=PROOF, sha256='0'*64)}
    attempts = [costs.attempt(files.get(t['ordinal'], {})) for t in tasks]+[costs.attempt(proof)]*len(recordings)
    space.place_cost = {t['ordinal']: costs.placed(files.get(t['ordinal'], {})) for t in tasks}
    space.place_cost.update({p: costs.placed(a.files) for p, a in waiting.items() if p not in space.place_cost})
    split_cost = {}
    for split in {t['split'] for t in tasks}:
        closes = closing(part, split, recordings, waiting)
        if closes is not None:
            split_cost[split] = costs.closing(len(part._split_positions[split]), closes, len(closure.split_tasks(split)),
                                              coord.limits.workers)
    space.split_cost = split_cost
    # The record of the shard is written whole beside the old one, before and after the games are placed.
    space.record_cost = costs.file(record_bytes+2*NOTE*len(tasks))
    space.bill.update(
        {name: costs.folders(count) for name, count in SHARED.items()},
        unpack=costs.unpack(members),
        stage=sum((space.schedule_cost[t['split']] for t in tasks), space.stage_cost*len(tasks)),
        replay=replaying(space, replays, 0),
        proof=costs.proof(PROOF)*len(recordings),
        commit=sum(attempts, space.record_cost*2+costs.lines(4*ROW)),
        place=sum(space.place_cost.values(), costs.none),
        close=sum(split_cost.values(), costs.none))
    return space


def replaying(space, left, active):
    """Replays that have no receipt yet. Scratch of the running ones is on the disk already."""
    beside = max(0, min(space.coord.limits.workers, left)-active)
    return space.costs.receipt()*left+space.costs.replay()*beside


def waiting_games(coord):
    """{position: Attempt} of games that were staged here and wait for an earlier one."""
    closed = {r['attempt'] for r in ledger.events(coord.desk.folder)[0]
              if r['event'] in ('published', 'refused', 'superseded')}
    return {a.task['position']: a for a in coord.desk.attempts(skip_closed=closed)
            if a.task.get('kind') == source.GAME and a.result is not None and a.folder.name not in closed}


def closing(part, split, recordings, waiting):
    """Bytes of all recordings of a partition that this import may complete, or None if it cannot."""
    if (part.home/'reference'/split/'counts.json.gz').is_file():
        return None
    total = 0
    for pos in part._split_positions[split]:
        folder = part.folder(pos)
        if pos in recordings:
            total += recordings[pos]
        elif part.state(pos) == 'played':
            total += os.path.getsize(part.home/folder/'recording.json.gz')
        elif pos in waiting and (waiting[pos].stage/folder/'recording.json.gz').is_file():
            total += os.path.getsize(waiting[pos].stage/folder/'recording.json.gz')
        else:
            return None
    return total


def reserve_pieces(room, count):
    """Extra locks, journal lines and simultaneous scratch for independent parent/fork helpers.

    Ordinary replaying() still covers the whole-game notes. Keep this conservative extra
    allocation until the join, including while a helper is writing its result.
    """
    slots = min(count, room.coord.limits.workers)
    room.bill['pieces'] = room.costs.receipt()*count + room.costs.replay()*slots


class RemoteSpace(Bill):
    """Price the outstanding remote copies. Recheck actual output sizes at write time."""
    def __init__(self, path, floor):
        self.path = Path(path)
        while not self.path.exists():
            self.path = self.path.parent
        self.floor = floor
        self.costs = Costs(guard.block(self.path))
        self.bill = {}

    def check(self, extra=None):
        need = sum(self.bill.values(), extra or self.costs.none)
        if coordinator._disk_free(self.path) < self.floor + need.size:
            raise guard.Paused('low-disk')
        free = coordinator._inodes_free(self.path)
        if free is not None and free < coordinator.INODE_RESERVE + need.inodes:
            raise guard.Paused('low-inodes')

    def game(self, frozen, task, split, metadata):
        """One live game's checkpoints, ready manifests, claims, logs, assembly and scratch.

        The observations are unknown before play. Size the menu from the frozen settings,
        then reprice the actual materialized observations before each write and join.
        """
        c = self.costs
        settings = frozen['plan'].get('settings', {})
        probes = len(settings.get('probes', ())) + int(settings.get('screen_probe', False))
        choices = probes * settings.get('alternatives', 0)
        units = (1 + choices)*(1 + int(task['require_fork_replay'])) if split else 1
        checkpoints = (c.file(metadata+SCRATCH)+c.file(NOTE))*probes if split else c.none
        runs = (c.replay()+c.folders(3)+c.file(0)+c.file(metadata+SCRATCH)+c.file(NOTE)*5)*units
        return c.stage([metadata, metadata])+c.file(metadata+SCRATCH)*5+checkpoints+runs+c.lines(ROW*units*3)

    def assembly(self, folder):
        c = self.costs
        # The old stage may still exist as study.lost-* during recovery.
        sizes = [p.stat().st_size for p in folder.glob('*/*.json.gz')]
        sizes.extend(p.stat().st_size for p in folder.glob('*/probes/*.json.gz'))
        return c.folders(9)+c.file(sum(sizes)*2)+c.file(NOTE)*9


def remote_archive_write(write, room, lock_path):
    """Serialize check + install among simultaneous remote writers, including the assembler."""
    import fcntl

    def checked(path, value):
        # gzip's stored-block overhead and the producer's seal fit this bound.
        size = len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf8'))
        c = room.costs
        extra = c.file(size+size//100+NOTE)+c.folders(sum(not p.exists() for p in Path(path).parents))
        with open(lock_path, 'ab') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            room.check(extra)
            return write(path, value)
    return checked
