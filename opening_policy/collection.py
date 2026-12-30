"""Adapt one immutable group to the existing bounded coordinator. No second queue.

An attempted game owns its slot even if the child dies before writing a receipt.
Only parent-verified resource qualifications and matching materials can be used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
from hashlib import file_digest
import os

from land_ppo import resources
from pi_parallel import runner
from pi_parallel.store import _archive, _directory, _file, _locked, _sync
from training.loop import archive
from training.loop.protocol import digest, fingerprint, require

VERSION = "campaign-dispatch-1"


def checksum(path):
    _file(path)
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def _one(root, binding, play, i, job):
    """Spawn callback. Never publish parent approval or reuse an existing attempt."""
    folder = root / "played" / str(i)
    folder.mkdir(mode=0o700)
    _sync(folder.parent)
    claim = dict(manifest=binding, position=i, job=digest(job), pid=os.getpid())
    archive.write(folder / "claim.json.gz", claim)
    _sync(folder)
    _archive(folder, "claim.json.gz", digest(claim))
    body = play(folder, i, job)
    archive.write(folder / "result.json.gz", body)
    _sync(folder)
    return dict(job=digest(job), receipt=_proof(folder), recovery=False)


def _proof(folder):
    return digest((VERSION, checksum(folder / "claim.json.gz"), checksum(folder / "result.json.gz")))


@dataclass(frozen=True)
class Accepted:
    position: int
    target: str
    qualification: str
    receipt: dict
    resource: dict


def _eligible(rows, prior):
    # A missing process proof or a failure is never a time-limit game.
    require(all(row.target in ("win", "draw", "loss", "unresolved") for row in rows),
            "HOLD: invalid outcome")
    if prior is not None:
        require(type(prior) is int and prior >= 0, "invalid unresolved count")
        if prior + sum(row.target == "unresolved" for row in rows) >= 2:
            # Coordinator clears waiting and lets already-running siblings finish.
            raise runner.ParentFailed("HOLD: fewer than eleven natural endings possible")


class Group:
    """A single group of 1..12 positions. The caller locks the overall campaign."""
    def __init__(self, root, jobs, limits, *, plan, phase, play, audit):
        require(fingerprint(plan) and type(phase) is str and phase and callable(play)
                and callable(audit), "unbound group")
        self.root, self.jobs, self.limits = root, tuple(jobs), limits
        self.manifest = dict(schema=VERSION, plan=plan, phase=phase,
                             jobs=self.jobs, limits=asdict(limits))
        self.binding = digest(self.manifest)
        self.worker = partial(_one, root, self.binding, play)
        self.audit = audit
        self._cache = {}

    def _verify(self, i, job):
        folder = self.root / "played" / str(i)
        _directory(folder)
        claim = _archive(folder, "claim.json.gz")
        body = _archive(folder, "result.json.gz")
        pid = claim["pid"]
        require(type(pid) is int and pid > 0 and digest(claim) == digest(dict(
            manifest=self.binding, job=digest(job), position=i, pid=pid)), "foreign worker claim")
        target = self.audit(folder, i, job, body)
        proof = _proof(folder)
        self._cache[i] = (pid, proof, target, body)
        return proof

    def _accept(self, i, row):
        pid, proof, target, body = self._cache[i]
        require(row["pid"] == pid and row["receipt"] == proof and not row["recovery"]
                and row["manifest"] == self.binding and row["position"] == i,
                "HOLD: worker proof is not from this dispatch")
        return Accepted(i, target, digest(row), body, row)

    def verified(self):
        """Read only. Include starts that never reached the callback in the HOLD check."""
        root = self.root
        _directory(root)
        _archive(root, "manifest.json.gz", self.binding)
        _directory(root / "played")
        evidence = resources.verified(root, self.jobs, self.limits,
                                      binding=self.binding, verify=self._verify)
        starts = list((root / "attempts").glob("*/*.start.json.gz"))
        workers = {p.name for p in (root / "workers").glob("*")}
        require(len(starts) == len(evidence) and workers == {str(i) for i in evidence}
                and {p.name for p in (root / "played").iterdir()} == workers,
                "HOLD: attempted position lacks positive resource evidence")
        return tuple(self._accept(i, evidence[i]) for i in sorted(evidence))

    def run(self, *, prior_unresolved=None):
        root = self.root
        root.mkdir(mode=0o700, exist_ok=True)
        with _locked(root, "group-busy"):
            if not any(root.iterdir()):
                archive.write(root / "manifest.json.gz", self.manifest)
                (root / "played").mkdir(mode=0o700)
                _sync(root)
                _sync(root.parent)
            rows = list(self.verified())
            _eligible(rows, prior_unresolved)
            if len(rows) == len(self.jobs):
                return tuple(rows)

            def publish(i, job, evidence):
                rows.append(self._accept(i, evidence))
                _eligible(rows, prior_unresolved)

            budget = runner.Budget(root, self.limits)
            resources.ResourceDispatch(root, self.jobs, budget, {r.position for r in rows},
                                       binding=self.binding, worker=self.worker,
                                       verify=self._verify, publish=publish).run()
            result = self.verified()
            require(len(result) == len(self.jobs), "incomplete group")
            _eligible(result, prior_unresolved)
            return result
