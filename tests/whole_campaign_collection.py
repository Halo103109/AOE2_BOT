"""Integration checks with isolated bookkeeping, actual spawned children and tiny fixture updates.

No registry entry is created. No authorized play or actual training data is used.
"""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pi_parallel.runner import Budget, Limits, ParentFailed
from training.loop.protocol import digest, require
from opening_policy import optimizer as opt
from opening_policy.collection import Group, _eligible
from opening_policy.native import Native
from opening_policy.rollout import _inventory, _learn, run
from opening_policy.small_batch import first_batch
from opening_policy.treasury import FARM_MIXED
from tests import test_campaign_archive as fixtures, test_campaign_optimizer as samples


def _status(folder, i, job):
    if job["outcome"] == "crash":
        raise SystemExit(3)
    return dict(pid=os.getpid(), outcome=job["outcome"], job=digest(job))


def _check(folder, i, job, body):
    require(body["job"] == digest(job) and body["outcome"] == job["outcome"]
            and body["pid"] != os.getpid(), "not a child completion")
    return body["outcome"]


def _group(root, targets):
    jobs = tuple(dict(index=i, outcome=target) for i, target in enumerate(targets))
    return Group(root, jobs, Limits(workers=1), plan=digest(("counter-only", jobs)),
                 phase="counts", play=_status, audit=_check)


class Admission(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_two_clock_endings_stop_waiting_and_do_not_reopen_at_restart(self):
        root = self.root / "two"
        targets = ("unresolved", "unresolved", "win")
        for _ in range(2):
            with self.assertRaisesRegex(ParentFailed, "eleven"):
                _group(root, targets).run(prior_unresolved=0)
            rows = _group(root, targets).verified()
            self.assertEqual([x.position for x in rows], [1, 2])
            self.assertFalse((root / "played" / "3").exists())
            self.assertEqual(len(list((root / "attempts").iterdir())), 1)

    def test_gate_censor_carries_over_and_cross_opponent_result_does_not_decide_signal(self):
        for first in (("loss", "loss"), ("win", "loss"), ("unresolved", "win")):
            rows = _group(self.root / digest(first), first).run(prior_unresolved=0)
            self.assertEqual(tuple(r.target for r in rows), first)
        later = _group(self.root / "later", ("unresolved", "win"))
        with self.assertRaisesRegex(ParentFailed, "eleven"):
            later.run(prior_unresolved=1)
        self.assertEqual(len(later.verified()), 1)
        self.assertFalse((later.root / "played" / "2").exists())
        with self.assertRaisesRegex(ValueError, "invalid outcome"):
            _eligible((replace(rows[0], target="failure"),), 0)

    def test_crash_after_claim_is_not_a_game_timeout_or_permission_to_retry(self):
        group = _group(self.root / "crash", ("crash", "win"))
        with self.assertRaisesRegex(ParentFailed, "worker failed"):
            group.run(prior_unresolved=0)
        with self.assertRaisesRegex(ValueError, "HOLD"):
            group.run(prior_unresolved=0)
        self.assertTrue((group.root / "played" / "1" / "claim.json.gz").exists())
        self.assertFalse((group.root / "played" / "2").exists())
        self.assertFalse((group.root / "qualified" / "1.json.gz").exists())

    def test_orphan_record_and_lost_first_group_block_before_new_slots(self):
        directory = self.root / "records"
        directory.mkdir()
        groups = tuple(_group(self.root / part, ("win",)) for part in ("first", "rest"))
        self.assertEqual(_inventory(groups, directory), ((), ()))
        unused = directory / "orphan.jsonl.gz"
        unused.touch()
        with self.assertRaisesRegex(ValueError, "unqualified"):
            _inventory(groups, directory)
        unused.rename(self.root / "first-two.json.gz")
        with self.assertRaisesRegex(ValueError, "prior stage"):
            _inventory(groups, directory)


class Recovery(TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.ArchiveTests.setUpClass()
        cls.model = fixtures.ArchiveTests.actor

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_missing_review_or_changed_plan_spends_no_output_or_attempt(self):
        plan = first_batch(build=digest("not-authorized"), before=self.model.version, seed=3,
                           stream=77, resample_seed=12, exposed=(), ttl=24, save_ticks=180,
                           exclusive=FARM_MIXED, diversions=True, survey=True)
        output = self.root / "cannot-start"
        for key in (plan.digest, digest("wrong")):
            with self.assertRaises(ValueError):
                run(output, plan, self.model, expected=key, lookup=lambda actual: None)
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, "wrong source"):
            Native.bind(plan, None, self.root, self.model)

    def test_campaign_refuses_other_checkouts_and_ancestor_archives_before_registration(self):
        from land_ppo.store import campaign_output
        # This root is deliberately outside all Git checkouts. Other diagnostics can use
        # the larger filesystem for real resource limits without weakening this assertion.
        with TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            safe = root / "clean" / "results"
            self.assertEqual(campaign_output(safe), safe)
            self.assertFalse(safe.exists())
            cases = (".git", "git-file", "dangling-git", "land-ppo.json.gz", "pi-ppo-resume.json.gz",
                     "pi-ppo.json.gz", "g-run.json.gz", "protocol.json.gz", "batch.json.gz",
                     ".pi-owner-previous")
            for i, marker in enumerate(cases):
                with self.subTest(marker=marker):
                    parent = root / str(i)
                    parent.mkdir()
                    if marker == ".git":
                        (parent / marker).mkdir()
                    elif marker == "git-file":
                        (parent / ".git").write_text("gitdir: ../other")
                    elif marker == "dangling-git":
                        (parent / ".git").symlink_to(parent / "missing")
                    else:
                        (parent / marker).touch()
                    output = parent / "ordinary-name" / "next"
                    with patch("opening_policy.rollout._preflight",
                               side_effect=AssertionError("passed output guard")):
                        with self.assertRaisesRegex(ValueError, "separate output|nested campaign"):
                            run(output, None, None, expected=None, lookup=None)
                    self.assertFalse(output.parent.exists())
            # The original lock/registration in the exact output is needed for a restart.
            safe.mkdir(parents=True)
            (safe / ".pi-owner-original").mkdir()
            (safe / "batch.json.gz").touch()
            self.assertEqual(campaign_output(safe), safe)

    def test_fixture_updates_resume_only_from_complete_external_stamps(self):
        pairs = samples.synthetic(self.root, self.model)
        contract = opt.Contract.fixtures(pairs)
        root = self.root / "steps"
        budget = Budget(self.root, Limits(workers=1))
        args = (root, contract, self.model, self.root, None, budget)
        last, history = _learn(*args)
        self.assertEqual((last.epoch, len(history)), (2, 2))
        self.assertNotEqual(last.candidate, self.model.version)
        with patch.object(opt, "advance", side_effect=AssertionError("repeated optimizer step")):
            self.assertEqual(_learn(*args), (last, history))
        (root / "2.stamp.json.gz").rename(self.root / "held")
        with self.assertRaisesRegex(ValueError, "unpinned"):
            _learn(*args)
