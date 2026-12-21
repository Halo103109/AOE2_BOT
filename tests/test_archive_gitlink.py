"""Simulator gitlink archives from throwaway local repositories. No network, no submodule commands."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import archive_study as archive

SIM_FILES = {'__init__.py': b'', 'world.py': b'WORLD = "fixture"\n', 'rules/units.json': b'{"units": []}\n'}
ISOLATED = {'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1'}


def git(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True).stdout.decode().strip()


def commit(cwd, message):
    # Identity only, scoped to this one throwaway commit.
    git(cwd, '-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-q', '-m', message)
    return git(cwd, 'rev-parse', 'HEAD')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class GitlinkArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        # Restore just the affected keys. Clearing os.environ can lose unrelated
        # empty environment variables in Windows subprocesses.
        keys = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY")
        for name, value in (dict.fromkeys(keys) | ISOLATED).items():
            if name in os.environ:
                self.addCleanup(os.environ.__setitem__, name, os.environ[name])
            else:
                self.addCleanup(os.environ.pop, name, None)
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.root = self.base/'project'
        self.sim = self.root/'sim'
        self.sim.mkdir(parents=True)
        git(self.root, 'init', '-q')
        git(self.sim, 'init', '-q')
        for name, data in SIM_FILES.items():
            write(self.sim/name, data)
        git(self.sim, 'add', '.')
        self.sim_commit = commit(self.sim, 'sim')
        write(self.root/'training/studies.json', b'[]\n')
        write(self.root/'training/source.py', b'pilot\n')
        write(self.root/'experiments/colab-runs.json', b'{}\n')
        write(self.root/'notes/old.ipynb', b'{"cells": []}\n')
        git(self.root, 'add', 'training', 'experiments', 'notes')
        self.first = self.pin()
        patcher = patch.object(archive, 'PILOT', dict(
            revision=self.first, id='raid-pilot', files={'training/source.py': sha256(b'pilot\n').hexdigest()}))
        patcher.start()
        self.addCleanup(patcher.stop)
        write(self.root/'notes/old.ipynb', b'{"cells": [1]}\n')
        git(self.root, 'add', 'notes')
        commit(self.root, 'second notebook')

    def pin(self, package_commit=None, sim_tree=None, link='sim'):
        """Point the parent gitlink at sim HEAD and record the pin, then commit the parent."""
        head = git(self.sim, 'rev-parse', 'HEAD')
        git(self.root, 'update-index', '--add', '--cacheinfo', f'160000,{head},{link}')
        source = dict(package_commit=package_commit or head,
                      sim_tree=sim_tree or git(self.sim, 'rev-parse', 'HEAD^{tree}'))
        write(self.root/archive.SIM_PIN, archive.encoded(source))
        git(self.root, 'add', archive.SIM_PIN)
        return commit(self.root, 'pin sim')

    def sim_change(self, *paths):
        git(self.sim, 'add', '-A', *paths)
        commit(self.sim, 'sim change')
        self.pin()

    def rejects(self, pattern):
        self.assertRaisesRegex(ValueError, pattern, archive.sources, self.root, 'HEAD')

    def test_gitlink_snapshot_restores_full_sim_and_keeps_history_parent_only(self):
        report = archive.snapshot(self.root, 'demo')
        tree = git(self.sim, 'rev-parse', 'HEAD^{tree}')
        self.assertEqual(report['simulator_source'], dict(path='project/sim', source='gitlink', commit=self.sim_commit,
                                                          tree=tree, in_history_bundle=False))
        self.assertEqual(report['tracked']['simulator'], len(SIM_FILES))
        self.assertEqual(len(report['notebook_history']), 2)  # Both notebook commits hold a gitlink.
        out = self.root/'build/archive-local/demo.zip'
        dest = self.base/'restored'
        self.assertEqual(archive.inspect_archive(out, report['archive_sha256'], dest), report)
        restored = {p.relative_to(dest/'project/sim').as_posix(): p.read_bytes()
                    for p in (dest/'project/sim').rglob('*') if p.is_file()}
        self.assertEqual(restored, SIM_FILES)
        self.assertEqual(json.loads((dest/'project'/archive.SIM_PIN).read_text())['package_commit'], self.sim_commit)
        check = self.base/'unbundled'
        check.mkdir()
        git(check, 'init', '-q')
        git(check, 'bundle', 'unbundle', str(dest/'history.bundle'))
        self.assertIn(f'160000 commit {self.sim_commit}\tsim', git(check, 'ls-tree', report['revision']))
        self.assertNotEqual(subprocess.run(['git', 'cat-file', '-e', self.sim_commit], cwd=check,
                                           capture_output=True).returncode, 0)

    def test_legacy_plain_sim_tree_still_archived(self):
        legacy = self.base/'legacy'
        shutil.copytree(self.root, legacy, ignore=shutil.ignore_patterns('.git'))
        git(legacy, 'init', '-q')
        git(legacy, 'add', '.')
        revision = commit(legacy, 'legacy')
        entries, sim = archive.sources(legacy, revision)
        self.assertIsNone(sim)
        self.assertIn('sim/world.py', dict(entries))
        with patch.dict(archive.PILOT, revision=revision):
            report = archive.snapshot(legacy, 'legacy')
        self.assertEqual(report['simulator_source'], dict(path='project/sim', source='tree', in_history_bundle=True))
        self.assertEqual(report['tracked']['simulator'], len(SIM_FILES))

    def test_pin_file_must_match_gitlink_and_tree(self):
        self.pin(sim_tree='f'*40)
        self.rejects('differs from sim_tree')
        self.pin(package_commit='e'*40)
        self.rejects('differs from package_commit')
        write(self.root/archive.SIM_PIN, b'{"sim_tree": "x", "sim_tree": "y"}')
        git(self.root, 'add', archive.SIM_PIN)
        commit(self.root, 'bad pin')
        self.rejects('invalid experiments/simulator-source.json')
        git(self.root, 'rm', '-q', archive.SIM_PIN)
        commit(self.root, 'no pin')
        self.rejects('without experiments/simulator-source.json')
        self.assertRaises(ValueError, archive.snapshot, self.root, 'bad')
        self.assertFalse((self.root/'build/archive-local/bad.zip').exists())

    def test_only_one_gitlink_exactly_at_sim(self):
        git(self.root, 'update-index', '--add', '--cacheinfo', f'160000,{self.sim_commit},tools/extra')
        commit(self.root, 'extra link')
        self.rejects('unexpected Git link: tools/extra')
        git(self.root, 'update-index', '--force-remove', 'tools/extra', 'sim')
        commit(self.root, 'drop sim link')
        self.pin(link='vendor/sim')
        self.rejects('unexpected Git link: vendor/sim')

    def test_dirty_moved_or_uninitialized_sim_rejected(self):
        write(self.sim/'world.py', b'WORLD = "edited"\n')
        self.rejects('uncommitted or untracked')
        git(self.sim, 'checkout', '-q', '--', 'world.py')
        write(self.sim/'__pycache__'/'world.cpython-311.pyc', b'cache')
        archive.sources(self.root, 'HEAD')
        write(self.sim/'scratch.py', b'')
        self.rejects('uncommitted or untracked')
        (self.sim/'scratch.py').unlink()
        archive.sources(self.root, 'HEAD')
        write(self.sim/'later.py', b'')
        git(self.sim, 'add', 'later.py')
        commit(self.sim, 'unpinned')
        self.rejects('checkout differs from pinned commit')
        self.sim.rename(self.base/'outside')
        self.sim.mkdir()
        self.rejects('not initialized')  # Empty submodule folder resolves to the parent repository.
        self.sim.rmdir()
        self.sim.symlink_to(self.base/'outside')
        self.rejects('not initialized')

    def test_git_directory_outside_project_rejected(self):
        (self.sim/'.git').rename(self.base/'foreign.git')
        (self.sim/'.git').write_text(f'gitdir: {self.base/"foreign.git"}\n')
        self.rejects('outside the project')

    def test_unsafe_sim_trees_rejected(self):
        (self.sim/'link.py').symlink_to('world.py')
        self.sim_change()
        self.rejects('mode 120000 at link.py')
        git(self.sim, 'rm', '-q', 'link.py')
        (self.sim/'inner').mkdir()
        git(self.sim, 'update-index', '--add', '--cacheinfo', f'160000,{self.sim_commit},inner')
        self.sim_change('world.py')
        self.rejects('nested Git link inside sim: inner')
        git(self.sim, 'update-index', '--force-remove', 'inner')
        self.sim_change('world.py')
        # A colon creates an alternate stream on NTFS, not a directory entry.
        # Exercise the NUL-delimited tree parser without creating such a path.
        fetch = archive.git
        def unsafe_listing(repo, *args):
            listing = fetch(repo, *args)
            if repo == self.sim and args[0] == 'ls-tree':
                return listing.replace(b'\tworld.py\0', b'\tbad:name.py\0')
            return listing
        with patch.object(archive, 'git', side_effect=unsafe_listing):
            self.rejects('unsafe path')

    def test_simulator_root_layout_and_modes(self):
        write(self.sim/'run.sh', b'#!/bin/sh\n')
        (self.sim/'run.sh').chmod(0o755)
        self.sim_change()
        _, sim = archive.sources(self.root, 'HEAD')
        self.assertIn('run.sh', dict(sim['files']))
        git(self.sim, 'mv', 'world.py', 'rules/world.py')
        self.sim_change()
        self.rejects('must contain __init__.py and world.py')

    def test_history_scan_skips_gitlinks_but_current_tree_reports_them(self):
        links = {}
        names = dict(archive.tree(self.root, self.first, links))
        self.assertEqual(links, {'sim': self.sim_commit})
        self.assertNotIn('sim', names)
        self.assertEqual(dict(archive.tree(self.root, self.first)), names)

    def test_manifest_simulator_record_checked(self):
        record = dict(path='project/sim', source='gitlink', commit='a'*40, tree='b'*40, in_history_bundle=False)
        archive.sim_record(None, {})
        archive.sim_record(dict(path='project/sim', source='tree', in_history_bundle=True), {})
        archive.sim_record(record, {'project/sim/world.py': {}})
        self.assertRaisesRegex(ValueError, 'sources missing', archive.sim_record, record, {})
        for bad in (dict(record, commit='x'), dict(record, in_history_bundle=True), dict(record, path='sim'),
                    dict(record, extra=1), [], 'gitlink'):
            self.assertRaisesRegex(ValueError, 'invalid simulator source record',
                                   archive.sim_record, bad, {'project/sim/world.py': {}})


if __name__ == '__main__':
    unittest.main()
