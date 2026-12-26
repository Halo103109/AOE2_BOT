"""Exercise the actual tools of each producer, with handwritten diagnostics and no simulator or game."""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OLD = '52e5426e4158b34be2e2a225127cae9f64ab4703'


def fixture(root, earlier):
    from tests import test_open_history as h
    # These two files stand in for the simulator's rules and book in this temporary study.
    profile = root/'profile'
    profile.mkdir()
    rules, book = h.cases.RULES, h.cases.BOOK
    (profile/'match.rules.json').write_text(json.dumps(rules))
    (profile/'combined.json').write_text(json.dumps(book))
    sheet = h.small(1)
    sheet['common']['profile'] = dict(rules=h.digest(rules), book=h.digest(book))
    with h.world(root), patch.object(h, 'small', return_value=sheet):
        home, _ = h.fixture(root, n=0, profile=h.schema.V2 if earlier else h.schema.V3)
    home.rename(root/'unused-handwritten-formal')
    # Tiny interfaces for constructing a Study. There is no session or simulation API.
    sim = root/'engine/sim'
    (sim/'session').mkdir(parents=True)
    (sim/'__init__.py').touch()
    (sim/'session/__init__.py').touch()
    (sim/'rules.py').write_text("""
from training.loop.protocol import digest
class Rules:
    types = techs = civilizations = {}
    @classmethod
    def from_dict(cls, rules):
        instance = cls()
        instance.fingerprint = digest(rules)
        return instance
""")
    (sim/'match.py').write_text("""
def openings(book):
    return book
class Match:
    civs = ()
    def __init__(self, limit_s, interval=1, **kw):
        self.limit_s, self.interval = limit_s, interval
""")
    if earlier:
        # Extract just the original producer source from local objects. No clone or worktree.
        files = subprocess.check_output(['git', '-C', ROOT, 'archive', OLD, 'training/loop',
                                         'training/open_data', 'training/referee_data', 'tools/loop_*.py',
                                         'tools/sim_siege_orders.py', 'tools/project_data.py'])
        with tarfile.open(fileobj=io.BytesIO(files)) as archive:
            archive.extractall(root/'producer', filter='data')


class EntryTests(unittest.TestCase):
    def exercise(self, role):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, role == 'earlier')
            done = subprocess.run([sys.executable, '-B', '-m', 'tests.test_open_initialization',
                                   '--exercise', role, tmp], cwd=ROOT, timeout=90, capture_output=True,
                                  env=dict(os.environ, HOME=tmp, PYTHONPATH='tests'), text=True)
            self.assertEqual(done.returncode, 0, done.stdout+done.stderr)
            self.assertIn(role+' passed', done.stdout)

    def test_current(self):
        self.exercise('current')

    def test_earlier(self):
        self.exercise('earlier')


def exercise(role, root):
    from tools.loop_open_parallel import package
    source, shard = package().source, package().shard
    from open_parallel import safeio, worker
    case = unittest.TestCase()
    if role == 'earlier':
        # git archive has no .git. Only substitute the checkout location and revision.
        # Source still validates the old training/loop tree against its registered SHA.
        with patch.object(source, 'checkout', return_value=(root/'producer', OLD, False)):
            prod = source.Source(root/'producer')
        case.assertEqual(prod.loop, source.EARLIER[OLD])
    else:
        prod = source.Source()
    case.assertEqual(shard._producer_kind(prod), role)
    ref = prod.pilot.reference
    base, profile, engine = root/'data/training/rl-loop', root/'profile', root/'engine'
    prod.sheets.FOLDER = root
    path = root/'open-study-test.json'
    sheet = prod.sheets.load(path)
    cell = sheet['matrix']['cells'][0]['name']
    diagnostic = prod.tool._home(base, prod.sheets.cell(sheet, cell))
    code = prod.archive.read(diagnostic/'pilot/order.json.gz')['code']
    case.assertEqual(code['loop'], prod.loop)
    # Only the engine side is synthetic. Use native Study, build, prepare, reservations,
    # Watch, authorization, seal checks and each producer's own registration format.
    ref.use_engine(engine)
    prod.sheets.study.engines.admit = lambda pin: None
    prod.pool.build_id = prod.pilot.build_id = lambda: code
    if prod.gate is None:
        decision = prod.tool._step(sheet, base)
    else:
        decision, diag_code = prod.tool.diagnosis(sheet, base)
    case.assertEqual(decision['status'], 'selected')
    plan = prod.sheets.formal(sheet, decision['cell'], decision['mode'])
    study = ref.build(plan, profile)
    run = prod.tool.Experiment(study, base)
    home = run.home
    reg = dict(schema=prod.tool.REGISTRATION, sheet=prod.digest(sheet), study=study.id,
               decision=decision, cell=cell, mode=decision['mode'], sealed=prod.digest({}))
    if prod.gate:
        selection = prod.gate.selection(sheet, study.id, decision, diag_code)
        reg['selection'] = prod.archive.write(home/'open'/prod.gate.SELECTION, selection)
    run.freeze()
    order = dict(prod.pilot._order(study.frozen, prod.pilot._jobs(study.frozen)), code=code)
    prod.archive.write(home/'pilot/order.json.gz', order)
    prod.protocol.save(home/'open'/prod.tool.SEALED, {})
    prod.archive.write(home/'open/registration.json.gz', reg)
    native = ref.prepare(home, 'train', plan=plan, engine=engine, profile=profile)
    args = dict(sheet=path, part='formal', engine=engine, profile=profile)
    originals = ref.Path, ref.read, prod.archive.read, prod.sheets.load
    reservation = base/'openings'/f"{study.seeds['train'][0]}.json.gz"
    protocol = home/'protocol.json.gz'
    rules, book = (profile/name for name in shard.PROFILE_FILES)
    inert = root/'unlisted'
    inert.write_bytes(b'inert fixture')
    unplanned = base/'openings/0.json.gz'
    unplanned.write_bytes(b'not a reservation')
    held_out = home/'reference/test/games/unused/summary.json.gz'
    held_out.parent.mkdir(parents=True)
    held_out.write_bytes(b'inert fixture')

    def create(**overrides):
        return source.Part(prod, base, **dict(args, **overrides))

    def unchanged():
        case.assertEqual((ref.Path, ref.read, prod.archive.read, prod.sheets.load), originals)
        case.assertFalse((base.parent/'rl-loop-parallel').exists())

    def tree():
        return {p: sha256(p.read_bytes()).digest() for p in root.rglob('*') if p.is_file()}

    # Observe the successful hand-off of a checked fd, and reject any raw Python
    # open of these inputs (including the old gzip.open and Path.read_bytes).
    watching = False
    consumed = []
    reader = safeio.reader

    @contextmanager
    def observed(p, expected=None):
        with reader(p, expected) as f:
            consumed.append(Path(p))
            yield f

    def audit(event, args):
        if watching and event == 'open' and isinstance(args[0], str):
            p = Path(args[0])
            if p.is_relative_to(root) and ('rl-loop' in p.parts or p.is_relative_to(profile) or p in (path, inert)):
                raise AssertionError(f'raw or writing open {p}')

    sys.addaudithook(audit)
    with patch.object(safeio, 'reader', observed):
        before = tree()
        watching = True
        part = create()
        case.assertEqual((part.run.study.frozen, part.order), (native.study.frozen, order))
        case.assertEqual(shard._registration_binding(part)['registration_digest'], prod.digest(reg))
        case.assertEqual([c.home for c in part.others()], [diagnostic])
        case.assertTrue(set((rules, book, reservation, protocol)) <= set(consumed))
        case.assertTrue(set((held_out, unplanned, inert)).isdisjoint(consumed))
        watching = False
        held_out.parents[2].rename(root/'held-out-placeholder')
        watching = True
        part.claim()
        watching = False
        (root/'held-out-placeholder').rename(held_out.parents[2])
        case.assertEqual(before, tree())
        unchanged()

        prepare = ref.prepare
        entered = []
        def check_scope(*a, **kw):
            entered.append(True)
            for target in (unplanned, held_out, inert, home/'pilot/order.json.gz'):
                with case.assertRaisesRegex(ValueError, 'unexpected reference'):
                    ref.read(target, prod.digest({}))
                with case.assertRaisesRegex(ValueError, 'unexpected profile'):
                    ref.Path(target).read_bytes()
            return prepare(*a, **kw)
        with patch.object(ref, 'prepare', check_scope):
            watching = True
            create(for_worker=True)
            watching = False
        case.assertEqual(entered, [True])
        unchanged()

        for mode, target in [('link', protocol), ('fifo', rules), ('parent', book), ('file', reservation),
                             ('edit', reservation), ('edit', rules), ('link', home/'pilot/order.json.gz'),
                             ('parent', diagnostic/'protocol.json.gz')]:
            # For the last case enter through the coordinator's read-only cell discovery.
            discovery = target.parent == diagnostic
            backup = root/'saved'
            raw, st = target.read_bytes(), target.stat()
            hit = []
            def change():
                nonlocal watching
                watching = False
                if mode == 'edit':
                    target.write_bytes(bytes([raw[0] ^ 1])+raw[1:])
                    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
                elif mode == 'parent':
                    target.parent.rename(backup)
                    target.parent.symlink_to(backup, target_is_directory=True)
                else:
                    target.rename(backup)
                    if mode == 'link':
                        target.symlink_to(inert)
                    elif mode == 'fifo':
                        os.mkfifo(target)
                    else:
                        target.write_bytes(raw)
                watching = True
                hit.append(len(consumed))

            def at_prepare(*a, **kw):
                change()
                return prepare(*a, **kw)

            opened = os.open
            def at_open(name, flags, *a, **kw):
                if not hit and name == target.name and kw.get('dir_fd') is not None:
                    case.assertTrue(flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK)
                    change()
                return opened(name, flags, *a, **kw)

            try:
                # Same-size changes and regular replacements happen after registration
                # but before prepare starts. Link/FIFO swaps race the actual openat.
                with ExitStack() as stack:
                    if mode in ('edit', 'file') or target.name == 'order.json.gz':
                        stack.enter_context(patch.object(ref, 'prepare', at_prepare))
                    elif discovery:
                        stack.enter_context(patch.object(os, 'open', at_open))
                    else:
                        def race(*a, **kw):
                            with patch.object(os, 'open', at_open):
                                return prepare(*a, **kw)
                        stack.enter_context(patch.object(ref, 'prepare', race))
                    watching = True
                    with case.assertRaises((ValueError, OSError), msg=(mode, target)):
                        part.others() if discovery else create()
                case.assertEqual(len(hit), 1, (mode, target))
                case.assertNotIn(target, consumed[hit[0]:])
            finally:
                watching = False
                if hit:
                    if mode == 'edit':
                        target.write_bytes(raw)
                    elif mode == 'parent':
                        target.parent.unlink()
                        backup.rename(target.parent)
                    else:
                        target.unlink()
                        backup.rename(target)
            unchanged()
            case.assertEqual(before, tree())

        # If the book changes after the last native read, the completed Part
        # must still be rejected. A new call may use the restored contents.
        book_bytes = book.read_bytes()
        def late_change(*a, **kw):
            run = prepare(*a, **kw)
            book.write_bytes(b' '*len(book_bytes))
            return run
        try:
            with patch.object(ref, 'prepare', late_change), case.assertRaisesRegex(ValueError, 'changed'):
                create()
        finally:
            book.write_bytes(book_bytes)
        unchanged()

        # A pre-existing, internally sealed reservation for a different opening
        # must fail the native expected digest, even with a fresh inventory.
        reservation.rename(root/'saved')
        prod.archive.write(reservation, dict(seed=0))
        with case.assertRaisesRegex(ValueError, 'digest mismatch'):
            create()
        reservation.unlink()
        (root/'saved').rename(reservation)
        unchanged()
        case.assertEqual(create().binding(), part.binding())

        # Stop the isolated remote worker at the job check, after native build
        # but before its first activity write or any game. It has no reservations.
        task = dict(binding=part.binding(), producer=prod.root, source=prod.describe(), meta=home,
                    engine=engine, profile=profile, position=1, job='wrong')
        consumed.clear()
        with patch.object(source, 'checkout', return_value=(prod.root, prod.revision, prod.changed)), \
                patch.object(prod.archive, 'write', prod.archive.write):
            watching = True
            with case.assertRaisesRegex(ValueError, 'task of another study'):
                worker._shard_game(root/'no-worker-output', task)
            watching = False
        case.assertEqual(consumed, [protocol, home/'pilot/order.json.gz', rules, book])
        case.assertFalse((root/'no-worker-output').exists())
        unchanged()

        # Rebuild a separate cell from the actual profile. Exercise both ordinary
        # and read-only Part, including a current reader of an earlier order.
        sheet['matrix']['families'] = dict(sheet['formal']['families'])
        prod.sheets.FOLDER = root/'cell-sheets'
        prod.sheets.FOLDER.mkdir()
        path = prod.sheets.FOLDER/path.name
        path.write_text(json.dumps(sheet))
        args['sheet'] = path
        cell_plan = prod.sheets.cell(sheet, cell)

        def freeze_cell(folder, sources):
            with patch.object(prod.pool, 'build_id', return_value=sources):
                cell_study = ref.build(cell_plan, profile)
                cell_run = prod.tool.Experiment(cell_study, root/folder/'rl-loop')
                cell_run.freeze()
                frozen = cell_study.frozen
                prod.archive.write(cell_run.home/'pilot/order.json.gz',
                                   dict(prod.pilot._order(frozen, prod.pilot._jobs(frozen)), code=sources))
                return cell_run

        normal = freeze_cell('normal', code)
        for read_only in (False, True):
            watching = True
            view = source.Part(prod, normal.base, **dict(args, part=cell, read_only=read_only))
            case.assertEqual(view.frozen, normal.study.frozen)
            case.assertEqual(view.step()['next'], cell)
            watching = False
        if role == 'current':
            old_code = dict(code, loop=source.EARLIER[OLD])
            mixed = freeze_cell('mixed', old_code)
            watching = True
            view = source.Part(prod, mixed.base, **dict(args, part=cell, read_only=True))
            case.assertEqual(view.frozen, mixed.study.frozen)
            case.assertEqual(view.pool().identity, mixed.study.frozen['pool'])
            watching = False
        unchanged()
    print(role+' passed')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--exercise']:
        exercise(sys.argv[2], Path(sys.argv[3]))
    else:
        unittest.main()
