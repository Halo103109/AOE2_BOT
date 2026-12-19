"""Generate a single-session Colab entry point and inspect multi-seed run metadata."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

MANIFEST = Path(__file__).with_name('studies.json')


def studies():
    return json.loads(MANIFEST.read_text(encoding='utf8'))


# Keep subprocess state isolated even if the user runs two studies sequentially.
SETUP = """import hashlib, json, os, subprocess, sys, tempfile, urllib.request
from pathlib import Path
from google.colab import files

spec = plans[study]
folders = globals().setdefault('_aoe2_runs', {})
key = (study, spec['revision'])
if key not in folders:
    folders[key] = Path(tempfile.mkdtemp(prefix='aoe2-' + study + '-'))
workspace = folders[key]
bundle = workspace / (study + '.zip')

def check_sources():
    for rel, wanted in spec['files'].items():
        p = workspace / rel
        if not p.is_file():
            url = 'https://raw.githubusercontent.com/Halo103109/AOE2_BOT/' + spec['revision'] + '/' + rel
            with urllib.request.urlopen(url, timeout=30) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest() != wanted:
                raise ValueError('download digest mismatch: ' + rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(body)
        if hashlib.sha256(p.read_bytes()).hexdigest() != wanted:
            raise ValueError('workspace digest mismatch: ' + rel)

check_sources()
print('Verified', len(spec['files']), 'files at', spec['revision'])
print('Workspace', workspace, 'seeds', spec['seeds'], 'target', spec['target'])
"""
LAUNCH = """if study != spec['id'] or plans[study] != spec:
    raise RuntimeError('Run the setup cell again after changing the study')
check_sources()
env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONPATH=str(workspace),
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
preflight = '''import numpy, torch
if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU in this Colab session first')
print('GPU', torch.cuda.get_device_name(0), 'PyTorch', torch.__version__,
      'CUDA', torch.version.cuda, 'NumPy', numpy.__version__)
'''
with subprocess.Popen([sys.executable, '-u', '-c', preflight + spec['entry']],
                      cwd=workspace, env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1) as training:
    try:
        for line in training.stdout:
            print(line, end='', flush=True)
        if training.wait():
            raise RuntimeError('Training stopped before verification. See output above.')
    except BaseException:
        if training.poll() is None:
            training.terminate()
        raise
print('SHA256', hashlib.sha256(bundle.read_bytes()).hexdigest())
"""
DOWNLOAD = """if study != spec['id'] or not bundle.is_file():
    raise RuntimeError('No archive for the selected study')
print(bundle.name, bundle.stat().st_size, hashlib.sha256(bundle.read_bytes()).hexdigest())
files.download(str(bundle))
"""


def notebook(selected=None):
    plans = {j['id']: j for j in studies()}
    selected = selected or 'field-stop'
    if selected not in plans:
        raise ValueError('unknown study')
    # Parameter selection is a UI convenience. The checked commit and hashes are embedded.
    param = 'study = ' + json.dumps(selected) + '  #@param ' + json.dumps(list(plans))
    source = param + '\nplans = ' + json.dumps(plans, indent=2, ensure_ascii=False) + '\n'
    cells = []

    def cell(kind, name, body):
        metadata = dict(id=name)
        data = dict(cell_type=kind, metadata=metadata, source=body.splitlines(keepends=True))
        if kind == 'code':
            compile(body, name, 'exec')
            data.update(outputs=[], execution_count=None)
        cells.append(data)

    cell('markdown', 'intro', '# AOE2_BOT · 单会话复训\n\n'
         '请在同一个 GPU 会话里选择一个任务。每次只会串行运行该任务的五个种子。'
         '从固定的 Git 提交读取必需文件并核对摘要，仅写入临时目录。无需挂载云盘。\n\n'
         'PPO 先核对模拟轨迹并测试断点恢复。单步回防先试跑 200 步，再恢复到 3,000 步。'
         '联动回防先测试恢复与数值读回，再生成一份共享数据，依次训练五对模型。'
         '任何一项失败都要先核实原因。同一次运行时里重跑相同任务会尝试从该任务的断点继续。'
         '运行时回收会丢失未下载的文件。训练完仍需在本地运行独立评估。')
    cell('code', 'study', source)
    cell('code', 'prepare', SETUP)
    cell('code', 'run', LAUNCH)
    cell('code', 'download', DOWNLOAD)
    return dict(nbformat=4, nbformat_minor=0, cells=cells, metadata=dict(
        accelerator='GPU', kernelspec=dict(name='python3', display_name='Python 3')))


def _phase(job, seed, state, present, now):
    conf = state['config']
    if any(conf.get(k) != v for k, v in dict(job['config'], seed=seed).items()):
        return 'wrong_job'
    phase = state['phase']
    step, target = state['step'], state['target']
    if not (0 <= step <= target) or target <= 0:
        raise ValueError('inconsistent step count')
    raid = job['id'].startswith('raid-')
    pilot = raid and target == 200
    if target != job['target'] and not pilot:
        return 'wrong_target'
    if phase == 'completed':
        total = state.get('examples' if raid else 'samples' if job['id'] == 'field-stop' else 'games')
        if (not present or step != target or state.get('checkpoint_verified') is not True
                or total != job['config']['batch']*target):
            return 'unverified'
        return 'pilot_complete' if pilot else phase
    if phase in ('initializing', 'starting', 'running'):
        when = state.get('updated')
        if when is None:
            return 'starting'
        t = (datetime.fromisoformat(when.replace('Z', '+00:00')).timestamp()
             if isinstance(when, str) else float(when))
        return 'stale' if now - t > 300 else 'running'
    return phase


def _read(job, getsize, read, now):
    raid = job['id'].startswith('raid-')
    status = 'status.json' if raid else 'progress.json'
    required = (('best.pt', 'last.pt', 'metrics.jsonl', 'weights.npz') if raid
                else ('checkpoint.pt', 'actor.json', 'metrics.json'))
    if job['id'] == 'field-stop':
        required += ('weights.npz',)
    results = []
    for seed in job['seeds']:
        base = str(seed) + '/'
        size = getsize(base+status)
        if size is None:
            results.append(dict(seed=seed, phase='pending', step=0))
            continue
        if size > 1024**2:
            raise ValueError('oversized metadata')
        state = json.loads(read(base+status))
        needs = required[:-1] if raid and state['target'] == 200 else required
        phase = _phase(job, seed, state, all(getsize(base+a) for a in needs), now)
        rows = {k: state[k] for k in ('step', 'target', 'updated', 'last', 'games_s', 'samples_s',
                                        'best_step', 'loss', 'error', 'peak_mib', 'samples', 'max_error') if k in state}
        if phase == 'running':
            rows['eta_s'] = state.get('eta_s')
        results.append(dict(seed=seed, phase=phase, **rows))
    phases = {x['phase'] for x in results}
    if phases == {'completed'}:
        overall = 'completed'
    else:
        overall = next((p for p in ('wrong_job', 'wrong_target', 'failed', 'interrupted', 'stale',
                                    'unverified', 'running', 'starting', 'pilot_complete')
                        if p in phases), 'partial' if 'completed' in phases else 'pending')
    steps = sum(r['step'] for r in results)
    target = job['target']*len(job['seeds'])
    return dict(job=job['id'], phase=overall, verified=sum(r['phase'] == 'completed' for r in results),
                step=steps, target=target, percent=round(100*steps/target, 2), seeds=results)


def snapshot(job, source, now=None):
    """Read small progress records only. No pickle loading or archive extraction."""
    now = now if now is not None else datetime.now(timezone.utc).timestamp()
    if source.suffix == '.zip':
        with ZipFile(source) as z:
            sizes = {e.filename: e.file_size for e in z.infolist()}
            if len(sizes) != len(z.infolist()):
                raise ValueError('duplicate archive member')
            result = _read(job, sizes.get, z.read, now)
        with source.open('rb') as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(2**20), b''):
                h.update(block)
        result['archive_sha256'] = h.hexdigest()
        if result['phase'] == 'pending':
            result['phase'] = 'wrong_job'
        return result

    if not source.is_dir():
        raise ValueError('run folder missing')
    return _read(job, lambda k: (source/k).stat().st_size if (source/k).is_file() else None,
                 lambda k: (source/k).read_bytes(), now)


if __name__ == '__main__':
    Path(__file__).with_name('selfplay.ipynb').write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1)+'\n', encoding='utf8')
