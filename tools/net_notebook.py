"""Build a self-contained Colab notebook from the two audited training sources."""
import base64
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import zlib

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'experiments/teachers/ab-net-064-train.json'


def code():
    kernel = (ROOT / 'experiments/lines-v1/kernel.json').read_bytes().replace(b'\r\n', b'\n')
    data, fit = [(ROOT / 'training' / (name + '.py')).read_text(encoding='utf8')
                 for name in ('net_data', 'net_fit')]
    run_id = hashlib.sha256(data.encode() + fit.encode() + kernel).hexdigest()
    encoded = base64.b64encode(zlib.compress(kernel)).decode('ascii')
    init = f"""import base64, zlib
raw = zlib.decompress(base64.b64decode('{encoded}'))
run_id = '{run_id}'
x, y, env = contract(raw)
root = Path('ab-net-064') / run_id[:16]
print('Output folder', root)
"""
    trial = """import tempfile
with tempfile.TemporaryDirectory() as tmp:
    smoke(x, y, tmp, run_id)
"""
    fit_run = """folder = root / 'run'
resume = (folder / 'checkpoint.pt').is_file()
ckpt = train(x, y, folder, run_id, STEPS, resume=resume)
"""
    result = """model, summary = evaluate(ckpt, x, y, env)
for fname, obj in [('model', model), ('summary', summary)]:
    (folder / (fname + '.json')).write_text(json.dumps(obj, sort_keys=True) + '\\n', encoding='utf8')
print({k: summary[k] for k in ('selected', 'step', 'changes', 'test', 'float_test', 'linear_test')})
"""
    return [data, fit, init, trial, fit_run, result]


def notebook():
    cells = [dict(cell_type='markdown', metadata={}, source=[
        '# AB-Net 0.6.4 · 四线生产优先级\n',
        '在单台 GPU 上按顺序运行。先核对数据指纹和 48 步恢复，再并行训练三个种子。'
        '在验证集上选择整数网络，最后一次评估留出组。只向运行目录写入模型、摘要和断点。'
        '标签是四秒接触估算，不能当作对战胜率。'])]
    for source in code():
        cells.append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                          source=source.splitlines(keepends=True)))
    return dict(nbformat=4, nbformat_minor=0, cells=cells,
                metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                          'kernelspec': dict(name='python3', display_name='Python 3')})


def status(folder):
    """Summarize local Colab output without opening a PyTorch checkpoint."""
    reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    def check(st, is_dir=False):
        if (not (stat.S_ISDIR if is_dir else stat.S_ISREG)(st.st_mode)
                or getattr(st, 'st_reparse_tag', 0) or (getattr(st, 'st_file_attributes', 0) & reparse)):
            raise ValueError('expected a regular local path')
    def open_regular(path):
        check(os.lstat(path))
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f'symlink not allowed: {path.name}') from exc
            raise
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError(f'not a regular file: {path.name}')
        return os.fdopen(fd, 'rb')

    folder = Path(folder)
    folder = folder.parent if folder.name == 'summary.json' else folder
    check(os.lstat(folder), True)
    with open_regular(folder / 'summary.json') as stream:
        if os.fstat(stream.fileno()).st_size > 1 << 20:
            raise ValueError('oversized summary.json')
        digests = {'summary.json': hashlib.file_digest(stream, 'sha256').hexdigest()}
        stream.seek(0)
        result = json.load(stream)
    identity = result['id']
    run_id = code()[2].split("run_id = '", 1)[1].split("'", 1)[0]
    if (identity[:2] != ['net-contact-v1', run_id] or
            identity[3:] != [[17, 41, 73], 24, 2048, 2400]):
        return dict(phase='wrong_job')
    steps = [item['step'] for item in result['history']]
    if steps != list(range(200, 2401, 200)):
        return dict(phase='incomplete', steps=steps)
    best = min(result['best'], key=lambda e: (e['valid']['regret_bp'], -e['valid']['exact'],
                                               e['step'], e['seed']))
    if [best['seed'], best['step']] != [result['selected'], result['step']]:
        raise ValueError('selection mismatch')
    for name in ('model.json', 'checkpoint.pt'):
        try:
            with open_regular(folder / name) as stream:
                if os.fstat(stream.fileno()).st_size:
                    digests[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        except FileNotFoundError:
            pass
    if len(digests) < 3:
        phase = 'incomplete'
    else:
        expected = json.loads(TRAIN.read_bytes())['files']
        phase = 'completed' if all(digests[n] == expected[n] for n in digests) else 'unverified'
    return dict(phase=phase, step=steps[-1], target=2400, selected=best['seed'],
                selected_step=best['step'], test=result['test'], linear=result['linear_test'])


if __name__ == '__main__':
    out = ROOT / 'training/net_064.ipynb'
    out.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + '\n',
                   encoding='utf8', newline='\n')
