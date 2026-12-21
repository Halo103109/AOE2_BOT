"""Rebuild the 0.6.5 and 0.6.6 comparison notebooks. Parent checkpoint stays local."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('net_data', 'net_fit', 'net_panel', 'net_rank', 'net_rank_fit')


def pack(data):
    return base64.b64encode(zlib.compress(data, 9)).decode('ascii')


def cells(parent=None, *, version='065'):
    if version not in ('065', '066'):
        raise ValueError('unsupported study')
    method = 'rank' if version == '065' else 'wide'
    parts = SOURCES if version == '065' else SOURCES[:-1] + ('net_wide', 'net_wide_fit')
    sources = [(ROOT / f'training/{k}.py').read_text(encoding='utf8') for k in parts]
    kernel = (ROOT / 'experiments/lines-v1/kernel.json').read_bytes().replace(b'\r\n', b'\n')
    expected = json.loads((ROOT / 'experiments/teachers/ab-net-064-train.json').read_bytes())
    digest = expected['files']['checkpoint.pt']
    job = sha256(b'\0'.join(s.encode() for s in sources) + kernel + digest.encode()).hexdigest()
    parent_expr = "Path('checkpoint.pt').read_bytes()"
    if parent is not None:
        if sha256(parent).hexdigest() != digest:
            raise ValueError('unexpected parent')
        parent_expr = f"zlib.decompress(base64.b64decode('{pack(parent)}'))"
    init = f"""import base64, zlib
job = '{job}'
raw = zlib.decompress(base64.b64decode('{pack(kernel)}'))
parent = {parent_expr}
datasets, old, env = prepare_{method}(raw, parent)
folder = Path('ab-net-{version}') / job[:16]
"""
    smoke = f"""import tempfile
with tempfile.TemporaryDirectory() as tmp:
    check_{method}(datasets, old, Path(tmp), job)
"""
    fit = f"""ckpt = fit_{method}(datasets, old, folder, job, resume=(folder / 'checkpoint.pt').is_file())
"""
    final = f"""model, result = finish_{method}(datasets, old, ckpt, env)
for name, doc in [('model', model), ('summary', result)]:
    (folder / (name + '.json')).write_text(json.dumps(doc, sort_keys=True, allow_nan=False) + '\\n', encoding='utf8')
print(result['selected'])
print('prior', result['before']['test'])
print('candidate', result['after']['test'])
print('trial gate', result['promote'])
"""
    return ['\n'.join(sources), init, smoke, fit, final]


def notebook(parent=None, *, version='065'):
    message = ('本地版本已带经核对的父模型。' if parent is not None else
               '把首轮 data/training/ab-net-064-v1/checkpoint.pt 放进笔记本的工作目录。')
    title = '# AB-Net 0.6.5 · 可生产兵种的排序\n' + message
    title += '在同一台 GPU 上按顺序执行。先做断点恢复检查，再并行比较三种方法和三个种子。只在验证集选模型。'
    if version == '066':
        title = '# AB-Net 0.6.6 · 生产排序的容量与靶场选择\n' + message
        title += '一张 GPU 并行比较四组各三个种子。先验证初始分数和断点恢复。只用验证集选模型。'
    rows = [dict(cell_type='markdown', metadata={}, source=title.splitlines(keepends=True))]
    rows.extend(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                     source=src.splitlines(keepends=True)) for src in cells(parent, version=version))
    return dict(nbformat=4, nbformat_minor=0, cells=rows,
                metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                          'kernelspec': dict(name='python3', display_name='Python 3')})


def status(path, *, version='065'):
    """Verify the exact archived comparison without deserializing a checkpoint."""
    folder = path.parent if path.name == 'summary.json' else path
    if version not in ('065', '066'):
        raise ValueError('unsupported study')
    archive = ROOT / f'experiments/teachers/ab-net-{version}-train.json'
    if not archive.is_file():
        return dict(phase='incomplete')
    receipt = json.loads(archive.read_bytes())
    for name in ('summary.json', 'model.json', 'checkpoint.pt'):
        f = folder / name
        if folder.is_symlink() or f.is_symlink():
            return dict(phase='unverified')
        if not f.is_file():
            return dict(phase='incomplete')
        h = sha256()
        with f.open('rb') as stream:
            for chunk in iter(lambda: stream.read(65536), b''):
                h.update(chunk)
        if h.hexdigest() != receipt['files'][name]:
            return dict(phase='unverified')
    return dict(phase='completed', step=receipt['step'], target=1600 if version == '065' else 3200,
                selected=receipt['selected'], promote=receipt['promote'],
                test=receipt['after']['test'], prior=receipt['before']['test'])


if __name__ == '__main__':
    for code in ('065', '066'):
        path = ROOT / f'training/net_{code}.ipynb'
        path.write_text(json.dumps(notebook(version=code), ensure_ascii=False, indent=1) + '\n',
                        encoding='utf8', newline='\n')
