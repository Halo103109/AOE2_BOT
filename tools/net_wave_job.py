"""Pack and independently check a self-contained continuation study for one Colab GPU."""
from hashlib import sha256
import json
from pathlib import Path

from tools import net_early_job, net_early_run, net_wave
from tools.net_rank_job import pack
from tools.net_retreat_data import snapshot
from training.net_choice import digest
from training.net_wave import wave_pack, wave_decode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (*net_early_job.SOURCES, 'net_wave')
STUDY = 'ab-net-073-v1'


def load(root, index, split):
    rows, pins = [], []
    for part in range(net_wave.SPLITS[split]):
        target = net_early_run.lookup(index, root, split, part, pairs=net_wave)
        data = target.read_bytes()
        pins.append(dict(split=split, part=part, sha256=sha256(data).hexdigest()))
        rows.extend(json.loads(data)['rows'])
    blob = wave_pack(rows)
    return blob, pins


def panels(folder):
    return {s: wave_decode((folder/(s+'.bin')).read_bytes(), s) for s in ('train', 'valid')}


def program(folder):
    sources = [(ROOT/'training'/f'{name}.py').read_text(encoding='utf8') for name in SOURCES]
    data = panels(folder)
    frames = {s: pack((folder/(s+'.bin')).read_bytes()) for s in data}
    expected = digest(data)
    if set(map(tuple, data['train']['x'][::32, :6])) & set(map(tuple, data['valid']['x'][::32, :6])):
        raise ValueError('non-independent validation')
    job = sha256(b'\0'.join(s.encode() for s in sources) + expected.encode() + b'wave-v1').hexdigest()
    init = f"""import base64, zlib
job = '{job}'
env = environment()
encoded = {frames!r}
datasets = {{s: wave_decode(zlib.decompress(base64.b64decode(v, validate=True)), s)
            for s, v in encoded.items()}}
assert digest(datasets) == '{expected}'
folder = Path('ab-net-073') / job[:16]
folder.mkdir(exist_ok=True, parents=True)
print(job, env, digest(datasets), {{k: len(v['x']) for k, v in datasets.items()}})
"""
    return job, ['\n'.join(sources), init, 'early_smoke(datasets, folder, job)\n',
                 "ck = early_fit(datasets, folder, job, resume=(folder/'checkpoint.pt').is_file())\n",
                 "report = early_finish(ck, datasets, folder, job, env)\n"]


def notebook(folder):
    job, cells = program(folder)
    intro = ('# AB-Net 0.7.3 · 冷却内追加反制\n'
             '同一个 GPU 上并行 12 组。只加载训练和验证阵容，检查断点恢复后再正式训练。'
             '沿用早期靶场模型的训练器，独立的输入和检查点由本轮任务摘要绑定。\n')
    items = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for src in cells:
        compile(src, 'net_073.ipynb', 'exec')
        items.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                          source=src.splitlines(keepends=True)))
    return job, dict(nbformat=4, nbformat_minor=0, cells=items,
                     metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                               'kernelspec': dict(name='python3', display_name='Python 3')})


def prepare(root, index):
    folder = Path(root)/'training'/STUDY
    folder.mkdir(exist_ok=True, parents=True)
    sources = []
    for split in ('train', 'valid'):
        raw, pins = load(root, index, split)
        snapshot(folder/(split+'.bin'), raw)
        sources.extend(pins)
    job, nb = notebook(folder)
    snapshot(folder/'net_073.ipynb', (json.dumps(nb, ensure_ascii=False, indent=1)+'\n').encode())
    meta = dict(schema='ab.wave.inputs.v1', job=job, sources=sources, digest=digest(panels(folder)))
    snapshot(folder/'sources.json', (json.dumps(meta, indent=2)+'\n').encode())
    return meta
