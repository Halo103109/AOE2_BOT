"""A reproducible Colab job for the early order network, without final test data."""
from hashlib import sha256
import json
from pathlib import Path

from tools.net_rank_job import pack
from training.net_early import digest, early_decode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('net_budget', 'net_choice', 'net_choice_fit', 'net_early_budget', 'net_early', 'net_early_fit')


def program(folder):
    sources = [(ROOT / 'training' / (stem + '.py')).read_text(encoding='utf8')
               for stem in SOURCES]
    blobs = {k: (folder / (k + '.bin')).read_bytes() for k in ('train', 'valid')}
    expected = digest({k: early_decode(v, k) for k, v in blobs.items()})
    job = sha256(b'\0'.join(s.encode() for s in sources) + expected.encode()).hexdigest()
    init = f"""import base64, zlib
job = '{job}'
env = environment()
encoded = { {k: pack(v) for k, v in blobs.items()}!r}
datasets = {{k: early_decode(zlib.decompress(base64.b64decode(v, validate=True)), k)
            for k, v in encoded.items()}}
assert digest(datasets) == '{expected}'
folder = Path('ab-net-070') / job[:16]
folder.mkdir(parents=True, exist_ok=True)
print(job, env, digest(datasets), {{k: len(v['x']) for k, v in datasets.items()}})
"""
    train = """ck = early_fit(datasets, folder, job, resume=(folder / 'checkpoint.pt').is_file())
"""
    save = """report = early_finish(ck, datasets, folder, job, env)
"""
    return job, ['\n'.join(sources), init, 'early_smoke(datasets, folder, job)\n', train, save]


def notebook(folder):
    job, sources = program(folder)
    title = ('# AB-Net 0.7.0 · 靶场提前反制与城镇中心空闲\n'
             '在同一个 GPU 会话中先核对数据和精确续训，再并行训练四种配置和三个种子。'
             '只按验证集量化结果选型，最终留出集保留在本机。\n')
    rows = [dict(cell_type='markdown', metadata={}, source=title.splitlines(keepends=True))]
    for src in sources:
        compile(src, 'net_070.ipynb', 'exec')
        rows.append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                         source=src.splitlines(keepends=True)))
    return job, dict(nbformat=4, nbformat_minor=0, cells=rows,
                     metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                               'kernelspec': dict(name='python3', display_name='Python 3')})


def save(folder):
    job, nb = notebook(folder)
    path = folder / 'net_070.ipynb'
    raw = (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode('utf8')
    if not path.exists():
        path.write_bytes(raw)
    if path.read_bytes() != raw:
        raise ValueError('notebook already exists for a different study')
    return job
