"""A reproducible Colab job for the three-action raid network, without final test data."""
from hashlib import sha256
import json
from pathlib import Path

from tools.net_rank_job import pack
from training.net_raid import digest, raid_decode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('net_budget', 'net_choice', 'net_choice_fit', 'net_raid', 'net_raid_fit')


def program(folder, *, arc=False):
    if arc:
        from training.net_arc import arc_decode
        decoder = arc_decode
    else:
        decoder = raid_decode
    names = (*SOURCES, 'net_arc') if arc else SOURCES
    sources = [(ROOT / 'training' / (stem + '.py')).read_text(encoding='utf8')
               for stem in names]
    blobs = {k: (folder / (k + '.bin')).read_bytes() for k in ('train', 'valid')}
    expected = digest({k: decoder(v, k) for k, v in blobs.items()})
    job = sha256(b'\0'.join(s.encode() for s in sources) + expected.encode()).hexdigest()
    init = f"""import base64, zlib
job = '{job}'
env = environment()
encoded = { {k: pack(v) for k, v in blobs.items()}!r}
datasets = {{k: {decoder.__name__}(zlib.decompress(base64.b64decode(v, validate=True)), k)
            for k, v in encoded.items()}}
assert digest(datasets) == '{expected}'
folder = Path('ab-net-{'071' if arc else '069'}') / job[:16]
folder.mkdir(parents=True, exist_ok=True)
print(job, env, digest(datasets), {{k: len(v['x']) for k, v in datasets.items()}})
"""
    train = """ck = raid_fit(datasets, folder, job, resume=(folder / 'checkpoint.pt').is_file())
"""
    save = """report = raid_finish(ck, datasets, folder, job, env)
"""
    return job, ['\n'.join(sources), init, 'raid_smoke(datasets, folder, job)\n', train, save]


def notebook(folder, *, arc=False):
    job, sources = program(folder, arc=arc)
    title = ('# AB-Net 0.6.9 · 短打、追击和撤退选择\n'
             '在同一个 GPU 会话中先核对数据和精确续训，再并行训练四种配置和三个种子。'
             '只按验证集量化结果选型，最终留出集保留在本机。\n')
    if arc:
        title = title.replace('0.6.9 · 短打、追击和撤退选择', '0.7.1 · 多方向追击与火力威胁')
    rows = [dict(cell_type='markdown', metadata={}, source=title.splitlines(keepends=True))]
    for src in sources:
        compile(src, 'net_071.ipynb' if arc else 'net_069.ipynb', 'exec')
        rows.append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                         source=src.splitlines(keepends=True)))
    return job, dict(nbformat=4, nbformat_minor=0, cells=rows,
                     metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                               'kernelspec': dict(name='python3', display_name='Python 3')})


def save(folder, *, arc=False):
    job, nb = notebook(folder, arc=arc)
    path = folder / ('net_071.ipynb' if arc else 'net_069.ipynb')
    raw = (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode('utf8')
    if not path.exists():
        path.write_bytes(raw)
    if path.read_bytes() != raw:
        raise ValueError('notebook already exists for a different study')
    return job
