"""Generate self-contained Colab workbooks and validate their local, data-only exports."""
from argparse import ArgumentParser
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from . import batch

TRAINER = Path(__file__).with_name('fit.py')


def cell(code):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                source=code.splitlines(keepends=True))


def book(data):
    code = TRAINER.read_text(encoding='utf8')
    packets = base64.b64encode(zlib.compress(batch.encode(data), 9)).decode()
    job = batch.digest(data)
    body = [
        dict(cell_type='markdown', metadata={},
             source=['# AB-Net 0.8.0 · Economic allocation\n',
                     'Private simulation features. Run on a single CUDA device.\n',
                     'Input SHA-256 `'+job+'`']),
        cell(code + '\nengine_info = configure()\nprint(engine_info)\n'),
        cell(f"""from pathlib import Path
import base64, zlib
expected = '{job}'
input_bytes = zlib.decompress(base64.b64decode('{packets}'))
payload = json.loads(input_bytes)
assert fingerprint(payload) == expected
work = Path('eco-080') / expected
work.mkdir(parents=True, exist_ok=True)
print(expected, payload['schema'], len(payload.get('train', payload.get('steps', []))))
"""),
        cell("""check = smoke_test(payload)
assert check['resume_exact'] and check['job'] == expected
print(check)
"""),
        cell("""assert check['job'] == fingerprint(payload) == expected and check['resume_exact']
torch.cuda.reset_peak_memory_stats()
full, blob = fit(payload)
assert full['job'] == expected
info = dict(engine=engine_info, smoke=check, job=expected,
            peak=torch.cuda.max_memory_allocated(), checkpoint=sha256(blob).hexdigest())
for key, value in [('result.json', full), ('info.json', info)]:
    (work/key).write_text(json.dumps(value, allow_nan=False, separators=(',', ':')), encoding='utf8')
(work/'checkpoint.pt').write_bytes(blob)
last = full['history'][-1]
print('TRAINED', expected, full['step'], full['best'], info['peak'],
      'loss', last['loss'][full['best']], 'validation', last.get('valid', [0])[full['best']])
"""),
        cell("""assert fingerprint(payload) == expected == full['job'] == info['job']
for key in ('result.json', 'info.json', 'checkpoint.pt'):
    body = (work/key).read_bytes()
    print('ECO080', key, len(body), sha256(body).hexdigest(), base64.b64encode(zlib.compress(body, 9)).decode())
""")
    ]
    return dict(nbformat=4, nbformat_minor=4,
                metadata=dict(accelerator='GPU', kernelspec=dict(name='python3', display_name='Python 3')),
                cells=body)


def recover(output, data, directory):
    """Never unpickle transferred artifacts. Save only the three named and verified files."""
    expected = batch.digest(data)
    files = {}
    for line in output.splitlines():
        if not line.startswith('ECO080 '):
            continue
        _, key, length, checksum, payload = line.split()
        if key not in ('result.json', 'info.json', 'checkpoint.pt') or key in files:
            raise ValueError('unexpected file')
        blob = zlib.decompress(base64.b64decode(payload, validate=True))
        if str(len(blob)) != length or sha256(blob).hexdigest() != checksum:
            raise ValueError('truncated transfer')
        files[key] = blob
    if len(files) != 3:
        raise ValueError('incomplete transfer')
    result = json.loads(files['result.json'])
    info = json.loads(files['info.json'])
    smoke = info['smoke']
    if (info['job'] != expected or result['job'] != expected or smoke['job'] != expected
            or not smoke['resume_exact'] or info['engine']['device'] != 'cuda'
            or info['checkpoint'] != sha256(files['checkpoint.pt']).hexdigest()
            or result['step'] != (320 if 'train' in data else 6)):
        raise ValueError('wrong training job or environment')
    batch.digest(result)
    directory.mkdir(exist_ok=True, parents=True)
    for name, content in files.items():
        dest = directory/name
        if dest.exists():
            if dest.read_bytes() != content:
                raise ValueError('different output exists')
        else:
            with dest.open('xb') as f:
                f.write(content)
    batch.save(directory/'receipt.json', dict(job=expected, model=batch.digest(result),
               files={k: sha256(v).hexdigest() for k, v in files.items()}))
    return info


def prepare(source, destination):
    data = batch.read(source)
    nb = book(data)
    for i, item in enumerate(nb['cells'][1:]):
        compile(''.join(item['source']), f'cell-{i}', 'exec')
    batch.save(destination/'train.ipynb', nb)
    batch.save(destination/'input.json', dict(job=batch.digest(data),
               trainer=sha256(TRAINER.read_text(encoding='utf8').encode()).hexdigest(),
               notebook=batch.digest(nb)))
    return batch.digest(data)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    args = p.parse_args()
    print(prepare(args.source, args.destination))
