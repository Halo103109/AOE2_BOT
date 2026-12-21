"""Plan Colab jobs, prepare a bounded run, or inspect its status without loading weights."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from zipfile import BadZipFile, ZipFile

from training.studies import notebook, snapshot, studies

ROOT = Path(__file__).resolve().parents[1]
QUEUE = Path(__file__).with_name('jobs.json')
ARTIFACTS = ('last.pt', 'best.pt', 'metrics.jsonl')


def jobs():
    items = json.loads(QUEUE.read_text(encoding='utf8')) + studies()
    index = {j['id']: j for j in items}
    if len(index) != len(items):
        raise ValueError('duplicate job id')
    return index


def prepare(job):
    """Create a notebook for the existing CUDA trainer, with matching pilot and resume settings."""
    if job['id'] in ('net-065', 'net-066'):
        from tools.net_rank_job import notebook as build_rank
        return build_rank(version=job['id'][-3:])
    if job['id'] == 'net-064':
        from tools.net_notebook import notebook as build_net
        return build_net()
    if 'seeds' in job:
        return notebook(job['id'])
    if job['route'] != 'colab' or job['config']['version'] != 'raid-v1':
        raise ValueError('job has no supported GPU trainer yet')
    params = {key: job['config'][key] for key in ('seed', 'batch')}
    params['target_steps'] = job['target']
    if any(type(v) is not int or v <= 0 for v in params.values()) or job['target'] <= 200:
        raise ValueError('invalid run settings or training target shorter than pilot')
    book = json.loads((ROOT / job['notebook']).read_text(encoding='utf8'))
    seen = set()
    for cell in book['cells']:
        if cell['cell_type'] != 'code':
            continue
        for i, line in enumerate(cell['source']):
            key = line.partition(' = ')[0]
            if key in params:
                cell['source'][i] = f'{key} = {params[key]}\n'
                seen.add(key)
        compile(''.join(cell['source']), job['id'], 'exec')
    if seen != set(params):
        raise ValueError('notebook parameters missing')
    return book


def read_status(source):
    if source.suffix == '.zip':
        with ZipFile(source) as archive:
            if archive.getinfo('status.json').file_size > 1024**2:
                raise ValueError('oversized status file')
            state = json.loads(archive.read('status.json'))
            files = {entry.filename for entry in archive.infolist() if entry.file_size}
    else:
        root = source.parent if source.name == 'status.json' else source
        state = json.loads((root / 'status.json').read_text(encoding='utf8'))
        files = {p.name for p in root.iterdir() if p.is_file() and p.stat().st_size}
    return state, set(ARTIFACTS).issubset(files)


def progress(state, artifacts, job=None, now=None, stale_seconds=300):
    """Terminal and pilot states are distinct. A stale heartbeat does not imply failure."""
    now = now or datetime.now(timezone.utc)
    stamp = datetime.fromisoformat(state['updated'].replace('Z', '+00:00'))
    age = max(0, int((now - stamp).total_seconds()))
    step, target = state['step'], state['target']
    if not 0 <= step <= target or target <= 0:
        raise ValueError('inconsistent counters')
    phase = state['phase']
    expected = job['target'] if job else target
    if job and any(state['config'].get(k) != v for k, v in job['config'].items()):
        phase = 'wrong_job'
    elif phase == 'completed':
        if step != target or not artifacts or state.get('checkpoint_verified') is not True:
            phase = 'unverified'
        elif target < expected:
            phase = 'pilot_complete'
        elif target != expected:
            phase = 'wrong_target'
    elif phase in ('running', 'starting', 'initializing') and age > stale_seconds:
        phase = 'stale'
    summary = {k: state[k] for k in (
        'run', 'updated', 'gpu', 'step', 'target', 'best_step', 'examples', 'loss',
        'validation', 'test', 'stress', 'peak_mib', 'samples_s', 'error') if k in state}
    summary.update(phase=phase, age_s=age, expected=expected, percent=round(step*100/expected, 2),
                   artifacts_present=artifacts)
    if phase == 'running':
        summary['eta_s'] = state.get('eta_s')
    if job and phase == 'completed' and job['config']['version'] == 'raid-v1':
        summary['above_rule'] = all(state.get(k, {}).get('gain', 0) > 0 for k in ('test', 'stress'))
    return summary


def main():
    if not sys.stdout.isatty() and hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    index = jobs()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', choices=index)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--status', type=Path)
    group.add_argument('--overview', nargs='?', type=Path, const=ROOT/'build/colab',
                       help='compare all verified runs with accessible job folders and ZIPs')
    parser.add_argument('--watch', type=int, default=0, help='seconds between live directory reads')
    args = parser.parse_args()
    job = index.get(args.job)
    if args.watch and (args.watch < 1 or not args.status or args.status.suffix == '.zip'):
        parser.error('watch requires a live directory or status.json')
    if args.overview is not None:
        if args.job:
            parser.error('overview includes all multi-seed jobs')
        from training.run_inventory import inventory
        print(json.dumps(inventory(args.overview), ensure_ascii=False, indent=2))
    elif args.prepare:
        if not job:
            parser.error('choose a job to prepare')
        book = prepare(job)
        output = ROOT / 'build' / 'colab' / (args.job + '.ipynb')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding='utf8')
        print(output)
    elif args.status:
        if job and job['route'] != 'colab':
            parser.error('choose a Colab job')
        while True:
            try:
                if job and job['id'] in ('net-065', 'net-066'):
                    from tools.net_rank_job import status as rank_status
                    info = rank_status(args.status, version=job['id'][-3:])
                elif job and job['id'] == 'net-064':
                    from tools.net_notebook import status as net_status
                    info = net_status(args.status)
                elif job and 'seeds' in job:
                    info = snapshot(job, args.status)
                else:
                    state, artifacts = read_status(args.status)
                    info = progress(state, artifacts, job)
            except (OSError, BadZipFile, KeyError, ValueError, TypeError) as exc:
                print(json.dumps({'phase': 'unavailable', 'error': str(exc)}), flush=True)
                raise SystemExit(2)
            info['source'] = 'archive' if args.status.suffix == '.zip' else 'file'
            print(json.dumps(info, ensure_ascii=False), flush=True)
            if not args.watch or info['phase'] not in ('starting', 'initializing', 'running', 'partial',
                                                       'pending', 'pilot_complete'):
                break
            time.sleep(args.watch)
    else:
        for item in [job] if job else index.values():
            print(item['id'], item['route'], item['question'], item['accept'])


if __name__ == '__main__':
    main()
