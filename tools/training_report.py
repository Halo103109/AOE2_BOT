"""Compile a portable, self-contained training report from verified summaries and actual PER actions."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import itertools
import json
from math import isclose, isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tools.package_pending import NAME, readers
from tools.package_roster import SHELF, bundles
from tools.per_vm import Machine
from tools.roster import PLAY
from training.campaign import EXP
from training.pending_fit import POLICY
from training.per_eval import setup
from training.studies import snapshot, studies

ROOT = EXP.parent
ARCHIVES = ROOT/'build/colab'
INDEX = EXP/'colab-runs.json'
PAGE = ROOT/'docs/training-dashboard.html'
TEMPLATE = Path(__file__).with_name('training-template.html')
JOBS = {
    'ppo-production': ('通用生产', 'campaign-v3', 'production-results', '采用',
                       '作为四兵种基础策略。五方和八方混战退步，另训混战分支。'),
    'ppo-crowd': ('自由混战', 'crowd-v1', 'crowd-results', '有条件采用',
                  '没有盟友且至少四名活跃对手都与自己相互敌对时启用。'),
    'ppo-lines': ('七兵种与转型', 'lines-v1', 'lines-results', '有条件采用',
                  '缺建筑和缺金场景抬高了平均分。单挑、两队各两人及特定受袭情况使用，普通三方保留原策略。'),
    'ppo-waves': ('一对二防守', 'waves-v1', 'waves-results', '未替换',
                  '专项提升未达到预设的 5 资源。改用原七兵种应急。两名敌人持续同时到场时，首位得分仍为零。'),
    'raid-confirm': ('定时回防', 'raid-confirm', 'raid-robustness', '未采用',
                     '迟到损失只持续 16 秒时有效。改为 32 秒后五个种子都退步。'),
    'raid-duration': ('多时长回防', 'raid-duration', 'raid-robustness', '仅用于研究',
                      '改变损失持续时间后仍有优势。迁移到有真实行军时钟的双战场后失效。'),
    'field-stop': ('双战场撤离', 'stopping-v1', 'stopping-results', '仅用于研究',
                   '离线保留警报时一次决定的模型。压缩为 52 条规则后损失明显，未接管游戏行军。'),
}
METRICS = {'loss': '训练损失', 'entropy': '策略熵', 'value_mse': '估值均方误差',
           'sampled_margin': '采样局面分差', 'validation_policy': '验证策略收益',
           'validation_rule': '验证规则收益', 'plan': '一次决定损失', 'stop': '逐步重估损失'}
NAMES = ('成吉思汗', '萨拉丁', '理查', '孙武', '松迪亚塔', '帕查库特克', '无人格对照')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def stamp(path):
    return sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def timestamp(value):
    dt = (datetime.fromisoformat(value) if isinstance(value, str)
          else datetime.fromtimestamp(value, timezone.utc))
    return dt.astimezone(timezone.utc).isoformat(timespec='seconds')


def verify_log(archive, path, spec):
    """Compare every exported learning row to its original GPU metric without loading a checkpoint."""
    with path.open(encoding='utf8', newline='') as f:
        recorded = list(csv.DictReader(f))
    expected = []
    for seed in spec['seeds']:
        if spec['id'].startswith('raid-'):
            rows = []
            for line in archive.read(f'{seed}/metrics.jsonl').splitlines():
                m = json.loads(line)
                if m['config']['seed'] != seed:
                    raise ValueError('wrong source seed')
                rows.append(dict(step=m['step'], loss=m['loss'], best_step=m['best_step'],
                                 validation_policy=m['validation']['policy'],
                                 validation_rule=m['validation']['rule']))
        else:
            rows = json.loads(archive.read(f'{seed}/metrics.json'))
        expected.extend(dict(seed=seed, **row) for row in rows)
    if len(recorded) != len(expected):
        raise ValueError('incomplete training log')
    for source, copy in zip(expected, recorded):
        if copy.keys() != source.keys() or any(
                copy[k] != val if isinstance(val, str) else float(copy[k]) != val
                for k, val in source.items()):
            raise ValueError(f"unaligned training log at {source['seed']}/{source['step']}")
    return len(expected)


def capture(source):
    """Whitelist a few scalar training fields. No accounts, paths, commands or model deserialization."""
    runs = {}
    for spec in studies():
        key = spec['id']
        z = source/(key+'.zip')
        summary = snapshot(spec, z)
        if summary['phase'] != 'completed' or summary['verified'] != len(spec['seeds']):
            raise ValueError('unfinished or invalid archive '+key)
        log = EXP/JOBS[key][1]/'learning.csv'
        with ZipFile(z) as archive:
            rows = verify_log(archive, log, spec)
        seeds = []
        for s in summary['seeds']:
            last = s.get('last', s)
            seeds.append(dict(seed=s['seed'], step=s['step'], target=s['target'],
                              utc=timestamp(s['updated']), loss=last['loss'],
                              throughput=round(s.get('games_s', s.get('samples_s', 0))),
                              best_step=s.get('best_step')))
        runs[key] = dict(archive_sha256=summary['archive_sha256'], revision=spec['revision'],
                         phase=summary['phase'], progress=seeds,
                         log_rows=rows, log_sha256=stamp(log))
    return runs


def curve(path, record, spec):
    if (stamp(path) != record['log_sha256'] or record['revision'] != spec['revision']
            or record['phase'] != 'completed' or not record['archive_sha256']):
        raise ValueError('log or revision mismatch')
    with path.open(encoding='utf8', newline='') as f:
        data = list(csv.DictReader(f))
    seeds = [p['seed'] for p in record['progress']]
    if (not data or len(data) != record['log_rows'] or seeds != spec['seeds']
            or set(seeds) != {int(e['seed']) for e in data}):
        raise ValueError('seed mismatch')
    fields = [k for k in METRICS if k in data[0]]
    series = {k: [] for k in fields}
    ticks, phases = [], []
    for p in record['progress']:
        part = [row for row in data if int(row['seed']) == p['seed']]
        steps = [int(row['step']) for row in part]
        stages = [row.get('stage', '') for row in part]
        if (steps != sorted(set(steps)) or (ticks and (steps != ticks or stages != phases))
                or not (steps[-1] == p['step'] == p['target'] == spec['target'])
                or not isclose(float(part[-1]['loss']), p['loss'], abs_tol=1e-7)):
            raise ValueError('inconsistent log or last metric '+spec['id'])
        ticks, phases = steps, stages
        for k in fields:
            values = [float(row[k]) for row in part]
            if not all(map(isfinite, values)):
                raise ValueError('invalid point')
            series[k].append([round(v, 7) for v in values])
    return dict(ticks=ticks, phases=phases, series=series)


def finding(key, folder):
    def result(field, title, unit, precision=2):
        value = next(field[k] for k in ('delta_pp', 'delta', 'mean') if k in field)
        limits = field['ci95_pp'] if 'ci95_pp' in field else field['ci95']
        return dict(title=title, value=round(value, precision), unit=unit, precision=precision,
                    bounds=[round(x, precision) for x in limits])

    if key == 'ppo-production':
        return result(read(folder/'reserve-report.json')['primary'], '三个主要布局相对旧版的首位得分', '个百分点')
    if key == 'ppo-crowd':
        return result(read(folder/'report.json')['primary']['vs_v3'], '五至八方混战相对通用生产的首位得分', '个百分点')
    if key == 'ppo-lines':
        return result(read(folder/'report.json')['primary']['vs_warm'], '相对可用基础兵的热启动策略的首位得分', '个百分点')
    if key == 'ppo-waves':
        return result(read(folder/'results.json')['overall']['difference']['waves_lines']['gap'],
                      '专项模型相对七兵种的防守战力差变化', '资源')
    if key == 'field-stop':
        return result(read(folder/'report.json')['splits']['standard']['vs']['plan']['rule'],
                      '常规组一次决定相对时间规则的净交换', '资源')
    trial = read(folder/'report.json')['standard']['caps']['32']
    name = 'gain_vs_rule' if key == 'raid-confirm' else 'mixed_minus_rule'
    return result(trial[name], '迟到损失上限为 32 秒时相对规则的收益', '模拟收益', 5)


def studies_data(index=INDEX):
    saved = read(index)
    specs = {s['id']: s for s in studies()}
    if set(specs) != set(saved) or set(specs) != set(JOBS):
        raise ValueError('incomplete experiment inventory')
    out = []
    for k, (label, folder, docs, verdict, note) in JOBS.items():
        record, spec = saved[k], specs[k]
        path = EXP/folder
        traces = curve(path/'learning.csv', record, spec)
        total = spec['target']*len(spec['seeds'])*spec['config']['batch']
        unit = ('局' if k.startswith('ppo') else '次共用批次抽样' if k == 'field-stop' else '个单步样本')
        out.append(dict(key=k, label=label, docs=docs, verdict=verdict, note=note,
                        conclusion=finding(k, path), total=total, unit=unit, target=spec['target'],
                        batch=spec['config']['batch'], **record, **traces))
    return out


def vignettes():
    """One pulsed, deterministic opportunity. Preserve actual anonymous commands in the report."""
    controllers, _ = readers(SHELF)
    cases = list(itertools.product(range(4), range(4), (8, 12), (0, 1), (0, 1)))
    ally, guarded, troop, queued, recent = np.array(cases).T
    n = len(cases)
    before = setup(n, 1, (5,), (3,))
    for attr in ('player-in-game', 'stance-toward', 'players-stance'):
        before[attr,][ally == 0, 3] = 0
    now = {k: v.copy() if hasattr(v, 'copy') else v for k, v in before.items()}
    before['game-time',], now['game-time',] = 1185, 1200
    before['town-under-attack',] = recent > 0
    before['taunt-detected', '3', '231'] = ally == 3
    now['taunt-detected', '3', '232'] = ally >= 2
    before['home-xy',] = now['home-xy',] = np.full((n, 2), 64)
    now['unit-type-count', '274'] = (ally >= 2)*1
    now['flare-xy',] = np.full((n, 9, 2), -1)
    now['flare-xy',][ally >= 2, 3] = [64, 112]
    now['worker-xy',] = np.full((n, 9, 2), -1)
    now['worker-xy',][guarded > 0, 5] = [116, 64]
    now['visible-xy',] = np.full((n, 1, 2), -1)
    now['visible-xy',][guarded > 0, 0] = [76, 64]
    now['worker-visible',] = np.zeros((n, 9), bool)
    now['worker-visible',][:, 5] = guarded > 0
    for label, numbers in (('villager', guarded > 0), ('93', np.choose(guarded, [0, 0, 3, 4]))):
        seen = np.zeros((n, 9), int)
        seen[:, 5] = numbers
        now['players-unit-type-count', label] = seen
    now['unit-type-count', '38'] = np.full(n, 3)
    now['unit-type-count-total', '38'] = 3+queued
    now['military-population',] = troop
    outputs = []
    for reader in controllers:
        m = Machine(reader, n)
        m.scan(before)
        m.scan(now)
        result = m.orders['attack-now',].copy()
        for code, location in enumerate(([116, 64], [64, 112], [76, 64]), 2):
            matches = (m.signals.point == location).all(axis=1)
            if result[matches].any() or (m.signals.troops[matches] != 3).any():
                raise ValueError('unexpected detachment')
            result[matches] = code
        np.testing.assert_equal(m.signals.troops > 0, result >= 2)
        outputs.append(result.tolist())
    return dict(names=NAMES, scripts=[c.name for c in PLAY],
                orders={''.join(map(str, key)): list(v) for key, v in zip(cases, zip(*outputs))})


def defense_data():
    """Report the last three-way comparison without pooling it with the earlier evaluation."""
    from training.receipt_eval import FFA, PAIRS, REPORT, gates
    report = read(REPORT)
    if (report['decision'] != gates(report) or not report['checks_passed']
            or sha256(PAIRS.read_bytes()).hexdigest() != report['delta_sha256']):
        raise ValueError('three-version review no longer matches')
    labels = ('总体', '两路同时到达', '轮流到达', '一方迟到', '混合来袭')
    threats = ('短警报 · 集火最强', '短警报 · 固定环形', '短警报 · 随机选敌', '整分钟警报 · 集火最强')
    comparison = report['defense']
    sections = [comparison['overall']]+[comparison['modes'][k] for k in ('together', 'relay', 'late', 'mixed')]
    groups = []
    for label, field in zip(labels, sections, strict=True):
        groups.append(dict(name='一对二 · '+label, n=10240 if label == labels[0] else 2560,
                           rows=[field['means'][k] for k in ('instant', 'latch', 'once')],
                           delta=[field['delta'][k]['gap'] for k in ('latch', 'once')], kind='gap'))
    for k, label in zip(FFA, threats, strict=True):
        field = report['ffa'][k]
        groups.append(dict(name='三方 · '+label, n=4096,
                           rows=[field[q]['means'][s] for q, s in (
                               ('vs_instant', 'instant'), ('vs_latch', 'instant'), ('vs_instant', 'once'))],
                           delta=[dict(delta=v['delta']['once']['points_pp']['delta_pp'],
                                       ci95=v['delta']['once']['points_pp']['ci95_pp'])
                                  for v in (field['vs_instant'], field['vs_latch'])], kind='points'))
    diff = report['vs_previous']['delta']['once']['gap']
    return dict(groups=groups, approved=report['decision']['passed'], relative=diff,
                versions=['0.5.5', '0.5.6', '0.5.7'], chosen='0.5.7' if report['decision']['passed'] else '0.5.6')


def data():
    rows = studies_data()
    ppo = sum(r['total'] for r in rows if r['key'].startswith('ppo'))
    archive = bundles(SHELF, NAME)[0]
    details = read(POLICY.with_name('verification-055.json'))
    if not details['passed'] or sha256(archive.read_bytes()).hexdigest() != details['archives'][0]:
        raise ValueError('unverified candidate')
    return dict(studies=rows, labels=METRICS, stories=vignettes(), defense=defense_data(),
                summary=dict(jobs=len(rows), checkpoints=sum(len(r['progress']) for r in rows),
                             finished=max(p['utc'] for r in rows for p in r['progress']),
                             games=ppo, decisions=24*ppo, local=read(POLICY)['starts'],
                             single=sum(r['total'] for r in rows if r['key'].startswith('raid'))))


def page(payload):
    body = TEMPLATE.read_text(encoding='utf8')
    if body.count('<!--REPORT_DATA-->') != 1:
        raise ValueError('invalid template')
    raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return body.replace('<!--REPORT_DATA-->', raw)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--capture', type=Path, help='directory with all seven original Colab archives')
    args = cli.parse_args()
    if args.capture:
        inspected = capture(args.capture)
        INDEX.write_text(json.dumps(inspected, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')
    payload = data()
    PAGE.write_text(page(payload), encoding='utf8', newline='\n')
    print(payload['summary'])
