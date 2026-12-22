"""Project progress. Usage: python -m tools.roadmap {next,record,history,build,check}."""
import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parents[1]
MODES = {'local': '离线', 'gpu': 'GPU', 'game': '实机'}
STATES = {'todo': '待开始', 'doing': '进行中', 'review': '待验证', 'blocked': '受阻', 'done': '已验收'}


def label(s):
    if not isinstance(s, str) or not s.strip() or any(ch in s for ch in '|\r\n'):
        raise ValueError(f'empty or multiline/table-breaking text: {s!r}')


def index(plan):
    """Earlier tasks only. This also rules out cycles."""
    tasks, versions = {}, set()
    if not isinstance(plan, list) or not plan:
        raise ValueError('empty plan')
    for goal in plan:
        version = goal['version']
        label(goal['goal'])
        if (not re.fullmatch(r'\d+\.\d+(?:\.\d+)?', version) or version in versions
                or not goal['tasks'] or set(goal) != {'version', 'goal', 'tasks'}):
            raise ValueError(f'invalid or duplicate milestone {version}')
        versions.add(version)
        for item in goal['tasks']:
            key = item['id']
            label(item['accept'])
            needs = item.get('needs', [])
            if (not re.fullmatch('[A-Z]+-[0-9]+', key) or key in tasks
                    or set(item) - {'id', 'mode', 'accept', 'needs'}
                    or item.get('mode', 'local') not in MODES
                    or not isinstance(needs, list) or len(needs) != len(set(needs))
                    or not set(needs) <= tasks.keys()):
                raise ValueError(f'invalid task, duplicate or unknown prerequisite: {key}')
            tasks[key] = {'mode': 'local', 'needs': []} | item
    return tasks


def waiting(task, current):
    return [k for k in task['needs'] if current[k]['state'] != 'done']


def replay(tasks, events, root=ROOT):
    current = {key: {'state': 'todo'} for key in tasks}
    previous = ''
    for e in events:
        key, state, day = e['id'], e['state'], e['date']
        if (key not in tasks or state not in STATES or set(e) - {'date', 'id', 'state', 'note', 'evidence'}
                or day != date.fromisoformat(day).isoformat() or day < previous):
            raise ValueError(f'invalid journal entry: {key}, {day}, {state}')
        previous = day
        label(e['note'])
        proof = e.get('evidence')
        if state == 'done' and not proof:
            raise ValueError(f'{key} needs a file as evidence')
        if proof is not None:
            if (not re.fullmatch(r'[\w./-]+', proof) or '..' in PurePosixPath(proof).parts
                    or PurePosixPath(proof).is_absolute()
                    or not (root / proof).resolve().is_relative_to(root.resolve())
                    or not (root / proof).is_file()):
                raise ValueError(f'{key} evidence missing or outside repository: {proof}')
        if state == 'done' and waiting(tasks[key], current):
            raise ValueError(f'{key} has unfinished prerequisites')
        current[key] = e
        # Reopening invalidates downstream approvals, even after the original task is fixed.
        for k, task in tasks.items():
            if current[k]['state'] == 'done' and waiting(task, current):
                current[k] = dict(current[k], state='review', date=day, note=f'{key} 重开，原证据需复核')
    return current


def ready(tasks, current, mode):
    return [key for state in ('doing', 'review', 'todo') for key, task in tasks.items()
            if task['mode'] == mode and current[key]['state'] == state and not waiting(task, current)]


def render(plan, events, root=ROOT):
    tasks = index(plan)
    current = replay(tasks, events, root)
    # Validate evidence on disk first. GitHub cannot follow a path through a gitlink.
    manifest = root / 'experiments/simulator-source.json'
    sim_prefix = ''
    if manifest.is_file():
        commit = json.loads(manifest.read_bytes())['commit']
        if not isinstance(commit, str) or not re.fullmatch('[a-f0-9]{40}', commit):
            raise ValueError('invalid simulator source commit')
        sim_prefix = f'https://github.com/Halo103109/AOE2_sim/blob/{commit}/'
    counts = Counter(e['state'] for e in current.values())
    day = events[-1]['date'] if events else '暂无记录'
    lines = [
        '# AOE2_BOT 开发路线与验收进度', '',
        '**目标是让静态模组在陆战、海战、水陆混合三组单挑中分别超过官方极限（Extreme）。** '
        '另测家庭封锁战术、不同人数与队伍、将领个性和履约代价。大模型与服务器始终可选。', '',
        f'最近记录 {day}　·　已验收 **{counts["done"]}/{len(tasks)}**　·　进行中 {counts["doing"]}'
        f'　·　待验证 {counts["review"]}　·　受阻 {counts["blocked"]}　·　待开始 {counts["todo"]}', '',
        '只统计已验收的小目标。分母包含历史基线，数量不代表工时或胜率。'
        '版本用于组织工作，允许跨版本并行。', '',
        '[如何更新](roadmap/README.md) · [变更记录](roadmap/events.jsonl) · '
        '[模拟器边界与封锁实验](docs/simulator-plan.md) · [实机判据](docs/native-benchmark.md) · '
        '[历史实验](docs/roadmap.md)', '',
        '## 当前可推进的工作', '',
        '各环境按进行中、待验证、待开始及计划顺序列出首项。实机和 GPU 项仅供排期。', '']
    if 'CORE-11' in tasks:
        first = next((i for i, line in enumerate(lines) if line == '## 当前可推进的工作'), len(lines))
        lines[first:first] = [
            '**[项目方向](docs/ai-direction.md)**　近期由模型规划生产、底座执行，长期逐步接管战略和战术，再加入名将人格。', '',
            '**[AB-Value](docs/ab-value.md)**　先估计给定打法下的胜平负，再比较同局面不同选择，世界模型后置。'
            '[真实脚本的模拟器兼容调查](docs/per-xs-compatibility.md)列出原版、镜像与代理的证据边界。'
            '训练及验证赛的暂停或恢复状态见 NET-43、NET-44 和[训练流程](docs/persistent.md)。', '',
            '**[AB-Net 0.8.0 模拟经济训练](docs/net-080-economy.md)**　已比较调工对交付、村民和出兵的影响。'
            '[后续军费实验](docs/net-080-plan.md)将检验封建期能否随敌情连续调整生产，'
            '并在[同底座四组对照](docs/net-validation.md#四组配对比较)中优于固定规则。'
            '[0.7.5](docs/net-075-results.md)在原门槛内 400 笔模拟订单中只改变 1 笔。'
            '[奖励实验](docs/reward-cycle.md)已归档，未替换实机权重。'
            '[淘金潮验证卡](docs/net-gold-rush.md)尚未运行。', '',
            '**模拟器进度**　0.6.7 验收通用整局功能，0.6.8 单列[本机数值核对](docs/sim-numeric.md)。'
            '0.6.9 [独立交付模拟器](docs/project-data.md)，0.6.10 [精细战斗与待校准项](docs/sim-improvements.md)。'
            '转兵、建房和攻城观察见[首场记录](docs/native-core-060-results.md#后续安排)。'
            '无人格通用版的[首批模仿技能](docs/imitation-skills.md)'
            '和[策略复核](docs/apprentice-controls.md)单独记录。实机一致性另见 CAL、LAND 和 SEA。'
            '[功能范围和验证办法](docs/sim-completeness.md)。', '']
    for mode, name in MODES.items():
        queue = ready(tasks, current, mode)
        if queue:
            k = queue[0]
            lines.append(f'- **{name} · {k}**　{tasks[k]["accept"]}')
        else:
            lines.append(f'- **{name}**　暂无前置已满足的任务')
    for k, e in current.items():
        if e['state'] == 'blocked':
            lines.append(f'- **受阻 · {k}**　{e["note"]}')
    lines += ['', '## 里程碑', '', '| 版本 | 大目标 | 已验收 | 尚未验收的小目标 |', '|---|---|---:|---|']
    details = []
    for goal in plan:
        version, title = goal['version'], goal['goal']
        anchor = 'v' + version.replace('.', '-')
        keys = [i['id'] for i in goal['tasks']]
        opened = [k for k in keys if current[k]['state'] != 'done']
        ratio = f'{len(keys)-len(opened)}/{len(keys)}'
        lines.append(f'| [{version}](#{anchor}) | {title} | {ratio} | {"、".join(opened) or "全部通过"} |')
        details += ['', f'<a id="{anchor}"></a>', '', f'## {version}　{title}', '',
                    '| 编号 | 状态 | 环境 | 验收条件 | 未满足的前置 | 最近记录与证据 |',
                    '|---|---|---|---|---|---|']
        for k in keys:
            item, event = tasks[k], current[k]
            needs = '、'.join(waiting(item, current)) or '—'
            note = f'{event["date"]} {event["note"]}' if 'date' in event else '—'
            if 'evidence' in event:
                proof = event['evidence']
                if proof.startswith('sim/'):
                    proof = sim_prefix + proof
                note += f' [证据]({proof})'
            details.append(f'| {k} | {STATES[event["state"]]} | {MODES[item["mode"]]} | '
                           f'{item["accept"]} | {needs} | {note} |')
    return '\n'.join(lines + details) + '\n'


def main(argv=None, root=ROOT):
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest='action', required=True)
    cmds.add_parser('check')
    cmds.add_parser('build')
    cmds.add_parser('next').add_argument('--mode', choices=MODES)
    cmds.add_parser('history').add_argument('id')
    update = cmds.add_parser('record')
    update.add_argument('id')
    update.add_argument('state', choices=STATES)
    update.add_argument('--note', required=True)
    update.add_argument('--evidence')
    args = cli.parse_args(argv)
    source = root / 'roadmap'
    journal = source / 'events.jsonl'
    output = root / 'ROADMAP.md'
    try:
        plan = json.loads((source / 'plan.json').read_text(encoding='utf8'))
        raw = journal.read_text(encoding='utf8')
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        tasks = index(plan)
        if hasattr(args, 'id') and args.id not in tasks:
            cli.error(f'unknown task {args.id}')
        if args.action == 'record':
            event = dict(date=date.today().isoformat(), id=args.id, state=args.state, note=args.note)
            if args.evidence:
                event['evidence'] = args.evidence
            events.append(event)
        content = render(plan, events, root)
        if args.action == 'check':
            if not output.exists() or output.read_text(encoding='utf8') != content:
                cli.error('ROADMAP.md is stale. Run python -m tools.roadmap build')
            print(f'OK: {len(plan)} milestones, {len(tasks)} tasks, {len(events)} events')
        elif args.action == 'history':
            for event in events:
                if event['id'] == args.id:
                    print(json.dumps(event, ensure_ascii=False))
        elif args.action == 'next':
            current = replay(tasks, events, root)
            for mode in ([args.mode] if args.mode else MODES):
                for key in ready(tasks, current, mode):
                    print(MODES[mode], key, tasks[key]['accept'])
        else:
            if args.action == 'record':
                prefix = '\n' if raw and not raw.endswith('\n') else ''
                with journal.open('a', encoding='utf8', newline='\n') as stream:
                    stream.write(prefix + json.dumps(event, ensure_ascii=False) + '\n')
            output.write_text(content, encoding='utf8', newline='\n')
    except (OSError, KeyError, ValueError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
