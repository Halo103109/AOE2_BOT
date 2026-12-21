"""Static census for the pinned local AB-Core 0.6.0, without publishing its PER."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from tools import native_core

CHECKS = native_core.ROOT / 'experiments/teachers/ab-core-inventory.json'
LIMIT = 10_000
MAIN = 3628
SIZE = 8715

# Start (inclusive), primary role, and area. Boundaries before MAIN are
# verified named functions. MAIN lacks source labels; these are reviewed
# intervals, not an assertion that every line implements a single behavior.
ZONES = (
    (0, 'system', '脚本入口'),
    (1, 'strategy', '可选战术、对手军力、配兵比例与协防'),
    (355, 'economy', '村民改派和资源点权重'),
    (454, 'building', '首批施工与追加工人'),
    (506, 'defense', '安全解除驻扎'),
    (541, 'building', '回收旧交付点'),
    (551, 'movement', '选取进攻角度'),
    (586, 'building', '建筑选址和施工条件'),
    (667, 'production', '科技与定点训练执行器'),
    (714, 'economy', '磨坊、伐木场、采矿场、农田和资源区防护'),
    (1097, 'trade', '购买资源'),
    (1102, 'building', '军事建筑'),
    (1154, 'production', '军事升级与科技门槛'),
    (1280, 'economy', '自动补资源营地'),
    (1306, 'defense', '紧急城堡选址'),
    (1364, 'strategy', '读取开局建造顺序'),
    (1370, 'trade', '援助战后重建'),
    (1377, 'movement', '侦察指令'),
    (1425, 'micro', '识别单位和小组聚类'),
    (1554, 'micro', '近战组状态机'),
    (1875, 'micro', '小组状态、目标数据与位置估计'),
    (2419, 'micro', '剔除火力区目标及防诱敌'),
    (2481, 'micro', '移动、重组与状态收尾'),
    (2858, 'micro', '远程组状态机'),
    (3031, 'micro', '投石机、冲车与火炮组状态机'),
    (3296, 'micro', '僧侣状态机'),
    (3418, 'micro', '投石车状态机'),
    (3518, 'economy', '缩短采集距离、转场和协建'),
    (3628, 'system', '初始化、地图、人口、文明及可用单位'),
    (4078, 'strategy', '外交、敌情、战略与目标选择'),
    (4418, 'strategy', '阶段判断、军种需求与反制比例'),
    (4773, 'defense', '村民受袭、民兵、局部威胁与封堵'),
    (5360, 'building', '安排施工人手'),
    (5416, 'defense', '驻扎、避险与解除驻扎'),
    (5496, 'building', '旧交付点及受损地基处置'),
    (5545, 'movement', '集结点、出击方向和部队调度'),
    (5655, 'building', '城墙、城门、房屋、城镇中心与选址'),
    (5985, 'production', '经济科技、升时代与村民生产'),
    (6030, 'building', '资源区、农田、船坞及军事设施'),
    (6191, 'movement', '运输与装卸调度'),
    (6283, 'production', '特殊单位、渔船、经济与军事科技及建设前置'),
    (6656, 'defense', '前置与应急城堡'),
    (6696, 'production', '陆海军生产、兵系排序与队列执行'),
    (6804, 'economy', '补营地、农田与远端资源处置'),
    (6868, 'economy', '开局资源预算与采集分配'),
    (7040, 'trade', '市场买卖、盟友贡品与贸易安排'),
    (7228, 'movement', '进攻条件、海陆侦察和探索路径'),
    (7647, 'movement', '出击、海军编组参数与特殊单位'),
    (7706, 'micro', '微操主循环与分组调度'),
    (7896, 'economy', '采集转场、狩猎、交付、村民平衡与补建'),
    (8645, 'trade', '贸易路线与盟友市场'),
    (8668, 'system', '杂项单位处理、认输条件和本轮收尾'),
)
LABELS = {
    'micro': '陆军微操与编组',
    'economy': '村民、采集与资源营地',
    'strategy': '战略、敌情与配兵',
    'building': '建筑选址与施工',
    'production': '生产、科技与前置建设',
    'defense': '基地防御与驻扎',
    'movement': '侦察、调兵与运输',
    'system': '初始化、地图与收尾',
    'trade': '市场、贸易与援助',
}

JUMPS = {'up-jump-direct', 'up-jump-rule'}
ORDERS = {'up-target-objects', 'up-target-point'}
SEARCH = {'up-find-local', 'up-find-remote', 'up-clean-search', 'up-remove-objects',
          'up-set-target-object', 'up-get-object-data', 'up-find-status-local', 'up-find-status-remote'}
NAVY = re.compile(r'\b(?:class-warship|(?:war-)?galley|(?:elite-)?cannon-galleon|galleon|'
                  r'fire-ship|fire-galley|demolition-ship|demolition-raft|sn-[a-z-]*boat-[a-z-]+)\b')
SUPPORT = re.compile(r'\b(?:dock|fishing-ship|transport-ship|fish-trap)\b')
# Quoted text precedes comments, so ';' and parentheses in chat strings
# never count as executable code. checked() also verifies lexical balance.
IGNORE = re.compile(r'"(?:\\.|[^"\\])*"|;[^\n]*')
HEAD = re.compile(r'\(\s*([^\s()]+)')


def measure(text):
    """Count rule bodies, nested logical elements, and overlapping footprints."""
    rules = re.split(r'\(\s*defrule\b', IGNORE.sub(' ', text).lower())[1:]
    counts = Counter()
    sizes = []
    for rule in rules:
        heads = HEAD.findall(rule)
        if rule.count('=>') != 1 or not 2 <= len(heads) <= 32:
            raise ValueError('invalid rule separator or DE element count')
        sizes.append(len(heads))
        actions = HEAD.findall(rule.split('=>')[1])
        count = sum(h in ORDERS for h in actions)
        counts.update(jumps=int(not JUMPS.isdisjoint(heads)),
                      jump_only_action=int(len(actions) == 1 and actions[0] in JUMPS),
                      direct_rules=int(count > 0), direct_orders=count,
                      search=int(not SEARCH.isdisjoint(heads)),
                      goal_math=int('up-modify-goal' in heads),
                      navy_terms=int(bool(NAVY.search(rule))),
                      dock_transport_fishing_terms=int(bool(SUPPORT.search(rule))))
    if not 0 < len(rules) <= LIMIT:
        raise ValueError('invalid rule count')
    return dict(rules=len(sizes), remaining=LIMIT - len(sizes), elements=sum(sizes),
                max_elements=max(sizes), full_rules=sizes.count(32), footprints=dict(counts))


def checked(raw):
    lex = native_core.inspect_per(raw)
    result = measure(raw.decode('utf-8-sig'))
    if result['rules'] != lex['rules'] or result['footprints']['direct_orders'] != lex['direct']:
        raise ValueError('independent scans disagree')
    return result


def layout():
    numbers = [n for n, _, _ in ZONES]
    if (numbers[0] != 0 or numbers[-1] >= SIZE or numbers != sorted(set(numbers)) or
            set(LABELS) != {k for _, k, _ in ZONES}):
        raise ValueError('overlapping or incomplete roles')
    for (start, role, title), end in zip(ZONES, numbers[1:] + [SIZE]):
        yield start, end, role, title


def inventory(blob):
    files, scan = native_core.check(blob, native_core.recipe())
    raw = files['AB-Core.per']
    result = checked(raw)
    text = raw.decode('utf-8-sig')
    pieces = re.split(r'; Rule #(\d+)\r\n', text)
    entries = {int(n) for n in re.findall(r'\(defconst _fcn_[\w:-]+ (\d+)\)', pieces[0])}
    bodies = pieces[2::2]
    if (result['rules'] != SIZE or list(map(int, pieces[1::2])) != list(range(SIZE)) or
            any(body.count('(defrule') != 1 for body in bodies) or
            len(entries) != 59 or max(entries) != MAIN):
        raise ValueError('changed address layout')
    groups = {}
    for start, end, role, title in layout():
        if 0 < start <= MAIN and start not in entries:
            raise ValueError('expected a named function boundary')
        group = groups.setdefault(role, dict(title=LABELS[role], rules=0, functions=0,
                                             main=0, entry=0, direct_orders=0))
        group['rules'] += end - start
        field = 'entry' if not start else 'functions' if start < MAIN else 'main'
        group[field] += end - start
        group['direct_orders'] += measure(''.join(bodies[start:end]))['footprints']['direct_orders']
    if (sum(g['rules'] for g in groups.values()) != SIZE or
            sum(g['direct_orders'] for g in groups.values()) != scan['direct']):
        raise ValueError('incomplete coverage')
    return dict(schema='ab.inventory.v1', per_sha256=scan['sha256'], named_helpers=len(entries) - 1,
                groups=groups, **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=native_core.ARCHIVE)
    parser.add_argument('--ranges', action='store_true')
    args = parser.parse_args(argv)
    result = inventory(args.source.read_bytes())
    if result != json.loads(CHECKS.read_bytes()):
        parser.error('inventory differs from the reviewed snapshot')
    for group in sorted(result['groups'].values(), key=lambda v: -v['rules']):
        print(f"{group['rules']:>5} {100 * group['rules'] / SIZE:5.1f}%  {group['title']}")
    print(json.dumps(result['footprints'], sort_keys=True))
    if args.ranges:
        for start, end, role, title in layout():
            print(f"{start:04d}..{end - 1:04d} {end - start:4d} {LABELS[role]} / {title}")


if __name__ == '__main__':
    main()
